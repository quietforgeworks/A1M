"""Short-lived global-to-wrist registration for observation moves only."""
from collections import deque
import numpy as np

from registration import project
from transfer import CAM


def offset(cfg):
    raw = cfg.get('_scene_offset', cfg.get('coarse_offset_px', (0.,0.)))
    result = np.asarray(raw, float)
    limit = 78. if '_scene_offset' in cfg else 38.
    if result.shape != (2,) or not np.isfinite(result).all() or np.linalg.norm(result)>limit:
        raise ValueError('全局粗视场校正无效')
    return result


class SceneRegistration:
    def __init__(self):
        self.samples = deque(maxlen=7)
        self.key = None
        self.last = 0
        self.anchor = None
        self.direct = deque(maxlen=3)
        self.port_rows = deque(maxlen=3)
        self.port_before = None

    def camera(self, shot, cfg, tracker=None):
        key = (id(shot.cam), getattr(shot.scene,'generation',0), getattr(shot.wrist,'generation',0))
        if key != self.key:
            self.__init__()
            self.key = key
            cfg.pop('_scene_offset',None)
            # Carry only the camera transform across consecutive tasks.
            # Never restore a previous target or a motion permission.
            saved = getattr(tracker, 'camera_registration', None)
            if (isinstance(saved, tuple) and saved[0]==key and
                0 <= shot.scene.ns-saved[1] < 120_000_000_000):
                cfg['_scene_offset'] = list(saved[2])

    def observe(self, job, shot, target, now):
        from .scene_transfer import _point
        from .fixture_view import support
        if not shot.scene or not shot.wrist or not shot.face or not job.free_observation():
            return
        self.camera(shot,job.cfg,getattr(job,'tr',None))
        stamp = shot.scene.ns
        f = shot.face
        if (stamp<=self.last or abs(stamp-shot.wrist.ns)>100_000_000
            or getattr(shot,'contact_occluded',False) or getattr(f,'recenter_only',False)
            or getattr(f,'terminal_only',False) or getattr(f,'housing',None) is not None
            or getattr(f,'measured_marks',0)<2 or not 66. <= target.xyz[2] <= 84.):
            return
        pixel = _point(shot,now)
        if pixel is None or not support(shot.scene.image,pixel):
            return
        predicted = project(CAM,np.asarray(target.xyz)[None])[0]
        delta = pixel-predicted
        if not np.isfinite(delta).all() or np.linalg.norm(delta)>78.:
            return
        if self.samples and (stamp-self.last>2_500_000_000 or
                             np.linalg.norm(delta-self.samples[-1][1])>4.):
            self.samples.clear()
        self.last=stamp
        self.samples.append((pixel,delta,stamp))
        if len(self.samples)<3 or stamp-self.samples[0][2]<40_000_000:
            return
        pixels, deltas, _ = zip(*self.samples)
        if np.linalg.norm(np.ptp(pixels,axis=0))>4. or np.linalg.norm(np.ptp(deltas,axis=0))>4.:
            return
        bias=np.median(deltas,axis=0)
        if '_scene_offset' not in job.cfg or np.linalg.norm(bias-offset(job.cfg))>1.:
            job.log('scene_registration',offset_px=bias,pixel=pixel,wrist_xyz=target.xyz,
                    frames=len(deltas),stamp=stamp)
            job.cfg['_scene_offset']=bias.tolist()
        self.anchor=np.median(pixels,axis=0)
        if getattr(job,'tr',None) is not None:
            job.tr.camera_registration=(self.key,stamp,tuple(job.cfg['_scene_offset']))

    def _port_veto(self,job,shot,pixel,stamp):
        """A bare measured port may cancel a descent, never calibrate cameras."""
        from .scene_guidance import coarse_world
        cue=shot.forecast
        if (cue.source not in ('port','end_face','fixture_slot') or cue.confidence<.88
                or cue.uncertainty_px>2.5 or getattr(shot,'contact_occluded',False)
                or not shot.live() or not job.grip_ready()):return None
        if self.port_before is not None:
            t,old=self.port_before
            if 0<=stamp-t<2_000_000_000:return old
            self.port_before=None
            self.port_rows.clear()
        face=shot.face
        if (face is None or getattr(face,'measured_marks',0)<2
            or getattr(face,'recenter_only',False) or getattr(face,'terminal_only',False)
            or abs(shot.wrist.ns-stamp)>100_000_000
            or np.linalg.norm(coarse_world(pixel,job.cfg)[:2]-job.target.xyz[:2])>16.):return None
        if self.port_rows:
            t,last=self.port_rows[-1]
            if stamp<=t:return None
            if stamp-t>180_000_000 or np.linalg.norm(pixel-last)>4.:self.port_rows.clear()
        self.port_rows.append((stamp,pixel))
        if len(self.port_rows)<3 or not 40_000_000<=stamp-self.port_rows[0][0]<=300_000_000:
            return None
        history=np.asarray([p for _,p in self.port_rows])
        if np.linalg.norm(np.ptp(history,axis=0))<=5.:
            self.port_before=(stamp,np.median(history,axis=0))
        return None

    def displaced(self,job,shot,now,*,approaching=False):
        """A move invalidates the old approach, never authorizes a new one."""
        from .scene_transfer import _point
        from .fixture_view import support
        if not getattr(shot,'scene',None) or not shot.wrist or shot.cam is not job.d.cam:
            return None
        self.camera(shot,job.cfg,getattr(job,'tr',None))
        if (job.target is None or not (job.free_observation() or approaching)
            or getattr(job,'crossed_rim',False) or getattr(job,'partial_baseline',None) is not None
            or (getattr(job,'recheck_before_rim',False) and not approaching)
            or getattr(job,'axial_latched',False)
            or getattr(job,'recovering',False) or getattr(job,'stroke_stage',0)):
            return None
        pixel=_point(shot,now)
        if pixel is None:return None
        stamp=shot.scene.ns
        anchor=self.anchor
        if anchor is None:
            if (not approaching or not getattr(job,'engaged',False)
                or getattr(job,'recheck_before_rim',False) or not job.cfg.get('_servo_entry')):return None
            anchor=self._port_veto(job,shot,pixel,stamp)
            if anchor is None:return None
        elif not support(shot.scene.image,pixel):return None
        if np.linalg.norm(pixel-anchor)<13.:
            self.direct.clear()
            return None
        if approaching:
            # On reacquisition GlobalMotion publishes three new exposures
            # together. The same three measured timestamps can veto the old
            # axis immediately. They cannot authorize any movement.
            motion=getattr(getattr(job,'tr',None),'global_motion',None)
            rows=tuple(getattr(motion,'samples',()))[-3:]
            if (len(rows)==3 and rows[0][0]<rows[1][0]<rows[2][0]==stamp
                and 40_000_000<=stamp-rows[0][0]<=225_000_000
                and now-rows[0][0]<=300_000_000):
                points=np.array([p for _,p in rows])
                if (points.shape==(3,2) and np.isfinite(points).all()
                    and np.max(np.linalg.norm(points-pixel,axis=1))<=3.
                    and np.min(np.linalg.norm(points-anchor,axis=1))>=13.
                    and np.linalg.norm(np.ptp(points,axis=0))<=5.):
                    return np.median(points,axis=0)
        if self.direct:
            last,previous=self.direct[-1]
            if stamp<last:return None
            if stamp-last>180_000_000 or np.linalg.norm(pixel-previous)>4.:
                self.direct.clear()
        if not self.direct or stamp>self.direct[-1][0]:
            self.direct.append((stamp,pixel))
        if len(self.direct)<3 or not 40_000_000<=stamp-self.direct[0][0]<=300_000_000:
            return None
        pts=np.asarray([p for _,p in self.direct])
        return np.median(pts,axis=0) if np.linalg.norm(np.ptp(pts,axis=0))<=5. else None
