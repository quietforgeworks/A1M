"""A same-grasp optical observation and a separate, restrictive release check.

The end of a dark stripe can be a shadow or the edge of the aperture.
No single image, camera-only estimate, or calibrated model opens a jaw.
"""
from __future__ import annotations
from dataclasses import asdict,dataclass
from collections import deque
import math
import numpy as np
from .alignment import axes,errors
from .geometry_usb import delta,project,tip_pose
from .seating import metal_contradiction,recent_three


@dataclass(frozen=True)
class SeatEstimate:
    phase:str='unknown'
    confidence:float=0.
    shortened:bool=False
    complete:bool=False
    depth_mm:float|None=None
    stamp_ns:int=0
    optical_mm:float|None=None
    gain_px:float|None=None
    ratio_drop:float|None=None
    dark_run_px:int|None=None
    evidence:str=''

    def as_dict(self):return asdict(self)


@dataclass(frozen=True)
class _Reading:
    seat:object
    tip:np.ndarray
    rim:np.ndarray
    normal:np.ndarray
    angle:float
    lip:bool
    jaw:tuple|None=None
    @property
    def stamp(self):return self.seat.stamp


def _valid(shot,target,tip,rotation,age):
    s=getattr(shot,'seat',None);f=getattr(shot,'face',None)
    if (s is None or f is None or s.stamp!=shot.wrist.ns or s.source!='marks'
        or not 0<=age<200_000_000 or not 0<=getattr(shot.wrist,'age',0.)<.25
        or s.obstructed or not .70<=(s.sleeve_quality or 0.)<=1.
        or getattr(f,'recenter_only',False) or getattr(f,'measured_marks',0)<2
        or f.edge is None or target is None or getattr(target,'recenter_only',False)
        or s.dark_run_px is None or s.tail_darkness is None or s.tail_recovery is None):
        return False
    if (not np.isfinite([s.center,s.shoulder,s.span,s.side,s.separation,s.shadow,
                          s.dark_run_px,s.tail_darkness,s.tail_recovery]).all()
        or not 115.<s.span<230. or not 0<=s.dark_run_px<=44
        or np.shape(tip)!=(3,) or np.shape(rotation)!=(3,3)
        or not np.isfinite(tip).all() or not np.isfinite(rotation).all()
        or np.linalg.norm(rotation.T@rotation-np.eye(3))>1.e-4):return False
    pair=np.asarray(f.edge,float)
    if pair.shape!=(2,2) or not np.isfinite(pair).all():return False
    a,b=pair[np.argsort(pair[:,0])]
    u=b-a;rel=(a+b)*.5-[s.center,s.shoulder]
    return bool(abs(np.linalg.norm(u)-s.span)<.6
        and abs(float(rel@u)/s.span**2-s.side)<.004
        and abs(float(rel@[-u[1],u[0]])/s.span**2-s.separation)<.004)


def _open(s):
    return (not s.hidden and not s.entering and not s.seated
            and .69<s.separation<1.02 and abs(s.side)<.05
            and s.dark_run_px>=21 and s.tail_darkness>=2.
            and s.tail_recovery<.88 and s.shadow>.10)


def _terminal(v):
    s=v.seat
    return (not v.lip and not s.obstructed and s.visible_metal_px is None
        and abs(s.side)<.044 and .49<=s.separation<=.60 and s.shadow<.082
        and s.dark_run_px<=12 and s.tail_darkness<1.20 and s.tail_recovery>.90)


def _finger_measurement(shot):
    """Two actual mechanical finger corners, independent of the sleeve fit."""
    s=getattr(shot,'sleeve',None)
    if (s is None or not getattr(s,'shoulder_observed',False)
        or getattr(s,'bright_transition',False) or not getattr(s,'jaw_confidence',0.)>=.85
        or getattr(s,'support',0)<11 or not getattr(s,'wall_rms_px',math.inf)<=.50
        or not 38.<=getattr(s,'width_px',0.)<=46.):return None
    pts=[getattr(s,k,None) for k in ('jaw_left_px','jaw_right_px','jaw_center_px','top','shoulder')]
    if any(np.shape(x)!=(2,) for x in pts) or not np.isfinite(pts).all():return None
    left,right,mid,top,shoulder=map(np.asarray,pts)
    w=float(np.linalg.norm(right-left));u=shoulder-mid;v=top-mid
    if (not 90.<w<103. or abs(right[1]-left[1])>6. or np.linalg.norm(.5*(left+right)-mid)>1.
        or abs(u[0])>4. or not 72.<u[1]<84. or not -26.<v[1]<-12.
        or not 92.<u[1]-v[1]<103. or abs(shot.seat.shoulder-shoulder[1])>4.):return None
    return tuple(map(float,(*mid,w,*u,v[1])))


def _finger_confirmed(job,track,stamp):
    tracker=job.slip_tracker
    if (job.cfg.get('_paired_grip') or not job.cfg.get('_grasp_model') or not job.cfg.get('_grasp_blend',0.)>=.82
        or getattr(tracker,'registration_stamp_ns',None)!=stamp
        or len(track._reference)!=3 or len(track._end)!=3):return False
    observed=getattr(tracker,'registered_shoulder_px',None)
    origin=job.cfg.get('_grasp_shoulder')
    if (np.shape(observed)!=(2,) or np.shape(origin)!=(2,)
        or not np.linalg.norm(np.asarray(observed)-origin)<=1.6):return False
    rows=[v.jaw for v in (*track._reference,*track._end)]
    if any(a is None for a in rows):return False
    x=np.asarray(rows)
    return bool(np.all(np.ptp(x[:3,:3],axis=0)<=[1.4,1.4,1.2])
                and np.all(np.ptp(x[-3:,:3],axis=0)<=[1.4,1.4,1.2])
                and np.all(np.abs(np.median(x[:3,2:],axis=0)-np.median(x[-3:,2:],axis=0))
                           <=[1.2,1.6,1.6,1.6]))


class SeatTrack:
    """Consume one synchronized mark pair, shoulder and pose per exposure."""
    def __init__(self):self.clear()

    def clear(self):
        self.state=SeatEstimate()
        self._camera=None;self._generation=None
        self._free=deque(maxlen=3);self._motion=deque(maxlen=96)
        self._end=deque(maxlen=3)
        self._reference=()
        self._shortened=False;self._bad=0;self._conflict=False
        self._peak=None;self._active=False

    def _status(self,stamp,phase,why,**kw):
        self.state=SeatEstimate(phase=phase,stamp_ns=stamp,evidence=why,**kw)
        return self.state

    def _collect(self,v):
        s=v.seat
        if not _open(s):
            self._free.clear();return
        if self._free:
            old=self._free[-1].seat
            if (s.stamp-old.stamp>150_000_000 or abs(old.shoulder-s.shoulder)>3.
                or abs(old.center-s.center)>3. or abs(old.dark_run_px-s.dark_run_px)>4):
                self._free.clear()
        self._free.append(v)
        if len(self._free)!=3:return
        # Do not reset the exterior reference when the metal is already
        # shortening. Use a stable pre-motion triplet, not a single peak.
        span=float(np.median([x.seat.span for x in self._free]))
        if self._reference and (self._shortened or
            np.median([x.seat.dark_run_px for x in self._free])<.89*self._open_length
            or span<self._span-.6):return
        if not self._reference:
            self._open_length=float(np.median([x.seat.dark_run_px for x in self._free]))
        self._reference=tuple(self._free)
        self._span=span
        self._ratio=float(np.median([x.seat.separation for x in self._free]))
        self._length=float(np.median([x.seat.dark_run_px for x in self._free]))
        self._motion.clear();self._end.clear()

    def update(self,shot,target,tip,rotation,cfg,now_ns,*,active):
        w=getattr(shot,'wrist',None);stamp=int(getattr(w,'ns',0) or 0)
        if stamp<=0 or not 0<=now_ns-stamp<200_000_000:return SeatEstimate(evidence='曝光过期')
        cam=getattr(shot,'cam',None);gen=getattr(w,'generation',None)
        if self.state.stamp_ns and (self._camera is not cam or self._generation!=gen):self.clear()
        if stamp<self.state.stamp_ns:return SeatEstimate(stamp_ns=stamp,evidence='乱序曝光')
        if stamp==self.state.stamp_ns:return self.state
        if not active and self._active:self.clear()
        if stamp-self.state.stamp_ns>550_000_000:
            self._reference=();self._shortened=False;self._motion.clear();self._end.clear()
            self._free.clear();self._peak=None
        self._active=bool(active);self._camera=cam;self._generation=gen
        if not _valid(shot,target,tip,rotation,now_ns-stamp):
            self._end.clear();self._free.clear()
            return self._status(stamp,'conflict' if self._conflict else 'unknown','缺少当前实测肩线或双点')
        s=shot.seat
        v=_Reading(s,np.array(tip,float),target.xyz.copy(),axes(target)[:,2],
                   float(target.angle),getattr(shot,'held',None) is not None,_finger_measurement(shot))
        if self._conflict:return self._status(stamp,'conflict','位移与外观冲突，须重新建立参照')
        self._collect(v)
        if not active or not self._reference:
            return self._status(stamp,'free' if _open(s) else 'unknown','建立同一握持的外露参照',
                                confidence=.7 if _open(s) else 0.,dark_run_px=s.dark_run_px)
        ref=self._reference[-1]
        n=ref.normal
        depth=min(float((ref.rim-v.tip)@n),float((v.rim-v.tip)@n))
        gain=s.span-self._span
        drop=self._ratio-s.separation
        # The marker projection is diagnostic. It never sets the endpoint
        # and cannot replace either measured travel or actual load feedback.
        optical=min(gain/1.7,drop/.031)
        data=dict(depth_mm=depth,optical_mm=float(optical),gain_px=float(gain),
                  ratio_drop=float(drop),dark_run_px=s.dark_run_px,shortened=self._shortened)
        if stamp<=ref.stamp:
            return self._status(stamp,'free','当前仍外露',confidence=.75,**data)
        self._motion.append(v)
        if self._peak is not None and self._shortened:
            high=self._peak
            if (high.seat.span-s.span>1.1 and s.separation-high.seat.separation>.028
                and s.dark_run_px>=high.seat.dark_run_px+4):
                self._conflict=True
        static=(gain>=6. and drop>=.125 and s.dark_run_px>=.90*self._length)
        self._bad=self._bad+1 if static else 0
        if self._bad>=3:self._conflict=True
        if self._conflict:
            self._end.clear()
            return self._status(stamp,'conflict','已退离或金属段未随行程缩短',**data)
        if self._peak is None or s.span>self._peak.seat.span:self._peak=v
        if not self._shortened:
            seq=[x.seat for x in self._motion if stamp-x.stamp<=350_000_000
                 and 12<=x.seat.dark_run_px<=self._length-2 and x.seat.span>=self._span+.4
                 and x.seat.separation<self._ratio-.014 and not x.seat.hidden]
            # A quick hand-guided stroke can cross this range in three
            # exposures. Keep the three independent metal boundaries in
            # that case, including the last full-length reference.
            end=[x.seat for x in (*self._reference,*self._motion)
                 if 0<=stamp-x.stamp<=180_000_000 and x.seat.visible_metal_px is not None
                 and x.seat.visible_metal_px>=14 and not x.seat.hidden][-3:]
            fast=(len(end)==3 and end[0].visible_metal_px>end[1].visible_metal_px>end[2].visible_metal_px
                  and end[0].visible_metal_px-end[-1].visible_metal_px>=4.
                  and end[0].dark_run_px-end[-1].dark_run_px>=3
                  and end[-1].span-end[0].span>1.25 and end[0].separation-end[-1].separation>.025)
            if fast or (len(seq)>=2 and seq[0].dark_run_px-seq[-1].dark_run_px>=3 and
                seq[-1].span-seq[0].span>.5 and seq[0].separation-seq[-1].separation>.013):
                self._shortened=True
                data['shortened']=True
        if not self._shortened:
            self._end.clear()
            return self._status(stamp,'free' if _open(s) else 'unknown','未观察到连续缩短',**data)
        # A thin dark band with measured travel still short is a partial fit.
        # Apparent mark magnification alone overestimated the Dec 28 stroke.
        if (s.dark_run_px>=6 and depth<cfg.get('seat_depth_mm',5.5)-.65
                and gain>2. and drop>.055):
            self._end.clear()
            return self._status(stamp,'captured','套管下仍有间隙，实测行程未到位',confidence=.75,**data)
        if not (_terminal(v) and gain>=5.8 and drop>=.125):
            self._end.clear()
            value='captured' if gain>2. and drop>.055 and s.dark_run_px<.72*self._length else 'entering'
            return self._status(stamp,value,'金属段缩短，仍需核对肩线与行程',confidence=.75,**data)
        self._end.append(v)
        samples=[x.seat for x in self._end]
        # Same three real centres and marks in a common observed shoulder
        # frame. This diagnostic is separate from the raw release vetoes.
        center=np.median([x.center for x in samples])
        sides=[x.side+(x.center-center)/x.span for x in samples]
        if (not recent_three(samples,now_ns,age_ns=150_000_000,span_ns=200_000_000)
            or np.ptp([x.span for x in samples])>.6 or np.ptp([x.separation for x in samples])>.012
            or np.ptp(sides)>.006 or np.ptp([x.center for x in samples])>3.):
            return self._status(stamp,'captured','肩线接近端面，等待稳定外观',confidence=.80,**data)
        return self._status(stamp,'seated','同握金属缩短、肩线和双点连续一致',
                            complete=True,confidence=min(float(x.sleeve_quality) for x in samples),**data)


def release_ok(job,now_ns):
    """Additional long-grip verification. Never actuate the jaw directly."""
    track=getattr(job,'seat_track',None)
    estimate=getattr(job,'seat_estimate',None)
    if not isinstance(track,SeatTrack) or estimate is not track.state or estimate is None:return False
    if (not estimate.complete or not estimate.shortened or estimate.phase!='seated'
        or track._conflict or not job.engaged or job.contact_sent
        or job.stroke_stage!=2 or job.baseline is None or not job.edge_mode or not job.grip_ready()
        or job.effort is None or job.effort.error or job.frozen_slip is None
        or getattr(job,'recovering',False) or getattr(job,'coupled_shift',None) is not None
        or getattr(job,'completion_sent',False) or getattr(job,'completion_held',False)
        or getattr(job,'slip_tracker',None) is None or metal_contradiction(job)):return False
    immersion=getattr(job,'immersion_state',None)
    if immersion is not None and (immersion.conflict or immersion.phase=='lifted'):return False
    samples=tuple(job.seats.samples)
    stamp=estimate.stamp_ns;end=job.after_stroke_ns
    if (len(track._end)!=3 or end is None or not 0<now_ns-end<=750_000_000
        or not recent_three(samples,now_ns,age_ns=150_000_000,span_ns=200_000_000)
        or not end<samples[0].stamp or samples[-1].stamp!=stamp
        or not all(a.seat is b and _terminal(a) for a,b in zip(track._end,samples))
        or not all(s.shoulder>=510. and s.source=='marks' for s in samples)):return False
    if np.ptp([s.side for s in samples])>.006:return False
    shot=job.tr.latest
    if (not shot or not shot.live() or shot.cam is not job.d.cam or shot.cam is not track._camera
        or shot.wrist.ns!=stamp or shot.seat is not samples[-1] or shot.held is not None
        or not shot.face or shot.face.edge is None or getattr(shot.face,'recenter_only',False)
        or getattr(shot.face,'measured_marks',0)<2):return False
    slip=job.grip_slip
    change=job.slip_mm-job.frozen_slip
    independent=_finger_confirmed(job,track,stamp)
    quality=.70 if independent else .80
    if not (estimate.confidence>=quality and slip.status=='stable'
        and slip.stamp_ns==stamp and slip.confidence>=quality
        and abs(slip.rotation_deg)<.4 and abs(slip.opening_delta)<.006
        and abs(change[0])<.15 and abs(change[1])<.08):return False
    summary=job.last_effort;onset=getattr(job.effort,'onset',None)
    if (not summary or summary.get('status')!='measured' or onset is None
        or summary.get('samples',0)<30 or not 0<=summary.get('max_gap_ms',math.inf)<=45
        or not abs(summary.get('peak_nm',math.inf))<.48
        or not abs(summary.get('tail_nm',math.inf))<.20 or summary.get('load_break')
        or not 0<now_ns*1.e-9-onset<3.):return False
    start,_,rim,angle,n=job.baseline
    gap=float((start-rim)@n);goal=job.cfg['seat_depth_mm']
    if (not 0.<gap<=6. or abs(goal-5.5)>1.e-8
        or not abs(summary.get('axial_travel_mm',math.inf)-gap-goal)<=.15
        or estimate.depth_mm is None or not abs(estimate.depth_mm-goal)<=.12):return False
    if gap>3.5:
        proof=getattr(job,'rolling_proof',None)
        if (not proof or proof[0] is not job.baseline or not getattr(job,'rolling_entry',False)
            or len(proof[2])!=3 or not all(0.<d<=3.5 for d in proof[2])):return False
        from .insertion_guard import entry_frames
        if (not entry_frames(proof[1],proof[1][-1].stamp) or proof[1][0].stamp*1.e-9<=onset
            or proof[1][-1].stamp>=end or np.ptp(proof[2])>.75):return False
    baseline=track._reference
    if (len(baseline)!=3 or not all(_open(v.seat) and v.seat.shoulder>=510.
            and v.seat.sleeve_quality>=quality for v in baseline)
        or not job.seats.open_stamp or not 0<now_ns-job.seats.open_stamp<3_000_000_000):return False
    # Motion evidence must overlap the independent observation history, not
    # just a present-day seam. Require actual samples at three increasing
    # depths and a measured reduction of the visible metal before it vanished.
    observed={id(s) for s in job.seats.exposures}
    middle=[v for v in track._motion if onset<v.stamp*1.e-9 and v.stamp<end
            and id(v.seat) in observed and v.seat.sleeve_quality>=quality
            and (v.seat.sleeve_quality>=.80 or (independent and v.jaw is not None))
            and v.seat.visible_metal_px is not None and v.seat.visible_metal_px>=14.
            and .5<=float((rim-v.tip)@n)<=4.5]
    if len(middle)<3:return False
    depths=[float((rim-v.tip)@n) for v in middle]
    if (middle[0].seat.visible_metal_px-middle[-1].seat.visible_metal_px<3.
        or depths[-1]-depths[0]<.5 or middle[-1].seat.visible_metal_px>.80*track._length
        or not all(0<b.stamp-a.stamp<=130_000_000 for a,b in zip(middle[-3:],middle[-2:]))
        or not depths[-3]<depths[-2]<depths[-1]):return False
    target=job.target
    if (target is None or getattr(target,'recenter_only',False) or np.linalg.norm(target.xyz-rim)>.20
        or abs(delta(angle,target.angle))>math.radians(.5) or axes(target)[:,2]@n<math.cos(math.radians(.5))):return False
    for row in track._end:
        q=job.exposure_pose(row.stamp)
        if q is None:return False
        raw,r=tip_pose(q,job.cfg)
        da,db,g,yaw,tilt=errors(target,raw,r,job.cfg)
        if not (abs(da)<=.15 and abs(db)<=.10 and abs(g+goal)<=.12
            and abs(float((rim-raw)@n)-goal)<=.12 and np.linalg.norm(row.tip-raw)<.15
            and abs(yaw)<math.radians(.5) and tilt<math.radians(.5)):return False
    uv=project(q,target.points[:4],shot.wrist.image.shape)
    if uv is None or not np.isfinite(uv).all():return False
    pair=uv[np.argsort(uv[:,1])[-2:]]
    edge=np.asarray(shot.face.edge,float)
    if (edge.shape!=(2,2) or not np.isfinite(edge).all()
        or np.max(np.linalg.norm(pair[np.argsort(pair[:,0])]-edge[np.argsort(edge[:,0])],axis=1))>1.5):return False
    state=job.arm.read()
    job.check_held(state)
    if state.get('motion_active',True) or any(abs(j['dq_rad_s'])>.04 for j in state['joints']):return False
    job.log('long_grip_seat',estimate=estimate.as_dict(),span_before=track._span,
            shoulder_px=samples[-1].shoulder,metal_samples=len(middle),finger_pair=independent)
    job.seats._verified_window=(now_ns,samples)
    return True
