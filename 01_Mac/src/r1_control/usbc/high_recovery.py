"""Read-only decisions for a validated high transfer or a new observation.
No actuator commands. A global point can veto a transfer, never grant entry.
"""
import math
import numpy as np

from .alignment import axes,errors
from .geometry_usb import tip_pose


class MeasuredArc:
    """Forward *measured* progress along one checked high MoveJ.

    Arguments to advance are raw encoder degrees and seven feedback stamps.
    The path samples are geometry only. No reference clock, target command,
    or controller step index participates in the progress measurement.
    """
    def __init__(self,route):
        self.enabled=False
        self._time=None
        self._stamps=None
        self._high=0.
        self._previous=None
        self._last=0.
        self._origin=None
        if (getattr(route,'kind',None) not in ('MoveJ','MoveJ/arc','MoveJ/curve')
            or getattr(route,'axis',None) is not None or getattr(route,'departing',False)
            or getattr(route,'micro_step',None) is not None):return
        nodes=np.asarray(route.samples,float)
        if (nodes.ndim!=3 or nodes.shape[1:]!=(3,7) or len(nodes)<3
            or not np.isfinite(nodes).all()):return
        points=np.degrees(nodes[:,0])
        v=np.diff(points,axis=0)
        length=np.linalg.norm(v,axis=1)
        valid=length>1.e-8
        if not valid.any():return
        self._base=points[:-1][valid]
        self._length=length[valid]
        self._unit=v[valid]/self._length[:,None]
        self._ends=np.cumsum(self._length)
        self._speed=float(np.max(self._length))/.010
        self.enabled=bool(self._ends[-1]>.5)

    def advance(self,q,stamps,now,*,native_ns=None):
        if not self.enabled:return False
        q=np.asarray(q,float)
        ticks=np.asarray(stamps)
        if (q.shape!=(7,) or ticks.shape!=(7,) or ticks.dtype.kind not in 'iu'
            or not math.isfinite(now) or not np.isfinite(q).all()):return False
        clock=round(now*1.e9) if native_ns is None else native_ns
        if (not math.isfinite(clock) or ticks.min()<=0 or ticks.max()-ticks.min()>15_000_000
            or not 0<=clock-int(ticks.max()) or clock-int(ticks.min())>45_000_000):return False
        first=self._time is None
        dt=.035 if first else now-self._time
        if (not first
            and (not 0.<dt<=.12 or np.any(ticks<=self._stamps)
                or np.max(ticks-self._stamps)>120_000_000)):
            return False
        # A self-crossing path must not let one pose jump to a later branch.
        # Bound the search by a *maximum* physical displacement. Time alone
        # never earns credit and an outlier cannot move the search window.
        bound=max(.20,1.35*self._speed*dt+.10)
        if self._previous is not None and np.linalg.norm(q-self._previous)>bound:return False
        start=max(0,int(np.searchsorted(self._ends,self._last-bound))-1)
        stop=min(len(self._ends),int(np.searchsorted(self._ends,self._last+bound))+2)
        view=slice(start,stop)
        d=q-self._base[view];u=self._unit[view]
        along=np.clip(np.einsum('ij,ij->i',d,u),0.,self._length[view])
        cross=d-u*along[:,None]
        j=int(np.argmin(np.einsum('ij,ij->i',cross,cross)))
        at=float(self._ends[start+j]-self._length[start+j]+along[j])
        if (abs(at-self._last)>bound or np.linalg.norm(cross[j])>1.
            or max(abs(cross[j]))>.65):return False
        previous=self._last
        self._time=now;self._stamps=ticks.copy();self._previous=q.copy();self._last=at
        if first:
            self._high=at;self._origin=q.copy()
            return False
        if (at<=previous or at-self._high<.45
            or np.linalg.norm(q-self._origin)<.35):return False
        self._high=at;self._origin=q.copy()
        return True


def _unloaded(job):
    return not (job.engaged or job.contact_sent or job.hold_for_contact or job.finishing
                or job.baseline is not None or job.contact_start is not None
                or getattr(job,'closed',False) or getattr(job,'release_started',False)
                or getattr(job,'partial_baseline',None) is not None)


def allow_offscreen(job,s,q,now_ns):
    """Permit only the high middle of an existing free-space transfer.

    Check the current exposure and live command, not the old 'near' flag.
    The measured global point must agree both with its last wrist-associated
    position and with the same wrist target projected into the global image.
    """
    if (q is None or job.target is None or not _unloaded(job)
        or not getattr(job.arm,'dispatched',False) or getattr(job,'scanning',False)
        or s.face is not None or s.cam is not job.d.cam or not s.live()
        or getattr(s,'contact_occluded',False) or not 0<=now_ns-s.wrist.ns<230_000_000
        or job.vision_lost is None or not 0<=now_ns*1.e-9-job.vision_lost<=3.5):
        return False
    saved=getattr(job,'_wrist_scene_pair',None)
    scene=getattr(s,'scene',None)
    f=getattr(s,'forecast',None)
    if (not saved or saved[0] is not s.cam or scene is None or s.point is None or f is None
        or not f.observed or f.stamp_ns!=scene.ns or not 0<=scene.age<.23
        or not 0<=now_ns-scene.ns<230_000_000 or not 0<scene.ns-saved[1]<=3_750_000_000
        or not f.confidence>=.50 or not f.uncertainty_px<=6.
        or not np.linalg.norm(s.point-saved[2])<=3.):return False
    if not job.occupied and not job.grip_ready():return False
    if np.shape(q)!=(7,) or not np.isfinite(q).all():return False
    target=job.target
    if getattr(target,'recenter_only',False):return False
    p,_=tip_pose(q,job.cfg)
    cmd=job.arm.commanded_tip()
    if (not np.isfinite([p,cmd,target.xyz]).all() or
        min(p[2],cmd[2])-max(target.xyz[2],job.cfg['face_z_mm'])<35.):return False
    from registration import project
    from transfer import CAM
    from .scene_registration import offset
    px=project(CAM,np.asarray(target.xyz)[None])[0]+offset(job.cfg)
    if not np.linalg.norm(px-s.point)<8.:return False
    # Far above the plate, wrist pitch can move the entire object off
    # sensor, behind the fingers or outside the reliable central region.
    forecast=target.predict(q,s.wrist.image.shape)
    if forecast is None:return False
    x,y=forecast.center
    if not np.isfinite([x,y]).all():return False
    return bool(x<660. or x>1260. or y<190. or y>890.
                or (780.<x<1100. and 190.<=y<540.))


def pull_view(job,t,p,r,now_ns):
    """Observation only. Preview a reachable branch down to the grasp plane.

    The virtual destination is displaced by the full grasp stand-off. The
    existing route_to_view checks both wrist headings, the complete sweep,
    and descent feasibility. Its preview endpoint is never dispatched.
    """
    if not job.occupied or not _unloaded(job) or job.effort is None:return None
    shot=job.tr.latest
    f=getattr(shot,'face',None)
    if (not shot or not shot.live() or shot.cam is not job.d.cam or not f
        or not getattr(f,'plugged',False) or getattr(f,'recenter_only',False)
        or getattr(f,'measured_marks',0)!=4 or getattr(shot,'contact_occluded',False)
        or not 0<=now_ns-shot.wrist.ns<220_000_000 or not f.confidence>=.55
        or t.slot or not np.isfinite(t.xyz).all()):return None
    a,b,gap,yaw,tilt=errors(t,p,r,job.cfg)
    n=axes(t)[:,2]
    if (not np.isfinite([a,b,gap,yaw,tilt]).all() or n[2]<.96
        or not 28.<=gap<=100. or math.hypot(a,b)>60.
        or (abs(yaw)<math.radians(20.) and tilt<math.radians(8.))
        or min(p[2],job.arm.commanded_tip()[2])-max(t.xyz[2],job.cfg['face_z_mm'])<26.):
        return None
    from .approach_pose import ViewGoal
    height=job.cfg['grasp_height_mm']
    return ViewGoal(t.xyz+n*(height+2.),n.copy(),float(t.angle),10.,2.,'grasp_observation')


def pull_options(job,t,p,r,options):
    """Avoid replaying a large-error view as a succession of tiny MoveJs."""
    if not job.occupied or not _unloaded(job):return options
    a,b,gap,yaw,tilt=errors(t,p,r,job.cfg)
    if gap<26. or (math.hypot(a,b)<12. and tilt<.12 and abs(yaw)<.20):return options
    kept=[opt for opt in options if not opt[3] or np.linalg.norm(opt[1]-p)>2.
          or np.linalg.norm(opt[2]-r)>.032]
    return kept or options
