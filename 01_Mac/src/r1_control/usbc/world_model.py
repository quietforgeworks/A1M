"""Shared metric workcell model. All geometry is in mm in the workbench base.

The planner receives only timestamp-matched calibrated wrist observations or
a high observation hint. No display interpolation, held picture or predicted
point is an insertion, engagement or release observation.
"""
from dataclasses import dataclass,replace
import math
import time
import numpy as np
from .alignment import axes
from .geometry_usb import delta,profile
from .shell_model import _local

@dataclass(frozen=True)
class Pose:
    stamp:int
    center:np.ndarray
    long:np.ndarray
    normal:np.ndarray
    confidence:float
    source:str
    count:int=1
    sigma:float=0.

    @property
    def basis(self):
        return np.column_stack((self.long,np.cross(self.normal,self.long),self.normal))

def normalized(v):
    return v/max(1.e-12,float(np.linalg.norm(v)))

def pose_of(t,stamp,quality=1.,source='marks'):
    basis=axes(t)
    if not (basis.shape==(3,3) and np.isfinite(basis).all() and
            np.shape(t.xyz)==(3,) and np.isfinite(t.xyz).all() and
            basis[2,2]>.78 and np.linalg.det(basis)>.995 and stamp>0):return None
    return Pose(stamp,t.xyz.copy(),basis[:,0].copy(),basis[:,2].copy(),float(quality),source)

class WorldTrack:
    """One real target and a separate candidate. An unrelated impulse has no authority."""
    def __init__(self):
        self.current=None
        self.unconfirmed=None
        self.filter=None
        self.rejected=0
        self.relocations=0

    def reset(self,raw):
        from .motion_filter import MotionFilter,pack,noise
        self.current=raw;self.unconfirmed=None
        self.filter=MotionFilter(pack(raw,None),noise(raw))
        return raw

    def push(self,raw):
        from .motion_filter import pack,noise
        old=self.current
        if raw is None:return None
        if old is None:return self.reset(raw)
        if raw.stamp<old.stamp:return None
        if raw.stamp==old.stamp:return old
        dt=(raw.stamp-old.stamp)*1.e-9
        if dt>=.40:return self.reset(raw)
        measured=pack(raw,self.filter.value[3]/16.5)
        change=measured-self.filter.value
        step=float(np.linalg.norm(change[:3]))
        # A point outside even the moving hypothesis becomes a new
        # candidate. Do not chase it, draw through it, or change the goal.
        expected=self.filter.speed[:3]*dt
        bound=max(1.65,12.*dt+float(np.linalg.norm(expected))+.5*720.*dt**2)
        filtered=None
        if (step<=bound and abs(raw.long@old.long)>.985 and old.normal@raw.normal>.996):
            filtered=self.filter.update(measured,dt,noise(raw))
        if filtered is None:
            self.rejected+=1
            other=self.unconfirmed;self.unconfirmed=raw
            if (other is None or not 0<raw.stamp-other.stamp<145_000_000
                or np.linalg.norm(other.center-raw.center)>min(8.,max(1.5,step*.45))
                or abs(other.long@raw.long)<.995 or other.normal@raw.normal<.997):return None
            self.relocations+=1
            axis=raw.long if raw.long@old.long>=0 else -raw.long
            return self.reset(replace(raw,long=axis,count=2,sigma=max(step,.51)))
        self.unconfirmed=None
        x,y=filtered[4:6]/16.5
        n=normalized(np.array([x,y,math.sqrt(max(0.,1.-x*x-y*y))]))
        angle=filtered[3]/16.5
        long=np.array([math.cos(angle),math.sin(angle),0.])
        long=normalized(long-n*float(long@n))
        if long@old.long<0:long=-long
        sigma=max(float(np.linalg.norm(self.filter.sigma[:2])),
                  .58*old.sigma+.42*step)
        self.current=Pose(raw.stamp,filtered[:3],long,n,raw.confidence,raw.source,old.count+1,sigma)
        return self.current

def filtered_goal(t,accepted,stamp,tip):
    """Only reduce lateral free-space jitter. Never alter measured height."""
    if (accepted is None or accepted.stamp!=stamp or accepted.count<3 or
        accepted.sigma>.48 or accepted.confidence<.64 or accepted.source not in ('marks','rim')
        or getattr(t,'recenter_only',False) or getattr(t,'registration_mm',None) is not None):
        return t
    B=axes(t)
    if abs(B[:,0]@accepted.long)<.9998 or B[:,2]@accepted.normal<.9998:return t
    gap=float((tip-t.xyz)@B[:,2])
    if not 6.5<gap<55.:return t
    e=accepted.center-t.xyz
    lateral=e-B[:,2]*(e@B[:,2])
    size=float(np.linalg.norm(lateral))
    if not .008<size<.52:return t
    # Preserve the instantaneous direction toward the port. No correction
    # if the time-coherent estimate would move a previously good axis.
    d=B[:,:2].T@(tip-t.xyz)
    c=B[:,:2].T@lateral
    c[abs(d)<.25]=0.
    a=B[:,:2]@c
    if not np.linalg.norm(a)>.006:return t
    offset=a*min(.72,.13/np.linalg.norm(a))
    from copy import copy
    result=copy(t)
    result.points=t.points.copy()+offset
    result.xyz=t.xyz.copy()+offset
    return result

@dataclass(frozen=True)
class WorkspaceSample:
    camera:int
    generation:int
    stamp:int
    q:np.ndarray
    target:Pose|None
    tip:np.ndarray
    hand:np.ndarray
    plug:np.ndarray
    pad:np.ndarray
    axes:np.ndarray
    distance:float
    estimated:bool
    held:bool
    extracting:bool
    marker_vectors:np.ndarray|None=None
    # Read-only rendering inputs. Control uses only target, never these.
    display_measurement:Pose|None=None
    display_relative:object|None=None
    display_epoch:int=0
    display_lock:tuple|None=None
    display_sleeve:object|None=None

def geometry(p,r,cfg,raw=None):
    """Separate transforms for tool, fingers and the held end of the cable."""
    forward,section=_local(r,cfg)
    basis=np.column_stack((section,-forward))
    hand=np.column_stack((r[:,2],r[:,1],-r[:,0]))
    if raw is None:raw=p
    # Fixed jaw plane in tool coordinates. A change in tip extension changes
    # the finger-to-shoulder distance, not the FK location of the fingers.
    # The fixture's drawing datum is x=137 mm in the Dex1 base. The
    # taught tip cross offset belongs to the cable, not the fingers.
    offsets=np.array([cfg['tip_mm']-137.,cfg['tip_side_mm'],cfg['tip_cross_mm']])
    pad=raw-r@offsets
    return basis,pad,hand

def matched_sample(shot,q,target,tip,r,cfg,*,raw=None,extracting=False):
    f=shot.face;w=shot.wrist
    if (q is None or np.shape(q)!=(7,) or not np.isfinite(q).all() or
        not 0<=w.age<.23 or not f or getattr(f,'recenter_only',False)
        or getattr(shot.seat,'obstructed',False)):return None
    source=('housing' if getattr(f,'housing',None) is not None else
            'outline' if getattr(f,'outline_only',False) else
            'rim' if hasattr(target,'registration_mm') or getattr(f,'rim',None) is not None else 'marks')
    quality=getattr(f,'confidence',.7) or .7
    pose=pose_of(target,int(w.ns),quality,source)
    if pose is None:return None
    plug,pad,hand=geometry(tip,r,cfg,raw)
    if (not np.isfinite([*tip,*pad,*plug.T.flat]).all() or np.linalg.det(plug)<.99):return None
    distance=float(np.linalg.norm(tip-pose.center))
    hidden=getattr(shot.seat,'hidden',False) or getattr(shot,'held',None) is None
    return WorkspaceSample(id(shot.cam),getattr(w,'generation',0),int(w.ns),
         np.asarray(q).copy(),pose,tip.copy(),r.copy(),plug,pad,hand,distance,
         bool(hidden or source in ('housing','outline')),not hidden,extracting,
         (target.points[:4]-target.xyz).copy())

def update(job,shot,q,t,tip,r,raw=None,*,extracting=False):
    """Called from the single task writer, with exposure-matched FK."""
    tracker=getattr(job,'tr',None)
    if not hasattr(tracker,'world_sample') or t is None or shot is None:return None
    try:
        sample=matched_sample(shot,q,t,tip,r,job.cfg,raw=raw,extracting=extracting)
        if sample is None:return None
        key=(sample.camera,sample.generation)
        if getattr(job,'_world_key',None)!=key:
            job._world_key=key
            from .body_shape import ShellTrack
            job._world_track=WorldTrack()
            job._shell_track=ShellTrack()
            tracker.body_preview=None
        pose=sample.target
        try:
            import cv2 as cv
            from .body_shape import observe
            pose=observe(job,shot,sample,t)
        except (cv.error,np.linalg.LinAlgError,ValueError,TypeError,AttributeError,IndexError,FloatingPointError):
            # An auxiliary scan cannot invalidate a timestamped metric face.
            pass
        accepted=job._world_track.push(pose)
        if accepted is not None:
            relative=getattr(job,'relative_reading',None)
            if getattr(relative,'stamp_ns',None)!=sample.stamp:relative=None
            lock=getattr(job,'fixed_grip',None)
            reference=None
            sleeve=None
            if (lock is not None and getattr(lock,'camera',None) is shot.cam
                    and getattr(lock,'generation',None)==sample.generation
                    and job.cfg.get('_fixed_tip') and not getattr(job,'grip_reseat_required',False)
                    and 0<getattr(lock,'stamp',0)<=sample.stamp):
                reference=(lock.stamp,lock.opening)
                slip=getattr(job,'grip_slip',None)
                if (getattr(slip,'status','') in ('stable','shift') and slip.confidence>=.65
                        and 0<=sample.stamp-slip.stamp_ns<150_000_000
                        and not getattr(shot,'contact_occluded',False)
                        and not getattr(shot,'occupied',False)):
                    sleeve=getattr(shot,'sleeve',None)
            tracker.world_sample=replace(sample,target=accepted,display_measurement=sample.target,
                display_relative=relative,display_epoch=getattr(tracker,'model_epoch',0),
                display_lock=reference,display_sleeve=sleeve)
        return accepted
    except (ValueError,FloatingPointError,TypeError,AttributeError,KeyError,IndexError):
        return None

def exposure_angles(job,shot,nominal):
    # Only unambiguous wrist observations in the validated transition zone.
    from .calibration_fusion import transition_pose,transition_reset
    if (nominal is None or not getattr(shot.wrist,'wrist_pts',False)
        or getattr(job,'effort',None) is None or not job.free_observation()
        or job.rolling_entry or job.entry_stamp is not None or job.near
        or getattr(shot,'contact_occluded',False) or shot.face is None
        or getattr(shot.face,'recenter_only',False) or shot.cam is not job.d.cam
        or not 0<=shot.wrist.age<.23):return transition_reset(job,shot,nominal)
    f=shot.face
    if (getattr(f,'measured_marks',0)!=4 or getattr(f,'edge',None) is not None or
        not getattr(f,'slot',False) or getattr(f,'inferred',True) or getattr(f,'radius',1.)>=.70
        or not getattr(job,'target',None) or np.shape(f.corners)!=(4,2)):
        return transition_reset(job,shot,nominal)
    from .geometry_usb import tip_pose
    p,_=tip_pose(nominal,job.cfg)
    gap=float((p-job.target.xyz)@axes(job.target)[:,2])
    if not 18.<gap<45.:return transition_reset(job,shot,nominal)
    row=float(np.mean(np.asarray(f.corners)[:,1]))
    return transition_pose(job,shot,nominal,row,gap)
