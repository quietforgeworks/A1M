"""Peripheral detections authorise a better view only. No insertion references here."""
from __future__ import annotations
import math
import numpy as np
from scipy.spatial.transform import Rotation
import wrist
from .geometry_usb import camera,tip_pose,tool_offset,top
from .cartesian import Unreachable

def direction(center,shape):
    """A bearing in the calibrated sensor frame. Do not invert the folded outer polynomial."""
    K=wrist.K.copy();K[:2]*=shape[1]/640.
    xy=(np.asarray(center,float)-K[:2,2])/K.diagonal()[:2]
    if xy.shape!=(2,) or not np.isfinite(xy).all():return None
    rd=float(np.linalg.norm(xy))
    if rd<=1.e-8:return np.array([0.,0.,1.]),rd
    # Outside this zone only the azimuth is trusted. The magnitude below
    # bounds the yaw/pitch correction and is never used to estimate range.
    if rd<=1.10:
        from .wrist_lens import rays
        solved=rays(np.asarray(center)[None,:],K,wrist.D)
        if solved is None:return None
        ray=np.r_[solved[0],1.]
    else:ray=np.r_[xy/rd,1.]
    return ray/np.linalg.norm(ray),rd

def aim_options(q,p,r,face,cfg,shape):
    """Bounded MoveL candidates around the wrist optical centre at nondecreasing height."""
    ray=direction(face.center,shape)
    if ray is None:return []
    unit,rd=ray
    C,_=camera(q,shape)
    origin=C[:3,3]
    measured=C[:3,:3]@unit
    offset=wrist.A[:3,3]-tool_offset(cfg)
    # Keep the aperture below the sleeve in the next image.
    desired=np.array([0.,.145,1.]);desired/=np.linalg.norm(desired)
    current=r@wrist.A[:3,:3]
    goal_ray=current@desired
    axis=np.cross(goal_ray,measured)
    sine=np.linalg.norm(axis)
    if sine<1.e-6:return []
    axis/=sine
    arc=math.atan2(sine,goal_ray@measured)
    if arc<.20:return []
    angle=min(np.deg2rad(12.),arc*.65)
    # When the target is in the invertible zone, prefer a small level
    # translation to keep the wrist facing down. Stay in the same IK branch.
    options=[]
    z=cfg['face_z_mm']
    if rd<=1.10 and max(measured[2],goal_ray[2])<-.30:
        depth=(z-origin[2])/measured[2]
        if 55.<depth<340.:
            estimate=origin+depth*measured
            offset_xy=estimate-(p+r@offset+(z-(p+r@offset)[2])/goal_ray[2]*goal_ray)
            offset_xy[2]=0.
            length=np.linalg.norm(offset_xy)
            if length>3.:
                for i,span in enumerate((42.,24.,12.)):
                    step=offset_xy*min(.9,span/length)
                    options.append((.45+i*1.1,p+step,r,False))
    for i,scale in enumerate((1.,.70,.4)):
        turn=Rotation.from_rotvec(axis*angle*scale).as_matrix()
        rot=turn@r
        # No sweeping upwards with the connector. Keep the optical centre
        # approximately fixed, even when the depth estimate is unreliable.
        if -rot[2,0]<min(.55,-r[2,0])-.005:continue
        pt=p+r@offset-rot@offset
        pt[2]=max(p[2],pt[2])
        if np.linalg.norm(pt-p)>23.:continue
        # Across a wide depth range the target must move closer to the
        # selected optical ray. Reject a geometrically ambiguous correction.
        scores=[]
        for depth in (65.,130.,235.,340.):
            v=origin+measured*depth-(pt+rot@offset)
            scores.append((rot@wrist.A[:3,:3]@desired)@v/np.linalg.norm(v))
        if min(scores)>np.cos(arc)+.008:
            options.append((.9+i*1.1,pt,rot,False))
    # Rotating about the optical centre may exhaust the wrist range. For
    # non-metric edge cues we can still slide on a level plane without
    # estimating target depth. Every tested ray must get closer to the desired
    # viewing direction across a broad range of distances. Reobserve after
    # every step. Never use these rays as a quantitative socket measurement.
    if rd>.85 and goal_ray[2]<-.30 and measured[2]<-.18:
        tangent=measured-goal_ray*(measured[2]/goal_ray[2])
        tangent[2]=0.
        norm=float(np.linalg.norm(tangent))
        if norm>1.e-6:
            tangent/=norm
            tests=[]
            for scale in (.88,1.,1.22,1.48):
                ray=unit.copy();ray[:2]*=scale
                ray=C[:3,:3]@ray/np.linalg.norm(ray)
                tests.extend((depth*ray,float(ray@goal_ray)) for depth in (65.,130.,235.,340.))
            for i,length in enumerate((24.,14.,8.)):
                step=tangent*length
                if all((v-step)@goal_ray/np.linalg.norm(v-step)>prior+.008 for v,prior in tests):
                    options.append((4.5+i,p+step,r,False))
    return sorted(options,key=lambda item:item[0])

def recenter_if_needed(job,shot,q_at_exposure,p,r):
    from .cartesian_guidance import controller
    face=shot.face
    if face is None or (job.occupied and not getattr(face,'plugged',False)):return False
    weak=bool(getattr(face,'recenter_only',False))
    rd=float(getattr(face,'radius',0.))
    if not weak and rd<.70:
        if rd<.55:
            job.center_history=None
            job.center_attempts=0
        return False
    # Never create a lateral action in contact, during withdrawal or on
    # ambiguous close-range images. Those cases remain with the contact guard.
    if (job.engaged or job.contact_sent or job.hold_for_contact or job.finishing
        or job.baseline is not None or job.contact_start is not None or job.near
        or p[2]-job.cfg['face_z_mm']<33. or q_at_exposure is None
        or not 3<=getattr(face,'measured_marks',0)<=4 or not .40<=getattr(face,'confidence',0.)<=1.
        or not 0<=shot.wrist.age<=.22 or shot.wrist.ns<=0):
        return False
    if not np.isfinite(rd) or not np.isfinite(face.center).all():return False
    if getattr(job,'center_attempts',0)>=5:
        job.status('重新观察充电器','边缘目标未移入可测区，回到双摄定位',.25)
        return False
    stamp=shot.wrist.ns
    previous=getattr(job,'center_history',None)
    job.center_history=(stamp,face.center.copy(),rd)
    if previous is None or not 0<stamp-previous[0]<320_000_000 or np.linalg.norm(previous[1]-face.center)>24.:
        job.status('确认边缘目标','等待下一帧确认标记，暂不下降',.23)
        return True
    p_old,r_old=tip_pose(q_at_exposure,job.cfg)
    if np.linalg.norm(p_old-p)>.8 or Rotation.from_matrix(r_old.T@r).magnitude()>.012:
        job.center_history=None
        return True
    options=aim_options(q_at_exposure,p,r,face,job.cfg,shot.wrist.image.shape)
    if not options:
        job.center_history=None
        job.center_attempts=5
        return False
    job.center_history=None
    job.center_attempts=getattr(job,'center_attempts',0)+1
    job.status("调整观察位置","目标偏向画面边缘，保持高度移正后重新测量",.29)
    job.log('recenter',stamp=stamp,pixel=face.center,radius=rd,
            marks=face.measured_marks,confidence=face.confidence,
            bearing_only=rd>1.10,attempt=job.center_attempts)
    # The old fit may not be reused, even if the first move is interrupted.
    job.fit.clear();job.tr.prediction=None
    job.target=None;job.near=False;job.pending_view=False
    job.entry_stamp=job.approach_sample=None
    controller(job).reset();job.progress.clear()
    job.global_hits=0;job.shift=0;job.found=None
    job.observing=True
    from .seating import SeatHistory
    job.seats=SeatHistory()
    try:
        # Every candidate has transit=False and is independently path-checked.
        job.arm.go(None,None,.84,options=options)
    except Unreachable as exc:
        job.log('recenter_unreachable',reason=str(exc))
        job.center_attempts=5
    return True
