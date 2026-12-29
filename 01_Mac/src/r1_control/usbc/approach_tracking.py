"""Measured end-of-motion correction in the open, unloaded grasp window.

The camera still determines the grasp pose. These functions can only propose
a short MoveL to the existing planner. They cannot authorize a grip or pull.
"""
import math
import numpy as np
from .alignment import axes
from .high_recovery import _unloaded


def grasp_offset(basis, position, reference, goal, center, height):
    """One absolute correction estimated from the most recent measured pose.

    Express the desired displacement in the joint controller's reference
    frame. Limit it to the *interior* of the normal grasp window. Never add
    offsets from previous commands, or correct an already aligned axis.
    """
    if (not np.isfinite([position,reference,goal,center]).all()
        or not np.isfinite(basis).all() or not 11.75<=height<=12.25
        or basis[2,2]<.96 or np.linalg.norm(basis.T@basis-np.eye(3))>.001):
        return None
    tip,cmd,want=(basis.T@(x-center) for x in (position,reference,goal))
    if (not 10.75<tip[2]<14.5 or not 10.75<=cmd[2]<=13.
        or not height-.04<=want[2]<=height+.04
        or np.linalg.norm(want[:2])>.04 or np.linalg.norm(cmd[:2])>1.10
        or np.linalg.norm(tip[:2])>1.9 or np.linalg.norm(cmd-tip)>2.25):
        return None
    bias=cmd-tip
    # A following error has to be in the direction of the desired change.
    mask=(bias*(want-tip)>0.) & (abs(bias)>.18)
    mask[:2]&=abs(tip[:2])>=[.52,.41]
    mask[2]&=tip[2]>13.
    if not np.any(mask):return None
    delta=np.where(mask,.80*bias,0.)
    delta=np.clip(delta,[-.72,-.60,-.95],[.72,.60,0.])
    candidate=want+delta
    if (not 10.75<=candidate[2]<=13. or np.linalg.norm(candidate[:2])>.95
        or np.linalg.norm(cmd-candidate)<.075):return None
    return center+basis@candidate


def open_alignment(job,t,p,options,angles,now):
    if (not job.occupied or not _unloaded(job) or job.effort is None or job.effort.error
        or not options or options[0][3] or getattr(job.arm,'last_tip_report',None) is None
        or max(map(abs,angles))>math.radians(1.) or t.slot):return options
    s=job.tr.latest
    f=getattr(s,'face',None)
    if (not s or not s.live() or s.cam is not job.d.cam or not f
        or not f.plugged or f.recenter_only or f.measured_marks!=4 or f.confidence<.55
        or getattr(s,'contact_occluded',False) or not 0<=now-s.wrist.ns<220_000_000):
        return options
    score,goal,R,_=options[0]
    cmd=job.arm.commanded_tip()
    corrected=grasp_offset(axes(t),p,cmd,goal,t.xyz,job.cfg['grasp_height_mm'])
    if corrected is None:return options
    from .post_safety import inspect_post
    if not inspect_post(s.wrist.image,f):return options
    state=job.arm.read()
    g=state['gripper']
    if (state.get('motion_active',True) or state.get('cartesian_trajectory_active',True)
        or state.get('j2_blocked',False) or any(not abs(j['dq_rad_s'])<=.04 for j in state['joints'])
        or not g.get('active') or g.get('mode')!=1 or g.get('grasping') or g.get('torque_limited')
        or not g.get('opening',0.)>=job.cfg['grasp_open_pct']/100.-.01):
        return options
    job.log('grasp_follow',position=p,reference=cmd,original=goal,corrected=corrected,stamp=s.wrist.ns)
    # Retain the compliant approach, full trajectory, joint and path checks.
    # A failed small correction beside the connector must not turn the wrist.
    return [(score,corrected,R,False)]
