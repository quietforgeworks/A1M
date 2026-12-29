"""Bounded resampling of the free lift after verified release or extraction.

A seven-axis solver can choose a slightly different redundant elbow position
on adjacent IK knots. Treating the resulting jerk spike as a physical corner
retimes the entire straight line. Fit the joint branch as a function of height,
preserving both exact endpoints. Accept only after verifying the full FK
trajectory, derivative limits, and both swept envelopes. Never for insertion.
"""
import math
import numpy as np
from transfer import OBS
from ..rev123_path import RobotunePath,DT

def candidate(nodes,measured,engine,tool,velocity,limit,opening,*,pull_axis=None):
    q=np.asarray(nodes,float)
    if (q.ndim!=2 or q.shape[1]!=7 or not 120<=len(q)<=3200 or not np.isfinite(q).all()
        or not .0001<limit<=.10 or not .001<velocity<=2.):return None
    if pull_axis is None:
        if not .30<opening<.65:return None
        axis=np.array([0.,0.,1.])
    else:
        axis=np.asarray(pull_axis,float)
        if (not .009<opening<.18 or axis.shape!=(3,) or not np.isfinite(axis).all()
            or axis[2]<.96 or abs(np.linalg.norm(axis)-1.)>1.e-6):return None
    values=engine.batch_fk(q,OBS,tool)
    if not np.isfinite(values).all():return None
    start=values[0]
    shift=values[:,:3]-start[:3]
    dz=shift@axis
    h=float(dz[-1])
    turn=float(np.max(np.linalg.norm(values[:,3:]-start[3:],axis=1)))
    if (not .006<h<=.056 or np.min(np.diff(dz))<-.000003
        or np.max(np.linalg.norm(shift-dz[:,None]*axis,axis=1))>4.e-5
        or turn>(.13 if pull_axis is not None else .00042)):return None
    u=dz/h
    def design(t,order):
        return (t*(1.-t))[:,None]*np.polynomial.chebyshev.chebvander(2.*t-1.,order)
    def line(t):return q[0]+t[:,None]*(q[-1]-q[0])
    for degree in (7,12,15,18):
        m=design(u,degree)
        coefficients,_,rank,_=np.linalg.lstsq(m,q-line(u),rcond=None)
        if rank==degree+1 and np.max(abs(m@coefficients+line(u)-q))<=.0035:break
    else:return None
    # Keep the original TCP speed and a conservative acceleration even for
    # high user speed settings. The regular path builder enforces rev488.
    minimum=max(.55,1.90*h/min(limit,.065),math.sqrt(5.9*h/.35),
                1.90*np.max(abs(q[-1]-q[0]))/velocity)
    n=max(18,math.ceil(minimum/DT))
    if n>1250:return None
    x=np.linspace(0.,1.,n+1)
    t=x**3*(10.+x*(-15.+6.*x))
    knots=line(t)+design(t,degree)@coefficients
    knots[0]=q[0];knots[-1]=q[-1]
    path=RobotunePath(knots,measured,velocity,'MoveL',protect=True,minimum=minimum)
    if path.duration>=.9*DT*(len(q)-1):return None
    pose=engine.batch_fk(path.samples[:,0],OBS,tool)
    speed=np.diff(pose[:,:3],axis=0)/DT
    accel=np.diff(speed,axis=0)/DT
    change=pose[:,:3]-start[:3]
    if np.max(np.linalg.norm(np.diff(pose[:,3:],axis=0),axis=1))>math.sqrt(2.)*.50*DT:return None
    if turn>.00042:
        position=(change@axis)/h
        original=np.column_stack([np.interp(position,u,c) for c in values[:,3:].T])
        if np.max(np.linalg.norm(pose[:,3:]-original,axis=1))>.00038:return None
    elif np.max(abs(pose[:,3:]-start[3:]))>.0003:return None
    if (not np.isfinite(pose).all() or
        np.max(np.linalg.norm(change-(change@axis)[:,None]*axis,axis=1))>4.e-5 or
        np.min(speed@axis)<-.00005 or np.max(np.linalg.norm(speed,axis=1))>limit+1.e-6 or
        np.max(np.linalg.norm(accel,axis=1))>.50 or
        np.max(abs(pose[-1]-values[-1]))>1.e-8):return None
    from .exit_pose import check
    from .path_safety import verify_usb_trace
    for arc in path.validation_paths():verify_usb_trace(arc,'松爪抬手')
    check(path,engine,tool,opening,pull_axis=pull_axis)
    return path
