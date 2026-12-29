"""Smooth a redundant joint near its bound during a high, non-contact MoveL.

A clamped IK coordinate can change its slope abruptly at the margin. Retiming
the entire joint spline from that local jerk slows the rest of the path too.
Fit a monotone progress curve only for the saturated coordinate and solve the
remaining six joints against the original TCP line. Any failed check leaves
the original, already validated route in place.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import nnls
from scipy.special import comb
from scipy.spatial.transform import Rotation

from transfer import OBS
from ..rev123_path import DT, RobotunePath
from .path_safety import verify_usb_trace


def _basis(u,order=12):
    # Each column is an endpoint-preserving monotone Bernstein tail.
    k=np.arange(order+1)
    z=u[:,None]
    rows=comb(order,k)*z**k*(1.-z)**(order-k)
    return np.cumsum(rows[:,::-1],axis=1)[:,::-1][:,1:]


def _lift(engine,tool,nodes,u,t,axis,reference):
    # Start from the original branch at equal progress. Only the one
    # redundant coordinate is prescribed. No joint is clipped after IK.
    q=np.column_stack([np.interp(t,u,a) for a in nodes.T])
    prior=q.copy()
    values=nodes[:,axis]
    shift=values[-1]-values[0]
    normalized=(values-values[0])/shift
    if normalized.min()<-.01 or normalized.max()>1.01:return None
    matrix=_basis(u)
    weights=nnls(np.vstack([matrix,np.full(matrix.shape[1],10.)]),
                 np.r_[normalized,10.])[0]
    if weights.sum()<.1:return None
    q[:,axis]=values[0]+shift*(_basis(t)@(weights/weights.sum()))
    free=np.arange(7)!=axis
    offsets=np.vstack([np.zeros(7),np.eye(7)[free]*1.e-6])
    for _ in range(4):
        pose=engine.batch_fk((q[:,None,:]+offsets).reshape(-1,7),OBS,tool).reshape(-1,7,12)
        residual=reference-pose[:,0]
        if np.max(abs(residual))<1.e-9:break
        jac=(pose[:,1:]-pose[:,:1])*1.e6
        update=np.linalg.solve(jac@jac.transpose(0,2,1),jac@residual[...,None])[...,0]
        if not np.isfinite(update).all() or np.max(abs(update))>.04:return None
        q[:,free]+=update
    q[[0,-1]]=nodes[[0,-1]]
    if np.max(abs(q-prior))>math.radians(1.5):return None
    return q


def _candidate(original,nodes,engine,tool,velocity,limit,cfg,margin):
    if (original.kind!='MoveL' or original.axis is not None or not original.spline
        or original.duration<5. or not 250<=len(nodes)<=6500
        or np.max(abs(original.measured_start-original.start))>math.radians(.50)):
        return None
    live=cfg.get('_live_face')
    surface=max(float(cfg['face_z_mm']),float(live[2]) if live is not None else -np.inf)
    if not np.isfinite(surface) or original.lowest_tip<surface+18.:return None
    param=engine.params()
    lo=param['lo']+np.maximum(-OBS,0.)
    hi=param['hi']-np.maximum(OBS,0.)
    end_margin=np.minimum(nodes[-1]-lo,hi-nodes[-1])
    axis=int(np.argmin(end_margin))
    if (abs(end_margin[axis]-margin)>1.e-5 or
        abs(nodes[0,axis]-nodes[-1,axis])<math.radians(.50)):return None
    poses=engine.batch_fk(nodes,OBS,tool)
    start=poses[0,:3]
    chord=poses[-1,:3]-start
    length=np.linalg.norm(chord)
    if not .006<=length<=.09:return None
    u=((poses[:,:3]-start)@chord)/(length*length)
    if np.min(np.diff(u))<0. or np.max(np.linalg.norm(
            poses[:,:3]-start-u[:,None]*chord,axis=1))>2.e-5:return None
    # FK stores the three rotation columns as consecutive vectors.
    rotations=Rotation.from_matrix(poses[[0,-1],3:].reshape(-1,3,3))
    arc=(rotations[1]*rotations[0].inv()).as_rotvec()
    turn=float(np.linalg.norm(arc))
    if turn>math.radians(50.):return None
    def orient(fraction):
        return Rotation.from_rotvec(fraction[:,None]*arc)*rotations[0]
    duration=max(.60,1.95*length/limit,2.0*turn/.50,math.sqrt(6.0*length/.35),
                 1.95*np.max(abs(original.goal-original.start))/velocity)
    if duration>.70*original.duration or duration>8.:return None
    x=np.linspace(0.,1.,max(96,math.ceil(duration/DT))+1)
    t=x**3*(10.+x*(-15.+6.*x))
    reference=np.column_stack((start+t[:,None]*chord,orient(t).as_matrix().reshape(-1,9)))
    q=_lift(engine,tool,nodes,u,t,axis,reference)
    if q is None or np.any(q<lo+margin-1.e-9) or np.any(q>hi-margin+1.e-9):return None
    distances=None if live is None else np.linalg.norm(reference[:,:3]*1000.+[0.,0.,26.]-live,axis=1)
    route=RobotunePath(q,original.measured_start,velocity,'MoveL',protect=True,
                       minimum=duration,distances=distances,c3=True)
    if (route.duration>=.85*original.duration or not np.array_equal(route.start,original.start)
        or not np.array_equal(route.goal,original.goal)
        or not np.array_equal(route.limits,original.limits)
        or np.any(route.peaks>route.limits*(1.+1.e-8))):return None
    # Verify the executed spline at the drive ticks and intervening half ticks.
    curve,rate=route.spline
    samples=curve(np.linspace(0.,route.duration*rate,2*len(route.samples)-1))
    if not np.isfinite(samples).all():return None
    pose=engine.batch_fk(samples,OBS,tool)
    if not np.isfinite(pose).all():return None
    points=pose[:,:3]
    fraction=((points-start)@chord)/(length*length)
    residual=points-start-np.clip(fraction,0.,1.)[:,None]*chord
    actual=Rotation.from_matrix(pose[:,3:].reshape(-1,3,3))
    angular_error=(actual*orient(fraction).inv()).magnitude()
    dt=DT/2
    speed=np.diff(points,axis=0)/dt
    spin=(actual[1:]*actual[:-1].inv()).as_rotvec()/dt
    if (np.max(np.linalg.norm(residual,axis=1))>2.e-5 or angular_error.max()>.0002
        or np.min(np.diff(fraction))*length<-1.e-7
        or np.max(np.linalg.norm(speed,axis=1))>limit+1.e-7
        or np.max(np.linalg.norm(spin,axis=1))>.50
        or np.max(np.linalg.norm(np.diff(speed,axis=0),axis=1))/dt>.50
        or np.max(np.linalg.norm(np.diff(spin,axis=0),axis=1))/dt>2.):return None
    lowest=float(points[:,2].min()*1000.+26.)
    if lowest<surface+18.:return None
    for trace in route.validation_paths():
        verify_usb_trace(trace,'高位直线取景')
    verify_usb_trace(np.degrees(samples),'高位直线取景插值')
    route.lowest_tip=min(original.lowest_tip,lowest)
    route.micro_step=original.micro_step
    route.regulated=original.regulated
    route.original_view_seconds=original.duration
    return route


def prefer_view(original,nodes,engine,tool,velocity,limit,cfg,margin):
    try:
        replacement=_candidate(original,nodes,engine,tool,velocity,limit,cfg,margin)
    except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError):
        replacement=None
    return original if replacement is None else replacement

