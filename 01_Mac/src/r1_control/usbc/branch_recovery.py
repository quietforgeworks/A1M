"""Local, bounded curved paths for an otherwise singular high transfer.

The lightweight samples only rank possible paths. Actual samples must pass
the native joint, speed, singularity, collision and USB tip checks before
use. This code has no trajectory writer or contact authority.
"""
from dataclasses import replace
import numpy as np
from functools import lru_cache
import math
from transfer import OBS
from .geometry_usb import tip_pose
from .path_safety import verify_usb_trace
from ..rev123_path import RobotunePath

@lru_cache(None)
def _search():
    # Sign-symmetric Halton grid. These offsets are never absolute robot poses.
    def radical(k,b):
        y=0.;u=1./b
        while k:
            k,d=divmod(k,b)
            y+=u*d
            u/=b
        return y
    raw=np.array([[radical(k,b) for b in (2,3,5,7,11,13,17)] for k in range(1,97)])*2.-1.
    out=np.vstack((raw,-raw))*np.radians([15,31,48,31,36,19,23])
    u=np.linspace(0.,1.,19)[None,:,None]
    return out,u

def _rank(engine,q0,q1,tool,spec,cfg):
    bends,u=_search()
    params=engine.params()
    lo=params['lo']+np.maximum(-OBS,0.)+math.radians(2.05)
    hi=params['hi']-np.maximum(OBS,0.)-math.radians(2.05)
    poses=q0+(q1-q0)*u+4*u*(1-u)*bends[:,None,:]
    legal=((poses>lo)&(poses<hi)).all(axis=(1,2))
    q=poses[legal]
    if not len(q):return []
    frames=engine.batch_fk(q.reshape((-1,7)),OBS,tool).reshape(q.shape[:2]+(12,))
    xyz=frames[:,:,:3]*1000.+[0.,0.,26.]
    d=xyz-spec.center
    g=d@spec.normal
    x=np.linalg.norm(d-g[:,:,None]*spec.normal,axis=2)
    length=np.sum(np.linalg.norm(np.diff(xyz,axis=1),axis=2),axis=1)
    valid=((xyz[:,:,2]>cfg['face_z_mm']+6.).all(1)&(xyz[:,:,2]<480.).all(1)&
           (g>=6.).all(1)& ~((g<18.)&(x>24.)).any(1)&(length<385.))
    selected=bends[legal]
    risk=length+34.*np.linalg.norm(selected,axis=1)
    return [selected[i] for i in np.argsort(risk) if valid[i]][:12]

def _detour(engine,q,q0,goal,tool,spec,cfg,cap,poll):
    from .approach_pose import route_clear
    import clearance as cl
    profile=engine.joint(q0,goal,cap,.32)
    j=int(np.argmax(abs(goal-q0)))
    if abs(goal[j]-q0[j])<1.e-5:return None
    u=np.clip((profile[:,j]-q0[j])/(goal[j]-q0[j]),0.,1.)
    for bend in _rank(engine,q0,goal,tool,spec,cfg):
        poll()
        line=profile+np.outer(4.*u*(1.-u),bend)
        line[0]=q0;line[-1]=goal
        if engine.path_check(line,OBS):continue
        xyz=engine.batch_fk(line,OBS,tool)[:,:3]*1000.+[0.,0.,26.]
        lengths=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
        if lengths.sum()>400.:continue
        try:
            route=RobotunePath(line,np.radians(q),cap,'MoveJ/curve',protect=True,
                               distances=np.linalg.norm(xyz-spec.center,axis=1))
            if route.duration>max(6.,len(line)*.022):continue
            for path in route.validation_paths():verify_usb_trace(path,'高位转场')
            if not route_clear(route,spec,cfg,tool):continue
            sent=route.samples[:,0]
            pts=engine.batch_fk(sent,OBS,tool)[:,:3]*1000.+[0,0,26]
            if (np.linalg.norm(np.diff(pts,axis=0),axis=1).max()>1.75
                or np.max(pts[:,2])>480.):continue
            for bias in (0.,OBS):
                sweep=cl.sweep(sent+bias,6.,stride=max(1,len(sent)//95),
                               env={k:cl.ENV[k] for k in ('desk','left')})
                if any(sweep[k][0]<=mm for k,mm in (('self',7.),('shoulder',4.),('desk',8.),('left',30.))):
                    raise ValueError('转场空间不足')
            route.lowest_tip=min(float(pts[:,2].min()),float(tip_pose(q,cfg)[0][2]))
            return route
        except (RuntimeError,ValueError):continue
    return None

def alternative(spec,q,command,cfg,cap,poll,original):
    from .cartesian import tool_frame
    from .approach_pose import geometry_core,solutions,pose_at,MARGIN
    engine=geometry_core();tool=tool_frame(cfg)
    q0=np.radians(command)
    tip,r=tip_pose(q,cfg)
    if (tip[2]-max(spec.center[2],cfg['face_z_mm'])<24. or
            spec.normal[2]<.98 or not np.isfinite(tip).all()):return None
    choices=[(spec,original)]
    if not original and 8.5<=spec.height<=13. and spec.normal[2]>.998:
        # This is only a preview for a better camera pose. Never rewrite
        # the measured slot angle or use the adjusted angle for a stroke.
        for sign in (-1.,1.):
            rotated=replace(spec,angle=spec.angle+math.radians(.85*sign),height=8.5)
            tries=solutions(rotated,q,command,cfg,cap,poll)
            if tries:choices.append((rotated,tries))
    for item,candidates in choices:
        for cost,pre,end,R,hover in candidates[:3]:
            poll()
            try:
                check=engine.line(pre,OBS,tool,pose_at(item.center-item.normal*item.depth,R),
                                  MARGIN,min(cap,.14),.035,.50,.15)
                if np.max(abs(check[-1]-end))>.15:continue
                verify_usb_trace(np.degrees(check),'插入可达性预览')
                route=_detour(engine,q,q0,pre,tool,item,cfg,cap,poll)
                if route is not None:return route,hover,R,len(candidates)
            except (ValueError,RuntimeError):continue
    return None
