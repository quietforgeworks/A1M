"""Plan a single elbow arc, keeping the original contact line and stop.

Only scores alternative joint coordinates for an existing path. Uses
measured command history and a free-motion model, never a force command.
The caller still checks the continuous trajectory and the original interlocks.
"""
import numpy as np
from .axial_posture import _null_direction

_A,_B=[v.ravel().astype(float) for v in np.meshgrid(np.arange(-24,25,3),np.arange(-12,13,3))]
_UP_A,_UP_B=[v.ravel() for v in np.meshgrid(np.arange(-34.,34.1,2),np.arange(-14.,14.1,2))]
_PHASES=(.04,.10,.18,.28,.40,.53,.68,.84,.94,1.)

def options(route,memory,tool,engine,*,pull=False):
    from .stroke_posture import _jacobians,_error,_PLAY
    a_grid,b_grid=(_UP_A,_UP_B) if pull else (_A,_B)
    nominal=int(np.argmin(abs(a_grid)+abs(b_grid)))
    x=route.start
    delta=(route.goal-x)*1000.
    v=_null_direction(engine,x,tool)
    if v is None:return []
    n=route.axis
    J=_jacobians(engine,x if pull else route.goal,tool)[0]
    length=-float(delta@J@n)
    if not (8.<length<15. if pull else 6.5<length<12.):return []
    params=engine.params()
    # Compute both absolute and incremental error. Large disagreement
    # between the warm start and encoder readings invalidates the forecast.
    origin=(route.measured_start-x)*1000.@J
    predicted=-_error(x,memory)[0]@J
    if np.linalg.norm(origin-predicted)>.34:return []
    state=np.broadcast_to(memory,(len(a_grid),5,7))
    end=delta+a_grid[:,None]*v
    bow=b_grid[:,None]*v
    total=np.zeros_like(end)
    prev=np.zeros_like(end)
    positions=[];energy=[]
    # A symmetric arc on the way out. A later maximum on the way in
    # avoids a second posture change just as the connector reaches the lip.
    power=1 if pull else 3
    scale=((power+1)/power)**power*(power+1)
    phases=(.04,.10,.18,.28,.40,.53,.68,.84,1.) if pull else _PHASES
    for t in phases:
        offset=t*end+scale*(t**power)*(1.-t)*bow
        total+=abs(offset-prev)
        state=np.clip(state+(offset-prev)[:,None,:],-_PLAY,_PLAY)
        prev=offset
        error=_error(x+offset*.001,state)
        positions.append(-error@J)
        energy.append(np.linalg.norm(error*params['kp'],axis=1))
    z=np.asarray(positions)@n
    side=np.asarray(positions)-z[:,:,None]*n
    peak=np.max(energy,axis=0)
    joint=np.linalg.norm(total,axis=1)/max(1.e-8,np.linalg.norm(delta))
    cost=total@params['coulomb']/max(1.e-8,abs(delta)@params['coulomb'])
    spring=np.linalg.norm(end*params['kp'],axis=1)/max(1.e-8,np.linalg.norm(delta*params['kp']))
    valid=(joint<=1.30)&(cost<=1.24)&(spring<=1.22)&(peak<=peak[nominal]*1.07)
    forward=np.asarray(phases)[:,None]*length-z
    if pull:
        a=origin-(origin@n)*n
        b=predicted-(predicted@n)*n
        diff=np.maximum(np.linalg.norm(side-a,axis=2),np.linalg.norm(side-b,axis=2))
        drift=diff.max(axis=0)
        if drift[nominal]<.81:return []
        effort=np.linalg.norm((abs(end)+4.*abs(bow))*params['kp'],axis=1)
        valid&=((drift<drift[nominal]-.11)&(drift<.8)&(peak<=peak[nominal]*1.025)
             &(effort<=effort[nominal]*2.12)&(np.min(np.diff(forward,axis=0),axis=0)>.02)
             &(forward[0]+min(a0@n for a0 in (origin,predicted))>-.02)
             &(forward[-1]+min(a0@n for a0 in (origin,predicted))>9.7))
        price=drift+.20*diff.mean(axis=0)+.06*cost+.08*abs(z[-1]-min(a0@n for a0 in (origin,predicted)))
    else:
        cross=np.linalg.norm(side[-1],axis=1)
        at=int(np.argmin(abs(np.array(phases)-(1.-5.5/length))))
        drift=np.linalg.norm(side[at:]-side[at],axis=2).max(axis=0)
        if not .30<z[-1,nominal]<2.:return []
        valid&=((z[-1]>.045)&(z[-1]<z[-1,nominal]-.10)&(cross<=cross[nominal]+.18)&(drift<.36)
               &(np.min(np.diff(forward,axis=0),axis=0)>-.015)&(energy[-1]<=energy[-1][nominal]))
        price=abs(z[-1]-.075)+.19*drift+.12*cross+.035*cost
    ix=np.flatnonzero(valid)
    return [(v,dict(a_mrad=float(a_grid[i]),b_mrad=float(b_grid[i]),power=power,
        predicted_before_mm=float(z[-1,nominal]),predicted_after_mm=float(z[-1,i]),
        prior_drift_mm=float(drift[nominal]),drift_mm=float(drift[i]),
        spring_ratio=float(energy[-1][i]/max(1.e-9,energy[-1][nominal])),work_ratio=float(cost[i])))
        for i in ix[np.argsort(price[ix])[:4]]]

