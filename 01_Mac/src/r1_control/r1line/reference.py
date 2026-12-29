"""Fixed-attitude, finite command-frame references for position-mode drives.

The feedback loop measures response and rejects faults. No state estimate is
integrated into another segment. Reverse motion uses the forward path in reverse.
"""
from __future__ import annotations
import math
import numpy as np
from .core import norm,rotation_error,smooth,vec


def _coefficients(nodes):
    """Quintic Hermite spans sharing position, velocity and acceleration.

    Central differences are symmetric under path reversal. The time law
    independently brings both derivatives to zero at both segment ends.
    """
    d=np.gradient(nodes,axis=0,edge_order=2)
    dd=np.diff(nodes,n=2,axis=0)
    dd=np.vstack((dd[0],dd,dd[-1]))
    a=nodes[:-1]
    b=d[:-1]
    c=.5*dd[:-1]
    gap=nodes[1:]-a-b-c
    dv=d[1:]-b-2.*c
    da=dd[1:]-2.*c
    return np.stack([a,b,c,10.*gap-4.*dv+.5*da,
                     -15.*gap+7.*dv-da,6.*gap-3.*dv+.5*da],axis=1)


def sample_fixed(line,s):
    if not hasattr(line,'_fixed_coefficients'):
        line._fixed_coefficients=_coefficients(line.nodes)
    n=len(line.nodes)-1
    u=np.clip(s,0.,1.)*n
    i=min(int(u),n-1)
    f=u-i
    a,b,c,d,e,g=line._fixed_coefficients[i]
    p=a+f*(b+f*(c+f*(d+f*(e+f*g))))
    v=n*(b+f*(2.*c+f*(3.*d+f*(4.*e+5.*f*g))))
    acc=n*n*(2.*c+f*(6.*d+f*(12.*e+20.*f*g)))
    return p,v,acc


def fixed_tick(line,q,dq,h,tip):
    if line.elapsed==0.:
        minimum=max(line.duration,line.ref_speed_span/line.tune.vmax)
        line.duration=max(2,math.ceil(minimum/h-1.e-9))*h
    p,R,_=line.model.fk(q)
    if tip is not None:
        point=vec(tip,3)
        if not hasattr(line,'tip_origin'):line.tip_origin=point-p
        p=point-line.tip_origin
    delta=p-line.p0
    progress=float(delta@line.d)
    cross=float(norm(delta-line.d*progress))
    remaining=float(norm(line.delta-delta))
    height=float(delta@line.model.normal)
    angle=float(np.degrees(norm(rotation_error(line.R0,R))))
    line.best_s=max(line.best_s,progress)
    line.reverse=max(line.reverse,line.best_s-progress)
    line.peak=max(line.peak,cross)
    line.height_peak=max(abs(height),line.height_peak)
    line.elapsed+=h
    line.u=min(1.,line.elapsed/line.duration)
    if line.u>=1.-1.e-10:line.u=1.
    u=line.u;s=smooth(u)
    if u<1.:
        pos,dp,ddp=sample_fixed(line,s)
        ds=30.*u*u*(1.-u)**2/line.duration
        dds=60.*u*(1.-u)*(1.-2.*u)/line.duration**2
        vel=dp*ds
        acc=ddp*ds**2+dp*dds
    else:
        pos=line.nodes[-1].copy()
        vel=np.zeros(7);acc=np.zeros(7)
    if (np.max(abs(vel))>line.tune.vmax+1.e-8 or np.max(abs(acc))>line.tune.amax+1.e-8):
        raise ValueError('定姿平移运动学范围不足')
    line.model.check(pos)
    line.cmd=pos
    line.vel=vel
    line.last_metrics=dict(progress_mm=progress,cross_mm=cross,peak_mm=line.peak,
        dz_mm=height,height_peak_mm=line.height_peak,reverse_mm=line.reverse,
        remaining_mm=remaining,angle_deg=angle,fraction=float(s),
        scale=float(line.tune.translation_scale),elapsed_s=line.elapsed,
        fixed_reference=True,friction_weighted=line.friction_weighted)
    if u>=1.:
        line.state='settling'
        line.settle_time+=h
        tolerance=line.arrival_target if line.settle_time<1.5 else line.tune.tolerance
        if remaining<tolerance and angle<line.tune.angle_deg and np.max(abs(dq))<.012:
            line.stable+=h
            if line.stable>=.08:line.state='done'
        else:line.stable=0.
        if line.settle_time>=2. and line.state!='done':
            line.state='timeout'
            return line.state,None,line.last_metrics.copy()
    line.last=np.stack([pos,vel,acc])
    if line.drive is not None:
        line.drive_nm=line.drive.update(line.last,q,dq,h)
        line.last_metrics.update(drive_axes=(np.flatnonzero(line.drive.used)+1).tolist(),
                                 drive_peak_nm=line.drive.max_applied.tolist())
    return line.state,line.last.copy(),line.last_metrics.copy()
