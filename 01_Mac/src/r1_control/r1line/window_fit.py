"""Joint drag from position windows and contemporaneous position-loop inputs.

The estimate uses the actual gains of this session, not the gains of the
simulation. It is usable only when the independently measured torques and
position histories support the same law on left-out poses.
"""
import numpy as np
from scipy.signal import savgol_filter
from scipy.optimize import least_squares
from ..rev123 import geometry_core
from .identify import gravity_terms


def estimate(rows,gains,base,seed):
    if len(rows)<350 or gains is None:return None
    kp,kd=np.array(gains,float)
    if not np.isfinite([kp,kd]).all() or min(kp)<=0. or min(kd)<0.:return None
    t,pose,hold,q,tau,c,w=(np.array(x) for x in zip(*rows))
    good=np.diff(t)
    if np.any(good<=0.):return None
    step=float(np.median(good))
    if not .008<step<.013:return None
    # The measured joint stamp precedes the current output. The motor
    # therefore saw the previous position and velocity reference.
    dv=savgol_filter(q,9,3,deriv=1,delta=step,axis=0)
    da=savgol_filter(q,11,3,deriv=2,delta=step,axis=0)
    midpoint=lambda x:.5*(x+np.roll(x,1,axis=0))
    v,a=midpoint(dv),midpoint(da)
    effort=(np.roll(c,1,axis=0)-midpoint(q))*kp+kd*(np.roll(w,1,axis=0)-v)
    same=np.zeros(len(t),bool)
    same[6:-5]=(pose[:-11]==pose[11:])
    stable=np.abs(np.diff(t,prepend=t[0]))<1.8*step
    same&=np.convolve(stable.astype(int),np.ones(11),mode='same')==11
    h=np.flatnonzero(hold)
    windows=[]
    for leg in np.split(h,np.flatnonzero(np.diff(h)>1)+1):
        for j in range(13,len(leg)-14,6):
            block=leg[j:j+15]
            if not same[block].all():continue
            dt=t[block]-np.mean(t[block])
            windows.append((block[7],dt@(q[block]-q[block[0]])/(dt@dt),np.mean(effort[block],0)))
    if len(windows)<70:return None
    keys,hvel,rates=(np.asarray(data) for data in zip(*windows))
    sel=np.flatnonzero(~hold&same&(np.max(abs(a),axis=1)<1.8)&(np.max(abs(v),axis=1)>.025))
    if len(sel)<250:return None
    use=np.r_[keys,sel]
    test=np.isin(pose[use]%8,[2,7])
    moving=np.arange(len(use))>=len(keys)
    train=~test
    vv=np.vstack((hvel,v[sel]))
    aa=np.vstack((np.zeros_like(hvel),a[sel]))
    core=geometry_core()
    dyn=np.stack([core.dynamics(q[i],v[i],a[i]) for i in sel])
    y=np.vstack((rates,effort[sel]-dyn))
    grav=[gravity_terms(q[i]) for i in use]
    g0,H=(np.array(z) for z in zip(*grav))
    valid=((abs(vv)>.022)|(~moving[:,None]))&(abs(aa)<1.3)
    ratio=np.where(moving,.15,1.)
    mask=valid&train[:,None]
    if min((mask&moving[:,None]).sum(0))<65 or np.sum(test&~moving)<14:return None
    actual=tau[use]-(g0+H@base)
    def residual(z):
        return y-H@(z[:4]-base)-z[4:11]*np.tanh(vv/z[11:18])-aa*z[18:25]-vv*z[25:32]
    start=np.r_[seed,np.maximum(.04,np.median(abs(y[train]-H[train]@(seed-base)),axis=0)),
                np.full(7,.002),np.zeros(14)]
    bounds=(np.r_[.1,-.3,-.3,-.3,np.zeros(7),np.ones(7)*.00010,np.zeros(14)],
            np.r_[1.5,.3,.3,.3,np.ones(7)*1.5,np.ones(7)*.10,np.ones(7)*.18,np.ones(7)*1.5])
    sol=least_squares(lambda z:(residual(z)*ratio[:,None])[mask],np.clip(start,*bounds),
                      bounds=bounds,x_scale='jac',loss='soft_l1',f_scale=.001,max_nfev=80)
    z=sol.x
    holdout=(test&~moving)
    err=residual(z)
    slow=np.sqrt(np.mean(err[holdout]**2,axis=0))
    fast=np.array([np.sqrt(np.mean(err[test&moving&valid[:,i],i]**2)) if
                   (test&moving&valid[:,i]).sum()>=10 else np.inf for i in range(7)])
    torque=np.percentile(abs(actual[holdout]-np.vstack((rates,effort[sel]))[holdout]),90,axis=0)
    # Quantised velocity is only recoverable when the position derivative
    # and feedback agree. Otherwise retain the signed, conservative sweep fit.
    accepted=bool(sol.success and np.isfinite(z).all() and max(slow)<.018
                  and max(fast)<.04 and max(torque)<.047 and
                  np.min(z[4:11])>.005 and np.min(z[11:18])>.0002
                  and np.linalg.norm(z[1:4])<.4*z[0] and abs(z[0]-seed[0])<.12
                  and np.linalg.norm(z[1:4]-seed[1:4])<.032)
    return dict(accepted=accepted,solution=z.tolist(),windows=len(keys),held=int(sum(holdout)),
                slow=slow.tolist(),moving=[float(x) if np.isfinite(x) else None for x in fast],
                torque=torque.tolist())


def update(model,details,result):
    if not result or not result["accepted"]:return
    z=result["solution"]
    for j,row in enumerate(details):
        if not row.get("modelled"):continue
        f,k,rotor,b=z[4+j],z[11+j],z[18+j],z[25+j]
        model['curves'][j]=[[f,f,b,max(.003,2*k),k] for _ in range(2)]
        model['armature'][j]=rotor
        model['confidence'][j]=1.
        row.update(lowSpeedCoulomb=f,lowSpeedViscous=b,lowSpeedWidth=k,
                   windowResidualNm=result['slow'][j],weight=1.)
