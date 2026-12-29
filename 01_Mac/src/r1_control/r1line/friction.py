"""Direction-dependent joint friction estimated from the current setup only.

No torque setpoint is produced. The accepted curve informs redundancy resolution
and the preplanned pace of fixed-attitude translation. No learning during motion.
"""
from __future__ import annotations

import numpy as np

EMPTY=[None]*7


def check_curves(curves):
    if curves is None:return EMPTY.copy()
    if not isinstance(curves,(list,tuple)) or len(curves)!=7:
        raise ValueError('需要七轴摩擦模型')
    valid=[]
    for row in curves:
        if row is None:
            valid.append(None)
            continue
        a=np.asarray(row,float)
        if (a.shape!=(2,5) or not np.isfinite(a).all() or np.any(a[:,:3]<0.)
                or np.any(a[:,3:]<=0.) or np.any(a[:,0]<a[:,1])):
            raise ValueError('摩擦模型必须包含完整实测系数')
        valid.append(a.tolist())
    return valid


def predict(v,curve):
    """Signed Stribeck + viscous estimate. A smooth sigmoid passes through zero."""
    if curve is None:return np.zeros_like(v,dtype=float)
    speed=np.asarray(v,float)
    pos,neg=np.asarray(curve,float)
    width=.5*(pos[4]+neg[4])
    signed=np.tanh(speed/width)
    fs,fc,b,knee,_=((pos[i]+neg[i]+signed*(pos[i]-neg[i]))*.5 for i in range(5))
    return signed*(fc+(fs-fc)*np.exp(-np.square(speed/knee)))+b*speed


def _median_filter(a,n=5):
    ext=np.pad(a,((n//2,n//2),(0,0)),mode='edge')
    return np.median(np.lib.stride_tricks.sliding_window_view(ext,n,axis=0),axis=2)


def _fit_direction(speed,effort,onset,zero):
    # Dynamic branch is fitted on moving samples. Static force is measured
    # at independently observed motion onsets, not by imposing a multiplier.
    from .identify import robust
    threshold=max(3.*zero,float(np.percentile(speed,28)))
    dynamic=speed>=threshold
    if dynamic.sum()<24 or np.ptp(speed[dynamic])<.015:return None
    v=speed[dynamic]
    y=effort[dynamic]
    v0,k=robust(np.c_[np.ones(len(v)),v],y)
    if k<0.:
        v0=float(np.median(y))
        k=0.
    if v0<=0.:return None
    measured=float(np.median(onset)) if len(onset)>=3 else float(v0)
    static=max(float(v0),measured)
    knee=max(zero,float(np.percentile(speed,12)))
    return [static,float(v0),float(k),knee,zero]


def identify_curve(samples,load):
    """Fit separately on positive/negative motion. Hold out whole postures.

    Each row is (pose, sweep_leg, seconds, q, dq, measured_tau, reference_dq).
    Angular velocity is smoothed only within a single uninterrupted leg.
    """
    if not samples:return EMPTY.copy(),[]
    from .identify import gravity
    from ..rev123 import geometry_core
    c=geometry_core()
    legs={}
    for row in samples:legs.setdefault(row[1],[]).append(row)
    chunks=[]
    for leg in legs.values():
        if len(leg)<12:continue
        t=np.array([v[2] for v in leg])
        if not np.isfinite(t).all() or min(np.diff(t))<=0 or max(np.diff(t))>.05:continue
        q,dq,tau,ref=(np.array([v[k] for v in leg],float) for k in (3,4,5,6))
        if not np.isfinite([q,dq,tau,ref]).all():continue
        # Optical joint offsets never enter this dynamics calculation.
        v=_median_filter(dq)
        vv=_median_filter(v,7)
        acc=np.gradient(vv,t,axis=0)
        residual=tau-np.stack([gravity(a,load)+c.dynamics(a,b,z) for a,b,z in zip(q,vv,acc)])
        chunks.append((leg[0][0],v,ref,_median_filter(residual),acc))
    if not chunks:return EMPTY.copy(),[]
    curves=EMPTY.copy()
    details=[]
    for j in range(7):
        input_rows=[];onsets={1:[],-1:[]};rest=[]
        for pose,v,ref,tau,acc in chunks:
            held=pose%8 in (2,7)
            velocity=v[:,j];r=ref[:,j]
            if not held:rest.extend(abs(velocity[abs(r)<.004]))
            good=(np.abs(r)>.01)&(r*velocity>0.)&(abs(acc[:,j])<1.5)
            for k in np.flatnonzero(good):
                input_rows.append((velocity[k],tau[k,j],int(held)))
        detail=dict(axis=j+1,accepted=False,reason='insufficient_motion',positive=0,negative=0)
        details.append(detail)
        if len(input_rows)<120:continue
        v,y,test=np.asarray(input_rows).T;test=test>0
        still=float(np.percentile(rest,60)) if rest else 0.
        nonzero=abs(v[~test])
        if not len(nonzero):continue
        resolution=np.percentile(nonzero,3)
        zero=float(max(resolution*.5,still,.0001))
        # Only use trials actually crossing from the stationary band to
        # directed motion. Transient peaks later in a leg are not breakaway.
        for pose,vv,ref,tau,acc in chunks:
            if pose%8 in (2,7):continue
            speed=vv[:,j];r=ref[:,j]
            crossing=max(2*zero,.008)
            for k in range(4,len(speed)-3):
                sign=1 if r[k]>=0 else -1
                if (abs(r[k])>.008 and np.max(abs(speed[k-4:k-1]))<crossing
                        and np.min(sign*speed[k:k+3])>=crossing):
                    onsets[sign].append(float(np.median(tau[k-3:k+1,j])))
                    break
        pos=(v>zero)&~test
        neg=(v< -zero)&~test
        detail.update(positive=int(pos.sum()),negative=int(neg.sum()),holdout=int(test.sum()),
                      onsets=[len(onsets[1]),len(onsets[-1])],v_zero=zero)
        if min(pos.sum(),neg.sum())<48 or min(np.sum(test&(v>zero)),np.sum(test&(v<-zero)))<12:continue
        # A fixed installation error belongs to the bias, never to friction.
        bias=.5*(np.median(y[pos])+np.median(y[neg]))
        detail['breakaway_proxy_Nm']=[
            float(np.median(sign*(np.asarray(onsets[sign])-bias))) if onsets[sign] else None
            for sign in (1,-1)]
        pair=[]
        for sign,take in ((1,pos),(-1,neg)):
            coeff=_fit_direction(sign*v[take],sign*(y[take]-bias),
                                 sign*(np.array(onsets[sign])-bias),zero)
            if coeff is None:break
            pair.append(coeff)
        if len(pair)<2:continue
        prediction=predict(v,pair)
        old=y-bias
        new=old-prediction
        groups=[test&(v>zero),test&(v< -zero)]
        before = [float(np.sqrt(np.mean(old[mask]**2))) for mask in groups]
        after = [float(np.sqrt(np.mean(new[mask]**2))) for mask in groups]
        detail.update(curve=pair,bias_Nm=float(bias),before_Nm=before,after_Nm=after,
                      reason='no_independent_improvement')
        if all(b<.95*a for a,b in zip(before,after)) and min(detail['onsets'])>=3:
            curves[j]=pair
            detail.update(accepted=True,reason='ok')
    return check_curves(curves),details


def redundancy_weights(nodes,duration,curves):
    """Smooth per-interval allocation without widening the stroke.

    A high predicted drag joint costs more in the redundant IK. Only positive
    weights change, never gains, forward effort, or the Cartesian endpoint.
    """
    n=len(nodes)-1
    if not any(c is not None for c in curves):return np.ones((n,7))
    # Evaluate the smooth velocity model at each chord midpoint. The
    # knots are uniformly spaced in distance, not in the time polynomial.
    sample=(np.arange(n)+.5)/n
    grid=np.linspace(0.,1.,201)
    t=np.interp(sample,grid**3*(10.+grid*(-15.+6.*grid)),grid)
    speed=np.diff(nodes,axis=0)*(n/duration)*(30.*t*t*(1.-t)**2)[:,None]
    drag=np.stack([np.abs(predict(speed[:,j],curve)) for j,curve in enumerate(curves)],axis=1)
    # Supported joints only. A common scale for the whole path avoids
    # discontinuous changes when the per-interval ordering changes.
    measured=np.array([v is not None for v in curves])
    center=float(np.median(np.mean(drag[:,measured],axis=0)))
    weights=np.ones((n,7))
    if center>1.e-6:
        ratio=drag[:,measured]/center
        cost=ratio*ratio/(1.+ratio*ratio)
        weights[:,measured]+=cost
    return weights


def predicted_work(nodes,duration,curves):
    """Nominal actuator friction loss for a candidate of identical stroke."""
    diff=np.diff(nodes,axis=0)
    t=(np.arange(len(diff))+.5)/len(diff)
    velocity=diff*len(diff)/duration*(30.*t*t*(1.-t)**2)[:,None]
    return sum(float(np.abs(diff[:,j]*predict(velocity[:,j],curve)).sum())
               for j,curve in enumerate(curves) if curve is not None)
