"""Independent local joint identification and hold-out scoring in SI units.
Untuned axes never inherit friction values from a different motor.
"""
import math
import numpy as np
from scipy.optimize import least_squares

# Rows: angular speed, relative angle, direction, gravity-corrected effort.
def motion_bins(t,q,c,tau):
    if len(t)<15:return []
    # Encoder finite differences over 60 ms reduce quantization bias.
    v=(q[6:]-q[:-6])/(t[6:]-t[:-6])
    u=(c[6:]-c[:-6])/(t[6:]-t[:-6])
    ok=(v*u>0)&(abs(v)>.001)&(abs(v)<.125)&(abs(u)>.002)
    rows=[]
    for sign in (-1,1):
        for lo,hi in zip([0,.008,.018,.035],[.008,.018,.035,.125]):
            mask=ok&(sign*v>0)&(abs(v)>=lo)&(abs(v)<hi)
            if mask.sum()<6:continue
            for half in (q[3:-3]>=c[0],q[3:-3]<c[0]):
                use=mask&half
                if use.sum()>=5:
                    rows.append([np.median(v[use]),np.median(q[3:-3][use]),np.median(tau[3:-3][use])])
    return rows

def identify(rows):
    """Choose Fc, Fc+Bv, or Fc+Bv+position residual by held-out cycle.
    Constant and angle bias are nuisance terms. Never add them to gravity.
    """
    if len(rows)<16:return {}
    a=np.array(rows,float)
    v,q,y,g=a.T
    groups=np.unique(g)
    if len(groups)<4 or min(sum(v>0),sum(v<0))<6:return {}
    center=float(np.median(q))
    X=np.column_stack([np.sign(v),np.ones(len(v)),v/.03,(q-center)/.05])
    def fit(mask,k):
        M=X[mask,:k]
        if len(M)<2*k or np.linalg.matrix_rank(M)<k or np.linalg.cond(M)>80:return None
        res=least_squares(lambda w:M@w-y[mask],np.zeros(k),jac=lambda w:M.copy(),
                          loss='soft_l1',f_scale=.045,max_nfev=60)
        if not res.success or not .005<res.x[0]<2:return None
        if k>=3 and not 0<=res.x[2]<=.8:return None
        return res.x
    best=None
    for k in (2,3,4):
        if k>2 and np.ptp(abs(v))<.009:continue
        w=fit(np.ones(len(v),bool),k)
        if w is None:continue
        err=[]
        for group in groups:
            test=g==group
            b=fit(~test,k)
            if b is None:break
            err.append(np.mean(np.abs(X[test,:k]@b-y[test])))
        if len(err)!=len(groups):continue
        score=float(np.mean(err))
        if best is None or score<best[0]*.94:best=(score,w)
    if best is None:return {}
    score,w=best
    if score>=np.mean(np.abs(y-np.median(y))):return {}
    return dict(dynamic_fc_nm=float(w[0]),viscous=float(w[2]/.03) if len(w)>2 else 0.,
                position_residual=float(w[3]/.05) if len(w)>3 else 0.,
                fit_mae_nm=score,angle_center_rad=center,angle_half_rad=float(max(abs(q-center))),
                speed_max=float(max(abs(v))),model_terms=len(w))

def summarize_cycle(record):
    t,q,tau,c,axis,_=record
    if len(t)<30 or not all(np.isfinite(x).all() for x in (t,q,tau,c)):return None
    if np.min(np.diff(t))<=0 or np.max(np.diff(t))>.045:return None
    x=np.degrees(c[:,axis]);y=np.degrees(q[:,axis])
    direction=1 if np.argmax(x)<np.argmin(x) else -1
    # Ignore the initial conditioning leg. Compare both subsequent directions
    # from the same command extremum, with realized preload checked separately.
    peak=int(np.argmax(direction*x));other=int(np.argmin(direction*x))
    dx=np.gradient(x,t)
    moving=(np.arange(len(t))>peak)&(abs(dx)>.025)
    error=np.abs(x-y)
    pos=moving&(dx>0);neg=moving&(dx<0)
    if min(sum(pos),sum(neg))<5:return None
    epos=float(error[pos].mean());eneg=float(error[neg].mean())
    stop=np.median(y[-8:])
    lo,hi=min(x),max(x)
    return dict(positive=epos,negative=eneg,mean=.5*(epos+eneg),
                p95=float(np.percentile(error[moving],95)),end=float(abs(stop-x[-1])),
                signed_end=float(stop-x[-1]),jitter=float(np.ptp(y[-8:])),
                overshoot=float(max(0.,max(y[peak:other+1])-hi,lo-min(y[peak:other+1]))),
                preload=float(np.median(y[peak:peak+6])-x[peak]),
                amplitude=float(hi-lo),response=float(np.ptp(y[peak:])),
                direction=direction,effort=float(np.percentile(abs(tau[:,axis]),95)))

def compare(a,b):
    if not a or not b:return False
    return (a['direction']==b['direction'] and abs(a['amplitude']-b['amplitude'])<.01
        and abs(a['preload']-b['preload'])<=max(.035,min(.10,a['amplitude']*.12))
        and min(a['response'],b['response'])>=max(.015,.20*a['amplitude']))

def accept(pairs):
    """Joint is accepted only for reproducible improvement in both directions."""
    if not pairs or not all(compare(a,b) for a,b in pairs):return False
    if {a['direction'] for a,b in pairs}!={-1,1}:return False
    for a,b in pairs:
        if (b['p95']>a['p95']+.015 or b['end']>a['end']+.025 or
            b['overshoot']>a['overshoot']+.02 or b['jitter']>a['jitter']+.015 or
            b['effort']>a['effort']+.12):return False
    for key in ('positive','negative'):
        if np.mean([b[key]-a[key] for a,b in pairs])>.005:return False
    return bool(np.mean([b['mean']/max(a['mean'],1e-6) for a,b in pairs])<.98)
