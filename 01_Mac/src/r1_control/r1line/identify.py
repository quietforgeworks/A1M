"""Free-space identification. Torques in calibrated URDF joint coordinates.
No OBS camera offsets in gravity dynamics. Unitree data: UNITREE_LICENSE.txt.
"""
import numpy as np
from .core import vec, BASE, AX, K, KK, XYZ, TOOL, OFFSET, norm, Tune
from dataclasses import replace

MASSES=np.array([.89452,.74773,.71845,.85572,.59294,.391,.1048])
COM=np.array([[2.156e-8,-9.6233e-9,.045314],[.0017013,.063321,-.0042531],
              [-.0062069,.075751,.012556],[-.020915,-.070455,.060056],
              [.00042498,-.043121,.00020709],[-1.3033e-7,-.0098039,0],
              [-3.7143e-7,-.018577,.00595]])
# [m, m*cx, m*cy, m*cz] of the complete tool assembly in Link7.
NOMINAL=[.67,0.,-.0603,0.]

def gravity_terms(q):
    theta=vec(q,7)[:,None,None]
    transforms=BASE@(np.eye(3)+np.sin(theta)*K+(1-np.cos(theta))*KK)
    p=np.zeros(3); R=np.eye(3)
    o=np.empty((7,3)); a=np.empty_like(o); c=np.empty_like(o)
    for i in range(7):
        p=p+R@(XYZ[i]*.001)
        R=R@transforms[i]
        a[i]=R@AX[i]; o[i]=p; c[i]=p+R@COM[i]
    # Upward support force projected onto each joint axis, gravity parallel to -Z.
    b=9.81*np.column_stack((-a[:,1],a[:,0],np.zeros(7)))
    tau=np.triu(np.sum((c[None,:,:]-o[:,None,:])*b[:,None,:],axis=2))@MASSES
    return tau,np.column_stack((np.sum((p-o)*b,axis=1),b@R))

def gravity(q,load=NOMINAL):
    base,H=gravity_terms(q)
    return base+H@vec(load,4)

def robust(A,y):
    w=np.ones(len(y))
    for _ in range(6):
        x=np.linalg.lstsq(A*w[:,None],y*w,rcond=None)[0]
        r=A@x-y
        k=max(1e-7,2.5*np.median(abs(r)))
        w=np.sqrt(np.minimum(1.,k/np.maximum(abs(r),1e-12)))
    return x

def fit_gravity(samples,old=NOMINAL):
    """Each row is a stationary [q(7), measured torque(7)] median. Split by pose."""
    old=vec(old,4)
    if len(samples)<9: return old.tolist(),dict(accepted=False,reason='need more settled poses')
    X=[]; Y=[]
    for q,tau in samples:
        base,H=gravity_terms(q)
        X.append(np.column_stack([H,np.eye(7)])); Y.append(vec(tau,7)-base)
    X=np.array(X);Y=np.array(Y)
    test=np.isin(np.arange(len(X))%8,[2,7])
    M=X[~test].reshape(-1,11)
    # Reject a non-identifiable fit, e.g. repeated identical wrist orientations.
    cond=float(np.linalg.cond(M))
    if cond>1500 or not np.isfinite(cond):
        return old.tolist(),dict(accepted=False,reason='unobservable payload')
    params=robust(M,Y[~test].ravel())
    load=params[:4]
    def score(x):
        r=Y-X[:,:,:4]@x
        return float(np.sqrt(np.mean((r[test]-np.median(r[~test],axis=0))**2)))
    before=score(old); after=score(load)
    physical=.01<load[0]<=2 and norm(load[1:])<.4*load[0]
    accept=bool(physical and after<.98*before)
    report=dict(accepted=accept,mass_kg=float(load[0]),
        com_link7_m=(load[1:]/load[0]).tolist() if physical else None,
        bias_Nm=params[4:].tolist(),condition=cond,poses=len(X),held_out=int(test.sum()),
        before_Nm=before,after_Nm=after,reason='ok' if accept else 'fit or validation inconclusive')
    return (load if accept else old).tolist(),report

def fit_follow(records,tune,*,diagnostics=None,native=False):
    """Fit residual position lead per axis. Rows: previous command, q, dq, set velocity."""
    data=np.asarray(records,dtype=float)
    lag=np.array(tune.lag,dtype=float);fr=np.array(tune.friction,dtype=float)
    used=[]
    if len(records):
        for j in range(7):
            cmd,q,v,refv=data[:,:,j].T
            take=(abs(refv)>.008)&(v*refv>0)
            if native:
                # The sink publishes its measured input and the NEW setpoint
                # in the same row. Compare to the previous applied reference.
                cmd=np.roll(cmd,1)
                take[0]=False
                take[1:] &= np.max(abs(np.diff(data[:,0],axis=0)),axis=1)<.01
            info=dict(axis=j+1,positive=int(sum(take&(v>0))),negative=int(sum(take&(v<0))),
                      accepted=False,reason='insufficient_bidirectional_support')
            if diagnostics is not None:diagnostics.append(info)
            if min(sum(take&(v<0)),sum(take&(v>0)))<12: continue
            y=(cmd-q)[take];v=v[take]
            X=np.column_stack([v,np.tanh(v/.022),np.ones(len(v))])
            info['reason']='ill_conditioned'
            if np.linalg.cond(X)>500: continue
            z=robust(X,y)
            if native:
                # Never promote a saturated or unsupported coefficient into
                # extra lead. Independently score whole held-out time blocks.
                test=np.flatnonzero(take)//100%4==2
                info.update(reason='insufficient_holdout',held_out=int(test.sum()))
                if (min(np.sum(test&(v>0)),np.sum(test&(v<0)))<8
                        or np.linalg.cond(X[~test])>500.):continue
                z=robust(X[~test],y[~test])
                base=np.array([lag[j],fr[j]])
                residual=y-X[:,:2]@base
                before=float(norm(residual[test]-np.median(residual[~test]))/np.sqrt(test.sum()))
                after=float(norm((y-X@z)[test])/np.sqrt(test.sum()))
                info.update(lag_s=float(z[0]),friction_rad=float(z[1]),
                            before_rad=before,after_rad=after,reason='out_of_range')
                if not (0.<=z[0]<=.12 and 0.<=z[1]<=.003):continue
                if after>=.95*before:
                    info['reason']='no_independent_improvement'
                    continue
            info.update(accepted=True,reason='ok')
            # These are position-equivalent corrections, never extra motor torques.
            lag[j]=float(np.clip(z[0],0,.12))
            fr[j]=float(np.clip(z[1],0,.003))
            used.append(j+1)
    return replace(tune,lag=lag.tolist(),friction=fr.tolist()),used

def plane(points):
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=3 or len(points)<3 or not np.isfinite(points).all():
        raise ValueError('need at least 3 measured tabletop points')
    c=points.mean(axis=0)
    _,s,V=np.linalg.svd(points-c,full_matrices=False)
    if s[1]<1.e-6: raise ValueError('collinear points')
    n=V[-1] if V[-1,2]>=0 else -V[-1]
    return dict(normal=n.tolist(),point=c.tolist(),rms_mm=float(np.sqrt(np.mean(((points-c)@n)**2))))

def pivot(model,poses):
    # Fixed physical pivot point, several orientations. Solve R_i * tip - p_fixed = -origin_i.
    A=[];y=[]
    for q in poses:
        p,R,_=model.fk(q)
        A.append(np.column_stack([R,-np.eye(3)]));y.append(R@model.tip-p)
    if len(A)<3 or np.linalg.cond(np.vstack(A))>500:
        raise ValueError('need distinct tip pivot orientations')
    a=np.vstack(A);b=np.hstack(y);x=robust(a,b)
    return dict(tip=x[:3].tolist(),fixed_point=x[3:].tolist(),
                rms_mm=float(np.sqrt(np.mean((a@x-b)**2))))
