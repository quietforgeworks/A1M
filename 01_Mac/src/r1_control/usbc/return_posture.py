"""Predict remaining free-space tracking error before a verified return stroke."""
import numpy as np
from . import stroke_posture as sp
from .axial_posture import _null_direction

T=sp._PLAY
def history(angles):
    """Composition of scalar interval projections in reverse order.
    Once a joint reaches an excursion of twice the play, the remaining
    history on that joint cannot affect its current state."""
    q=(angles[::-1]-angles[-1])*1000.
    maxima=np.maximum.accumulate(q,axis=0)
    minima=np.minimum.accumulate(q,axis=0)
    width=np.transpose(maxima-minima)
    # Count only the observations before the first empty intersection.
    # Bounds on older intervals must not move a more recent extremum.
    j=np.arange(7)
    count=np.sum(width[None,:,:]<(2.*T)[:,:,None],axis=2)
    low=maxima[count-1,j]-T
    high=minima[count-1,j]+T
    prior=q[np.minimum(count,len(q)-1),j]
    return -np.clip(prior,low,high)

A,B,P=[arr.ravel() for arr in np.meshgrid(np.arange(-32.,32.1,4.),np.arange(-12.,12.1,3.),[1.,3.,6.])]
I=np.argmin(abs(A)+abs(B));T=sp._PLAY
def motion_samples(route,mem,engine,tool):
    src=route.samples[:,0]
    q0=src[0];q1=src[-1];d=q1-q0;n=route.axis
    J=sp._jacobians(engine,q1,tool)[0]
    direction=_null_direction(engine,q0,tool)
    if direction is None:return []
    length=-1000.*d@J@n
    if not 6.5<length<12.:return []
    p=np.clip((src-q0)@d/(d@d),0.,1.);p[-1]=1.
    indices=np.unique(np.r_[0,np.searchsorted(p,np.linspace(0.,1.,17)),len(src)-1])
    if len(indices)!=17:return []
    q=src[indices];x=p[indices]
    # Match each sampled knot on the original Cartesian line.
    offset=x[:,None]*A+(((P+1)/P)**P*(P+1)*B)*x[:,None]**P*(1.-x[:,None])
    motion=(q-q0)[:,None,:]*1.e3+offset[:,:,None]*direction
    turns=np.diff(motion,axis=0)
    zs=[];lats=[];torques=[]
    s=engine.params()
    for j,diff in enumerate(turns):
        mem=np.clip(mem+diff[:,None,:],-T,T)
        if j not in (2,4,6,7,8,10,12,14,15):continue
        error=sp._error(motion[j+1]*.001+q0,mem)
        y=-error@J
        z=y@n
        zs.append(z);lats.append(y-z[:,None]*n);torques.append(np.linalg.norm(error*s['kp'],axis=1))
    e=np.array(zs)[-1]
    f=np.array(lats)
    side=np.linalg.norm(f[-1],axis=1)
    cross=np.max(np.linalg.norm(f-f[0],axis=2),axis=0)
    max_eff=np.max(torques,axis=0);eff=torques[-1]
    work=np.sum(abs(turns),axis=0)
    spring=np.linalg.norm(motion[-1]*s['kp'],axis=1)
    price=work@s['coulomb']
    size=np.linalg.norm(work,axis=1)
    allow=((price<price[I]*1.25)&(size<=size[I]*1.32)&(e>=.04)&(e<e[I]-.045)
        &(cross<.45)&(side<=side[I]+.17)&(eff<=eff[I])&(max_eff<=max_eff[I]*1.10)
        &(spring<=spring[I]*1.24))
    key=abs(e-.07)+.15*side+.22*cross+.02*P+.08*price/price[I]
    valid=np.flatnonzero(allow)
    return [(direction,dict(verified_return=True,a_mrad=float(A[j]),b_mrad=float(B[j]),power=int(P[j]),
        predicted_before_mm=float(e[I]),predicted_after_mm=float(e[j]),drift_mm=float(cross[j]),
        spring_ratio=float(eff[j]/max(1.e-9,eff[I])),work_ratio=float(price[j]/price[I]))) for j in valid[np.argsort(key[valid])[:14]]]
