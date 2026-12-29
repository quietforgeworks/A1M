"""Local direction-specific drive identification for native XYZ translations.

A fit belongs to the loaded arm, its posture and the current controller.
The static holding bias is measured for reversal and error estimation. It is
never added as a torque command. There is no device access in this module.
"""
from __future__ import annotations
import numpy as np
from .identify import gravity
from .core import smooth


def _onset(q,c,t,groups,work,j):
    """Reference dead travel and onset delay from independent sweep legs."""
    result=[[],[]]
    bias=[]
    for i in np.unique(groups):
        idx=np.flatnonzero((groups==i)&work)
        if len(idx)<10:continue
        p,r,w=q[idx,j],c[idx,j],t[idx]
        if np.max(np.diff(w))>.06 or not .01<abs(r[-1]-r[0])<.45:continue
        s=1. if r[-1]>r[0] else -1.
        # Causal detection. Require two distinct encoder updates with
        # displacement that persists in the requested direction.
        move=s*(p-p[0])
        # Measure a local noise floor before accepting a change of direction.
        motion=np.abs(np.diff(p))
        active=motion[motion>1.e-8]
        step=float(np.quantile(active,.05)) if len(active) else 0.
        threshold=max(.00008,5.*min(step,.00003),1.5*float(np.ptp(p[:3])))
        rise=np.flatnonzero((move[:-2]>threshold)&(move[1:-1]>move[:-2]+1.e-8)
                             &(move[2:]>move[:-2]+1.e-8))
        ref=np.flatnonzero(s*(r-r[0])>3.e-5)
        if not len(rise) or not len(ref):continue
        k=rise[0];start=ref[0]
        if k<start or k>len(p)*.7:continue
        result[int(s<0)].append((max(0.,s*(r[k]-r[0])),w[k]-w[start]))
        bias.append(float(np.median(r[-3:]-p[-3:])))
    out=[np.median(v,axis=0) if v else np.array([0.,0.]) for v in result]
    return (out[0][0],out[1][0],np.mean([x[1] for x in out]),
            np.median(bias) if bias else 0.,[len(v) for v in result])


def identify(samples,load,friction):
    """Fit motor drag in Nm from a complete signed excitation, not a simulator.

    Each row is (pose, leg, timestamp, q, velocity, effort, qref).
    Whole postures are withheld. Low-resolution velocity is replaced with
    a local position derivative when the reported low-speed signal is flat.
    """
    if len(samples)<180:return None,[],None
    from ..rev123 import geometry_core
    from scipy.optimize import least_squares
    from scipy.signal import savgol_filter
    t=np.array([v[2] for v in samples])
    poses=np.array([v[0] for v in samples])
    legs=np.array([v[1] for v in samples])
    q,dq,tau,c=(np.stack([row[k] for row in samples]) for k in (3,4,5,6))
    dt=np.diff(t,prepend=t[0]-.01)
    if not np.isfinite([q,dq,tau,c]).all() or np.any(dt<=0.):return None,[],None
    core=geometry_core()
    good=(dt>.006)&(dt<.018)
    separate=np.isin(poses.astype(int)%8,[2,7])
    train=good&~separate
    velocity=dq.copy()
    resolution=[]
    for j in range(7):
        z=np.unique(abs(dq[train,j]))
        z=z[z>1.e-8]
        res=float(np.min(z)) if len(z) else 0.
        resolution.append(res)
        if res>.0007:
            for leg in np.unique(legs):
                m=np.flatnonzero(legs==leg)
                if len(m)<9:continue
                axis=q[m,j]
                velocity[m,j]=savgol_filter(axis,9,2,deriv=1,delta=np.median(dt[m]),mode='interp')
                good[m[:4]]=False
                good[m[-4:]]=False
    acc=np.diff(velocity,axis=0,prepend=velocity[:1])/dt[:,None]
    gravity_est=np.stack([gravity(z,load)+core.dynamics(z,w,y) for z,w,y in zip(q,velocity,acc)])
    residual=tau-gravity_est
    details=[]
    curves=[]
    delays=[]
    breaks=[]
    valid=[]
    inertia=[]
    for j in range(7):
        v,a,y=velocity[:,j],acc[:,j],residual[:,j]
        deadp,deadn,delay,bias,number=_onset(q,c,t,legs,train,j)
        row=dict(axis=j+1,modelled=False,trial=False,adopted=False,
            deadPosDeg=float(np.degrees(deadp)),deadNegDeg=float(np.degrees(deadn)),
            delayMs=float(1000.*delay),holdDeg=float(np.degrees(bias)),
            onsetCount=number,velocityResolution=resolution[j])
        details.append(row)
        live=good&(abs(v)<.30)&(abs(a)<1.5)
        m=live&~separate
        test=live&separate
        curves.append(None)
        delays.append(min(.12,max(0.,float(delay))) if min(number)>=3 else 0.)
        breaks.append([float(min(deadp,.01)),float(min(deadn,.01))])
        valid.append(0.)
        inertia.append(0.)
        if min((m&(v>.005)).sum(),(m&(v<-.005)).sum())<30 or test.sum()<40:
            row['reason']='双向样本不足'
            continue
        def estimate(z, *, v=v, a=a):
            fp,fn,bp,bn,k,b,rotor=z
            u=np.tanh(v/k)
            return .5*((fp+fn)*u+(fp-fn)*u*u)+np.where(v>=0.,bp,bn)*v+b+rotor*a
        seed=float(np.clip(np.median(abs(y[m])),.01,1.5))
        v0=float(np.clip(np.percentile(abs(v[m]),40),.00015,.045))
        def residual(z, *, model=estimate, samples=y, mask=m):
            return (model(z) - samples)[mask]

        opt=least_squares(residual,[seed,seed,.01,.01,v0,0.,0.],
            bounds=([0.,0.,0.,0.,.00005,-1.,0.],[2.,2.,3.,3.,.2,1.,.2]),
            loss='soft_l1',f_scale=.01,x_scale='jac',max_nfev=85)
        fp,fn,bp,bn,width,b0,rotor=map(float,opt.x)
        if not np.isfinite(opt.x).all():continue
        predicted=estimate(opt.x)
        groups=[test&(v>.001),test&(v<-.001)]
        if any(x.sum()<10 for x in groups):continue
        rms=lambda x:float(np.sqrt(np.mean(x*x)))
        before=[rms((y-b0)[x]) for x in groups]
        after=[rms((y-predicted)[x]) for x in groups]
        ratio=max(b/max(.00001,a) for b,a in zip(after,before))
        # Only observed directional breakaway is allowed above the running
        # value. Fitted negative or gross outliers are not carried forward.
        prior=friction[j] if j<len(friction) else None
        sp,sn=fp,fn
        if prior is not None:
            sp=fp+min(.2*fp,max(0.,prior[0][0]-prior[0][1]))
            sn=fn+min(.2*fn,max(0.,prior[1][0]-prior[1][1]))
        row.update(staticPos=sp,staticNeg=sn,coulombPos=fp,coulombNeg=fn,
                   viscousPos=bp,viscousNeg=bn,transition=width,torqueBias=b0,
                   testBefore=before,testAfter=after,armature=rotor,
                   independent=int(test.sum()),fitRows=int(m.sum()))
        if min(fp,fn)<.005 or ratio>=.96 or width>=.18:
            row['reason']='独立姿态未改善'
            continue
        # Confidence tapers the feed-forward trial when velocity feedback is
        # quantised. A noisy/static-only axis must not borrow another fit.
        confidence=float(np.clip((.97-ratio)/.80,0.,1.))
        if resolution[j]>.0007:
            confidence=min(.36,confidence)
            width=max(width,resolution[j])
        valid[j]=confidence
        curves[j]=[[sp,fp,bp,max(width*2,.003),width],[sn,fn,bn,max(width*2,.003),width]]
        row.update(modelled=True,weight=confidence)
        inertia[j]=rotor
    if not any(valid):return None,details,None
    profile=dict(curves=curves,delay=delays,dead=breaks,confidence=valid,
                 armature=inertia,center=np.median(q[train],axis=0).tolist(),
                 span=np.maximum(.04,np.ptp(q[train],axis=0)*.58).tolist())
    return profile,details,dict(measured=velocity,gravity=gravity_est)


def validate(record):
    from .friction import check_curves
    if record is None:return None
    if not isinstance(record,dict):raise ValueError("关节响应模型无效")
    result=dict(curves=check_curves(record['curves']))
    for key,n,low,high in (('delay',7,0.,.12),('dead',(7,2),0.,.01),
                           ('confidence',7,0.,1.),('armature',7,0.,.2),
                           ('center',7,-3.5,3.5),('span',7,.01,1.0)):
        x=np.asarray(record[key],float)
        if x.shape!=np.zeros(n).shape or not np.isfinite(x).all() or np.any((x<low)|(x>high)):
            raise ValueError("关节响应参数超界")
        result[key]=x.tolist()
    for c in result['curves']:
        if c is None:continue
        if np.any(np.asarray(c)>[2.4,2.,3.,.4,.2]):raise ValueError('摩擦模型超出拟合范围')
    return result

def refine_settling(model,details,rows,load):
    """Resolve the friction knee only with independent low-speed evidence.

    Joint velocity at or below its encoder quantisation step cannot support
    this joint load/friction fit. Keep the conservative sweep estimate then.
    """
    if model is None or len(rows)<180 or not all(model["curves"]):return load
    if any(x['velocityResolution']>.0002 for x in details):return load
    from .identify import gravity_terms
    from ..rev123 import geometry_core
    from scipy.optimize import least_squares
    p=np.array([row[0] for row in rows])
    q,v,tau,a=(np.stack([r[k] for r in rows]) for k in (1,2,3,4))
    test=np.isin(p%8,[2,7])
    if min(test.sum(),(~test).sum())<38:return load
    c=geometry_core()
    coefficients=[gravity_terms(x) for x in q]
    h=np.array([val[1] for val in coefficients])
    rhs=tau-np.stack([y[0]+c.dynamics(x,b,g) for x,b,g,y in zip(q,v,a,coefficients)])
    curves=np.asarray(model['curves'])
    seed=np.r_[load,curves[:,:,1].mean(1),curves[:,:,4].mean(1),model['armature'],curves[:,:,2].mean(1)]
    lo=np.r_[.1,-.3,-.3,-.3,np.zeros(7),np.ones(7)*.00005,np.zeros(14)]
    hi=np.r_[1.5,.3,.3,.3,np.ones(7)*2.,np.ones(7)*.15,np.ones(7)*.18,np.ones(7)*3.]
    def residual(z):
        return rhs-h@z[:4]-z[4:11]*np.tanh(v/z[11:18])-a*z[18:25]-v*z[25:32]
    sol=least_squares(lambda z:residual(z)[~test].ravel(),np.clip(seed,lo,hi),
                      bounds=(lo,hi),x_scale='jac',loss='soft_l1',f_scale=.0005,max_nfev=85)
    z=sol.x
    before=np.sqrt(np.mean(residual(seed)[test]**2,axis=0))
    after=np.sqrt(np.mean(residual(z)[test]**2,axis=0))
    # This is not an alternate way to fit an unidentifiable static archive.
    norms=np.linalg.norm(sol.jac,axis=0)
    if (np.any(norms<1.e-8) or np.linalg.cond(sol.jac/norms)>2.e5 or not sol.success
        or not np.isfinite(z).all() or np.linalg.norm(z[1:4])>=.4*z[0]
        or abs(z[0]-load[0])>.12 or np.linalg.norm(z[1:4]-load[1:4])>.03
        or np.any(z[4:11]<.005) or np.any(z[11:18]<.0001)
        or np.any(after>=np.maximum(.0005,.9*before)) or np.max(after)>.015):
        return load
    for j in range(7):
        fc,v0,arm,b=map(float,z[[4+j,11+j,18+j,25+j]])
        # At rest the Coulomb shoulder and viscous slope are collinear.
        # Do not extrapolate a slope learned only during settling. Preserve
        # the slopes measured during positive and negative moving sweeps.
        model["curves"][j]=[[fc,fc,float(curves[j,side,2]),max(.003,2*v0),v0] for side in (0,1)]
        model["armature"][j]=arm
        details[j].update(settleBefore=float(before[j]),settleAfter=float(after[j]),
                          lowSpeedCoulomb=fc,lowSpeedViscous=b,lowSpeedWidth=v0)
    return z[:4].tolist()


def drive_display(details,used=(),selected=False):
    return [dict(row,trial=row["axis"] in used,adopted=bool(selected and row["axis"] in used))
            for row in details]


def record_hold(frame,previous,pose):
    if previous is None or frame.get('tau') is None:return None
    dt=frame['stamp']-previous[0]
    if not .005<dt<.025 or max(abs(frame['dq']))>=.025:return None
    return (pose,frame['q'].copy(),frame['dq'].copy(),frame['tau'].copy(),(frame['dq']-previous[1])/dt)


class Feed:
    """Friction, lag and load residuals for the current finite translation.

    Position endpoints are unchanged. No adaptive integrator, extra bus call,
    trial gain change, learned bias at rest, or use during contact.
    """
    def __init__(self,m,start,cmd,goal,origin):
        a=np.asarray([x if x is not None else [[0.,0.,0.,.02,.02]]*2 for x in m['curves']])
        self.p,self.n=a[:,0,:],a[:,1,:]
        self.delay=np.asarray(m['delay'])
        self.dead=np.asarray(m['dead'])
        self.preload=cmd-start
        self.travel=goal-cmd
        self.anchor=cmd
        self.start=start
        self.origin=origin
        self.conf=np.asarray(m["confidence"])
        self.inertia=np.asarray(m['armature'])
        self.last=np.zeros(7)
        self.stalled=np.zeros(7)
        self.disabled=np.zeros(7,dtype=bool)
        self.prev=start.copy()
        self.used=np.zeros(7,bool)
        self.max_applied=np.zeros(7)
        # Smoothly retire a local model beyond its observed posture range.
        out=np.max(abs(start-np.asarray(m['center']))/np.asarray(m['span']))
        self.conf=self.conf*smooth(float(np.clip((2.-out)/.8,0.,1.)))

    def update(self,ref,q,dq,dt):
        pos,w,a=ref
        actual=q-self.start
        wanted=pos-self.anchor
        direction=np.sign(self.travel)
        lag=(wanted-actual)*direction
        total=np.abs(self.travel)
        # Require agreement with both the relative request and the physical
        # direction to the final reference after any holding preload.
        rem=np.minimum(total-actual*direction,(self.anchor+self.travel-q)*direction)
        signed_speed=direction*dq
        drift=direction*(q-self.prev)
        self.prev=q.copy()
        opposite=(signed_speed<-.012)|(drift<-.00014)
        wrongway=actual*direction < -np.maximum(.00018,.15*total)
        blocked=(abs(wanted)>np.maximum(.00005,np.minimum(.00019,.1*total)))&(
            actual*direction<np.maximum(.000012,.025*abs(wanted)))
        self.stalled=np.where(blocked,self.stalled+dt,0.)
        self.disabled|=wrongway|(self.stalled>.16)
        active=(total>1.e-7)&(w*direction>0.)&(rem>0.)&~opposite&~self.disabled
        # Velocity is a local, signed reference. Dead travel is inferred
        # independently on each reversal. A static offset is never replayed.
        dead=np.where(direction>0,self.dead[:,0],self.dead[:,1])
        takeup=np.maximum(0.,dead-direction*self.preload)
        fraction=np.clip(takeup/np.maximum(total,1.e-6),0.,1.)
        # The recorded onset includes friction already represented by the
        # continuous inverse. A small bounded lead only covers the residual.
        advance=np.minimum(.022,self.delay*.15)*(1.-self.conf)*fraction
        speed=np.maximum(0.,(w+advance*a)*direction)
        fs,fc,b,knee,width=np.where((direction>0.)[:,None],self.p,self.n).T
        peak=fc+(fs-fc)*np.exp(-np.square(speed/knee))
        drag=peak*np.tanh(speed/width)+b*speed
        bounded=self.conf*np.maximum(0.,drag+np.clip(self.inertia*a*direction,-.02,.02))
        # Reserve the lower envelope for quantised or weakly repeatable axes.
        cap=np.minimum(np.where(self.conf>.85,.45,.12),fs+b*speed)
        raw=direction*np.minimum(cap,bounded)
        # A leading or reversing motor loses its support. Do not issue a
        # new push in a hold, against a blocked stream, or beyond the goal.
        lead_budget=np.maximum(.00008,np.minimum(.0005,.18*total))
        forward=smooth(np.clip(1.+lag/lead_budget,0.,1.))
        forward*=smooth(np.clip((abs(w)+.035-signed_speed)/.022,0.,1.))
        ending=smooth(np.clip(rem/np.maximum(1.e-6,.022*total),0.,1.))
        raw=np.where(active,raw*forward*ending,0.)
        limited=self.last+np.clip(raw-self.last,-4.*dt,4.*dt)
        self.last=np.where(active&(lag>-lead_budget),limited,0.)
        if not np.isfinite(self.last).all():raise ValueError("响应补偿无效")
        self.used|=abs(self.last)>1.e-6
        self.max_applied=np.maximum(self.max_applied,abs(self.last))
        return self.last.copy()


def neutral_candidate(model,cmd,q,dq):
    """One preload release for a clear high calibration station, never a line jog."""
    departure=np.max(np.abs(cmd-q))
    if (not 8.e-5<departure<np.deg2rad(.8) or np.max(abs(dq))>=.025):
        return None
    goal,R,_=model.fk(q)
    start,A,_=model.fk(cmd)
    from .core import rotation_error
    if (min(start[2],goal[2])<120. or np.linalg.norm(goal-start)>3.
        or np.linalg.norm(rotation_error(A,R))>np.deg2rad(1.2)):
        return None
    return q.copy()


def release_preload(model,cmd,q,dq,load,dt,notify,group,drive):
    """Measure this free-space setup separately, before defining the XYZ datum."""
    from .calibrate import segment,_sample
    from .core import rotation_error
    goal=neutral_candidate(model,cmd,q,dq)
    if goal is None:return None
    origin,R,_=model.fk(q)
    shift=origin-model.fk(cmd)[0]
    if min(drive['confidence'])<.85 and (np.linalg.norm(shift)>.45 or shift[2]<-.10):
        return None
    notify('neutral_begin','preload',group=group,neutral=goal,position=origin,
           reference_shift=shift)
    ok=yield dict(event="preview",phase="preload",nodes=np.stack((cmd,goal)))
    if ok is not True and not isinstance(ok,dict):raise RuntimeError('高位保持基准未确认')
    still=[]
    peak=0.
    hold=np.stack((goal,np.zeros(7),np.zeros(7)))
    from itertools import chain,repeat
    packets=chain(((r,False) for r in segment(cmd,goal,.085,dt)),repeat((hold,True),round(.65/dt)))
    previous=0.
    for ref,at_rest in packets:
        fb=yield dict(event='tick',phase='preload',reference=ref,load=load,dt=dt)
        q,dq=_sample(fb)
        stamp=float(fb["stamp"])
        if not np.isfinite(stamp) or (previous and not 0.<stamp-previous<=.10):
            raise RuntimeError("保持基准反馈中断")
        previous=stamp
        model.check(q)
        pos,rot,_=model.fk(q)
        peak=max(peak,float(np.linalg.norm(pos-origin)))
        if peak>.45 or np.linalg.norm(rotation_error(R,rot))>np.deg2rad(.35):
            raise RuntimeError("释放保持预载时实际位移超出范围")
        if at_rest and np.max(abs(dq))<.025:
            still.append(pos)
            if len(still)>=max(7,round(.23/dt)) and np.linalg.norm(np.ptp(still[-7:],axis=0))<=.06:
                notify('preload','preload',group=group,origin=origin,neutral=goal,
                       actual=q,position=pos,peak_mm=peak)
                return fb
        else:still.clear()
    raise RuntimeError("保持基准未停稳")

