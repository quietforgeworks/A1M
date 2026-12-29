"""R1Line 1.0. Cartesian reference generator. mm, rad, s. No device access."""
from dataclasses import dataclass, field
import math
import numpy as np

# Kinematic dimensions from Unitree R1-7A (see UNITREE_LICENSE.txt).
XYZ = np.array([[0,0,69],[0,0,46.9],[0,108.5,-4.7926],[25,82.408,16.191],
                [-22.314,-107.86,62.877],[-.011462,-107.2,.69991],[0,-10,0]])
AX = np.array([[0,0,-1],[1,0,0],[0,1,0],[-1,0,0],[0,1,0],[-1,0,0],[0,0,-1.]])
LO = np.array([-2.723,0,-.349,0,-2.269,-.785,-1.571])
HI = np.array([2.723,3.1416,3.491,3.1415,2.269,.785,1.571])
OBS = np.radians([.6871948921887201,2.163475297364603,-2.263953490466861,
                  .2591064227349137,-.6625923905486643,-4.740521114589343,1.6516354580889976])
TOOL = np.array([[-7.343205103212676e-6,-.9999999999730387,-3.535820472235241e-9],
                 [-.9999999999460274,7.343205077026047e-6,7.350000026096243e-6],
                 [-7.349999999933821e-6,3.5897930297446464e-9,-.9999999999729886]])
OFFSET = np.array([.02367,-47.64,-.00035])
SCALE = 150.
norm = np.linalg.norm

def vec(x,n):
    a=np.asarray(x,dtype=float)
    if a.shape!=(n,) or not np.isfinite(a).all():
        raise ValueError(f'Expected {n} finite numbers')
    return a.copy()

def unit(x):
    x=vec(x,3)
    if norm(x)<1e-10: raise ValueError('zero direction')
    return x/norm(x)

def skew(v):
    x,y,z=v
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0.]])

def rot(v):
    a=norm(v)
    k=skew(v/max(a,1e-15))
    return np.eye(3)+np.sin(a)*k+(1-np.cos(a))*(k@k)

def rotation_error(target,actual):
    m=target@actual.T
    w=np.array([m[2,1]-m[1,2],m[0,2]-m[2,0],m[1,0]-m[0,1]])*.5
    s=norm(w)
    c=(np.trace(m)-1)*.5
    if s<1e-8 and c<0:
        return np.linalg.eigh((m+m.T)/2)[1][:,-1]*np.pi
    return w*(math.atan2(s,c)/s if s>1e-10 else 1.)

K=np.array([skew(a) for a in AX])
KK=K@K
BASE=np.array([np.eye(3)]*4+[rot([-.017453,0,0]),rot([0,-.016375,0]),
                                 rot([0,0,-3.1416])@rot([-3.1416,0,0])])
E6=np.eye(6)

class Model:
    """Returns tabletop tip position, orientation and world-frame geometric Jacobian."""
    def __init__(self,tip=(150.76,.29,3.08),obs=OBS,normal=(0,0,1),lo=LO,hi=HI):
        self.tip=vec(tip,3)
        self.end=OFFSET+TOOL@self.tip
        self.obs=vec(obs,7)
        self.normal=unit(normal)
        self.lo,self.hi=vec(lo,7),vec(hi,7)
        if np.any(self.lo>=self.hi): raise ValueError('invalid joint range')

    def fk(self,q):
        theta=(vec(q,7)+self.obs)[:,None,None]
        rjoint=BASE@(np.eye(3)+np.sin(theta)*K+(1-np.cos(theta))*KK)
        R=np.eye(3)
        p=np.array([0.,0.,26.])
        origins=np.empty((7,3))
        axes=np.empty((7,3))
        for i in range(7):
            p=p+R@XYZ[i]
            R=R@rjoint[i]
            origins[i]=p
            axes[i]=R@AX[i]
        p+=R@self.end
        return p,R@TOOL,np.vstack((np.cross(axes,p-origins).T,axes.T))

    def horizontal(self,v):
        v=vec(v,3)
        return v-self.normal*(self.normal@v)

    def vertical(self,dz):
        return self.normal*float(dz)

    def check(self,q):
        if not np.all(np.isfinite(q)&(q>=self.lo)&(q<=self.hi)):
            raise ValueError('joint range exceeded')

def inverse(J,w,damping):
    A=J.copy()
    A[3:]*=SCALE
    B=A.T/w[:,None]
    return np.linalg.solve(A@B+damping**2*E6,B.T).T

@dataclass
class Tune:
    # Residual phase lead (s) and moving friction allowance (rad), J1..J7.
    lag: list=field(default_factory=lambda:[0.]*7)
    friction: list=field(default_factory=lambda:[0.]*7)
    contour: float=.48
    integral: float=2.5
    tolerance: float=.16
    angle_deg: float=.25
    vmax: float=.55
    amax: float=1.8
    pace_mm: float=.65
    translation_scale: float=1.
    friction_curve: list | None=None
    response: dict | None=None

    def __post_init__(self):
        if self.response is not None:
            from .response import validate
            self.response=validate(self.response)
        if self.friction_curve is not None:
            from .friction import check_curves
            self.friction_curve=check_curves(self.friction_curve)
        if not .5<=float(self.translation_scale)<=1.:
            raise ValueError('无效的平移速度比例')
        self.lag=vec(self.lag,7).tolist()
        self.friction=vec(self.friction,7).tolist()
        scalars=[self.contour,self.integral,self.tolerance,self.angle_deg,self.vmax,self.amax,self.pace_mm]
        if not np.isfinite(scalars).all() or min(scalars[:2])<0 or min(scalars[2:])<=0:
            raise ValueError('invalid tuning')

def cap(v,r):
    return v*min(1.,r/max(norm(v),1e-15))

def smooth(t):
    return t*t*t*(10.+t*(-15.+6.*t))

def _plan(model,q0,p0,R0,delta,turn,w,n):
    q=q0.copy()
    rows=[q.copy()]
    for i,u in enumerate(np.arange(1,n+1)/n):
        target=p0+delta*u
        aim=rot(turn*u)@R0
        # One scalar geometric path parameter; precomputed weights may
        # vary along that path but are never updated from in-flight errors.
        weights=w[i] if np.ndim(w)==2 else w
        for _ in range(8):
            p,R,J=model.fk(q)
            error=np.concatenate((target-p,SCALE*rotation_error(aim,R)))
            if norm(error)<1e-6: break
            q+=cap(inverse(J,weights,.08)@error,.06)
        else: raise ValueError('IK unreachable')
        model.check(q)
        if norm(q-rows[-1])>.12: raise ValueError('discontinuous IK')
        rows.append(q.copy())
    return np.array(rows)

class Line:
    """One segment. Create outside the bus tick, call step once per fresh feedback."""
    def __init__(self,q,delta,speed=10.,*,model=None,tune=None,command=None,
                 turn=(0,0,0),weight=None,fixed=False,reverse_of=None):
        self.model=m=model or Model()
        self.tune=t=tune or Tune()
        self.q0=q=vec(q,7)
        m.check(q)
        self.p0,self.R0,_=m.fk(q)
        self.delta=vec(delta,3)
        self.turn=vec(turn,3)
        self.length=norm(self.delta)
        self.d=self.delta/max(self.length,1e-12)
        equivalent=max(self.length,SCALE*norm(self.turn))
        if self.length>1e-9 and norm(self.turn)>1e-9:
            raise ValueError('use separate rotation and translation segments')
        if not np.isfinite(speed) or speed<=0 or not np.isfinite(equivalent):
            raise ValueError('invalid speed or length')
        self.cmd=q.copy() if command is None else vec(command,7)
        m.check(self.cmd)
        self.fixed=bool((fixed or getattr(m,'native_follow',False)) and self.length>1.e-9
                        and norm(self.turn)<1.e-9)
        self.reverse_of=reverse_of
        if self.length>1.e-9 and norm(self.turn)<1.e-9:
            speed*=float(t.translation_scale)
        if self.fixed:
            # The command origin is the last acknowledged stationary hold.
            # Keep the sensor origin (self.p0, self.R0) solely for scoring.
            # A prior physical miss must not enlarge the next translation.
            q=self.cmd.copy()
            route_p,route_R,_=m.fk(q)
        else:
            route_p,route_R=self.p0,self.R0
        self.bias=self.cmd-q
        n=max(6,math.ceil(equivalent/1.2))
        if self.length>norm(m.end)*2+2*np.sum(norm(XYZ,axis=1)) or norm(self.turn)>np.pi+1e-8:
            raise ValueError('unreachable displacement or rotation beyond pi')
        # Compare equal-weight and J2-unloaded branches on short pure normal paths.
        weights=[1.] if weight is None else [float(weight)]
        if weight is None and 0<self.length<=15 and abs(self.d@m.normal)>.98:
            weights.extend([16.,64.])
        choices=[]
        if reverse_of is not None:
            if (not self.fixed or not reverse_of.fixed
                    or norm(reverse_of.delta+self.delta)>1.e-8
                    or np.max(abs(reverse_of.nodes[-1]-self.cmd))>1.e-8):
                raise ValueError('反向参考与刚执行的定姿段不一致')
            choices.append((0.,reverse_of.nodes[::-1].copy(),reverse_of.w.copy()))
            weights=[]
        for factor in weights:
            if not np.isfinite(factor) or factor<=0: raise ValueError('invalid J2 weight')
            w=np.ones(7); w[1]=factor
            try:
                nodes=_plan(m,q,route_p,route_R,self.delta,self.turn,w,n)
                m.check(nodes+self.bias)
            except (ValueError,np.linalg.LinAlgError):
                continue
            travel=np.abs(np.diff(nodes,axis=0)).sum(axis=0)
            cost=norm(travel)+4*travel[1]
            choices.append((cost,nodes,w))
        if not choices: raise ValueError('no continuous IK within joint range')
        _,self.nodes,self.w=min(choices,key=lambda x:x[0])
        self.friction_weighted=False
        if reverse_of is not None:
            self.friction_weighted=getattr(reverse_of,'friction_weighted',False)
        elif self.fixed and getattr(m,'native_follow',False) and t.friction_curve:
            from .friction import redundancy_weights,predicted_work
            nominal_duration=max(.18,1.875*equivalent/speed)
            cost=redundancy_weights(self.nodes,nominal_duration,t.friction_curve)
            # Reallocate only redundant motion. Hold both the Cartesian
            # target and orientation. Never boost torque, gain or angular
            # travel to push through a stationary axis.
            if np.max(cost)>1.001:
                try:
                    candidate=_plan(m,q,route_p,route_R,self.delta,self.turn,self.w*cost,n)
                    before=np.sum(abs(np.diff(self.nodes,axis=0)),axis=0)
                    after=np.sum(abs(np.diff(candidate,axis=0)),axis=0)
                    if (np.max(abs(candidate-self.nodes))<=.003
                            and norm(after)<=norm(before)*1.02 and np.max(after)<=np.max(before)*1.02
                            and predicted_work(candidate,nominal_duration,t.friction_curve)<
                                predicted_work(self.nodes,nominal_duration,t.friction_curve)):
                        self.nodes=candidate
                        self.w=self.w*cost
                        self.friction_weighted=True
                except (ValueError,np.linalg.LinAlgError):
                    pass  # Original, checked geometric candidate is intact.
        self.tangent=np.gradient(self.nodes,axis=0,edge_order=2)
        self.tangent[0]=self.nodes[1]-self.nodes[0]
        self.tangent[-1]=self.nodes[-1]-self.nodes[-2]
        jp=np.max(abs(np.diff(self.nodes,axis=0)))*n
        ja=np.max(abs(np.diff(self.nodes,n=2,axis=0)))*n*n
        self.duration=max(.18,1.875*equivalent/speed,2.35*jp/t.vmax,
                          math.sqrt((8*jp+5*ja)/t.amax))
        self.drive=None
        self.drive_nm=None
        if self.fixed and getattr(m,'native_follow',False) and t.response and self.length<=15.:
            from .response import Feed
            self.drive=Feed(t.response,self.q0,self.cmd,self.nodes[-1],self.p0)
            # The phase is shared by seven axes. Never speed up to recover
            # lost wall-clock ticks or exceed the caller's speed.
            self.duration=max(self.duration,.74+.21*self.length)
        self.ref_speed_span=2.35*jp
        if reverse_of is not None:self.duration=max(self.duration,reverse_of.duration)
        self.u=self.elapsed=self.stable=self.settle_time=0.
        self.arrival_target=t.tolerance
        self.scale=1.
        self.peak=self.height_peak=self.reverse=self.best_s=0.
        self.vel=np.zeros(7)
        self.correction=np.zeros(7)
        self.I=np.zeros(6)
        self.state='running'
        self.last_stamp=None
        self.last=None
        self.last_nominal=q.copy()
        self.last_metrics={}

    def sample(self,u):
        """Nominal path, u in [0,1] is distance fraction, not clock fraction."""
        if self.fixed:
            from .reference import sample_fixed
            return sample_fixed(self,u)[0]
        y=np.clip(u,0.,1.)*(len(self.nodes)-1)
        i=min(int(y),len(self.nodes)-2)
        z=y-i
        a,b=self.nodes[i:i+2]
        da,db=self.tangent[i:i+2]
        return a+(b-a)*z*z*(3-2*z)+z*(1-z)*((1-z)*da-z*db)

    def cancel(self):
        self.state='cancelled'

    def step(self,q,dq=None,dt=.01,*,stamp=None,tip=None,stop=False):
        """Return (state, 3x7 reference or None, metrics). Terminal failure -> host stop."""
        if stop: self.cancel()
        if self.state in ('cancelled','fault','timeout'):
            return self.state,None,self.last_metrics.copy()
        if self.state=='done':
            return self.state,self.last.copy(),self.last_metrics.copy()
        try:
            if not math.isfinite(dt) or not 0<dt<=.1: raise ValueError('invalid feedback interval')
            if stamp is not None:
                if not math.isfinite(stamp) or (self.last_stamp is not None and stamp<=self.last_stamp):
                    raise ValueError('feedback clock did not advance')
                self.last_stamp=stamp
            q=vec(q,7)
            self.model.check(q)
            dq=vec(dq,7) if dq is not None else (q-getattr(self,'prev_q',self.q0))/dt
            self.prev_q=q.copy()
            return self._step(q,dq,dt,tip)
        except (ValueError,ArithmeticError,np.linalg.LinAlgError,TypeError) as exc:
            self.state='fault'
            self.last_metrics['reason']=str(exc)
            return self.state,None,self.last_metrics.copy()

    def _step(self,q,dq,h,tip):
        if self.fixed:
            from .reference import fixed_tick
            return fixed_tick(self,q,dq,h,tip)
        t=self.tune
        p,R,J=self.model.fk(q)
        # Optional synchronized external position, expressed in this same table frame.
        if tip is not None:
            observed=vec(tip,3)
            if not hasattr(self,'tip_origin'):
                self.tip_origin=observed-p
            p=observed-self.tip_origin
        dp=p-self.p0
        s=float(dp@self.d)
        cross=dp-self.d*s
        height=float(dp@self.model.normal)
        self.peak=max(self.peak,norm(cross))
        self.height_peak=max(self.height_peak,abs(height))
        self.best_s=max(s,self.best_s)
        self.reverse=max(self.reverse,self.best_s-s)
        f=smooth(self.u)
        rotation=rotation_error(rot(self.turn*f)@self.R0,R)
        e=self.delta*f-dp
        lag=abs(f*self.length-s)
        # Task-space speed scaling, shared by all axes. Not an arrival gate.
        burden=max(norm(cross),.4*lag,.30*SCALE*norm(rotation))
        desired=1/math.sqrt(1+(burden/t.pace_mm)**2)
        self.scale+=np.clip(desired-self.scale,-5*h,2*h)
        self.elapsed+=h
        self.u=min(1.,self.u+self.scale*h/self.duration)
        nominal=self.sample(smooth(self.u))
        nominal_v=(nominal-self.last_nominal)/h
        self.last_nominal=nominal
        err=np.concatenate((e,rotation*SCALE))
        # Correct contour more strongly than progress. Integral is bounded in task space.
        gain_err=err.copy()
        gain_err[:3]-=.70*self.d*(e@self.d)
        gain_err[3:]*=.55
        if self.u>=1: gain_err=err.copy()
        self.I=cap(self.I+cap(gain_err,2.)*t.integral*h,2.5)
        correction=inverse(J,np.ones(7),3.)@(t.contour*cap(gain_err,3.)+self.I)
        correction+=np.asarray(t.lag)*nominal_v+np.asarray(t.friction)*np.tanh(nominal_v/.022)
        self.correction+=(cap(correction,.038)-self.correction)*(1-math.exp(-h/.045))
        target=nominal+self.bias+self.correction
        # Bounded tracking including correction. Stop distance limits approach velocity.
        diff=target-self.cmd
        want=np.sign(diff)*np.minimum(abs(diff)/h,
                     np.sqrt((.5*t.amax*h)**2+2*t.amax*abs(diff))-.5*t.amax*h)
        want*=min(1.,t.vmax/max(1e-12,max(abs(want))))
        dv=want-self.vel
        vel=self.vel+np.clip(dv,-t.amax*h,t.amax*h)
        acc=(vel-self.vel)/h
        self.cmd=self.cmd+h*vel
        self.vel=vel
        self.model.check(self.cmd)
        endpoint=norm(self.delta-dp)
        angle=np.degrees(norm(rotation_error(rot(self.turn)@self.R0,R)))
        self.last_metrics=dict(progress_mm=s,cross_mm=float(norm(cross)),peak_mm=float(self.peak),
            dz_mm=height,height_peak_mm=float(self.height_peak),reverse_mm=float(self.reverse),
            remaining_mm=float(endpoint),angle_deg=float(angle),fraction=float(smooth(self.u)),
            scale=float(self.scale),elapsed_s=float(self.elapsed))
        if self.u>=1:
            self.state='settling'
            self.settle_time+=h
            # A sequence aims for a finer hold to limit drift. The normal arrival
            # tolerance remains available if the tighter target cannot settle.
            tolerance=self.arrival_target if self.settle_time<1.5 else t.tolerance
            ok=(endpoint<tolerance and angle<t.angle_deg and max(abs(dq))<.012
                and max(abs(vel))<min(.003,t.amax*h))
            self.stable=self.stable+h if ok else 0.
            if self.stable>=.08:
                self.state='done'
                self.vel=np.zeros(7)
                acc=np.zeros(7)
        if self.elapsed>self.duration*3+3 and self.state!='done':
            self.state='timeout'
            return self.state,None,self.last_metrics.copy()
        self.last=np.stack([self.cmd,self.vel,acc])
        return self.state,self.last.copy(),self.last_metrics.copy()

class Sequence:
    """Maintain a single datum for successive moves. Reset after intentional repositioning."""
    def __init__(self,q,model=None,tune=None,*,fixed=False):
        self.model=model or Model()
        self.anchor=self.model.fk(q)[0]
        self.offset=np.zeros(3)
        self.tune=tune or Tune()
        self.active=None
        self.fixed=bool(fixed or getattr(self.model,'native_follow',False))
        self.last_fixed=None
    def move(self,q,delta,speed=10.,command=None):
        if self.active is not None and self.active.state!='done':
            raise RuntimeError('finish previous segment or restart from measured pose')
        dest=self.offset+vec(delta,3)
        d=vec(delta,3) if self.fixed else self.anchor+dest-self.model.fk(q)[0]
        back=self.last_fixed
        if (back is not None and (norm(back.delta+d)>1.e-8
                or np.max(abs(back.nodes[-1]-(q if command is None else command)))>1.e-8)):
            back=None
        line=Line(q,d,speed,model=self.model,tune=self.tune,command=command,
                  fixed=self.fixed,reverse_of=back)
        if self.fixed:self.last_fixed=None if back is not None else line
        line.arrival_target=min(self.tune.tolerance,.06)
        self.active=line
        self.offset=dest
        return line
