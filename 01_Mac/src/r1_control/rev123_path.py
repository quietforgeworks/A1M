"""MoveL at the calibrated plug, MoveJ for checked transits. Angles in radians."""
from __future__ import annotations
import math
import numpy as np
from scipy.interpolate import BSpline, CubicHermiteSpline
from scipy.spatial.transform import Rotation
from .rev123 import DT,geometry_core

def transform(position,rotation):
    T=np.eye(4);T[:3,:3]=rotation;T[:3,3]=position
    if not np.isfinite(T).all():raise ValueError('笛卡尔目标无效')
    return T

def _motion(nodes):
    padded=np.pad(nodes,((1,1),(0,0)),mode='edge')
    velocity=(padded[2:]-padded[:-2])/(2*DT)
    acceleration=np.diff(padded,n=2,axis=0)/(DT*DT)
    velocity[[0,-1]]=0.;acceleration[[0,-1]]=0.
    return velocity,acceleration

def peaks(q,v,a):
    # Include the starts and stops, with both sides of the command extended at rest.
    extended=np.pad(q,((3,3),(0,0)),mode='edge')
    def peak(x):return np.max(abs(x),axis=0)
    return np.stack([np.maximum(peak(v),peak(np.diff(extended,axis=0))/DT),
                     np.maximum(peak(a),peak(np.diff(extended,2,axis=0))/DT**2),
                     np.maximum(peak(np.diff(a,axis=0))/DT,
                                peak(np.diff(extended,3,axis=0))/DT**3)])

def arrival_clock(nodes,distances):
    """Map every original time knot to *later* arrival, based on the live tip-to-port range."""
    gaps=np.asarray(distances,float)
    if gaps.shape!=(len(nodes),) or not np.isfinite(gaps).all():raise ValueError("无效靠近距离")
    # Saturated quintic easing, C2 at the joins. Do not double-slow
    # precision-only moves, which already run at their own lower caps.
    if gaps[0]-gaps[-1]<8. or gaps[0]<16. or gaps[-1]>42.:return None
    u=np.clip((gaps-7.)/38.,0.,1.)
    factor=.48+.52*u**3*(10.+u*(-15.+6.*u))
    t=np.cumsum(np.r_[0.,.5*(1./factor[1:]+1./factor[:-1])])
    return t

def retime(nodes,limits,minimum=0.,distances=None,*,continuous=None):
    """One clamped quintic B-spline for all checked waypoints and all seven axes.

    Repeated start/end controls enforce zero speed and acceleration at rest.
    A derivative control-hull bound determines the duration before sampling.
    The pose and safety checks downstream consume this exact reference.
    """
    q=np.asarray(nodes,float)
    if q.ndim!=2 or q.shape[1]!=7 or len(q)<2 or not np.isfinite(q).all():
        raise ValueError('轨迹样本无效')
    profile=arrival_clock(q,distances) if distances is not None else None
    seconds=profile if profile is not None else np.arange(len(q),dtype=float)
    base=float(seconds[-1])
    # Seven-degree clamped spline: four coincident controls at each
    # endpoint match position and zero velocity, acceleration and jerk.
    degree=7 if continuous is not None else 5
    knots=np.r_[np.zeros(degree),seconds,np.full(degree,base)]
    pad=(degree-1)//2
    controls=np.pad(q,((pad,pad),(0,0)),mode='edge')
    curve=BSpline(knots,controls,degree,extrapolate=False,axis=0)
    bounds=[]
    c=controls;t=knots
    for k in (degree,degree-1,degree-2):
        c=k*np.diff(c,axis=0)/(t[k+1:-1]-t[1:-k-1])[:,None]
        t=t[1:-1]
        bounds.append(np.max(abs(c),axis=0))
    bounds=np.stack(bounds)
    scale=np.max((bounds/limits)**np.array([[1.],[.5],[1./3.]]))
    if not math.isfinite(scale):raise ValueError('样条导数无效')
    n=max(6,math.ceil(minimum/DT),math.ceil(base*max(1.,scale/DT)))
    for _ in range(4):
        if n>12000:raise ValueError('超过单段运动时长范围')
        u=np.linspace(0.,base,n+1)
        rate=base/(n*DT)
        nodes=curve(u);v=curve(u,1)*rate;a=curve(u,2)*rate**2
        nodes[0]=q[0];nodes[-1]=q[-1]
        v[[0,-1]]=0.;a[[0,-1]]=0.
        peak=peaks(nodes,v,a)
        ratio=float(np.max((peak/limits)**np.array([[1.],[.5],[1./3.]])))
        if not math.isfinite(ratio):raise ValueError('轨迹数值异常')
        if ratio<=1.00000001:
            if continuous is not None:
                # Evaluate the original spline between clock ticks. A second
                # quintic interpolation would lose jerk continuity.
                continuous.extend((curve,rate))
                peak=np.maximum(peak,bounds*rate**np.arange(1,4)[:,None])
            return np.stack((nodes,v,a),axis=1),peak
        n=math.ceil(n*ratio*1.01)
    raise ValueError('样条不满足驱动运动约束')

def quintic_sample(a,b,u):
    """Match q, dq, ddq at both ends for sub-cycle evaluation."""
    x=a[0];v=a[1]*DT;w=.5*a[2]*(DT*DT)
    dx=b[0]-x-v-w
    dv=b[1]*DT-v-2*w
    da=b[2]*DT*DT-2*w
    c3=10*dx-4*dv+.5*da
    c4=-15*dx+7*dv-da
    c5=6*dx-3*dv+.5*da
    out=np.empty((3,7))
    out[0]=x+u*(v+u*(w+u*(c3+u*(c4+u*c5))))
    out[1]=(v+u*(2*w+u*(3*c3+u*(4*c4+u*5*c5))))/DT
    out[2]=(2*w+u*(6*c3+u*(12*c4+u*20*c5)))/(DT*DT)
    return out

class RobotunePath:
    """Preflight the actual reference that the 8-channel single writer consumes."""
    transition_time=None
    landing_trims=()
    micro_step=None
    home_min_scale=1.
    home_max_step=0.
    free_alignment=False
    def __init__(self,nodes,measured,cap,kind,*,protect=False,minimum=0.,axis=None,distances=None,departure_opening=None,c3=False):
        self.kind=kind
        p=geometry_core().params()
        self.limits=np.stack((np.minimum(p['joint_vel'],cap),p['joint_acc'],p['joint_jerk']))
        if not np.isfinite(self.limits).all() or np.min(self.limits)<=0:raise ValueError('限速无效')
        self.spline=[] if c3 else None
        self.samples,self.peaks=retime(nodes,self.limits,minimum,distances,continuous=self.spline)
        self._spline_samples=self.samples if c3 else None
        self.range_easing=distances is not None and arrival_clock(nodes,distances) is not None
        q=self.samples[:,0]
        margin=math.radians(2.)
        self.departing=departure_opening is not None
        if self.departing:
            from .usbc.departure import verify_departure
            if kind!='MoveJ' or not 0.<=departure_opening<=1. or axis is not None:
                raise ValueError("启动边缘仅允许已验证的高位转场")
            verify_departure(np.degrees(q),departure_opening)
        elif np.any(q<=p['lo']+margin) or np.any(q>=p['hi']-margin):
            raise ValueError('关节轨迹余量不足')
        self.start=q[0].copy();self.goal=q[-1].copy()
        self.measured_start=np.asarray(measured,float).copy()
        if self.measured_start.shape!=(7,) or not np.isfinite(self.measured_start).all():
            raise ValueError('起点反馈无效')
        self.samples.setflags(write=False)
        self.elapsed=0.
        self.duration=(len(q)-1)*DT
        self.protect=protect
        self.axis=None if axis is None else np.asarray(axis,float).copy()
        self.done=False
        self.clock_scale=1.
        self.blocked_count=0
        self.compliance=None
        self.relief_ramp=0.
        self.peak_relief=0.
        self.compliant_ticks=0
        self.entry_gate=None
        self.entry_rejected=None
        self.capture_clock=None
        self.capture_time=0.
        self.capture_started=False
        self.max_capture_fraction=0.

    def transverse_compliance(self,engine,packet,measured,now,dt):
        """Bound the lateral spring only after vision confirms engagement.
        No compliance on a stale observation, unconfirmed grip or blocked pull.
        """
        monitor=self.compliance
        if monitor is None or self.done or self.entry_rejected is not None:return packet
        carrier=monitor.carrier
        fresh=(carrier is not None and carrier.shift is not None and len(carrier.good)>=2
            and carrier.good[-1][-1]>.25 and 0<=now-carrier.last*1.e-9<.13
            and len(monitor.buffer)>=5 and 0<=now-monitor.last<.045
            and all(abs(x[1])<.48 for x in monitor.buffer[-5:]))
        if not fresh:
            self.relief_ramp=0.
            return packet
        self.relief_ramp=min(1.,self.relief_ramp+dt/.085)
        x=min(self.relief_ramp,max(0.,(self.duration-self.elapsed)/.09))
        gain=.24*x**3*(10.-15.*x+6.*x*x)
        relief=engine.lateral_relief(measured,self.calibrated_offsets,self.calibrated_tool,
                                    self.axis,packet,gain)
        amount=float(np.max(abs(relief)))
        if amount>0.:
            packet[:,2]+=relief
            self.compliant_ticks+=1
            self.peak_relief=max(self.peak_relief,amount)
        return packet

    def protect_entry(self,gate,tool,calibration_bias):
        if self.axis is None or self.axis[2]<=0:raise ValueError('仅入孔段允许连续入口')
        if not (np.isfinite([gate.gap_mm,gate.command_gap_mm]).all() and
                min(gate.gap_mm,gate.command_gap_mm)>1.5):
            raise ValueError('入口起点不在可复测区')
        self.entry_gate=gate
        self.entry_tool=tool.copy()
        self.entry_bias=calibration_bias.copy()
        self.entry_engine=geometry_core()
        self.entry_rim=self._entry_height(self.start)-gate.command_gap_mm
        self.entry_sensor=self._entry_height(self.measured_start)-gate.gap_mm

    def _entry_height(self,q):
        pose=self.entry_engine.fk(q+self.entry_bias,self.entry_tool)
        return float(1000.*(pose[:3,3]@self.axis))

    def check_entry(self,reference,measured,now):
        gate=self.entry_gate
        if gate is None:return True
        heartbeat=gate.heartbeat_s
        if not math.isfinite(heartbeat) or not -.02<=now-heartbeat<=.12:
            self.entry_rejected='监测超时'
            return False
        if gate.allow_entry:return True
        if getattr(gate,'wait_expired',False):
            self.entry_rejected='等待入口新帧超时'
            return False
        physical=self._entry_height(measured)-self.entry_sensor
        command=self._entry_height(reference)-self.entry_rim
        if min(physical,command)<=1.5:
            self.entry_rejected='未取得连续新帧确认'
            return False
        return True

    def validation_paths(self,*,prefix_only=False):
        q=self.samples[:,0]
        n=max(2,int(np.ceil((len(q)-1)*.25))+1)
        yield np.degrees(q[:n] if prefix_only else q)
        if not np.array_equal(self.measured_start,self.start):
            x=np.linspace(0.,1.,n)[:,None]
            corrected=q[:n]+(1.-x)**3*(1.+3.*x+6.*x*x)*(self.measured_start-self.start)
            yield np.degrees(corrected)

    def at(self,t):
        u=max(0.,t)/DT
        i=int(u)
        if i>=len(self.samples)-1:return self.samples[-1].copy()
        if u-i<1e-10:return self.samples[i].copy()
        if self.spline and self.samples is self._spline_samples:
            curve,rate=self.spline
            x=t*rate
            return np.stack((curve(x),curve(x,1)*rate,curve(x,2)*(rate*rate)))
        return quintic_sample(self.samples[i],self.samples[i+1],u-i)

    def position(self,t):
        return self.at(t)[0]

    def brake_suffix(self):
        """A C2 deceleration on the same checked curve, for a changed free-space view only."""
        i=int(math.ceil(self.elapsed/DT))+4
        count=len(self.samples)-1
        remain=count-i
        if remain<18 or self.clock_scale<.999999:return None
        q=self.samples[:,0]
        curve=CubicHermiteSpline(np.arange(len(q))*DT,q,self.samples[:,1])
        for n in (15,20,25,32,40,50,62,78,96,120):
            if n+3>=remain:break
            # d(time)/dt = 1-smoothstep5(u); derivatives vanish at both joins.
            x=np.linspace(0.,1.,n+1)
            mapped=DT*(i+n*(x-x**4*(2.5-3.*x+x*x)))
            suffix=curve(mapped)
            samples=np.concatenate([q[:i+1],suffix[1:]])
            v,a=_motion(samples)
            ref=np.stack([samples,v,a],axis=1)
            ref[:i+1]=self.samples[:i+1]
            peak=peaks(ref[:,0],ref[:,1],ref[:,2])
            if np.any(peak>self.limits+1e-7):continue
            if (np.any(abs(np.diff(ref[:,1],axis=0))/DT>self.limits[1]+1e-8) or
                    np.any(abs(np.diff(ref[:,2],axis=0))/DT>self.limits[2]+1e-8)):continue
            ref.setflags(write=False)
            return i,ref,peak
        return None

    def install_brake(self,proposal):
        i,ref,peak=proposal
        if self.elapsed>i*DT or self.done or self.clock_scale<.999999:return False
        self.samples=ref;self.peaks=peak;self.goal=ref[-1,0].copy()
        self.duration=(len(ref)-1)*DT
        return True

    def set_capture_clock(self,initial):
        """Re-time a verified axial path without ever exceeding its peak rate.
        The two rate changes join with zero velocity/acceleration derivatives.
        Use conservative chain-rule bounds on the joint derivatives.
        """
        if self.axis is None or self.axis[2]<=0 or self.elapsed!=0:return False
        if not .45<=initial<=1.:return False
        if initial==1.:return False
        for t in (.36,.48,.60,.80,1.05,1.35):
            ds=1.875*(1.-initial)/t
            dds=5.774*(1.-initial)/(t*t)
            vel,acc,jerk=self.peaks
            if (np.all(acc+ds*vel<=self.limits[1]) and
                np.all(jerk+3.*ds*acc+dds*vel<=self.limits[2])):
                self.capture_clock=initial,t
                self.clock_scale=initial
                return True
        return False

    def capture_scale(self,h):
        if self.capture_clock is None:return 1.
        initial,duration=self.capture_clock
        if getattr(self.compliance,'capture_ready',False):self.capture_started=True
        if self.capture_started:self.capture_time=min(duration,self.capture_time+h)
        u=self.capture_time/duration
        fraction=u**3*(10.+u*(-15.+6.*u))
        self.max_capture_fraction=fraction
        return initial+(1.-initial)*fraction

    def next_sample(self,previous,measured,h,cap,pace):
        # Use one phase for all axes. Under a live derate, never clip the
        # position of individual joints independently or replay missed ticks.
        previous_scale=self.clock_scale
        requested=min(self.capture_scale(h),cap/max(1.e-9,float(self.peaks[0].max())))
        requested=min(requested,getattr(self.compliance,'transverse_scale',1.))
        requested=min(requested,getattr(self.entry_gate,'pace_scale',1.))
        if getattr(self,'home_transfer',False):
            # Ease before a following-error gate. Use only lag opposing the
            # next step, never slow a joint already reducing its error.
            from .protection import limits
            lead=np.degrees(previous-measured)
            forward=self.position(min(self.duration,self.elapsed+h*requested))-previous
            bounds=np.full(7,float(limits['tracking']));bounds[1]=limits['j2']
            edge=bounds*bounds/(bounds+math.degrees(cap*h))
            ratio=np.max(np.where(lead*forward>0.,abs(lead)/edge,0.))
            x=min(1.,max(0.,(ratio-.45)/.50))
            target=requested*(1.-.85*x*x*x*(10.+x*(-15.+6.*x)))
            requested=min(requested,max(previous_scale-h*4.,target))
        scale=min(requested,previous_scale+h*3.)
        step=max(0.,min(cap,float(self.limits[0].max()))*h)
        trial=min(self.duration,self.elapsed+h*scale)
        ref=self.at(trial)
        _,axis=pace(previous,ref[0],measured,step)
        blocked=axis is not None or np.max(abs(ref[0]-previous))>step+1e-10
        if blocked:
            self.blocked_count+=1
            lo,hi=0.,scale
            for _ in range(10):
                s=.5*(lo+hi)
                test=self.position(self.elapsed+h*s)
                _,bad=pace(previous,test,measured,step)
                if bad is not None or np.max(abs(test-previous))>step+1e-10:hi=s
                else:lo=s
            scale=lo
            trial=min(self.duration,self.elapsed+h*scale)
            ref=self.at(trial)
        self.elapsed=trial
        if getattr(self,'home_transfer',False):
            self.home_min_scale=min(self.home_min_scale,float(scale))
            self.home_max_step=max(self.home_max_step,float(h))
        self.clock_scale=scale
        self.done=self.elapsed>=self.duration-1e-10
        if self.done:
            ref=self.samples[-1].copy()
        elif scale!=1. or previous_scale!=1.:
            # Stop advancing the reference if a safety gate closes. Suppress the
            # inertial transient of a hard gate; never kick the joint forward.
            ref[2]*=scale*scale
            if not blocked:
                ref[2]+=ref[1]*((scale-previous_scale)/h)
                ref[2]=np.clip(ref[2],-self.limits[1],self.limits[1])
            ref[1]*=scale
        return ref,axis,scale

def manual_route(arm,xyz,rpy,branch_ref):
    """Manual jog/absolute target. Use workbench yaw and the 120 mm TCP, not the USB tip."""
    with arm._lock:
        arm._require_connected_locked()
        if arm.mode!=arm._cartesian_mode:raise RuntimeError('未进入笛卡尔模式')
        if arm._cartesian_trajectory is not None or arm._vel_teleop_active:
            raise RuntimeError('上段轨迹尚未结束')
        snap=arm._mode_entry_feedback_locked()
        measured=np.array([f.q for f in snap.arm])
        command=arm._q_cmd.copy()
        tcp=transform(arm.config.tcp_offset_xyz_m,arm.kin.rpy_to_matrix(arm.config.tcp_offset_rpy_rad))
        yaw=Rotation.from_euler('z',arm.kin.base_yaw_deg,degrees=True).as_matrix()
        target=transform(xyz,arm._cart_rot if rpy is None else arm.kin.rpy_to_matrix(rpy))
        target[:3]=yaw.T@target[:3]
        cap=arm.config.max_joint_speed_rad_s*arm._speed_scale
        floor=arm.config.workspace_min_z_m
        if target[2,3]<floor:raise ValueError('目标低于工作平面')
        if branch_ref is not None:
            fk=arm.kin.fk(branch_ref)
            if (rpy is None or np.linalg.norm(fk.position-xyz)>1e-7 or
                arm.kin.orientation_error_rad(fk.rotation,yaw@target[:3,:3])>1e-6):
                raise ValueError('构型参考与末端目标不一致')
    core=geometry_core()
    nodes=core.line(command,np.zeros(7),tcp,target,math.radians(2.05),cap,.10,.50,.10)
    if len(nodes)==1:
        nodes=np.repeat(nodes,2,axis=0)
    path=RobotunePath(nodes,measured,cap,'MoveL/manual')
    if branch_ref is not None and np.max(abs(path.goal-branch_ref))>math.radians(1.5):
        raise ValueError('目标分支不一致')
    for joint in path.samples[:,0]:
        pos=core.fk(joint,tcp)[:3,3]
        if pos[2]<floor or (pos[2]<.22 and np.linalg.norm(pos[:2])<.14
                       and np.linalg.norm(pos[:2])<np.linalg.norm(core.fk(command,tcp)[:2,3])-1e-7):
            raise ValueError('工作平面或底座保护')
    if not arm.start_cartesian_trajectory(path):raise RuntimeError('起点变化，请从新反馈规划')
    return arm.state_dict()
