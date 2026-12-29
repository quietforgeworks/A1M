"""Operator-initiated Robotune enable with automatic inward-only limit recovery."""
from dataclasses import dataclass
import math
import time
import numpy as np

@dataclass(frozen=True)
class Startup:
    initial:np.ndarray
    goal:np.ndarray
    axes:tuple
    aperture:float

def actual_plan(initial,goal,opening):
    """Read the SDK result; do not compute a second set of joint limits."""
    q=np.array(initial,float,copy=True)
    goal=np.array(goal,float,copy=True)
    axes=tuple(int(i+1) for i in np.flatnonzero(abs(goal-q)>1.e-8))
    return Startup(q,goal,axes,float(opening))

class Unsettled(RuntimeError):pass

def idle_check(state):
    if (state['mode']!='idle' or state.get('fault') or state.get('stop_unconfirmed')
            or state.get('stale_channels') or state.get('stream_blocked')
            or not state['gravity_comp'] or state['gravity_scale']!=1.
            or state.get('motion_active') or len(state['joints'])!=7):
        raise RuntimeError('仅允许从无故障、静止且反馈完整的松解状态使能')
    g=state.get('gripper')
    if not g or not g['detected'] or g['mode'] or g.get('active') or g['fault'] or g['error_code']:
        raise RuntimeError('夹爪不在空闲状态，禁止自动回限')
    for i,j in enumerate(state['joints']):
        if (j['mode'] or j['error_code'] or not math.isfinite(j['dq_rad_s']) or
            not 43.<j['voltage_v']<52. or j['temp_c']>=j['thermal_limit_c']):
            raise RuntimeError(f'J{i+1} 的反馈不允许启动')
    for i,j in enumerate(state['joints']):
        if abs(j['dq_rad_s'])>=.04:raise Unsettled(f'J{i+1} 的反馈不允许启动')
    return np.array([j['q_rad'] for j in state['joints']])

def settled(operator,cancelled):
    until=time.monotonic()+.35
    while True:
        if cancelled():raise RuntimeError('现场已取消')
        s,_=operator.feedback(grip=True)
        # Retry velocity jitter only. All other interlocks remain immediate.
        try:return s,idle_check(s)
        except Unsettled:
            if time.monotonic()>=until:raise
            time.sleep(.012)

def prepare(operator,cancelled):
    if cancelled():raise RuntimeError('现场已取消')
    s,q=settled(operator,cancelled)
    from .startup_motion import prime
    prime(q)
    # Mesh preparation happens outside the arm lock. Pair the SDK request
    # with the latest actual feedback if the cache was cold.
    s,q=settled(operator,cancelled)
    return actual_plan(q,q,s['gripper']['opening'])

def verify(operator,plan,cancelled):
    arm=operator.arm
    start=time.monotonic();end=start+arm.config.soft_start_s+30.
    count=0;last=None
    while time.monotonic()<end:
        if cancelled():raise RuntimeError('现场已取消')
        s,ts=operator.feedback(grip=True)
        if s['fault'] or s['mode']!='cartesian' or s['stale_channels'] or s['stop_unconfirmed']:
            raise RuntimeError('回限时驱动或反馈异常')
        if s.get('startup_aborted'):raise RuntimeError("回限偏离预定路径，保持当前位置")
        if not s.get('startup_recovery') and time.monotonic()-start>=arm.config.soft_start_s:
            q=np.array([j['q_rad'] for j in s['joints']])
            if (all(j['mode']==1 and abs(j['dq_rad_s'])<=.04 for j in s['joints'])
                    and (not plan.axes or np.max(abs(q-plan.goal))<math.radians(.75))):
                if last is None or all(a>b for a,b in zip(ts,last,strict=True)):
                    last=ts;count+=1
                if count>=3:
                    return s
            else:count=0
        time.sleep(.012)
    raise RuntimeError("回限实际位置未确认，禁止进入自动任务")


class EnableTrace:
    """Bounded capture for the 100 Hz enable window. Never writes in tick.

    The normal hold takes ~56 frames. 4096 covers the full 30.5 s recovery
    timeout, with a margin. Keep the original min/max independent of this
    diagnostic buffer, even if the recording is truncated.
    """
    CAPACITY=4096

    def __init__(self,initial_z,initial_stamps):
        self.initial_z=float(initial_z)*1000.
        self.initial_stamps=tuple(int(x) for x in initial_stamps)
        self.n=0
        self.dropped=0
        self.error=None
        self.times=np.empty((self.CAPACITY,8),dtype=np.int64)
        self.height=np.empty(self.CAPACITY)
        self.measured=np.empty((self.CAPACITY,7,4))
        self.packet=np.empty((self.CAPACITY,7,5))

    def add(self,now,z,feedback,joints,packet):
        i=self.n
        if self.error or i>=self.CAPACITY:
            self.dropped+=1
            return
        try:
            self.times[i,0]=round(now*1.e9)
            for j,m in enumerate(joints,1):
                self.times[i,j]=m.stamp_ns
            self.height[i]=z
            self.measured[i]=feedback[:,:4]
            self.packet[i]=packet
            self.n=i+1
        except Exception as exc:
            # Recording failures must never abort or modify motor control.
            self.error=type(exc).__name__
            self.dropped+=1

    def report(self,planner):
        """Called by the operator outside the arm lock, after capture stops."""
        n=self.n
        out=dict(captured=n,dropped=self.dropped,error=self.error,
                 start_tcp_z_mm=self.initial_z,initial_joint_stamp_ns=list(self.initial_stamps))
        if not n:return out
        z=self.height[:n]
        ticks=self.times[:n,0]
        stamp=self.times[:n,1:]
        sample=self.measured[:n]
        command=self.packet[:n]
        if not (np.isfinite(z).all() and np.isfinite(sample).all() and np.isfinite(command).all()):
            return dict(captured=n,dropped=self.dropped,error='nonfinite')
        skew=(stamp.max(1)-stamp.min(1))*1.e-6
        peak=int(np.argmax(z));low=int(np.argmin(z))
        indices={0,n-1}
        for center in (0,peak,low):
            indices.update(range(max(0,center-3),min(n,center+4)))
        if n>1:
            # Preserve the largest one-cycle change even when it is not an extremum.
            jump=int(np.argmax(abs(np.diff(z))))+1
            indices.update((jump-1,jump))
            out.update(largest_step_index=jump,largest_step_mm=float(z[jump]-z[jump-1]))
        def around(index):
            return float(np.median(z[max(0,index-1):min(n,index+2)]))
        # Host cycle time and hardware reception stamps use different clocks.
        # The two must not be subtracted; age is sampled on the bus clock.
        frames=[]
        for i in sorted(indices):
            q,dq,tau,age=sample[i].T
            cmd,vel,ff,kp,kd=command[i].T
            calculated=float(planner.fk(q).position[2])*1000.
            frames.append(dict(index=i,monotonic_ns=int(ticks[i]),joint_stamp_ns=stamp[i].tolist(),
                 stamp_skew_ms=float(skew[i]),age_ms=(age*1000.).tolist(),
                 delta_z_mm=float(z[i]),raw_z_mm=self.initial_z+float(z[i]),
                 recomputed_z_mm=calculated if math.isfinite(calculated) else None,
                 q_rad=q.tolist(),dq_rad_s=dq.tolist(),tau_nm=tau.tolist(),
                 cmd_q_rad=cmd.tolist(),cmd_dq_rad_s=vel.tolist(),tau_ff_nm=ff.tolist(),
                 kp=kp.tolist(),kd=kd.tolist()))
        out.update(first_monotonic_ns=int(ticks[0]),peak_index=peak,
                   peak_monotonic_ns=int(ticks[peak]),trough_index=low,
                   peak_delta_z_mm=float(z[peak]),peak_median3_mm=around(peak),
                   trough_delta_z_mm=float(z[low]),trough_median3_mm=around(low),
                   max_skew_ms=float(skew.max()),max_age_ms=float(sample[:,:,3].max()*1000.),
                   max_speed_rad_s=float(abs(sample[:,:,1]).max()),
                   nonadvancing_stamp_count=(np.diff(stamp,axis=0)<=0).sum(0).tolist(),
                   initial_delta_z_mm=z[:80].round(6).tolist(),frames=frames)
        return out

def retry_held(operator,cancelled):
    """Replan from the current powered hold without dropping drive mode."""
    operator.usable()
    arm=operator.arm
    rt=arm._rt
    def read():
        if cancelled():raise RuntimeError('现场已取消')
        s,_=operator.feedback(grip=True)
        g=s['gripper']
        if (not rt.startup_aborted or rt.starting or s['mode']!='cartesian'
            or s['fault'] or s['stop_unconfirmed'] or s['stale_channels']
            or s['stream_blocked'] or s['motion_active'] or not s['gravity_comp']
            or s['gravity_scale']!=1. or g['active'] or g['mode'] or g['fault'] or g['error_code']
            or arm._cartesian_trajectory is not None or arm._vel_teleop_active
            or any(j['mode']!=1 or j['error_code'] or abs(j['dq_rad_s'])>=.04
                   or j['temp_c']>=j['thermal_limit_c'] for j in s['joints'])):
            raise RuntimeError('请等机械臂停稳并核查反馈后重试')
        return np.array([j['q_rad'] for j in s['joints']]),g['opening']
    q,opening=read()
    from .startup_motion import prime,check_native
    prime(q)
    margin=max(.02,math.radians(arm.config.joint_limit_margin_deg))
    plan=actual_plan(q,np.clip(q,rt.params['lo']+margin,rt.params['hi']-margin),opening)
    check_native(plan)
    with arm._lock:
        here,width=read()
        if np.max(abs(here-q))>math.radians(.075) or abs(width-opening)>.01:
            raise RuntimeError('起姿有变化，请停稳后重试')
        snap=arm._mode_entry_feedback_locked()
        rt.read_feedback(arm,snap)
        duration,goal=rt.core.retry_held(rt.feedback)
        try:
            if np.max(abs(goal-plan.goal))>math.radians(.075) or cancelled():
                raise RuntimeError('回限目标变化，保持当前位置')
            rt.start_plan=actual_plan(rt.feedback[:,0],goal,width)
            rt.start_duration=duration
            rt.reference.fill(0.);rt.reference[0]=rt.start_plan.initial
            arm._q_cmd=rt.start_plan.initial.copy()
            rt.startup_aborted=False
            rt.protected=True
        except BaseException:
            rt.abort_start(arm)
            raise
    try:
        state=verify(operator,rt.start_plan,cancelled)
        with arm._lock:
            rt.protected=False
            rt.allow_departure=True
        operator.park=np.array([j['q_rad'] for j in state['joints']])
        operator.trail.clear()
        operator.startup_receipt=dict(sdk_axes=rt.start_plan.axes,trajectory_s=duration)
    except BaseException:
        rt.abort_start(arm)
        raise
