"""A one-slot reference handoff to the *existing* Cartesian writer.

No serial, bus, camera, or enable calls. The task worker owns planning, fitting,
progress and persistence. Only ArmController._step_once consumes a reference.
"""
from __future__ import annotations

import math
import threading
import time

import numpy as np

from ..rev123 import DT, geometry_core
from ..rev123_path import RobotunePath
from .core import smooth, vec
from .identify import gravity_terms


class LineCancelled(RuntimeError):
    pass


class LineStartMoved(RuntimeError):
    """No reference was submitted. Refresh the start pose before replanning."""


class SweepClearance(ValueError):
    """The proposed high-space sweep intersects the workpiece clearance band."""


class LocalWindow:
    """Small, fixed-pose calibration volume above a measured charger plane.

    A signed clearance is checked for the preview, the actual reference
    (including its closed-loop correction), and current joint feedback.
    The visual/load watcher runs exclusively on the control-task worker.
    """
    def __init__(self,model,window,q):
        from transfer import OBS
        from ..usbc.cartesian import tool_frame
        self.face=vec(window['face'],3)
        self.normal=vec(window['normal'],3)
        self.min_gap=float(window.get('min_gap_mm',4.))
        self.radius=float(window.get('max_radius_mm',3.))
        self.lift=float(window.get('max_lift_mm',5.))
        self.angle=float(window.get('max_angle_deg',1.))
        self.watch=window.get('watch')
        if (not callable(self.watch) or abs(self.normal@self.normal-1.)>1.e-5
            or self.normal[2]<=.75 or not np.isfinite([self.min_gap,self.radius,self.lift,self.angle]).all()
            or self.min_gap<3.65 or not 0.<self.radius<=5. or not 0.<self.lift<=10.
            or not 0.<self.angle<=1.6):
            raise ValueError('局部标定缺少可用端面、实时观察或明确运动范围')
        self.origin,self.r0,_=model.fk(q)
        self.start_gap=float((self.origin-self.face)@self.normal)
        if -self.r0[:,0]@self.normal<.98:
            raise ValueError('线头未对准当前端面法向')
        self.obs=OBS.copy()
        self.tool=tool_frame(dict(zip(('tip_mm','tip_side_mm','tip_cross_mm'),model.tip)))
        self.engine=geometry_core()
        self.min_trace=1.+2.*math.cos(math.radians(self.angle))
        self.check(np.asarray([q]))

    def contains(self,points):
        poses=self.engine.batch_fk(np.ascontiguousarray(points,dtype=float),self.obs,self.tool)
        if not np.isfinite(poses).all():return False
        d=poses[:,:3]*1000.+[0.,0.,26.]-self.face
        gaps=d@self.normal
        radial=d-gaps[:,None]*self.normal
        # batch_fk stores rotation columns. trace(R^T R0) bounds the
        # entire attitude, including any unintended rotation around Z.
        trace=poses[:,3:]@self.r0.T.reshape(-1)
        return bool(np.min(gaps)>=self.min_gap and np.max(gaps)<=self.start_gap+self.lift
                    and np.max(np.sum(radial*radial,axis=1))<=self.radius**2
                    and np.min(trace)>=self.min_trace)

    def check(self,points):
        if not self.contains(points):
            raise ValueError('局部标定超出当前孔外净空或定姿范围')


class Payload:
    """Only the load difference from the configured nominal end effector."""
    def __init__(self, arm, desired):
        self.base = np.r_[arm.config.payload.mass_kg,
                          arm.config.payload.mass_kg * np.asarray(arm.config.payload.com_link7_m)]
        self.load = self.base.copy()
        self.ramp(desired)

    def ramp(self, target):
        self.old = self.load.copy()
        self.target = vec(target, 4)
        self.age = .75 if np.array_equal(self.target, self.old) else 0.

    def advance(self, dt):
        if self.age >= .75:
            return
        self.age = min(.75, self.age + min(dt, DT))
        self.load = self.old + smooth(self.age/.75)*(self.target-self.old)

    def stream(self, measured):
        # Generator already supplies a continuous quintic crossfade.
        if self.age<.75 and np.array_equal(measured,self.target):
            return  # reconnect or rollback fade is still running
        self.load = measured
        self.age = .75

    def extra(self, q):
        difference = self.load-self.base
        return gravity_terms(q)[1] @ difference if np.any(difference) else 0.


class References(RobotunePath):
    """Single pending frame. A writer without a new frame holds zero velocity."""
    protect = True
    done = False
    duration = math.inf
    elapsed = 0.
    compliance = None
    axis = None
    kind = 'R1Line'
    line_stream = True

    def __init__(self, initial, owner):
        self.start = initial['command'].copy()
        self.measured_start = initial['q'].copy()
        self.goal = self.start.copy()
        self.owner = owner
        self.pending = None
        self.consumed = None
        self.sent_count = 0
        self.wait_count = 0
        self.recoveries = 0
        self.reset_wait = False
        self.wait_axes = ()
        self.span_ns = self.gap_ns = self.max_gap_ns = 0
        self.last = np.zeros((3, 7))
        self.last[0] = self.start
        self.drive_nm=None
        self.drive_pending=None
        self.applied_drive=None
        self.confirmed_drive=None
        self.receipt = threading.Event()
        self.error = None
        self.params = geometry_core().params()
        self.lo = np.asarray(self.params['lo']) + np.deg2rad(2.)
        self.hi = np.asarray(self.params['hi']) - np.deg2rad(2.)

    def next_sample(self, previous, measured, h, cap, pace):
        self.drive_nm=None
        self.applied_drive=None
        self.last = np.zeros((3, 7))
        self.last[0] = previous
        if self.pending is None or self.owner.cancelled():
            self.pending = None
            return self.last, None, 0.
        stamps=tuple(j.stamp_ns for j in self.owner.arm._snapshot.arm)
        previous_stamps=self.owner.last_key
        newest=max(stamps)
        self.span_ns=newest-min(stamps)
        self.gap_ns=newest-max(previous_stamps)
        self.max_gap_ns=max(self.max_gap_ns,self.gap_ns)
        missing=tuple(i for i,(a,b) in enumerate(zip(previous_stamps,stamps),1)
                      if b<=a or newest-b>15_000_000)
        if missing:
            self.wait_axes=missing
        if self.gap_ns>100_000_000 or any(b<a for a,b in zip(previous_stamps,stamps)):
            self.pending=None
            self.error=self.timing_error()
            return self.last, None, 0.
        if missing:
            # A batch can straddle a receive cycle. Keep the command steady
            # without dequeuing this reference or generating a fictitious
            # sample. The writer's stale/fault/stop rules remain in force.
            self.wait_count+=1
            self.reset_wait=True
            return self.last,None,0.
        if self.reset_wait:
            self.recoveries+=1
            self.reset_wait=False
        ref, load = self.pending
        self.pending = None
        room=self.owner.room
        if room is not None and not room.contains([measured,ref[0]]):
            self.error='局部标定实际位置或修正参考超出孔外范围'
            return self.last,None,0.
        max_step = cap * min(h, DT)
        _, axis = pace(previous, ref[0], measured, max_step)
        if (axis is not None or np.max(np.abs(ref[0]-previous)) > max_step+1.e-8
                or np.any(np.abs(ref[1]) > np.minimum(self.params['joint_vel'], cap)+1.e-8)
                or np.any(np.abs(ref[2]) > np.asarray(self.params['joint_acc'])+1.e-8)
                or np.any(ref[0] <= self.lo) or np.any(ref[0] >= self.hi)):
            self.error = '直线段超出当前控制器跟随或关节范围'
            return self.last, axis, 0.
        self.owner.payload.stream(load)
        self.drive_nm,self.drive_pending=self.drive_pending,None
        self.last = ref
        self.elapsed += h
        self.consumed = self.owner.arm._snapshot
        return self.last, None, 1.

    def check_entry(self, *args):
        # A rejection uses the controller's existing measured hold path.
        return self.error is None

    def timing_error(self):
        axes=','.join(f'J{j}' for j in self.wait_axes) or '无单轴缺失'
        return (f'七轴反馈不同步或停滞 · {axes} · 窗宽 {self.span_ns/1e6:.1f} ms'
                f' · 帧间 {self.gap_ns/1e6:.1f} ms · 恢复 {self.recoveries} 次')

    def timing(self):
        return dict(feedback_waits=self.wait_count,feedback_recovered=self.recoveries,
                    feedback_missing_axes=list(self.wait_axes),feedback_span_ms=self.span_ns/1.e6,
                    feedback_gap_ms=self.gap_ns/1.e6,feedback_longest_gap_ms=self.max_gap_ns/1.e6)

    def acknowledge(self):
        # Called only after the one normal bus step succeeds.
        if self.consumed is not None and not self.receipt.is_set():
            self.sent_count+=1
            self.confirmed_drive=self.applied_drive
            self.receipt.set()
        elif self.error:
            self.receipt.set()


def _subdivide(points):
    q = np.asarray(points, dtype=float)
    if q.ndim != 2 or q.shape[1] != 7 or len(q)<2 or not np.isfinite(q).all():
        raise ValueError('标定路径缺少有效的七轴数据')
    sections = np.ceil(np.max(np.abs(np.diff(q, axis=0)), axis=1)/np.deg2rad(1.)).astype(int)
    return np.vstack([q[:1], *(np.linspace(a,b,max(1,int(n))+1)[1:]
                               for a,b,n in zip(q,q[1:],sections))])


def check_path(nodes, model, arm, opening, *, calibration,room=None):
    """Check nominal and measured origins, interpolating the joint swing too."""
    from clearance import ENV, sweep
    from ..usbc.path_safety import verify_usb_trace
    from ..usbc.cartesian import tool_frame
    from ..usbc.geometry_usb import profile
    from transfer import OBS

    points = _subdivide(nodes)
    verify_usb_trace(np.degrees(points), 'R1Line')
    cfg = profile()
    cfg.update(zip(('tip_mm','tip_side_mm','tip_cross_mm'), model.tip))
    p = geometry_core().batch_fk(points, OBS, tool_frame(cfg))[:, :3]*1000.+[0.,0.,26.]
    if not np.isfinite(p).all() or np.min(p[:,2]) <= 0.:
        raise ValueError('尖端轨迹与桌面相交')
    if room is not None:
        room.check(points)
    elif calibration and np.min(p[:, 2]) <= cfg['face_z_mm'] + 8.:
        raise SweepClearance('标定轨迹接近充电器，请在上方净空区开始')
    # Use the independent geometry core. The live Pinocchio data object
    # is shared with the single writer and must never be mutated here.
    tcp=np.eye(4)
    tcp[:3,3]=arm.config.tcp_offset_xyz_m
    if min(geometry_core().batch_fk(points,np.zeros(7),tcp)[:,2]) < arm.config.workspace_min_z_m:
        raise ValueError('路径低于工作平面')
    environment = {k:ENV[k] for k in ('desk','left')}
    for angles in (points,points+OBS):
        clearance = sweep(angles, opening*81.+1.6, env=environment)
        for key,threshold,label in (('desk',8.,'桌面'),('left',30.,'左臂'),
                                    ('self',7.,'臂体与夹具'),('shoulder',4.,'肩部')):
            if not clearance[key][0] > threshold:
                raise ValueError('路径净空不足 · '+label)
    return True


class LiveHost:
    def __init__(self, arm, payload, model, cancelled, *, watch=None, calibration=False):
        self.arm, self.payload, self.model = arm, payload, model
        self.cancelled, self.watch = cancelled, watch
        self.calibration = calibration
        self.route = None
        self.ticks = 0
        self.last_stamp = -1.
        self.last_key = None
        self.last_shot = None
        self.current_phase = ''
        self.approved = False
        self.high_line = False
        self.commissioned_free = False
        self.first_sent = None
        self.local_window = None
        self.room = None

    def poll(self):
        if self.cancelled():
            raise LineCancelled('已停止，未执行剩余动作')
        if self.watch is not None:
            self.watch()
        if self.local_window is not None:
            watch=self.local_window.get('watch')
            if not callable(watch):
                raise RuntimeError('局部标定缺少实时视觉与负载监测')
            result=watch()
            if result is not None and not result:
                raise RuntimeError('夹持、端面净空或负载发生变化，局部标定已停止')

    def _check_locked(self):
        arm = self.arm
        if (arm.mode.value!='cartesian' or arm._fault_reason or arm._stop_unconfirmed
                or arm._stream_blocked or arm._stale_channels or arm._vel_teleop_active
                or arm._joint_traj is not None or arm._gripper_fault
                or arm._cartesian_trajectory is not self.route
                or arm._line_load is not self.payload):
            raise RuntimeError('运动已取消或控制模式、反馈状态已变化')
        if arm._rt is not None and (arm._rt.starting or arm._rt.startup_aborted):
            raise RuntimeError('请先完成工作台回限')
        if not arm._gravity_enabled or arm._gravity_scale!=1.:
            raise RuntimeError('请在原有重力补偿下使用直线控制')
        if abs(arm.config.rate_hz-100.)>1.e-6:
            raise RuntimeError('R1Line 需要 100 Hz 控制循环')
        if arm._kp_ramp_elapsed < arm.config.soft_start_s:
            raise RuntimeError('等待使能完成')
        return arm._mode_entry_feedback_locked()

    def _decode(self, snap, command):
        if len(snap.arm)!=7 or not snap.all_arm_ready:
            raise RuntimeError('七轴反馈不完整')
        stamps=tuple(a.stamp_ns for a in snap.arm)
        if max(stamps)-min(stamps)>15_000_000:
            raise RuntimeError('七轴反馈不同步')
        stamp=max(stamps)*1.e-9
        q,dq,tau=np.asarray([(a.q,a.dq,a.tau) for a in snap.arm],float).T
        if not np.isfinite([q,dq,tau,command]).all():
            raise RuntimeError('关节或力矩反馈异常')
        self.model.check(q)
        return dict(q=q.copy(),dq=dq.copy(),tau=tau.copy(),stamp=stamp,
                    command=command.copy(),joint_ns=stamps,dt=DT)

    def read(self):
        self.poll()
        deadline=time.monotonic()+.10
        while True:
            with self.arm._lock:
                snap=self._check_locked()
                sequence=self.arm._feedback_sequence
                stamps=tuple(j.stamp_ns for j in snap.arm)
                if max(stamps)-min(stamps)<=15_000_000:
                    return self._decode(snap,self.arm._q_cmd)
            self.poll()
            if time.monotonic()>=deadline:
                axes=','.join(f'J{i}' for i,t in enumerate(stamps,1) if max(stamps)-t>15_000_000)
                raise RuntimeError(f'七轴反馈不同步 · {axes} · 窗宽 {(max(stamps)-min(stamps))/1.e6:.1f} ms')
            self.arm.wait_feedback(sequence,.01)

    def stationary(self):
        """Start a new calibration/acceptance datum from actual settled feedback.

        A cancellation can leave the last position command one servo tick
        ahead of the gripper. Discard the old exposure and observe fresh
        samples without submitting a hold, a mode change or a trajectory.
        """
        arm=self.arm
        with arm._lock:
            initial=self._check_locked()
            previous=tuple(j.stamp_ns for j in initial.arm)
            seq=arm._feedback_sequence
        window=[]
        deadline=time.monotonic()+1.5
        while time.monotonic()<deadline:
            self.poll()
            if not arm.wait_feedback(seq,.02):
                continue
            with arm._lock:
                snap=self._check_locked()
                seq=arm._feedback_sequence
                stamps=tuple(j.stamp_ns for j in snap.arm)
                if max(stamps)-min(stamps)>15_000_000:
                    window.clear()
                    continue
                current=self._decode(snap,arm._q_cmd)
            stamps=current['joint_ns']
            if any(b<=a for a,b in zip(previous,stamps)):
                continue
            previous=stamps
            if np.max(abs(current['dq']))>.025:
                window.clear()
                continue
            p=self.model.fk(current['q'])[0]
            if window and (current['stamp']-window[-1][0]>.045
                           or np.max(abs(current['command']-window[-1][2]))>1.e-8):
                window.clear()
            window.append((current['stamp'],p,current['command']))
            window=window[-5:]
            if (len(window)>=4 and window[-1][0]-window[0][0]>=.025
                and np.linalg.norm(np.ptp([a[1] for a in window],axis=0))<=.06):
                self.poll()
                return current
        raise RuntimeError('尚未取得连续停稳的七轴反馈，未建立标定基准')

    def preview(self,nodes,phase):
        start=self.read()
        with self.arm._lock:
            snap=self._check_locked()
            grip=self.arm.state_dict().get('gripper') or {}
            opening=grip.get('opening')
            if not snap.gripper_ready or opening is None or not 0.<=opening<=1.:
                raise RuntimeError('夹具开度反馈不可用')
        if np.max(abs(nodes[0]-start['command']))>1.e-6:
            raise LineStartMoved('规划起点已变化')
        self.high_line=False
        if self.local_window is not None:
            if not self.calibration or phase in ('sweep','settle','measure'):
                raise ValueError('局部标定不允许关节摆动')
            if self.room is None:
                self.room=LocalWindow(self.model,self.local_window,start['q'])
        offset=start['q']-start['command']
        def inspect(path):
            check_path(path,self.model,self.arm,float(opening),calibration=self.calibration,room=self.room)
        adjusted=None
        if (phase=='sweep' and self.calibration and self.room is None and self.route is None
                and len(nodes)>6 and np.max(abs(nodes[0]-nodes[-1]))<1.e-8):
            from .sweep import checked_sweep
            adjusted=checked_sweep(nodes,offset,self.model,inspect,self.cancelled)
        else:
            inspect(nodes)
            if np.max(abs(offset))>1.e-6:inspect(nodes+offset)
        fb=self.read()
        if self.room is None and self._drive_phase(phase):
            self.high_line=bool(min(self.model.fk(v)[0][2] for v in (*nodes,fb['q']))>120.)
        if (np.max(abs(fb['command']-start['command']))>1.e-8
                or np.max(abs(fb['q']-start['q']))>np.deg2rad(.075)):
            raise LineStartMoved('路径检查期间起点已移动，未提交动作')
        if self.route is None:
            if np.max(np.abs(fb['dq']))>.04:
                raise LineStartMoved('手臂未停稳')
            route=References(fb,self)
            if not self.arm.start_cartesian_trajectory(route):
                raise LineStartMoved('控制起点已变化')
            self.route=route
        self.last_stamp=fb['stamp']
        self.last_key=fb['joint_ns']
        self.approved=True
        self.confirmed_q=fb['q'].copy()
        if adjusted is not None:
            fb["sweep_nodes"],fb["sweep_scale"]=adjusted
        return fb

    def _drive_phase(self,phase):
        if self.calibration:return phase in ('response','check_new') or phase.startswith('test ')
        return self.commissioned_free and phase=='line'

    def tick(self,reference,load,dt,phase,*,drive=None):
        self.poll()
        if self.local_window is not None and (self.room is None or phase in ('sweep','settle','measure')):
            raise RuntimeError('局部标定未确认定姿轨迹')
        ref=np.array(reference,float,copy=True)
        payload=vec(load,4)
        if (not self.approved or ref.shape!=(3,7) or not np.isfinite(ref).all()
                or not math.isclose(float(dt),DT,abs_tol=1.e-7)):
            raise ValueError('单周期参考无效')
        route=self.route
        if drive is not None:
            drive=vec(drive,7).copy()
            if not (self.high_line and self.local_window is None and self.room is None
                    and self._drive_phase(phase)):
                drive=None
            elif np.any(drive):
                # Do the FK outside the bus lock, sampling the last acknowledged
                # encoder packet rather than the requested joint positions.
                if self.model.fk(self.confirmed_q)[0][2]<=120.:
                    self.high_line=False
                    drive=None
        if drive is not None:
            if (self.arm.config.cartesian_backend!='legacy' or np.max(abs(drive))>.45000001
                or np.any(drive*ref[1]<-1.e-10) or np.any((abs(ref[1])<1.e-12)&(abs(drive)>1.e-8))
                or phase in ('sweep','restore','blend','measure','settle')):
                raise ValueError('关节响应与本拍参考不一致')
        with self.arm._lock:
            self._check_locked()
            if self.cancelled():raise LineCancelled('已停止')
            if route.pending is not None:raise RuntimeError('上一个参考尚未送达')
            route.consumed=None
            route.receipt.clear()
            route.confirmed_drive=None
            route.drive_pending=drive
            route.pending=(ref,payload)
        deadline=time.monotonic()+.12
        while not route.receipt.wait(.012):
            self.poll()
            if route.error:raise RuntimeError(route.error)
            with self.arm._lock:self._check_locked()
            if time.monotonic()>=deadline:
                raise TimeoutError('控制周期未收到回执 · '+route.timing_error())
        if route.error:raise RuntimeError(route.error)
        if route.sent_count:self._notify_consumed(route)
        if self.cancelled():raise LineCancelled('已停止')
        with self.arm._lock:
            self._check_locked()
            fb=self._decode(route.consumed,self.arm._q_cmd)
        if (fb['stamp']<=self.last_stamp or max(fb['joint_ns'])-max(self.last_key)>100_000_000 or
                any(b<=a for a,b in zip(self.last_key,fb['joint_ns']))):
            raise RuntimeError(route.timing_error())
        self.last_stamp=fb['stamp']
        self.last_key=fb['joint_ns']
        self.ticks+=1
        fb.update(route.timing())
        self.confirmed_q=fb['q'].copy()
        if drive is not None:
            fb['drive_request_nm']=drive.copy()
            fb['drive_nm']=route.confirmed_drive.copy() if route.confirmed_drive is not None else np.zeros(7)
        return fb

    def _notify_consumed(self,route):
        # Called on the task worker. If a transport interruption races a
        # successful submission, do not consider that consumed ticket safe
        # for replay, even if its final acknowledgement was lost.
        if self.first_sent is not None and route.consumed is not None:
            callback,self.first_sent=self.first_sent,None
            callback()

    def finish(self):
        with self.arm._lock:
            route=self.route
            if route is not None and self.arm._cartesian_trajectory is route:
                route.pending=None
                self.arm.cancel_cartesian_trajectory()
            self.route=None
            self.approved=False
        if route is not None:self._notify_consumed(route)

    def abort(self,old_profile):
        # The writer uses a smooth gravity rollback, not another trajectory.
        try:
            self.finish()
        finally:
            with self.arm._lock:
                if self.arm._line_load is self.payload:
                    self.payload.ramp(old_profile.load)
