"""Use only the open-space acquisition part of USB-C insertion for R1Line.

The calibration action owns the normal desktop command gate. The line writer
must have relinquished its trajectory before entering the viewpoint planner.
No gripping, pickup, insertion or release is initiated by this module.
"""
from __future__ import annotations

from collections import deque
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
import time
import numpy as np

from .alignment import axes
from .approach_pose import choose_view
from .geometry_usb import profile, Target, edge_target, tip_pose
from .insertion_guard import StrokeMonitor, retreat_visible, resistance
from .removal import loaded
from .stable_view import high_view
from .tasks import Insert
from .torque import EffortTrace, tool_projection
from ..r1line import Model
from ..r1line.host import LineCancelled


class NoWorkpoint(RuntimeError):
    """No station measurement. Never use a guessed target to move down."""


class Observation(Insert):
    """No entry point to pressing or automatic gripper activation."""
    def run(self):
        raise RuntimeError('标定只能调用孔外取景')

    def advance(self):
        raise RuntimeError('标定不能下发插入动作')

    def check_approach_time(self):
        if time.monotonic()>self.view_deadline:
            raise NoWorkpoint('当前画面没有稳定的充电器和夹持基准')

    def prepare(self):
        self.view_deadline=time.monotonic()+3.0
        super().prepare()

    def supplementary_contour(self,shot):
        """A directly measured outline, for tool geometry only at stand-off."""
        from .plug_model import _centres,LipMeasurement
        if not exposed_contour(shot,self.d.cam):return None
        h=shot.held
        uv=np.asarray(h.lip,float)
        mapped=_centres(uv,shot.wrist.image.shape,self.cfg)
        if mapped is None:return None
        return LipMeasurement(mapped[0],uv,mapped[1],h.confidence,shot.wrist.ns,
                              h.width_px,h.support,h.wall_rms_px,'station_outline')

    def observe_face(self,shot):
        f=shot.face
        if (f is None or f.recenter_only or getattr(f,'terminal_only',False)
                or getattr(f,'plugged',False) or getattr(f,'housing',None) is not None
                or f.measured_marks<2):
            return None
        q=self.exposure_pose(shot.wrist.ns,wait=True)
        if q is None:return None
        shape=shot.wrist.image.shape
        if f.edge is not None:return edge_target(q,[f],shape,self.cfg)
        if f.slot and f.measured_marks==4 and not f.inferred:
            return Target.observe(q,f,shape,self.cfg)
        return None


def unobstructed(shot,cam):
    if (shot is None or shot.cam is not cam or not shot.live()
            or getattr(shot,'contact_occluded',False)):
        return False
    seat=shot.seat
    return seat is None or (seat.stamp==shot.wrist.ns and not seat.obstructed
              and not seat.entering and not seat.hidden and not seat.seated)

def exposed_contour(shot,cam):
    if not unobstructed(shot,cam):return False
    s,h,a=shot.sleeve,shot.held,shot.seat
    if (not s or not h or not a or not s.shoulder_observed or s.bright_transition or h.foreshortened
        or min(h.confidence,s.confidence)<.78 or h.support<12 or h.wall_rms_px>.65
        or a.source!='marks' or a.separation<1. or getattr(shot.face,'measured_marks',0)<2):
        return False
    x,y=h.lip-s.shoulder
    return bool(23.<y<41. and abs(x)<5. and np.linalg.norm(h.shoulder-s.shoulder)<2.)


def station_geometry(target,pose,command):
    p,r=pose
    basis=axes(target)
    a,b=(basis.T@(v-target.xyz) for v in (p,command))
    if not (np.isfinite([a,b]).all() and np.isfinite(r).all()
            and -r[:,0]@basis[:,2]>.98 and basis[2,2]>.95):
        return None
    # This is the physical gap above the current measured face, not a
    # constant floor in base Z. Leave room for the negative half of XY.
    if (min(a[2],b[2])<4.25 or max(a[2],b[2])>23.
        or max(np.linalg.norm(a[:2]),np.linalg.norm(b[:2]))>2.35):
        return None
    return basis


class Workpoint:
    def __init__(self,desktop):
        self.desktop=desktop
        self.stack=ExitStack()
        self.job=None
        self.last_stamp=0
        self.visual=None
        self.load=deque(maxlen=25)
        self.started=False
        self.vision=[]
        self.cfg=profile()
        self.basis=None

    def low(self,p):
        # At an existing low pose never schedule a joint excitation sweep.
        return float(p[2])<self.cfg['face_z_mm']+45.

    def close(self):
        if self.job is not None:
            self.desktop.display_effort=None
            self.job.tr.prediction=None
        self.stack.close()

    def _grip(self):
        j=self.job
        g=j.check_held(j.arm.read())
        if not loaded(g):raise NoWorkpoint('未取得带载夹持，保留当前姿态')
        return g

    def _flight(self):
        j=self.job
        j.arm.poll()
        s=j.tr.latest
        if not unobstructed(s,j.d.cam):raise NoWorkpoint('标定取景时画面或端面发生变化')
        self._grip()
        j.watch()

    def _cancel(self):
        if self.desktop.cancel.is_set() or self.desktop.stop.is_set():
            raise LineCancelled('标定已取消')

    def _collect(self,allow_global):
        j=self.job
        j.view_deadline=time.monotonic()+2.5
        seen=deque(maxlen=3)
        last=None
        while True:
            self._cancel()
            s=j.fresh(last)
            last=s.wrist.ns
            if not unobstructed(s,j.d.cam):
                seen.clear()
                continue
            j.track_slip(s,self._grip())
            q,p,r=j.pose()
            if not j.grip_ready():
                seen.clear()
                continue
            item=j.observe_face(s)
            if item is not None and abs(item.xyz[2]-j.cfg['face_z_mm'])<18.:
                seen.append((s,item))
                if len(seen)==3:
                    pts=np.array([v.xyz for _,v in seen])
                    if (last-seen[0][0].wrist.ns<=350_000_000
                        and np.linalg.norm(np.ptp(pts,axis=0))<1.1
                        and all(abs(axes(t)[:,0]@axes(item)[:,0])>.998 for _,t in seen)):
                        return item,tuple(s for s,_ in seen)
                continue
            seen.clear()
            if allow_global and s.scene is not None:
                # high_view also returns True while waiting for the second
                # and third global exposures. Only a real command consumes
                # the high-to-wrist transfer.
                if high_view(j,s,p,r) and j.observing and j.arm.dispatched:
                    self.started=True
                    allow_global=False
                    last=time.monotonic_ns()
                    j.view_deadline=time.monotonic()+2.5

    def acquire(self,progress,*,transfer,path):
        """Return the live collaboration window and the measured tip transform."""
        d=self.desktop
        self._cancel()
        if d.cam is None:raise NoWorkpoint('相机未连接')
        state=d.arm.state_dict()
        if not loaded(state.get('gripper') or {}):
            raise NoWorkpoint('未检测到已夹住的线头')
        out=Path(path)
        out.parent.mkdir(parents=True,exist_ok=True)
        stream=self.stack.enter_context(out.open('w'))
        trace=self.stack.enter_context(EffortTrace(d.arm,out,lambda:None))
        d.display_effort=trace
        j=self.job=Observation(d,lambda _,label,detail,pct:progress(label,detail),.80,stream)
        j.cfg.update(_calibration_only=True,_single_stroke=True,_servo_entry=True,_outline_datum=True)
        j.single_stroke=True
        j.effort=trace
        j.tr.occupied=False
        j.tr.prediction=None
        j.arm.watch=self._flight
        with j.io.lease():
            j.prepare()
            if j.fixed_grip is None:raise NoWorkpoint('线头伸出量未确认')
            target,shots=self._collect(allow_global=transfer)
            q,p,r=j.pose()
            basis=station_geometry(target,(p,r),j.arm.commanded_tip())
            if basis is None and transfer:
                if not all(unobstructed(s,j.d.cam) for s in shots):
                    raise NoWorkpoint('工作区有遮挡')
                if min(float((v-target.xyz)@axes(target)[:,2]) for v in (p,j.arm.commanded_tip()))<18.:
                    raise NoWorkpoint('当前位置不适合转动手腕，未执行转场')
                spec=choose_view(target,p,r,j.cfg,True,shots[-1].face)
                if spec is None:raise NoWorkpoint('无法构建端面上方的定姿路径')
                # go_view performs the existing full-route clearance and branch
                # checks. Only the outside viewpoint, never the depth probe,
                # is dispatched.
                j.target=target
                j.cfg['_live_face']=target.xyz.tolist()
                progress('进入标定工位','沿已检查的取景路径移动至孔外')
                self.started=True
                j.arm.go_view(replace(spec,height=max(11.,spec.height)))
                j.tr.prediction=None
                j.target=None
                target,shots=self._collect(allow_global=False)
                q,p,r=j.pose()
                basis=station_geometry(target,(p,r),j.arm.commanded_tip())
            if basis is None:
                raise NoWorkpoint('尚未取得孔外定姿工作点，未做近场摆动')
            frames=[s.seat for s in shots]
            exterior=(all(s is not None for s in frames) and retreat_visible(frames,time.monotonic_ns()))
            outline=(all(exposed_contour(s,j.d.cam) for s in shots)
                     and 0<=time.monotonic_ns()-shots[-1].wrist.ns<180_000_000
                     and np.linalg.norm(np.ptp([s.held.lip for s in shots],axis=0))<2.
                     and min((v-target.xyz)@basis[:,2] for v in (p,j.arm.commanded_tip()))>8.)
            if not (exterior or outline):
                raise NoWorkpoint('未确认金属头外露与端面分离')
            j.target=target
            self.basis=basis
            self.face=target.xyz.copy()
            self.last_stamp=0
            self.load.clear()
            self.monitor=StrokeMonitor(trace,basis[:,2],j.cfg,time.monotonic())
            self.monitor.stationary_bias()
            self.last_effort=self.monitor.last
            self.started=True
            self.watch()
        self.cfg=j.cfg
        model=Model(tip=j.fixed_grip.point,normal=basis[:,2])
        return model,dict(face=self.face.copy(),normal=basis[:,2].copy(),min_gap_mm=3.8,
                          max_radius_mm=5.,max_lift_mm=7.,max_angle_deg=1.1,watch=self.watch)

    def _check_effort(self):
        trace=self.job.effort
        if trace.error:raise RuntimeError('孔外标定力矩反馈中断')
        with trace.lock:
            recent=[]
            for row in reversed(trace.samples):
                if row[0]<=self.last_effort:break
                recent.append(row)
        now=time.monotonic()
        if now-(recent[0][0] if recent else self.last_effort)>.09:
            raise RuntimeError('孔外标定反馈过期')
        n=self.basis[:,2]
        for ts,q,tau in reversed(recent):
            if not 0<ts-self.last_effort<=.045:raise RuntimeError('孔外标定力矩反馈不连续')
            self.last_effort=ts
            p,j=tool_projection(np.asarray(q),n,self.job.cfg)
            load=-float(j@(np.asarray(tau[:7])-trace.kin.gravity_torque(q)-self.monitor.bias))/max(np.linalg.norm(j),1.e-9)
            if not np.isfinite(load):raise RuntimeError('孔外标定反馈异常')
            self.load.append((ts,abs(load),-float(p@n)))
            while self.load and ts-self.load[0][0]>.22:self.load.popleft()
            reason=resistance(*np.asarray(self.load).T)
            if reason:raise RuntimeError('孔外标定 · '+reason)

    def watch(self):
        self._cancel()
        j=self.job
        self._check_effort()
        shot=j.tr.latest
        if not unobstructed(shot,j.d.cam):
            raise NoWorkpoint('标定时工作区有遮挡或已接近接触')
        if shot.wrist.ns==self.last_stamp:return True
        if shot.wrist.ns<self.last_stamp:raise NoWorkpoint('腕部时序已改变')
        j.track_slip(shot,self._grip(),moving=True)
        if not j.grip_ready():raise NoWorkpoint('线头相对夹爪已变化')
        # Only an actual synchronized exposure can update the displayed
        # socket residual. Never use it as motor feedback or a seat proof.
        q=j.exposure_pose(shot.wrist.ns)
        if q is None or shot.face is None or shot.face.edge is None:
            if self.last_stamp and time.monotonic_ns()-self.last_stamp<180_000_000:return True
            raise NoWorkpoint('孔外标定等待同步端面')
        f=edge_target(q,[shot.face],shot.wrist.image.shape,j.cfg)
        if (f is None or getattr(shot.face,'measured_marks',0)<2 or
                np.linalg.norm(f.xyz-self.face)>2.5 or abs(axes(f)[:,0]@self.basis[:,0])<.996):
            raise NoWorkpoint('充电器位置或方向已变化')
        p,_=tip_pose(q,j.cfg)
        offset=self.basis.T@(p-f.xyz)
        if not np.isfinite(offset).all() or offset[2]<3.8:
            raise NoWorkpoint('未保持孔外间距')
        self.last_stamp=shot.wrist.ns
        self.visual=tuple(map(float,offset))
        self.vision.append((self.last_stamp,*self.visual))
        return True
