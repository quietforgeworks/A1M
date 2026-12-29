"""Bridge to the same native buffered primitive; no HTTP, reconnect or alternate writers."""
from __future__ import annotations

from contextlib import contextmanager
from threading import Lock
import numpy as np
from .protection import BATTERY_CLOSE_OPENING,BATTERY_FORCE_MIN,BATTERY_FORCE_MAX

class InProcessArm:
    """Exclusive task access to a privately owned ArmController."""
    def __init__(self, arm):
        self.arm=arm
        self.has_cycles=True
        self._lifecycle=Lock()
        self._running=False
        self._active_tag=None
        self.closed=False

    @contextmanager
    def lease(self):
        if not self._lifecycle.acquire(blocking=False):raise RuntimeError("已有一个自动任务")
        try:
            if self.closed:raise RuntimeError("本次已封存；不能尝试重放")
            self._running=True
            yield self
        finally:
            try:
                self.arm.cancel_cartesian_trajectory()
                if self._active_tag is not None:
                    self.arm.buffered_phase_status(self._active_tag,cancel=True)
            finally:
                self._running=False
                self._active_tag=None
                self._lifecycle.release()

    def state(self):
        return self.arm.state_dict()

    def wait_feedback(self, after, timeout):
        return self.arm.wait_feedback(after, timeout)

    def _owned(self):
        if not self._running or self.closed:
            raise RuntimeError("缺少独占任务会话")

    def mode(self,mode,*,supported=False):
        self._owned()
        if mode not in ("joint","hold","settling","cartesian"):raise ValueError("mode")
        return self.arm.set_mode(mode,supported_start=supported)

    def cartesian(self,fk):
        self._owned()
        arm=self.arm
        with arm._lock:
            arm._mode_entry_feedback_locked()
            if (not np.isfinite(np.r_[fk.position,fk.rpy]).all()
                or fk.position[2]<arm.config.workspace_min_z_m):
                raise ValueError("规划位姿超出配置或非有限")
            if hasattr(fk,"posture"):
                return arm.set_cartesian_target(fk.position,fk.rpy,branch_ref=fk.posture,automatic=True)
            return arm.set_cartesian_target(fk.position,fk.rpy,automatic=True)

    def cartesian_trajectory(self, route):
        self._owned()
        return self.arm.start_cartesian_trajectory(route)

    def grip(self,position,force,*,free_closing=False,continuous=False,paper_travel=False):
        self._owned()
        battery_close=abs(position-BATTERY_CLOSE_OPENING)<1e-6 and BATTERY_FORCE_MIN<=force<=BATTERY_FORCE_MAX
        if not .08<=position<=.96 or not (.25<=force<=.34 or battery_close):
            raise ValueError("夹爪目标或力度超出自动任务范围")
        # Anchor checks and two setters share the same controller lock; the
        # single controller tick cannot observe an intermediate new grip force.
        with self.arm._lock:
            snap=self.arm._mode_entry_feedback_locked()
            g=snap.gripper
            if not (g and g.ready and not g.error_code and 0<=self.arm._bus.feedback_clock_ns()-g.stamp_ns<=120_000_000):
                raise RuntimeError("夹爪反馈缺失、过期或错误")
            prev=self.arm._gripper_force_scale
            try:
                self.arm.set_gripper_force(force)
                if paper_travel:
                    return self.arm.set_gripper_opening(position,battery_close=continuous,paper_travel=True)
                if continuous:
                    return self.arm.set_gripper_opening(position,battery_close=True)
                if free_closing:
                    return self.arm.set_gripper_opening(position,free_closing=True)
                return self.arm.set_gripper_opening(position)
            except BaseException:
                self.arm._gripper_force_scale=prev
                raise

    def grip_free_travel(self,position,force):
        return self.grip(position,force,free_closing=True)

    def grip_continuous_battery(self, position, force):
        return self.grip(position, force, continuous=True)

    def grip_paper_open(self,position,force):
        return self.grip(position,force,paper_travel=True)

    def grip_continuous_paper_battery(self,position,force):
        return self.grip(position,force,continuous=True,paper_travel=True)

    def passive_grip(self):
        self._owned()
        return self.arm.stop_gripper()

    def start(self,tag,label,points):
        self._owned()
        if self._active_tag is not None:raise RuntimeError("上一段仍未完成")
        self._active_tag=tag
        return self.arm.start_buffered_phase(label,tag,points)

    def status(self,tag,*,cancel=False):
        self._owned()
        if self._active_tag!=tag:raise RuntimeError("轨迹回执标签不一致")
        r=self.arm.buffered_phase_status(tag,cancel=cancel)
        if r.get("status")!="running":self._active_tag=None
        return r

    def cycles(self,since=0,limit=36):
        r=self.arm._cycle_log.read(since,limit)
        if r.get("version")!=1 or r.get("errors")!=0:
            raise RuntimeError("周期反馈不足")
        return r

    def seal(self):
        # Do not send a jaw release, reset mode, reconnect or call soft stop
        # while a grasp may be loaded. Cancel only the current phase.
        self.closed=True
        if self._active_tag is not None:
            try:self.arm.buffered_phase_status(self._active_tag,cancel=True)
            finally:self._active_tag=None


class CameraBridge:
    """Only the two legacy camera reads. Legacy module handles freshness/shape."""
    def __init__(self,scene,wrist):
        self.scene=scene;self.wrist=wrist

    @property
    def wrist_waits_for_next_frame(self):
        from .usb_web_camera import UsbWebCamera
        return isinstance(self.wrist,UsbWebCamera)

    def request_wrist_frame(self, timeout=3.2):
        if self.wrist_waits_for_next_frame:
            packet=self.wrist.get_timed_frame(timeout_s=timeout)
            if packet is not None:
                return packet
        else:
            return self.request("/api/cameras/arm3/snapshot",timeout=timeout,image=True),None
        raise RuntimeError("没有新相机帧")

    def request(self,path,*,timeout=2.,image=False):
        if path=="/api/cameras/scene/rgbd/local-session" and not image:
            p=self.scene.acquire()
            if p:return {"eye":str(p)}
        elif path=="/api/cameras/arm3/snapshot" and image:
            b=self.wrist.get_frame(timeout_s=timeout)
            if b:return b
        else:raise ValueError("unsupported local camera read")
        raise RuntimeError("没有新相机帧")
