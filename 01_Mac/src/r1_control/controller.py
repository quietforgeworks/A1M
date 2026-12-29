"""Per-arm 100 Hz real-time controller supporting arm + Dex1 gripper + Pink IK."""

from __future__ import annotations

import math
import os
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
import pinocchio as pin

from .bus import ArmBus, BusSnapshot, MockBus, MotorCommand, NativeBus
from .cartesian_control import CartesianControl, pace_cartesian_axes, apply_cartesian_friction
from .config import ArmConfig
from .kinematics import ArmKinematics, FKResult, gripper_frame_rotation


def stream_delta(delta, command, previous_target, older=None):
    """Three-tap binomial interpolation for small streamed joint targets. Never pass or reverse the new goal."""
    if previous_target is None or np.max(np.abs(delta)) > math.radians(1.05):
        return delta
    prior = previous_target - command
    if older is None:
        older = previous_target
    half = 0.25 * (delta + 2 * prior + (older - command))
    return np.clip(half, np.minimum(delta, 0.0), np.maximum(delta, 0.0))


class ControlMode(StrEnum):
    DISCONNECTED = "disconnected"
    IDLE = "idle"  # mode=0 stop/free
    HOLD = "hold"  # FOC hold at current anchor
    JOINT = "joint"  # smooth joint-space target tracking
    CARTESIAN = "cartesian"  # Pinocchio+Pink real-time Cartesian target / jog
    GUIDE = "guide"  # zero-kp gravity-compensated hand guidance
    SETTLING = "settling"  # viscous-damped gravity-fade soft-landing before idle/disconnect
    FAULT = "fault"  # stopped after hardware/safety fault


_MODE_ENTRY_MAX_FEEDBACK_AGE_NS = 120_000_000


_ACTIVE_FOC_MODES = (
    ControlMode.HOLD,
    ControlMode.JOINT,
    ControlMode.CARTESIAN,
    ControlMode.GUIDE,
)


@dataclass(slots=True)
class _JointTrajectory:
    """Time-synchronized quintic S-curve trajectory across all 7 joints."""

    q_start: np.ndarray
    q_goal: np.ndarray
    duration_s: float
    elapsed_s: float = 0.0
    settle_after: bool = False
    disconnect_after: bool = False

    def sample(self) -> np.ndarray:
        if self.duration_s <= 1e-6:
            return self.q_goal.copy()
        u = min(1.0, max(0.0, self.elapsed_s / self.duration_s))
        s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
        return self.q_start + s * (self.q_goal - self.q_start)


from .buffered_phase import ALLOWED as BUFFER_PHASES, CONTACT as CONTACT_PHASES, LOADED as LOADED_PHASES, LEASE_S, BufferedPhase, validate_samples, stationary_tracking_ok


from .diagnostic_ring import CycleRing

class ArmController(CartesianControl):
    """Owns one arm's bus, Pinocchio+Pink kinematics, and 100 Hz real-time thread."""

    _cartesian_mode = ControlMode.CARTESIAN

    def __init__(
        self,
        config: ArmConfig,
        *,
        mock: bool = False,
        bus_factory: Callable[[ArmConfig], ArmBus] | None = None,
    ) -> None:
        self.config = config
        self.mock = mock
        self._bus_factory = bus_factory or (MockBus if mock else NativeBus)
        self.kin = ArmKinematics.from_config(config)

        self._lock = threading.RLock()
        self._feedback_updated = threading.Condition(self._lock)
        self._feedback_sequence = 0
        self._lifecycle_lock = threading.Lock()
        self._bus: ArmBus | None = None
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()

        self._mode = ControlMode.DISCONNECTED
        self._fault_reason: str | None = None
        self._snapshot: BusSnapshot | None = None
        self._snapshot_bus: ArmBus | None = None
        self._fk: FKResult | None = None
        self._home_q: np.ndarray = self.kin.clamp_q(config.home_q_rad, margin=1e-3)
        self._default_fk: FKResult = self.kin.fk(self._home_q)

        # Arm command state (radians, URDF frame)
        self._q_cmd = np.zeros(7, dtype=float)
        self._q_goal = np.zeros(7, dtype=float)
        self._joint_traj: _JointTrajectory | None = None
        self._buffer_phase: BufferedPhase | None = None
        self._recent_buffer_tags=set()
        self._native_phase_opt_in=os.getenv("R1_VERIFIED_BUFFERED_ARM3")=="1"
        self._kp_ramp_elapsed = float(config.soft_start_s)
        self._supported_elapsed = 1.0
        self._auto_pacing=False
        self._branch_ref = None
        self._cartesian_trajectory = None
        # Optional R1Line load-difference and reference producer, bound by
        # the desktop session. The motor writer and bus remain exclusively here.
        self._line_load = self._line_service = None
        self._cartesian_pace = (None, 1.)
        self._cart_pos = np.zeros(3, dtype=float)
        self._cart_rot = np.eye(3, dtype=float)
        self._cart_vel = np.zeros(6, dtype=float)  # [vx, vy, vz, wx, wy, wz]
        self._cart_vel_stamp = 0.0
        self._cart_vel_timeout_s = 0.35
        self._vel_teleop_active = False
        self._was_translating = False
        self._was_rotating = False

        # Viscous-damped soft-landing state
        self._settle_elapsed = 0.0
        self._settle_still_elapsed = 0.0
        self._settle_start_kp_scale = 1.0
        self._settle_passive_only = False
        self._disconnect_after_settle = False
        self._settle_done_evt = threading.Event()
        self._settle_done_evt.set()

        # Gripper command state (motor-frame output radians + 2*pi power-on wrap offset)
        self._gripper_detected = False
        self._gripper_active = False
        self._gripper_wrap_offset = 0.0
        self._gripper_q_cmd = config.gripper.open_rad
        self._gripper_q_goal = config.gripper.open_rad
        self._jaw_assist_closing = False
        self._battery_close_profile = False
        self._paper_jaw_travel = False
        self._paper_jaw_dq = 0.
        self._jaw_speed_percent = config.gripper.speed_percent
        self._gripper_force_scale = float(np.clip(config.gripper.force_scale, 0.25, 1.0))
        self._effective_gripper_force_scale = self._gripper_force_scale
        self._gripper_grasping = False
        self._gripper_torque_limited = False
        self._gripper_stall_s = 0.0
        self._gripper_fault: str | None = None

        # Runtime adjustable tuning & live safety flags
        self._demo = (config.name == "arm3" and config.side == "right"
                      and os.getenv("R1_STREAM_AB", "B") == "B")
        self._stream_prev = self._older = None
        self._tick_ms = self._io_ms = 0.0
        # Counters survive HTTP polling gaps. Never reset on a state read.
        self._pause_count = self._abort_count = 0
        self._cycle_log = CycleRing()
        self._peak_event = (0, 0.0)
        self._stream_blocked = False
        self._stop_unconfirmed = None
        self._stamps_seen = {}
        self._stale_channels = []
        self._test_arm = config.name == "arm3" and config.side == "right"
        self._scale_cap = 1.0
        self._pause_limit = self._abort_limit = config.max_joint_speed_rad_s
        self._speed_scale = self._scale_cap if self._test_arm else 0.5
        self._gravity_enabled = config.gravity_comp_enabled
        self._gravity_scale = config.gravity_comp_scale
        self._operator_yaw_deg = config.operator_yaw_deg
        self._min_sv = 1.0
        self._workspace_clamped = False
        self._floor_clamped = False
        self._rt = None
        if config.cartesian_backend == "robotune_rev488":
            from .rev123 import Rev123Host
            self._rt = Rev123Host(config)

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def mode(self) -> ControlMode:
        with self._lock:
            return self._mode

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._bus is not None and self._bus.is_open()

    def connect(self, timeout_s: float = 2.0) -> dict:
        # Serialize open/close across multiple clients. State reads use the
        # ordinary lock and are not held behind USB discovery or shutdown.
        with self._lifecycle_lock:
            return self._connect_locked(timeout_s)

    def _connect_locked(self,timeout_s:float) -> dict:
        with self._lock:
            if self._stop_unconfirmed:raise RuntimeError(self._stop_unconfirmed)
            if self._bus is not None and self._bus.is_open():
                if self._stop_evt.is_set():
                    raise RuntimeError("后台尚在断开；请等反馈后重试断开")
                return self.state_dict()

        bus = self._bus_factory(self.config)
        try:
            if not bus.open():
                raise RuntimeError(f"Failed to open bus for {self.name} ({self.config.port})")

            # Poll mode=0 stop frames until all 7 arm motors report fresh state.
            zero_arm = [MotorCommand(mode=0) for _ in range(7)]
            zero_grip = MotorCommand(mode=0) if self.config.gripper.enabled else None
            deadline = time.monotonic() + timeout_s
            snap = bus.snapshot()
            while time.monotonic() < deadline:
                bus.step(zero_arm, zero_grip)
                time.sleep(0.015)
                snap = bus.snapshot()
                if snap.all_arm_ready:
                    # Give gripper one extra cycle if enabled
                    if not self.config.gripper.enabled or snap.gripper_ready:
                        break
            if not snap.all_arm_ready:
                missing = [f"J{i + 1}" for i, fb in enumerate(snap.arm) if not fb.ready]
                raise TimeoutError(
                    f"{self.name}: timed out waiting for arm feedback (missing {missing})"
                )

        except BaseException:
            bus.close()
            raise

        q0 = np.array([fb.q for fb in snap.arm], dtype=float)
        fk0 = self.kin.fk(q0)

        with self._lock:
            self._bus = bus
            self._snapshot = snap
            self._snapshot_bus = bus
            self._fk = fk0
            self._q_cmd = q0.copy()
            self._q_goal = q0.copy()
            self._joint_traj = None
            self._kp_ramp_elapsed = 0.0
            self._cartesian_trajectory = None
            self._auto_pacing=False
            self._branch_ref = None
            self._cart_pos = fk0.position.copy()
            self._cart_rot = fk0.rotation.copy()
            self._cart_vel[:] = 0.0
            self._vel_teleop_active = False
            self._was_translating = False
            self._was_rotating = False
            self._settle_elapsed = 0.0
            self._settle_still_elapsed = 0.0
            self._disconnect_after_settle = False
            self._settle_done_evt.set()
            self._gripper_detected = bool(snap.gripper_ready)
            self._gripper_active = False
            self._gripper_grasping = False
            self._gripper_torque_limited = False
            self._gripper_stall_s = 0.0
            self._gripper_fault = None
            self._jaw_assist_closing = False
            self._battery_close_profile = False
            self._paper_jaw_travel = False
            self._paper_jaw_dq = 0.
            self._gripper_wrap_offset = 0.0
            if snap.gripper is not None and snap.gripper_ready:
                gq = float(snap.gripper.q)
                # M4010 single-turn 2*pi power-on wrap: center on the stroke midpoint so any
                # physical opening in [closed_rad .. open_rad] at any integer 2*pi turn maps
                # uniquely to its true logical angle (handles both open ~ -1.2 rad and closed ~ -6.3 rad).
                mid = 0.5 * (self.config.gripper.closed_rad + self.config.gripper.open_rad)
                turns = round((gq - mid) / (2.0 * math.pi))
                self._gripper_wrap_offset = turns * 2.0 * math.pi
                self._gripper_q_cmd = gq
                self._gripper_q_goal = gq
            self._mode = ControlMode.IDLE
            self._fault_reason = None
            self._stop_evt.clear()
            self._thread = threading.Thread(
                target=self._control_loop, name=f"r1-ctrl-{self.name}", daemon=True
            )
            self._thread.start()
            return self.state_dict()

    def current_pose_snapshot(self) -> dict | None:
        """Return measured joints, TCP position, gripper opening, and active-FOC flag."""
        with self._lock:
            snap = self._snapshot
            if snap is None or not snap.all_arm_ready:
                return None
            q_rad = [float(fb.q) for fb in snap.arm]
            fk = self._fk or self.kin.fk(q_rad)
            opening: float | None = None
            if snap.gripper is not None and snap.gripper.ready:
                gcfg = self.config.gripper
                span = max(1e-6, gcfg.open_rad - gcfg.closed_rad)
                logical_q = snap.gripper.q - self._gripper_wrap_offset
                opening = float(np.clip((logical_q - gcfg.closed_rad) / span, 0.0, 1.0))
            return {
                "q_rad": q_rad,
                "tcp_xyz_m": [float(v) for v in fk.position],
                "gripper_opening": opening,
                "is_active_foc": self._mode in _ACTIVE_FOC_MODES,
            }

    def current_recording_sample(self) -> dict | None:
        """Return a single lightweight observation + action sample for trajectory recording."""
        with self._lock:
            snap = self._snapshot
            if snap is None or not snap.all_arm_ready:
                return None
            q_rad = [float(fb.q) for fb in snap.arm]
            dq_rad_s = [float(fb.dq) for fb in snap.arm]
            tau_nm = [float(fb.tau) for fb in snap.arm]
            q_cmd_rad = [float(v) for v in self._q_cmd]
            fk = self._fk or self.kin.fk(q_rad)
            tcp_pose = [float(v) for v in fk.position] + [float(v) for v in fk.rpy]

            g_open = 1.0
            g_goal = 1.0
            g_tau = 0.0
            if snap.gripper is not None and snap.gripper.ready:
                gcfg = self.config.gripper
                span = max(1e-6, gcfg.open_rad - gcfg.closed_rad)
                logical_q = snap.gripper.q - self._gripper_wrap_offset
                logical_goal = self._gripper_q_goal - self._gripper_wrap_offset
                g_open = float(np.clip((logical_q - gcfg.closed_rad) / span, 0.0, 1.0))
                g_goal = float(np.clip((logical_goal - gcfg.closed_rad) / span, 0.0, 1.0))
                g_tau = float(snap.gripper.tau)

            return {
                "mode": self._mode.value,
                "observation.state": q_rad + [g_open],
                "observation.velocity": dq_rad_s,
                "observation.effort": tau_nm + [g_tau],
                "observation.tcp_pose": tcp_pose,
                "action": q_cmd_rad + [g_goal],
            }

    def _begin_settling_locked(
        self, *, disconnect_after: bool = False, passive_only: bool = False
    ) -> bool:
        """Transition an active FOC arm into viscous-damped soft-landing."""
        if self._mode == ControlMode.SETTLING:
            if disconnect_after:
                self._disconnect_after_settle = True
            if passive_only:
                self._settle_passive_only = True
                self._settle_start_kp_scale = 0.0
            return True
        if self._mode not in _ACTIVE_FOC_MODES:
            return False
        prev_mode = self._mode
        self._cartesian_trajectory = None
        if self._buffer_phase is not None and self._buffer_phase.status=="running":
            self._buffer_phase.stop("stop requested")
        self._joint_traj = None
        self._cart_vel[:] = 0.0
        self._vel_teleop_active = False
        self._was_translating = False
        self._was_rotating = False
        self._gripper_active = False
        self._settle_passive_only = bool(passive_only)
        if passive_only or prev_mode == ControlMode.GUIDE:
            self._settle_start_kp_scale = 0.0
        else:
            self._settle_start_kp_scale = min(
                1.0, self._kp_ramp_elapsed / max(1e-3, float(self.config.soft_start_s))
            )
        self._settle_elapsed = 0.0
        self._settle_still_elapsed = 0.0
        self._disconnect_after_settle = disconnect_after
        self._settle_done_evt.clear()
        self._mode = ControlMode.SETTLING
        return True

    def disconnect(self, *, graceful: bool = True) -> None:
        with self._lifecycle_lock:
            self._disconnect_locked(graceful=graceful)

    def _disconnect_locked(self, *, graceful: bool = True) -> None:
        wait_settle = False
        with self._lock:
            if (
                graceful
                and self._bus is not None
                and self._bus.is_open()
                and self._thread is not None
                and self._thread.is_alive()
            ):
                wait_settle = self._begin_settling_locked(disconnect_after=False)

        if wait_settle:
            timeout = max(1.0, float(self.config.settle_timeout_s) + 1.5)
            self._settle_done_evt.wait(timeout=timeout)

        self._stop_evt.set()
        thread = None
        with self._lock:
            thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.5)
            if thread.is_alive():
                raise RuntimeError("驱动工作线程尚未结束；未重复打开或关闭设备，请稍后重试断开")
        with self._lock:
            self._thread = None
        self._close_bus_locked()

    def _close_bus_locked(self) -> None:
        with self._lock:
            if self._buffer_phase is not None and self._buffer_phase.status=="running":
                self._buffer_phase.stop("controller state changed")
            if self._bus is not None:
                try:
                    self._bus.stop_all()
                finally:
                    self._bus.close()
                    self._bus = None
            self._mode = ControlMode.DISCONNECTED
            self._cartesian_trajectory = None
            self._snapshot_bus = None
            self._joint_traj = None
            self._cart_vel[:] = 0.0
            self._vel_teleop_active = False
            self._was_translating = False
            self._was_rotating = False
            self._disconnect_after_settle = False
            self._settle_done_evt.set()
            self._gripper_active = False

    def set_mode(self, mode: ControlMode | str, *, supported_start: bool = False, startup_plan=None) -> dict:
        target_mode = ControlMode(mode)
        if target_mode in (ControlMode.DISCONNECTED, ControlMode.FAULT):
            raise ValueError(f"Cannot manually switch to '{target_mode.value}'")
        with self._lock:
            self._require_connected_locked()
            entry_snapshot = self._mode_entry_feedback_locked() if target_mode in _ACTIVE_FOC_MODES else None
            if self._buffer_phase is not None and self._buffer_phase.status=="running":
                self._buffer_phase.stop("controller state changed")
            if entry_snapshot is not None and supported_start and self._stale_channels:
                raise RuntimeError("stale motor feedback")
            if entry_snapshot is not None and supported_start:
                snap = self._snapshot
                if (target_mode != ControlMode.JOINT or self._mode != ControlMode.IDLE
                        or self.name != "arm3" or self._fault_reason or self._gripper_active
                        or not self._gravity_enabled or self._gravity_scale != 1.0
                        or snap is None or not snap.all_arm_ready or not snap.gripper_ready
                        or not snap.gripper or snap.gripper.mode or snap.gripper.error_code
                        or any(j.mode or j.error_code or abs(j.dq) >= .06 or j.max_temp >= self._axis_temperature_limit(i) for i,j in enumerate(snap.arm))):
                    raise RuntimeError("supported start requires healthy stationary idle arm3")
            self._cartesian_trajectory = None
            self._supported_elapsed = 0.0 if supported_start else 1.0
            if target_mode == ControlMode.SETTLING:
                if not self._begin_settling_locked(disconnect_after=False):
                    self._mode = ControlMode.IDLE
                return self.state_dict()
            if target_mode == ControlMode.IDLE:
                self._mode = ControlMode.IDLE
                self._joint_traj = None
                self._cart_vel[:] = 0.0
                self._vel_teleop_active = False
                self._was_translating = False
                self._was_rotating = False
                self._disconnect_after_settle = False
                self._settle_done_evt.set()
                self._fault_reason = None
                return self.state_dict()

            assert entry_snapshot is not None

            # Always anchor to the live measured pose on any FOC mode entry so there is zero jump.
            prev_mode = self._mode
            q_now = np.array([fb.q for fb in entry_snapshot.arm], dtype=float)
            fk_now = self.kin.fk(q_now)
            if self._rt is not None and target_mode in (ControlMode.CARTESIAN,ControlMode.GUIDE):
                if not self._gravity_enabled or self._gravity_scale != 1.:
                    raise RuntimeError("Robotune 需要既定重力模型")
                if startup_plan is not None:
                    if target_mode!=ControlMode.CARTESIAN or prev_mode!=ControlMode.IDLE:
                        raise RuntimeError("仅从松解状态启动回限")
                    self._rt.start(self,entry_snapshot,startup_plan)
                else:
                    self._rt.enter(q_now,prev_mode.value,target_mode.value)
            self._q_cmd = q_now.copy()
            self._stream_prev = self._older = None
            if prev_mode == ControlMode.IDLE:
                self._stream_blocked = False
            self._q_goal = q_now.copy()
            self._joint_traj = None
            self._cartesian_trajectory = None
            self._auto_pacing=False
            self._branch_ref = None
            self._cart_pos = fk_now.position.copy()
            self._cart_rot = fk_now.rotation.copy()
            self._cart_vel[:] = 0.0
            self._vel_teleop_active = False
            self._was_translating = False
            self._was_rotating = False
            self._disconnect_after_settle = False
            self._settle_done_evt.set()
            self._fault_reason = None
            if prev_mode not in (ControlMode.HOLD, ControlMode.JOINT, ControlMode.CARTESIAN):
                self._kp_ramp_elapsed = 0.0
            self._mode = target_mode
            return self.state_dict()

    def _mode_entry_feedback_locked(self) -> BusSnapshot:
        """Qualify the cached snapshot without sending commands or mutating mode state."""
        def reject(reason: str) -> None:
            raise RuntimeError(f"{self.name}: cannot enter active mode: {reason}")

        if self._stop_unconfirmed:reject(self._stop_unconfirmed)
        if self._mode == ControlMode.FAULT:
            reject("controller fault must be cleared")
        snapshot = self._snapshot
        bus = self._bus
        if bus is None or self._snapshot_bus is not bus or snapshot is None:
            reject("no feedback from this connection")
        inhibited = getattr(bus, "active_tx_inhibited", None)
        if inhibited is not None and inhibited():
            reject("native Stop is latched; explicit verified recovery is required")
        if not snapshot.all_arm_ready or len(snapshot.arm) != 7:
            reject("incomplete arm feedback")
        now_ns = bus.feedback_clock_ns()
        for i, fb in enumerate(snapshot.arm, start=1):
            if not fb.ready or type(fb.stamp_ns) is not int or fb.stamp_ns <= 0:
                reject(f"J{i} missing feedback")
            if not 0 <= now_ns - fb.stamp_ns <= _MODE_ENTRY_MAX_FEEDBACK_AGE_NS:
                reject(f"J{i} feedback outside freshness window")
            if fb.error_code != 0:
                reject(f"J{i} hardware error 0x{fb.error_code:x}")
            if not all(math.isfinite(value) for value in (fb.q, fb.dq, fb.tau)):
                reject(f"J{i} non-finite feedback")
        return snapshot

    def move_to_joint_pose(
        self,
        q_rad: Sequence[float],
        *,
        gripper_opening: float | None = None,
        settle_after: bool = False,
        disconnect_after: bool = False,
    ) -> dict:
        """Smoothly move all 7 joints synchronously (S-curve + kp soft-start) to `q_rad`."""
        if len(q_rad) != 7:
            raise ValueError("Expected 7 joint angles in radians")
        with self._lock:
            if self._buffer_phase is not None and self._buffer_phase.status=="running":
                raise RuntimeError("buffered phase active; cancel before another actuator request")
            self._require_connected_locked()
            prev_mode = self._mode
            if prev_mode not in (ControlMode.HOLD, ControlMode.JOINT, ControlMode.CARTESIAN):
                raise RuntimeError(f"{self.name}: enable position control before requesting a joint pose")
            self._mode_entry_feedback_locked()
            self._cartesian_trajectory = None
            q_start = self._q_cmd.copy()
            self._check_arm_range(q_rad)
            q_goal = self.kin.clamp_q(q_rad, margin=1e-3)
            max_delta = float(np.max(np.abs(q_goal - q_start)))
            # Quintic S-curve peak speed factor is 1.875; keep peak within configured speed ceiling.
            v_peak = max(0.15, float(self.config.max_joint_speed_rad_s) * self._speed_scale * 0.8)
            duration_s = max(0.4, 1.875 * max_delta / v_peak) if max_delta > 1e-3 else 0.2

            self._q_cmd = q_start.copy()
            self._q_goal = q_goal.copy()
            self._joint_traj = _JointTrajectory(
                q_start=q_start,
                q_goal=q_goal,
                duration_s=duration_s,
                elapsed_s=0.0,
                settle_after=bool(settle_after or disconnect_after),
                disconnect_after=bool(disconnect_after),
            )
            self._cart_vel[:] = 0.0
            self._vel_teleop_active = False
            self._was_translating = False
            self._was_rotating = False
            self._disconnect_after_settle = False
            self._settle_done_evt.set()
            self._fault_reason = None
            self._mode = ControlMode.JOINT

        if gripper_opening is not None and self.config.gripper.enabled and self._gripper_detected:
            self.set_gripper_opening(gripper_opening)
        return self.state_dict()

    def go_home(self, *, settle_and_disconnect: bool = False) -> dict:
        """Smoothly move in joint space back to the self-supported home posture."""
        return self.move_to_joint_pose(
            self._home_q,
            settle_after=settle_and_disconnect,
            disconnect_after=settle_and_disconnect,
        )

    def estop(self, reason: str = "Emergency stop requested", *, hard: bool = False) -> dict:
        """Stop all motion immediately.

        1st press while in an active FOC mode applies pure passive viscous braking
        (`kp=0, tau=0, kd=settle_kd`) so a lifted QDD arm lowers gently instead of
        slamming onto the table, then cuts `mode=0` once stationary.
        A 2nd press while settling (or `hard=True`) cuts `mode=0` instantaneously.
        """
        # Fast hard-stop intent: does not wait for the Python state lock.
        if hard:
            bus = self._bus
            request_stop = getattr(bus, "request_stop", None)
            if request_stop is not None:
                request_stop()
        with self._lock:
            if self._stop_unconfirmed:
                if hard and self._bus is not None:self._bus.stop_all()
                return self.state_dict()
            if self._buffer_phase is not None and self._buffer_phase.status=="running":
                self._buffer_phase.stop("stop requested")
            self._cartesian_trajectory = None
            self._joint_traj = None
            self._cart_vel[:] = 0.0
            self._vel_teleop_active = False
            self._was_translating = False
            self._was_rotating = False
            self._gripper_active = False
            self._gripper_grasping = False
            self._gripper_torque_limited = False
            self._gripper_stall_s = 0.0
            if self._bus is not None and self._bus.is_open():
                self._fault_reason = reason
                if (
                    not hard
                    and self._mode in _ACTIVE_FOC_MODES
                    and self._thread is not None
                    and self._thread.is_alive()
                ):
                    self._begin_settling_locked(disconnect_after=False, passive_only=True)
                else:
                    self._disconnect_after_settle = False
                    self._settle_passive_only = False
                    self._settle_done_evt.set()
                    self._mode = ControlMode.IDLE
                    self._bus.stop_all()
            return self.state_dict()

    def clear_faults(self) -> dict:
        with self._lock:
            self._require_connected_locked()
            assert self._bus is not None
            self._bus.clear_faults()
            self._fault_reason = None
            self._gripper_fault = None
            if self._mode == ControlMode.FAULT:
                self._mode = ControlMode.IDLE
            return self.state_dict()

    def set_speed_scale(self, scale: float, *, automatic=False) -> None:
        with self._lock:
            self._speed_scale = float(np.clip(scale, 0.001 if automatic else 0.05, self._scale_cap))

    def set_gravity_comp(self, enabled: bool, scale: float | None = None) -> None:
        with self._lock:
            if self._rt is not None and (not enabled or (scale is not None and scale != 1.)):
                raise ValueError("rev488 禁止叠加或关闭重力前馈")
            self._gravity_enabled = bool(enabled)
            if scale is not None:
                self._gravity_scale = float(np.clip(scale, 0.0, 1.5))

    def set_operator_yaw(self, yaw_deg: float) -> None:
        with self._lock:
            self._operator_yaw_deg = float(yaw_deg)

    def set_base_yaw(self, yaw_deg: float) -> None:
        """Rotate logical world frame around +Z without jumping active Cartesian targets."""
        with self._lock:
            if self._rt is not None and yaw_deg!=90.:
                raise ValueError("rev488 工作台基座方向已标定")
            self._cartesian_trajectory = None
            self.kin.set_base_yaw(yaw_deg)
            self._default_fk = self.kin.fk(self._home_q)
            if self._snapshot is not None and self._snapshot.all_arm_ready:
                q_now = np.array([fb.q for fb in self._snapshot.arm], dtype=float)
                self._fk = self.kin.fk(q_now)
                fk_cmd = self.kin.fk(self._q_cmd)
                self._cart_pos = fk_cmd.position.copy()
                self._cart_rot = fk_cmd.rotation.copy()
                self._cart_vel[:] = 0.0
                self._vel_teleop_active = False
                self._was_translating = False
                self._was_rotating = False

    def _rotate_operator_twist(self, twist: np.ndarray) -> np.ndarray:
        if abs(self._operator_yaw_deg) < 1e-6:
            return twist
        yaw = math.radians(self._operator_yaw_deg)
        c, s = math.cos(yaw), math.sin(yaw)
        rot_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
        out = twist.copy()
        out[:3] = rot_z @ twist[:3]
        out[3:] = rot_z @ twist[3:]
        return out

    def _check_arm_range(self, target):
        if not self._demo:
            return
        q=np.asarray(target,dtype=float)
        if (q.shape!=(7,) or not np.isfinite(q).all()
                or np.any(q<=self.kin.lower_limits+math.radians(2))
                or np.any(q>=self.kin.upper_limits-math.radians(2))):
            raise ValueError("arm3 target inside 2 degree reserve")

    def set_joint_target(self, q_rad: Sequence[float]) -> dict:
        if len(q_rad) != 7:
            raise ValueError("Expected 7 joint angles in radians")
        with self._lock:
            self._require_connected_locked()
            if self._buffer_phase is not None and self._buffer_phase.status=="running":
                raise RuntimeError("buffered phase active")
            if self._mode != ControlMode.JOINT:
                raise RuntimeError(
                    f"{self.name}: switch to JOINT mode explicitly before setting joint targets"
                )
            if self._stream_blocked or self._stale_channels:
                raise RuntimeError("joint stream blocked: check speed and feedback timestamps")
            if np.shape(q_rad) != (7,) or not np.all(np.isfinite(q_rad)):
                raise ValueError("non-finite joint target")
            self._check_arm_range(q_rad)
            goal = self.kin.clamp_q(q_rad)
            if not np.all(np.isfinite(goal)):
                raise ValueError("non-finite joint target")
            self._joint_traj = None
            if self._demo and self._stream_prev is None:
                self._stream_prev = self._q_goal.copy()
            self._q_goal = goal
            return self.state_dict()

    def buffered_available(self):
        return self.mock or (self._native_phase_opt_in and self._demo
                             and self.config.name=="arm3" and self.config.side=="right")

    def console_curve_points(self, endpoints, peak):
        """Sample the exact same trajectory primitive used by saved-pose restore."""
        q=np.asarray(endpoints,dtype=float)
        if q.shape!=(2,7) or not np.isfinite(q).all():
            raise ValueError("expected two finite console curve endpoints")
        dt=1.0/float(self.config.rate_hz)
        d=float(np.max(np.abs(q[1]-q[0])))
        # Same 1.875 maximum speed coefficient as restore, with the stricter
        # checked grasp-workspace rate and acceleration bounds left intact.
        v=min(math.radians(30.),float(peak)*.8)
        duration=max(.4,1.875*d/max(v,1.e-4),
                     math.sqrt((10./math.sqrt(3.))*d/math.radians(77.)))
        n=max(5,math.ceil(duration/dt))
        if n>6000:raise ValueError("console curve too long")
        trajectory=_JointTrajectory(q_start=q[0],q_goal=q[1],duration_s=n*dt)
        out=[]
        for i in range(n+1):
            trajectory.elapsed_s=i*dt
            out.append(trajectory.sample())
        return np.asarray(out)

    def start_buffered_phase(self, phase, tag, points):
        if not self.buffered_available():
            raise RuntimeError("buffered phase is not enabled for this arm")
        if phase not in BUFFER_PHASES or not tag or len(tag)>64:
            raise ValueError("unknown buffered phase or tag")
        dt=1.0/float(self.config.rate_hz)
        peak=self.config.max_joint_speed_rad_s*self._speed_scale
        if phase in ("upright","upright_transition"):
            points=self.console_curve_points(points,peak)
        q=validate_samples(points,self.kin.lower_limits,self.kin.upper_limits,dt,
                           min(peak,math.radians(20.)) if phase in CONTACT_PHASES else peak)
        with self._lock:
            self._require_connected_locked()
            if self._mode!=ControlMode.JOINT or self._snapshot is None or self._joint_traj is not None:
                raise RuntimeError("buffered phase requires a stationary connected JOINT arm")
            prev=self._buffer_phase
            if prev is not None and prev.tag==tag:
                if prev.kind!=phase or not np.array_equal(prev.points,q):
                    raise RuntimeError("phase tag already used for different data")
                return prev.report()
            if prev is not None and prev.status=="running":
                raise RuntimeError("only one buffered phase may run")
            if tag in self._recent_buffer_tags or len(self._recent_buffer_tags)>=2000:
                raise RuntimeError("phase identifier already used or session full")
            if not self.mock:
                if (not self._snapshot.all_arm_ready or self._stream_blocked or self._stale_channels
                        or self._fault_reason or self._supported_elapsed<1.
                        or self._peak_event[1] is None or not self._gravity_enabled
                        or self._gravity_scale!=1. or self.kin.base_yaw_deg!=90.):
                    raise RuntimeError("native feedback, configuration or settled JOINT not verified")
                if any(fb.mode!=1 or fb.max_temp>=self._axis_temperature_limit(i) or not 43<fb.voltage<52
                       for i,fb in enumerate(self._snapshot.arm)):
                    raise RuntimeError("native joint feedback not ready")
                g=self._snapshot.gripper
                if g is None or not self._snapshot.gripper_ready or self._gripper_fault or g.error_code or g.max_temp>=min(55,self.config.gripper.max_temperature_c):
                    raise RuntimeError("native gripper feedback not ready")
                if phase in LOADED_PHASES and not self._gripper_active:
                    raise RuntimeError("loaded transfer requires active gripper")
            measured=np.array([fb.q for fb in self._snapshot.arm])
            velocity=np.array([fb.dq for fb in self._snapshot.arm])
            if np.max(np.abs(q[0]-self._q_cmd))>math.radians(.04):
                raise RuntimeError("phase start: commanded path changed; replan required")
            if not stationary_tracking_ok(phase,measured-self._q_cmd):
                j=int(np.argmax(np.abs(measured-self._q_cmd)))
                raise RuntimeError(f"phase start: J{j+1} tracking differs by {abs(math.degrees(measured[j]-self._q_cmd[j])):.2f} degrees")
            if not np.isfinite(velocity).all() or np.max(np.abs(velocity))>.10:
                raise RuntimeError("phase start: actual joints are not stationary")
            now=time.monotonic()
            self._buffer_phase=BufferedPhase(phase,tag,q,dt,now,now+LEASE_S,
                self.config.max_joint_speed_rad_s*self._speed_scale,
                feedback_limit=self._abort_limit)
            self._recent_buffer_tags.add(tag)
            b=self._buffer_phase
            b.grip_key=(self._gripper_active,self._gripper_q_goal,self._gripper_force_scale)
            if self._snapshot.gripper is not None:
                b.gripper_q_start=float(self._snapshot.gripper.q)
            self._q_goal=self._q_cmd.copy()
            return b.report()

    def buffered_phase_status(self, tag, *, cancel=False):
        if not self.buffered_available():raise RuntimeError("buffered phase not enabled")
        with self._lock:
            b=self._buffer_phase
            if b is None or b.tag!=tag:raise RuntimeError("unknown buffered phase")
            if b.status=="running":
                if cancel or self._mode!=ControlMode.JOINT:b.stop("cancelled or mode changed")
                else:b.renew(time.monotonic())
            return b.report()

    def jog_joint(self, joint_index: int, delta_rad: float) -> dict:
        if not 0 <= joint_index < 7:
            raise ValueError("joint_index must be 0..6")
        with self._lock:
            if self._buffer_phase is not None and self._buffer_phase.status=="running":
                raise RuntimeError("buffered phase active; cancel before another actuator request")
            self._require_connected_locked()
            if self._mode != ControlMode.JOINT:
                raise RuntimeError(
                    f"{self.name}: switch to JOINT mode explicitly before jogging joints"
                )
            if self._stream_blocked or not math.isfinite(delta_rad):
                raise RuntimeError("blocked stream or invalid jog")
            self._joint_traj = None
            self._stream_prev = self._older = None
            goal = self._q_goal.copy()
            goal[joint_index] += float(delta_rad)
            self._check_arm_range(goal)
            self._q_goal = self.kin.clamp_q(goal)
            return self.state_dict()

    def set_gripper_opening(self, opening: float, *, free_closing: bool = False,
                            battery_close: bool = False, paper_travel: bool = False) -> dict:
        """Set Dex1 gripper normalized opening: 0.0 = closed, 1.0 = open."""
        opening = float(np.clip(opening, 0.0, 1.0))
        gcfg = self.config.gripper
        logical_rad = gcfg.closed_rad + opening * (gcfg.open_rad - gcfg.closed_rad)
        with self._lock:
            if battery_close:
                from .protection import BATTERY_CLOSE_OPENING, BATTERY_FORCE_MIN, BATTERY_FORCE_MAX
                if opening != BATTERY_CLOSE_OPENING or not BATTERY_FORCE_MIN<=self._gripper_force_scale<=BATTERY_FORCE_MAX:
                    raise ValueError("电池连续闭爪需要已验证的终点与保持力度")
            if self._buffer_phase is not None and self._buffer_phase.status=="running":
                raise RuntimeError("buffered phase active; cancel before another actuator request")
            self._require_connected_locked()
            if not gcfg.enabled:
                raise RuntimeError(f"{self.name}: gripper is disabled in config")
            if self._gripper_fault is not None:
                # Allow recovery once gripper has cooled down and cleared error code
                gfb = self._snapshot.gripper if self._snapshot else None
                if (
                    gfb is not None
                    and gfb.error_code == 0
                    and gfb.max_temp <= gcfg.max_temperature_c - 3
                ):
                    self._gripper_fault = None
                else:
                    raise RuntimeError(f"{self.name}: {self._gripper_fault}")
            if (
                self._snapshot
                and self._snapshot.gripper
                and self._snapshot.gripper.ready
                and not self._gripper_active
            ):
                self._gripper_q_cmd = float(self._snapshot.gripper.q)
            self._gripper_q_goal = logical_rad + self._gripper_wrap_offset
            self._jaw_assist_closing = free_closing and opening >= .30
            self._battery_close_profile = battery_close
            self._paper_jaw_travel = paper_travel
            self._paper_jaw_dq = 0.
            self._gripper_active = True
            return self.state_dict()

    def freeze_closing(self):
        """Pause uncompleted closing travel. Never open the gripper on timeout."""
        with self._lock:
            if self._gripper_active and self._gripper_q_goal<self._gripper_q_cmd:
                self._gripper_q_goal=self._gripper_q_cmd
                self._paper_jaw_dq=0.

    def freeze_opening(self):
        """Cancel remaining opening travel without releasing the bus or clearing a fault."""
        with self._lock:
            if not self._gripper_active:return False
            g=self._snapshot.gripper if self._snapshot is not None else None
            if not g or not g.ready or g.error_code or self._stop_unconfirmed or self._gripper_fault:
                self._gripper_q_goal=self._gripper_q_cmd
                return False
            if self._gripper_q_goal<=g.q and self._gripper_q_cmd<=g.q:return False
            # Use the actual motor frame, including any wrap correction.
            if (self._bus is None or not 0<=self._bus.feedback_clock_ns()-g.stamp_ns<=_MODE_ENTRY_MAX_FEEDBACK_AGE_NS
                    or not math.isfinite(g.q)):
                self._gripper_q_goal=self._gripper_q_cmd
                return False
            self._gripper_q_goal=self._gripper_q_cmd=float(g.q)
            self._paper_jaw_dq=0.
            self._jaw_assist_closing=False
            return True

    def cancel_battery_close(self):
        """Stop advancing the current close target while preserving jaw output."""
        with self._lock:
            if self._battery_close_profile:
                self._gripper_q_goal = self._gripper_q_cmd
                self._gripper_force_scale = self._effective_gripper_force_scale
                self._battery_close_profile = False
                self._paper_jaw_travel = False
                self._paper_jaw_dq = 0.

    def set_gripper_speed(self, percent):
        from .protection import validate_jaw_percent

        speed=validate_jaw_percent(percent)
        with self._lock:
            self._jaw_speed_percent=speed

    def set_gripper_force(self, force_scale: float) -> dict:
        """Set Dex1 gripper grasping force scale in [0.25 .. 1.0] (gentle / standard / firm)."""
        with self._lock:
            if self._buffer_phase is not None and self._buffer_phase.status=="running":
                raise RuntimeError("buffered phase active; cancel before another actuator request")
            self._gripper_force_scale = float(np.clip(force_scale, 0.25, 1.0))
            return self.state_dict()

    def stop_gripper(self) -> dict:
        with self._lock:
            if self._buffer_phase is not None and self._buffer_phase.status=="running":
                raise RuntimeError("buffered phase active; cancel before another actuator request")
            self._gripper_active = False
            self._gripper_grasping = False
            self._gripper_torque_limited = False
            self._gripper_stall_s = 0.0
            return self.state_dict()

    def _latch_stop_locked(self, reason, channels=()):
        """Revoke writes before attempting stop. Never infer stillness from TX."""
        if self._stop_unconfirmed:return
        self._stop_unconfirmed="STOP_NOT_CONFIRMED · "+reason+"；已锁存，需现场核查后结束会话"
        self._fault_reason=self._stop_unconfirmed
        self._mode=ControlMode.FAULT
        self._cartesian_trajectory = None
        self._stale_channels=list(channels)
        self._stream_blocked=True
        self._gripper_active=False
        self._joint_traj=None
        self._cart_vel[:]=0.
        self._vel_teleop_active=False
        self._disconnect_after_settle=False
        self._settle_done_evt.set()
        self._stop_evt.set()
        if self._buffer_phase is not None and self._buffer_phase.status=="running":
            self._buffer_phase.stop(self._stop_unconfirmed)
        for name in ("request_stop","stop_all"):
            fn=getattr(self._bus,name,None)
            if fn is not None:
                try:fn()
                except Exception as exc:self._fault_reason+=f" · {name} failed {exc}"

        if getattr(self,"fault_log",None):
            try:
                import json
                snap=self._snapshot
                channels=list(snap.arm)+[snap.gripper]
                now=self._bus.feedback_clock_ns()
                record=dict(unix_ns=time.time_ns(),pid=os.getpid(),fault=self._fault_reason,
                    stale=self._stale_channels,tick_ms=self._tick_ms,io_ms=self._io_ms,
                    age_ms=[round((now-v.stamp_ns)/1e6,2) if v else None for v in channels],
                    ready=[bool(v and v.ready) for v in channels],
                    recent_send_ms=np.round(np.diff([row[1] for row in list(self._cycle_log.data)[-21:]])*1000,2).tolist())
                self.fault_log.parent.mkdir(parents=True,exist_ok=True)
                with self.fault_log.open("a") as file:file.write(json.dumps(record,ensure_ascii=False)+"\n")
            except Exception:pass
        if not self.mock:
            import sys
            try:print(self._fault_reason,file=sys.stderr,flush=True)
            except (OSError,ValueError):pass

    def _expired(self,bus,snap):
        now=bus.feedback_clock_ns()
        channels=list(snap.arm)
        if self.config.gripper.enabled:channels.append(snap.gripper)
        return [i for i,fb in enumerate(channels,1)
                if not fb or not fb.ready or not 0<=now-fb.stamp_ns<=_MODE_ENTRY_MAX_FEEDBACK_AGE_NS]

    def _require_connected_locked(self) -> None:
        if self._stop_unconfirmed:raise RuntimeError(self._stop_unconfirmed)
        if self._bus is None or not self._bus.is_open():
            raise RuntimeError(f"{self.name}: not connected")

    def _control_loop(self) -> None:
        from .thread_roles import schedule
        schedule("writer")
        period = 1.0 / max(10.0, float(self.config.rate_hz))
        prev_t = time.monotonic()
        next_tick = prev_t + period

        while not self._stop_evt.is_set():
            t0 = time.monotonic()
            self._tick_ms = (t0 - prev_t) * 1000
            dt = min(0.05, max(1e-3, t0 - prev_t))
            prev_t = t0

            try:
                should_close = self._step_once(dt, t0)
                if should_close:
                    self._close_bus_locked()
                    break
            except Exception as exc:  # pragma: no cover - safety catch-all
                with self._lock:
                    if self._test_arm:
                        self._latch_stop_locked(f"控制链异常 {exc}")
                        break
                    self._mode = ControlMode.FAULT
                    self._cartesian_trajectory = None
                    self._fault_reason = f"Control loop error: {exc}"
                    self._joint_traj = None
                    self._cart_vel[:] = 0.0
                    self._disconnect_after_settle = False
                    self._settle_done_evt.set()
                    self._gripper_active = False
                    if self._bus is not None and self._bus.is_open():
                        self._bus.stop_all()

            finished = time.monotonic()
            if finished >= next_tick:
                next_tick = finished + period
                continue
            self._stop_evt.wait(next_tick - finished)
            next_tick += period

    def _step_once(self, dt: float, now: float) -> bool:
        close_after_step = False
        with self._lock:
            bus = self._bus
            if self._stop_unconfirmed:return False
            if bus is None or not bus.is_open():
                if self._test_arm and (self._mode in (*_ACTIVE_FOC_MODES,ControlMode.SETTLING) or self._gripper_active):
                    self._latch_stop_locked("总线断开")
                return False
            capture_ticket = getattr(bus, "capture_batch_ticket", None)
            batch_ticket = capture_ticket() if capture_ticket is not None else None
            snap = bus.snapshot()
            self._cartesian_pace = (None, 1.)
            self._snapshot = snap
            self._feedback_sequence += 1
            self._feedback_updated.notify_all()
            self._snapshot_bus = bus
            q_meas = np.array([fb.q for fb in snap.arm], dtype=float)
            self._fk = self.kin.fk(q_meas)
            if snap.gripper_ready:
                self._gripper_detected = True

            mode = self._mode
            buffered=self._buffer_phase
            if buffered is not None and buffered.status=="running" and mode!=ControlMode.JOINT:
                buffered.stop("mode changed")
            if self._test_arm:
                channels = list(snap.arm) + ([snap.gripper] if self.config.gripper.enabled else [])
                stale = []
                for i, fb in enumerate(channels, 1):
                    stamp = getattr(fb, "stamp_ns", 0)
                    prev_stamp, changed = self._stamps_seen.get(i, (0, now))
                    if stamp > prev_stamp:
                        self._stamps_seen[i] = (stamp, now)
                    elif stamp <= 0 or stamp < prev_stamp or now - changed >= .18:
                        stale.append(i)
                if mode in (*_ACTIVE_FOC_MODES,ControlMode.SETTLING) or self._gripper_active:
                    stale=sorted(set(stale+self._expired(bus,snap)))
                    if stale:
                        self._latch_stop_locked(f"反馈过期 {stale}",stale)
                        return False
                self._stale_channels = stale
                if stale and mode == ControlMode.JOINT and self._joint_traj is None:
                    self._stream_blocked = True
            if mode == ControlMode.JOINT:
                before = (self._pause_count, self._abort_count)
                for j, fb in enumerate(snap.arm, 1):
                    v = abs(float(fb.dq))
                    if not math.isfinite(v) or v > self._abort_limit:
                        self._abort_count += 1
                        self._peak_event = (j, v if math.isfinite(v) else None)
                    elif v >= self._pause_limit:
                        self._pause_count += 1
                if self._test_arm and self._joint_traj is None:
                    if self._abort_count != before[1]:
                        self._stream_blocked = True
                    if self._stream_blocked or self._pause_count != before[0]:
                        self._q_goal = self._q_cmd.copy()
                        self._stream_prev = self._older = None
            prev, self._stream_prev = self._stream_prev, None
            older, self._older = self._older, None
            max_step = self.config.max_joint_speed_rad_s * self._speed_scale * dt

            # Hardware fault & over-temperature checks while active in FOC or SETTLING
            if mode in (*_ACTIVE_FOC_MODES, ControlMode.SETTLING):
                fault = self._check_hardware_health(snap, q_meas, mode)
                if fault is not None:
                    self._mode = ControlMode.FAULT
                    self._cartesian_trajectory = None
                    self._fault_reason = fault
                    self._joint_traj = None
                    self._cart_vel[:] = 0.0
                    self._disconnect_after_settle = False
                    self._settle_done_evt.set()
                    self._gripper_active = False
                    bus.stop_all()
                    return False

            stream = self._cartesian_trajectory
            if mode != ControlMode.CARTESIAN or not getattr(stream, "line_stream", False):
                stream = None
            payload = self._line_load if mode == ControlMode.CARTESIAN else None
            if payload is not None and self._kp_ramp_elapsed >= self.config.soft_start_s:
                payload.advance(dt)
            # Compute arm commands according to mode
            if mode in (ControlMode.IDLE, ControlMode.FAULT, ControlMode.DISCONNECTED):
                arm_cmds = [MotorCommand(mode=0) for _ in range(7)]
            elif self._rt is not None and mode in (ControlMode.CARTESIAN, ControlMode.GUIDE):
                # One producer for all five MIT fields. Never add the R8.9 compensation or gains.
                self._kp_ramp_elapsed=min(self.config.soft_start_s,self._kp_ramp_elapsed+min(dt,1./self.config.rate_hz))
                arm_cmds=self._rt.cycle(self,snap,dt,now,guide=mode==ControlMode.GUIDE)
            else:
                tau_ff = (
                    self.kin.gravity_torque(q_meas) * self._gravity_scale
                    if self._gravity_enabled
                    else np.zeros(7, dtype=float)
                )

                if mode == ControlMode.SETTLING:
                    self._settle_elapsed += dt
                    self._q_cmd = q_meas.copy()
                    if self._settle_passive_only:
                        kp_alpha = 0.0
                        grav_alpha = 0.0
                    else:
                        kp_ramp = max(1e-3, float(self.config.settle_kp_ramp_s))
                        grav_fade = max(1e-3, float(self.config.settle_gravity_fade_s))
                        kp_alpha = max(0.0, 1.0 - self._settle_elapsed / kp_ramp) * (
                            self._settle_start_kp_scale
                        )
                        grav_alpha = max(0.0, 1.0 - self._settle_elapsed / grav_fade)

                    max_dq = max(abs(float(fb.dq)) for fb in snap.arm)
                    if grav_alpha <= 0.0 and max_dq <= float(
                        self.config.settle_vel_threshold_rad_s
                    ):
                        self._settle_still_elapsed += dt
                    else:
                        self._settle_still_elapsed = 0.0

                    max_timeout = (
                        min(3.5, float(self.config.settle_timeout_s))
                        if self._settle_passive_only
                        else float(self.config.settle_timeout_s)
                    )
                    settled = (
                        self._settle_still_elapsed >= float(self.config.settle_hold_s)
                        or self._settle_elapsed >= max_timeout
                    )
                    if settled:
                        self._mode = ControlMode.IDLE
                        close_after_step = self._disconnect_after_settle
                        self._disconnect_after_settle = False
                        self._settle_passive_only = False
                        self._settle_done_evt.set()
                        arm_cmds = [MotorCommand(mode=0) for _ in range(7)]
                    else:
                        arm_cmds = [
                            MotorCommand(
                                q=float(q_meas[i]),
                                dq=0.0,
                                tau=float(tau_ff[i]) * grav_alpha,
                                kp=float(self.config.arm_kp[i]) * kp_alpha,
                                kd=float(self.config.settle_kd[i]),
                                mode=1,
                                timeout=True,
                            )
                            for i in range(7)
                        ]
                elif mode == ControlMode.GUIDE:
                    self._q_cmd = q_meas.copy()
                    arm_cmds = [
                        MotorCommand(
                            q=float(q_meas[i]),
                            dq=0.0,
                            tau=float(tau_ff[i]),
                            kp=0.0,
                            kd=float(self.config.guide_kd[i]),
                            mode=1,
                            timeout=True,
                        )
                        for i in range(7)
                    ]
                else:
                    self._kp_ramp_elapsed = min(
                        float(self.config.soft_start_s), self._kp_ramp_elapsed + dt
                    )
                    kp_scale = (
                        min(1.0, self._kp_ramp_elapsed / float(self.config.soft_start_s))
                        if self.config.soft_start_s > 1e-4
                        else 1.0
                    )
                    gains = None
                    if mode == ControlMode.JOINT:
                        if buffered is not None and buffered.status=="running":
                            feedback_ok=(snap.all_arm_ready and not self._stream_blocked and
                                not self._stale_channels and self._speed_scale*self.config.max_joint_speed_rad_s>=buffered.speed_limit)
                            if not self.mock:
                                g=snap.gripper
                                feedback_ok=(feedback_ok and self.buffered_available()
                                    and self._gravity_enabled and self._gravity_scale==1.
                                    and self.kin.base_yaw_deg==90.
                                    and all(f.mode==1 and f.max_temp<self._axis_temperature_limit(i) and 43<f.voltage<52 for i,f in enumerate(snap.arm))
                                    and not self.kin.near_limits(q_meas,warn_deg=2.)
                                    and self.kin.min_singular_value(q_meas)>.021
                                    and g is not None and snap.gripper_ready and not g.error_code
                                    and not self._gripper_fault and g.max_temp<min(55,self.config.gripper.max_temperature_c) and abs(g.tau)<1.25
                                    and buffered.grip_key==(self._gripper_active,self._gripper_q_goal,self._gripper_force_scale)
                                    and buffered.gripper_q_start is not None and
                                    abs(float(g.q)-buffered.gripper_q_start)<(.20 if buffered.kind in LOADED_PHASES else .15))
                            self._q_cmd=buffered.advance(now,dt,q_meas,
                                np.array([fb.dq for fb in snap.arm]),self._q_cmd,feedback_ok)
                            self._q_goal=self._q_cmd.copy()
                            if buffered.status=="stopped" and buffered.stop_detail:
                                buffered.stop_detail.update(
                                    feedback_torque_nm=[float(round(f.tau,4)) if math.isfinite(f.tau) else None for f in snap.arm],
                                    gravity_feedforward_nm=np.asarray(tau_ff).round(4).tolist(),
                                    joint_temp_c=[int(f.max_temp) for f in snap.arm],
                                )
                        elif self._joint_traj is not None:
                            self._joint_traj.elapsed_s += dt
                            self._q_cmd = self._joint_traj.sample()
                            if self._joint_traj.elapsed_s >= self._joint_traj.duration_s:
                                traj = self._joint_traj
                                self._q_cmd = traj.q_goal.copy()
                                self._q_goal = traj.q_goal.copy()
                                self._joint_traj = None
                                if traj.settle_after:
                                    self._begin_settling_locked(
                                        disconnect_after=traj.disconnect_after
                                    )
                        else:
                            delta = self._q_goal - self._q_cmd
                            if self._demo:
                                # No catch-up jump after a delayed cycle.
                                max_step = min(max_step, self.config.max_joint_speed_rad_s
                                               * self._speed_scale / self.config.rate_hz)
                                if prev is not None or older is not None:
                                    prior = self._q_goal if prev is None else prev
                                    delta = stream_delta(delta, self._q_cmd, prior, older)
                                    self._older = prev
                            self._q_cmd = self._q_cmd + np.clip(delta, -max_step, max_step)
                    elif mode == ControlMode.CARTESIAN:
                        gains = self._step_cartesian(q_meas, snap, dt, now, max_step, tau_ff)
                        if payload is not None and self._gravity_enabled:
                            delta = payload.extra(q_meas)
                            cap = self.kin.model.effortLimit
                            tau_ff = np.clip(tau_ff+self._gravity_scale*delta,-cap,cap)
                            # Measured native friction belongs to this exact
                            # stream sample. Never reuse it for a hold, guide,
                            # an interrupted route or the rev488 path.
                            drive=getattr(stream,'drive_nm',None)
                            if (drive is not None and stream is self._cartesian_trajectory
                                and self._gravity_scale==1. and not self._stream_blocked
                                and not stream.owner.cancelled()):
                                prior=tau_ff
                                moving=np.asarray([j.dq for j in snap.arm])
                                drive=np.where(np.sign(drive)*moving<-.012,0.,drive)
                                tau_ff=np.clip(prior+drive,-cap,cap)
                                stream.applied_drive=tau_ff-prior

                    # Only on an explicit, supported idle -> joint transition:
                    # keep damping during the stiffness ramp and introduce the last
                    # 10 percent of gravity feedforward gradually, at bus rate.
                    blend = 0.0
                    if mode == ControlMode.JOINT and self._supported_elapsed < 1.0:
                        self._supported_elapsed = min(1.0, self._supported_elapsed + dt)
                        u = self._supported_elapsed
                        blend = 1.0 - u**3 * (10 - 15*u + 6*u*u)
                        tau_ff = tau_ff * (1.0 - .10*blend)
                    kp, kd = gains or (self.config.arm_kp, self.config.arm_kd)
                    arm_cmds = [
                        MotorCommand(
                            q=float(self._q_cmd[i]),
                            dq=(float(stream.last[1,i]) if stream is not None else 0.0),
                            tau=float(tau_ff[i]),
                            kp=float(kp[i]) * kp_scale,
                            kd=float(kd[i] + blend * (self.config.settle_kd[i] - kd[i])),
                            mode=1,
                            timeout=True,
                        )
                        for i in range(7)
                    ]

            if mode == ControlMode.CARTESIAN:
                self._alignment_commands = (now, arm_cmds)

            # Compute gripper command with compliance squeeze leash, torque cap, and thermal guard
            gripper_cmd: MotorCommand | None = None
            if self.config.gripper.enabled and self._gripper_detected:
                gcfg = self.config.gripper
                gfb = snap.gripper
                # Independent gripper thermal & error-code guard: releases ONLY the gripper
                # without ever cutting power to a lifted arm.
                if gfb is not None and gfb.ready:
                    if gfb.error_code != 0:
                        self._gripper_active = False
                        self._gripper_grasping = False
                        self._gripper_torque_limited = False
                        self._gripper_stall_s = 0.0
                        self._gripper_fault = f"Gripper hardware error 0x{gfb.error_code:x}"
                    elif gfb.max_temp > gcfg.max_temperature_c:
                        self._gripper_active = False
                        self._gripper_grasping = False
                        self._gripper_torque_limited = False
                        self._gripper_stall_s = 0.0
                        self._gripper_fault = f"Gripper over-temperature ({gfb.max_temp} C > {gcfg.max_temperature_c} C)"

                if (
                    self._gripper_active
                    and self._gripper_fault is None
                    and mode not in (ControlMode.FAULT, ControlMode.SETTLING)
                ):
                    g_delta = self._gripper_q_goal - self._gripper_q_cmd
                    factor = self._jaw_speed_percent / 100.0
                    g_step = gcfg.max_speed_rad_s * min(factor,1.0) * dt
                    if self._paper_jaw_travel and self._battery_close_profile and g_delta<0.:
                        command_opening=(self._gripper_q_cmd-self._gripper_wrap_offset-gcfg.closed_rad)/(
                            gcfg.open_rad-gcfg.closed_rad)
                        # Slow only the last part of the single close command.
                        g_step *= .65+.35*float(np.clip((command_opening-.17)/.06,0.,1.))
                    self._gripper_q_cmd += float(np.clip(g_delta, -g_step, g_step))

                    torque_limited = False
                    travel_torque = 0.0
                    travel_dq = 0.0
                    self._effective_gripper_force_scale = self._gripper_force_scale
                    if gfb is not None and gfb.ready:
                        remaining = self._gripper_q_goal - float(gfb.q)
                        free_travel = remaining > 0.0 or self._jaw_assist_closing
                        assist_remaining = remaining
                        if self._battery_close_profile:
                            span = gcfg.open_rad - gcfg.closed_rad
                            opening = (float(gfb.q) - self._gripper_wrap_offset - gcfg.closed_rad) / span
                            blend = float(np.clip((.215 - opening) / (.215 - .173), 0., 1.))
                            self._effective_gripper_force_scale = .25 + blend * (self._gripper_force_scale - .25)
                            free_travel = opening > .30 and remaining < 0.
                            if free_travel:
                                assist_remaining = (.30 - opening) * span
                        eff_squeeze = max(0.08, gcfg.max_squeeze_rad * self._effective_gripper_force_scale)
                        if 0.0 < factor < 1.0 and free_travel:
                            eff_squeeze *= factor
                        eff_max_tau = max(0.4, gcfg.max_torque_nm * self._effective_gripper_force_scale)
                        if self._paper_jaw_travel and remaining>0. and not self._gripper_grasping:
                            opening=(float(gfb.q)-self._gripper_wrap_offset-gcfg.closed_rad)/(gcfg.open_rad-gcfg.closed_rad)
                            if opening>=.20:
                                # Free opening receives more effort headroom.
                                # Contact approach and grasp torque use the
                                # original force profile and squeeze limit.
                                eff_max_tau=max(eff_max_tau,min(.58,gcfg.max_torque_nm*.35))
                        # Compliance squeeze leash: never let q_cmd run more than eff_squeeze
                        # past measured position, preventing stall windup and object crushing.
                        lo_leash = float(gfb.q) - eff_squeeze
                        hi_leash = float(gfb.q) + eff_squeeze
                        if self._gripper_q_cmd < lo_leash:
                            self._gripper_q_cmd = lo_leash
                            torque_limited = True
                        elif self._gripper_q_cmd > hi_leash:
                            self._gripper_q_cmd = hi_leash
                            torque_limited = True

                        # Closed-loop torque cap: gently ease back if measured torque exceeds limit.
                        if abs(float(gfb.tau)) > eff_max_tau:
                            torque_limited = True
                            err_q = self._gripper_q_cmd - float(gfb.q)
                            backoff = min(abs(err_q), 0.6 * dt)
                            if err_q < 0.0:
                                self._gripper_q_cmd += backoff
                            elif err_q > 0.0:
                                self._gripper_q_cmd -= backoff

                        if self._paper_jaw_travel:
                            opening=(float(gfb.q)-self._gripper_wrap_offset-gcfg.closed_rad)/(gcfg.open_rad-gcfg.closed_rad)
                            allow_fast=(free_travel and (remaining<0. or opening>=.20)
                                        and not self._gripper_grasping and abs(float(gfb.tau))<=eff_max_tau)
                            if allow_fast and factor>0.:
                                travel_dq,q_reference=paper_jaw_velocity(
                                    self._gripper_q_cmd,float(gfb.q),float(gfb.dq),assist_remaining,
                                    self._paper_jaw_dq,dt,factor,gcfg.kp,gcfg.kd,eff_max_tau,eff_squeeze)
                                self._gripper_q_cmd=q_reference
                            self._paper_jaw_dq=travel_dq
                        else:
                            if (factor > 1.0 and free_travel and not self._gripper_grasping
                                and g_delta * assist_remaining > 0.0 and abs(assist_remaining) > .12):
                                direction = math.copysign(1.0, assist_remaining)
                                pd = gcfg.kp * (self._gripper_q_cmd - float(gfb.q)) - gcfg.kd * float(gfb.dq)
                                headroom = eff_max_tau - max(abs(float(gfb.tau)), abs(pd)) - .025
                                taper = min(1.0, (abs(assist_remaining) - .12) / .25)
                                request = .05 * (factor-1.0)
                                velocity_reserve = gcfg.kd * (4.0 - direction * float(gfb.dq))
                                travel_torque = direction * taper * max(0.0, min(.10, headroom, request, velocity_reserve))

                        # Grasp detection: closing stalled above fully closed with active squeeze/torque.
                        logical_q = float(gfb.q) - self._gripper_wrap_offset
                        closing = self._gripper_q_goal < float(gfb.q) - 0.12
                        stalled = abs(float(gfb.dq)) < 0.08
                        has_object_gap = logical_q > gcfg.closed_rad + 0.12
                        loaded = (float(gfb.q) - self._gripper_q_cmd >= eff_squeeze * 0.7) or (
                            abs(float(gfb.tau)) >= eff_max_tau * 0.45
                        )
                        if factor > 0.0:
                            if closing and stalled and has_object_gap and loaded:
                                self._gripper_stall_s += dt
                                if self._gripper_stall_s >= 0.15:
                                    self._gripper_grasping = True
                            else:
                                self._gripper_stall_s = 0.0
                                self._gripper_grasping = False

                    self._gripper_torque_limited = torque_limited
                    gripper_cmd = MotorCommand(
                        q=float(self._gripper_q_cmd),
                        dq=travel_dq,
                        tau=travel_torque,
                        kp=float(gcfg.kp),
                        kd=float(gcfg.kd),
                        mode=1,
                        timeout=False,
                    )
                else:
                    self._gripper_grasping = False
                    self._gripper_torque_limited = False
                    self._gripper_stall_s = 0.0
                    gripper_cmd = MotorCommand(mode=0)

        # Recheck the exact snapshot used for this batch after IK computation.
        if self._test_arm and (any(c.mode for c in arm_cmds) or (gripper_cmd and gripper_cmd.mode)):
            expired=self._expired(bus,snap)
            if expired:
                with self._lock:self._latch_stop_locked(f"发送前反馈过期 {expired}",expired)
                return False
        # Perform serial I/O outside Python lock
        io_start = time.monotonic()
        if buffered is not None and buffered.status=="running":
            buffered.note_bus_send(io_start)
        if batch_ticket is None:
            bus.step(arm_cmds, gripper_cmd)
        elif bus.step(arm_cmds, gripper_cmd, ticket=batch_ticket) is False:
            # Revoked or interrupted; earlier permitted frames may have reached the OS.
            # Never repackage this batch under a replacement ticket.
            return False
        self._io_ms = 1000 * (time.monotonic() - io_start)
        if stream is not None:
            stream.acknowledge()
        self._cycle_log.record(io_start, snap, arm_cmds, mode, buffered, self._cartesian_pace, now)
        return close_after_step

    def _axis_temperature_limit(self, index: int) -> int:
        return self.config.max_temperature_c

    def _check_hardware_health(
        self, snap: BusSnapshot, q_meas: np.ndarray, mode: ControlMode
    ) -> str | None:
        for i, fb in enumerate(snap.arm):
            if fb.error_code != 0:
                return f"J{i + 1} hardware error 0x{fb.error_code:x}"
            if fb.max_temp >= self._axis_temperature_limit(i):
                return f"J{i + 1} over-temperature ({fb.max_temp} C >= {self._axis_temperature_limit(i)} C)"
            if mode not in (ControlMode.GUIDE, ControlMode.SETTLING):
                err = abs(float(self._q_cmd[i]) - float(q_meas[i]))
                if err > self.config.max_tracking_error_rad:
                    return (
                        f"J{i + 1} tracking error {math.degrees(err):.1f} deg "
                        f"exceeds limit {math.degrees(self.config.max_tracking_error_rad):.1f} deg"
                    )
        return None

    def wait_feedback(self, after: int, timeout: float) -> bool:
        """Wait for a published control snapshot; callers qualify channel freshness."""
        with self._feedback_updated:
            return self._feedback_updated.wait_for(
                lambda: self._feedback_sequence != after, timeout=timeout)

    def state_dict(self) -> dict:
        with self._lock:
            snap = self._snapshot
            fk = self._fk
            gcfg = self.config.gripper
            gripper_info = None
            if snap is not None and snap.gripper is not None:
                gfb = snap.gripper
                span = max(1e-6, gcfg.open_rad - gcfg.closed_rad)
                logical_q = gfb.q - self._gripper_wrap_offset
                logical_goal = self._gripper_q_goal - self._gripper_wrap_offset
                opening = float(np.clip((logical_q - gcfg.closed_rad) / span, 0.0, 1.0))
                goal_opening = float(np.clip((logical_goal - gcfg.closed_rad) / span, 0.0, 1.0))
                gripper_info = {
                    "enabled": gcfg.enabled,
                    "detected": self._gripper_detected,
                    "active": self._gripper_active,
                    "q_rad": round(gfb.q, 4),
                    "dq_rad_s": round(gfb.dq, 4),
                    "logical_q_rad": round(logical_q, 4),
                    "wrap_offset_rad": round(self._gripper_wrap_offset, 4),
                    "opening": round(opening, 4),
                    "goal_opening": round(goal_opening, 4),
                    "speed_percent": self._jaw_speed_percent,
                    "force_scale": round(self._gripper_force_scale, 2),
                    "effective_force_scale": round(self._effective_gripper_force_scale, 3),
                    "grasping": self._gripper_grasping,
                    "torque_limited": self._gripper_torque_limited,
                    "fault": self._gripper_fault,
                    "tau_nm": round(gfb.tau, 4),
                    "temp_c": gfb.max_temp,
                    "mode": gfb.mode,
                    "stamp_ns": gfb.stamp_ns,
                    "error_code": gfb.error_code,
                }

            settling_progress: float | None = None
            if self._mode == ControlMode.SETTLING:
                if self._settle_passive_only:
                    total_est = max(0.3, float(self.config.settle_hold_s))
                    settling_progress = round(min(1.0, self._settle_still_elapsed / total_est), 3)
                else:
                    total_est = max(
                        0.5,
                        float(self.config.settle_gravity_fade_s) + float(self.config.settle_hold_s),
                    )
                    settling_progress = round(min(1.0, self._settle_elapsed / total_est), 3)

            return {
                "name": self.name,
                "side": self.config.side,
                "enabled": self.config.enabled,
                "port": self.config.port,
                "port_exists": True if self.mock else Path(self.config.port).exists(),
                "mock": self.mock,
                "buffered_phases_v1": self.buffered_available(),
                "buffered_rate_hz": float(self.config.rate_hz),
                "console_upright_v1": self.buffered_available(),
                "loaded_budget_v2": self.buffered_available(),
                "connected": self.is_connected,
                "mode": self._mode.value,
                "cartesian_backend": self.config.cartesian_backend,
                "feedback_sequence": self._feedback_sequence,
                "settling_progress": settling_progress,
                "startup_recovery": bool(self._rt and self._rt.starting),
                "startup_aborted": bool(self._rt and self._rt.startup_aborted),
                "motion_active": bool(self._rt and self._rt.starting) or self._cartesian_trajectory is not None or self._joint_traj is not None or (self._buffer_phase is not None and self._buffer_phase.status=="running"),
                "fault": self._fault_reason,
                "stop_unconfirmed": self._stop_unconfirmed,
                "stale_channels": list(self._stale_channels),
                "driver_tracking_active": bool(self._mode==ControlMode.CARTESIAN and self.config.max_tracking_error_rad>0),
                "cartesian_trajectory_active": self._cartesian_trajectory is not None,
                "cartesian_transition_waiting": self._cartesian_trajectory is not None
                    and self._cartesian_trajectory.transition_time is not None
                    and self._cartesian_trajectory.elapsed>=self._cartesian_trajectory.transition_time
                    and not self._cartesian_trajectory.transition_ready(),
                "cartesian_pace": self._cartesian_pace,
                "axis_pacing_active": bool(self._auto_pacing and self._mode==ControlMode.CARTESIAN),
                "j2_blocked": getattr(self,"_j2_blocked",False),
                "stream_blocked": self._stream_blocked,
                "stream_ab": "B3" if self._demo else "A3",
                "velocity_events": (self._pause_count, self._abort_count),
                "velocity_limits": (self._pause_limit, self._abort_limit),
                "last_abort": self._peak_event,
                "arm_reserve_deg": 2 if self._demo else None,
                "stream_cap": float(self.config.max_joint_speed_rad_s * self._speed_scale),
                "tick_ms": round(self._tick_ms, 3),
                "bus_step_ms": round(self._io_ms, 3),
                "speed_scale": round(self._speed_scale, 3),
                "gravity_comp": self._gravity_enabled,
                "gravity_scale": round(self._gravity_scale, 3),
                "supported_start_v1": True,
                "supported_ready": self._supported_elapsed >= 1.0,
                "base_yaw_deg": round(self.kin.base_yaw_deg, 1),
                "operator_yaw_deg": round(self._operator_yaw_deg, 1),
                "camera": self.config.camera,
                "safety": {
                    "min_singular_value": round(self._min_sv, 4),
                    "near_singularity": bool(self._min_sv < 0.02),
                    "near_limits": self.kin.near_limits([fb.q for fb in snap.arm], warn_deg=2.0)
                    if snap is not None
                    else [],
                    "workspace_clamped": self._workspace_clamped,
                    "floor_clamped": self._floor_clamped,
                    "min_z_m": self.config.workspace_min_z_m,
                },
                "limits": {
                    "lower_rad": self.kin.lower_limits.tolist(),
                    "upper_rad": self.kin.upper_limits.tolist(),
                    "lower_deg": [round(math.degrees(v), 2) for v in self.kin.lower_limits],
                    "upper_deg": [round(math.degrees(v), 2) for v in self.kin.upper_limits],
                },
                "joints": [
                    {
                        "name": f"J{i + 1}",
                        "q_rad": round(fb.q, 5),
                        "q_deg": round(math.degrees(fb.q), 2),
                        "dq_rad_s": round(fb.dq, 4),
                        "tau_nm": round(fb.tau, 3),
                        "tracking_error_deg": math.degrees(float(self._q_cmd[i])-float(fb.q)),
                        "q_cmd_deg": round(math.degrees(float(self._q_cmd[i])), 2),
                        "mode": fb.mode,
                        "stamp_ns": fb.stamp_ns,
                        "temp_c": fb.max_temp,
                        "temp_driver_c": fb.temp_driver, "temp_winding_c": fb.temp_winding,
                        "thermal_limit_c": self._axis_temperature_limit(i),
                        "voltage_v": round(fb.voltage, 1),
                        "error_code": fb.error_code,
                    }
                    for i, fb in enumerate(snap.arm)
                ]
                if snap is not None
                else [],
                "tcp": {
                    "xyz_m": [round(float(v), 5) for v in fk.position],
                    "rpy_rad": [round(float(v), 5) for v in fk.rpy],
                    "rpy_deg": [round(math.degrees(float(v)), 2) for v in fk.rpy],
                    "target_xyz_m": [round(float(v), 5) for v in self._cart_pos],
                    "target_rpy_deg": [
                        round(math.degrees(float(v)), 2)
                        for v in pin.rpy.matrixToRpy(self._cart_rot)
                    ],
                    "links": fk.link_positions,
                    "link_poses": fk.link_poses,
                }
                if fk is not None
                else {
                    "xyz_m": [round(float(v), 5) for v in self._default_fk.position],
                    "rpy_rad": [round(float(v), 5) for v in self._default_fk.rpy],
                    "rpy_deg": [round(math.degrees(float(v)), 2) for v in self._default_fk.rpy],
                    "target_xyz_m": None,
                    "target_rpy_deg": None,
                    "links": self._default_fk.link_positions,
                    "link_poses": self._default_fk.link_poses,
                },
                "gripper": gripper_info,
            }


def pace_j2(previous,proposed,measured,*,cycle_step=0.):
    from .protection import limits as user_limits
    # Do not advance faster than the shoulder follows. Preserve the 7D
    # direction and allow a step that closes an existing gap immediately.
    step=proposed-previous
    lead=math.degrees(previous[1]-measured[1])
    delta=math.degrees(step[1])
    # Only clip a step that would cross the configured tracking bound.
    limit=user_limits["j2"]
    # Leave room for one controller cycle, smoothly bounded for tiny operator limits.
    cycle=abs(math.degrees(cycle_step))
    limit=limit*limit/(limit+cycle) if cycle else limit
    if abs(lead+delta)<=limit or abs(lead+delta)<=abs(lead):return proposed
    boundary=math.copysign(limit,lead+delta)
    scale=max(0.,min(1.,(boundary-lead)/delta))
    return previous+scale*step

def paper_jaw_velocity(command, measured, velocity, remaining, previous_dq, dt,
                       factor, kp, kd, torque_cap, squeeze):
    """Bound free-motion velocity and its estimated PD effort independently of grip torque."""
    from .protection import PAPER_JAW_FREE_SPEED_RAD_S

    if factor<=0. or kp<=0. or kd<=0. or abs(remaining)<=.045 or abs(velocity)>4.2:
        return 0.,command
    direction=math.copysign(1.,remaining)
    target=direction*min(PAPER_JAW_FREE_SPEED_RAD_S*min(factor,1.),
                         math.sqrt(2.*15.*max(0.,abs(remaining)-.045)))
    prev=previous_dq if previous_dq*direction>=0. else 0.
    dq=float(np.clip(target,prev-15.*dt,prev+15.*dt))
    # The speed term may consume torque headroom, never raise the torque cap
    # or widen the positional leash. Preserve close/hold tuning below .30.
    limit=max(0.,torque_cap-.025)
    speed_effort=kd*(dq-velocity)
    low=max(measured-squeeze,measured+(-limit-speed_effort)/kp)
    high=min(measured+squeeze,measured+(limit-speed_effort)/kp)
    if low>high:
        return 0.,command
    return dq,float(np.clip(command,low,high))
