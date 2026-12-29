"""Native pybind11 bus backed by Unitree's official libmotor_controller.so."""

from __future__ import annotations

import os
if os.name!="nt":
    import fcntl
else:
    fcntl=None
from collections.abc import Sequence
from pathlib import Path

from ..config import ArmConfig
from .base import BusSnapshot, MotorCommand, MotorFeedback


def _other_openers(path):
    """Return other processes with an open descriptor for this path."""
    import subprocess
    try:
        result=subprocess.run(["/usr/sbin/lsof","-nP","-Fp",str(path)],capture_output=True,text=True,timeout=2)
        return tuple(dict.fromkeys(
            line[1:] for line in result.stdout.splitlines()
            if line.startswith("p") and line[1:].isdigit() and int(line[1:]) != os.getpid()
        ))
    except (OSError,subprocess.TimeoutExpired):pass
    return ()


def lock_owner(path):
    """Diagnostic only. An existing file by itself is never proof of ownership."""
    owners = _other_openers(path)
    if owners:
        return " · 占用进程 PID "+", ".join(owners)+"，请在原工作台断开后重试。"
    return " · 请先在原工作台断开，未抢占串口。"


def is_native_available() -> bool:
    if fcntl is None or os.getenv("R1_SIM_ONLY")=="1":return False
    try:
        from .. import _native  # noqa: F401
    except ImportError:
        return False
    return True


def _import_native():
    if fcntl is None or os.getenv("R1_SIM_ONLY")=="1":
        raise RuntimeError("本运行模式没有可操作的驱动")
    try:
        from .. import _native
    except ImportError as exc:
        raise RuntimeError(
            "Native extension 'r1_control._native' is not built. "
            "On ThinkPad (Linux), run: ./scripts/build_native.sh"
        ) from exc
    return _native


def _to_feedback(st) -> MotorFeedback:
    return MotorFeedback(
        motor_id=int(st.motor_id),
        q=float(st.q),
        dq=float(st.dq),
        tau=float(st.tau),
        mode=int(st.mode),
        timeout=int(st.timeout),
        temp_driver=int(st.temp_driver),
        temp_winding=int(st.temp_winding),
        voltage=float(st.voltage),
        error_code=int(st.error_code),
        warning_code=int(st.warning_code),
        ready=bool(st.ready),
        stamp_ns=int(st.stamp_ns),
    )


class NativeBus:
    """Thread-safe wrapper around r1_control._native.NativeArmBus with port flock."""

    def __init__(self, config: ArmConfig) -> None:
        self.config = config
        self._native = _import_native()
        self._bus = self._native.NativeArmBus()
        self._bus.configure_gripper(
            enabled=config.gripper.enabled,
            motor_id=config.gripper.motor_id,
            gear_ratio=config.gripper.gear_ratio,
        )
        self._lock_file = None

    def open(self) -> bool:
        port_path = Path(self.config.port)
        if not port_path.exists():
            raise FileNotFoundError(f"Serial port not found for {self.config.name}: {port_path}")
        resolved = str(port_path.resolve())
        calib_path = Path(self.config.calibration)
        if not calib_path.exists():
            raise FileNotFoundError(f"Calibration file not found: {calib_path}")

        lock_path = Path(f"/tmp/r1-control-{self.config.name}.lock")
        lock_file = lock_path.open("a+")
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            lock_file.close()
            raise RuntimeError(
                f"{self.config.name} 串口正在使用"+lock_owner(lock_path)
            ) from exc

        try:
            ok = self._bus.open(resolved, str(calib_path), int(self.config.baudrate))
            if not ok:
                owners = _other_openers(resolved)
                if owners:
                    pids = ", ".join(owners)
                    raise RuntimeError(
                        f"串口 {resolved} 已被其他程序打开（PID {pids}）。"
                        "请在原控制器中断开机械臂，再重试。"
                    )
                lock_file.close()
                return False
        except BaseException:
            lock_file.close()
            raise

        self._lock_file = lock_file
        return True

    def close(self) -> None:
        try:
            if self._bus.is_open():
                self._bus.close()
        finally:
            if self._lock_file is not None:
                try:
                    fcntl.flock(self._lock_file, fcntl.LOCK_UN)
                finally:
                    self._lock_file.close()
                    self._lock_file = None

    def is_open(self) -> bool:
        return bool(self._bus.is_open())

    def active_tx_inhibited(self) -> bool:
        inhibited = getattr(self._bus, "active_tx_inhibited", None)
        return bool(inhibited is not None and inhibited())

    def capture_batch_ticket(self):
        capture = getattr(self._bus, "capture_tx_ticket", None)
        return capture() if capture is not None else None

    def request_stop(self) -> None:
        request = getattr(self._bus, "request_stop", None)
        if request is not None:
            request()

    def step(
        self,
        arm_cmds: Sequence[MotorCommand],
        gripper_cmd: MotorCommand | None = None,
        *, ticket=None,
    ) -> bool:
        if len(arm_cmds) != 7:
            raise ValueError("Expected 7 arm motor commands")
        native_arm = [
            self._native.MotorCmd(c.q, c.dq, c.tau, c.kp, c.kd, c.mode, c.timeout) for c in arm_cmds
        ]
        native_grip = (
            self._native.MotorCmd(
                gripper_cmd.q,
                gripper_cmd.dq,
                gripper_cmd.tau,
                gripper_cmd.kp,
                gripper_cmd.kd,
                gripper_cmd.mode,
                gripper_cmd.timeout,
            )
            if (self.config.gripper.enabled and gripper_cmd is not None)
            else None
        )
        if ticket is None:
            return self._bus.step(native_arm, native_grip) is not False
        return self._bus.step(native_arm, native_grip, ticket) is not False

    def stop_all(self) -> None:
        if self._bus.is_open():
            self._bus.stop_all()

    def clear_faults(self) -> None:
        if self._bus.is_open():
            self._bus.clear_faults(self.config.gripper.enabled)

    def feedback_clock_ns(self) -> int:
        clock = getattr(self._native, "feedback_clock_ns", None)
        if clock is None:
            raise RuntimeError("Native feedback clock unavailable; rebuild the native extension")
        return int(clock())

    def snapshot(self) -> BusSnapshot:
        arm_fb = tuple(_to_feedback(st) for st in self._bus.arm_states())
        grip_fb = _to_feedback(self._bus.gripper_state()) if self.config.gripper.enabled else None
        return BusSnapshot(
            arm=arm_fb,
            gripper=grip_fb,
            all_arm_ready=bool(self._bus.all_arm_ready()),
            gripper_ready=bool(self._bus.gripper_ready()) if self.config.gripper.enabled else False,
        )
