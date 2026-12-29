"""A1M field readiness. No acquisition, no actuator writes and no simulation fallback."""

from pathlib import Path
import os
import time
from .bus import NativeBus, is_native_available
from .control_lease import CONTROL_LOCK
from .operator_native import MAX_AGE_NS


def port_present(path):
    return Path(path).is_char_device()


def camera_check(host):
    cam = host.cam
    if cam is None:
        return "相机未启动"
    if not host.rig.legacy:
        return "当前相机组合未验收安装外参，仅支持预览与移动标板标定"
    if host.usb.calibrating:
        return "相机正在标定，等待恢复工作画面"
    shot = host.usb.latest
    if shot is None or shot.cam is not cam:
        return "等待本次连接的双摄画面"
    scene, wrist = shot.scene, shot.wrist
    if scene is None or not 0 <= scene.age < 0.22 or scene.generation != cam.epoch:
        return "等待 ASTRA S 新帧，请核对全局相机"
    if wrist is None or not 0 <= wrist.age < 0.38:
        return "等待 HJ 新帧，请核对腕部相机和相机权限"
    if scene.image.shape != (480, 640, 3) or wrist.image.shape != (1080, 1920, 3):
        return "画幅与 A1 双摄标定不匹配"
    if not getattr(wrist, "wrist_pts", False):
        return "腕部缺少曝光时间戳，请核对随包相机助手"
    return ""


def feedback_check(state, clock):
    if not state or not state.get("connected"):
        return "等待本次连接反馈"
    if state.get("mock") is not False:
        return "模拟反馈不能启动实机任务"
    if state.get("fault") or state.get("stop_unconfirmed") or state.get("stream_blocked"):
        return "驱动异常或停稳状态未确认"
    joints = state.get("joints") or ()
    grip = state.get("gripper") or {}
    if len(joints) != 7 or state.get("stale_channels"):
        return "七轴反馈缺失或过期"
    if not grip.get("detected") or grip.get("fault") or grip.get("error_code"):
        return "夹爪反馈缺失或故障"
    for ch in (*joints, grip):
        stamp = ch.get("stamp_ns")
        if not stamp or not 0 <= clock - stamp <= MAX_AGE_NS or ch.get("error_code"):
            return "等待有效的七轴及夹爪反馈"
    if state.get("mode") != "cartesian" or any(j.get("mode") != 1 for j in joints):
        return "等待使能并进入笛卡尔保持"
    if state.get("motion_active"):
        return "等待前一段运动结束"
    if grip.get("speed_percent", 0) <= 0:
        return "夹爪速度为零"
    return ""


def report(host, cfg, state=None, clock=None):
    native = is_native_available()
    present = port_present(cfg.port)
    camera = camera_check(host)
    session = getattr(host, "control_session", None) if host.arm is not None else None
    if not native:
        reason = "当前模式禁止实机或原生驱动不可用"
    elif not present:
        reason = "未发现指定串口 " + str(cfg.port)
    elif not CONTROL_LOCK.is_file():
        reason = "缺少原机控制锁文件"
    elif not session:
        reason = "待连接机械臂"
    elif host.block or host.hold_review:
        reason = "请核查停稳与保持状态"
    elif not host.calibration_ok:
        reason = "控制参数未核对"
    elif not host.rig.legacy:
        reason = camera
    else:
        reason = feedback_check(state, clock) or camera
        if not reason and host.kind != "manual":
            reason = "等待手动保持"
    limits = host.modules.settings.motion
    return dict(
        native=native,
        present=present,
        port=str(cfg.port),
        freshPair=not camera,
        cameraReason=camera,
        reason=reason,
        build="A1M",
        feedLimit=min(session.feed_limit, limits.feed_limit) if session else None,
        insertLimit=min(session.insert_limit, limits.insert_limit) if session else None,
    )


def admit(host, cfg, command):
    """Recheck independently of the 5 Hz status view, before constructing a job."""
    if (
        os.getenv("R1_SIM_ONLY") == "1"
        or host.sim
        or host.arm.mock
        or not isinstance(host.arm._bus, NativeBus)
    ):
        raise RuntimeError("仅允许当前实机原生总线执行 USB-C 任务")
    if command.get("fieldConfirmed") is not True:
        raise RuntimeError("尚未确认本次实机任务")
    if host.cancel.is_set():
        raise InterruptedError("现场已取消")
    host.op.usable()
    state, _ = host.op.feedback(grip=True)
    check = report(host, cfg, state, host.arm._bus.feedback_clock_ns())
    if check["reason"]:
        raise RuntimeError(check["reason"])
    if state["port"] != str(cfg.port) or host.selected_controller != host.control_session.name:
        raise RuntimeError("串口或控制器与本次连接不一致")
    if host.pending_ai or host.ai:
        raise RuntimeError("控制权已变化，请核对当前会话")
    return dict(check, checked_ns=time.monotonic_ns(), sequence=state["feedback_sequence"])


def paired_start(host, trace, *, timeout=2.5):
    """Require a new measured exposure bracketed by real joint samples, at rest."""
    started = time.monotonic_ns()
    deadline = started + int(timeout * 1e9)
    while time.monotonic_ns() < deadline:
        if host.cancel.is_set() or host.stop.is_set():
            raise InterruptedError("启动核对已取消，未开始 USB-C 动作")
        if trace.error:
            raise RuntimeError("力矩采集失败，未开始 USB-C 动作 · " + str(trace.error))
        shot = host.usb.latest
        if (
            shot
            and shot.cam is host.cam
            and shot.wrist is not None
            and started < shot.wrist.ns <= time.monotonic_ns()
            and not camera_check(host)
        ):
            angles = trace.pose_at(shot.wrist.ns)
            if angles is not None and len(angles) == 7:
                if host.usb.latest is not shot:
                    continue
                return dict(
                    scene_ns=shot.scene.ns,
                    wrist_ns=shot.wrist.ns,
                    joint_degrees=list(map(float, angles)),
                )
        host.cancel.wait(0.01)
    raise RuntimeError("未取得与七轴反馈配对的腕部新帧，未开始 USB-C 动作。请核对双摄与反馈时钟。")
