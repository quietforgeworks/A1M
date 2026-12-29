"""A1 control flow and exception priority. Only the active job owns the lease."""

from collections import deque
from enum import Enum, auto
import math
from .. import free_entry, continuation
from ..contracts import Replan, Unreachable
from ..port_frame import axes
from ..insertion_guard import (
    Blocked,
    EntryRecheck,
    retry_after_contact as guarded_retry,
    retreat_visible as entry_frames_for_lift,
)
from ..seating import SeatHistory
from ..cartesian_guidance import controller


class Stage(Enum):
    FINISH = auto()
    EXTRACT = auto()
    LOCATE = auto()
    REFINE = auto()


class FlowStalled(RuntimeError):
    """No new geometric progress. End this job without retrying or releasing."""


class ProgressWatch:
    """A task-wide monotonic budget. Replans, frames and phase names earn no credit."""
    seconds = 90.0

    def __init__(self, now):
        self.since = now
        self.best = math.inf
        self.milestones = set()
        self.last = "启动"
        self.waits = 0

    def mark(self, name, now):
        if name not in self.milestones:
            self.since = now
            self.last = name
            self.milestones.add(name)

    def alignment(self, along, across, gap, now):
        # Use a running best, not the last frame. Oscillation cannot buy time.
        error = math.hypot(along, across, gap)
        if math.isfinite(error) and error < self.best - .1:
            self.since = now
            self.best = error
            self.last = "相对位置改善"

    def check(self, job):
        now = job.clock.monotonic()
        for name, reached in (("首次定位", job.target is not None),
                              ("首次接触", job.engaged or job.contact_sent),
                              ("首次就位复核", job.finishing),
                              ("松爪回执", job.opened)):
            if reached:
                self.mark(name, now)
        if now - self.since < self.seconds:
            return
        job.arm.poll()
        job.log("flow_stalled",stage=stage(job).name,elapsed_s=now-self.since,
                progress=self.last,observations_waited=self.waits,opened=job.opened,
                contact=job.contact_sent or job.engaged)
        raise FlowStalled(f"本轮已停止，连续 {self.seconds:g} 秒没有进一步进展。"
                          f"最近进展为{self.last}，请核对目标、姿态和反馈。")


def stage(job):
    if job.finishing:
        return Stage.FINISH
    if job.engaged and job.occupied:
        return Stage.EXTRACT
    return Stage.LOCATE if job.target is None else Stage.REFINE


def retry_after_contact(job, reason, *, precontact=False):
    if getattr(job, "single_stroke", False):
        if not (precontact and not job.precontact_retries):
            raise TerminalReview(f"本轮已停，保持夹持。{reason}")
        if controller(job).deadline is None:
            controller(job).deadline = job.clock.monotonic() + 12.0
    job.partial_stop = (
        job.baseline
        if not precontact
        and str(reason) == "受力但轴向无进展"
        and getattr(job, "axial_latched", False)
        else None
    )
    while True:
        try:
            return guarded_retry(job, reason, precontact=precontact)
        except continuation.AwaitObservation as exc:
            if not precontact:
                if not continuation.pause_for_view(job, exc):
                    raise
                return
            from ..insertion_guard import _untouched

            if not (
                getattr(job, "attended_recheck", False)
                and _untouched(job)
                and not job.crossed_rim
                and not job.axial_latched
                and not job.finishing
                and job.effort
                and not job.effort.error
            ):
                raise
            job.arm.poll()
            if getattr(job, "flow_watch", None) is not None:
                job.flow_watch.check(job)
            job.check_held(job.arm.read())
            job.tr.prediction = None
            job.status("退离前重测", str(exc), 0.77)
            job.d.cancel.wait(0.12)
            job.arm.poll()


class TerminalReview(RuntimeError):
    pass


class Changed(Replan):
    pass


class GripChanged(Blocked):
    pass


def run(job, options):
    time = job.clock
    job.tr.occupied = job.occupied
    job.arm.watch = job.watch
    try:
        with job.io.lease():
            job.status("读取夹持状态", "正在定位充电器本体", 0.06)
            job.arm.poll()
            if not job.occupied:
                from ..departure import wrist_window

                initial, _ = job.arm.op.feedback(grip=True)
                with job.d.arm._lock:
                    job.arm.wrist_anchor = wrist_window(initial, job.d.arm, job.cfg)
                state = job.arm.read()
                from ..removal import loaded

                if getattr(job, "confirm_grip", False) and not loaded(state["gripper"]):
                    from ..pickup_start import secure

                    secure(job, state)
                job.check_held(job.arm.read() if getattr(job, "confirm_grip", False) else state)
            grip = job.d.arm.set_gripper_force(job.force_scale)["gripper"]
            job.log(
                "usb_grip_force",
                requested_pct=job.force_percent,
                scale=grip.get("force_scale"),
                opening=grip.get("opening"),
            )
            job.flow_watch = ProgressWatch(time.monotonic())
            job.prepare()
            job.flow_watch.mark("准备完成", time.monotonic())
            while True:
                job.arm.poll()
                job.check_approach_time()
                try:
                    current = stage(job)
                    if current is Stage.FINISH:
                        if job.finish():
                            return
                        continue
                    if not job.occupied:
                        job.check_held(job.arm.read())
                    if current is Stage.EXTRACT:
                        if job.advance():
                            return
                        continue
                    if current is Stage.LOCATE:
                        job.locate()
                        continue
                    if not job.refine():
                        continue
                    if job.advance():
                        return
                    job.fails = 0
                except GripChanged as exc:
                    if job.single_stroke:
                        raise TerminalReview(f"夹持状态变化，本轮已停。{exc}") from exc
                    if free_entry.outside_interruption(job, exc):
                        continue
                    # Cartesian.go has already revoked a live path. Keep the
                    # current grip and observe the same axis before deciding.
                    if job.finishing:
                        raise
                    job.motion_frames.clear()
                    job.seats.samples.clear()
                    job.entry_stamp = job.approach_sample = None
                    controller(job).reset()
                    job.log(
                        "grip_recheck", reason=str(exc), contact=job.engaged or job.contact_sent
                    )
                    if job.engaged or job.contact_sent:
                        job.completion_held = True
                        job.report_effort()
                        job.stroke_ended()
                    else:
                        job.contact_start = None
                        job.frozen_slip = None
                    job.status("复测夹持", "线头相对夹爪发生位移，重新核对伸出量和孔轴", 0.72)
                except EntryRecheck as exc:
                    job.motion.interrupted(job, exc)
                except Blocked as exc:
                    if job.finishing:
                        raise RuntimeError(
                            "已进入松爪抬手阶段，保持当前位置 · " + str(exc)
                        ) from exc
                    if free_entry.observe_interrupted_approach(job, exc, time.monotonic_ns()):
                        continue
                    if (
                        job.single_stroke
                        and job.after_stroke_ns is not None
                        and str(exc) in ("受力但轴向无进展", "持续高阻力")
                    ):
                        job.seat_review_only = str(exc) == "持续高阻力"
                        job.report_effort()
                        job.status("核对已达深度", "沿当前孔轴保持，核对本次行程是否已经就位", 0.91)
                        continue
                    retry_after_contact(job, exc)
                except Changed as e:
                    job.motion_frames.clear()
                    job.cfg.pop("_live_face", None)
                    if not job.occupied and (
                        job.finishing or job.engaged or job.contact_sent or job.hold_for_contact
                    ):
                        if job.single_stroke and not job.finishing:
                            raise TerminalReview(f"插口发生位移，本轮已停。{e}") from e
                        if continuation.pause_for_view(job, e):
                            continue
                        raise RuntimeError("接触阶段目标移位，保持当前位置 · " + str(e)) from e
                    if job.wait_near_rim():
                        job.seats = SeatHistory()
                        job.entry_stamp = job.approach_sample = None
                        job.tr.prediction = None
                        job.misses = 1
                        job.status("近场目标变化", "保持孔轴，重新观测后再决定是否可退离", 0.74)
                        continue
                    job.axis_no_motion = 0
                    job._freed_view = False
                    job.progress.clear()
                    job.misses = 0
                    job.approach_sample = job.approach_since = job.entry_stamp = None
                    job.center_history = None
                    job.center_attempts = 0
                    job.status("目标发生变化", str(e), 0.3)
                    job.anchor = None
                    job.shift = 0
                    job.stable_scene = None
                    job.observing = False
                    job.search = 0
                    job.global_hits = 0
                    job.global_lock = None
                    job.vision_lost = None
                    controller(job).reset()
                    if not job.engaged and not job.contact_sent:
                        job.seats = SeatHistory()
                        job.contact_goal = None
                        job.contact_sent = False
                        job.stroke_stage = 0
                        job.contact_start = None
                        job.pending_view = job.near
                        job.target = None
                        job.tr.prediction = None
                        job.fit.clear()
                        job.reset_models()
                        job.near = False
                    job.d.cancel.wait(0.035 if not job.near else 0.25)
                except Replan as e:
                    if options.stop_on_replan:
                        raise TerminalReview(f"已按流程设置停止重规划，保持当前状态。{e}") from e
                    job.motion_frames.clear()
                    if getattr(e, "repeat_alignment", False) is True:
                        job.approach_sample = job.entry_stamp = None
                        job.tr.prediction = None
                        job.flow_watch.waits += 1
                        job.status("对准未进展", str(e), .68)
                        job.d.cancel.wait(max(.25, options.replan_wait_ms / 1000))
                        continue
                    exhausted = getattr(e, "exhausted", False) is True
                    if exhausted:
                        job.flow_watch.waits += 1
                        job.log("view_exhausted", reason=str(e), search=getattr(job, "search", 0))
                    if (
                        job.cfg.get("_servo_entry")
                        and job.free_observation()
                        and getattr(e, "dispatched", None) is False
                        and isinstance(e, Unreachable)
                        and job.pose()[1][2] > job.cfg["face_z_mm"] + 30.0
                    ):
                        job.view_misses = getattr(job, "view_misses", 0) + 1
                        job.log("view_rejected", reason=str(e), consecutive=job.view_misses)
                        if job.view_misses >= 2:
                            job._view_pixel = None
                            job._redirect_view = True
                            job._direct_scene = deque(maxlen=3)
                        if exhausted:
                            job.status("等待新的取景信息", "已跳过重复姿态，不再向同一位置发动作", 0.30)
                        else:
                            job.status("重新定位高位视角", "当前视角不可达，复核新的全局位置", 0.30)
                        job.target = job.anchor = job.global_lock = job.tr.prediction = None
                        job.fit.clear()
                        job.seats = SeatHistory()
                        # Keep the search cursor and rejected pre-insertion view.
                        # A confirmed target change already resets them elsewhere.
                        job.search = max(getattr(job, "search", 0), job.view_misses)
                        job.near = False
                        job.d.cancel.wait(max(.25 if exhausted else 0., options.view_wait_ms / 1000))
                        continue
                    job.fails += 1
                    job.log(
                        "replan_state",
                        reason=str(e),
                        dispatched=getattr(e, "dispatched", None),
                        count=job.fails,
                        engaged=job.engaged,
                        finishing=job.finishing,
                    )
                    if job.finishing and not job.opened:
                        raise RuntimeError("未确认松爪，请现场核对") from e
                    if continuation.recover_lift_planning(job, e):
                        continue
                    if job.fails >= 3:
                        if job.finishing:
                            raise RuntimeError("已松爪，抬手路径未确认 · " + str(e)) from e
                        if not job.occupied and job.target is not None:
                            if job.engaged or job.contact_sent or job.hold_for_contact:
                                if continuation.pause_for_view(job, e):
                                    continue
                                raise RuntimeError("保持夹持，未确认可安全重规划 · " + str(e)) from e
                            job.motion.reset()
                            job.approach_sample = job.entry_stamp = None
                            job.tr.prediction = None
                            job.fit.clear()
                            if job.near:
                                if job.edge_mode and entry_frames_for_lift(
                                    job.seats.samples, time.monotonic_ns()
                                ):
                                    job.contact_start = (job.pose()[1], axes(job.target)[:, 2])
                                    retry_after_contact(job, "对中规划连续未进展", precontact=True)
                                    continue
                                job.misses = 1
                            else:
                                job.target = None
                                job.anchor = None
                                job.observing = False
                                job.global_hits = 0
                            job.fails = 0
                    job.status(
                        "腕部重新观察" if job.target is None else "当前位置重新规划", str(e), 0.38
                    )
                    job.d.cancel.wait(options.replan_wait_ms / 1000)
    finally:
        job.tr.prediction = None
        job.tr.occupied = False
        if hasattr(job.tr, "section_preview"):
            job.tr.section_preview = None
        if hasattr(job.tr, "symmetry_preview"):
            job.tr.symmetry_preview = None
        if hasattr(job.tr, "world_sample"):
            job.tr.world_sample = None
        if getattr(job, "_exposure_audit", None):
            job.log("wrist_timing", **job._exposure_audit)
