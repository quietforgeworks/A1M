"""Attended marker cycle on the original native pose controller."""
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
import json
import time

import cv2 as cv
import numpy as np

from .camera_calibration import load
from .cartesian_pacing import CannotRoute
from .marker_forecast import forecast_marker_leg
from .marker_clearance import batch_poses, certify_clearance
from .marker_task import MarkerCycle, Step, marker_grip_fraction, plan, positive, supported_rod
from .marker_vision import locate, marker_ends, marker_from_global, near_foreground_overlap, shaft_band_pixels, shaft_in_jaw_opening, visible_pen_tip_pixel, wrist_circle_pixel
from .operator_native import ArrivalTimeout, jaw_clock_rate, settling_receipt


class VisualRetry(ValueError):
    """A live view can be reacquired without treating the arm as faulted."""


class PickViewTooClose(VisualRetry):
    """A large foreground silhouette obscures the visible grasping band."""


class PayloadFloorBlocked(RuntimeError):
    """The proposed carried-rod path crosses the original floor margin."""


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def requested_peak(feed, peak, *, contact):
    """Apply the existing R5.18 pace mapping to a single marker move."""
    nominal = .207 if contact else .36
    return min(peak, nominal*feed/2. if feed<=2 else nominal+(peak-nominal)*(feed-2.)/3.)


def live_profile(path, *, require_contact=True):
    path = Path(path).resolve()
    profile = json.loads(path.read_text())
    profile["_profile_dir"] = str(path.parent)
    require(profile.get("mode") == "R1_MARKER_LIVE" and "global_frame" not in profile,
            "请使用已测量的真机场景配置")
    station = profile["station"]
    needed = ("marker_axis_z_mm", "pickup_grip_rpy_deg", "transfer_grip_z_mm",
              "approach_mm", "withdraw_mm")
    if not require_contact:
        return profile
    require(all(profile.get(key) is not None for key in needed)
            and all(profile[key].get("paper_z_mm") is not None for key in ("left", "right"))
            and all(station.get(key) is not None for key in ("diameter_mm", "holding_min",
                "holding_max", "open_fraction", "close_fraction", "obstacles_mm")),
            "真机配置尚缺笔轴高、纸面高、抓取姿态、夹爪开度或障碍实测值")
    for field in ("diameter_mm", "open_fraction", "close_fraction", "holding_min",
                  "holding_max", "jaw_force", "max_dot_xy_error_mm"):
        positive(station[field], field)
    require(.08 <= station["close_fraction"] < station["holding_min"] < station["holding_max"]
            < station["open_fraction"] <= .90, "实测开度范围无效")
    require(.25 <= station["jaw_force"] <= .3 and station["diameter_mm"] <= 30,
            "夹持参数超出首轮上机范围")
    require(station["max_dot_xy_error_mm"] <= 5, "点纸双摄修正上限过大")
    boxes = np.asarray(station["obstacles_mm"], dtype=float).reshape(-1, 6)
    require(np.isfinite(boxes).all() and np.all(boxes[:, ::2] < boxes[:, 1::2]),
            "现场障碍包围盒无效")
    return profile


def upright_payload_points(center, rotation, length_mm):
    """Model the ends relative to the closed jaws at the measured pose."""
    return tuple(np.asarray(rotation).T @ [0.,0.,height-float(center[2])]
                 for height in (0., float(length_mm)))


def supported_payload_points(center, rotation, shaft, length_mm, radius_mm, support_z_mm):
    """Anchor the lowest rim of a closed, supported rod to its support plane."""
    unit = np.asarray(shaft,dtype=float)
    unit = unit / np.linalg.norm(unit)
    # The cylinder's end face tilts together with its axis. Its lowest rim
    # lies below the center by radius times the horizontal component of the axis.
    axial_end_z = support_z_mm + radius_mm*np.hypot(unit[0],unit[1])
    travel = unit*length_mm
    if travel[2] > 1e-6:
        fraction = np.clip((center[2]-axial_end_z)/travel[2],0.,1.)
    else:
        # An exactly horizontal axis cannot be shifted vertically by changing
        # the point of grasp. Leave its measured height to the floor sweep.
        fraction = .5
    return rotation.T@(-travel*fraction),rotation.T@(travel*(1.-fraction))


def transverse_jaws(rotation, shaft):
    """Keep the approach direction while opening across the visible shaft."""
    from scipy.spatial.transform import Rotation
    axis = shaft/np.linalg.norm(shaft)
    old = rotation[:,1]
    across = old-axis*np.dot(old,axis)
    if np.linalg.norm(across)<1e-6:
        raise CannotRoute("此腕姿的夹指开合方向与笔杆过于接近")
    across /= np.linalg.norm(across)
    cross = np.cross(old,across)
    angle = np.arctan2(np.linalg.norm(cross),np.dot(old,across))
    if angle<1e-8:
        return rotation
    return Rotation.from_rotvec(cross/np.linalg.norm(cross)*angle).as_matrix()@rotation


@dataclass(frozen=True)
class PickupView:
    state: dict
    offset: np.ndarray | None
    in_opening: bool


class GripClosure:
    """Require a stable measured jaw opening rather than a transient load flag."""

    def __init__(self):
        self.samples=deque()
        self.last_stamp=-1

    def observe(self, gripper, loaded):
        stamp=gripper["stamp_ns"]
        if stamp<=self.last_stamp:
            return False
        self.last_stamp=stamp
        if not loaded:
            self.samples.clear()
            return False
        self.samples.append((stamp,gripper["opening"]))
        span=350_000_000
        while len(self.samples)>1 and stamp-self.samples[1][0]>=span:
            self.samples.popleft()
        opening=[p for _,p in self.samples]
        return stamp-self.samples[0][0]>=span and max(opening)-min(opening)<=.006


class DescentStillness:
    """Confirm stationary commands and measured joints over fresh feedback."""

    def __init__(self, seconds=.60):
        self.seconds = seconds
        self.last = None
        self.since = None
        self.q = None
        self.command = None

    def observe(self, state, now):
        joints = state["joints"]
        stamps = tuple(j["stamp_ns"] for j in joints)
        moving = state.get("motion_active", False) or any(
            j.get("mode", 1) != 1 or abs(j["dq_rad_s"]) > .04 for j in joints
        )
        if moving:
            self.since = None
        if self.last is not None and not all(a > b for a, b in zip(stamps, self.last, strict=True)):
            return False
        self.last = stamps
        if moving:
            return False
        measured = np.array([j["q_deg"] for j in joints])
        commanded = np.array([j["q_cmd_deg"] for j in joints])
        if (self.since is None or np.max(abs(measured-self.q))>.075
                or np.max(abs(commanded-self.command))>.04):
            self.since,self.q,self.command=now,measured,commanded
            return False
        return now-self.since >= self.seconds


class LiveMarker:
    def __init__(self, operator, cameras, cancel, report, journal, profile, feed, wrist_preview=lambda _:None, marker_visibility=lambda _:None):
        self.op, self.cam, self.cancel = operator, cameras, cancel
        self.feed = float(feed)
        require(np.isfinite(self.feed) and 0 < self.feed <= 5, "速度需大于 0%，最高 500%")
        self.report, self.log = report, journal
        self.scene, self.station = profile, profile["station"]
        self.epoch = cameras.epoch
        self.cal = load()
        self.wrist_preview = wrist_preview
        self.marker_visibility = marker_visibility
        self.loaded = False
        self.payload_on_support = False
        self.started = False
        self.writes = 0
        self.dotted = 0
        self.rod = None
        self.held_rotation = None
        self.pickup_fraction = 1.
        self.pickup_opening = self.station["open_fraction"]
        self.skipped_dot = False
        self.last_ns = -1
        self.kin = operator.planner
        from clearance import ENV, obb
        self.env = {k: ENV[k] for k in ("desk", "left")}
        for index, bounds in enumerate(self.station["obstacles_mm"]):
            self.env[f"obstacle_{index}"] = obb(*bounds)
        self.radius = self.station["diameter_mm"] / 2

    def poll(self):
        require(not self.cancel.is_set(), "现场已取消")
        require(self.epoch == self.cam.epoch, "相机会话发生变化")

    def state(self):
        self.poll()
        state, _ = self.op.feedback(grip=True)
        require(state["mode"] == "cartesian" and not state["fault"] and
                not state["stale_channels"] and not state["stop_unconfirmed"] and
                not state["stream_blocked"], "真机反馈无效")
        return state

    def frames(self):
        start = time.monotonic_ns()
        deadline = start + 3_000_000_000
        still = DescentStillness(seconds=.12)
        first_still = None
        settled_at = None
        resets = 0
        while (now := time.monotonic_ns()) < deadline:
            state = self.state()
            was = still.since
            confirmed = still.observe(state, now * 1e-9)
            if still.since != was:
                if was is not None:
                    resets += 1
                settled_at = None
            if confirmed:
                if settled_at is None:
                    settled_at = time.monotonic_ns()
                    if first_still is None:
                        first_still = settled_at
                a, b = self.cam.pair_now(), self.cam.wrist_now()
                if a is not None and b is not None and min(a.ns, b.ns) > max(settled_at, self.last_ns):
                    self.last_ns = max(a.ns, b.ns)
                    if resets:
                        self.log.note("marker_visual_settled", resets=resets,
                                      wait_ms=(self.last_ns-start)/1e6)
                    return a.image, b.image, state
            self.cancel.wait(.02)
        self.poll()
        self.log.note("marker_visual_wait_timeout", ever_settled=first_still is not None,
                      currently_settled=settled_at is not None, resets=resets)
        if settled_at is None:
            raise RuntimeError("等待视觉复核时未取得连续停稳反馈")
        raise RuntimeError("已停稳，等待停稳后的双摄新帧超时")

    @staticmethod
    def angles(state):
        return np.array([j["q_deg"] for j in state["joints"]])

    def jaw(self, goal, closing=False):
        s = self.state()
        if jaw_clock_rate(s)==0.:
            self.report("markerWait","夹爪速度为 0%","调高后继续当前步骤",0.)
            while jaw_clock_rate(s)==0.:
                self.poll()
                time.sleep(.042)
                s=self.state()
        if not closing and not self.loaded:
            require(not s["gripper"]["grasping"] and not s["gripper"]["torque_limited"],
                    "当前夹爪可能持物，请现场确认")
        stamp = s["gripper"]["stamp_ns"]
        self.poll()
        self.started = True
        self.op.arm.set_gripper_force(self.station["jaw_force"])
        self.poll()
        self.op.arm.set_gripper_opening(goal)
        def read():
            current = self.state()
            return current, tuple(j["stamp_ns"] for j in current["joints"]) + (current["gripper"]["stamp_ns"],)

        closure = GripClosure()
        def accepted(current):
            g = current["gripper"]
            if not g["active"] or g["stamp_ns"] <= stamp or g["mode"] != 1:
                return False
            if closing:
                return closure.observe(g,self.grip_load_evidence(g))
            return abs(g["opening"] - goal) <= .025 and not g["grasping"]

        started = time.monotonic()
        result = settling_receipt(read, accepted, wait_s=5.,clock_rate=jaw_clock_rate)
        jaw=result["gripper"]
        self.log.note("marker_jaw", closing=closing, opening=jaw["opening"], tau_nm=jaw["tau_nm"],
                      grip_stable=closing, receipt_seconds=time.monotonic()-started)

    def holding(self, state):
        g = state["gripper"]
        return self.station["holding_min"] <= g["opening"] <= self.station["holding_max"] and (
            g["grasping"] or g["torque_limited"]
        )

    def grip_load_evidence(self, g):
        close=self.station["close_fraction"]
        if not (g["active"] and g["mode"]==1 and not g["fault"]
                and self.station["holding_min"]<=g["opening"]<=self.station["holding_max"]
                and abs(g["goal_opening"]-close)<=.004):
            return False
        max_torque=self.op.arm.config.gripper.max_torque_nm
        torque_floor=.45*max(.4,max_torque*g["force_scale"])
        return (g["grasping"] or g["torque_limited"]
                or (g["opening"]>=close+.005 and abs(g["tau_nm"])>=torque_floor))

    def verify_holding(self, state, failure):
        """Confirm a previously established grip using fresh Dex1 measurements."""
        if self.holding(state):
            return state
        start=state["gripper"]["stamp_ns"]

        def read():
            latest=self.state()
            return latest,(latest["gripper"]["stamp_ns"],)

        def accepted(latest):
            g=latest["gripper"]
            return g["stamp_ns"]>start and self.grip_load_evidence(g)

        try:
            end = settling_receipt(read, accepted, wait_s=.65)
        except ArrivalTimeout as error:
            raise VisualRetry(failure) from error
        g=end["gripper"]
        self.log.note("marker_grip_reconfirmed", opening=g["opening"], tau_nm=g["tau_nm"],
                      grasping=g["grasping"], torque_limited=g["torque_limited"])
        return end

    @staticmethod
    def solve_grip_reference(point, rotation, seed):
        from geometry import _ik
        try:
            return _ik(point,rotation,seed)
        except (ValueError,RuntimeError) as error:
            raise CannotRoute(str(error)) from error

    def height_reference(self, step, rotation, seed):
        """Match the demonstrated native Z without replaying the demo's XY."""
        point=np.asarray(step.grip_mm,dtype=float)
        if step.tcp_z_mm is None:
            return self.solve_grip_reference(point,rotation,seed)
        axis=np.array(step.height_axis if step.height_axis is not None else [0.,0.,1.],dtype=float)
        if abs(axis[2])<.25:
            axis=np.array([0.,0.,1.])
        axis/=axis[2]
        estimated=point.copy()
        for _ in range(5):
            candidate=self.solve_grip_reference(estimated,rotation,seed)
            actual=float(self.kin.fk(np.radians(candidate)).position[2]*1000)
            error=step.tcp_z_mm-actual
            if abs(error)<.6:
                return candidate
            estimated+=error*axis
        raise CannotRoute(f"示教高度 {step.tcp_z_mm:.2f} mm 暂未找到可达下放路线")

    def choose_pickup(self, original):
        """Select an observation pose with a checked path to the grasp."""
        from geometry import PICKUP_R
        from scipy.spatial.transform import Rotation

        state=self.state()
        rate=state["buffered_rate_hz"]
        openings=self.station.get("pickup_openings",(self.station["open_fraction"],))
        upper_peak=requested_peak(self.feed,state["stream_cap"],contact=False)
        down_peak=requested_peak(self.feed,state["stream_cap"],contact=True)
        candidates=[]
        lower, upper = supported_rod(self.scene, self.cal) if self.scene.get("fit_marker_axis") else (None,None)
        for yaw in (0.,-25.,25.,-50.,50.,-75.,75.,-110.,110.,180.):
            self.poll()
            rotation=Rotation.from_euler("z",yaw,degrees=True).as_matrix()@PICKUP_R
            try:
                if lower is not None:
                    rotation=transverse_jaws(rotation,upper-lower)
                self.scene["upright_rotation"]=rotation
                steps=plan(self.scene)
                hover=self.solve_grip_reference(steps[0].grip_mm,rotation,original)
                descend=self.height_reference(steps[1],rotation,hover)
            except CannotRoute:
                continue
            rank=float(np.max(abs(hover-original)))
            if lower is not None:
                try:
                    tip_uv=self.wrist_pixel(descend,lower)
                    grasp_uv=self.wrist_pixel(descend,steps[1].grip_mm)
                    if 20<tip_uv[0]<620 and 20<tip_uv[1]<340:
                        rank-=.12*min(85.,np.linalg.norm(tip_uv-grasp_uv))
                except (RuntimeError,ValueError):
                    pass
            candidates.append((rank,yaw,rotation,steps,hover,descend))
        if not candidates:
            raise CannotRoute("当前笔位未找到同时可达的观察位和下抓位")
        latest=None
        ranked=sorted(candidates,key=lambda item:item[0])
        for opening in openings:
            gap=max(state["gripper"]["opening"],opening)*81+1.6
            for _,yaw,rotation,steps,hover,descend in ranked:
                try:
                    _, trace=self.validate_leg(original,hover,rate=rate,peak=upper_peak,gap=gap,phase=steps[0])
                    _, lower_trace=self.validate_leg(trace[-1],descend,rate=rate,peak=down_peak,gap=gap,phase=steps[1])
                    if lower is not None:
                        from wrist import grip, tool
                        stop=lower_trace[-1]
                        up=self.solve_grip_reference(grip(stop)+[0.,0.,60.],tool(stop)[:3,:3],stop)
                        self.validate_leg(stop,up,rate=rate,peak=down_peak,gap=gap,phase=steps[3])
                except CannotRoute as error:
                    latest=error
                    self.log.note("marker_pickup_pose_rejected",yaw_deg=yaw,opening=opening,reason=str(error))
                    continue
                self.scene["upright_rotation"]=rotation
                self.pickup_opening=opening
                self.log.note("marker_pickup_pose_selected",yaw_deg=yaw,opening=opening)
                return steps
        raise CannotRoute(f"已检查 {len(candidates)} 个抓取腕姿；{latest}")

    def validate_leg(self,start,ref,*,rate,peak,gap,phase=None):
        from geometry import OBS
        from clearance import sweep
        from wrist import tool, grip
        forecast_start = time.monotonic()
        target, trace = forecast_marker_leg(
            self.kin, start, ref, rate=rate, peak=peak,
            floor_m=self.op.arm.config.workspace_min_z_m, timeout=45, poll=self.poll)
        forecast_end = time.monotonic()
        minimum = dict(self=7., shoulder=4., desk=5., left=30., margin=2., sv=.029)
        for offset in (0., OBS):
            q = np.radians(trace) + offset
            if certify_clearance(q, gap, self.env, minimum, self.poll):
                continue
            margins = sweep(q, gap, env=self.env)
            for key, (margin, _, _) in margins.items():
                if margin <= minimum.get(key,12.):
                    raise CannotRoute(f"直达预检失败，{key} 余量 {margin:.2f}")
        if self.loaded:
            self.check_payload(trace, tool, grip)
        self.log.note("marker_preflight", phase=phase.name if phase is not None else "回本轮起姿",
                      samples=len(trace), forecast_ms=1000*(forecast_end-forecast_start),
                      geometry_ms=1000*(time.monotonic()-forecast_end))
        return target, trace

    def move(self, step=None, *, start_pose=None, correction_move=False, lift_goal=None, reobserve_miss=False, keep_wrist=False):
        from wrist import tool, grip
        state = self.state()
        start = self.angles(state)
        if self.loaded:
            state = self.verify_holding(state, "夹持反馈未确认，停止移动")
        if step is None:
            ref = start_pose
        elif step.evidence == "separation_confirmed":
            if self.payload_on_support:
                self.anchor_supported_payload(start)
            center = grip(start)
            rotation = tool(start)[:3, :3]
            goal = center + [0., 0., 100.] if lift_goal is None else np.asarray(lift_goal)
            ref = self.solve_grip_reference(goal, rotation, start)
            self.log.note("marker_lift_plan", measured_grip_mm=center, goal_grip_mm=goal)
        else:
            # Micro-adjustments preserve the actual wrist orientation. Enforcing
            # the old commanded orientation again can swing the TCP on a 4 mm move.
            rotation = tool(start)[:3, :3] if correction_move or keep_wrist else np.array(step.rotation)
            ref = self.height_reference(step,rotation,start)
        initial, target = (self.kin.fk(np.radians(v)) for v in (start, ref))
        if np.linalg.norm(target.position-initial.position)<.0001 and (
                self.kin.orientation_error_rad(target.rotation, initial.rotation)<.001):
            return True
        contact = step is not None and (step.stage == "retrieve" or step.evidence in ("dot_confirmed", "dual_camera_center_confirmed", "trial_dot_arrived", "cap_entry_arrived", "seated_confirmed"))
        peak = requested_peak(self.feed, state["stream_cap"], contact=contact)
        if correction_move:
            peak = min(peak, .055)
        peak = max(peak, self.op.arm.config.max_joint_speed_rad_s * .001)
        target, _ = self.validate_leg(start,ref,rate=state["buffered_rate_hz"],peak=peak,
                                      gap=state["gripper"]["opening"]*81+1.6, phase=step)
        self.poll()
        self.started = True
        arm = self.op.arm
        self.log.note("marker_speed", requested_percent=self.feed*100,
                      plan_peak_rad_s=peak, controller_limit_rad_s=state["stream_cap"])
        if step is not None and step.tcp_z_mm is not None:
            self.log.note("marker_teaching_height",phase=step.name,
                          reference_z_mm=step.tcp_z_mm,target_z_mm=float(target.position[2]*1000))
        arm.set_speed_scale(peak / arm.config.max_joint_speed_rad_s, automatic=True)
        try:
            if step is not None and step.evidence == "separation_confirmed":
                self.payload_on_support = False
            receipt = self.dispatch_target(step, target, correction_move, reobserve_miss=reobserve_miss)
        finally:
            if not self.op.sealed:
                arm.set_speed_scale(state["stream_cap"] / arm.config.max_joint_speed_rad_s, automatic=True)
        if receipt is None:
            return False
        self.writes += receipt["writes"]
        self.log.note("marker_tcp", phase=step.name if step is not None else "回本轮起姿",
                      writes=receipt["writes"], outcome=receipt["outcome"])
        if self.loaded:
            self.verify_holding(self.state(), "动作结束时未能复核持续夹持")
        return True

    def dispatch_target(self, step, target, correction_move, *, reobserve_miss=False):
        previous_receipt = self.op.last_move
        watch_descent = reobserve_miss and step.stage == "retrieve" and step.evidence == "arrived"
        watch_settled = watch_descent or correction_move
        stillness = DescentStillness()
        early = False

        def interrupted():
            nonlocal early
            self.poll()
            if watch_settled and not early:
                current = self.op.last_move
                if current is not None and current is not previous_receipt and current.get("samples",0)>3:
                    if stillness.observe(self.state(),time.monotonic()):
                        early=True
                        measured=current.get("error",{})
                        self.log.note("marker_settled_outside_receipt", phase=step.name, residual=measured)
                        raise ArrivalTimeout("动作已停稳，重新复核当前位姿")
            return False

        try:
            receipt = self.op.move(None, mcp=True, absolute_mm=target.position*1000,
                                   absolute_rpy=np.degrees(target.rpy), preserve_on_error=True,
                                   cancelled=interrupted)
        except ArrivalTimeout as error:
            observed_move = reobserve_miss or correction_move or (step is not None and step.evidence in
                ("wrist_pose_confirmed", "circle_overhead_confirmed", "dual_camera_center_confirmed", "return_alignment_confirmed", "separation_confirmed"))
            if not (observed_move and self.op.retry_manual):
                raise
            self.poll()
            # Validate the existing measured hold receipt. No retry_absolute:
            # the caller takes fresh camera frames and computes a different goal.
            self.op.resume_manual()
            self.writes += 1
            self.log.note("marker_reobserve_at_actual_pose", reason=str(error),
                          command=self.op.last_move, writes=1)
            if step is not None and step.evidence != "separation_confirmed":
                self.report(self.stage_code(step), "从本次停稳位置重新复核", "读取双摄并重算目标", .5)
            return None
        return receipt

    def record_closure_pose(self, q):
        self.payload_on_support = True
        self.anchor_supported_payload(q)

    def anchor_supported_payload(self, q):
        from wrist import grip, tool
        center = grip(q)
        rotation = tool(q)[:3, :3]
        self.held_rotation = rotation
        # The rod is still supported at the table when the jaws first close.
        # Attach the length model to the measured closure pose, so the existing
        # floor sweep does not accidentally put the modeled end below the table.
        if self.rod is None:
            self.tip_local,self.rear_local=upright_payload_points(center,rotation,self.scene["marker_length_mm"])
        else:
            lower,upper=self.rod
            self.tip_local,self.rear_local=supported_payload_points(
                center, rotation, upper-lower, self.scene["marker_length_mm"],
                self.radius, lower[2])
        lower_plane = center[2] + min((rotation@self.tip_local)[2], (rotation@self.rear_local)[2])
        axis = rotation@(self.rear_local-self.tip_local)
        axis /= np.linalg.norm(axis)
        self.log.note("marker_payload_anchor", measured_grip_mm=center, measured_q_deg=q,
                      lower_end_local_mm=self.tip_local, upper_end_local_mm=self.rear_local,
                      lowest_rim_mm=lower_plane-self.radius*np.hypot(axis[0],axis[1]))

    def check_payload(self, trace, tool, grip):
        from clearance import shape, coal, IDENT, dist, _bounds
        from transfer import OBS
        radius = self.radius
        ends = np.array([self.tip_local, self.rear_local])
        axis = ends[1]-ends[0]
        axis /= np.linalg.norm(axis)
        orth = np.eye(3)[np.argmin(abs(axis))]
        across = np.cross(axis, orth)
        across /= np.linalg.norm(across)
        normal = np.cross(axis, across)
        vertices = np.array([p + a*radius*across + b*radius*normal
                             for p in ends for a in (-1,1) for b in (-1,1)])
        rotations, origins = batch_poses(np.radians(trace)+OBS,0.)
        rotation = rotations[:,8]
        center = origins[:,8]+130.6*rotation[:,:,0]
        height = center[:,2,None]+rotation[:,2,:] @ ends.T
        radial_z = radius*np.linalg.norm(rotation[:,2,:] @ np.column_stack((across,normal)),axis=1)
        clearance_z = height.min(axis=1)-radial_z
        contact = clearance_z < -.35
        if np.any(contact):
            first = int(np.flatnonzero(contact)[0])
            self.log.note("marker_payload_floor",sample=first,predicted_mm=float(clearance_z[first]),
                          starting_mm=float(clearance_z[0]))
        obstacles = {key: value for key,value in self.env.items() if key!="desk"}
        if not obstacles:
            if np.any(contact):
                raise PayloadFloorBlocked("带笔直达预测触及桌面")
            return
        world = center[:,None,:]+vertices @ rotation.transpose(0,2,1)
        lows,highs = world.min(axis=1),world.max(axis=1)
        candidates = {}
        for name, obstacle in obstacles.items():
            (ob_center,), (extent,) = _bounds([obstacle])
            lower = np.maximum(np.maximum(lows-(ob_center+extent),(ob_center-extent)-highs),0.)
            candidates[name] = np.einsum("nd,nd->n",lower,lower) <= (5.+1e-6)**2
        possible = np.logical_or.reduce([contact,*candidates.values()])
        if not np.any(possible):
            return
        hull = shape(vertices)
        for i in np.flatnonzero(possible):
            if contact[i]:
                raise PayloadFloorBlocked("带笔直达预测触及桌面")
            transform = coal.Transform3s(rotation[i],center[i])
            for name, obstacle in obstacles.items():
                if candidates[name][i]:
                    require(dist(hull,transform,obstacle,IDENT)>5.,f"笔杆接近 {name}")

    def wrist_pixel(self, angles, center):
        from wrist import tool, A, K, D
        pose = tool(angles) @ A
        local = pose[:3, :3].T @ (np.asarray(center) - pose[:3, 3])
        require(local[2] > 0, "目标不在腕部相机前方")
        return cv.projectPoints(local.reshape(1, 3), np.zeros(3), np.zeros(3), K, D)[0].ravel()

    def annotate_wrist(self, frame, low, high, note):
        canvas = frame.copy()
        cv.rectangle(canvas, tuple(np.rint(low).astype(int)), tuple(np.rint(high).astype(int)),
                     (60, 202, 255), 2, cv.LINE_AA)
        self.wrist_preview((time.monotonic(), canvas, note))

    def wrist_marker(self, frame, angles, first, last):
        from wrist import unproject
        projections = np.array([self.wrist_pixel(angles, p) for p in (first, last)])
        low = np.maximum([0, 0], np.floor(projections.min(axis=0) - 16)).astype(int)
        high = np.minimum([640, 360], np.ceil(projections.max(axis=0) + 16)).astype(int)
        ends = marker_ends(frame, self.scene["marker_hsv_range"], [*low, *high])
        ends_px = np.asarray(ends)
        self.annotate_wrist(frame, ends_px.min(axis=0)-4, ends_px.max(axis=0)+4, "腕部 · 已识别笔杆")
        z = self.scene["marker_axis_z_mm"]
        measured = [unproject(angles, p, z=z)[0] for p in ends]
        ends = sorted(measured, key=lambda point: np.linalg.norm(point - first))
        return ends

    def global_uv(self, p):
        return self.cal.project_legacy_world_m(np.asarray(p)/1000.)

    def wrist_grasp_band(self, frame, joints, lower, upper, grasp_z):
        from wrist import tool, A, K, D
        delta=np.asarray(upper)-lower
        if delta[2]<20.:
            raise VisualRetry("当前笔身高度跨度不足以复核夹持段")
        pose=tool(joints)@A
        hs=np.clip(grasp_z+np.arange(-38.,17.,9.),lower[2]+6.,upper[2]-5.)
        hs=np.unique(hs)
        xyz=lower+(hs-lower[2])[:,None]*delta/delta[2]
        pixels=[]
        widths=[]
        section_positions=[]
        for point in xyz:
            side=np.cross(delta,point-pose[:3,3])
            norm=np.linalg.norm(side)
            if norm<1e-8:
                continue
            side=side*self.radius/norm
            try:
                pixel=self.wrist_pixel(joints,point)
                width=np.linalg.norm(self.wrist_pixel(joints,point+side)-
                                     self.wrist_pixel(joints,point-side))
            except RuntimeError:
                continue
            if 5.<=width<=110.:
                pixels.append(pixel)
                widths.append(width)
                section_positions.append(point)
        if len(pixels)<3:
            raise VisualRetry("腕部没有足够可见笔身截面")
        try:
            ids,matches=shaft_band_pixels(frame,pixels,widths)
        except ValueError as error:
            raise VisualRetry(str(error)) from error
        # Back-project the observed cross sections on their respective
        # reference height planes, and take a robust XY displacement.
        world=[]
        camera_translation=pose[:3,3]
        for (u,v),idx in zip(matches,ids,strict=True):
            w=cv.undistortPoints(np.array([[[u,v]]],dtype=float),K,D).ravel()
            ray=pose[:3,:3]@np.r_[w,1.]
            height=section_positions[idx][2]
            if abs(ray[2])>.25:
                scale=(height-camera_translation[2])/ray[2]
                if 20.<scale<430.:
                    world.append((camera_translation+scale*ray)[:2]-section_positions[idx][:2])
        if len(world)<3:
            raise VisualRetry("笔身截面投影距离超界")
        self.annotate_wrist(frame,matches.min(axis=0)-9,matches.max(axis=0)+9,"腕部 · 可夹持笔身")
        return np.median(world,axis=0)

    def wrist_held_tip(self, frame, joints, *, require_visible=False):
        from wrist import grip, tool, unproject
        origin=grip(joints)
        rotation=tool(joints)[:3,:3]
        projected_tip=origin+rotation@self.tip_local
        shaft_point=projected_tip+.42*(rotation@(self.rear_local-self.tip_local))
        try:
            pixel=visible_pen_tip_pixel(frame,self.wrist_pixel(joints,projected_tip),
                                       self.wrist_pixel(joints,shaft_point))
            point=unproject(joints,pixel,z=projected_tip[2])[0]
            self.annotate_wrist(frame,pixel-9,pixel+9,"腕部 · 实测笔尖")
            self.log.note("marker_tip_visible",pixel=pixel,tip_mm=point)
            return point
        except (RuntimeError,ValueError) as error:
            if require_visible:
                raise VisualRetry(str(error)) from error
        # If the cap partly hides the free end, localize the held shaft
        # instead of requiring its far endpoint. Never invent a visible tip.
        a=origin+rotation@self.tip_local
        b=origin+rotation@self.rear_local
        if a[2]>b[2]:
            a,b=b,a
        offset=self.wrist_grasp_band(frame,joints,a,b,origin[2])
        point=projected_tip+np.r_[offset,0.]
        self.log.note("marker_tip_estimated_from_shaft",tip_mm=point)
        return point

    def circle_in_wrist(self, frame, angles, center, *, small=False):
        from wrist import unproject
        pixel = wrist_circle_pixel(frame, self.wrist_pixel(angles, center), small=small)
        self.annotate_wrist(frame, pixel-12, pixel+12, "腕部 · 当前纸圈中心")
        return unproject(angles, pixel, z=center[2])[0]

    @staticmethod
    def stage_code(hover):
        return {"wrist":"markerWrist","retrieve":"markerRetrieve","return":"markerReturn","dots":"markerDots"}[hover.stage]

    def reacquire(self, observe, *, code, label, frames_to_try=4):
        last = None
        for index in range(frames_to_try):
            frames = self.frames()
            try:
                return observe(*frames)
            except ValueError as error:
                last = error
                self.report(code,label,f"原位取新帧 {index+1} · {error}", .45)
        if isinstance(last,VisualRetry):
            raise last
        raise VisualRetry(str(last))

    def local_review(self, hover, observe, label, *, hold_z=None, quick=False):
        from wrist import grip
        code = self.stage_code(hover)
        offsets = ((3.,0.),(0.,3.)) if quick else ((3.,0.),(0.,3.),(-3.,0.),(0.,-3.))
        for index, offset in enumerate((*offsets,(0.,0.))):
            try:
                return self.reacquire(observe, code=code, label=label, frames_to_try=2 if quick else 4)
            except VisualRetry:
                if index == len(offsets):
                    raise
                delta = np.asarray(offset)
                actual = grip(self.angles(self.state()))
                destination = np.r_[np.asarray(hover.grip_mm[:2])+delta, actual[2] if hold_z is None else hold_z]
                tip = tuple(destination - [0.,0.,self.scene["grip_z_mm"]]) if self.loaded else None
                self.report(code,label,"低速改变观察位置后重拍", .45)
                self.move(replace(hover,name=label,grip_mm=tuple(destination),tip_mm=tip),
                          correction_move=True)

    def correct_hover(self, hover, actual, target_xy, pulse, label, *, tolerance=2.5, attempts=5, hold_z=None):
        delta = np.asarray(target_xy) - actual[:2]
        error = float(np.linalg.norm(delta))
        self.log.note("marker_alignment", phase=label, attempt=pulse,
                      error_mm=error, goal_xy_mm=target_xy, grip_mm=actual)
        if error <= tolerance:
            return True
        if pulse >= attempts:
            raise VisualRetry(f"{label} · 小范围纠偏 {attempts} 次后仍未对准")
        move_xy = actual[:2] + delta * min(1., 4./error)
        code = self.stage_code(hover)
        self.report(code,label,f"第 {pulse+1}/{attempts} 次低速纠偏 · 偏差 {error:.1f} mm", .5)
        actual_target = np.r_[move_xy, actual[2] if hold_z is None else hold_z]
        tip = tuple(actual_target - [0.,0.,self.scene["grip_z_mm"]]) if self.loaded else None
        self.move(replace(hover, name=label, grip_mm=tuple(actual_target), tip_mm=tip),
                  correction_move=True)
        return False

    def pickup_view(self, wrist, state, grasp_z):
        joints = self.angles(state)
        inside = False
        try:
            band=shaft_in_jaw_opening(wrist)
            self.annotate_wrist(wrist,band.min(axis=0)-7,band.max(axis=0)+7,"腕部 · 笔身在两指之间")
            inside=True
        except ValueError:
            pass
        offset=None
        if self.rod is not None and not inside:
            try:
                offset=self.wrist_grasp_band(wrist,joints,*self.rod,grasp_z)
            except VisualRetry:
                pass
        if not inside and offset is None:
            if near_foreground_overlap(wrist):
                raise PickViewTooClose("腕部近距端面遮住夹持段")
            raise VisualRetry("腕部未确认夹指之间的笔身")
        return PickupView(state,offset,inside)

    def align_pickup(self, hover, upper):
        from wrist import grip

        def observe(_, wrist, state):
            return self.pickup_view(wrist,state,hover.grip_mm[2]-100.)

        tolerance=self.station["pickup_xy_tolerance_mm"]
        limit=self.station["pickup_corrections"]
        gain=max(self.pickup_fraction,.27)
        hold_z=grip(self.angles(self.state()))[2]
        previous=None
        for attempt in range(limit+1):
            try:
                view=self.reacquire(observe,code="markerWrist",label="下抓前复核笔身",frames_to_try=3)
            except VisualRetry:
                # The upper view can be too far away. Make the prechecked
                # descent and use the near wrist view before any jaw closure.
                self.report("markerWrist","到近处复核夹持段","沿当前已知笔位接近，闭爪前再看腕部",.16)
                return np.zeros(2)
            if view.in_opening:
                return np.zeros(2)
            actual=grip(self.angles(view.state))
            target=np.asarray(hover.grip_mm[:2])+view.offset
            delta=target-actual[:2]
            if np.linalg.norm(delta)<=tolerance:
                return view.offset/gain
            if previous is not None and not self.pickup_improving(previous,delta):
                # Stop chasing the hover center. Near-range proof owns closure.
                return view.offset/gain
            if attempt==limit:
                return view.offset/gain
            previous=delta
            self.correct_hover(hover,actual,target,attempt,"下抓前复核笔身",
                               tolerance=tolerance,attempts=limit,hold_z=hold_z)

    @staticmethod
    def pickup_improving(previous, current):
        """Allow small measurement noise, but never reverse a correction loop."""
        return bool(np.dot(previous,current)>0
                    and np.linalg.norm(current) <= np.linalg.norm(previous)-.35)

    def cap_in_image(self, frame, expected, size):
        u,v = np.rint(expected).astype(int)
        h,w = frame.shape[:2]
        require(12 <= u < w-12 and 12 <= v < h-12, "笔帽超出相机可复核区")
        x,y = max(0,u-size), max(0,v-size)
        gray = cv.cvtColor(frame[y:v+size+1,x:u+size+1],cv.COLOR_BGR2GRAY)
        mask = (gray < 105).astype(np.uint8)*255
        contours = cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
        candidates = []
        for contour in contours:
            area = cv.contourArea(contour)
            (cx,cy),radius = cv.minEnclosingCircle(contour)
            center = np.array([cx+x,cy+y])
            if 2 <= radius <= size*.72 and .44*np.pi*radius**2 <= area <= .99*np.pi*radius**2:
                if np.linalg.norm(center-expected) <= size*.7:
                    candidates.append(center)
        require(len(candidates)==1, "未复核到唯一笔帽区域")
        return candidates[0]

    def align_return(self, hover, nominal):
        from wrist import grip
        def observe(frame,wrist,state):
            joints = self.angles(state)
            try:
                uv = self.wrist_pixel(joints,nominal)
                pixel = self.cap_in_image(wrist,uv,36)
                from wrist import unproject
                center = unproject(joints,pixel,z=nominal[2])[0]
                self.annotate_wrist(wrist,pixel-11,pixel+11,"腕部 · 笔帽区域")
                tip=self.wrist_held_tip(wrist,joints,require_visible=self.scene.get("fit_marker_axis",False))
                return center,tip,joints
            except (RuntimeError, ValueError) as error:
                raise VisualRetry(str(error)) from error
        for attempt in range(6):
            center,tip,joints = self.local_review(hover,observe,"放回前重看笔帽区域")
            actual=grip(joints)
            goal=actual[:2]+center[:2]-tip[:2]
            if self.correct_hover(hover,actual,goal,attempt,"放回前复核笔帽区域"):
                return goal-np.asarray(hover.grip_mm[:2])

    def refresh_circle_coarse(self, frame, nominal):
        # Global RGB only proposes the paper location. If the holder obscures
        # the ring, the valid coarse point from this cycle is still usable.
        try:
            paper = locate(frame,self.scene,marker_required=False,need_four=False)
        except ValueError:
            return nominal
        candidates=[self.cal.pixel_to_legacy_plane_m(uv,z_m=nominal[2]/1000)*1000
                    for side in ("left","right") for uv in paper[side]["centers_px"]]
        local=[candidate for candidate in candidates if np.linalg.norm(candidate-nominal)<=9.]
        return local[0] if len(local)==1 else nominal

    def align_circle(self, hover, coarse):
        from wrist import grip
        def observe(_,wrist_rgb,state):
            joints = self.angles(state)
            try:
                center = self.circle_in_wrist(wrist_rgb,joints,coarse,small=True)
                tip = self.wrist_held_tip(wrist_rgb,joints,require_visible=self.scene.get("fit_marker_axis",False))
                return center,tip,joints
            except (RuntimeError, ValueError) as error:
                raise VisualRetry(str(error)) from error
        attempts = 2 if self.scene.get("dot_selection")=="largest" else 5
        for attempt in range(attempts+1):
            center,tip,joints = self.local_review(hover,observe,"低位复核圈心和持笔位置",
                                                  hold_z=hover.grip_mm[2],quick=attempts==2)
            actual = grip(joints)
            target = center[:2] - (tip[:2]-actual[:2])
            if self.correct_hover(hover,actual,target,attempt,"低位纸圈低速纠偏",
                                  hold_z=hover.grip_mm[2],attempts=attempts):
                return center,target

    def run_hover(self):
        from wrist import tool
        self.report("markerLocate", "全局识别纸圈和笔", "真机观察位试跑", .1)
        global_frame, _, state = self.frames()
        require(not state["gripper"]["grasping"] and not state["gripper"]["torque_limited"],
                "试跑入口要求空爪")
        found = locate(global_frame, self.scene)
        endpoint = lambda uv: self.cal.pixel_to_legacy_plane_m(uv) * 1000.
        tip, rear = endpoint(found["tip_px"]), endpoint(found["rear_px"])
        center = tip + .45*(rear-tip)
        center[2] = 150.
        rotation = tool(self.angles(state))[:3, :3]
        step = Step("记号笔上方观察位", "wrist", "arrived", tuple(center),
                    tuple(map(tuple, rotation)))
        self.report("markerWrist", "直达记号笔上方观察位", "保持当前夹爪姿态和开度", .45)
        self.move(step)
        error = getattr(self.op, "last_move", None) or {}
        _, frame, final = self.frames()
        message = "腕部笔杆已识别"
        try:
            self.wrist_marker(frame, self.angles(final), tip, rear)
        except (RuntimeError, ValueError) as exc:
            message = f"腕部复核未通过 · {exc}"
        info = error.get("error", {})
        if "position_mm" in info:
            message = f"实测 TCP {info['position_mm']:.2f} mm / {info['rotation_deg']:.2f}° · " + message
        self.log.note("marker_hover_result", writes=self.writes, message=message, measured=final["tcp"])
        return message

    def descend_pickup(self, step, *, correction_move=False):
        from wrist import grip, tool
        try:
            return self.move(step,keep_wrist=True,correction_move=correction_move,reobserve_miss=True)
        except CannotRoute as direct_error:
            # Only a preflight failure enters this branch. Never switch routes
            # after cancellation, driver fault or an unverified stop.
            state=self.state()
            start=self.angles(state)
            rotation=tool(start)[:3,:3]
            current=grip(start)
            desired=np.asarray(step.grip_mm)
            peak=requested_peak(self.feed,state["stream_cap"],contact=True)
            if correction_move:
                peak=min(peak,.055)
            rate=state["buffered_rate_hz"]
            gap=state["gripper"]["opening"]*81+1.6
            if current[2] <= desired[2]+12.:
                raise direct_error
            for fraction in (.5,.33,.67):
                via_pos=current+fraction*(desired-current)
                try:
                    via=self.solve_grip_reference(via_pos,rotation,start)
                    _, trace=self.validate_leg(start,via,rate=rate,peak=peak,gap=gap,phase=step)
                    target=self.height_reference(step,rotation,trace[-1])
                    self.validate_leg(trace[-1],target,rate=rate,peak=peak,gap=gap,phase=step)
                except CannotRoute:
                    continue
                waypoint=replace(step,name="经过已预检的下抓过渡位",grip_mm=tuple(via_pos),tcp_z_mm=None)
                self.report("markerRetrieve","直达余量不足 · 采用已预检过渡位","两段路径均已通过检查",.24)
                if not self.move(waypoint,keep_wrist=True,correction_move=correction_move,reobserve_miss=True):
                    return False
                return self.move(step,keep_wrist=True,correction_move=correction_move,reobserve_miss=True)
            raise direct_error

    def pickup_height_band(self, taught):
        above=self.station.get("pickup_native_z_tolerance_mm",12.)
        below=self.station.get("pickup_native_z_below_mm",above) if taught else above
        return below,above

    def in_capture_window(self, view, height_delta, *, taught=False):
        gripper=view.state["gripper"]
        below,above=self.pickup_height_band(taught)
        return (view.in_opening and gripper["active"] and gripper["mode"]==1
                and gripper["opening"]>=self.station["open_fraction"]-.025
                and -below<=height_delta<=above)

    def pickup_from_actual_pose(self, step, upper, pickup_offset):
        """Close when a stopped, near view shows the shaft in the open jaws."""
        from wrist import grip

        def observe(_,wrist,state):
            return self.pickup_view(wrist,state,grip(self.angles(state))[2])

        self.marker_visibility(False)
        goal=np.asarray(step.grip_mm)
        arrived=self.descend_pickup(step)
        attempts=self.station["pickup_corrections"]
        tolerance=self.station["pickup_xy_tolerance_mm"]
        taught=step.tcp_z_mm is not None
        below,above=self.pickup_height_band(taught)
        height_corrected=False
        previous=None
        raised=False
        for attempt in range(attempts+1):
            try:
                view=self.reacquire(observe,code="markerRetrieve",label="闭爪前复核夹持段",frames_to_try=3)
            except VisualRetry as error:
                if raised or attempt==attempts:
                    raise
                raised=True
                current=grip(self.angles(self.state()))
                height=goal[2]+(45. if isinstance(error,PickViewTooClose) else 25.)
                if current[2]>=height:
                    raise
                waypoint=replace(step,name="一次上抬重看夹持段",tcp_z_mm=None,
                                 grip_mm=tuple(np.r_[current[:2],height]))
                self.move(waypoint,keep_wrist=True,correction_move=True,reobserve_miss=True)
                arrived=False
                continue
            current=grip(self.angles(view.state))
            gripper=view.state["gripper"]
            measured_z=1000.*view.state["tcp"]["xyz_m"][2]
            height_delta=measured_z-step.tcp_z_mm if taught else current[2]-goal[2]
            height_error=abs(height_delta)
            height_ok=-below<=height_delta<=above
            if self.in_capture_window(view,height_delta,taught=taught):
                try:
                    confirm=self.reacquire(observe,code="markerRetrieve",label="确认笔身仍在两指之间",frames_to_try=2)
                except VisualRetry:
                    continue
                check_z=1000.*confirm.state["tcp"]["xyz_m"][2]
                if step.tcp_z_mm is not None:
                    check_delta=check_z-step.tcp_z_mm
                else:
                    check_delta=grip(self.angles(confirm.state))[2]-goal[2]
                if self.in_capture_window(confirm,check_delta,taught=taught):
                    self.log.note("marker_capture_window",arrived=arrived,native_z_mm=check_z,
                                  target_z_mm=step.tcp_z_mm,opening=confirm.state["gripper"]["opening"],attempt=attempt)
                    return
                continue
            offset=view.offset
            target=goal[:2]+offset if offset is not None else current[:2]
            delta=target-current[:2]
            error=float(np.linalg.norm(delta))
            self.log.note("marker_before_close",arrived=arrived,error_mm=error,
                          height_error_mm=height_error,in_opening=view.in_opening,attempt=attempt)
            if offset is not None and arrived and height_ok and error<=tolerance:
                return
            if attempt==attempts:
                break
            if not height_ok and (view.in_opening or error<=tolerance):
                if height_corrected:
                    raise VisualRetry("一次高度补正后仍未进入闭爪窗口，已停稳")
                height_corrected=True
                # Enter the capture band once rather than chasing the exact
                # demonstrated Z on every observation.
                edge_delta=-below+3. if height_delta<0. else above-3.
                local_z=goal[2]+(0. if taught else edge_delta)
                target_tcp_z=step.tcp_z_mm+edge_delta if taught else None
                self.report("markerRetrieve","补到可夹高度","只补正一次，再用腕部确认",.24)
                retry=replace(step,name="一次高度补正",grip_mm=tuple(np.r_[current[:2],local_z]),
                              tcp_z_mm=target_tcp_z)
                arrived=self.descend_pickup(retry,correction_move=True)
                continue
            if offset is not None and error>tolerance:
                if previous is not None and not self.pickup_improving(previous,delta):
                    raise VisualRetry("抓笔修正未收敛，已停稳，可重新定位")
                previous=delta
                xy=current[:2]+delta*min(1.,4./error)
            elif offset is not None:
                xy=current[:2]
            else:
                raise VisualRetry("笔身与当前开度尚不能确认捕获，请重新对准")
            self.report("markerRetrieve","抓笔位置小步修正",
                        f"第 {attempt+1}/{attempts} 次 · 横向偏差 {error:.1f} mm",.24)
            retry=replace(step,name="从实测位置修正下探",grip_mm=tuple(np.r_[xy,goal[2]]))
            arrived=self.descend_pickup(retry,correction_move=True)
        raise VisualRetry(f"抓笔已复核 {attempts} 次，笔身尚未进入可夹范围")

    def choose_lift_goal(self, state, step):
        from wrist import grip, tool

        q=self.angles(state)
        origin=grip(q)
        rotation=tool(q)[:3,:3]
        if self.payload_on_support:
            self.anchor_supported_payload(q)
        rate=state["buffered_rate_hz"]
        peak=requested_peak(self.feed,state["stream_cap"],contact=True)
        gap=state["gripper"]["opening"]*81+1.6
        last=None
        for rise in (100.,90.,80.,70.,60.):
            self.poll()
            goal=origin+[0.,0.,rise]
            try:
                target=self.solve_grip_reference(goal,rotation,q)
                self.validate_leg(q,target,rate=rate,peak=peak,gap=gap,phase=step)
            except (CannotRoute,PayloadFloorBlocked) as exc:
                last=exc
                self.log.note("marker_lift_height_rejected",rise_mm=rise,reason=str(exc))
                continue
            self.log.note("marker_lift_height_selected",rise_mm=rise)
            return origin,goal
        raise CannotRoute(f"当前持笔姿态的直线上抬均未通过预检：{last}")

    def lift(self, step):
        """Choose the largest checked rise before sending one target."""
        from wrist import grip
        origin,goal=self.choose_lift_goal(self.state(),step)
        requested=float(goal[2]-origin[2])
        self.report("markerRetrieve","持笔直线上抬",f"已预检 {requested:.0f} mm · 单次目标",.32)
        self.move(step,lift_goal=goal)
        _,_,state=self.frames()
        state=self.verify_holding(state,"取出后未确认持续夹持")
        measured=grip(self.angles(state))
        rise=float(measured[2]-origin[2])
        self.log.note("marker_lift_feedback",measured_rise_mm=rise,requested_rise_mm=requested,
                      attempt=0,gripper_opening=state["gripper"]["opening"])
        if rise < .8*requested:
            raise VisualRetry(f"持笔已停稳，实测上升 {rise:.1f} mm，未达到所选上抬行程")
        self.log.note("marker_lift_verified",rise_mm=rise,gripper_opening=state["gripper"]["opening"])
        self.report("markerRetrieve","已抬笔",f"实测上升 {rise:.1f} mm",.38)

    def lift_existing_grip(self):
        state = self.state()
        state = self.verify_holding(state, "未确认持笔，请先核对夹爪状态")
        self.loaded = True
        self.marker_visibility(False)
        self.record_closure_pose(self.angles(state))
        self.report("markerRetrieve", "已持笔 · 竖直抬升 100 mm", "", .25)
        self.lift(Step("已持笔 · 竖直抬升 100 mm", "retrieve", "separation_confirmed", (), ()))
        return self.writes

    def plan_dot_group(self, stages):
        """Prove a checked single-target sequence while the pen is still high."""
        from .marker_dot_pose import aim_tip, dot_postures

        state=self.state()
        current=self.angles(state)
        rate=state["buffered_rate_hz"]
        jaw_gap=state["gripper"]["opening"]*81+1.6
        circle=(stages[2].paper_mm or stages[2].tip_mm)[:2]
        if self.held_rotation is None:
            raise VisualRetry("未记录持笔腕姿，跳过纸圈")
        error=None
        for tilt in (0.,20.,35.,48.):
            self.poll()
            rotation=dot_postures(self.held_rotation,self.tip_local,self.rear_local,tilt)
            planned=tuple(aim_tip(step,rotation,self.tip_local,circle) for step in stages)
            q=current.copy()
            try:
                for step in planned:
                    peak=requested_peak(self.feed,state["stream_cap"],
                                        contact=step.evidence in ("dual_camera_center_confirmed","trial_dot_arrived"))
                    ref=self.height_reference(step,rotation,q)
                    _,trace=self.validate_leg(q,ref,rate=rate,peak=peak,gap=jaw_gap,phase=step)
                    q=trace[-1]
            except (CannotRoute,PayloadFloorBlocked) as exc:
                error=exc
                self.log.note("marker_dot_pose_rejected",tilt_deg=tilt,reason=str(exc))
                continue
            self.log.note("marker_dot_pose_selected",tilt_deg=tilt)
            return planned
        raise VisualRetry(f"没有通过单步预检的点纸腕姿：{error}")

    def enter_ready_pose(self, state):
        from wrist import grip, tool

        q=self.angles(state)
        configured=self.scene.get("ready_joints_deg")
        if configured is None:
            return q
        ready=np.asarray(configured,dtype=float)
        if ready.shape!=(7,) or not np.isfinite(ready).all():
            raise ValueError("固定准备位关节数据无效")
        if np.max(abs(q-ready))<2.:
            return q
        peak=requested_peak(self.feed,state["stream_cap"],contact=False)
        rate=state["buffered_rate_hz"]
        gap=state["gripper"]["opening"]*81+1.6
        stages=[]
        try:
            self.validate_leg(q,ready,rate=rate,peak=peak,gap=gap)
        except CannotRoute as direct:
            current=grip(q)
            rotation=tool(q)[:3,:3]
            # If the direct route is blocked, rise in place into free space
            # only when both legs have passed before any goal is sent.
            if current[2]>=230.:
                raise CannotRoute(f"当前起姿到固定准备位未通过：{direct}") from direct
            for z in (205.,230.,255.):
                if z<=current[2]+15.:
                    continue
                try:
                    via=self.solve_grip_reference(np.r_[current[:2],z],rotation,q)
                    _,trace=self.validate_leg(q,via,rate=rate,peak=peak,gap=gap)
                    self.validate_leg(trace[-1],ready,rate=rate,peak=peak,gap=gap)
                except CannotRoute:
                    continue
                stages.append(via)
                break
            else:
                raise CannotRoute(f"从当前起姿无法沿已检查路径去固定准备位：{direct}") from direct
        stages.append(ready)
        self.report("markerLocate","先到固定准备位",f"{len(stages)} 段已预检 · 每段一条绝对目标",.02)
        for target in stages:
            self.move(start_pose=target)
        _,_,settled=self.frames()
        result=self.angles(settled)
        self.log.note("marker_ready_pose",reference_deg=ready,measured_deg=result,goals=len(stages))
        return result

    def run(self):
        self.report("markerLocate", "全局识别纸面和笔杆", "", 0.)
        initial = self.state()
        gripper=initial["gripper"]
        if gripper["grasping"] or gripper["torque_limited"] or self.grip_load_evidence(gripper):
            self.loaded=True
            raise RuntimeError("当前夹爪仍有持笔反馈，请先放回并松爪")
        original=self.enter_ready_pose(initial)
        self.marker_visibility(True)
        def look(global_frame, _, state):
            scene = marker_from_global(global_frame,self.scene)
            try:
                scene.update(locate(global_frame,self.scene,marker_required=False,need_four=False))
            except ValueError:
                if self.scene.get("dot_selection")!="largest":
                    raise
                scene.update({side:dict(self.scene[side],centers_px=[])
                              for side in ("left","right")})
                scene["circle_boxes_px"]=[]
            return scene
        self.scene.update(self.reacquire(look, code="markerLocate", label="重看纸面和笔杆"))
        upright = self.scene.get("presentation") == "upright"
        require(upright, "当前真机入口使用竖直记号笔")
        lower,upper=supported_rod(self.scene,self.cal)
        tilted=bool(self.scene.get("fit_marker_axis"))
        if tilted:
            self.pickup_fraction=marker_grip_fraction(self.scene,lower,upper)
            self.rod=(lower,upper)
        initial_plan = self.choose_pickup(original)
        self.report("markerRetrieve","接近前张开夹爪",f"目标开度 {self.pickup_opening:.0%}",.03)
        self.jaw(self.pickup_opening)
        self.report("markerWrist", "移到笔杆观察位", "", .05)
        self.move(initial_plan[0])
        pickup_offset = self.align_pickup(initial_plan[0],upper)
        self.scene["upright_correction_mm"] = pickup_offset
        if tilted:
            self.rod=(lower,upper+np.r_[pickup_offset,0.])
        steps = plan(self.scene)
        cycle = MarkerCycle(steps)
        cycle.confirm(0, "wrist_pose_confirmed")
        correction = np.zeros(3)
        previous = None
        coarse_circle = None
        return_offset = np.zeros(2)
        cap_nominal = lower + np.r_[np.zeros(2) if tilted else pickup_offset,0.]
        dot_moves={}
        while cycle.current is not None:
            step = cycle.current
            evidence = step.evidence
            if evidence=="circle_overhead_confirmed" and self.loaded:
                self.report("markerDots","预检单步点纸腕姿","",cycle.index / len(steps))
                try:
                    sequence=self.plan_dot_group(steps[cycle.index:cycle.index+4])
                except VisualRetry as error:
                    self.skipped_dot=True
                    self.log.note("marker_dot_skipped_before_transfer",reason=str(error))
                    self.report("markerDots","本轮点纸路线未通过，继续归位",str(error),.70)
                    cycle.skip_unreachable_circle()
                    continue
                dot_moves.update((cycle.index+i,point) for i,point in enumerate(sequence))
            if cycle.index in dot_moves:
                step=dot_moves[cycle.index]
            elif tilted and self.loaded and self.held_rotation is not None:
                step = replace(step,rotation=tuple(map(tuple,self.held_rotation)))
            self.poll()
            self.report("marker" + step.stage.capitalize(), step.name, "真机", cycle.index / len(steps))
            if evidence == "arrived" and step.stage == "retrieve":
                self.pickup_from_actual_pose(step, upper, pickup_offset)
            elif evidence == "grip_confirmed":
                self.jaw(self.station["close_fraction"], closing=True)
                self.loaded = True
                self.record_closure_pose(self.angles(self.state()))
            elif evidence == "separation_confirmed":
                self.lift(step)
            elif evidence == "released_confirmed":
                self.jaw(self.station["open_fraction"])
                self.loaded = False
                self.marker_visibility(True)
            else:
                if evidence == "dual_camera_center_confirmed":
                    z = step.grip_mm[2]
                    original_center=step.paper_mm or step.tip_mm
                    coarse_delta=coarse_circle[:2]-np.asarray(original_center[:2])
                    step = replace(step,grip_mm=tuple(np.r_[np.asarray(step.grip_mm[:2])+coarse_delta,z]),
                                   tip_mm=tuple(np.r_[coarse_circle[:2],step.tip_mm[2]]))
                if evidence == "trial_dot_arrived":
                    center = np.asarray(step.tip_mm) + correction
                    step = replace(step, grip_mm=tuple(np.asarray(step.grip_mm) + correction),
                                   tip_mm=tuple(center))
                if evidence in ("cap_entry_arrived","seated_confirmed") or (step.stage == "verify" and evidence == "arrived"):
                    move_offset = np.r_[return_offset,0.]
                    updated_tip = None if step.tip_mm is None else tuple(np.asarray(step.tip_mm)+move_offset)
                    step = replace(step,grip_mm=tuple(np.asarray(step.grip_mm)+move_offset),tip_mm=updated_tip)
                try:
                    self.move(step)
                except (CannotRoute,PayloadFloorBlocked) as error:
                    if evidence!="trial_dot_arrived":
                        raise
                    self.skipped_dot=True
                    previous=None
                    self.log.note("marker_dot_skipped",reason=str(error))
                    self.report("markerDots","下放预检未通过，抬笔后继续归位",str(error),.72)
                    cycle.skip_dot_descent()
                    continue
            if evidence == "circle_overhead_confirmed":
                image, _, _ = self.frames()
                drop = steps[cycle.index+2]
                coarse_circle = self.refresh_circle_coarse(image,np.asarray(drop.paper_mm or drop.tip_mm))
                self.log.note("marker_circle_approach", circle_mm=coarse_circle,
                              review_grip_z_mm=steps[cycle.index+1].grip_mm[2])
            if evidence == "dual_camera_center_confirmed":
                upcoming = dot_moves.get(cycle.index+1,steps[cycle.index+1])
                try:
                    refined_center, grip_target = self.align_circle(step, coarse_circle)
                except VisualRetry as error:
                    self.skipped_dot = True
                    self.log.note("marker_dot_skipped", reason=str(error))
                    self.report("markerDots","圈心未确认，抬笔后进入归位",str(error),.72)
                    cycle.skip_unconfirmed_dot()
                    continue
                correction = np.r_[grip_target - np.asarray(upcoming.grip_mm[:2]),0.]
                previous = refined_center
            if evidence == "arrived" and step.stage == "dots" and "抬笔" in step.name:
                a, _, s = self.frames()
                self.verify_holding(s, "抬笔时未确认仍在夹持")
                if previous is not None:
                    self.log.note("marker_trial_dot", center_mm=previous, grip_z_mm=self.scene["dot_grip_z_mm"],
                                  ink_verified=False)
                    self.dotted += 1
                previous = None
            if evidence == "return_alignment_confirmed":
                return_offset = self.align_return(step,cap_nominal)
            if evidence == "seated_confirmed":
                _, _, s = self.frames()
                self.verify_holding(s, "归位期间未能复核持续夹持")
            cycle.confirm(cycle.index, evidence)
        final_samples = [marker_from_global(self.frames()[0], self.scene) for _ in range(3)]
        final = {k: np.median([sample[k] for sample in final_samples], axis=0)
                 for k in ("tip_px", "rear_px")}
        tip_error = np.linalg.norm(np.array(final["tip_px"]) - self.global_uv(cap_nominal))
        rear_error = np.linalg.norm(np.array(final["rear_px"]) - self.global_uv(self.rod[1] + np.r_[return_offset,0.] if tilted else upper + np.r_[pickup_offset+return_offset,0.]))
        if max(tip_error, rear_error) > 7.:
            raise VisualRetry("松爪后视觉未确认回到原区域")
        self.move(start_pose=original)
        return self.writes
