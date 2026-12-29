"""Binding of the original observation/grasp workflow to native TCP goals."""
import os
from dataclasses import dataclass
import time
from collections import deque
import numpy as np
from hardware import temperatures,CameraFault,healthy, FeedbackError,StopRequest, stamps
from drive import require,qdeg,cmddeg,diff
from motion import DelayedFeedback,Motion,NoArrival,Progress,timing_points,wait_motion_feedback
from phase_rules import LOADED
from . import arrival
from .live_bin import MovingRim
from .protection import PAPER_JAW_OPENING, limits as user_limits
from .cartesian_pacing import (PickupRegionMiss,SettledMiss,CheckedPath, arrived, pose_match,hold_measured,
    predict_native_leg,observed_rate,timing_sensitivity,automatic_plan,CannotRoute,trace_distance,tcp_only)
from .cartesian_trajectory import (
    CartesianTrajectory, FREE_SPACE_PHASES, PAPER_DESCENT_MAX_TOTAL_MM, PAPER_DESCENT_MAX_UPDATES,
)
from geometry import battery_drop_ready,battery_pick_ready, segment, wall, finger_gap,shape_distance,OBS,pointcloud, filtered_cloud, verify_segment, verify_paper_trace, yawbox

BATTERY_READY_DEG = np.array([54.14279277,56.68328763,14.31706938,55.12541539,
                              .56035272,-21.77468805,.46982539])
READY_PHASES = ("ready_raise", "ready_transit")
BATTERY_PARK_TOLERANCE = arrival.Tolerance(40.,12.)


@dataclass
class _LegTarget:
    """State and arrival callbacks share only their own leg's trimmed reference."""
    value: np.ndarray

    def current(self):
        return self.value


class CartesianMotion(Motion):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.arm=self.ctrl.arm
        from .kinematics import ArmKinematics
        self.kin=ArmKinematics.from_config(self.arm.config)
        self.hints={}
        self.paper_camera_eye=getattr(self.cam,"eye",None)
        self.continuous_cartesian = os.getenv("R1_CARTESIAN_EXECUTOR", "r6") != "legacy"
        self.prepared_transfer = None
        self.pick_handoff = self.kind == "battery" and os.getenv("R1_PICK_HANDOFF", "continuous") != "legacy"
        self.pick_still_window = deque() if self.pick_handoff else None
        self.pick_wrist = None
        self.pick_descent = None

    def wait_paper_checkpoint(self, *, check_grip=None, hold=False, notice=True):
        """Wait without actuator writes until the original live lease is healthy."""
        if notice:
            self.notify("confirm","核对实测停稳反馈","确认后从实测姿态继续本轮")
        previous=None
        anchor=None
        consecutive=0
        state=None
        deadline=time.monotonic()+5.
        while consecutive<3:
            if time.monotonic()>=deadline:
                raise FeedbackError("未在恢复时限内确认驱动反馈和停稳姿态")
            if self.stop.wait(0.):
                raise StopRequest("已停止本轮")
            if state is not None:
                wait_motion_feedback(self,state,.045)
                if self.stop.wait(0.):
                    raise StopRequest("已停止本轮")
            state=self.ctrl.state()
            if state.get("fault") or state.get("stop_unconfirmed") or state.get("stream_blocked"):
                raise FeedbackError(state.get("fault") or "驱动保护或停止状态未确认")
            if not state.get("connected") or state.get("stale_channels"):
                previous=anchor=None
                consecutive=0
                continue
            if state.get("mode")!="cartesian":
                raise FeedbackError("原笛卡尔会话已退出，不能自动接续")
            if self.cam.epoch!=self.epoch:
                original_eye=getattr(self,"paper_camera_eye",None)
                if original_eye is None or self.cam.eye!=original_eye or self.cam.shutdown.is_set():
                    raise CameraFault("标定对应的相机会话已变化")
                if hold:
                    hold_measured(self.arm)
                    hold=False
                if state.get("motion_active") or state.get("cartesian_trajectory_active"):
                    previous=anchor=None
                    consecutive=0
                    continue
                epoch=self.cam.epoch
                try:
                    scene,wrist=self.cam.wait_frames(epoch,timeout=.065,stop=self.stop)
                except CameraFault:
                    continue
                if scene is None or wrist is None or self.cam.eye!=original_eye or self.cam.epoch!=epoch:
                    continue
                self.epoch=epoch
                self.reset_pick_evidence()
                self.log.note("paper_camera_feedback_recovered",epoch=epoch)
                previous=anchor=None
                consecutive=0
            try:
                self.poll()
            except CameraFault:
                previous=anchor=None
                consecutive=0
                continue
            if hold:
                hold_measured(self.arm)
                hold=False
                continue
            if state.get("motion_active") or state.get("cartesian_trajectory_active"):
                previous=anchor=None
                consecutive=0
                continue
            tracking=np.array([1.25,user_limits["j2"],1.25,1.25,1.25,1.25,1.25])
            healthy(state,modes=("cartesian",),tracking=tracking,native_cartesian=True)
            if check_grip:
                check_grip(state["gripper"])
            from drive import speeds
            if np.max(np.abs(speeds(state)))>=user_limits["still"]:
                previous=anchor=None
                consecutive=0
                continue
            current=stamps(state)
            if previous is not None and np.any(current<=previous):
                continue
            measured=qdeg(state)
            if anchor is None or diff(measured,anchor)>.075:
                anchor=measured
                consecutive=0
            previous=current
            consecutive+=1
        from motion import Monitor
        self.monitor=Monitor()
        self.monitor.accept(state,modes=("cartesian",),tracking=tracking,native_cartesian=True)
        self.remember_paper_checkpoint(state)
        self.log.note("paper_checkpoint_restored",measured_deg=measured,samples=consecutive)
        return state

    def prefetch_pick_descent(self, task):
        worker = getattr(self, "planner_worker", None)
        if self.pick_handoff and worker is not None and getattr(self.cam, "rgb_only", False):
            if self.pick_descent is not None:
                self.pick_descent[2].cancel()
            try:
                self.pick_descent = task, task.descend, worker.prefetch_descent(task)
            except RuntimeError as exc:
                self.log.note("pick_descent_prefetch_unavailable", reason=str(exc))

    def pick_descent_ready(self, task):
        prepared = getattr(self, "pick_descent", None)
        self.pick_descent = None
        if prepared is None:
            return False
        prior, path, future = prepared
        if prior is not task or path is not task.descend or not future.done():
            future.cancel()
            return False
        try:
            return future.result() is True
        except Exception as exc:
            self.log.note("pick_descent_prefetch_unavailable", reason=str(exc))
            return False

    def jaw(self, goal, force, *, purpose, expect=None, vision=None, settled=None):
        try:
            return super().jaw(goal, force, purpose=purpose, expect=expect, vision=vision,
                               settled=settled)
        except BaseException:
            if purpose=="close" and (getattr(self,"pick_handoff",False) or
                                     getattr(self,"paper_cycle",False)):
                self.arm.cancel_battery_close()
            raise

    def watch_pick_wrist(self, kind, detect):
        self.close_pick_wrist()
        if self.pick_handoff and getattr(self.cam, "rgb_only", False):
            from .pick_handoff import WristLookahead
            self.pick_wrist = WristLookahead(kind, detect, user_limits["still"])

    def close_pick_wrist(self):
        if self.pick_wrist is not None:
            self.pick_wrist.close()
            self.pick_wrist = None

    def pick_wrist_evidence(self, kind, convert):
        wrist = getattr(self, "pick_wrist", None)
        if wrist is None or wrist.kind != kind:
            return []
        state = self.state()
        return wrist.evidence(state, convert)

    def reset_pick_evidence(self):
        self.paper_checkpoint=None
        window = getattr(self, "pick_still_window", None)
        if window is not None:
            window.clear()
        wrist = getattr(self, "pick_wrist", None)
        if wrist is not None:
            wrist.reset()

    def supports_free_trajectory(self, label):
        return (getattr(self, "continuous_cartesian", False) and label in FREE_SPACE_PHASES
                and hasattr(self.ctrl, "cartesian_trajectory"))

    def prefetch_transfer(self, task):
        worker = getattr(self, "planner_worker", None)
        if (not self.supports_free_trajectory("transfer") or worker is None
                or not getattr(self.cam, "rgb_only", False) or task.kind != "battery" or task.carry is None):
            return
        points = CheckedPath(self.kin, task.carry).q
        if self.prepared_transfer is not None:
            self.prepared_transfer[2].cancel()
        started = time.monotonic()
        try:
            future = worker.prefetch_transfer(points, task, self.arm.config.workspace_min_z_m)
        except RuntimeError as exc:
            self.log.note("transfer_prefetch_rejected", reason=str(exc))
            return
        self.prepared_transfer = (task, task.carry, future, started)
        self.log.note("transfer_prefetch_started")

    def _validate_trajectory(self, trace, validate):
        floor = self.arm.config.workspace_min_z_m
        for q in np.radians(trace):
            if tcp_only(self.kin, q)[0][2] < floor:
                raise CannotRoute("连续轨迹低于当前工作区底面")
        return validate(trace, dense=True)

    def _trim_paper_descent(self, route, state, request, validate):
        elapsed=route.elapsed
        if len(route.landing_trims)>=PAPER_DESCENT_MAX_UPDATES or self.paper_descent_trim_budget<.40 or (
                route.transition_time is not None and route.transition_mode!="passed"):
            return False
        # Vision runs from the initial motion snapshots onward. Keep a
        # future splice for validation while admitting short downstrokes.
        begin=elapsed+.12
        end=.89*route.duration
        if end-begin<.18:
            self.paper_descent_trim_status["timing_window_closed"]=True
            return False
        goal=np.degrees(route.goal)
        suggested=request(state,goal,self.paper_descent_trim_budget)
        if suggested is None:
            return False
        self.paper_descent_trim_status["candidate_ready"]=True
        new_goal,correction=suggested
        new_goal=np.radians(new_goal)
        trim=(begin,end,new_goal-route.goal)
        times=np.linspace(begin,route.duration,111)
        trace=np.array([route.position(t)+route.landing_delta(t,trim) for t in times])
        try:
            self._validate_trajectory(np.degrees(trace),validate)
        except (ValueError,RuntimeError):
            self.poll()
            self.paper_descent_trim_status["validation_rejected"]=True
            return False
        target=self.kin.fk(new_goal)
        if self.arm.trim_paper_descent(route,trim,new_goal,target):
            prior=self.paper_descent_trim_xy
            self.paper_descent_trim_xy=correction.copy() if prior is None else prior+correction
            self.paper_descent_trim_budget=max(0.,self.paper_descent_trim_budget-float(np.linalg.norm(correction)))
            count=len(route.landing_trims)
            self.paper_descent_trim_status["updates_applied"]=count
            total=PAPER_DESCENT_MAX_TOTAL_MM-self.paper_descent_trim_budget
            self.log.note("paper_descent_trim_applied", correction_mm=correction,
                          update=count,total_mm=total,net_xy_mm=self.paper_descent_trim_xy)
            if callable(getattr(self,"notify",None)):
                self.notify("transfer",f"下降中横向修正 {count}/{PAPER_DESCENT_MAX_UPDATES}",
                            f"累计修正 {total:.1f} / {PAPER_DESCENT_MAX_TOTAL_MM:g} mm")
            return True
        self.paper_descent_trim_status["splice_passed"]=True
        return False

    def _continuous_plan(self, label, native, checked, points, task, load, opening,
                         cloud, measured, command, max_speed, thresholds, *, prechecked=False):
        paper = task.box.get("paper_ring",False)
        base_speed = (.31 if paper else .207) if label == "lift" else (.48 if paper else .36)
        if paper and label == "ready_raise":
            base_speed = .54
        elif paper and label == "lift":
            base_speed = .38
        elif paper and label == "lower" and not getattr(checked,"has_transition",False):
            base_speed = .54
        elif paper and (label == "approach" or (label == "transfer" and
                getattr(self, "paper_drop_position_mm", None) is None)):
            base_speed = .56
        elif paper and getattr(self, "paper_simple_descent", False):
            base_speed = .39
        nominal = min(max_speed, base_speed * self.feed / 2. if self.feed <= 2. else
                      base_speed + (max_speed - base_speed) * (self.feed - 2.) / 3.)
        vertical=paper and (label=="lift" or getattr(self,"paper_drop_position_mm",None) is not None
                            or getattr(self,"paper_reverse_exit",False))
        route = CartesianTrajectory.build(points, command, measured, nominal, thresholds,
                                          smooth_pacing=vertical or paper,jerk_continuous=paper,
                                          local_retiming=paper,rolling_rejoin=paper)
        validate = self._path_validator(label, native, checked, task, load, opening, cloud)
        # A prefetched RGB result covers the fixed portion of this exact route.
        # Only the live-start correction changes the already checked sweep.
        criteria = {}
        sweep_opening=getattr(self,"paper_prepare_sweep",None)
        for trace in route.validation_paths(prefix_only=prechecked and sweep_opening is None):
            self.poll()
            if sweep_opening is not None:
                progress=np.linspace(0.,1.,len(trace))
                def checked_curve(u, *, grid=progress, points=trace):
                    return np.array([np.interp(u, grid, v) for v in points.T])
                for width in np.linspace(*sweep_opening,5):
                    self.poll()
                    try:
                        verify_segment(checked_curve,width*81.+1.6,task.env,"预张爪重叠包络",
                                       task=task,allow_target=True,count=97)
                    except (ValueError,RuntimeError) as error:
                        raise CannotRoute(str(error)) from error
            for key, value in self._validate_trajectory(trace, validate).items():
                criteria[key] = min(value, criteria.get(key, float("inf")))
        if label == "transfer" and load is not None and load.kind == "battery" and not task.box.get("paper_ring") and not battery_drop_ready(load, points[-1]):
            raise CannotRoute("连续转运终点不在桶口范围内")
        return route, criteria

    def _detour_plan(self, checked, build, *context):
        from .preview_worker import calculate_detour

        offsets = ((45., 0.), (-45., 0.), (0., 45.), (75., 18.), (-75., 18.))
        worker = getattr(self, "planner_worker", None)

        def local_candidates():
            for offset in offsets:
                self.poll()
                points = calculate_detour(checked.q, offset)
                if points is not None:
                    try:
                        route, criteria = build(points)
                    except CannotRoute:
                        pass
                    else:
                        yield route, criteria, points
                        continue
                yield None

        candidates = (local_candidates() if worker is None else
                      worker.detours(self, checked.q, offsets, *context))
        best = None
        try:
            for offset, result in zip(offsets, candidates):
                self.poll()
                if result is None:
                    continue
                route, criteria, points = result
                clearance = min((criteria.get(key, 40.) for key in ("self", "desk", "left", "other")), default=40.)
                travel = float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
                score = route.duration + .004 * travel - .008 * min(40., clearance)
                if best is None or score < best[0]:
                    best = score, offset, route, points
        finally:
            candidates.close()
        if best is None:
            return None
        _, offset, route, points = best
        self.log.note("cartesian_detour_selected", offset_mm=offset, duration_s=route.duration)
        return route, points

    def _view_tolerance(self,reference=None,phase=None):
        limits=arrival.load()
        drop_position=getattr(self,"paper_drop_position_mm",None)
        if phase=="transfer" and drop_position is not None:
            return arrival.Tolerance(min(drop_position,limits.position_mm),limits.rotation_deg)
        task=getattr(self,"task_geometry",None)
        hover=getattr(task,"hover",None)
        park=getattr(task,"park",None)
        at_hover=reference is not None and hover is not None and diff(reference,hover)<.025
        at_park=reference is not None and park is not None and diff(reference,park)<.025
        if getattr(self,"kind",None)=="battery" and (phase in ("park","return","return_empty") or at_park):
            return BATTERY_PARK_TOLERANCE
        if getattr(self,"kind",None)=="battery" and (phase in ("approach","wrist_refine") or at_hover):
            return arrival.Tolerance(limits.position_mm,max(4.,limits.rotation_deg))
        return limits

    def _anchor_result(self,state,reference,phase=None):
        measured,command=qdeg(state),cmddeg(state)
        reference=np.asarray(reference,float)
        limits=self._view_tolerance(reference=reference,phase=phase)
        a,b={},{}
        held=getattr(self,"manual_anchor",None)
        # Only a stationary, no-write handoff has two references. Keep
        # checking each against its own baseline until a new TCP dispatch.
        pair=held is not None and diff(reference,held[0])<1.e-6
        command_ref=held[1] if pair else reference
        actual_ok=pose_match(self.kin,measured,reference,limits,a,False)
        command_ok=pose_match(self.kin,command,command_ref,limits,b,False)
        if pair:
            command_ok=command_ok and diff(command,command_ref)<.04
        return actual_ok and command_ok,dict(manual=pair,measured=a,command=b,
                    actual_deg=measured,command_deg=command,reference_deg=reference,
                    command_reference_deg=command_ref)

    def anchor_match(self,state,reference,legacy_tolerance):
        return self._anchor_result(state,reference)[0]

    def state(self,**kwargs):
        kwargs.setdefault("modes",("cartesian",))
        tracking=np.broadcast_to(np.asarray(kwargs.get("tracking",1.25),dtype=float),(7,)).copy()
        tracking[1]=user_limits["j2"]
        kwargs["tracking"]=tracking
        kwargs["native_cartesian"]=True
        try:
            state=super().state(**kwargs)
        except StopRequest:
            raise
        except (FeedbackError,CameraFault) as exc:
            if not getattr(self,"paper_cycle",False) or kwargs.get("moving"):
                raise
            raw=self.ctrl.state()
            transient=(isinstance(exc,(DelayedFeedback,CameraFault)) or not raw.get("connected")
                       or bool(raw.get("stale_channels")))
            if not transient or raw.get("fault") or raw.get("stop_unconfirmed") or raw.get("stream_blocked"):
                raise
            state=self.wait_paper_checkpoint(check_grip=None)
        wrist = getattr(self, "pick_wrist", None)
        if wrist is not None:
            wrist.offer(self.cam.wrist_now(), state)
        capture=getattr(self,"paper_wrist_capture",None)
        if capture is not None:
            capture(state)
        source_capture=getattr(self,"paper_source_capture",None)
        if source_capture is not None:
            source_capture(state)
        return state

    def gate(self,phase,a):
        if a.get("mode")!="cartesian" or a.get("driver_tracking_active") is not True:
            return super().gate(phase,a)
        self.poll()
        temperatures(a,reserve=2)

    def stable(self,phase=None,*,expect=None,mode="cartesian",seconds=.60,timeout=3.,check_grip=None):
        s=super().stable(phase,expect=None,mode=mode,seconds=seconds,timeout=timeout,check_grip=check_grip)
        if expect is not None and self.kind!="battery":
            ok,detail=self._anchor_result(s,expect,phase)
            if not ok:
                self.log.note("anchor_mismatch",**detail)
                a,b=detail["measured"],detail["command"]
                if b["within"] and phase in ("approach","wrist_refine","lower","test_lift","lift","transfer","return","return_empty","back_out"):
                    raise SettledMiss("实测末端未到位 %.2f mm / %.2f°" % (a["position_mm"],a["rotation_deg"]))
                raise FeedbackError("交接未通过，实测偏差 %.2f mm / %.2f°，指令偏差 %.2f mm / %.2f°" %
                    (a["position_mm"],a["rotation_deg"],b["position_mm"],b["rotation_deg"]))
        return s

    def at_frame(self,pair,state):
        """Match the arm mask to host RGB receive time, not the next poll."""
        ns=getattr(pair,"meta",{}).get("received",getattr(pair,"ns",None))
        ring=getattr(self.arm,"_cycle_log",None)
        if ns is None or ring is None:return state
        angles=ring.arm_pose_at(ns)
        if angles is None:return state
        return dict(state,joints=[dict(j,q_rad=q) for j,q in zip(state["joints"],angles,strict=True)])

    def image_pair(self):
        pair=self.cam.pair_now()
        if pair is None:
            self.poll()
            pair=self.cam.pair_now()
        if pair is None:
            raise CameraFault("等待新鲜全局图像，本段未继续")
        return pair

    def enable(self,base,view):
        a=self.stable(mode=base["mode"],seconds=.32)
        require(diff(qdeg(a),qdeg(base))<.12,"启动前起姿改变")
        self.poll()
        enabled=self.ctrl.mode("cartesian")
        self.enable_pose=qdeg(enabled).copy()
        start=time.monotonic()
        while time.monotonic()-start<3.:
            self.stop.wait(.03)
            b=self.state(starting=True,tracking=1.95)
            require(diff(qdeg(b),qdeg(a))<1.0,"原位使能后姿态偏移")
            if all(j["mode"]==1 for j in b["joints"]) and time.monotonic()-start>.5:
                s=self.stable(expect=qdeg(a))
                self.armed=True
                return s
        raise FeedbackError("原位笛卡尔使能未确认")

    def set_task_geometry(self,task):
        self.task_geometry=task

    def uses_continuous_path(self,label,task):
        if task is None:
            return False
        paper=getattr(task,"box",{}).get("paper_ring",False)
        return (self.supports_free_trajectory(label)
                or (label=="lift" and getattr(self,"pick_rise_watch",None) is not None)
                or (paper and (label=="lower" or getattr(self,"paper_reverse_exit",False))))

    def segment(self,label,path,*,load=None,progress=None,check=None):
        native="approach" if label=="wrist_refine" else label
        probe=self.state(tracking=2.35 if native in LOADED else 1.5)
        rate=probe["buffered_rate_hz"]; peak=probe["stream_cap"]
        task=getattr(self,"task_geometry",None)
        deadline=30.*max(1.,1./self.feed)
        if getattr(task,"box",{}).get("paper_ring",False) and self.uses_continuous_path(label,task):
            # This route is generated and checked from the live origin by
            # the Cartesian executor. It never enters a buffered phase.
            envelope=np.radians([path(0.),path(1.)])
        else:
            envelope=timing_points(path,"upright" if label in READY_PHASES else native,
                                   self.kind,max(1.,self.feed),rate,peak)
            deadline=max(deadline,min(104.,4.*len(envelope)/rate+6.))
        quality=Progress(self.kind,native,envelope)
        rate=observed_rate(self.arm,rate)
        original=peak/self.arm.config.max_joint_speed_rad_s
        try:
            return self._execute(label,path,load,progress,check,native,rate,peak,deadline,quality)
        finally:
            if self.arm.state_dict()["stream_cap"]!=peak:
                self.arm.set_speed_scale(original)

    def _execute(self,label,path,load,progress,check,native,rate,peak,deadline,quality):
        phase_started = time.monotonic()
        checked=CheckedPath(self.kin,path)
        start,dest=checked.q[0],checked.q[-1]
        task=getattr(self,"task_geometry",None)
        paper=getattr(task,"box",{}).get("paper_ring",False)
        handoff=self.paper_handoff if paper else self.stable
        try:
            a=handoff(native,expect=start,seconds=.17 if paper else .25,check_grip=check)
        except NoArrival:
            if not paper:
                raise
            # No command has been issued. Let the original drive settle
            # and rebuild the plan from that measured state.
            a=self.wait_paper_checkpoint(check_grip=check)
        self.gate(native,a)
        if np.max(np.ptp(checked.q,axis=0))<.025 and self.anchor_match(a,dest,.04):
            self.log.note("cartesian_already_at_goal",phase=label,target_writes=0)
            return a
        wrist_only=getattr(self,"wrist_only",False)
        frame_started = time.monotonic()
        snap=None if wrist_only else self.image_pair()
        frame_seconds = time.monotonic() - frame_started
        initial_jaw=a["gripper"]
        rgb=getattr(self.cam,"rgb_only",False)
        if wrist_only and not rgb:raise CameraFault("腕部独立定位只适用于彩色模式")
        if rgb and (self.kind!="battery" or (not wrist_only and snap.meta.get("rgb_only") is not True)):
            raise CameraFault("彩色模式与任务不符")
        cloud=None if task is None or rgb else pointcloud(snap.image,snap.depth,qdeg(a),initial_jaw["opening"])
        with self.arm._lock:
            origin=np.degrees(self.arm._q_cmd.copy())
        battery=task is not None and task.kind=="battery"
        validate_from_live=self._path_validator(label,native,checked,task,load,initial_jaw["opening"],cloud) if battery else None
        if label in READY_PHASES and not battery:
            self._plan(label,native,path,checked,qdeg(a),task,load,initial_jaw["opening"],
                       cloud,rate,peak,deadline,quality.thresholds,False)
        planning_started = time.monotonic()
        transition=getattr(path,"paper_transition",None) if paper else None
        route = None
        planned_points = checked.q
        rise_watch = getattr(self, "pick_rise_watch", None) if label == "lift" else None
        continuous=self.uses_continuous_path(label,task)
        prepared = getattr(self, "prepared_transfer", None) if label == "transfer" else None
        prechecked = False
        if prepared is not None:
            self.prepared_transfer = None
            prepared_task, prepared_path, future, started = prepared
            if continuous and cloud is None and prepared_task is task and prepared_path is path and future.done():
                try:
                    prechecked = future.result()
                except Exception as exc:
                    self.log.note("transfer_prefetch_rejected", reason=str(exc))
            else:
                future.cancel()
            self.log.note("transfer_prefetch_result", reused=prechecked,
                          elapsed_s=time.monotonic() - started)

        def build(points, *, prefix=False, measured=None, command=None, opening=None):
            measured = qdeg(a) if measured is None else measured
            command = origin if command is None else command
            opening = initial_jaw["opening"] if opening is None else opening
            planner = getattr(self, "planner_worker", None)
            if planner is not None and task.box.get("paper_ring") and cloud is not None:
                trajectory,criteria=planner.continuous(self,label,native,points,task,load is not None,
                    opening,cloud,measured,command,peak,quality.thresholds,prechecked=prefix,
                    has_transition=checked.has_transition)
            else:
                trajectory,criteria=self._continuous_plan(label,native,checked,points,task,load,
                    opening,cloud,measured,command,peak,quality.thresholds,prechecked=prefix)
            if transition is not None:
                trajectory.guard_transition(*transition)
            return trajectory,criteria

        if continuous:
            try:
                route, _ = build(planned_points, prefix=prechecked)
            except CannotRoute as exc:
                self.log.note("cartesian_curve_rejected", phase=label, reason=str(exc))
                if rise_watch is not None or getattr(self,"paper_blended_motion",False):
                    raise
        if route is None:
            if transition is not None:
                raise CannotRoute("带取出确认的接续轨迹未通过")
            try:
                legs,speed=self._plan(label,native,path,checked,origin,task,load,initial_jaw["opening"],
                                      cloud,rate,peak,deadline,quality.thresholds,True)
            except CannotRoute:
                detour = self._detour_plan(checked, build, label, native, task, load, initial_jaw["opening"],
                    cloud, qdeg(a), origin, peak, quality.thresholds) if continuous else None
                if detour is None:
                    raise
                route, planned_points = detour
                prechecked = False
        if route is not None:
            legs = [(dest, self.kin.fk(route.goal), next(route.validation_paths()))]
            speed = peak
            self.log.note("cartesian_curve_selected",phase=label,duration_s=route.duration,
                          reference_duration_s=route.reference_duration,
                          local_retiming=route.time_warp is not None)
        planning_seconds = time.monotonic() - planning_started
        def check_exit(end):
            if task is None:
                return
            # Recheck the exit from the actual forecast, particularly after
            # a changed wrist estimate or a non-nominal transfer approach.
            if label in ("approach","wrist_refine"):
                self.preview(task,end,cloud,"escape")
                if label=="wrist_refine":self.preview(task,end,cloud,"descent_only")
            elif label=="lower":
                self.preview(task,end,cloud,"withdraw")
            elif label=="transfer" and not task.box.get("paper_ring"):
                self.preview(task,end,cloud,"return")

        try:
            check_exit(legs[-1][2][-1])
        except CannotRoute as exc:
            if route is None or transition is not None:
                raise
            self.log.note("cartesian_curve_exit_rejected", phase=label, reason=str(exc))
            route = None
            legs,speed=self._plan(label,native,path,checked,origin,task,load,initial_jaw["opening"],
                                  cloud,rate,peak,deadline,quality.thresholds,True)
            check_exit(legs[-1][2][-1])
        if len(legs)>getattr(self,"write_budget",3):raise CannotRoute("重新规划超出该动作剩余目标数")
        if speed!=peak:
            self.poll()
            self.arm.set_speed_scale(speed/self.arm.config.max_joint_speed_rad_s,automatic=True)
            self.log.note("phase_speed",phase=label,peak_rad_s=speed)
        battery_drop=label=="transfer" and load is not None and load.kind=="battery" and not paper
        battery_pick=label=="lower" and battery
        for k,(ref,target,expected) in enumerate(legs,1):
            p=self.state(moving=False,tracking=quality.maxerr)
            if route is not None:
                measured = qdeg(p)
                with self.arm._lock:
                    command = np.degrees(self.arm._q_cmd.copy())
                if (np.max(np.abs(np.radians(measured) - route.measured_start)) >= np.radians(.075)
                        or np.max(np.abs(np.radians(command) - route.start)) > 1e-10):
                    route, _ = build(planned_points, prefix=prechecked, measured=measured,
                                     command=command, opening=p["gripper"]["opening"])
            elif battery:
                # Certify this exact TCP goal from both live origins. A
                # previously commanded waypoint is never an admission test.
                ready=None
                if battery_pick and k==len(legs):
                    position_mm=self._view_tolerance().position_mm
                    ready=lambda q, *, mm=position_mm: battery_pick_ready(task,q,mm)
                self._verify_live_leg(
                    ref,target,qdeg(p),cmddeg(p),rate,speed,deadline,validate_from_live,ready=ready,
                )
            else:
                require(diff(cmddeg(p),expected[0])<1.0 and trace_distance(expected,qdeg(p))<=user_limits["path"],
                        "实时起点与路径预测分离，未下发")
            if check:check(p["gripper"])
            trim_request=getattr(self,"paper_descent_trim",None) if route is not None else None
            current_target = _LegTarget(ref)
            def state(*, route=route, trim_request=trim_request, target=current_target):
                b=self.state(moving=True,tracking=quality.maxerr)
                j=b["gripper"]
                require(j["active"]==initial_jaw["active"] and abs(j["goal_opening"]-initial_jaw["goal_opening"])<.002,
                        "夹爪目标在本段改变")
                if getattr(self,"paper_empty_jaw",None) is not None:
                    self.validate_empty_jaw_motion(j)
                if check:check(j)
                if rise_watch is not None:
                    rise_watch(b)
                q=qdeg(b)
                watch=getattr(self,"transfer_watch",None)
                if callable(watch) and (native=="transfer" or
                                        (transition is not None and transition[1]())):
                    watch()
                if load is not None and native=="transfer" and load.kind!="battery":
                    position=load.pose(q)[0]
                    near=np.linalg.norm(position[:2]-load.box["center"])<130
                    min_height=104 if near else 80
                    require(position[2]-load.grip[2]>min_height,
                            f"转运抬升量 {position[2]-load.grip[2]:.1f} mm，距桶心 {np.linalg.norm(position[:2]-load.box['center']):.1f} mm，保持夹持")
                if trim_request is not None and self._trim_paper_descent(route,b,trim_request,validate_from_live):
                    target.value=np.degrees(route.goal)
                return b
            tolerance=self._view_tolerance(
                phase=None if k<len(legs) and label in ("return","return_empty") else label,reference=ref)
            error={}
            begin=[j["stamp_ns"] for j in p["joints"]]
            self.log.note("cartesian_intent",phase=label,leg=k,legs=len(legs),xyz_m=target.position,rpy_rad=target.rpy)
            try:
                self.poll()
                self.manual_anchor=None
                self.write_budget=getattr(self,"write_budget",3)-1
                self.reset_pick_evidence()
                if route is None:
                    self.ctrl.cartesian(target)
                elif not self.ctrl.cartesian_trajectory(route):
                    raise SettledMiss("轨迹提交时起点已变化")
                self.log.note("cartesian_dispatch",phase=label,target_writes=1,leg=k,legs=len(legs),
                              continuous=route is not None, planning_s=planning_seconds, frame_s=frame_seconds,
                              before_dispatch_s=time.monotonic() - phase_started)
                lift_watch=label=="test_lift" and load is not None
                start_z, lift_rows = None, []
                if lift_watch:
                    start_z=getattr(self,"trial_origin_z",None)
                    if start_z is None:start_z=float(load.pose(qdeg(p))[0][2])
                def observe(r, *, lift_watch=lift_watch, start_z=start_z, lift_rows=lift_rows, leg=k):
                    if lift_watch:
                        gain=float(load.pose(np.asarray(r["measured_deg"]))[0][2])-start_z
                        r["lift_mm"]=gain
                        lift_rows.append((gain,r["j2_blocked"]))
                        if callable(getattr(self,"notify",None)):
                            self.notify(label,"单次抬升 100 mm" if load.kind=="battery" else "试提并确认随动",f"夹爪估算抬升 {gain:.1f} mm")

                    self.log.note("cartesian_progress",phase=label,leg=leg,**r)
                    if label=="approach" and callable(getattr(self,"notify",None)):
                        self.notify(label,"接近目标上方",f"{r['elapsed_s']:.1f} 秒 · 剩余 {r['position_mm']:.1f} mm / {r['rotation_deg']:.1f}° · 到位 {r['settled_samples']}/3")
                def lift_ready(q, *, lift_watch=lift_watch, start_z=start_z, tolerance=tolerance):
                    if not lift_watch or load.kind != "battery":
                        return True
                    rise = load.pose(q)[0][2] - start_z
                    return rise > 8. and abs(rise - 100.) <= tolerance.position_mm
                try:
                    region_options={}
                    if k==len(legs):
                        if paper and load is not None and native=="transfer" and getattr(self,"paper_drop_position_mm",None) is not None:
                            region_options.update(observe_settled=True,
                                measured_tolerance=arrival.Tolerance(6.,min(1.5,tolerance.rotation_deg)),
                                measured_ready=getattr(self,"paper_fast_landing",None))
                        if battery_drop:
                            region_options["region"]=lambda q:battery_drop_ready(load,q)
                        elif battery_pick:
                            region_options.update(region=lambda q, *, tolerance=tolerance: battery_pick_ready(task,q,tolerance.position_mm),
                                                  region_name="pickup_region",
                                                  region_failure="下探停稳点未进入夹取区")
                    def wait_snapshot(previous):
                        wait_motion_feedback(self,previous,.010)
                    motion_deadline=(max(deadline,min(104.,4.*route.duration+6.))
                                     if route is not None else deadline)
                    a=arrived(self.kin,state,ref,observe=observe,ready=lift_ready if len(legs)==1 else None,
                              since=begin,poll=self.poll,timeout=motion_deadline,tolerance=tolerance,report=error,
                              wait_feedback=wait_snapshot if paper else None,
                              replan_paced_stall=paper and route is not None,
                              live_goal=current_target.current if trim_request is not None else None,
                              **region_options)
                except SettledMiss:
                    raise
                except TimeoutError as exc:
                    if paper and (rise_watch is not None or battery):
                        raise SettledMiss(str(exc)) from exc
                    if not lift_watch or not lift_rows:raise
                    blocked=sum(int(flag) for _,flag in lift_rows[-5:])
                    reason="J2 反复触发跟随等待" if blocked>=3 else "未确认试提到位"
                    raise TimeoutError(f"{reason} · 夹爪估算抬升 {lift_rows[-1][0]:.1f} mm，未转运。{exc}") from exc
            except BaseException as exc:
                self.log.note("segment_interrupted",phase=label,leg=k,reason=str(exc))
                if route is not None:
                    self.arm.cancel_cartesian_trajectory()
                if paper and isinstance(exc,(DelayedFeedback,CameraFault,FeedbackError)):
                    raw=self.ctrl.state()
                    transient=(isinstance(exc,(DelayedFeedback,CameraFault))
                               or not raw.get("connected") or bool(raw.get("stale_channels")))
                    if (transient and not raw.get("fault") and not raw.get("stop_unconfirmed")
                            and not raw.get("stream_blocked")):
                        restored=self.wait_paper_checkpoint(check_grip=check,hold=True)
                        if load is not None and native=="transfer" and getattr(self,"paper_drop_position_mm",None) is not None:
                            return restored
                        raise SettledMiss("反馈已恢复，从当前实测姿态接续") from exc
                try:hold_measured(self.arm)
                except (RuntimeError,ValueError) as hold_error:
                    self.log.note("cartesian_hold_unconfirmed",reason=str(hold_error))
                    if isinstance(exc,(SettledMiss,MovingRim)):
                        raise FeedbackError("保持未确认，无法更新运动目标") from hold_error
                if (paper and isinstance(exc,SettledMiss) and load is not None and native=="transfer"
                        and getattr(self,"paper_drop_position_mm",None) is not None and k==len(legs)):
                    # A stalled low move now has a stopped measured endpoint.
                    # The placement layer alone decides whether that pose can release.
                    return self.wait_paper_checkpoint(check_grip=check)
                raise
            self.log.note("cartesian_feedback_arrived",phase=label,leg=k,arrival=error,
                          rolling_rejoin=bool(route is not None and route.rolling_path is not None))
            if progress:progress(k/len(legs))
        if paper:
            if battery_pick and not battery_pick_ready(task,qdeg(a),self._view_tolerance().position_mm):
                raise PickupRegionMiss("下探停稳点未进入夹取区")
            # Arrival provided the settled feedback for the whole path. A
            # later handoff will verify its pose, target and jaw again.
            self.anchor=cmddeg(a)
            self.remember_paper_checkpoint(a)
            return a
        settle_seconds=.25 if rise_watch is not None else .60
        settled=self.stable(native,expect=None if battery_drop else dest,
                            seconds=settle_seconds,check_grip=check)
        if battery_drop and not battery_drop_ready(load,qdeg(settled)):
            raise CannotRoute("停稳点超出桶口投放范围，保持夹持")
        if battery_pick and not battery_pick_ready(task,qdeg(settled),self._view_tolerance().position_mm):
            raise PickupRegionMiss("下探停稳点未进入夹取区")
        return settled

    def _verify_live_leg(self,reference,target,measured,command,rate,speed,deadline,validate,*,ready=None):
        for origin in (measured,command):
            self.poll()
            _,trace=predict_native_leg(self.kin,origin,reference,rate=rate,peak=speed,
                                      floor_m=self.arm.config.workspace_min_z_m,timeout=deadline,
                                      poll=self.poll,guided=hasattr(target,"posture"))
            validate(trace)
            if ready is not None and not ready(trace[-1]):
                raise PickupRegionMiss("按最新起点预测的下探终点未进入夹取区")

    def _path_validator(self,label,native,checked,task,load,opening,cloud):
        allow=native in ("lower","test_lift","lift","transfer","return","back_out")
        if task is None and not self.arm.mock:
            raise FeedbackError("缺少真实工作区模型，未下发目标")
        if task is not None:
            if allow and cloud is not None:cloud=filtered_cloud(cloud,task.obj,remove=True)
            env=dict(task.env)
            if native=="return" and task.kind!="battery":
                env["deposited"]=yawbox(task.box["center"],75,75,task.box["angle"],0,151)
        def validate(trace, *, dense=False):
            self.poll()
            gap=opening*81+1.6 if load is None else task.loaded_gap
            # Check the controller forecast in physical space, regardless of elbow posture.
            if label in ("lower","test_lift","back_out") and task is not None:
                if task.kind!="battery":
                    if max(checked.route_distance(q) for q in trace)>.8:
                        raise CannotRoute("黑卷接触通道偏差超限")
                elif label!="test_lift" and not getattr(task,"box",{}).get("paper_ring"):
                    gap=opening*81+1.6
                    src=task.obj["center"]
                    # Close motion uses the localized article, not a union
                    # between unregistered global and wrist positions.
                    bodies=[wall(dict(task.obj,center=src+task.offset))]
                    for idx,q in enumerate(np.radians(trace)):
                        if idx%16==0:self.poll()
                        if finger_gap(q+OBS,gap,bodies)<=0.:
                            raise CannotRoute("预测夹指与电池模型相交")
                        if min(shape_distance(q+offset,gap,bodies[0])[0] for offset in (0.,OBS))<=0.:
                            raise CannotRoute("预测腕部与电池模型相交")
            if task is None:
                if any(checked.route_distance(q)>.8 for q in trace):
                    raise CannotRoute("模拟样本偏离检查区")
                return {}
            if load is not None and native=="transfer" and load.kind!="battery":
                for q in trace:
                    position=load.pose(q)[0]
                    near=np.linalg.norm(position[:2]-load.box["center"])<130
                    min_height=104 if near else 80
                    if position[2]-load.grip[2]<=min_height:
                        raise CannotRoute("预测带载高度不足")
            ticks=np.linspace(0,1,len(trace))
            fn=lambda u:np.array([np.interp(u,ticks,v) for v in trace.T])
            try:
                if getattr(task,"box",{}).get("paper_ring"):
                    n=max(91,len(trace) if dense else len(trace)//4)
                    if n!=len(trace):
                        trace=np.column_stack([np.interp(np.linspace(0,1,n),ticks,v) for v in trace.T])
                    return verify_paper_trace(trace,label)
                minimum=0. if task.kind=="battery" else 65
                return verify_segment(fn,gap,
                    env,label,cloud=cloud,task=task,loaded=load is not None,minimum=minimum,
                    allow_target=allow,count=max(91,len(trace) if dense else len(trace)//4),
                    fast_certificate=dense)
            except (RuntimeError,ValueError) as exc:
                self.poll()
                raise CannotRoute(str(exc)) from exc
        return validate

    def _plan(self,label,native,path,checked,origin,task,load,opening,cloud,
              rate,peak,deadline,thresholds,live):
        if getattr(self,"planner_worker",None) is not None and task is not None and label not in READY_PHASES:
            return self.planner_worker.solve(self,label,native,path,checked,origin,task,load,opening,
                                            cloud,rate,peak,deadline,thresholds,live)
        validate=self._path_validator(label,native,checked,task,load,opening,cloud)
        pickup=label=="lower" and getattr(task,"kind",None)=="battery"
        tolerance=arrival.load().position_mm if pickup else None
        def forecast(q,ref,speed,guided=False):
            target,trace=predict_native_leg(self.kin,q,ref,rate=rate,peak=speed,guided=guided,
                       floor_m=self.arm.config.workspace_min_z_m,timeout=deadline,poll=self.poll)
            if pickup and diff(ref,checked.q[-1])<1.e-6 and not battery_pick_ready(task,trace[-1],tolerance):
                raise CannotRoute("预测下探终点未进入夹取区")
            return target,trace
        # All proposed legs are verified before the first dispatch.
        started=time.monotonic()
        key=(label,tuple(np.round(checked.q[-1],5)))
        legs,speed=automatic_plan(origin,path,forecast,validate,rate=rate,peak=peak,
                                thresholds=thresholds,feed=self.feed,poll=self.poll,
                                prefer_guided=label in ("return","return_empty") or (label=="transfer" and self.kind=="battery"),direct_only=(label in READY_PHASES or (self.kind=="battery" and label in ("test_lift","return"))
                                             or (label=="transfer" and getattr(task,"retargeted",False))),
                                contact=native in ("lower","test_lift","replace","back_out","lift","ready_raise"),
                                free=label in ("approach","transfer","return","return_empty"),hint=self.hints.get(key),
                                timing=lambda legs,v:timing_sensitivity(self.kin,legs,v,rate,
                                    self.arm.config.workspace_min_z_m,deadline,self.poll))
        self.hints[key]=([ref.copy() for ref,_,_ in legs[:-1]],speed)
        self.log.note("plan_selected" if live else "preview",phase=label,legs=len(legs),speed=speed,guided=hasattr(legs[0][1],"posture"),
                      plan_seconds=time.monotonic()-started,forecast_hz=rate,feedback_limit_rad_s=float(min(thresholds)))
        return legs,speed

    def preview_battery_ready(self, task, measured, command, opening, cloud, state):
        """Validate both feedback origins before selecting a fixed preparation route."""
        from geometry import _ik
        from wrist import grip, tool

        rate=observed_rate(self.arm,state["buffered_rate_hz"])
        speed=state["stream_cap"]
        ready=BATTERY_READY_DEG
        def predict(label,start,target):
            path=segment(start,target)
            quality=Progress(self.kind,label,np.zeros((2,7)))
            legs,_=self._plan(label,label,path,CheckedPath(self.kin,path),start,task,None,opening,
                              cloud,rate,speed,60.,quality.thresholds,False)
            return legs[-1][2][-1]
        try:
            predict("ready_transit",measured,ready)
            predict("ready_transit",command,ready)
            return [("ready_transit",ready)]
        except CannotRoute as direct:
            xyz=grip(measured)
            rotation=tool(measured)[:3,:3]
            for height in (60.,90.,115.):
                self.poll()
                try:
                    up=_ik(xyz+[0.,0.,height],rotation,measured)
                    for start in (measured,command):
                        top=predict("ready_raise",start,up)
                        predict("ready_transit",top,ready)
                except (ValueError,RuntimeError) as error:
                    self.poll()
                    self.log.note("battery_ready_candidate_rejected",rise_mm=height,reason=str(error))
                    continue
                return [("ready_raise",up),("ready_transit",ready)]
            raise CannotRoute(f"当前起姿到固定准备位未找到通过预检的路径 · {direct}") from direct

    def preview(self,task,start,cloud,stage="full",*,approach=None):
        """No I/O writes. Propagate predicted commands through the whole job."""
        s=self.state(tracking=2.35 if stage=="return" else 1.5)
        rate=observed_rate(self.arm,s["buffered_rate_hz"])
        peak=s["stream_cap"]
        from geometry import trial_fraction
        paper=getattr(task,"box",{}).get("paper_ring",False)
        release=PAPER_JAW_OPENING if paper else (.48 if task.kind=="battery" else .84)
        if stage in ("full","hover","pickup") and not paper:fraction=trial_fraction(task)
        def step(q,label,fn,loaded=False):
            self.poll()
            quality=Progress(self.kind,label,np.zeros((2,7)))
            try:
                legs,_=self._plan(label,label,fn,CheckedPath(self.kin,fn),q,task,
                    task if loaded else None,release if label=="return" else task.opened,
                    cloud,rate,peak,30.*max(1.,1./self.feed),quality.thresholds,False)
            except CannotRoute as exc:
                raise CannotRoute(f"往返预演 {label} 失败：{exc}") from exc
            return legs[-1][2][-1]
        def escape(q):
            return step(q,"return_empty",lambda u:task.approach(1-u))
        def withdraw(q):
            return escape(step(q,"back_out",lambda u:task.descend(1-u)))
        q=start
        if stage=="escape":return escape(q)
        if stage=="withdraw":return withdraw(q)
        if stage in ("full","approach_only"):
            self.hints.clear()
            q=step(q,"approach",task.approach if approach is None else approach)
            park=escape(q)
            if stage=="approach_only":return park
        if stage in ("full","hover","descent_only"):
            q=step(q,"lower",task.descend)
            parked=withdraw(q)
            if stage=="descent_only":return parked
        if stage in ("full","hover","pickup"):
            if paper:
                q=step(q,"lift",task.lift,True)
            else:
                q=step(q,"test_lift",lambda u:task.lift(fraction*u),True)
                q=step(q,"lift",lambda u:task.lift(fraction+(1.-fraction)*u),True)
        if task.carry is None and stage in ("full","hover","pickup"):
            return q
        if stage in ("full","hover","pickup","delivery"):
            q=step(q,"transfer",task.carry,True)
        if stage=="delivery" and paper:
            return q
        result=step(q,"return",task.retreat)
        park_tolerance=BATTERY_PARK_TOLERANCE if task.kind=="battery" else None
        if not pose_match(self.kin,result,task.park,park_tolerance,check_branch=False):
            raise CannotRoute("预计不能回到本次使能时的实测起始位")
        self.log.note("return_preview_ok",stage=stage,park=task.park,predicted=result)
        return result
