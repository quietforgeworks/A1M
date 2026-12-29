"""Cartesian approach and feedback policy.

The physical controller owns the pending-reference history, alignment
corrections, post-motion settling and the R1Line hand-off. A task supplies
the current goal, observations, load trace and phase receipts. Only the
task may decide to release a grasp or declare insertion complete.
"""
import math
import numpy as np
from ..cartesian_micro import MicroMove,approach_reference
from .port_frame import axes,errors
from .geometry_usb import delta
from .insertion_guard import (Blocked,OutsideOffset,trim_at_rim,rolling_start,grip_entry,
        entry_axes,retreat_visible as entry_frames_for_lift,watch_axis)
from .contracts import Replan,Unreachable
from .precision import (observed_along,observed_across,approach_locked,stable_axis,
        planar_increment,fuse_planar_axis,locked_planar_goal)
from .search import approach_rate,approach_options,nearby_views
from .seating import SeatHistory
from . import mating,free_entry


def controller(job):
    """Resolve controller state on this arm, including isolated replay hosts."""
    arm=getattr(job,'arm',None)
    unit=getattr(arm,'guidance',None)
    if not isinstance(unit,CartesianGuidance):
        unit=CartesianGuidance()
        if arm is not None and hasattr(arm,"__dict__"):arm.guidance=unit
    return unit


def retry_projection(job,p,target,gap,now):
    if (not 2.4<gap<3.5 or not job.edge_mode or not job.free_observation()
        or job.effort is None or job.effort.error or not job.grip_ready()
        or getattr(job,'crossed_rim',False) or getattr(job,'axial_latched',False)
        or getattr(job,'recheck_before_rim',False) or getattr(job,'partial_baseline',None) is not None
        or getattr(job,'_projection_retry',False) or job.face_fit is None
        or not .18<math.hypot(*job.axis_geometric)<.65):return False
    rows=tuple(job.seats.samples)
    if (not entry_frames_for_lift(rows,now)
        or not all(s.source=='marks' and not s.entering and (s.visible_metal_px or 0)>=24
                   and s.separation>.73 for s in rows)):return False
    normal=axes(target)[:,2]
    if not all((x-target.xyz)@normal>2.4 for x in (p,job.arm.commanded_tip())):return False
    job._projection_retry=job.recenter_once=True
    job.approach_sample=None
    controller(job).reset()
    job.seats=SeatHistory()
    job.log('projection_recenter',gap=gap,geometric=job.axis_geometric)
    job.status('重新校准孔轴','入口投影不一致，重新测量两轴偏差',.73)
    return True


class CartesianGuidance:
    def __init__(self):
        self.reset_target()

    def reset_target(self):
        self.reset()
        self.near_rim_trim_pending=False
        self.rim_trim_applied=False
        self.deadline=None
        self.height_receipt=None
        self.outside_view=None
        self.next_view_check=0
        self.remaining_checked=False

    def reset(self):
        self.visual_goal=None
        self.previous_residual=None
        self.planar_shift=np.zeros(3)

    def grasp(self,job,*,released=False):
        from .line_approach import sync_tool
        self.reset()
        sync_tool(job,released=released)

    def hold(self,job):
        from ..cartesian_pacing import hold_measured
        job.arm.poll()
        hold_measured(job.d.arm)

    def axial(self,job,goal,rotation,normal,rate):
        """Issue one absolute-depth request, without an XY or profile delta."""
        from .line_approach import service
        line=service(job)
        if line is not None:line.end_series()
        return watch_axis(job,goal,rotation,normal,rate)

    def observe_deadline(self,job):
        if self.deadline is not None and job.clock.monotonic()>=self.deadline:
            self.deadline=None
            job.log('correction_observe',cause='等待新的轮廓与跟随位移')

    def outside(self,job):
        job.recheck_before_rim=True
        self.near_rim_trim_pending=True
        job.rolling_entry=job.direct_axis=False
        job.log('outside_correction_start',reason='轴向未进展，当前仍在孔外')

    def entry_error(self,job,t,p,r):
        a,b,gap,turn,tilt=errors(t,p,r,job.cfg)
        job.axis_geometric=(a,b)
        if job.edge_mode and not job.occupied and not job.engaged:
            now=job.clock.monotonic_ns()
            a=observed_along(a,gap,turn,tilt,job.seats.samples,now)
            b=observed_across(b,gap,turn,tilt,job.seats.samples,job.cfg['dot_width_mm'],now)
            if (not job.seats.samples or job.axis_evidence is None
                or job.axis_evidence.stamp_ns!=job.seats.samples[-1].stamp
                or not 0<=now-job.axis_evidence.stamp_ns<150_000_000
                or not job.free_observation() or not 2.4<gap<18.):
                job.axis_evidence=None
        else:job.axis_evidence=None
        # Keep the measured geometry and the original entrance test separate
        # from the independent visual correction and the eventual move.
        job.axis_entrance=(a,b)
        job.axis_eligible=bool(entry_axes(*job.axis_geometric,gap,turn,tilt)
                               and entry_axes(a,b,gap,turn,tilt))
        a=fuse_planar_axis(job.axis_geometric[0],a,getattr(job.axis_evidence,'long',None),.32)
        b=fuse_planar_axis(job.axis_geometric[1],b,getattr(job.axis_evidence,'short',None),.24)
        a,b=mating.fit_motion(job,t,p,r,a,b,gap,tilt,turn,job.clock.monotonic_ns())
        # Use the new cue for free-space steering only. It cannot turn
        # a rejected geometric entry into a permission or veto a valid one.
        cue=getattr(job,'symmetry_cue',None)
        if (cue is not None and job.axis_evidence is not None and not job.axis_eligible
            and not job.prepare_tweak and job.axis_evidence.short.error_mm is None
            and job.free_observation() and job.grip_ready() and 2.4<gap<15.
            and abs(turn)<math.radians(1.1) and tilt<math.radians(1.1)):
            raw=job.axis_geometric[1]
            if abs(raw)>.10 and raw*cue.error_mm>0 and abs(raw-cue.error_mm)<=.45:
                before=b
                proposed=fuse_planar_axis(raw,b,cue,.24)
                b=float(before+np.clip(proposed-before,-.12,.12))
                if abs(before-b)>1.e-6:
                    job.log('symmetry_used',before=before,after=b,estimate=cue.error_mm,
                             stamp=job.axis_evidence.stamp_ns)
        if (getattr(job,'_shell_track',None) is not None and job.edge_mode
            and not job.axis_eligible and not job.occupied and not job.engaged
            and job.seats.samples and 2.4<gap<=6.5 and abs(turn)<.03 and tilt<.03
            and job.free_observation() and job.grip_ready()):
            from .body_shape import steer
            old=(a,b)
            a,b=steer(job,t,a,b,job.seats.samples[-1].stamp,job.clock.monotonic_ns())
            if old!=(a,b):
                job.log('body_sides',before=old,after=(a,b),sides=job._shell_track.last_result.support)
        a,b=mating.optical_steering(job,a,b,gap,job.clock.monotonic_ns())
        job.axis_fused=(a,b)
        return a,b,gap,turn,tilt

    def _rise_for_plane(self,job,goal,r):
        from .insertion_guard import StrokeMonitor
        job.arm.poll()
        try:
            monitor=StrokeMonitor(job.effort,r[:,0],job.cfg,job.clock.monotonic())
            monitor.stationary_bias()
        except Blocked as e:
            job.log('plane_view_unavailable',reason=str(e))
            return False
        previous=job.arm.watch
        def check():
            job.arm.poll()
            monitor.check(job.clock.monotonic())
            previous()
        job.status('测量端面','仅见近侧标记，沿当前轴抬高一次以测量端面倾角',.52)
        job.log('plane_view',goal=goal,axis=r[:,0])
        job.arm.watch=check
        try:
            job.arm.go(goal,r,.50)
        except Unreachable as e:
            if getattr(e,'dispatched',None) is not False:raise
            job.log('plane_view_unavailable',reason=str(e))
            return False
        except Blocked as e:
            if getattr(job.arm,'dispatched',False):
                raise RuntimeError('抬高时负载或位姿异常，已保持夹持 · '+str(e)) from e
            return False
        finally:job.arm.watch=previous
        return True

    def align(self,job,clearance):
        from .tasks import retry_after_contact
        q,p,r=job.pose();t=job.target
        job.cfg['_live_face']=t.xyz.tolist()
        along,across,gap,turn,tilt=self.entry_error(job,t,p,r)
        if (not job.occupied and job.edge_mode and job.shell is not None
            and job.seats.samples and getattr(job.tr,'section_preview',None) is not None):
            from .shell_model import view_sections
            preview=job.tr.section_preview
            stamp=job.seats.samples[-1].stamp
            if preview[0]==stamp:
                profiles=view_sections(q,t,p,r,job.cfg,(1080,1920,3))
                if profiles is not None:
                    job.tr.section_preview=(stamp,profiles,preview[2],preview[3],
                        (float(job.shell.minimum_mm),float(gap)))
        if not job.occupied and not getattr(job,'_initial_pair_checked',False):
            # Two near points cannot establish rotation about their chord.
            # On a *cold* low start only, take a single verified upward view
            # when the unknown angle materially changes the estimated plane.
            job._initial_pair_checked=True
            from .tilted_observation import candidate
            goal=candidate(job,t,p,r,(along,across,gap,turn,tilt),job.clock.monotonic_ns())
            if goal is not None and self._rise_for_plane(job,goal,r):return False
        progress = getattr(job, "flow_watch", None)
        if progress is not None:
            progress.alignment(along, across, gap, job.clock.monotonic())
        dz=math.degrees(turn)
        detail=(f"长边 {along:+.2f}   短边 {across:+.2f}   轴距 {gap:.2f} mm"
                f"\n转角 {dz:+.1f}°    轴线夹角 {math.degrees(tilt):.1f}°")
        job.log('alignment',along=along,across=across,gap=gap,yaw_deg=dz,tilt_deg=math.degrees(tilt),
                 grip_state=getattr(getattr(job,'grip_slip',None),'status',None),
                 raw_along=job.axis_geometric[0],raw_across=job.axis_geometric[1],
                 entrance_along=job.axis_entrance[0],entrance_across=job.axis_entrance[1],
                 axis_evidence=job.axis_evidence.as_dict() if job.axis_evidence is not None else None,
                 measured_pair=job.edge_mode,entry_axes=job.axis_eligible,
                 shell=job.shell.as_dict() if job.shell else None,
                 rim=job.cfg.get('_rim_anchor'),far_width=job.cfg.get('_far_width_mm'),
                 plane=job.cfg.get('_plane_normal'))
        job.near=gap<45 and math.hypot(along,across)<32
        from . import entry_recovery
        if (not job.occupied and job.single_stroke and job.near and
                entry_recovery.reobserve_angled(self,job,t,p,r,gap,along,across,turn,tilt,
                                               job.clock.monotonic_ns())):
            return False
        if (job.single_stroke and job.near and gap<=.75 and not job.engaged
            and job.edge_mode and not job.axis_eligible):
            shot=getattr(job.tr,'latest',None)
            if (shot and job.free_observation() and shot.cam is job.d.cam and
                shot.live() and shot.face is not None and not shot.contact_occluded):
                if (gap>.06 and job.seats.samples and job.seats.samples[-1].stamp==shot.wrist.ns
                    and .12<=math.hypot(along,across)<=1.45
                    and self.correct_rim_plane(job,t,p,r,gap)):
                    return False
                from .observation_lift import request
                pose=job.exposure_pose(shot.wrist.ns)
                if request(job,shot,pose,p,r,job.clock.monotonic_ns()):return False
            since=getattr(job,'unclear_rim_since',None)
            if since is None:
                job.unclear_rim_since=job.clock.monotonic()
                job.log('rim_clearance_uncertain',gap=gap,along=along,across=across)
            elif job.clock.monotonic()-since>=3.:
                job.status("端面高度复核","证据暂时冲突，保持夹持并继续更新轮廓",.76)
                return False
            job.status("端面高度复核","保持当前位置，用新帧区分孔外和已啮合",.76)
            return False
        job.unclear_rim_since=None
        if (not job.occupied and not job.engaged and not job.edge_mode and
                getattr(job,'effort',None) is not None):
            from .approach_pose import try_approach
            if try_approach(job,p,r,t):return False
        if (not job.occupied and job.near and
            getattr(getattr(getattr(getattr(job,'tr',None),'latest',None),'seat',None),'obstructed',False)):
            job.entry_stamp=job.approach_sample=None
            job.status("端面附近有遮挡","请移开手或遮挡物，画面恢复后自动重新对准",.74)
            return False
        if not job.occupied and job.near and gap<=6. and not job.grip_ready():
            job.entry_stamp=job.approach_sample=None
            slip=getattr(job,'grip_slip',None)
            reason=("套管角度变化" if slip is not None and abs(slip.rotation_deg)>1.1
                    else getattr(getattr(job,'slip_tracker',None),'pending_reason',None)
                    or "等待连续三帧夹持测量")
            if job.free_observation():
                job.tr.prediction=None
                job.motion_frames.clear()
            job.status("复核夹持",reason+"，保持夹持并从当前画面更新位置",.74)
            return False
        now=job.clock.monotonic()
        previous=job.approach_sample
        job.approach_sample=None
        job.direct_axis=False
        job.rolling_entry=False
        strip=getattr(getattr(job,'grip_slip',None),'source',None)=='reobserved_jaws'
        if strip and (job.axis_eligible or gap<=3.65 or not entry_recovery.outside(job)
                      or not job.grip_ready() or not job.tr.latest
                      or job.tr.latest.wrist.ns!=job.grip_slip.stamp_ns):
            # A fallback strip can guide a free-space correction only.
            job.entry_stamp=None
            job.status('复核入口','重新测量外露金属、夹指和端面',.74)
            return False
        if job.single_stroke and 3.5<gap<=14. and not job.occupied:
            from .approach_servo import height_handoff
            if height_handoff(job,t,p,r,along,across,gap,turn,tilt,job.clock.monotonic_ns()):
                return False
        if not job.occupied and not job.engaged and job.near and gap<=2.4 and not job.edge_mode:
            job.status("复测入口","接近端面，等候确认孔轴与线头",.74)
            job.entry_stamp=None;job.tr.prediction=None
            return False
        if (not job.occupied and job.edge_mode and not job.engaged
            and job.axis_eligible and 3.5<gap<=6.
            and not any(s.obstructed for s in job.seats.samples)):
            job.approach_sample=(now,t.xyz.copy(),t.angle)
            prior=job.entry_stamp
            eligible=rolling_start(job,p,job.clock.monotonic_ns())
            job.entry_stamp=job.seats.samples[-1].stamp if eligible else None
            if not job.single_stroke and previous is None and stable_axis(job.seats.samples,job.clock.monotonic_ns()):
                job.status("入口对中","保持当前目标，连续复核轴线",.79)
                return False
            if approach_locked(previous,t,now) or (job.single_stroke and eligible):
                stable=stable_axis(job.seats.samples,job.clock.monotonic_ns())
                # Prefer the shorter, centered free approach observed on 10:20:18.
                # For a longer off-centre approach use the existing guarded
                # intermediate leg and remeasure before crossing.
                # A short staging point behind the existing reference would
                # command a reversal and replan the same rejected path forever.
                staged=(not job.single_stroke and gap>4.25 and math.hypot(along,across)>.20 and
                        float((job.arm.commanded_tip()-t.xyz)@axes(t)[:,2])>3.95)
                if (not staged and eligible and (stable or job.single_stroke)
                    and (job.single_stroke or (prior is not None and job.seats.samples[0].stamp>prior))
                    and (job.single_stroke or not job.stop_window)):
                    job.rolling_entry=job.direct_axis=True
                    job.log("rolling_entry_start",gap=gap,along=along,across=across,
                             previous_group=prior,latest_group=job.entry_stamp)
                    self.planar_shift=np.zeros(3);self.previous_residual=self.visual_goal=None
                    return True
                if job.approach_since is None or gap<job.approach_gap-.25:
                    job.approach_since=now;job.approach_gap=gap
                elif now-job.approach_since>3 or getattr(job,'axis_no_motion',0)>=2:
                    job.contact_start=(p.copy(),axes(t)[:,2])
                    retry_after_contact(job,"入口前轴向进度停滞",precontact=True)
                    return False
                if job.effort is not None and not entry_frames_for_lift(job.seats.samples,job.clock.monotonic_ns()):
                    job.status("复核入口","等候外露线头与同步近侧标记",.78)
                    return False
                if job.cfg.get('_servo_entry'):
                    from .approach_servo import before_entry, lateral
                    n=axes(t)[:,2]
                    lead=lateral(job.arm.commanded_tip()-p,n)
                    if ((not job.single_stroke or np.linalg.norm(lead)>.18)
                        and before_entry(job,p,r,t,gap)):
                        return False
                # End above the rim. No XY feed-forward, wrist rotation or insertion here.
                stop_gap=3.8 if staged else (2.5 if stable or job.effort is not None else 1.5)
                if (job.step_to_rim and getattr(job,'attended_recheck',False)
                    and not staged and job.effort is not None):
                    # Measure again while the tip is still above the planar
                    # correction floor, before committing another crossing.
                    stop_gap=2.9
                step=gap-stop_gap
                job.status("沿轴靠近入口",f"距端面 {gap:.2f} mm，保留 {stop_gap:.2f} mm 复测",.78)
                job.log("locked_approach",gap=gap,step=step)
                self.planar_shift=np.zeros(3);self.previous_residual=None;self.visual_goal=None
                job.entry_stamp=None
                if stable:job.approach_sample=None
                n=axes(t)[:,2]
                job.contact_start=(p.copy(),n)
                job.freeze_grip()
                try:
                    watch_axis(job,p-n*step,r,n,.25)
                except Replan as exc:
                    if getattr(exc,"dispatched",False):
                        raise Blocked("靠近入口中断 · "+str(exc)) from exc
                    job.contact_start=None
                    job.frozen_slip=None
                    raise
                landed=job.pose()[1]
                advance=float((p-landed)@n)
                job.axis_no_motion=getattr(job,'axis_no_motion',0)+1 if advance<.15 else 0
                job.log("approach_receipt",requested=step,actual=advance,gap_before=gap,
                         no_motion_count=job.axis_no_motion)
                job.contact_start=None
                job.frozen_slip=None
                if job.step_to_rim and getattr(job,'attended_recheck',False):
                    job.recenter_once=True
                    job.motion_frames.clear()
                    job.seats=SeatHistory()
                    job.approach_sample=None
                    job.log('preentry_checkpoint',measured=landed,requested_gap=stop_gap)
                return False
        else:job.approach_since=None;job.axis_no_motion=0
        precise=job.axis_eligible
        if (precise and job.single_stroke and job.edge_mode and 2.65<gap<=3.5
                and not self.remaining_checked and entry_recovery.outside(job)
                and getattr(job,'fixed_grip',None) is not None and job.grip_ready()):
            B=axes(t)
            current=-B[:,:2]@np.asarray(job.axis_geometric)
            if entry_recovery.remaining_alignment(self.previous_residual,current,
                    self.visual_goal,t.xyz,B[:,2]):
                from .approach_servo import proof,before_entry
                from .insertion_guard import _stationary
                cmd=job.arm.commanded_tip()
                if (np.linalg.norm(cmd-p)<.35 and float((cmd-t.xyz)@B[:,2])>=2.65
                        and proof(job,job.clock.monotonic_ns()) and _stationary(job.arm.read())):
                    self.remaining_checked=True
                    job.log('entry_residual',residual=current,previous=self.previous_residual,
                            gap=gap,stamp=job.seats.samples[-1].stamp)
                    if before_entry(job,p,r,t,gap):return False
        # A large in-plane error at a small estimated normal gap is a
        # side view, not proof that the tip is touching the socket.
        if (not job.occupied and not job.engaged and not job.edge_mode
                and (math.hypot(along,across)>22 or tilt>.32)
            and np.linalg.norm(t.xyz-p)>32):
            job.status("调整观察方向","从侧视位置转向充电器端面",.42)
            job.arm.go(None,None,approach_rate(gap,True),options=approach_options(t,p,r,job.cfg,clearance))
            return False
        if not job.occupied and gap<=clearance+1. and precise:
            if not job.edge_mode or not grip_entry(job,job.seats.samples,job.clock.monotonic_ns(),gap):
                job.entry_stamp=None
                job.entry_checks+=1
                if job.entry_checks>=3:
                    job.entry_checks=0
                    job.tr.prediction=None
                    job.fit.clear()
                    job.misses=1
                    # One new geometric correction before falling back to
                    # monitored withdrawal. Do not relax either entry test.
                    if not job.single_stroke and retry_projection(job,p,t,gap,job.clock.monotonic_ns()):return False
                    # Never cycle the same rejected projection in place. Only
                    # outside the socket can a newly verified lift be attempted.
                    samples=tuple(job.seats.samples)
                    if (job.effort is not None and job.edge_mode and job.free_observation()
                        and job.grip_ready() and 1.2<gap<3.5
                        and entry_frames_for_lift(samples,job.clock.monotonic_ns())
                        and all(row.source=='marks' and not row.entering
                                and (row.visible_metal_px or 0)>=24 and row.separation>.73
                                for row in samples)):
                        job.contact_start=(p.copy(),axes(t)[:,2])
                        job.log('entry_window_recovery',gap=gap,side=[row.side for row in samples])
                        retry_after_contact(job,'入口投影持续不一致',precontact=True)
                        return False
                job.status("入口复测","等待可见线头、双标记与同步新帧",.75)
                return False
            job.approach_sample=(now,t.xyz.copy(),t.angle)
            job.entry_checks=0
            prior_stamp=job.entry_stamp
            job.entry_stamp=job.seats.samples[-1].stamp
            if not job.single_stroke and (job.stop_window or not approach_locked(previous,t,now)
                or prior_stamp is None or job.seats.samples[0].stamp<=prior_stamp):
                job.status("入口对中","正在更新插入轴线",.79)
                return False
            self.planar_shift=np.zeros(3)
            return True
        if (gap>clearance+1. or (not job.occupied and not precise)
            or abs(along)>job.cfg['along_mm'] or abs(across)>job.cfg['across_mm']
            or abs(dz)>job.cfg['alignment_deg'] or tilt>np.deg2rad(job.cfg['tilt_deg'])):
            if not job.occupied and gap<=2.4 and not precise and job.edge_mode:
                # Do not slide a loaded tip across the rim.
                if not job.edge_mode or not entry_frames_for_lift(job.seats.samples,job.clock.monotonic_ns()):
                    job.status("复测入口","等待确认线头外露和可退离方向",.67)
                    return False
                if job.single_stroke and job.cfg.get('_outline_datum'):
                    self.correct_rim_plane(job,t,p,r,gap)
                    return False
                job.status("抬起再对中","先离开端面，再修正平面偏差",.65)
                job.contact_start=(p.copy(),axes(t)[:,2])
                retry_after_contact(job,"入口偏心",precontact=True)
                self.planar_shift=np.zeros(3);self.previous_residual=self.visual_goal=None
                job.fit.clear()
                return False
            if job.occupied:
                from .high_recovery import pull_view,pull_options
                preview=pull_view(job,t,p,r,job.clock.monotonic_ns())
                if preview is not None:
                    job.status('转向夹取位','正在对准线头，从新角度核对夹持点',.51)
                    try:
                        job.arm.go_view(preview)
                        return False
                    except Unreachable as exc:
                        if getattr(exc,'dispatched',None) is not False:raise
            confirmed=job.confirmed_approach or (job.single_stroke and job.edge_mode
                and job.grip_ready() and entry_frames_for_lift(job.seats.samples,job.clock.monotonic_ns()))
            options=approach_options(t,p,r,job.cfg,clearance,confirmed=confirmed)
            if not job.occupied and (job.cfg.get('_depth_recovery') or {}).get('source')=='verified_extraction':
                from .return_approach import observation as return_view
                options=return_view(job,t,p,r,options,job.clock.monotonic_ns())
            if job.occupied:
                from .approach_tracking import open_alignment
                options=pull_options(job,t,p,r,options)
                options=open_alignment(job,t,p,options,(turn,tilt),job.clock.monotonic_ns())
            if getattr(job,'confirmed_approach',False) and 30<=gap<=40 and not options[0][3]:
                height=float((options[0][1]-t.xyz)@axes(t)[:,2])
                if abs(height-6.)<1.e-4:job.log('merged_approach',gap=gap,stop_gap=height)
            if (not job.occupied and job.near and gap>6. and gap<18.
                and job.edge_mode and not options[0][3]):
                # Keep a free-space correction margin during the first move
                # from observation height. A subsequent continuous axial
                # trajectory can take over without a near-surface retreat.
                n=axes(t)[:,2]
                options=[(cost,point+n*max(0.,4.9-float((point-t.xyz)@n)),R,free)
                         for cost,point,R,free in options]
            if not job.occupied and job.near and gap<18 and not options[0][3]:
                # A failed small correction must not silently select a 180°
                # wrist turn beside the rim.
                options=[option for option in options if not option[3]]
            micro=None;lock=None
            if not job.occupied and not options[0][3] and gap<18:
                # Express new visual increments in the trajectory command frame.
                # Only same-target, measured in-plane following error is retained.
                # There is no integral term, no extra axial stroke or force.
                basis=axes(t)
                n=basis[:,2]
                move_along,move_across=along,across
                measured_free=(job.edge_mode and not job.engaged and not job.contact_sent
                    and job.contact_start is None and gap>2.4
                    and entry_frames_for_lift(job.seats.samples,job.clock.monotonic_ns()))
                if (measured_free and job.effort is not None and not job.effort.error
                        and job.free_observation() and job.grip_ready()):
                    from .axis_control import select_correction
                    if not job.prepare_tweak:
                        move_along,move_across,lock=select_correction(job,t,p,r,along,across,gap,turn,tilt)
                    tracker=getattr(job,"paired_estimator",None)
                    edge=getattr(job,"edge_estimator",None)
                    if (edge is not None and edge.last is not None and job.seats.samples
                            and edge.last["stamp"]==job.seats.samples[-1].stamp):
                        tracker=edge
                    if (tracker is not None and not job.axis_eligible and lock is None
                            and not job.prepare_tweak and not job.recheck_before_rim
                            and not job.crossed_rim and not job.hold_for_contact
                            and not any(s.entering or s.seated for s in job.seats.samples)
                            and (latest:=job.tr.latest) is not None and latest.cam is job.d.cam
                            and latest.wrist is not None and not latest.contact_occluded
                            and latest.wrist.ns==job.seats.samples[-1].stamp):
                        before=(move_along,move_across)
                        move_along,move_across=tracker.steer(
                            job.seats.samples[-1].stamp,job.clock.monotonic_ns(),
                            move_along,move_across,(along,across),job.axis_geometric)
                        if before!=(move_along,move_across):
                            job.log('kalman_steer',stamp=job.seats.samples[-1].stamp,
                                    before=before,after=(move_along,move_across))
                    job.log('axis_correction',stamp=job.seats.samples[-1].stamp,
                             fused_mm=job.axis_fused,move_mm=[move_along,move_across],lock=lock)
                residual=-move_along*basis[:,0]-move_across*basis[:,1]
                effective=p+residual-gap*n
                offset=effective-t.xyz
                self.planar_shift=np.zeros(3)
                same=(self.previous_residual is not None and self.visual_goal is not None
                      and np.linalg.norm(self.visual_goal-t.xyz)<3
                      and abs(delta(getattr(self,'visual_angle',t.angle),t.angle))<.055)
                converging=bool(measured_free and getattr(job,'face_fit',None) is not None
                    and job.grip_ready() and job.free_observation() and 3.65<gap<=6.
                    and (job.prepare_tweak or job.cfg['trial_entry_mm']<math.hypot(*job.axis_geometric)<=job.cfg['converge_mm'])
                    and abs(dz)<=1.1 and math.degrees(tilt)<=1.1)
                if measured_free and job.cfg.get("micro_moves",True):
                    micro=MicroMove(effective,n.copy(),self.previous_residual.copy() if same else None,
                                    lock=lock,basis=basis.copy(),converging=converging,seat_preview=job.prepare_tweak,
                                    regulate=bool(job.single_stroke and job.free_observation()
                                        and job.grip_ready() and job.effort and not job.effort.error))
                    if converging:job.log('converging',radial_mm=math.hypot(*job.axis_geometric),gap=gap)
                if same or lock is not None:cmd=job.arm.commanded_tip()
                if same:
                    lead=cmd-p;lead-=n*(n@lead)
                    # Apply a bounded visual step to the live reference, including
                    # on reversal. Dropping the entire lead makes a sideways jump.
                    self.planar_shift=planar_increment(lead,residual,self.previous_residual)
                    job.log('visual_increment',error=residual,command_frame=self.planar_shift)
                self.previous_residual=residual.copy()
                self.visual_goal=t.xyz.copy()
                self.visual_angle=t.angle
                options=[(cost,point+offset+self.planar_shift if not free else point,R,free)
                         for cost,point,R,free in options]
                if lock is not None:
                    minor=move_along if lock=='along' else move_across
                    major=move_across if lock=='along' else move_along
                    cap=min(.19 if lock=='along' else .14,.30*abs(major))
                    minor=float(np.clip(minor,-cap,cap))
                    options=[(cost,locked_planar_goal(point,p,cmd,basis,lock,minor),R,False)
                             for cost,point,R,free in options if not free]
                # A missing shank can select a standard MoveL instead of
                # MicroMove. Keep the same anti-windup rule in that branch.
                if (micro is None and same and job.single_stroke and job.edge_mode
                        and job.free_observation() and job.grip_ready()
                        and job.effort is not None and not job.effort.error and 2.4<gap<=7.):
                    adjusted=[]
                    for cost,point,R,free in options:
                        final=point if free else approach_reference(p,cmd,point,effective,n)
                        if final is not point:
                            job.log('pending_reference',pending_mm=cmd-p,
                                     original_mm=point-cmd,requested_mm=final-cmd)
                        adjusted.append((cost,final,R,free))
                    options=adjusted
            else:
                self.previous_residual=None;self.visual_goal=None;self.planar_shift=np.zeros(3)
            if not job.occupied and job.edge_mode and not job.engaged and not options[0][3]:
                retry=job.progress.observe(p,t.xyz,options[0][1],gap,math.hypot(along,across),
                                            job.seats.samples,angle=max(abs(dz),math.degrees(tilt)))
                if retry is not False:
                    job.log("unchanged_approach",tip=p,face=t.xyz,goal=options[0][1],reobserve=retry)
                    self.previous_residual=None;self.visual_goal=None;self.planar_shift=np.zeros(3)
                    job.approach_sample=None
                    if gap<4.:
                        job.contact_start=(p.copy(),axes(t)[:,2])
                        retry_after_contact(job,"近场跟随停滞",precontact=True)
                        return False
                    if retry is None:
                        job.progress.clear()
                        job.reacquire(p,r)
                        return False
                    job.status("换高度复测","连续微调未产生位移，沿轴抬高后重新对中",.63)
                    job.arm.go(p+axes(t)[:,2]*8.,r,.5)
                    return False
            guard=None
            if (job.single_stroke and not job.occupied and (6.<gap<=32. or strip) and
                    not options[0][3] and entry_recovery.outside(job) and
                    getattr(job,'fixed_grip',None) is not None):
                floor=entry_recovery.standoff(gap,along,across,turn,tilt)
                if not job.grip_ready():floor=max(floor or 0.,min(gap,10.))
                if strip:
                    # Keep the higher of the actual and commanded heights.
                    # A grip-only witness never initiates an axial descent.
                    height=float((job.arm.commanded_tip()-t.xyz)@axes(t)[:,2])
                    options=entry_recovery.constrained_options(options,t,max(gap,height))
                    guard=max(3.65,gap-.25)
                    micro=None
                elif floor is not None:
                    floor=min(gap,floor)
                    options=entry_recovery.constrained_options(options,t,floor)
                    # A relative micro reference can otherwise reintroduce
                    # the previous axial command below the chosen plane.
                    if micro is not None and float((job.arm.commanded_tip()-t.xyz)@axes(t)[:,2])<floor-.1:
                        micro=None
                    guard=max(3.65,min(gap-.85,floor-1.25))
                elif gap>6.:guard=3.65
            title=("优先修正短边" if lock=='along' else "优先修正长边"
                   if lock=='across' else "转腕与对中" if options[0][3] else "下降精对准")
            job.status(title,detail,.42 if options[0][3] else .68)
            try:
                free_alignment=(not job.occupied and job.edge_mode and not job.engaged
                    and not job.contact_sent and job.contact_start is None and gap>4.
                    and not options[0][3]
                    and all((option[1]-t.xyz)@axes(t)[:,2]>=2.4 for option in options)
                    and entry_frames_for_lift(job.seats.samples,job.clock.monotonic_ns()))
                from .line_approach import choose
                job.arm.line_window=choose(job)
                previous_watch=job.arm.watch
                if guard is not None:
                    def watch_free():
                        previous_watch()
                        entry_recovery.check_flight(job,t,guard)
                    job.arm.watch=watch_free
                try:
                    if (getattr(job,"flow_watch",None) is not None and not job.occupied
                            and hasattr(job.arm,"alignment_context") and job.free_observation()
                            and not job.crossed_rim and not job.recheck_before_rim):
                        shot=job.tr.latest
                        if shot is not None and shot.cam is job.d.cam:
                            epoch=(id(shot.cam),getattr(shot.wrist,'generation',0),
                                   getattr(job,'separation_epoch',0))
                            job.arm.alignment_context=(epoch,t.xyz.copy(),float(t.angle))
                    job.arm.go(None,None,approach_rate(gap,options[0][3]),options=options,free_alignment=free_alignment,micro=micro)
                finally:
                    job.arm.watch=previous_watch
                    job.arm.line_window=None
                    if hasattr(job.arm,"alignment_context"):
                        job.arm.alignment_context=None
                if job.prepare_tweak:
                    job.preview_done=True
                    job.recenter_once=False
            except Unreachable:
                if gap<8 or job.engaged:raise
                # A different view updates the plane before the next solve.
                # Never pivot a connector that is already inside the socket.
                job.search+=1
                job.status("调整观察角度","当前路径不可达，换视角复测孔轴",.48)
                views=nearby_views(t.xyz,job.search,job.cfg,p,r)
                views=[v for v in views if np.linalg.norm(v[1]-p)>10 and v[2][:,2]@r[:,2]>0]
                if not views:raise
                job.arm.go(None,None,approach_rate(gap,True),options=views)
            return False
        return True

    def correct_rim_plane(self,job,target,p,r,gap):
        """Reuse live feedback at this height, including after a missed stroke."""
        now=job.clock.monotonic_ns()
        try:
            corrected=trim_at_rim(job,target,p,job.corrected_tip(p,r),r,now)
        except Replan:
            job.status("孔前定位","当前回正没有落稳，继续更新端面",.79)
            return False
        except Blocked as exc:
            if str(exc)!='受力但轴向无进展':raise
            job.status("孔前定位","当前回正未移动，等待下一组位置和负载观测",.79)
            return False
        if corrected:
            job.seats=SeatHistory()
            job.motion_frames.clear()
            job.approach_sample=job.entry_stamp=None
        else:
            job.status("孔前定位",f"当前轴距 {gap:.2f} mm，等待可用的轮廓和夹持观测",.78)
        return corrected

    def interrupted(self,job,exc):
        if getattr(exc,'scene_recheck',False):
            job._scene_recheck_ns=job.clock.monotonic_ns()
            job.tr.prediction=None
            job.log('entry_target_changed',stamp=job._scene_recheck_ns,reason=str(exc))
        job.log('rolling_entry_recheck',reason=str(exc),confirmed_contact=False)
        if job.single_stroke:
            job.outside_correction_used=True
            self.near_rim_trim_pending=True
            self.deadline=job.clock.monotonic()+12.
            job.air_break_kind='lateral'
            job.log('outside_correction_start',reason=str(exc),
                     outside_at_stop=isinstance(exc,OutsideOffset))
        # Cartesian.go has cancelled the suffix and anchored to
        # measured feedback. Re-observe while keeping the grip.
        job.recheck_before_rim=job.step_to_rim=True
        job.cfg['_slow_entry']=True
        job.recenter_once=True
        job.rolling_entry=job.direct_axis=False
        job.motion_frames.clear()
        job.seats=SeatHistory()
        job.approach_sample=job.entry_stamp=job.approach_since=None
        job.after_stroke_ns=job.contact_review_since=None
        job.status("复核入口",str(exc),.78)

    def reobserve(self,job,samples):
        if not job.edge_mode or not job.grip_ready() or not entry_frames_for_lift(samples,job.clock.monotonic_ns()):
            job.status("复核入口","核对线头外露、端面与夹持，未证实脱离前保持孔轴",.80)
            return False
        _,p,r=job.pose()
        tip=job.corrected_tip(p,r)
        origin,_,rim,_,n=job.baseline
        gap=min(float((tip-rim)@n),float((tip-job.target.xyz)@n))
        if self.near_rim_trim_pending:
            if (gap>.06 and mating.shape_permit(job,job.target,tip,r)
                and mating.shape_permit(job,job.target,job.arm.commanded_tip(),r)):
                self.near_rim_trim_pending=False
                self.rim_trim_applied=True
            else:
                self.rim_trim_applied=self.correct_rim_plane(job,job.target,p,r,gap)
                return False
        if (gap<=.75 and not self.rim_trim_applied) or any(s.entering or s.hidden for s in samples):
            job.status("复核入口","临近端面，继续确认相对位移",.81)
            return False
        if not self.rim_trim_applied and not free_entry.finish_air_check(job,samples,tip,job.clock.monotonic_ns()):return False
        job.log("entry_observed_free",gap=gap,tip=tip)
        job.recheck_before_rim=job.engaged=False
        self.rim_trim_applied=False
        job.air_break_kind=None
        if job.single_stroke:job.step_to_rim=False
        job._rim_review_ns=None
        job._takeover_reported=False
        if hasattr(job,'port_lock'):
            job.port_lock.clear()
            job.immersion.clear()
            job.immersion_state=None
            job.seat_track.clear()
            job.seat_estimate=None
            job.axial_latched=False
        job.frozen_slip=job.baseline=job.contact_start=None
        self.previous_residual=self.visual_goal=None
        job.stroke_stage=0
        job.seats=SeatHistory()
        job.entry_stamp=job.approach_sample=None
        return False

    def entry_pose(self,job):
        if not self.align(job,2.5):return None
        _,p,r=job.pose()
        along,across,gap,turn,tilt=self.entry_error(job,job.target,p,r)
        if (not job.axis_eligible or (not job.rolling_entry and
            not grip_entry(job,job.seats.samples,job.clock.monotonic_ns(),gap))):
            job.approach_sample=None
            return None
        along,across=job.axis_entrance
        if job.direct_axis:
            if not (3.5<gap<=6. and job.axis_eligible
                    and (job.rolling_entry or stable_axis(job.seats.samples,job.clock.monotonic_ns()))):
                job.direct_axis=False
                return None
        elif (job.edge_mode and job.axis_eligible and
              abs(turn)<=math.radians(1.1) and tilt<=math.radians(1.1)
              and 0<gap<=3.5 and grip_entry(job,job.seats.samples,job.clock.monotonic_ns(),gap)):
            job.direct_axis=True
        n=axes(job.target)[:,2]
        if not job.rolling_entry and job.cfg.get('_servo_entry'):
            from .approach_servo import before_entry, lateral
            commanded=job.arm.commanded_tip()
            lead=lateral(commanded-p,n)
            aligned_reference=(job.single_stroke and abs(float((commanded-p)@n))<.70
                and mating.shape_permit(job,job.target,commanded,r))
            if (not aligned_reference and (not job.single_stroke or np.linalg.norm(lead)>.18)
                and before_entry(job,p,r,job.target,gap)):
                return None
        if self.deadline is not None:
            job.log('outside_correction_complete',gap=gap,along=along,across=across)
            self.deadline=None
        return p,r,n

    def capture_settled(self,job,base,original_base,raw,depth,now):
        # A full-depth command can lead the actual tip. Do not immediately
        # resend it while the tip is still following the first reference.
        if job.capture_progress is None or abs(job.capture_progress[1]-depth)>.10:
            job.capture_progress=(now,depth)
        n=base[-1]
        command=job.arm.commanded_tip()
        lead=command-raw
        axial_lead=float(-lead@n)
        cross=float(np.linalg.norm(lead+n*axial_lead))
        paired=(base is not original_base and job.axial_latched and
                0<=now-getattr(job,'coupled_stamp',0)<180_000_000)
        if cross>.24 and not paired:
            job.status("复核啮合","核对相对侧移与跟随反馈",.91)
            job.review_wait("未确认共同位移")
            return False
        if abs(axial_lead)>.20 or cross>.24:
            if job.completion_held or now-job.capture_progress[0]<200_000_000:
                if job.completion_held:job.review_wait("跟随残差仍未消退")
                job.status("确认已啮合","等待原行程跟随完成",.91)
                return False
            state=job.arm.read()
            if state.get('motion_active') or state.get('cartesian_trajectory_active') or any(abs(j["dq_rad_s"])>.04 for j in state["joints"]):return False
            from ..cartesian_pacing import hold_measured
            job.arm.poll()
            hold_measured(job.d.arm)
            job.completion_held=True
            job.capture_progress=None
            job.after_stroke_ns=job.clock.monotonic_ns()
            job.seats.samples.clear()
            job.log("capture_anchor",lead_mm=axial_lead,cross_mm=cross,depth=depth)
            job.status("确认已啮合","消除已停稳的旧指令误差，复测后只补剩余行程",.91)
            return False
        return True

    def release_ready(self,job):
        if getattr(job,'coupled_shift',None) is not None and not job.coupled_anchor:
            from ..cartesian_pacing import hold_measured
            state=job.arm.read()
            if state.get("motion_active") or any(abs(x["dq_rad_s"])>.04 for x in state['joints']):
                return False
            # Once a common displacement has settled, relinquish the
            # old lateral spring reference before opening the jaw.
            job.arm.poll()
            hold_measured(job.d.arm)
            job.coupled_anchor=True
            job.after_stroke_ns=job.clock.monotonic_ns()
            job.seats.samples.clear()
            job.log("settled_common_hold",shift=job.coupled_shift)
            return False
        return True
