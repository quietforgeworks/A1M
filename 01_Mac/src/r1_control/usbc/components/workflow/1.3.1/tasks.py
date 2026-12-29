"""Independent attended USB tasks. One writer, latest observations only."""
import time,json,math

from collections import deque
import numpy as np
from drive import qdeg
from ..ai_supervisor import AISession
from .insertion_guard import finishing_rate,Blocked,entry_frames,retreat_visible as entry_frames_for_lift,relative_motion
from .insertion_guard import contact_reference
from .insertion_guard import EntryRecheck,continuation_frames
from .torque import sustained_load
from .geometry_usb import profile,tip_pose,Target,delta
from .contracts import Replan,Unreachable
from .cartesian_guidance import controller
from .seating import SeatHistory,insertion_progress,seated_after_settling,recent_three,relative_seat
from .search import view,nearby_views
from .recenter import recenter_if_needed
from .slip import SlipTracker
from .port_frame import axes,errors

from .precision import ApproachProgress,paired_motion,exposed_free_window
from .precision import axis_window

from .coupled import matched_base
from . import mating,free_entry,axial_capture
from .camera_priority import wrist_owns
from .world_model import exposure_angles

from . import continuation

from .modules.assembly import DEFAULT
from .modules.workflow import TerminalReview, GripChanged, Changed, retry_after_contact as retry_after_contact
from .cartesian_guidance import retry_projection as retry_projection

class Job:
    modules=DEFAULT
    fixed_grip=None
    grip_reseat_required=False
    single_stroke=False
    paired_estimator=None
    edge_estimator=None
    flow_watch=None
    stop_window=False
    confirmed_approach=False
    direct_axis=False
    approach_sample=None
    approach_since=None
    approach_gap=None
    misses=0
    entry_checks=0
    entry_stamp=None
    occupied=False
    axis_evidence=None
    def __init__(self,desktop,phase,feed,file,force_percent=100):
        # Both attended USB tasks use the operator's explicit full grip setting.
        # This is independent of axial effort and of DEX1 hardware protection.
        self.force_percent=100
        self.force_scale=AISession.grip_force_fraction(self.force_percent)
        self.d=desktop;self.phase=phase;self.tr=desktop.usb
        self.progress=ApproachProgress()
        self.cfg=profile()
        self.file=file
        self.modules=getattr(desktop,'modules',DEFAULT)
        self.modules.bind(self,feed)
        from .estimation import options
        factory=getattr(self.modules.position,"paired_track",None)
        if options().relative and factory is not None:
            self.paired_estimator=factory()
            self.edge_estimator=factory()
        self.arm.view_context=self.view_context
        self.jaw=AISession(desktop.op,None,desktop.cancel.is_set).jaw
        self.last=None;self.target=None;self.anchor=None;self.seq=-1
        self.search=0;self.near=False;self.engaged=False;self.fails=0
        self.baseline=None;self.history=deque(maxlen=50);self.shift=0;self.stable_scene=None
        self.scanning=False;self.found=None;self.observing=False
        self.seats=SeatHistory();self.finishing=False;self.opened=False;self.contact_goal=None
        self.contact_sent=False
        self.contact_retries=0
        self.air_breaks=0
        self.air_break_kind=None
        self.shoulder_reference=None
        self.shift_warning=None
        self._wrist_scene_pair=None
        from .scene_registration import SceneRegistration
        self.scene_registration=SceneRegistration()
        self.coupled_shift=None;self.coupled_anchor=False
        self.precontact_retries=0
        self.pair_misses=0
        self.partial_baseline=None
        self.hold_for_contact=False
        self.release_started=False
        self.axis_no_motion=0
        self.lift_no_motion=0
        self.after_stroke_ns=None
        self.contact_review_since=None
        self.rolling_entry=self.recheck_before_rim=self.step_to_rim=False
        self.stop_window=False
        self.completion_sent=self.completion_held=False
        self.stroke_reference=self.capture_progress=self.contact_decision=None
        self.last_assessment_ns=0
        self.last_vision_log_ns=0
        self.scan_hint=None
        self.confirmed_approach=False
        self.center_history=None;self.center_attempts=0
        self.motion_frames=deque(maxlen=3)
        self.camera_outage=None
        self.stroke_stage=0;self.contact_start=None
        self.global_lock=None;self.vision_lost=None;self.latest_global=None;self.edge_mode=False
        self.pending_view=False
        self.reset_models()
    @property
    def motion(self):
        return controller(self)

    @property
    def clock(self):
        return time

    def reset_models(self):
        if self.paired_estimator is not None:self.paired_estimator.clear()
        if self.edge_estimator is not None:self.edge_estimator.clear()
        if not self.occupied:mating.reset(self)
    def log(self,event,**fields):
        self.file.write(json.dumps(dict(time=time.monotonic(),event=event,**fields),
            default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x),ensure_ascii=False)+'\n')
        self.file.flush()
    def status(self,title,detail,progress):
        # Keep a single clear status after unloading a completed reference.
        # A transient optical classification must not hide the hand-off.
        review=getattr(self,'_stationary_review',None)
        if getattr(self,'recheck_before_rim',False) and not self.occupied:
            if getattr(self,'_rim_review_ns',None) is None:
                self._rim_review_ns=time.monotonic_ns()
            review=(self._rim_review_ns,'入口外露证据不足')
        if (review is not None and not self.finishing and not getattr(self,'recovering',False)
            and not self.occupied and (self.engaged or self.contact_sent)
            and time.monotonic_ns()-review[0]>=2_000_000_000):
            if not getattr(self,'_takeover_reported',False):
                self.log('takeover_available',reason=review[1],held=True)
                self._takeover_reported=True
            title="可接管"
            detail="保持夹持，继续识别。按暂停接管。"
            progress=.91
        # Coalesce only passive vision waits. Faults, obstruction, and
        # motion transitions must never be delayed by the display filter.
        passive=title in ('等待卸力 · 持续复核','等待端面稳定','入口对中','孔外待卸力','重新取景','等待端面重现','保留遮挡位置','重新定位',
                        '退离前复测','复核夹持','入口复测','复核线头')
        if passive and not self.occupied and not (self.engaged or self.contact_sent):
            now=time.monotonic()
            if now<getattr(self,'_next_wait_display',0.):return
            self._next_wait_display=now+.55
        else:self._next_wait_display=0.
        if (title,detail)==self.last:return
        self.last=title,detail
        self.phase('usb',title,detail,progress)
        self.log('phase',title=title,detail=detail)
    def pose(self):
        q=qdeg(self.arm.read())
        p,r=tip_pose(q,self.cfg)
        return q,p,r
    def fresh(self,after=None):
        start=time.monotonic_ns()
        last_check=start
        if after is None:after=start
        while True:
            self.arm.poll()
            self.check_approach_time()
            s=self.tr.next_after(self.d.cam,after)
            now=time.monotonic_ns()
            if s is not None and after<s.wrist.ns<=now:return s
            if now-last_check>250_000_000:
                # A camera outage does not suspend motor-health checks.
                state=self.arm.read()
                if not self.occupied and not self.finishing:self.check_held(state)
                last_check=now
            if now-start>600000000:
                if not self.occupied and (self.engaged or self.contact_sent):
                    self.review_wait("接触时腕部相机中断")
                self.status("等待腕部新帧","画面恢复后从当前位置继续",.45)

    def view_context(self, spec):
        # Only search and pre-insertion observation moves. Never filter a
        # stroke, a release, an extraction, or a commanded return to safety.
        if (self.engaged or self.contact_sent or self.finishing or self.opened
                or self.hold_for_contact or self.baseline is not None
                or self.contact_start is not None or self.recheck_before_rim
                or getattr(self,'recovering',False) or self.arm.return_wrist):
            return None
        if not (self.scanning or self.arm.observation_only or spec is not None):
            return None
        shot = self.tr.latest
        if shot is None or shot.cam is not self.d.cam:
            return None
        identity = (id(shot.cam), getattr(shot.scene,'generation',0),
                    getattr(shot.wrist,'generation',0), spec is not None)
        # Scene anchors are pixels. Only a measured anchor can reset history.
        anchor = self.anchor if shot.point is not None else None
        return identity, anchor

    def check_approach_time(self):
        self.motion.observe_deadline(self)
        if self.flow_watch is not None:
            self.flow_watch.check(self)

    def exposure_pose(self,stamp,fallback=None,*,wait=False):
        trace=getattr(self,'effort',None)
        if trace is None:return fallback
        # During insertion never substitute the current pose for a missing
        # exposure timestamp. Outside motion we can wait briefly for a bracket.
        for attempt in range(5 if wait else 1):
            if trace.error:raise RuntimeError("插入反馈不可用，保持夹持 · "+str(trace.error))
            matched=trace.pose_at(stamp)
            if matched is not None and np.shape(matched)==(7,) and np.isfinite(matched).all():
                return np.asarray(matched,float)
            if wait and attempt<4:
                self.arm.poll()
                self.d.cancel.wait(.005)
        self.pair_misses+=1
        if self.pair_misses==1 or self.pair_misses%20==0:
            self.log('pose_unpaired',wrist_ns=stamp,count=self.pair_misses)
        return None
    def free_observation(self):
        return not (self.occupied or self.engaged or self.contact_sent or self.hold_for_contact
                    or self.finishing or self.contact_start is not None or self.baseline is not None)

    def keep_motion_frame(self,s,q,seen):
        """Carry matched geometric observations across a free-space leg."""
        if (not self.free_observation() or self.effort is None
            or not getattr(self.arm,"dispatched",False) or seen is None
            or getattr(s.face,"recenter_only",False) or getattr(s.face,"radius",0.)>=.70
            or (s.seat is not None and (s.seat.obstructed or s.seat.hidden or s.seat.entering))):
            self.motion_frames.clear()
            return
        if self.motion_frames:
            prior,_,old=self.motion_frames[-1]
            if (not 0<s.wrist.ns-prior.wrist.ns<130_000_000 or s.cam is not prior.cam
                or not paired_motion(seen.xyz,old.xyz,seen.angle,old.angle)):
                self.motion_frames.clear()
        self.motion_frames.append((s,q.copy(),seen))

    def ready_observations(self,p,*,locate=False):
        """A window is single-use. Neither the rim nor a contact may use it."""
        frames=getattr(self,'motion_frames',None)
        if not frames:return ()
        samples=tuple(frames)
        if not locate:frames.clear()
        if not self.free_observation() or self.misses or self.entry_stamp is not None:return ()
        s,q,seen=samples[-1]
        live=self.tr.latest
        now=time.monotonic_ns()
        if (s.cam is not self.d.cam or live is None or live.wrist is None or live.cam is not s.cam
            or live.wrist.ns!=s.wrist.ns or not 0<=now-s.wrist.ns<120_000_000
            or now-samples[0][0].wrist.ns>300_000_000):return ()
        close=(p-seen.xyz)@axes(seen)[:,2]<=6.
        if np.linalg.norm(tip_pose(q,self.cfg)[0]-p)>2.5:return ()
        if self.target is not None and (
                np.linalg.norm(seen.xyz-self.target.xyz)>4.
                or abs(delta(seen.angle,self.target.angle))>.055):return ()
        if self.target is not None:close=close or (p-self.target.xyz)@axes(self.target)[:,2]<=6.
        if close:
            # A settled measured tail can replace the FIRST observation
            # group only. The independent later group remains mandatory.
            if (locate or self.target is None or len(samples)!=3 or not self.grip_ready()
                or not entry_frames(self.seats.samples,now)
                or not all(getattr(obs.face,'edge',None) is not None and obs.seat is proof
                   and np.linalg.norm(tip_pose(pose,self.cfg)[0]-p)<=.12
                   for (obs,pose,_),proof in zip(samples,self.seats.samples))):return ()
            self.stop_window=True
        if locate and len(samples)<2:return ()
        if not locate:
            self.log('rolling_observations',count=len(samples),latest_age_ms=(now-s.wrist.ns)/1.e6,
                     first_ns=samples[0][0].wrist.ns,last_ns=s.wrist.ns)
        return samples

    def watch(self):
        s=self.tr.latest
        # Time-align moving observations to measured feedback, never the commanded endpoint.
        state=self.arm.read()
        if not self.occupied:self.check_held(state)
        if getattr(self.arm,'return_wrist',False) is True:
            from .removal import loaded
            if getattr(self.arm,'exit_load',None) is not None:
                self.arm.exit_load.check(time.monotonic())
            if (not loaded(state['gripper']) or not s or not s.live() or s.cam is not self.d.cam
                or getattr(s,'contact_occluded',False) or (s.seat and s.seat.obstructed)):
                raise RuntimeError("腕部回限时夹持或画面变化，保持当前位置")
        feedback=qdeg(state)
        if not getattr(self.arm,"dispatched",False):self.motion_frames.clear()
        if not s or not s.live() or s.cam is not self.d.cam:
            self.motion_frames.clear()
            if (self.free_observation() and getattr(self.arm,'clear_flight',False)
                and getattr(self.arm,'dispatched',False) and
                tip_pose(feedback,self.cfg)[0][2]-self.cfg['face_z_mm']>=30.):
                now=time.monotonic()
                if self.camera_outage is None:
                    self.camera_outage=now
                    self.log("camera_gap",stage="free_flight")
                if now-self.camera_outage<.25:return
            raise Replan("等待腕部画面恢复")
        self.camera_outage=None
        if self.occupied and not self.engaged and getattr(s,'contact_occluded',False):
            self.motion_frames.clear()
            wrist_owns(self,s)
            raise Replan("夹取区遮挡，清晰后自动接续")
        if not self.occupied and s.wrist.ns<=self.seq:
            mating.near_crossing(self,feedback,time.monotonic_ns())
        self.history.append((time.monotonic_ns(),feedback))
        if s.wrist.ns<=self.seq:return
        stamp,q=min(self.history,key=lambda row:abs(row[0]-s.wrist.ns))
        fallback=q if abs(stamp-s.wrist.ns)<=50000000 else None
        q=exposure_angles(self,s,self.exposure_pose(s.wrist.ns,fallback))
        if (q is not None and not self.occupied and hasattr(self,'port_lock')
            and (self.engaged or self.contact_sent or getattr(self.port_lock,'free_reference',False))):
            s=self.port_lock.evaluate(self,s,q,time.monotonic_ns())
        if not self.occupied:self.track_slip(s,state['gripper'],moving=True)
        weak=bool(getattr(s.face,'recenter_only',False) or getattr(s.face,'terminal_only',False))
        if not self.occupied and (self.seats.last_stamp is None or s.wrist.ns>self.seats.last_stamp):
            valid=q is not None and not weak and s.seat is not None and s.seat.stamp==s.wrist.ns
            self.seats.add(s.seat if valid else None)
            self.entry_vision=(s,q.copy()) if valid else None
        wrist_active=wrist_owns(self,s)
        registration=getattr(self,'scene_registration',None)
        if (registration is not None and self.cfg.get('_servo_entry') and not self.occupied
            and not self.scanning and self.target is not None and not self.finishing):
            now_ns = time.monotonic_ns()
            if self.free_observation() and registration.displaced(self,s,now_ns) is not None:
                raise Changed('全局连续观测确认充电器移位，取消原孔位轨迹')
            if (self.engaged and self.baseline is not None and not self.contact_sent
                and not self.stroke_stage and not self.crossed_rim and not self.hold_for_contact
                and self.contact_start is None and not self.recheck_before_rim
                and registration.displaced(self,s,now_ns,approaching=True) is not None):
                _,_,rim,_,normal = self.baseline
                tip,rotation = tip_pose(feedback,self.cfg)
                positions = (tip,self.corrected_tip(tip,rotation),self.arm.commanded_tip())
                if min(float((point-rim)@normal) for point in positions)>2.4:
                    exc=EntryRecheck('全局确认充电器已移走，撤销旧孔的下探并重新取景')
                    exc.scene_recheck=True
                    raise exc
                raise Blocked('入口附近目标移动，复核是否脱离')
        if (s.face is not None and not weak and s.point is not None and s.scene is not None
            and 0<=s.scene.age<.23 and getattr(getattr(s,'forecast',None),'observed',False)):
            self._wrist_scene_pair=(s.cam,s.scene.ns,s.point.copy())
        if (self.cfg.get('_servo_entry') and self.free_observation() and self.arm.clear_flight
            and getattr(self,'_view_pixel',None) is not None and s.scene is not None
            and (self.scanning or not wrist_active)):
            from .stable_view import confirmed
            measured=confirmed(self,s)
            if measured is not None and np.linalg.norm(measured-self._view_pixel)>12.:
                raise Changed('连续全局观测确认端面移位，平滑改道')
        if wrist_active:self.global_hits=0
        global_new=not wrist_active and s.scene is not None and s.scene.age<.3 and s.scene.ns!=getattr(self,"scene_stamp",None)
        if global_new:
            self.scene_stamp=s.scene.ns
            if s.point is not None:
                self.latest_global=(s.scene.ns,s.point.copy())
                anchor=self.global_lock if self.global_lock is not None else self.anchor
                shifted=anchor is not None and np.linalg.norm(s.point-anchor)>12
                self.global_hits=(getattr(self,'global_hits',0)+1) if shifted else 0
            else:self.global_hits=0
        if self.target is None and not self.engaged and getattr(self,'global_hits',0)>=2:
            raise Changed("全局确认充电器已移位")
        if self.target is not None and not self.occupied and s.face is None and self.engaged and getattr(self,'global_hits',0)>=2:
            raise Changed("端面移位，复核是否仍啮合")
        if self.target is not None and not self.engaged:
            if s.face is None:
                if self.vision_lost is None:self.vision_lost=time.monotonic()
                from .high_recovery import allow_offscreen
                if (getattr(self,'global_hits',0)>=2 or (self.near and time.monotonic()-self.vision_lost>.30
                    and not allow_offscreen(self,s,q,time.monotonic_ns()))):
                    raise Changed("端面移出，切换双摄重新定位")
            else:self.vision_lost=None
        if q is None:
            self.motion_frames.clear()
            # A frame can arrive a few milliseconds before the newer motor
            # sample. Check it again next poll without blocking motor guards.
            if time.monotonic_ns()-s.wrist.ns>=45_000_000:self.seq=s.wrist.ns
            if self.scanning:self.found=None
            if not self.occupied and (self.engaged or self.contact_sent or self.contact_start is not None):
                if getattr(self,"unpaired_since",None) is None:self.unpaired_since=time.monotonic()
                elif time.monotonic()-self.unpaired_since>.25:raise Blocked("持续缺少拍摄位姿，暂停轴向动作")
            return
        self.seq=s.wrist.ns
        self.unpaired_since=None
        if not self.occupied and self.target is not None and not self.scanning:
            mating.observe(self,s,q,time.monotonic_ns(),free=self.free_observation())
            mating.near_crossing(self,feedback,time.monotonic_ns())
        if not self.free_observation() or weak or s.face is None:self.motion_frames.clear()
        if self.scanning:
            candidate=(Target.observe(q,s.face,s.wrist.image.shape,self.cfg)
                if s.face is not None and not getattr(s.face,'recenter_only',False)
                and (s.face.slot or self.occupied or s.face.edge is not None) else None)
            self.keep_motion_frame(s,q,candidate)
            if candidate is not None:
                last=self.found
                self.found=s.face.center
                if last is not None and np.linalg.norm(last-s.face.center)<40:
                    # A valid sighting is not a stop request. End the already
                    # checked observation leg on its bounded deceleration. Use
                    # the moving sighting as a search hint only, never for entry.
                    self.observing=True
                    self.scan_hint=(s.wrist.ns,candidate,s.wrist.image.shape)
                    self.status("捕获端面","观察段减速到位后，用腕部新帧精定位",.36)
            else:self.found=None
        if self.target is not None:
            self.tr.prediction=self.target.predict(feedback,s.wrist.image.shape)
        if not weak and s.face is not None and (s.face.slot or s.face.edge is not None) and self.target is not None:
            seen=Target.observe(q,s.face,s.wrist.image.shape,self.cfg)
            self.keep_motion_frame(s,q,seen)
            if seen is not None:
                shifted=np.linalg.norm(seen.xyz[:2]-self.target.xyz[:2])
                turned=abs(delta(seen.angle,self.target.angle))>.25
                # A fixed-height single-frame reconstruction can disagree with
                # multiview depth even for a stationary port. Compare like
                # measurements by projecting the fitted target at exposure.
                predicted=self.target.predict(q,s.wrist.image.shape)
                separated=True
                if predicted is not None:
                    drift=np.linalg.norm(predicted.center-s.face.center)
                    separated=drift>max(9.,.13*np.linalg.norm(predicted.axis))
                moved=(separated and shifted>(5 if self.near else 18)) or (turned and self.near)
                if moved and self.shift and self.found is not None and np.linalg.norm(self.found-seen.xyz[:2])<4:
                    raise Changed("腕部连续观测到充电器移位")
                self.shift=int(moved)
                self.found=seen.xyz[:2] if moved else None
    def recenter(self,s,q,p,r):
        if (self.near or self.engaged or self.contact_sent or self.hold_for_contact
                or self.finishing or self.baseline is not None or self.contact_start is not None):
            return False
        face=getattr(s,'face',None)
        if getattr(face,'recenter_only',False) or getattr(face,'radius',0.)>=.70:
            self.cfg.pop('_live_face',None)
        if not recenter_if_needed(self,s,q,p,r):return False
        if hasattr(self,"motion_frames"):self.motion_frames.clear()
        self.approach_sample=self.entry_stamp=self.approach_since=self.approach_gap=None
        self.entry_checks=self.axis_no_motion=0
        self.seats=SeatHistory()
        self.edge_mode=self.direct_axis=self.confirmed_approach=False
        return True
    def locate(self):
        self.cfg.pop('_live_face',None)
        recent=self.ready_observations(self.pose()[1],locate=True) if getattr(self,"motion_frames",None) else ()
        if recent:
            s,q,_=recent[-1]
            _,p,r=self.pose()
        else:
            s=self.fresh()
            q,p,r=self.pose()
            if not self.occupied:
                self.track_slip(s,self.check_held(self.arm.read()))
                if not self.apply_grip([]):return
        wrist_active=wrist_owns(self,s)
        if not self.occupied and getattr(s,'scene',None) and hasattr(self,'scene_registration'):
            self.scene_registration.camera(s,self.cfg,self.tr)
        if not self.occupied and getattr(s.face,'terminal_only',False):
            self.hold_for_contact=True
            self.status('检测到套管贴近端面','保留夹持，等待新的外露观测',.24)
            return
        if not self.occupied and self.cfg.get('_servo_entry'):
            from .stable_view import high_view
            if high_view(self,s,p,r):return
        if not getattr(s.face,'recenter_only',False):self._peripheral_transfer=None
        if getattr(s,'contact_occluded',False):
            self.status('等待操作区恢复','目标仍在腕部视野，遮挡消失后继续',.21)
            return
        if not self.occupied and isinstance(getattr(self.arm,'wrist_anchor',None),np.ndarray):
            from .removal import loaded
            if (not self.free_observation() or not self.grip_ready() or not loaded(self.arm.read()['gripper'])
                or not s.live() or s.cam is not self.d.cam or not self.exposed_axis(s)
                or (s.face is None and (s.point is None or not s.scene or s.scene.age>.22))
                or mating.fresh_lip(s,self.cfg) is None):
                self.status('核对腕部起点','保持夹持，等待外露线头与目标',.15)
                return
            if (s.seat and (s.seat.obstructed or s.seat.hidden or s.seat.entering)
                or getattr(s,'contact_occluded',False) or self.grip_slip.status!='stable'):
                self.status('等待腕部净空','线头或目标被遮挡，保持当前位置',.15)
                return
            if min(p[2],self.arm.commanded_tip()[2])<self.cfg['face_z_mm']+34.:
                from .scene_transfer import Transfer,_free
                track=getattr(self,'_low_departure',None)
                if track is None or track.cam is not s.cam:
                    track=self._low_departure=Transfer(s.cam)
                track.sample([s],time.monotonic_ns())
                if not _free(self,track,time.monotonic_ns()):
                    self.status('低位回限','等待外露金属、夹持和卸载反馈',.16)
                    return
                from .insertion_guard import StrokeMonitor
                self.arm.exit_load=StrokeMonitor(self.effort,np.array([0.,0.,-1.]),self.cfg,time.monotonic())
                self._low_departure=None
            self.status('腕部向内回限','保持夹持，回到工作范围',.17)
            self.arm.observation_only=self.arm.return_wrist=True
            try:self.arm.go(None,None,rate=.4,transit=True)
            finally:
                self.arm.observation_only=self.arm.return_wrist=False
                self.arm.wrist_anchor=None
                self.arm.exit_load=None
            self.motion_frames.clear()
            self.tr.prediction=None
            return
        if s.face is not None and getattr(self.arm,'departing',None)!='observing':
            if not recent:q=exposure_angles(self,s,self.exposure_pose(s.wrist.ns,q,wait=True))
            if q is None:
                self.status("等待位姿同步","腕部新帧尚未与实测关节位置配对",.14)
                return
            if (not self.occupied and getattr(s.face,'recenter_only',False) and
                (p[2]-self.cfg['face_z_mm']<33. or getattr(self,'center_attempts',0)>=5)):
                from .scene_transfer import take_over
                if take_over(self,[s],time.monotonic_ns(),peripheral=True):return
            if not self.occupied and p[2]<self.cfg.get('face_z_mm',74.)+33. and self.effort is not None:
                from .observation_lift import request
                if request(self,s,q,p,r,time.monotonic_ns()):return
            if self.recenter(s,q,p,r):return
            t=None if getattr(s.face,'recenter_only',False) else Target.observe(q,s.face,s.wrist.image.shape,self.cfg)
            if t is not None:
                self._global_fallback=None
                self.shift=0;self.found=None;self.target=t;self.motion.reset()
                self.global_hits=0;self.vision_lost=None;self.pending_view=False
                self.global_lock=None if s.point is None else s.point.copy()
                return
        if wrist_active:
            if not self.occupied and s.face is not None and self.free_observation():
                from .scene_guidance import guide
                if guide(self,s,p,r,time.monotonic_ns(),unresolved=True):return
            self.status('双摄定位','腕部未解出端面，按新全局观测重新取景',.23)
            return
        from .scene_transfer import take_over
        if not self.occupied and take_over(self,[s],time.monotonic_ns()):return
        from .scene_guidance import guide,coarse_world
        if guide(self,s,p,r,time.monotonic_ns()):return
        if getattr(s,'forecast',None) is not None and s.point is None:
            self.status('等待端面重现','预测已过期或存在遮挡，保留最近方向',.13)
            return
        fresh_scene=s.point is not None and s.scene is not None and 0<=s.scene.age<.3
        if fresh_scene:
            if self.anchor is None and (s.face is None or getattr(s.face,'recenter_only',False)):
                old=self.stable_scene
                self.stable_scene=(s.scene.ns,s.point)
                if old is None or s.scene.ns<=old[0] or np.linalg.norm(old[1]-s.point)>4:
                    self.status("全局定位","等待充电器本体位置稳定",.13)
                    return
            if self.anchor is not None and np.linalg.norm(s.point-self.anchor)>12:
                self.anchor=None;self.target=None;self.tr.prediction=None
                self.status("重新定位","等待充电器稳定",.14)
                return
            self.anchor=s.point.copy()
            self.anchor_stamp=s.scene.ns
        if self.pending_view and not self.engaged:
            self.pending_view=False
            self.reacquire(p,r)
            return
        recent_anchor=0<=time.monotonic_ns()-getattr(self,"anchor_stamp",0)<500_000_000
        if self.anchor is None or (not fresh_scene and not (self.observing and recent_anchor)):
            self.status("定位充电器","等待本体端面进入全局或腕部画面",.1)
            return
        pt=coarse_world(self.anchor,self.cfg)
        pt,R,turn,pitch=view(pt,self.search,self.cfg)
        self.search+=1
        self.status("调整充电器视角" if self.observing else "靠近充电器",
                    f"水平 {turn:+d}°   ·   俯仰 {pitch:+d}°   ·   到位后用新帧精定位",.25)
        self.scanning=True
        self.found=None;self.scan_hint=None
        try:
            if not self.observing:
                candidates=nearby_views(coarse_world(self.anchor,self.cfg),self.search-1,self.cfg,p,r)
                self.arm.go(None,None,1.45,options=candidates)
                self.observing=True
                return
            for scale in (1.,.65,.35):
                pt,R,turn,pitch=view(coarse_world(self.anchor,self.cfg),self.search-1,self.cfg,scale)
                try:
                    self.arm.go(pt,R,1.32,transit=False)
                    self.observing=True
                    break
                except Unreachable:
                    if not (turn or pitch) or scale==.35:
                        alternatives=nearby_views(coarse_world(self.anchor,self.cfg),self.search-1,self.cfg,p,r)
                        self.arm.go(None,None,1.32,options=[v for v in alternatives if np.linalg.norm(v[1]-p)>4])
                        break
        except BaseException:
            # An aborted scan has no completed observation pose.
            self.scan_hint=None
            raise
        finally:
            self.scanning=False
            hint=self.scan_hint
            self.scan_hint=None
            if hint is not None and 0<=time.monotonic_ns()-hint[0]<350_000_000:
                self.tr.prediction=hint[1].predict(self.pose()[0],hint[2])
    def reacquire(self,p,r):
        self.cfg.pop('_live_face',None)
        self.motion_frames.clear()
        self.status("重捕获端面","从当前姿态选择可达观察高度",.45)
        safe_view=max(float(self.cfg['face_z_mm'])+42.,float(p[2])+12.)
        heights=[safe_view,p[2]+16.,p[2]+10.,p[2]+24.,p[2]+6.]
        options=[(i*2.,np.r_[p[:2],z],r,False) for i,z in enumerate(heights)]
        from .view_recovery import recovery_options
        self.arm.go(None,None,.85,options=recovery_options(self,p,r,options))
        self.near=False
        self.observing=False
        self.global_hits=0
    def refine(self):
        self.confirmed_approach=False
        self.stop_window=False
        self.axis_evidence=None
        self.symmetry_cue=None
        q,p,r=self.pose()
        shape=(1080,1920,3)
        self.tr.prediction=(None if self.misses or getattr(self,'_scene_recheck_ns',None) is not None
                            else self.target.predict(q,shape))

        observed=[];frames=[];poses=[];held=[];last_shot=None;valid_stamp=None;unpaired=False
        recent=self.ready_observations(p)
        shots=[];matched_shots=[]
        for frame_index in range(3):
            # Keep paired free-flight observations, then acquire only the
            # missing exposures. Entry and post-stroke windows are new.
            last_stamp=last_shot.wrist.ns if last_shot is not None else None
            cached=frame_index<len(recent)
            if cached:s,q,_=recent[frame_index]
            else:
                if (frame_index==0 and self.free_observation() and self.entry_stamp is not None
                    and 0<time.monotonic_ns()-self.entry_stamp<200_000_000):
                    last_stamp=self.entry_stamp
                s=self.fresh(last_stamp)
            if last_stamp is not None and s.wrist.ns-last_stamp>400_000_000:
                observed.clear();frames.clear();poses.clear();held.clear()
                shots.clear();matched_shots.clear()
                self.approach_sample=None;self.entry_stamp=None;self.tr.prediction=None
                self.seats=SeatHistory()
                if not self.engaged and not self.contact_sent:
                    self.fit.clear();controller(self).reset()
            if not self.occupied and (self.engaged or self.contact_sent or getattr(getattr(self,'port_lock',None),'free_reference',False)) and hasattr(self,'port_lock'):
                paired=self.exposure_pose(s.wrist.ns,wait=True)
                if paired is not None:s=self.port_lock.evaluate(self,s,paired,time.monotonic_ns())
            wrist_owns(self,s)
            if self.occupied and not self.engaged and getattr(s,'contact_occluded',False):
                self.status('夹取区遮挡','保留腕部取景位置，恢复后继续靠近',.54)
                return False
            last_shot=s
            shots.append(s)
            if not self.occupied and not cached and getattr(self,'slip_tracker',None) is not None:
                self.track_slip(s,self.check_held(self.arm.read()))
            if s.face is None:
                if not self.occupied:
                    self.seats.add(None)
                    if self.engaged or self.contact_sent:
                        q0=self.exposure_pose(s.wrist.ns)
                        mating.observe(self,s,q0,time.monotonic_ns(),free=False)
                continue
            if (not self.occupied and getattr(s.face,'terminal_only',False)
                and not (self.engaged or self.contact_sent)):
                self.hold_for_contact=True
                self.seats.add(None)
                self.status('检测到套管贴近端面','保留夹持，等待新的外露观测',.82)
                return False
            if not cached:
                q,p,r=self.pose()
                q=exposure_angles(self,s,self.exposure_pose(s.wrist.ns,q,wait=True))
            if q is None:
                unpaired=True
                if not self.occupied:self.seats.add(None)
                self.entry_stamp=self.approach_sample=None
                continue
            if not self.occupied:
                mating.observe(self,s,q,time.monotonic_ns(),free=self.free_observation())
            if frame_index==2 and self.recenter(s,q,p,r):return False
            if getattr(s.face,'recenter_only',False):
                self.seats.add(None)
                self.entry_stamp=self.approach_sample=None
                continue
            if not self.occupied:
                valid_seat=s.seat is not None and s.seat.stamp==s.wrist.ns
                self.seats.add(s.seat if valid_seat else None)
                self.entry_vision=(s,q.copy()) if valid_seat else None
            if (self.fixed_grip is None and s.held is not None and not self.occupied and not self.engaged
                and not self.contact_sent and self.contact_start is None
                and (not self.near or (s.seat is not None and s.seat.separation>.98))):
                lip=mating.fresh_lip(s,self.cfg)
                if lip is not None:held.append(lip.center_xy_mm)
            if (self.fixed_grip is None and not self.occupied and self.near and not self.engaged and not self.contact_sent
                and self.contact_start is None and s.seat is not None and s.seat.separation<=.98
                and getattr(self,'slip_tracker',None) is not None and self.grip_ready()
                and self.grip_slip.status=='stable'):
                from .slot_overlap import measure
                overlap=measure(s,q,self.cfg)
                if overlap is not None:held.append(overlap.center_xy_mm)
            t=Target.observe(q,s.face,shape,self.cfg)
            if t is None:continue
            if not t.slot and not self.occupied and s.face.edge is None:
                # A partial edge gives lateral information only. Keep the last
                # complete plane height instead of estimating range from a crop.
                from .geometry_usb import intersections
                pts=intersections(q,np.vstack([s.face.corners,s.face.center]),shape,self.target.xyz[2])
                if pts is None:continue
                t=Target(pts,False)
            observed.append(t);frames.append(s.face);poses.append(q.copy());valid_stamp=s.wrist.ns
            matched_shots.append(s)
            if (len(frames)==2 and len(recent)<3 and not self.engaged and not self.occupied and not self.near
                and all(f.slot and f.quality<.3 and getattr(f,'radius',0.)<.70 for f in frames)
                and paired_motion(observed[0].xyz,observed[1].xyz,observed[0].angle,observed[1].angle)
                and np.linalg.norm(p-t.xyz)>55):
                break
        from .scene_transfer import take_over, relocated
        if not self.occupied:
            self._entry_views=tuple(shots[-3:]) if self.free_observation() else ()
        if not self.occupied and relocated(self,shots,time.monotonic_ns()):return False
        if not self.occupied and not wrist_owns(self,last_shot) and take_over(self,shots,time.monotonic_ns()):return False
        if len(observed)<2 or last_shot.face is None or valid_stamp!=last_shot.wrist.ns:
            self.approach_sample=None
            self.entry_stamp=None
            if unpaired:
                self.status("复核拍摄位姿","等待腕部新帧与实测关节反馈同步",.55)
                if (self.engaged or self.contact_sent) and not self.occupied:
                    self.review_wait("拍摄位姿未配对")
                return False
            self.misses+=1
            self.tr.prediction=None
            if (self.engaged or self.contact_sent) and not self.occupied:
                self.status("保持孔轴","重新观察端面，不横向搜索",.90)
                self.review_wait("端面观测不足")
                return False
            if not self.occupied and (self.hold_for_contact or self.baseline is not None
                or self.contact_start is not None or getattr(self,'recheck_before_rim',False)):
                self.status("复测夹持","待端面和线头同时可见后重新判断啮合",.80)
                return False
            if self.wait_near_rim():
                if self.recover_free_view(shots):return False
                self.status("近场重观察","保持当前位置，等待线头与端面重新可见",.74)
                return False
            self.status("重新观察端面","切换全图搜索，等待新的端面观测",.51)
            if (not observed or self.misses>=3) and not self.engaged and not self.contact_sent:
                self.misses=0
                raise Changed("腕部失去目标，重新读取全局与腕部位置")
            return False
        self.misses=0
        estimates=None
        tracker=self.paired_estimator
        if tracker is not None:
            scope=(getattr(self.tr,"model_epoch",0),self.occupied,self.engaged,self.contact_sent,
                   self.hold_for_contact,self.finishing,self.contact_start is not None,
                   getattr(self,"separation_epoch",0),getattr(self,"grip_reseat_required",False),
                   self.cfg.get("_paired_grip"))
            estimates=tracker.window(matched_shots,poses,observed,self.cfg,time.monotonic_ns(),scope)
            current=estimates[-1]
            if current is not None:
                self.log("kalman_relative",source="face",**current,contact=bool(self.contact_sent or self.engaged or self.hold_for_contact))
            elif tracker.outlier==valid_stamp:
                self.log("kalman_rejected",stamp=valid_stamp,reason="端面突变，等待独立复测")
        if self.occupied:
            from .three_marks import confirm
            self.grasp_proof=confirm(matched_shots,observed,time.monotonic_ns())
        if last_shot.point is not None and self.global_lock is None:self.global_lock=last_shot.point.copy()
        if not self.occupied and getattr(self,'slip_tracker',None) is not None:
            if not self.apply_grip(held,matched_shots):
                self.review_wait("等待夹持位置确认")
                return False
        elif len(held)>=2:
            center=np.median(held,axis=0)
            if np.count_nonzero(np.linalg.norm(np.array(held)-center,axis=1)<.8)>=2:
                self.cfg["tip_mm"],self.cfg["tip_side_mm"]=center.tolist()
                self.log("live_grip",tip=center)
        a,b=observed[-2:]
        if (tracker is not None and estimates and self.free_observation() and not unpaired
                and not self.stop_window and not self.recheck_before_rim and not self.crossed_rim
                and not self.hold_for_contact and self.grip_ready()
                and tracker.isolated_middle(matched_shots,observed,estimates,time.monotonic_ns())):
            # Use only two real, time-aligned observations of the same face.
            # Never invent a third vote for entry, contact, tilt or release.
            self.log("kalman_isolated",stamps=[v.wrist.ns for v in matched_shots],
                     raw_jump_mm=float(np.linalg.norm(a.xyz-b.xyz)))
            for group in (matched_shots,observed,poses,frames):
                del group[1]
            a,b=observed
        if np.linalg.norm(a.xyz[:2]-b.xyz[:2])>2 or abs(delta(a.angle,b.angle))>.08:
            self.approach_sample=None
            self.status("等待目标稳定","将按新的端面位置和方向继续",.48)
            if (self.engaged or self.contact_sent) and not self.occupied:
                self.review_wait("端面移动")
            return False
        q=poses[-1]
        if not self.engaged and not self.contact_sent and not any(getattr(frame,"housing",None) is not None for frame in frames) and hasattr(self.fit,"update_plane"):
            self.fit.update_plane(poses,frames,shape)
        using_shell=getattr(frames[-1],'housing',None) is not None
        free_fit=self.free_observation() and hasattr(self,'face_fit') and not using_shell
        if free_fit:
            self.face_fit.select_plane(b,time.monotonic_ns())
            if self.cfg.get('_servo_entry') and hasattr(self,'scene_registration'):
                now_ns=time.monotonic_ns()
                for shot,face_target in zip(matched_shots,observed,strict=True):
                    self.scene_registration.observe(self,shot,face_target,now_ns)
        normal=np.asarray(self.cfg.get('_plane_normal',[0.,0.,1.]))
        plane=(b.xyz,normal) if '_plane_normal' in self.cfg else None
        edges, measured = ([], None) if self.occupied else self.modules.position.rim(
            poses, frames, shape, b, plane, self.cfg, self.face_fit if free_fit else None, self.clock)
        if not self.occupied and (self.near or measured is not None or self.engaged or self.contact_sent):
            self.log_vision(last_shot,frames,poses,edges,measured)
        from .plug_axis import plug_rotation
        if (not self.occupied and self.near and frames[-1].edge is not None
            and sum(f.edge is not None for f in frames)>=2 and measured is None
            and Target.observe(q,frames[-1],shape,self.cfg) is not None
            and normal@plug_rotation(tip_pose(q,self.cfg)[1],self.cfg)[:,0]<-.963):
            self.approach_sample=None
            self.status("复核边缘","近侧标记与几何约束不一致",.55)
            if self.engaged or self.contact_sent:self.review_wait("近侧标记不一致")
            return False
        self.edge_mode=measured is not None
        if self.edge_mode:
            b=measured
            self.log("edge_center",xyz=b.xyz,normal=normal,measured_plane=plane is not None)
        elif self.engaged or self.contact_sent:
            if not self.occupied:
                self.status("保持孔轴","等待重新观测近侧双标记",.9)
                self.review_wait("近侧双标记不足")
                return False
        else:b=self.fit.solve(q,frames,b,poses=poses,shape=shape)
        self.confirmed_approach=bool(not self.occupied and not self.engaged and not self.contact_sent
            and not self.hold_for_contact and b.slot
            and all(f.slot and f.quality<.30 and not f.inferred for f in frames[-2:])
            and paired_motion(observed[-2].xyz,observed[-1].xyz,observed[-2].angle,observed[-1].angle)
            and np.linalg.norm(self.target.xyz-b.xyz)<1.2 and abs(delta(self.target.angle,b.angle))<.025
            and getattr(self.fit,'rms',None) is not None and self.fit.rms<2.
            and 0<=time.monotonic_ns()-valid_stamp<200_000_000)
        if not self.engaged and not self.contact_sent and (np.linalg.norm(b.xyz-self.target.xyz)>10 or abs(delta(b.angle,self.target.angle))>.22):
            controller(self).reset()
            self.contact_start=None
            self.seats=SeatHistory();self.entry_stamp=self.approach_sample=None
            self.approach_since=None;self.axis_no_motion=0
        _,p,tip_rotation=self.pose()
        if (getattr(self.tr,'world_sample',None) is not None or hasattr(self.tr,'overview')) and not self.engaged:
            from .world_model import update,filtered_goal
            paired,rotation=tip_pose(q,self.cfg)
            estimate=update(self,last_shot,q,b,paired,rotation,paired)
            if estimate is not None and (self.occupied or self.free_observation()):
                b=filtered_goal(b,estimate,valid_stamp,p)
        landmark_target=b
        if self.edge_mode and not self.occupied and (p-b.xyz)@axes(b)[:,2]<14.:
            outline_target=mating.final_target(self,b,valid_stamp)
            if outline_target is not b:
                if valid_stamp-getattr(self,'outline_position_stamp',0)>=250_000_000:
                    self.outline_position_stamp=valid_stamp
                    reading=getattr(self,'outline_reading',None)
                    self.log('outline_position',stamp=valid_stamp,shift_mm=outline_target.xyz-b.xyz,
                             optical_gap_mm=getattr(reading,'optical_gap_mm',None),
                             optical_long_mm=getattr(reading,'optical_long_mm',None),
                             optical_short_mm=getattr(reading,'optical_short_mm',None),
                             long_source=getattr(reading,'long_source',''))
                b=outline_target
        self.target=b
        if (not self.occupied and self.cfg.get('_servo_entry') and measured is not None
            and hasattr(self,'port_lock') and hasattr(self.port_lock,'remember')
            and not using_shell and self.free_observation()):
            self.port_lock.remember(self,last_shot,q,landmark_target,time.monotonic_ns())
        if recent and not self.stop_window and (p-b.xyz)@axes(b)[:,2]<=6.:
            # A changed estimate can place a formerly distant target at the
            # rim. Discard the rolling window before any entry decision.
            self.entry_stamp=self.approach_sample=None
            self.seats=SeatHistory()
            return False
        if (self.edge_mode and self.free_observation() and self.grip_ready()
                and 2.4<(p-b.xyz)@axes(b)[:,2]<18. and not unpaired
                and entry_frames_for_lift(self.seats.samples,time.monotonic_ns())):
            self.axis_evidence=axis_window(matched_shots,poses,b,self.cfg,self.d.cam,p,time.monotonic_ns())
            if (self.axis_evidence is not None and self.axis_evidence.frames>=2
                and self.axis_evidence.short.error_mm is None and hasattr(self,'symmetry')):
                self.symmetry_cue=self.symmetry.alternate(b,p,valid_stamp,time.monotonic_ns())
        if not self.occupied and (self.engaged or self.contact_sent):
            if self.verify_seat(self.corrected_tip(p,tip_rotation),b,valid_stamp):
                if not self.motion.release_ready(self):
                    return False
                self.begin_finish()
                return True
            from .partial_exit import retained
            if not self.single_stroke and retained(self,time.monotonic_ns()):
                self.partial_exit=True
                self.begin_finish()
                return True
            self.review_wait("等候行程、端面与套管一致")
        self.log("fit",views=len(self.fit.views),rms_px=getattr(self.fit,"rms",None),normal=axes(b)[:,2])
        self.tr.prediction=b.predict(q,shape)
        self.log('observation',q=q,face=b.xyz,angle=b.angle,tip=p,direct=b.slot)
        return True
    def run(self):
        return self.modules.run(self)

    def prepare(self):pass
    def wait_near_rim(self):
        if self.occupied or self.target is None or not self.near:return False
        # Losing a near-field view is not a licence to lift along base Z.
        # A new paired view or the guarded, axial retreat must come first.
        _,p,_=self.pose()
        return (p-self.target.xyz)@axes(self.target)[:,2]<=4.
    def recover_free_view(self,shots):
        """Abandon stale, oblique geometry only after confirming a free tip."""
        if (not self.free_observation() or self.misses<3 or self.target is None
            or self.effort is None or self.effort.error or not self.grip_ready()
            or not exposed_free_window(shots,self.d.cam,time.monotonic_ns())):return False
        state=self.arm.read()
        self.check_held(state)
        if (state.get("motion_active",True) or any(abs(j["dq_rad_s"])>.04 for j in state["joints"])
            or any(self.exposure_pose(s.wrist.ns) is None for s in shots)):return False
        _,p,r=self.pose()
        normal=axes(self.target)[:,2]
        offset=p-self.target.xyz
        gap=float(offset@normal)
        lateral=float(np.linalg.norm(offset-normal*gap))
        clear_z=min(p[2],self.arm.commanded_tip()[2])-self.cfg['face_z_mm']
        # A wrong plane seen from the side may report a negative normal
        # distance well outside the housing. Require independent Z clearance,
        # lateral separation and no possible completed/partial stroke.
        if clear_z<6. or lateral<24.:return False
        self.log("free_view_recovery",gap=gap,lateral=lateral,clear_z=clear_z,misses=self.misses)
        self.tr.prediction=None;self.motion_frames.clear();self.fit.clear()
        self.target=self.anchor=self.global_lock=self.stable_scene=None
        self.global_hits=self.shift=self.misses=0
        self.seats=SeatHistory();self.approach_sample=self.entry_stamp=None
        controller(self).reset();self.progress.clear()
        self.pending_view=True
        self.reacquire(p,r)
        self.pending_view=False
        return True
    def entry_error(self,t,p,r):
        return self.motion.entry_error(self,t,p,r)

    def align(self,clearance):
        return self.motion.align(self,clearance)

class Insert(Job):
    outside_correction_used=False
    last_confirmed_grip=None
    seat_review_only=False
    effort=None
    last_effort=None
    settle_review=None
    check_since=None
    best_depth=None
    partial_baseline=None
    after_stroke_ns=None
    release_started=False
    contact_review_since=None
    hold_for_contact=False
    rolling_entry=False
    recheck_before_rim=False
    step_to_rim=False
    slip_tracker=None
    frozen_slip=None
    @staticmethod
    def exposed_axis(shot):
        s=getattr(shot,'seat',None)
        return (getattr(shot,'held',None) is not None and
                (s is None or (s.stamp==shot.wrist.ns and not s.obstructed
                              and not s.hidden and not s.entering and not s.seated)))
    def track_slip(self,shot,grip,*,moving=False):
        if self.slip_tracker is None:return
        old=self.grip_slip
        slip=self.slip_tracker.update(shot,grip)
        lock=getattr(self,'fixed_grip',None)
        if lock is not None and (slip.status=='lost' or not lock.same_hold(shot,grip)):
            self.fixed_grip=None
            self.cfg.pop('_fixed_tip',None)
            self.last_confirmed_grip=None
            self.grip_reseat_required=True
            raise GripChanged('夹持或相机基准已改变，请重新建立夹持位置')
        if slip.status=='lost':
            raise RuntimeError("夹持反馈突变或失去出力，保持当前位置并核查夹持")
        if slip.stamp_ns<=old.stamp_ns:return
        # Keep the short, independent window of measured jaw/sleeve landmarks
        # for slip detection. This never replaces the frozen tool transform.
        if not moving and self.free_observation() and getattr(self,'hand_fit',None) is not None:
            self.hand_fit.observe(shot,time.monotonic_ns())
        slip=free_entry.bridge_grip(self,shot,grip,slip)
        if not moving and slip.status=="unknown":
            slip=free_entry.registered_grip(self,shot,grip,slip,time.monotonic_ns())
        # The independent free-space strip is compared against the original
        # hold on this camera. It cannot refresh itself or authorise contact.
        witness=getattr(self,'_entry_grip',None)
        if witness is not None and not moving and self.single_stroke:
            slip=witness.observe(self,shot,grip,slip,time.monotonic_ns())
        if self.single_stroke:
            from .removal import loaded
            from dataclasses import replace
            key=(shot.cam,getattr(shot.wrist,'generation',0))
            if (slip.status in ('stable','shift') and slip.confidence>=.65
                    and slip.source!='reobserved_jaws'):
                self.last_confirmed_grip=(slip,key,grip['opening'])
            elif slip.status=='slip':
                self.last_confirmed_grip=None
                if lock is not None:
                    self.fixed_grip=None
                    self.cfg.pop('_fixed_tip',None)
                    self.grip_reseat_required=True
                    self.log('grip_lock_invalidated',stamp=slip.stamp_ns,reason=slip.source)
            elif slip.status=='unknown' and self.last_confirmed_grip:
                prior,camera,opening=self.last_confirmed_grip
                seat=getattr(shot,'seat',None)
                if (camera==key and 0<slip.stamp_ns-prior.stamp_ns<550_000_000
                    and loaded(grip) and abs(grip['opening']-opening)<.004
                    and not getattr(shot,'contact_occluded',False)
                    and not getattr(seat,'obstructed',False)
                    and self.slip_tracker.pending_reason not in ('双指定位或开度未通过配准',)
                    and 0<=shot.wrist.age<.18):
                    slip=replace(prior,stamp_ns=slip.stamp_ns,source='retained_grasp')
        self.grip_slip=slip
        if slip.status!=old.status or slip.stamp_ns-self.slip_log_ns>500_000_000:
            self.log("grip_tracking",**vars(slip))
            self.slip_log_ns=slip.stamp_ns
        if slip.status in ('stable','shift'):
            self.slip_mm=np.array([slip.axial_mm,slip.lateral_mm],float)
        if (self.fixed_grip is None and not moving and getattr(self,'plug_axis',None) is not None
                and not self.slip_tracker.allow_reference and not self.near
                and self.free_observation() and self.grip_ready() and self.exposed_axis(shot)
            and self.plug_axis.add(shot)):
            self.plug_axis_stamp=shot.wrist.ns
        if not moving:return
        if slip.status=='slip':
            if not getattr(self.arm,"dispatched",False):
                raise Replan("发出动作前检测到明显滑移，重新观测")
            if not self.free_observation():raise GripChanged("夹持明显滑动，卸除跟随并复测")
            raise Replan("夹持位置变化，重新测量插头")
        if self.frozen_slip is not None and slip.status in ('stable','shift'):
            delta_mm=self.slip_mm-self.motion_slip
            if free_entry.bad_alignment(self,delta_mm,slip,shot):
                if not getattr(self.arm,"dispatched",False):
                    raise Replan("沿轴动作前夹持已有变化，重新测量")
                raise GripChanged("沿轴动作中出现相对滑移，重新判定啮合")

    def grip_ready(self):
        if self.slip_tracker is None:return True
        if getattr(self,'grip_reseat_required',False):return False
        s=self.grip_slip
        return (s.status in ('shift','stable') and 0<=time.monotonic_ns()-s.stamp_ns<250_000_000
                and s.confidence>=.65 and abs(s.rotation_deg)<=1.1)

    def freeze_grip(self):
        if self.slip_tracker is None:return
        self.shift_warning=None
        self.frozen_slip=self.applied_slip.copy()
        self.motion_slip=self.slip_mm.copy()
        self.frozen_angle=self.grip_slip.rotation_deg

    def corrected_tip(self,p,r):
        if getattr(self,'fixed_grip',None) is not None or self.frozen_slip is None:return p
        return p+r[:,:2]@(self.slip_mm-self.frozen_slip)

    def apply_grip(self,held,shots=()):
        """Consume cumulative slip only between paths. Avoid double-counting
        a fresh exposed tip measurement and an observed shoulder displacement.
        """
        if self.slip_tracker is None:return True
        if self.grip_slip.status=='slip' or getattr(self,'grip_reseat_required',False):
            self.motion_frames.clear()
            self.entry_stamp=self.approach_sample=None
            exposed=(self.target is not None and entry_frames_for_lift(self.seats.samples,time.monotonic_ns())
                and (self.pose()[1]-self.target.xyz)@axes(self.target)[:,2]>6.)
            if self.free_observation() and (not self.near or exposed):
                self.status("重测夹持","保持夹爪，重新测量完全外露的插头",.16)
                self.prepare()
                self.target=None;self.tr.prediction=None;self.fit.clear()
                self.seats=SeatHistory()
            else:self.status("复核夹持","滑移超出可补偿范围，保持夹持并持续观察",.91)
            return False
        if not self.grip_ready():
            if self.engaged or self.contact_sent or self.hold_for_contact:
                self.status("复核夹持","等待套管与夹爪相对位置稳定",.91)
                return False
            return True
        if not self.free_observation():return True
        if getattr(self,'fixed_grip',None) is not None:
            # The hand-to-plug transform is fixed for this grasp. Do not
            # chase a highlight on the socket or integrate camera jitter.
            return True
        if (getattr(self,'plug_axis',None) is not None and not self.near
                and getattr(self,'plug_axis_stamp',None)==self.grip_slip.stamp_ns):
            state=self.arm.read()
            if (not state.get('motion_active',True)
                and not state.get('cartesian_trajectory_active',True)
                and all(abs(j['dq_rad_s'])<.04 for j in state['joints'])
                and self.plug_axis.commit(self.cfg,self.log)):
                self.axis_evidence=None
                self.axis_lock=None
                self.entry_stamp=self.approach_sample=self.approach_since=None
                controller(self).reset()
                self.progress.clear()
                self.motion_frames.clear()
        if (len(shots)==3 and not self.near and self.free_observation() and self.grip_ready()
            and getattr(self,'hand_fit',None) is not None and self.hand_fit.initial is None):
            from .recover_grasp import try_recover
            if try_recover(self,shots,self.arm.read(),time.monotonic_ns()):
                from .depth_recovery import discard_recovery
                discard_recovery(self.cfg)
                self.approach_sample=self.entry_stamp=None;controller(self).reset()
                self.motion_frames.clear();self.progress.clear()
                return True
        estimate=self.grip_origin+self.slip_mm
        update_shape=not getattr(self,'single_stroke',False) or not self.near
        if update_shape and getattr(self,'hand_fit',None) is not None and self.hand_fit.initial is not None:
            old_cross=self.cfg['tip_cross_mm']
            estimate=self.hand_fit.correct(self.cfg,estimate,time.monotonic_ns(),self.log)
            if abs(self.cfg['tip_cross_mm']-old_cross)>.1:
                self.entry_stamp=self.approach_sample=None
                controller(self).reset()
                self.motion_frames.clear()
        elif update_shape and len(held)>=2:
            visible=np.median(held,axis=0)
            if (np.isfinite(visible).all() and np.linalg.norm(visible-estimate)<.8 and
                np.count_nonzero(np.linalg.norm(np.array(held)-visible,axis=1)<.8)>=2):
                # A bounded innovation corrects a measured lip, without
                # accumulating tracker offsets across repeated observations.
                estimate=estimate+.25*(visible-estimate)
        previous=np.array([self.cfg["tip_mm"],self.cfg["tip_side_mm"]])
        change=estimate-previous
        if abs(change[0])>=.15 or abs(change[1])>=.10:
            self.entry_stamp=self.approach_sample=None
            controller(self).reset()
            self.progress.clear()
            self.motion_frames.clear()
            self.log("grip_adjusted",tip=estimate,delta_mm=change,offset_mm=self.slip_mm)
        self.cfg["tip_mm"],self.cfg["tip_side_mm"]=estimate.tolist()
        self.applied_slip=self.slip_mm.copy()
        return True
    def check_held(self,state):
        """A closed-looking image alone cannot establish an active gripper."""
        grip=state.get("gripper") or {}
        upper=float(self.cfg['release_open_pct'])/100.-.025
        if (not grip.get('active') or grip.get('mode')!=1 or grip.get("fault") or grip.get("error_code")
            or not 0<=grip.get("opening",math.inf)<upper
            or not 0<=grip.get("goal_opening",math.inf)<upper):
            raise RuntimeError("请先手动稳定夹住线头，确认夹爪出力和开度后再插入")
        if grip.get('speed_percent',100)<=0:
            raise RuntimeError("夹爪速度为零，不能确认就位后松爪")
        return grip
    def log_vision(self,shot,frames,poses,edges,measured):
        now=time.monotonic_ns()
        if now-self.last_vision_log_ns<250_000_000:return
        self.last_vision_log_ns=now
        s=shot.seat
        lip=None if shot.held is None else np.asarray(shot.held[1],float)
        pair=None if shot.face is None else shot.face.edge
        shoulder=None if s is None else np.array([s.center,s.shoulder])
        spread=None
        if len(edges)>=2:
            spread=np.linalg.norm(np.ptp([f.edge for f in edges],axis=0),axis=1)
        self.log("near_vision",wrist_ns=shot.wrist.ns,age_ms=(now-shot.wrist.ns)/1e6,
            pose_deg=poses[-1],paired=len(poses),edge_pair_px=pair,
            registered_count=len(edges),registered_spread_px=spread,
            verified_edge=measured is not None,plane_measured='_plane_normal' in self.cfg,
            observed_rim=bool(frames[-1].slot and not getattr(frames[-1],'inferred',False)),
            mark_count=getattr(frames[-1],"measured_marks",None),
            face_confidence=getattr(frames[-1],"confidence",None),radius=getattr(frames[-1],"radius",None),
            face_quality=getattr(frames[-1],"quality",None),fit_rms_px=getattr(self.fit,"rms",None),
            lip_px=lip,shoulder_px=shoulder,lip_minus_shoulder_px=(
                lip-shoulder if lip is not None and shoulder is not None else None),
            contact=vars(s) if s is not None else None,entry_ok=entry_frames(self.seats.samples,now),
            fresh_three=recent_three(self.seats.samples,now))

    def review_wait(self,reason):
        """Never send another stroke merely because arrival was acknowledged."""
        if getattr(self,"recovering",False):return
        if getattr(self,'_stationary_review',None) is not None:
            if time.monotonic_ns()-self._stationary_review[0]>=2_000_000_000:
                if self.single_stroke:
                    self.status("保持夹持 · 持续定位",reason,.91)
                    return
                # A confirmed capture with contradictory terminal depth is
                # not a reason to keep the automatic command lease forever.
                view=getattr(self,'immersion_state',None)
                if (getattr(self,'depth_mismatch_reported',False) and getattr(self,'axial_latched',False)
                    and getattr(self,'crossed_rim',False) and view is not None
                    and view.phase=='near_seat' and view.supported and view.shortened
                    and self.after_stroke_ns is not None and view.stamp_ns>self.after_stroke_ns
                    and 0<=time.monotonic_ns()-view.stamp_ns<200_000_000
                    and self.grip_ready() and recent_three(self.seats.samples,time.monotonic_ns())):
                    from .seat_proof import height_conflict
                    from .insertion_guard import _stationary
                    if height_conflict(self) and _stationary(self.arm.read()):
                        self.arm.poll()
                        self.log('terminal_handoff',reason='终点高度证据冲突',held=True,depth=view.depth_mm)
                        if getattr(self,'attended_recheck',False):
                            self.status('插深复核','保持夹持，等待行程和端面一致，不再推进',.91)
                            return
                        raise TerminalReview('已啮合，插深证据不一致。已保持夹持，请手动核对。')
                self.status("可接管","保持夹持，继续识别。按暂停接管。",.91)
            return
        if self.contact_review_since is None:return
        if time.monotonic()-self.contact_review_since>=3.:
            self.log("contact_review_timeout",reason=reason,stage=self.stroke_stage,
                     samples=[vars(s) for s in self.seats.samples])
            # A missing visual class must not generate another push or a blind
            # lift. Remove residual tracking load once, then keep observing.
            self.arm.poll()
            state=self.arm.read()
            if isinstance(state,dict) and any(abs(j["dq_rad_s"])>.04 for j in state["joints"]):return
            self.motion.hold(self)
            self.contact_review_since=None
            self.after_stroke_ns=time.monotonic_ns()
            self.seats.samples.clear()
            self.capture_progress=None
            self.completion_held=True
            self._stationary_review=(self.after_stroke_ns,str(reason))
            self.log("stationary_review",cause=str(reason),grip_held=True)
            self.status("保持核查","保持夹持，按新观测判断是否就位或需要退离。按暂停可接管。",.91)

    def evaluate_contact(self):
        """Finish a confirmed partial capture without searching laterally."""
        if self.single_stroke and (self.seat_review_only or self.completion_sent):
            self.review_wait("等待套管和端面给出就位结果")
            return False
        if not self.grip_ready():
            if self.single_stroke:self.review_wait("等待稳定夹持图像")
            return False
        if mating.conflict(self,time.monotonic_ns()):
            if getattr(self,'_stationary_review',None) is not None:
                self.status("可接管","光学与关节位移仍不一致，已保持夹持。按暂停可手动接管。",.91)
            else:self.status("复测相对位移","套管与孔缘位移不符，卸除残余跟随后沿原轴复测",.91)
            self.review_wait("实测没入行程不一致")
            return False
        _,raw,r=self.pose()
        p=self.corrected_tip(raw,r)
        base=self.partial_baseline if self.contact_sent and not self.engaged else self.baseline
        now=time.monotonic_ns()
        original_base=base
        base=matched_base(self,base,p,self.target)
        decision,detail=axial_capture.judge(self,base,p,r,now)
        review=getattr(self,'_stationary_review',None)
        if decision!=self.contact_decision or (review is None and now-self.last_assessment_ns>=500_000_000):
            self.log('engagement',decision=decision,**detail)
            self.last_assessment_ns=now;self.contact_decision=decision
        if decision=='unknown':
            self.capture_progress=None
            if self.single_stroke:
                self.review_wait(detail['reason'])
                return False
            if review is not None:
                # Do not issue another push or renew a stale force peak.
                # Real new observations still pass through verify_seat()
                # and a genuinely exposed plug may take the guarded retry.
                why=detail['reason']
                load='阻力' in why or '负载' in why
                label='待卸力' if load else '保持核查'
                if now-review[0]>=2_000_000_000:label='可接管'
                self.status(label,why+'。已卸除跟随并保持夹持，继续观察。按暂停可手动接管。',.91)
                return False
            self.status("复核啮合",detail['reason']+"，保持孔轴继续观察",.91)
            return False
        if decision=='outside':
            if self.single_stroke:
                if self.baseline is not None:
                    self.motion.outside(self)
                else:
                    self.review_wait("观察啮合位置")
                return False
            self.status("确认未啮合","金属头仍外露，沿原轴退离后重新对正",.82)
            raise Blocked("确认入口未啮合")
        if self.completion_sent:
            self.status("核对就位","补足动作已执行，继续观察，不重复推进",.92)
            return False
        origin,rot,face,angle,n=base
        if not self.motion.capture_settled(self,base,original_base,raw,detail['depth'],now):
            return False
        # Require a current low-resistance window after a stop/re-anchor.
        self.report_effort()
        _,raw,r=self.pose()
        p=self.corrected_tip(raw,r)
        current,_=axial_capture.judge(self,base,p,r,time.monotonic_ns())
        if current!='captured':return False
        remaining=self.cfg['seat_depth_mm']-max(float((rim-tip)@n)
                     for rim in (face,self.target.xyz) for tip in (p,raw))
        if not .05<remaining<=self.cfg['seat_depth_mm']:
            if self.single_stroke:self.review_wait("等待就位识别")
            return False
        # An engagement estimate does not imply that a continuation can be
        # committed. Do not keep rebuilding a route that cannot pass the
        # exact same three current-frame checks at the motion boundary.
        if not continuation_frames(self.seats.samples,time.monotonic_ns()):
            self.status("复核啮合","仍需确认套管与孔沿，保持夹持。",.91)
            self.review_wait("补足前端面证据不足")
            return False
        self.status("确认已啮合",f"保持原孔轴，仅补足 {remaining:.2f} mm",.92)
        self.log("capture_finish",remaining=remaining,tip=p,goal=p-n*remaining,raw_goal=raw-n*remaining,
                 original_face=face,live_face=self.target.xyz)
        previous_effort=self.last_effort
        if self.slip_tracker is not None:
            self.motion_slip=self.slip_mm.copy()
            self.frozen_angle=self.grip_slip.rotation_deg
        # A fresh captured verdict and a stationary, unloaded feedback
        # window above permit exactly one remaining axial segment.
        self.mark("seat")
        self.completion_sent=True
        try:
            self.motion.axial(self,raw-n*remaining,rot,n,.28 if self.axial_latched else .18)
        except Replan as exc:
            if getattr(exc,"dispatched",None) is False:
                self.completion_sent=False
                self.last_effort=previous_effort
                self._stationary_review=review
                self.seats.samples.clear()
                self.log('capture_replan',reason=str(exc))
                return False
            self.stroke_ended()
            raise Blocked("补足行程中断，复核实际啮合 · "+str(exc)) from exc
        except Blocked:
            self.stroke_ended()
            raise
        self.stroke_stage=2
        self.stroke_ended()
        self.report_effort()
        return False

    def verify_seat(self,tip,face,stamp):
        now=time.monotonic_ns()
        # Each independent assessment starts without a prior authorization.
        if hasattr(self.seats,'_verified_window'):self.seats._verified_window=None
        if not self.grip_ready():return False
        outline=getattr(self,'outline_reading',None)
        if (outline is not None and outline.depth_ratio is not None
            and outline.stamp>getattr(self,'outline_review_stamp',0)
            and 0<=now-outline.stamp<150_000_000):
            self.outline_review_stamp=outline.stamp
            self.log('outline_seat_review',stamp=outline.stamp,source=outline.port_source,
                     depth_ratio=outline.depth_ratio,optical_gap_mm=outline.optical_gap_mm,
                     sleeve_offset_px=outline.sleeve_offset_px,
                     width_px=outline.width_px)
        if (getattr(getattr(self,'seat_estimate',None),'phase',None)=='conflict' or mating.conflict(self,now)):
            if not getattr(self,'reported_immersion_conflict',False):
                self.log('release_rejected',reason=self.immersion_state.evidence,
                         immersion=self.immersion_state.as_dict())
                self.reported_immersion_conflict=True
            return False
        from .seating import metal_contradiction
        est=getattr(self,'seat_estimate',None)
        if (getattr(est,'shortened',False) and getattr(est,'depth_mm',None) is not None
            and est.depth_mm<self.cfg.get('seat_depth_mm',5.5)-.65
            and recent_three(self.seats.samples,now)
            and all((getattr(s,'dark_run_px',None) or 0)>=6 for s in self.seats.samples)):
            return False
        from .seat_proof import height_conflict,at_rest
        from .seam_reference import terminal_view
        height_veto=height_conflict(terminal_view(self,tip,face,stamp,now))
        if metal_contradiction(self):
            if not getattr(self,'reported_seam_conflict',False):
                self.log("release_rejected",reason="端面持续接近但金属露出长度未缩短")
                self.reported_seam_conflict=True
            return False
        if self.frozen_slip is not None and abs((self.slip_mm-self.frozen_slip)[1])>.24:
            return False
        if (any(getattr(s,'source','marks')=='housing' for s in self.seats.samples)
            and not (mating.verified_outline_progress(self,now) and self.seats.seated_frames(now))):
            return False
        if height_veto or not self.seats.seated_frames(now):
            # A fixed image centre is not the projected centre of a real
            # grip. This separate proof requires a measured grip, both lips
            # before entry, a complete contraction and three current poses.
            from .registered_terminal import fit as observed_terminal
            observed=observed_terminal(self,tip,face,stamp,now)
            if observed is not None and (not height_veto or observed['same_grip_projection'] or (
                    self.immersion_state.phase=='occluded' and self.seat_estimate.phase=='captured'
                    and -1.<observed['shaft_bias']<-.60)):
                self.arm.poll()
                self.seats._verified_window=(now,tuple(self.seats.samples))
                self.log('registered_terminal',**observed)
                return True
            if height_veto:return False
        if not self.seats.seated_frames(now):
            from .demonstrated_seat import release_ok
            if release_ok(self,now):return True
            from .seating import verified_projection
            if verified_projection(self,tip,face,stamp,now):return True
            return at_rest(self,tip,face,stamp,now)
        if (not self.edge_mode
            or self.seats.samples[-1].stamp!=stamp or self.after_stroke_ns is None
            or self.seats.samples[0].stamp<=self.after_stroke_ns):
            return False
        if self.effort is not None:
            if self.effort.error:
                raise RuntimeError("接触反馈不可用，保持夹持")
            if (not self.last_effort or self.last_effort.get('status')!='measured'
                    or not 0<=self.last_effort.get('max_gap_ms',math.inf)<=45):
                self.log("release_rejected",reason="推进反馈不完整")
                return False
        partial=self.contact_sent and not self.engaged
        base=self.partial_baseline if partial else self.baseline
        if base is None:return False
        base=matched_base(self,base,tip,face)
        if not partial and seated_after_settling(self.seats,base,tip,face,self.last_effort,now):
            self.log("seat_relative_verified",tip=tip,face=face.xyz,load_break=self.last_effort['load_break'])
            return True
        if not self.seats.confirmed(now):return False
        good,metrics=relative_seat(base,tip,face,self.cfg["seat_depth_mm"],partial=partial)
        self.log("depth_evidence",**metrics)
        return good

    def stroke_ended(self):
        self._stationary_review=None
        self._takeover_reported=False
        self.after_stroke_ns=time.monotonic_ns()
        self.contact_review_since=time.monotonic()
        self.check_since=None
        # Keep pre-stroke exposure history but never treat a frame from the
        # moving path as a stationary post-stroke observation.
        self.seats.samples.clear()
    def check_progress(self,depth):
        now=time.monotonic()
        if self.check_since is None or depth>self.best_depth+.10:
            self.check_since=now
            self.best_depth=depth
        elif now-self.check_since>=3.0:
            self.log("axial_stall",depth=depth,stage=self.stroke_stage)
            raise Blocked(f"插入进度停滞，估计深度 {depth:.2f} mm，保持夹持，请核对孔位和阻力")
    def mark(self,name):
        self.last_effort=None;self.settle_review=None
        if self.effort is not None:self.effort.mark(name)
    def report_effort(self):
        if self.effort is not None:
            try:
                n=self.baseline[-1] if self.engaged and self.baseline is not None else axes(self.target)[:,2]
                result=self.effort.summary(n,self.cfg)
            except Exception as exc:result=dict(status='unavailable',message=str(exc))
            self.last_effort=result
            self.log('effort_summary',**result)

    def prepare(self):
        # The connector is already held. Never open or re-close it here.
        from .plug_axis import PlugAxisFilter
        from .grasp_reference import GraspReference
        from .depth_recovery import DepthRecovery,discard_recovery
        from .regrip_reference import take
        memory=None
        self.fixed_grip=None
        self.grip_reseat_required=False
        self.cfg.pop('_fixed_tip',None)
        discard_recovery(self.cfg,restore=True)
        recovery=DepthRecovery()
        self.reset_models()
        self.hand_fit=GraspReference()
        for key in ('_grasp_model','_grasp_blend','_grasp_jaw','_grasp_shoulder','_paired_grip','_marked_grip'):
            self.cfg.pop(key,None)
        self.cfg['tip_cross_mm']=self.cfg['entrance_reference']['center_mm'][2]
        self.reported_immersion_conflict=False
        self.plug_axis=PlugAxisFilter()
        self.plug_axis_stamp=None
        self.axis_lock=self.axis_evidence=None
        for key in ('_plug_tilt_deg','_plug_depth_deg','_plug_axis_scatter_deg',
                    '_plug_angle_observed','_depth_axis_verified'):
            self.cfg.pop(key,None)
        self.shoulder_reference=None
        from .entry_recovery import GripWindow
        self._entry_grip=GripWindow()
        self.slip_tracker=SlipTracker()
        self.last_confirmed_grip=None
        self.grip_slip=self.slip_tracker.prev
        self.slip_log_ns=0
        self.slip_mm=np.zeros(2)
        self.frozen_slip=None
        self.status("定位夹持尖端","从腕部新帧读取线头伸出量",.08)
        tips=deque(maxlen=3);after=None
        grip_wait_until=None
        started=time.monotonic()
        sleeve_reference=False
        while True:
            state=self.arm.read()
            grip=self.check_held(state)
            if memory is None:memory=take(self,state,time.monotonic_ns())
            snapshot=self.fresh(after);after=snapshot.wrist.ns
            self.track_slip(snapshot,grip)
            if self.exposed_axis(snapshot):self.plug_axis.add(snapshot)
            lip=mating.fresh_lip(snapshot,self.cfg)
            if lip is None and self.grip_ready() and self.grip_slip.status=='stable':
                from .plug_model import measure_lip
                lip=measure_lip(snapshot,self.cfg,acquiring=True)
                if lip is None and getattr(snapshot,'held',None) is not None:
                    from .pickup_start import evidence
                    lip,_=evidence(snapshot,self.cfg)
                if lip is None and getattr(snapshot,'face',None) is not None:
                    from .slot_overlap import measure
                    lip=measure(snapshot,self.exposure_pose(after,wait=True),self.cfg)
                if lip is None and hasattr(self,'supplementary_contour'):
                    lip=self.supplementary_contour(snapshot)
            recovery.observe(snapshot,lip,time.monotonic_ns())
            memory.observe(snapshot,lip,grip,self.grip_slip,time.monotonic_ns())
            value=lip.center_xy_mm if lip is not None else None
            if value is not None and not np.isfinite(value).all():value=None
            tips.append((after,value))
            if len(tips)<3:continue
            valid=[v for t,v in tips if v is not None and after-t<=350_000_000]
            if len(valid)<2:
                from .removal import loaded
                if (self.single_stroke and time.monotonic()-started>.75 and loaded(grip)
                    and self.slip_tracker.reference is not None and self.grip_ready()
                    and self.hand_fit.establish_from_sleeve(self.cfg,time.monotonic_ns(),self.log)):
                    sleeve_reference=True
                    self.plug_axis.commit(self.cfg,self.log)
                    break
                if getattr(snapshot.held,'compact',False):
                    self.status("识别短套管","已看到线头，正在核对双指、套管和伸出量",.08)
                else:self.status("保持夹持","等待腕部相机看清已夹住的线头",.08)
                continue
            if self.slip_tracker.reference is None or not self.grip_ready():
                self.status("建立夹持基准","保持原位，等待套管上下边缘和开度连续稳定",.08)
                continue
            estimate=np.median(valid,axis=0)
            good=[x for x in valid if np.linalg.norm(x-estimate)<1.]
            if len(good)>=2 and min(np.linalg.norm(a-b) for i,a in enumerate(good) for b in good[i+1:])<1.:
                # The independent pad detector can lag the metal edge for
                # several exposures. Collect in the existing live loop only.
                sleeve=getattr(snapshot,'sleeve',None)
                if (self.single_stroke and sleeve is not None and sleeve.shoulder_observed
                    and 880. <= sleeve.shoulder[0] <= 914. and self.hand_fit.fit(time.monotonic_ns()) is None):
                    if grip_wait_until is None:
                        grip_wait_until=time.monotonic()+.35
                    if time.monotonic()<grip_wait_until:
                        continue
                self.cfg['tip_mm'],self.cfg['tip_side_mm']=np.median(good,axis=0).tolist()
                if self.hand_fit.establish(self.cfg,time.monotonic_ns(),self.log):
                    discard_recovery(self.cfg)
                elif self.grip_ready() and (not memory.proof or not memory.apply(self,self.arm.read(),time.monotonic_ns())):
                    recovery.apply(self.cfg,self.hand_fit,self.grip_slip,time.monotonic_ns(),self.log)
                if lip is not None:self.log('metal_edge',**lip.as_dict())
                self.plug_axis.commit(self.cfg,self.log)
                if not self.plug_axis.ready:
                    self.status("核对插头方向","角度观测不足，暂按标称方向，继续核对",.10)
                break
            self.status("保持夹持","夹持尖端波动，等待连续稳定的新帧",.08)
        self.applied_slip=self.slip_mm.copy()
        self.grip_origin=np.array([self.cfg["tip_mm"],self.cfg["tip_side_mm"]])-self.slip_mm
        self.slip_tracker.allow_reference=False
        # Preserve actual, tightly matching metal sightings separately from
        # the optional jaw-depth model. Never infer a third lip sighting.
        self.observed_grip=(self.d.cam,snapshot.wrist.generation,after,self.grip_origin.copy()) if (
            not sleeve_reference and len(valid)==3 and len(good)==3 and np.linalg.norm(np.ptp(good,axis=0))<.14
            and getattr(snapshot.wrist,'generation',None) is not None
            and self.grip_slip.status=='stable' and self.grip_slip.confidence>=.83) else None
        source = 'jaw_sleeve' if sleeve_reference else 'measured_tip'
        if sleeve_reference and self.cfg.get('_marked_grip'):source='marked_sleeve'
        self.log('registration_support',observations=len(self.hand_fit.rows),
                 paired=self.cfg.get('_paired_grip'),waited=grip_wait_until is not None)
        if self.cfg.get('_paired_grip'):
            source = 'paired_' + self.cfg['_paired_grip'] + '_' + source
        if self.single_stroke:
            from .fixed_grip import FixedGrip, paint_component
            self.fixed_grip=FixedGrip.capture(snapshot,grip,self.cfg)
            if self.fixed_grip is not None:
                self.cfg['_fixed_tip']=True
                self.motion.grasp(self)
                stripe=paint_component(snapshot.wrist.image,getattr(snapshot,'sleeve',None))
                self.log('grip_locked',stamp=after,tip_mm=self.fixed_grip.point,
                         tilt_deg=self.fixed_grip.angle,red_mark=stripe is not None,source=source)
        self.log('held',observations=valid,opening=grip['opening'],goal=grip['goal_opening'],
                 profile=self.cfg,tip_source=source)
    def begin_finish(self):
        if self.finishing:return
        self.finishing=True
        if self.single_stroke:
            self.seat_review_only=True
            self.log('seat_candidate',samples=[vars(s) for s in self.seats.samples])
        else:
            self.log('partial_retained' if getattr(self,'partial_exit',False) else 'seat_confirmed',
                     samples=[vars(s) for s in self.seats.samples])
        self.tr.prediction=None
        self.arm.watch=self.arm.poll
        self.lift_goal=None
        self.lift_no_motion=0
        self.lift_previous=None
        self.lift_plan_misses=0
        self.release_started=False

    def finish(self):
        # The release receipt is a one-way transition. A failed lift can
        # replan from feedback, never returning to align, insert or release.
        self.arm.poll()
        if not self.opened:
            if self.release_started:raise RuntimeError("松爪指令已发送，开度未确认，保持当前位置")
            if self.effort is not None:
                self.check_held(self.arm.read())
                from .partial_exit import retained
                ready=(retained(self,time.monotonic_ns()) if getattr(self,'partial_exit',False)
                       else self.seats.seated_frames(time.monotonic_ns()))
                if self.effort.error:raise RuntimeError("松爪前接触反馈失效，保持夹持")
                if not self.grip_ready() or not ready:
                    if not self.single_stroke:raise RuntimeError("松爪前就位或反馈证据过期，保持夹持")
                    self.finishing=False
                    self.arm.watch=self.watch
                    self.review_wait("就位观测临时过期，重新采集")
                    return False
            if self.single_stroke:
                self.log('seat_confirmed',samples=[vars(s) for s in self.seats.samples])
            self.mark("release")
            if getattr(self,'partial_exit',False):self.status("仍有缝隙 · 松爪","已啮合，卸力后保持稳定",.94)
            else:self.status("插入就位 · 松爪","已确认套管与端面位置，正在张开夹爪",.94)
            opening=self.cfg['release_open_pct']
            self.release_started=True
            try:
                receipt=self.jaw(opening)
                if (receipt['outcome']!='OPENING_REACHED' or not
                        abs(receipt['gripper']['opening']-opening/100.)<=.025):
                    raise RuntimeError("未确认夹爪张开，保持当前位置")
            except BaseException:
                arm=getattr(getattr(self,"d",None),"arm",None)
                if hasattr(arm,"freeze_opening"):arm.freeze_opening()
                raise
            self.opened=True
            self.fixed_grip=None
            self.cfg.pop('_fixed_tip',None)
            self.motion.grasp(self,released=True)
            self.log('released',opening=receipt['gripper']['opening'])
        _,p,r=self.pose()
        if self.lift_goal is None:
            self.lift_goal=p+np.array([0.,0.,self.cfg['post_insert_lift_mm']])
            self.lift_rotation=r
        remaining=self.lift_goal[2]-p[2]
        if self.effort is not None:
            g=self.arm.read()['gripper']
            if not (g['active'] and g['mode']==1 and abs(g['opening']-self.cfg['release_open_pct']/100.)<=.025):
                raise RuntimeError("夹爪开度变化，停止抬手")
        if remaining>min(1.5,self.cfg["post_insert_lift_mm"]*.15):
            if self.lift_previous is not None:
                self.lift_no_motion=self.lift_no_motion+1 if self.lift_previous-remaining<.25 else 0
                if self.lift_no_motion>=3:raise RuntimeError("已松爪，抬升连续未进展，保持当前位置")
            self.lift_previous=remaining
            self.mark("lift")
            self.status("已松爪 · 竖直抬起",f"剩余高度 {remaining:.1f} mm",.98)
            lengths=continuation.lift_lengths(remaining,getattr(self,'lift_plan_misses',0))
            opts=[(idx,p+np.array([0.,0.,distance]),self.lift_rotation,False)
                  for idx,distance in enumerate(lengths)]
            if self.lift_plan_misses and self.effort is not None:
                from .exit_pose import options
                fallback=options(self,p,r,remaining)
                if fallback:
                    opts=fallback
                    self.cfg['_open_exit']=g['opening']
                    self.log('lift_adjustment',remaining=remaining,variants=len(fallback))
            if (self.effort is not None and self.release_started and self.opened
                and self.finishing and '_open_exit' not in self.cfg):
                self.cfg['_released_lift']=float(g['opening'])
            try:self.arm.go(None,None,.65,options=opts)
            finally:
                self.cfg.pop('_open_exit',None)
                self.cfg.pop('_released_lift',None)
            self.lift_plan_misses=0
            return False
        self.log('lifted',height_mm=self.cfg['post_insert_lift_mm']-remaining)
        if getattr(self,'partial_exit',False):
            self.log('partial_exit',seated=False)
            self.status("未插到底","仍有缝隙，已松爪抬起",1.)
        else:self.status("插入完成","夹爪已张开，机械臂已抬起",1.)
        return True

    def advance(self):
        if self.finishing:return self.finish()
        samples=list(self.seats.samples)
        if self.recheck_before_rim:
            self.motion.reobserve(self,samples)
            return False
        if self.effort is not None and self.after_stroke_ns is not None and (self.contact_sent or self.engaged):
            return self.evaluate_contact()
        if getattr(self,"contact_sent",False):
            # The only valid next transition is verified seating in refine().
            start,n=self.contact_start
            _,tip,_=self.pose()
            relative=float((start-tip)@n)
            if self.partial_baseline is not None:
                relative+=min(0.,float((self.target.xyz-self.partial_baseline[2])@n))
            self.check_progress(relative)
            self.status("复核就位","已执行一次轴向推进，等待视觉与行程确认",.92)
            return False
        now_ns=time.monotonic_ns()
        partial=(recent_three(samples,now_ns) and self.seats.open_stamp is not None and
                 self.seats.open_stamp<samples[0].stamp and now_ns-self.seats.open_stamp<12_000_000_000 and
                 all(s.entering and not s.obstructed for s in samples))
        if partial and not self.engaged:
            if not self.grip_ready() or mating.conflict(self,now_ns):return False
            _,tip,rot=self.pose()
            da,db,gap,angle,tilt=errors(self.target,tip,rot,self.cfg)
            self.hold_for_contact=True
            if (not mating.shape_permit(self,self.target,tip,rot) or not self.edge_mode or math.hypot(da,db)>.50 or abs(angle)>math.radians(1.1)
                or tilt>math.radians(1.1) or gap>1.5 or any(s.hidden for s in samples)
                or np.ptp([s.side for s in samples])>.018 or np.ptp([s.separation for s in samples])>.035
                or np.ptp([s.span for s in samples])>2.5):
                self.status("复核啮合","暂不推进，等待入口相对位置稳定",.9)
                return False
            # A captured plug must not be steered laterally. Determine the
            # remaining axial motion from the visible shoulder and face span.
            ratio=float(np.median([s.separation for s in samples]))
            if ratio<=.54 or any(s.seated for s in samples):
                self.status("复核就位","正在核对套管下缘和端面标记",.92)
                return False
            if self.contact_goal is None:
                p,r=tip,rot
                self.stroke_outline_shift=getattr(self.target,'outline_shift_mm',0.)
                self.stroke_outline_long=getattr(self.target,'outline_long_mm',0.)
                self.contact_start=(p.copy(),axes(self.target)[:,2])
                self.partial_baseline=(p.copy(),r.copy(),self.target.xyz.copy(),self.target.angle,self.contact_start[1])
                stroke=min(self.cfg['seat_depth_mm']+min(0.,gap),max(.8,(ratio-.53)*self.cfg['dot_width_mm']))
                if stroke<=.05:
                    self.status("复核就位","已达到估计行程，保持原位置",.92)
                    return False
                self.contact_goal=(p-axes(self.target)[:,2]*stroke,r)
                self.status("轴向就位",f"已进入插口，剩余估计 {stroke:.2f} mm",.9)
            self.freeze_grip()
            self.stroke_reference=contact_reference(samples)
            self.mark("seat")
            try:
                self.motion.axial(self,*self.contact_goal,self.contact_start[1],.25)
            except Replan as exc:
                if getattr(exc,'dispatched',None) is False:
                    self.contact_goal=self.contact_start=self.partial_baseline=None
                    self.frozen_slip=None
                    raise
                self.contact_sent=True
                self.stroke_ended()
                raise Blocked("轴向就位中断，复核退离条件 · "+str(exc)) from exc
            except Blocked:
                self.contact_sent=True
                self.stroke_ended()
                raise
            self.contact_sent=True
            self.stroke_ended()
            self.report_effort()
            return False
        if not self.engaged and (self.hold_for_contact or any(
                s.entering or s.seated for s in samples if not s.obstructed)):
            # Loss of a partial/obscured capture is not evidence of separation.
            if not self.edge_mode or not entry_frames_for_lift(samples,now_ns) or any(s.entering for s in samples):
                self.hold_for_contact=True
                self.status("复核啮合","等候连续外露或啮合证据，保持当前孔轴",.90)
                return False
            self.hold_for_contact=False
        if self.contact_goal is not None and (len(samples)<3 or all(s.separation<.65 for s in samples)):
            self.status("复核就位","等待端面重新可见，保持当前轴线",.92)
            return False
        self.contact_goal=None;self.contact_sent=False
        if not self.engaged:
            basis=self.motion.entry_pose(self)
            if basis is None:return False
            p,r,n=basis
            # Preserve command continuity when changing from vision to axial feed.
            # Re-entering Cartesian mode here disturbed a verified alignment.
            self.coupled_shift=None;self.coupled_anchor=False
            mating.arm_approach(self,self.target,p,r,time.monotonic_ns())
            self.stroke_outline_shift=getattr(self.target,'outline_shift_mm',0.)
            self.stroke_outline_long=getattr(self.target,'outline_long_mm',0.)
            self.baseline=(p.copy(),r.copy(),self.target.xyz.copy(),self.target.angle,n)
            self.freeze_grip()
            self.engaged=True;self.stroke_stage=0;self.check_since=None
        start,r,face,angle,normal=self.baseline
        q,p,_=self.pose()
        if getattr(self,'coupled_shift',None) is not None:
            _,_,face,_,_=matched_base(self,self.baseline,p,self.target)
        if np.linalg.norm(self.target.xyz[:2]-face[:2])>3 or abs(delta(self.target.angle,angle))>.14:
            shared,lateral=relative_motion(self.baseline,p,self.target)
            if self.stroke_stage and shared:
                self.log('common_motion',lateral=lateral)
                if self.settle_review is None:self.settle_review=time.monotonic()
                if time.monotonic()-self.settle_review<.8:
                    self.status("复核共同移动","保持原轴，不横向追赶充电器",.92)
                    return False
                raise Blocked('端面随动且未确认就位')
            if self.stroke_stage:
                if self.last_effort and self.last_effort.get('load_break'):
                    if self.settle_review is None:self.settle_review=time.monotonic()
                    if time.monotonic()-self.settle_review<.8:
                        self.status("复测就位","核对套管、端面和推进反馈",.92)
                        return False
                raise Blocked("推进后端面位置变化，卸力复测")
            if (p-face)@normal>1:
                self.engaged=False;self.baseline=None
            else:self.status("核对啮合状态","充电器发生位移，保留夹持并持续观察",.88)
            return False
        travel,depth,remaining=insertion_progress(self.baseline,p,self.target,self.cfg['seat_depth_mm'])
        self.log('axial_progress',travel=travel,depth=depth,remaining=remaining,stage=self.stroke_stage)
        if self.stroke_stage and remaining>.65:
            if sustained_load(self.last_effort) and (travel<.5 or depth<0.):
                raise Blocked("受力未入孔")
            self.check_progress(depth)
        if any(s.obstructed for s in samples):
            self.status("复核就位","端面有遮挡，等待重新观察",.91)
            return False
        if remaining>.65 and self.stroke_stage<2:
            # Use one absolute stroke only with measured entry and fresh visual evidence.
            aligned=(recent_three(samples,time.monotonic_ns()) and self.edge_mode
                and (self.after_stroke_ns is None or samples[0].stamp>self.after_stroke_ns)
                and np.ptp([s.side for s in samples])<=.018
                and np.ptp([s.separation for s in samples])<=.035
                and np.ptp([s.span for s in samples])<=2.5 and all(
                abs(item.side)<.048 and .40<item.separation<.82
                and not item.hidden and not item.obstructed for item in samples))
            if self.stroke_stage and not (aligned and travel>.25):
                self.status("复核就位","等待入口啮合证据，保持当前轴线",.90)
                return False
            final_depth=self.cfg['seat_depth_mm']
            captured=(aligned and depth>.25 and self.seats.open_stamp is not None
                      and 0<=time.monotonic_ns()-self.seats.open_stamp<12_000_000_000
                      and 0<=time.monotonic_ns()-samples[-1].stamp<550_000_000
                      and all(item.entering and not item.seated and item.separation>.54 for item in samples))
            straight=self.direct_axis and self.stroke_stage==0 and self.edge_mode
            final=self.single_stroke or bool(self.stroke_stage) or captured or straight
            stage_depth=final_depth if final else final_depth-1.5
            # Neither movement of the workpiece nor noise in the apparent
            # depth may increase the absolute or the relative insertion goal.
            step=stage_depth-max(float((face-p)@normal),float((self.target.xyz-p)@normal))
            if step<=.05:
                self.stroke_stage+=1
                return False
            if straight:
                self.status("孔前下探",f"估计距孔口 {max(0.,-depth):.2f} mm · 尚未确认入孔",.84)
            elif final:
                self.status("沿轴推进",f"计划剩余 {step:.2f} mm · 待确认就位",.91)
            else:
                self.status("孔前试探",f"计划行程 {step:.2f} mm · 尚未确认入孔",.86)
            rate=.25 if straight or captured or not final else .18
            if self.stroke_stage and sustained_load(self.last_effort):
                rate=min(rate,.18)
                self.log('load_pacing',rate=rate,remaining=remaining)
            elif self.stroke_stage and captured:
                rate=finishing_rate(rate,depth,travel,samples,self.last_effort,time.monotonic_ns())
                self.log("entry_feed",rate=rate,depth=depth,travel=travel,remaining=remaining)
            self.stroke_reference=contact_reference(samples)
            if self.single_stroke:
                self.log('single_stroke',gap=max(0.,-depth),step=step,rolling=self.rolling_entry)
            self.mark("press" if final else "advance")
            try:
                self.motion.axial(self,p-normal*step,r,normal,rate)
            except Replan as exc:
                if not self.stroke_stage and getattr(exc,'dispatched',None) is False:
                    self.engaged=False;self.baseline=None
                    self.frozen_slip=None
                    self.approach_sample=self.entry_stamp=None
                    raise
                self.stroke_ended()
                raise Blocked("推进中断，复核退离条件 · "+str(exc)) from exc
            except Blocked:
                self.stroke_ended()
                raise
            self.stroke_stage=2 if final else 1
            self.stroke_ended()
            self.report_effort()
            return False
        self.status("复核就位",f"估计入孔 {depth:.2f} mm，等待行程与视觉共同确认",.92)
        return False

from .removal import GraspMixin,RemoveMixin

class Grasp(GraspMixin,Job):
    pass

class Remove(RemoveMixin,Grasp):
    pass

JOBS={'usbInsert':Insert,'usbGrasp':Grasp,'usbRemove':Remove}
