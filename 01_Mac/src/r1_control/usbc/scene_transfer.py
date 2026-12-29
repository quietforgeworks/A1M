"""Take over a lost wrist target using current, independent global sightings.

Observations authorize a checked lift or a high viewing move only. Fresh
wrist registration and the normal insertion state machine are still needed.
"""
from collections import deque
import time
import numpy as np
from .scene_guidance import SceneHint,coarse_world,guided_views
from .precision import exposed_free_window
from .seating import SeatHistory
from .insertion_guard import Blocked,StrokeMonitor,_stationary
from .vision import skin_on_target
from .mating import fresh_lip


def _point(s,now):
    scene=getattr(s,'scene',None)
    f=getattr(s,'forecast',None)
    if (scene is None or not 0<=scene.age<.23 or not 0<=now-scene.ns<230_000_000
        or f is None or not f.observed or f.stamp_ns!=scene.ns or f.measured_ns!=scene.ns
        or f.source in ('last','housing','cnn_housing','coast') or not f.confidence>=.70
        or not 0<=f.uncertainty_px<=4. or s.point is None):return None
    p=np.asarray(s.point,float)
    if p.shape!=(2,) or not np.isfinite(p).all():return None
    x,y=np.rint(p).astype(int)
    if not (12<=x<=627 and 224<=y<=463):return None
    image=getattr(scene,'image',None)
    if not isinstance(image,np.ndarray) or image.shape!=(480,640,3):return None
    if skin_on_target(image[y-6:y+9,x-7:x+8]):return None
    return p.copy()


class Transfer:
    def __init__(self,cam):
        self.cam=cam
        self.global_rows=deque(maxlen=3)
        self.wrist_rows=deque(maxlen=3)
        self.last=0
        self.active=False
        self.rebased=False
        self.since=0

    def reset_window(self,after):
        self.global_rows.clear();self.wrist_rows.clear()
        self.last=after

    def sample(self,shots,now):
        for s in shots:
            if s.cam is not self.cam or s.wrist is None:continue
            if s.wrist.ns<=self.last:continue
            if not self.wrist_rows or s.wrist.ns>self.wrist_rows[-1].wrist.ns:self.wrist_rows.append(s)
            p=_point(s,now)
            if p is None or s.scene.ns<=self.last:continue
            if self.global_rows:
                stamp,x=self.global_rows[-1]
                if s.scene.ns<=stamp:continue
                if s.scene.ns-stamp>175_000_000 or np.linalg.norm(p-x)>3.5:
                    self.global_rows.clear()
            self.global_rows.append((s.scene.ns,p))
        if len(self.global_rows)<3:return None
        times,coords=zip(*self.global_rows)
        if (shots[-1].scene is None or times[-1]!=shots[-1].scene.ns
            or _point(shots[-1],now) is None or now-times[0]>340_000_000
            or times[-1]-times[0]<40_000_000
            or np.linalg.norm(np.ptp(coords,axis=0))>4.):return None
        return np.median(coords,axis=0)


def _lock_agreement(shot,cfg,lock):
    """Compare two current measurements with the physical grip lock.

    A dark slot beyond a fully visible lip can prevent the high-view
    transverse-contrast fit. Require independent metal sidewalls and the
    current shoulder strip to agree on the end before using that evidence.
    """
    from .plug_model import _centres
    h,s=shot.held,shot.seat
    if (lock is None or h is None or s is None or s.stamp!=shot.wrist.ns
        or s.hidden or s.obstructed or s.seated or s.entering or getattr(s,'flush',False)
        or not .77<s.separation<1.10 or not 24.<(s.visible_metal_px or 0.)<44.
        or getattr(h,'compact',False) or getattr(h,'foreshortened',True)
        or h.confidence<.75 or h.support<10 or h.wall_rms_px>.55):return None
    lip=np.asarray(h.lip,float)
    if (lip.shape!=(2,) or not np.isfinite(lip).all()
        or abs(lip[1]-s.shoulder-s.visible_metal_px)>2.5
        or abs(lip[0]-s.center)>5.):return None
    value=_centres(lip,shot.wrist.image.shape,cfg)
    if value is None or not np.linalg.norm(value[0]-lock.point[:2])<.65:return None
    return value[0]


def _free(job,track,now,*,report=None,return_lock=None):
    shots=tuple(track.wrist_rows)
    if not exposed_free_window(shots,job.d.cam,now):return False
    tips=[]
    for s in shots:
        if (s.wrist.ns<=track.last or job.exposure_pose(s.wrist.ns) is None
            or getattr(s,'contact_occluded',False)
            or skin_on_target(s.wrist.image[433:564:2,881:982:2])):return False
        tip=fresh_lip(s,job.cfg)
        if tip is None:
            # Same current metal edge, recovered by the glare/side-wall pass.
            # Neither a projected sleeve nor a previous lip authorizes a lift.
            from .plug_model import measure_lip
            tip=measure_lip(s,job.cfg,acquiring=True)
            if tip is None or not tip.source.startswith('metal_lip'):
                if return_lock is None:return False
                value=_lock_agreement(s,job.cfg,return_lock)
                if value is None:return False
                tips.append(value)
                continue
        if hasattr(tip,'center_xy_mm'):tips.append(tip.center_xy_mm)
    if tips and (len(tips)!=3 or np.linalg.norm(np.ptp(tips,axis=0))>.65):return False
    state=job.arm.read()
    job.check_held(state)
    if not _stationary(state):return False
    try:
        monitor=StrokeMonitor(job.effort,np.array([0.,0.,1.]),job.cfg,now*1.e-9)
        monitor.stationary_bias()
    except Blocked as error:
        if report is not None:report.append(str(error))
        return False
    return True


def _abandon(job):
    from .cartesian_guidance import controller
    job.target=job.anchor=job.global_lock=job.stable_scene=None
    job.shift=job.global_hits=job.misses=job.search=0
    job.near=job.edge_mode=job.pending_view=job.observing=False
    job.vision_lost=None
    job.approach_sample=job.entry_stamp=job.approach_since=None
    job._blocked_view=job.preinsert_attempt=None
    job.seats=SeatHistory();job.tr.prediction=None
    job.motion_frames.clear();job.fit.clear();job.progress.clear()
    controller(job).reset_target()
    job.cfg.pop('_live_face',None)
    job.reset_models()


def outside_shift(job,shot,raw,tip,face,old,normal):
    """Only classify a stop. This function never authorizes a new reference."""
    seat=shot.seat
    if (not job.cfg.get('_servo_entry') or not getattr(job,'single_stroke',False)
        or not job.engaged or job.baseline is None or job.occupied or job.finishing
        or job.contact_sent or job.stroke_stage or job.contact_start is not None
        or job.hold_for_contact or getattr(job,'partial_baseline',None) is not None
        or getattr(job,'crossed_rim',False) or getattr(job,'axial_latched',False)
        or getattr(job,'completion_sent',False) or getattr(job,'recheck_before_rim',False)
        or getattr(job,'coupled_shift',None) is not None or getattr(job,'free_bias',None) is None
        or not job.effort or job.effort.error or not job.grip_ready()
        or getattr(shot,'contact_occluded',False) or seat is None or seat.obstructed
        or seat.hidden or seat.entering or seat.seated or not (seat.visible_metal_px or 0.)>=24.
        or not (seat.sleeve_quality or 0.)>=.70):return False
    if abs(float((face.xyz-old)@normal))>.85:return False
    points=(raw,tip,job.arm.commanded_tip())
    return all(float((x-base)@normal)>2.4 for base in (old,face.xyz) for x in points)


def _insert_owner(job):
    """Only the still-running click may consume a replacement observation."""
    host=job.d
    return bool(getattr(host,'active_action',None)=='usbInsert' and
        getattr(host,'kind',None)=='manual' and getattr(host,'cam',None) is not None and
        not any(getattr(host,k,False) for k in ('block','ai','pending_ai','hold_review','paused')) and
        all(getattr(host,k,None) is not None and not getattr(host,k).is_set()
            for k in ('cancel','stop')) and getattr(job,'single_stroke',False))


def _current_face(job,shot):
    """Two actual near marks are sufficient. Never recycle the old rim fit."""
    from .geometry_usb import edge_target
    f=shot.face
    if (not f or getattr(f,'measured_marks',0)<2 or f.edge is None or
        getattr(f,'recenter_only',False) or getattr(f,'terminal_only',False) or
        getattr(f,'housing',None) is not None or getattr(f,'outline_only',False) or
        getattr(f,'predicted',False)):return None
    q=job.exposure_pose(shot.wrist.ns)
    if q is None or np.shape(q)!=(7,) or not np.isfinite(q).all():return None
    cfg=job.cfg.copy()
    for key in ('_plane_normal','_rim_anchor','_rim_tool_yz_mm','_far_width_mm','_live_face'):
        cfg.pop(key,None)
    return edge_target(q,[f],shot.wrist.image.shape,cfg,raw=True)


def _return_clear(job,shot,target,now):
    """Veto a hand in either view, including a hand beside a hidden port."""
    from .post_safety import hand_at_contact
    from .scene_registration import offset
    from registration import project
    from transfer import CAM
    a=shot.scene
    if (a is None or not 0<=a.age<.23 or not 0<=now-a.ns<300_000_000 or
        abs(a.ns-shot.wrist.ns)>120_000_000 or getattr(shot,'contact_occluded',False)
        or shot.sleeve is None or shot.seat is None or shot.seat.stamp!=shot.wrist.ns
        or shot.seat.obstructed or shot.seat.hidden or shot.seat.entering or shot.seat.seated
        or getattr(a.image,'shape',None)!=(480,640,3)):return False
    if hand_at_contact(shot.wrist.image,shot.sleeve,*shot.face.edge):return False
    pixel=project(CAM,target.xyz[None,:])[0]+offset(job.cfg)
    if not np.isfinite(pixel).all():return False
    direct=_point(shot,now)
    if direct is not None and np.linalg.norm(pixel-direct)>16.:return False
    # Include the near side of the fixture, not just the tiny dark slot.
    x,y=np.rint(pixel).astype(int)
    if not (24<=x<616 and 24<=y<456):return False
    return not any(skin_on_target(a.image[v-8:v+8,u-8:u+8])
                   for u in (x-15,x,x+15) for v in (y-12,y+4,y+16))


def _clear_scene(job):
    registration=job.scene_registration
    registration.anchor=registration.port_before=None
    registration.port_rows.clear();registration.direct.clear();registration.samples.clear()
    job._global_fallback=job._scene_transfer=job._peripheral_transfer=None
    job._direct_scene=deque(maxlen=3)
    job._view_pixel=job.guide_location=job.used_prediction=None
    job.view_misses=0
    job.unclear_rim_since=None
    job._wrist_scene_pair=None
    job._manual_lost_ns=None
    job._manual_scale=None
    job._entry_views=()
    grip=getattr(job,'_entry_grip',None)
    if grip is not None:grip.reset_window()


def _remember_scale(job,shot,now):
    """Keep a short-lived dimensionless calibration, never the old world point."""
    datum=getattr(job,'face_datum',None)
    values=tuple(getattr(datum,'long_reference',()))
    direction=getattr(datum,'long_reference_direction',None)
    key=(id(shot.cam),getattr(shot.wrist,'generation',0))
    if (len(values)<5 or getattr(datum,'key',None)!=key or
        not 0<=now-datum.last<200_000_000 or np.shape(direction)!=(3,) or
        not np.isfinite(direction).all() or not np.isfinite(values).all() or
        min(values)<=.38 or max(values)>=.95 or np.ptp(values)>.038):return
    job._manual_scale=(datum.last,key,values,direction.copy())


def _restore_scale(job,saved,shot,old,new,now):
    if saved is None:return
    from .alignment import axes
    stamp,key,values,direction=saved
    # Same camera, same face orientation and matching housing placement.
    # The new image still has to supply its own width and lower contour.
    if (not 0<now-stamp<2_500_000_000 or
        key!=(id(shot.cam),getattr(shot.wrist,'generation',0)) or
        np.linalg.norm(new.xyz-old.xyz)>9. or abs(new.xyz[2]-old.xyz[2])>1.2 or
        abs(axes(new)[:,0]@direction)<.98):return
    datum=job.face_datum
    datum.key=key
    datum.long_reference.extend(values)
    datum.long_reference_direction=direction


def reacquired(job,shots,now):
    """Replace a moved/returned near target, never issue a motion or release.

    Return True to consume the window. The ordinary task must then obtain
    a *new* set of observations for alignment and its own entry permit.
    """
    from .alignment import axes
    from .geometry_usb import delta
    if (not shots or not _insert_owner(job) or not job.cfg.get('_servo_entry')
        or job.occupied or job.target is None or job.effort is None or job.effort.error
        or any(getattr(job,k,False) for k in ('contact_sent','crossed_rim','axial_latched',
            'stroke_stage','completion_sent','hold_for_contact','finishing','opened',
            'release_started','recovering','grip_reseat_required','seat_review_only'))
        or any(getattr(job,k,None) is not None for k in ('contact_start','contact_goal',
            'partial_baseline','partial_stop','coupled_shift'))
        or getattr(job,'air_break_kind',None) not in (None,'lateral')):return False
    stop=getattr(job,'_scene_recheck_ns',None)
    if stop is not None:
        if not _above_previous_rim(job):return False
    elif not job.free_observation() or getattr(job,'recheck_before_rim',False):return False
    if any(s.cam is not job.d.cam or s.wrist is None for s in shots):return False
    latest=shots[-1]
    near=stop is not None or getattr(job,'near',False)
    if (getattr(latest,'contact_occluded',False) or getattr(latest.seat,'obstructed',False)):
        if near:job._manual_lost_ns=latest.wrist.ns
        job.tr.prediction=None
        return True
    if latest.face is None:
        if near:job._manual_lost_ns=latest.wrist.ns
        return False
    if stop is None and job.free_observation():_remember_scale(job,latest,now)
    if len(shots)!=3:return False
    lost=getattr(job,'_manual_lost_ns',None)
    if stop is None and lost is None and not getattr(job,'near',False):return False
    if len({getattr(s.wrist,'generation',0) for s in shots})!=1:return False
    if any(not s.live() or s.wrist.ns<=max(stop or 0,lost or 0) for s in shots):return False
    if not 0<=now-latest.wrist.ns<150_000_000:return False
    fresh=_current_face(job,latest)
    if fresh is None or not np.isfinite(fresh.xyz).all():return False
    _,raw,r=job.pose()
    measured=job.corrected_tip(raw,r)
    if np.linalg.norm(fresh.xyz[:2]-measured[:2])>=25.:return False
    old=job.target
    if (stop is None and lost is None and np.linalg.norm(fresh.xyz[:2]-old.xyz[:2])<3.
            and abs(delta(fresh.angle,old.angle))<.09):return False
    # A locked camera and a loaded, unchanged grip remain independent
    # prerequisites. Keep the physical grip reference across a target change.
    lock=getattr(job,'fixed_grip',None)
    state=job.arm.read()
    if (not lock or not job.grip_ready() or not _stationary(state)
        or not all(lock.same_hold(s,state.get('gripper')) for s in shots)):return True
    faces=[_current_face(job,s) for s in shots[:-1]]+[fresh]
    if any(f is None for f in faces):return True
    if (len({getattr(s.scene,'generation',0) for s in shots})!=1 or
        any(not _return_clear(job,s,f,now) for s,f in zip(shots,faces))):return True
    points=np.stack([f.xyz for f in faces])
    if (not np.isfinite(points).all() or np.linalg.norm(np.ptp(points,axis=0))>.85
        or any(abs(delta(f.angle,fresh.angle))>.025 for f in faces)):return True
    commanded=job.arm.commanded_tip()
    for f in faces:
        normal=axes(f)[:,2]
        if not all(2.4<float((p-f.xyz)@normal)<30. for p in (raw,measured,commanded)):return True
    track=Transfer(job.d.cam)
    track.reset_window(max(stop or 0,lost or 0))
    track.sample(shots,now)
    if not _free(job,track,now,return_lock=lock):return True
    if stop is not None:
        from .free_entry import unloaded
        if not unloaded(job,now*1.e-9,force=True):return True
    # A pause, replacement of the camera or newly published obstruction
    # must win even if it arrived during the static load check.
    job.arm.poll()
    if (not _insert_owner(job) or job.tr.latest is None or job.tr.latest.cam is not job.d.cam
        or job.tr.latest.wrist is None or job.tr.latest.wrist.ns!=latest.wrist.ns
        or getattr(job.tr.latest,'contact_occluded',False)
        or getattr(job.tr.latest.seat,'obstructed',False)):return True
    scale=getattr(job,'_manual_scale',None)
    if stop is not None:
        from .insertion_guard import reset_target
        reset_target(job)
    _abandon(job)
    _clear_scene(job)
    _restore_scale(job,scale,latest,old,fresh,now)
    job._scene_recheck_ns=job._stopped_transfer=None
    job._redirect_view=False
    job.center_history=job.entry_vision=job.scan_hint=None
    job.entry_checks=job.axis_no_motion=job.center_attempts=0
    job.axis_evidence=job.axis_lock=job.approach_gap=None
    job.confirmed_approach=job.outside_correction_used=False
    job.target=fresh
    job.log('relocated_before_entry',source='fresh_near_face',stamp=latest.wrist.ns,
            previous=old.xyz,world=fresh.xyz,frames=3)
    job.status('已重新定位','按当前端面和夹持位置重新对准',.55)
    return True


def relocated(job, shots, now):
    """Consume a displaced free target even if a peripheral wrist cue persists."""
    from .cartesian_guidance import controller
    registration = getattr(job, 'scene_registration', None)
    stop=getattr(job,'_scene_recheck_ns',None)
    pending=stop is not None
    if pending:job.tr.prediction=None
    if reacquired(job,shots,now):return True
    if pending and hasattr(job.d,'active_action') and not _insert_owner(job):return True
    if pending:
        # Never fall through to in-place correction of the old hole.
        job.status('重新定位充电器','保持原位，复测全局位置、尖端外露和卸力状态',.35)
    if (not shots or registration is None or not job.cfg.get('_servo_entry')
        or job.occupied or job.effort is None or job.effort.error
        or job.target is None or job.finishing):
        return pending
    interrupted = _above_previous_rim(job)
    if pending:
        if not interrupted or getattr(job,'recovering',False) or getattr(job,'partial_baseline',None) is not None:return True
        track=getattr(job,'_stopped_transfer',None)
        if track is None or track.cam is not job.d.cam or track.last!=stop:
            track=job._stopped_transfer=Transfer(job.d.cam)
            track.reset_window(stop)
        point=track.sample(shots,now)
    else:
        if not job.free_observation() and not interrupted:return False
        point = None
        for shot in shots:
            point = registration.displaced(job,shot,now,approaching=interrupted)
    if point is None:
        return pending
    world = coarse_world(point,job.cfg)
    _, p, r = job.pose()
    if (not np.isfinite(world).all() or np.linalg.norm(world[:2])>600.
        or np.linalg.norm(world[:2]-job.target.xyz[:2])<22.
        or np.linalg.norm(world[:2]-p[:2])<25.):
        return pending
    latest = shots[-1]
    job.approach_sample = job.entry_stamp = None
    job.tr.prediction = None
    job.motion_frames.clear()
    controller(job).reset()
    if not pending:
        track = Transfer(job.d.cam)
        track.sample(shots,now)
    feedback = []
    if (not job.grip_ready() or not _free(job,track,now,report=feedback)):
        reason = feedback[-1] if feedback else '等待金属头外露、夹持稳定和端面分离'
        job.status('全局已发现新位置',reason,.24)
        if now-getattr(job,'_pending_scene_stamp',0)>500_000_000:
            job.log('relocation_pending',pixel=point,reason=reason,stamp=latest.scene.ns)
            job._pending_scene_stamp=now
        return True
    if interrupted:
        from .free_entry import unloaded
        if not unloaded(job,now*1.e-9,force=pending):
            return True
    job.arm.poll()
    job.log('relocated_before_entry',pixel=point,world=world,
            previous=job.target.xyz,stamp=latest.scene.ns)
    if interrupted:
        from .insertion_guard import reset_target
        reset_target(job)
    if pending:
        job._scene_recheck_ns=job._stopped_transfer=None
        controller(job).reset_target()
        job.outside_correction_used=False
    _abandon(job)
    _clear_scene(job)
    job._redirect_view=True
    if min(p[2],job.arm.commanded_tip()[2])<world[2]+34.:
        job.reacquire(p,r)
    return True


def _above_previous_rim(job):
    # Only a cancelled, *unentered* approach with measured clearance.
    if (not getattr(job,'recheck_before_rim',False) or job.baseline is None
        or getattr(job,'crossed_rim',False) or getattr(job,'axial_latched',False)
        or job.contact_sent or job.stroke_stage or job.contact_start is not None
        or job.hold_for_contact or job.finishing or getattr(job,'completion_sent',False)):
        return False
    _,_,rim,_,n=job.baseline
    _,tip,r=job.pose()
    return bool(min(float((p-rim)@n) for p in (
        tip,job.corrected_tip(tip,r),job.arm.commanded_tip()))>2.4)

def take_over(job,shots,now_ns,*,peripheral=False):
    """True consumes this observation; no contact or stale-forecast escape."""
    if (not shots or job.occupied or getattr(job,'recovering',False)
        or getattr(job,'crossed_rim',False)
        or getattr(job,'partial_baseline',None) is not None
        or job.effort is None or job.effort.error):return False
    from .camera_priority import wrist_owns
    for exposure in shots:wrist_owns(job,exposure)
    if peripheral:
        # A peripheral bearing cannot supply a metric wrist pose. Use it
        # only to corroborate separation, not to steer two controllers.
        s=shots[-1]
        if (not getattr(s.face,'recenter_only',False) or job.target is not None
            or not job.free_observation() or getattr(s,'contact_occluded',False)
            or not job.grip_ready() or s.held is None or s.face.measured_marks<3
            or np.linalg.norm(s.face.center-s.held[1])<135.):return False
    elif wrist_owns(job,shots[-1]):return False
    interrupted=bool(getattr(job,'recheck_before_rim',False))
    if not job.free_observation() and not (interrupted and _above_previous_rim(job)):return False
    s=shots[-1]
    if s.cam is not job.d.cam or s.wrist is None:return False
    key='_peripheral_transfer' if peripheral else '_scene_transfer'
    track=getattr(job,key,None)
    if track is None or track.cam is not s.cam:
        track=Transfer(s.cam);setattr(job,key,track)
    point=track.sample(shots,now_ns)
    if point is None:
        if track.active:
            job.status('重新定位','等待连续实测的全局充电器位置',.18)
            return True
        return False
    world=coarse_world(point,job.cfg)
    if not np.isfinite(world).all() or np.linalg.norm(world[:2])>660.:return False
    _,p,r=job.pose()
    if not track.active:
        # A wrist observation of this same charger always wins. Account
        # for the global camera's registration uncertainty at the edge.
        previous=job.target
        if (s.face is not None and not getattr(s.face,'recenter_only',False)
            and (getattr(s.face,'slot',False) or getattr(s.face,'edge',None) is not None)
            and getattr(s.face,'measured_marks',0)>=2):
            return False
        if previous is not None:
            if np.linalg.norm(world[:2]-previous.xyz[:2])<32.:return False
            if (s.face is not None and getattr(s.face,'edge',None) is not None
                and getattr(s.face,'measured_marks',0)>=2 and s.seat is not None):return False
        elif not peripheral and job.grip_ready() and not getattr(job,'pending_view',False):
            return False
        if np.linalg.norm(world[:2]-p[:2])<30.:return False
    # Do not let a temporarily missing marker or exposure override a
    # pending unload. The physical plug, jaw and arm must agree on release.
    feedback=[]
    if not _free(job,track,now_ns,report=feedback):
        if feedback:
            report_pending(job,track,point,s.scene.ns,feedback[-1])
            return True
        if track.active:
            job.status('复核线头','等待外露金属、无遮挡与无牵拉反馈',.20)
            return True
        return False
    if not track.active:
        if interrupted:
            from .free_entry import unloaded
            from .insertion_guard import reset_target
            if not unloaded(job,now_ns*1.e-9):return False
            reset_target(job)
        track.active=True;track.since=now_ns
        old=None if job.target is None else job.target.xyz.copy()
        _abandon(job)
        job.log('global_transfer',pixel=point,world=world,prior=old,stamp=s.scene.ns)
    if not job.grip_ready():
        if track.rebased or getattr(job,'fixed_grip',None) is not None:
            job.status('复核夹持','等待当前夹持稳定后继续观察',.20)
            return True
        track.rebased=True
        job.prepare()
        track.reset_window(time.monotonic_ns())
        return True
    if min(p[2],job.arm.commanded_tip()[2])<world[2]+30.:
        # No lateral aiming from the low pose. Recollect independent
        # observations AFTER the measured arrival, including after a short
        # intermediate lift near a wrist limit.
        job.reacquire(p,r)
        track.reset_window(time.monotonic_ns())
        return True
    hint=SceneHint(point,world,True,(now_ns-s.scene.ns)*1.e-9,0.,None,
                   s.scene.ns,'port',float(s.forecast.uncertainty_px))
    options=guided_views(hint,job.cfg,p,r,0)
    if not options:return True
    job.status('全局重新定位','已确认线头在孔外，移至新端面上方重新找孔',.27)
    job.log('global_transfer_view',pixel=point,world=world,stamp=s.scene.ns,
            age_ms=(now_ns-s.scene.ns)*1.e-6)
    job.anchor=point.copy();job.anchor_stamp=s.scene.ns
    job.guide_location=point.copy();job.search=1
    job.arm.observation_only=True
    job.scanning=True;job.found=job.scan_hint=None
    try:
        job.arm.go(None,None,1.45,options=options)
        job.observing=True
        setattr(job,key,None)
    finally:
        job.scanning=False;job.arm.observation_only=False
        job.scan_hint=None
    return True


def report_pending(job,track,point,stamp,reason):
    # Keep tracking the new body even if a lift is still forbidden. A
    # pending measurement is never used for steering or entry.
    if stamp-getattr(track,'reported_ns',0)>500_000_000:
        job.log('pending_retarget',pixel=point,stamp=stamp,reason=reason)
        track.reported_ns=stamp
        job.status('追踪新位置 · 待卸力',f'全局位置 ({point[0]:.0f}, {point[1]:.0f}) · '+reason,.24)


def displaced_before_retry(job,track,shot,now):
    """Cancel a pending *unstarted* alignment retreat. Never issue a move."""
    from .insertion_guard import _untouched,reset_target
    from .alignment import axes
    if (not _untouched(job) or job.finishing or job.target is None
        or job.contact_start is None or getattr(job,'crossed_rim',False)
        or getattr(job,'axial_latched',False) or getattr(job,'air_break_kind',None)
        or job.effort is None or job.effort.error or job.d.cam is not track.cam
        or shot.cam is not track.cam or not shot.live() or shot.seat is not None
        or getattr(shot,'contact_occluded',False)):
        track.reset_window(now)
        return False
    face=shot.face
    if face is not None and (not getattr(face,'recenter_only',False)
        or face.measured_marks<3 or shot.held is None
        or not np.linalg.norm(face.center-shot.held[1])>135.):
        track.reset_window(now)
        return False
    point=track.sample([shot],now)
    if point is None or not job.grip_ready():return False
    world=coarse_world(point,job.cfg)
    _,tip,r=job.pose()
    old=job.target.xyz
    normal=axes(job.target)[:,2]
    if (not np.isfinite(world).all() or np.linalg.norm(world[:2])>660.
        or np.linalg.norm(world[:2]-old[:2])<32.
        or np.linalg.norm(world[:2]-tip[:2])<30.
        or not all(float((x-old)@normal)>2.4 for x in
                   (tip,job.corrected_tip(tip,r),job.arm.commanded_tip()))):return False
    feedback=[]
    if not _free(job,track,now,report=feedback):
        if feedback:report_pending(job,track,point,shot.scene.ns,feedback[-1])
        return False
    job.arm.poll()
    job.log('precontact_retarget',old=old,new=world,pixel=point,stamp=shot.scene.ns)
    reset_target(job)
    job._global_fallback=job._scene_transfer=job._peripheral_transfer=None
    job._freed_view=False
    job.guide_location=job._previous_scene_angle=job._next_hull=None
    job.used_prediction=None
    job.pending_view=True
    job._view_pixel=None
    job.mark('approach')
    job.status('充电头已移位','取消旧孔位，重新核对外露线头和新端面',.24)
    return True
