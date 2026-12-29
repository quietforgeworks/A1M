"""Only classify breaks occurring before the tip reaches the workpiece.
This module never sends a path or bypasses a force or freshness interlock.
"""
import math
import numpy as np
from .slip import Slip,_metric
from .alignment import axes
from .geometry_usb import tip_pose
from .seating import recent_three
from .overlap import visible_shank

def bridge_grip(job,shot,jaw,slip):
    """Use measured shoulder displacement during a short upper-edge dropout.

    A bridged measurement cannot renew its own reference or mask a change
    of jaw width. Require an independent live face, sleeve and both walls.
    """
    s=getattr(shot,'sleeve',None)
    seat=getattr(shot,'seat',None)
    wrist=getattr(shot,'wrist',None)
    valid=(s is not None and wrist is not None and s.shoulder_observed
        and not getattr(s,'bright_transition',False) and s.confidence>=.70
        and getattr(s,'support',0)>=8 and s.wall_rms_px<=.95
        and seat is not None and not seat.obstructed and seat.stamp==wrist.ns
        and 0<=wrist.age<.18 and getattr(shot,'face',None) is not None
        and getattr(shot.face,'edge',None) is not None and
        (getattr(shot.face,'measured_marks',0)>=2 or
         (getattr(seat,'source','marks')=='housing'
          and getattr(getattr(job,'port_lock',None),'shell_count',0)>=2))
        and slip.stamp_ns==wrist.ns
        and jaw and jaw.get('active') and jaw.get('mode')==1 and not jaw.get('error_code')
        and not jaw.get('fault') and np.isfinite([s.tilt_deg,s.width_px,*s.shoulder]).all())
    if not valid:return slip
    tracker=getattr(job,'slip_tracker',None)
    xyref=getattr(tracker,'registered_shoulder_px',None)
    registered=(xyref is not None and getattr(tracker,'registration_stamp_ns',-1)==wrist.ns)
    point=xyref if registered else s.shoulder
    if slip.status in ('stable','shift') and abs(slip.rotation_deg)<=1.1:
        job.shoulder_reference=(slip,point.copy(),s.tilt_deg,s.width_px,float(jaw['opening']),registered)
        return slip
    ref=getattr(job,'shoulder_reference',None)
    if (slip.status!='unknown' or ref is None or not job.near
        or not 0<slip.stamp_ns-ref[0].stamp_ns<=220_000_000):return slip
    old,xy,angle,width,opening,was_registered=ref
    if registered!=was_registered:return slip
    if (abs(float(jaw['opening'])-opening)>.008 or abs(s.width_px-width)>1.5
        or abs(s.tilt_deg-angle)>.45 or abs(seat.shoulder-s.shoulder[1])>2.
        or abs(seat.center-s.shoulder[0])>2.):return slip
    val=_metric(np.vstack([xy,point]))
    if val is None or not np.isfinite(val).all():return slip
    u,v=val[1]-val[0]
    if abs(u)>.24 or abs(v)>.12:return slip
    return Slip('shift',old.axial_mm+float(u),old.lateral_mm+float(v),
                min(old.confidence,float(s.confidence),.78),
                old.rotation_deg+float(s.tilt_deg-angle),float(jaw['opening'])-opening,
                slip.stamp_ns,'paired_shoulder')

def bad_alignment(job,delta,slip,shot):
    """Suppress a single borderline optical jump only in verified free space."""
    rotation=slip.rotation_deg-job.frozen_angle
    limits=np.array([.35,.18,.65])
    vector=np.r_[delta,rotation]
    if not np.isfinite(vector).all():return True
    if np.all(abs(vector)<limits):
        job.shift_warning=None
        return False
    seat=getattr(shot,'seat',None)
    if (np.any(abs(vector)>[.55,.25,.95]) or seat is None or seat.obstructed
        or seat.hidden or seat.entering or seat.seated or seat.separation<=.72 or seat.shadow<=.10
        or seat.stamp!=slip.stamp_ns or not job.grip_ready() or job.contact_sent
        or job.stroke_stage or getattr(job,'crossed_rim',False) or job.target is None
        or abs(slip.opening_delta)>.01):return True
    _,p,r=job.pose()
    gap=(job.corrected_tip(p,r)-job.target.xyz)@axes(job.target)[:,2]
    if gap<2.4:return True
    old=getattr(job,'shift_warning',None)
    job.shift_warning=(slip.stamp_ns,vector)
    # The displacement is still applied by corrected_tip. A subsequent
    # exposure must confirm a borderline change before re-planning.
    if old is None:
        job.log('grip_innovation',delta=vector,gap=float(gap),stamp=slip.stamp_ns)
        return False
    return True

def observe_interrupted_approach(job,exc,now):
    """Quarantine an interrupted approach until *new* unloaded measurements.

    For the normal task the old controller sent a high-load interruption to
    seating review even if the shank was still entirely outside. An opposite
    sign took the terminal path instead. Neither branch could ever recover.
    This transition does not execute a move or establish a new load zero.
    """
    from .cartesian_guidance import controller
    if not getattr(job,'single_stroke',False):return outside_interruption(job,exc)
    if (str(exc) not in ('推进时反向负载持续异常','持续高阻力','受力但轴向无进展')
        or job.air_breaks or job.baseline is None or job.after_stroke_ns is None
        or job.occupied or job.finishing or job.hold_for_contact or job.axial_latched
        or job.crossed_rim or job.contact_sent or job.completion_sent
        or job.stroke_stage or not job.engaged or job.target is None
        or job.free_bias is None or job.effort is None or job.effort.error
        or job.coupled_shift is not None or not job.grip_ready()
        or getattr(job,'grip_reseat_required',False)):
        return False
    shot=job.tr.latest
    seat=getattr(shot,'seat',None)
    if (seat is None or shot.cam is not job.d.cam or not shot.live()
        or getattr(shot,'contact_occluded',False) or seat.stamp!=shot.wrist.ns
        or not 0<=now-seat.stamp<250_000_000 or seat.source!='marks'
        or seat.hidden or seat.entering or seat.seated or seat.obstructed
        or seat.separation<.73 or (seat.sleeve_quality or 0.)<.70
        or (seat.visible_metal_px or 0.)<28.):
        return False
    _,_,rim,_,n=job.baseline
    _,tip,r=job.pose()
    points=(tip,job.corrected_tip(tip,r),job.arm.commanded_tip())
    gap=min(float((p-origin)@n) for p in points for origin in (rim,job.target.xyz))
    if (not np.isfinite(gap) or gap<=1.65 or abs(float((job.target.xyz-rim)@n))>.45
        or not outside_interruption(job,exc)):
        return False
    job.air_stopped_ns=now
    job.seat_review_only=False
    controller(job).reset_target()
    job.tr.prediction=None
    job.log('outside_load_observation',stamp=seat.stamp,stop_ns=now,reason=str(exc),
            min_clearance_mm=gap,metal_px=seat.visible_metal_px)
    return True


def outside_interruption(job,exc):
    if (not getattr(job,'engaged',False) or job.baseline is None or
        job.contact_sent or job.stroke_stage or job.finishing or job.completion_sent
        or getattr(job,'crossed_rim',False) or job.contact_start is not None
        or job.effort is None or job.effort.error):return False
    reason=str(exc)
    reverse=reason=='推进时反向负载持续异常'
    kind=('load' if reverse or reason in ('持续高阻力','受力但轴向无进展') else 'lateral'
          if reason in ('推进时横向偏离孔轴','插头与孔口发生相对侧移') else 'grip'
          if reason=='沿轴动作中出现相对滑移，重新判定啮合' else None)
    if kind is None:return False
    start,_,rim,_,n=job.baseline
    _,raw,rot=job.pose()
    p=job.corrected_tip(raw,rot)
    gap=min(float((x-rim)@n) for x in (raw,p))
    travel=float((start-p)@n)
    if gap<1.55 or travel<-.20:return False
    early=kind=='load' and (travel<.80 or reason=='受力但轴向无进展')
    if reverse:
        # Never continue against an abnormal force. While still clearly in
        # free space, a reverse spike is not proof of a jam either. Cancel,
        # hold, and require a stationary, unloaded trace before re-planning.
        seat=getattr(getattr(job.tr,'latest',None),'seat',None)
        if (not seat or not job.grip_ready() or seat.obstructed or seat.hidden
            or seat.entering or seat.source!='marks' or seat.separation<.73
            or (seat.visible_metal_px or 0.)<28. or (seat.sleeve_quality or 0.)<.70
            or getattr(job,'coupled_shift',None) is not None or gap<1.65
            or job.free_bias is None or abs(float((job.target.xyz-rim)@n))>.45):
            return False
    if early:
        # Immediate contact transients are not an established free-motion
        # baseline. Keep the original obstruction response for those.
        onset=getattr(job.effort,'onset',None)
        if onset is None or job.after_stroke_ns is None or job.after_stroke_ns*1e-9-onset<.24:return False
        # An estimated gap alone cannot distinguish a jam from a free approach.
        # Require a visible full shaft, independent of the assumed port height.
        seat=getattr(getattr(job.tr,'latest',None),'seat',None)
        if (gap<2. or seat is None or seat.hidden or seat.obstructed or seat.entering
            or seat.source!='marks' or seat.separation<.76
            or (seat.visible_metal_px or 0)<28 or (seat.sleeve_quality or 0)<.70
            or not job.grip_ready()):return False
    job.early_load=early
    # The motor path is already revoked. A load event needs separately
    # observed unloading; never reinterpret a persisting press as free.
    job.air_breaks+=1
    job.air_break_kind=kind
    job.air_break_tip=p.copy()
    job.air_break_gap=gap
    job.air_break_reason=reason
    job.rolling_entry=job.direct_axis=False
    job.motion_frames.clear()
    job.approach_since=job.approach_sample=job.entry_stamp=None
    job.seats.samples.clear()
    job.check_since=None;job.after_stroke_ns=None
    job.recheck_before_rim=job.step_to_rim=True
    job.recenter_once=True
    job.log('outside_interruption',cause=reason,gap_mm=gap,travel_mm=travel,
            attempt=job.air_breaks)
    job.status('孔前复测','保留夹持，验证端面间距与卸载后从实际落点接续',.79)
    return True

def unloaded(job,now,*,force=False):
    from .insertion_guard import _stationary
    from .torque import tool_projection
    if not _stationary(job.arm.read()):return False
    if job.air_break_kind!='load' and not force:return True
    if job.free_bias is None or job.effort.error:return False
    with job.effort.lock:
        samples=[row for row in job.effort.samples if 0<=now-row[0]<=.15]
    if len(samples)<9 or now-samples[-1][0]>.04:return False
    seconds,q,tau=map(np.asarray,zip(*samples))
    if (np.max(np.diff(seconds))>.045 or np.min(np.diff(seconds))<=0
        or np.ptp(seconds)<.095):return False
    n=job.baseline[-1]
    p,j=map(np.asarray,zip(*(tool_projection(x,n,job.cfg) for x in q)))
    if not np.linalg.norm(np.ptp(p,axis=0))<.15:return False
    effort=tau[:,:7]-np.stack([job.effort.kin.gravity_torque(x) for x in q])
    diff=effort-job.free_bias
    norm=np.linalg.norm(j,axis=1)
    if np.min(norm)<1.e-9:return False
    score=np.sum(j*diff,axis=1)/norm
    return bool(np.max(abs(score))<.48 and np.median(abs(score))<.30)

def finish_air_check(job,samples,tip,now):
    if not getattr(job,'air_break_kind',None):return True
    from .insertion_guard import retreat_visible
    if not (recent_three(samples,now) and retreat_visible(samples,now)
            and all(s.source=='marks' and not s.entering and s.separation>.70
                    and (s.shadow>.10 or visible_shank(s)) and (s.sleeve_quality or 0.)>=.65 for s in samples)):
        return False
    if job.air_break_kind=='load' and getattr(job,'single_stroke',False):
        # All visual and load evidence must postdate revoking the old path.
        # Keep the measured grip and original bias throughout this window.
        stop=getattr(job,'air_stopped_ns',0)
        if (not stop or now-stop<150_000_000 or samples[0].stamp<=stop
                or not job.grip_ready() or job.crossed_rim or job.axial_latched
                or job.hold_for_contact or job.contact_sent or job.stroke_stage
                or getattr(job.tr.latest,'contact_occluded',False)
                or not all(s.separation>.73 and (s.visible_metal_px or 0.)>=28.
                           and (s.sleeve_quality or 0.)>=.70 for s in samples)):
            return False
        n=job.baseline[-1]
        if min(float((p-c)@n) for p in (tip,job.arm.commanded_tip())
               for c in (job.baseline[2],job.target.xyz))<=1.65:return False
    if getattr(job,'early_load',False):
        if not all(s.separation>=.76 and (s.visible_metal_px or 0)>=28 for s in samples):
            job.status("复核孔外位置","等待外露金属和孔沿重新可见，保持夹持",.78)
            return False
    n=job.baseline[-1]
    displacement=job.target.xyz-job.baseline[2]
    if (abs(displacement@n)>.8 or np.linalg.norm(displacement)>2.
        or float((tip-job.target.xyz)@n)<1.5):return False
    if not unloaded(job,now*1e-9):
        job.status("孔前卸载","保持夹持，轴向负载仍未消退",.8)
        return False
    job.log('outside_verified',cause=job.air_break_kind,
            gap_mm=float((tip-job.target.xyz)@n),contact_retries=job.contact_retries)
    job.air_stopped_ns=None
    job.air_break_kind=None
    job.cfg['_slow_entry']=True
    return True


def registered_grip(job,shot,jaw,slip,now):
    """A current rigid-sleeve measurement can recover a lost lip in free space."""
    fit=getattr(job,'hand_fit',None)
    if (slip.status!='unknown' or fit is None or fit.initial is None
        or not job.free_observation() or not job.near or job.frozen_slip is not None
        or job.target is None or job.occupied or job.effort is None or job.effort.error
        or not job.edge_mode or not job.seats.samples or not shot.seat
        or shot.seat.hidden or shot.seat.entering or shot.seat.obstructed
        or shot.seat.separation<=.75 or shot.seat.stamp!=shot.wrist.ns
        or job.d.cam is not shot.cam or fit.cam is not shot.cam
        or abs(jaw['opening']-job.slip_tracker.opening)>.004):return slip
    current=fit.fit(now)
    if current is None or current.stamp!=shot.wrist.ns or current.confidence<.70:return slip
    ref=fit.initial
    if (abs(ref.blend-current.blend)>.07 or np.linalg.norm(ref.jaw-current.jaw)>3.
        or np.max(abs(current.sleeve-ref.sleeve))>1.8):return slip
    q=job.exposure_pose(current.stamp)
    if q is None:return slip
    p,r=tip_pose(q,job.cfg)
    if (p-job.target.xyz)@axes(job.target)[:,2]<3.2:return slip
    # No reset of the grip reference. Both ends must show the same displacement.
    delta=current.sleeve.reshape(2,2)-ref.sleeve.reshape(2,2)
    if np.linalg.norm(delta[0]-delta[1])>1.:return slip
    measured=_metric(current.sleeve.reshape(2,2)+ref.jaw)
    initial=_metric(ref.sleeve.reshape(2,2)+ref.jaw)
    if measured is None or initial is None:return slip
    diff=measured-initial
    if not np.isfinite(diff).all():return slip
    a,b=diff.mean(0)
    if abs(a)>.26 or abs(b)>.15 or abs(slip.rotation_deg)>.65:return slip
    return Slip('shift',float(a),float(b),current.confidence,slip.rotation_deg,
                float(jaw['opening']-job.slip_tracker.opening),current.stamp,'registered_sleeve')
