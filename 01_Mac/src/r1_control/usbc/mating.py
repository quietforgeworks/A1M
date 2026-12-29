"""Temporal links between the measured rim, tool model and stroke.

No access to the motor bus. Every camera-dependent update consumes a distinct
exposure paired with its measured pose. A missing lip never changes the tool
length after the approach has started.
"""
import math
import numpy as np
from .alignment import axes
from .face_fit import FaceFit
from .geometry_usb import edge_target,tip_pose
from .immersion import ImmersionTracker
from .plug_model import measure_lip
from .shell_model import registered,section_fit,view_sections

def fresh_lip(shot,cfg):
    value=measure_lip(shot,cfg)
    if value is None or not np.isfinite(value.center_xy_mm).all():return None
    return value

def final_target(job,target,stamp):
    datum=getattr(job,'face_datum',None)
    if target is None or datum is None or not job.cfg.get('_outline_datum'):return target
    if job.engaged or job.contact_sent:
        from .face_datum import apply_shift
        return apply_shift(target,getattr(job,'stroke_outline_shift',0.),
                           getattr(job,'stroke_outline_long',0.))
    return datum.final_target(target,stamp)

def reset(job):
    from .cartesian_guidance import controller
    job._projection_retry=False
    controller(job).reset_target()
    from .rim_choice import PortLock
    from .symmetry import Symmetry
    job.symmetry=Symmetry()
    job.symmetry_cue=None
    job.face_fit=FaceFit(job.cfg)
    job.port_lock=PortLock()
    from .face_datum import FaceDatum
    job.face_datum=FaceDatum()
    job.outline_reading=None
    from .modules.assembly import DEFAULT
    job.relative_servo=getattr(job, "modules", DEFAULT).servo()
    job.relative_reading=None
    job.last_relative_log_ns=0
    job.stroke_outline_shift=0.
    job.stroke_outline_long=0.
    job.crossing_view=None
    job.crossed_rim=False
    job.recenter_once=False
    job.preview_done=False
    job.prepare_tweak=False
    from .demonstrated_seat import SeatTrack
    job.immersion=ImmersionTracker()
    job.immersion_state=None
    job.seat_track=SeatTrack()
    job.seat_estimate=None
    job.axial_latched=False
    job.last_captured=0
    job.depth_mismatch_reported=False
    job._stationary_review=None
    job._lip_correction_recorded=False
    job.capture_count=0
    job.last_detailed=''
    job.shell=None
    job.last_section=job.last_dive=0
    job.last_phase=None
    job.cfg.pop('_plane_normal',None)
    job.cfg.pop('_rim_probe',None)
    if hasattr(job.tr,'section_preview'):job.tr.section_preview=None
    if hasattr(job.tr,'symmetry_preview'):job.tr.symmetry_preview=None
    if hasattr(job.tr,'world_sample'):
        job.tr.world_sample=None;job._world_key=None
        if hasattr(job.tr,'body_preview'):job.tr.body_preview=None
        job._shell_track=job._shell_basis=None

def observe(job,s,q,now,*,free):
    """Observe in flight as well as at rest; do not add a dwell."""
    if (job.occupied or job.finishing or s is None or q is None or not hasattr(job,'face_fit')
        or s.cam is not job.d.cam or not 0<=now-s.wrist.ns<250_000_000):return
    stamp=s.wrist.ns
    if job.immersion_state is not None and stamp<=job.immersion_state.stamp_ns:return
    cfg=job.cfg
    f=s.face;shape=s.wrist.image.shape
    if free and getattr(f,'terminal_only',False):return
    mark=None
    if f is not None and not getattr(f,'recenter_only',False):
        if f.edge is not None:mark=edge_target(q,[f],shape,cfg,raw=True)
        if free and getattr(f,'housing',None) is None and stamp>job.face_fit.stamp:
            base=mark
            if base is None and f.slot and getattr(f,'measured_marks',0)==4:
                from .geometry_usb import Target
                base=Target.observe(q,f,shape,cfg)
            if base is not None:
                job.face_fit.observe(s,q,base,now)
                if (mark is None and job.cfg.get('_outline_datum') and f.slot and not f.inferred
                    and getattr(f,'rim',None) is not None):
                    mark=base
    if mark is None and free:
        job.symmetry.clear();job.tr.symmetry_preview=None
        job.relative_reading=None
        return
    p,r=tip_pose(q,cfg)
    t=registered(mark,cfg)
    raw=p
    p=job.corrected_tip(p,r)
    from .world_model import update
    # "inferred" can refer to the unseen far corners. Use only the measured
    # near pair already reconstructed by edge_target at this exposure.
    fusion=getattr(job,'edge_estimator',None)
    if fusion is not None and t is not None and f is not None:
        good=(f.edge is not None and getattr(f,'measured_marks',0)>=2
              and getattr(f,'housing',None) is None and not getattr(f,'terminal_only',False)
              and not getattr(s,'contact_occluded',False) and not getattr(s.seat,'obstructed',False)
              and 0<=now-stamp<150_000_000 and 0<=s.wrist.age<.15)
        epoch=(id(s.cam),getattr(s.wrist,'generation',0),getattr(job.tr,'model_epoch',0),
               free,job.engaged,job.contact_sent,getattr(job,'separation_epoch',0),
               cfg.get('_paired_grip'),getattr(job,'grip_reseat_required',False))
        reading=fusion.sample(epoch,stamp,q,t,cfg,direct=good)
        if reading is not None:
            job.log("kalman_relative",source="near_pair",**reading,contact=not free)
    job.relative_reading=None
    if t is not None and cfg.get('_outline_datum') and hasattr(job,'face_datum'):
        gap=float((p-t.xyz)@axes(t)[:,2])
        if -cfg['seat_depth_mm']-1.<gap<30.:
            job.outline_reading=job.face_datum.observe(s,q,t,p,now,free=free,gap=gap,cfg=cfg)
            t=final_target(job,t,stamp)
            tracker=getattr(job,'relative_servo',None)
            if tracker is not None and cfg.get('_single_stroke'):
                current=tracker.observe(s,q,t,p,r,cfg,now,free=free,outline=job.outline_reading)
                job.relative_reading=current
                if current and stamp-job.last_relative_log_ns>=120_000_000:
                    job.log('relative_vision',**current.as_dict(),free=free)
                    job.last_relative_log_ns=stamp
    if t is not None and s.seat is not None and not s.seat.obstructed:
        job.crossing_view=(stamp,t)
    if t is not None:update(job,s,q,t,p,r,raw)
    on=bool(job.engaged or job.contact_sent or job.hold_for_contact or job.contact_start is not None)
    if free and (p-t.xyz)@axes(t)[:,2]>18.:return
    if free and getattr(f,'housing',None) is None and cfg.get('use_symmetry',True) and 2.4<(p-t.xyz)@axes(t)[:,2]<18. and job.grip_ready():
        job.tr.symmetry_preview=job.symmetry.observe(s,q,mark,cfg,now)
    else:
        job.tr.symmetry_preview=None
        job.symmetry.clear()
    state=job.immersion.update(s,q,t,cfg,now,tip=p,rotation=r,engaged=job.engaged,contact=on)
    job.immersion_state=state
    job.seat_estimate=job.seat_track.update(s,t,p,r,cfg,now,active=on)
    if on:
        from .axial_capture import update_capture
        update_capture(job,s,t,p,now)
    if on and (state.phase!=job.last_phase or stamp-job.last_dive>=120_000_000):
        job.log('immersion',**state.as_dict())
        job.last_dive=stamp;job.last_phase=state.phase
    if t is not None:
        profiles=view_sections(q,t,p,r,cfg,shape)
        if profiles is not None:
            # A visual overlay is a projection only. It must never be used
            # to refresh a previously measured marker or to prove insertion.
            job.tr.section_preview=(stamp,profiles,state.phase,
                                    'housing' if getattr(f,'housing',None) is not None else
                                    'rim' if hasattr(t,'registration_mm') else 'marks')

def optical_steering(job,a,b,gap,now):
    """One current image residual for the *next* open-space correction only."""
    sample=getattr(job,'relative_reading',None)
    if (sample is None or not job.single_stroke or not job.edge_mode or job.occupied
        or job.axis_eligible or job.prepare_tweak or not 2.4<gap<15. or not job.free_observation()
        or job.effort is None or job.effort.error or not job.grip_ready()
        or not job.seats.samples or job.seats.samples[-1].stamp!=sample.stamp_ns
        or job.seats.samples[-1].obstructed or job.seats.samples[-1].entering
        or job.seats.samples[-1].hidden or job.seats.samples[-1].seated):
        return a,b
    result=job.relative_servo.steer(a,b,sample.stamp_ns,now)
    if (a,b)!=result:
        job.log('relative_correction',stamp=sample.stamp_ns,source=sample.source,
                before_mm=(a,b),after_mm=result,gap_mm=gap)
    return result

def conflict(job,now):
    s=getattr(job,'immersion_state',None)
    return bool(s is not None and 0<=now-s.stamp_ns<250_000_000 and
                (s.conflict or s.phase=='lifted'))

def shape_permit(job,target,p,r,*,in_flight=False):
    if not hasattr(job,'face_fit'):return True
    if job.cfg.get('_rim_anchor') is not None and not hasattr(target,'registration_mm'):return False
    fit=section_fit(target,p,r,job.cfg,in_flight=in_flight)
    return bool(fit is not None and fit.model_ok)

def tracking_window(job):
    # Only an initially aligned, still externally verified, low-load stroke
    # may use a 0.10 mm hysteresis band. Never use it to START an approach.
    monitor=job.cfg.get('_lateral_monitor')
    samples=getattr(getattr(job,'seats',None),'samples',())
    return bool(getattr(job,'engaged',False) and getattr(job,'baseline',None) is not None
        and getattr(job.arm,'dispatched',False) and not getattr(job,'crossed_rim',False)
        and job.grip_ready() and not getattr(job,'hold_for_contact',False)
        and len(samples)==3 and all(not x.obstructed and abs(x.side)<.040 for x in samples)
        and monitor is not None and len(monitor.buffer)>=5 and
        max(abs(x[1]) for x in monitor.buffer[-5:])<.48)

def capture_geometry(job,face,tip,r,values):
    """An operator-selected trial envelope cannot create sensor evidence."""
    from .insertion_guard import entry_axes
    a,b,gap,turn,tilt=values
    if not hasattr(job,'face_fit'):return entry_axes(*values)
    moving=tracking_window(job)
    return bool(0.<gap<=6. and math.hypot(a,b)<=(.60 if moving else .50)+1.e-8
        and abs(turn)<=math.radians(1.1) and tilt<=math.radians(1.1)
        and shape_permit(job,face,tip,r,in_flight=moving))

def fit_motion(job,t,p,r,a,b,gap,tilt,turn,now):
    job.shell=None
    job.prepare_tweak=False
    if not (getattr(job,'face_fit',None) is not None and job.edge_mode and not job.occupied
        and not job.engaged and .0<gap<18. and tilt<.24 and abs(turn)<.24):return a,b
    fit=section_fit(t,p,r,job.cfg)
    job.shell=fit
    if fit is None:
        job.axis_eligible=False
        return a,b
    # An unsafe full shell cannot be made admissible by moving a centroid
    # in the image. The predicted opposing edges must agree as well.
    bound=min(.50,job.cfg['trial_entry_mm'])
    # Retain raw geometry and the visual residual independently. Neither
    # can authorize a large miss concealed by optical averaging.
    real=bool(job.grip_ready() and len(job.seats.samples)==3 and
              all(not s.obstructed and not s.hidden and not s.seated and not s.entering
                  for s in job.seats.samples))
    legacy=job.axis_eligible
    job.axis_eligible=bool(fit.model_ok and gap<=6. and
            abs(turn)<=math.radians(1.1) and tilt<=math.radians(1.1) and
            (legacy or (real and math.hypot(a,b)<=bound and
                        math.hypot(*job.axis_entrance)<=bound)))
    if job.cfg.get('_rim_anchor') is not None and not hasattr(t,'registration_mm'):
        job.axis_eligible=False
    if not job.free_observation():return a,b
    da,db=job.axis_geometric
    if (getattr(job,'recenter_once',False) and real and math.hypot(da,db)>.18
        and (gap>2.4 or not job.axis_eligible)
        and gap<=6. and abs(turn)<=math.radians(1.1) and tilt<=math.radians(1.1)):
        # Replaying the very same rejected approach is not a correction.
        job.axis_eligible=False
        job.prepare_tweak=True
        return da,db
    if (not job.preview_done and job.axis_eligible and real and 3.65<gap<=6.
        and abs(db)>.10 and math.hypot(da,db)>=.18):
        from .seat_preview import future_side
        forecast=future_side(job,t,p,r,now)
        if forecast is not None:
            before,after=forecast
            if abs(before)>=.044 and abs(after)+.004<=abs(before):
                job.prepare_tweak=True
                job.axis_eligible=False
                job.log('seat_approach',expected_side=before,corrected_side=after,
                        radial_mm=math.hypot(da,db))
                return da,db
    # Balance the overhang at the two ends of the swept body. During a
    # large turn first correct the turn, then refine the small axial skew.
    if tilt<math.radians(1.5) and abs(turn)<math.radians(2.) and math.hypot(a,b)<.80:
        u=np.asarray(fit.balance_mm)-np.asarray(job.axis_geometric)
        a,b=np.array([a,b])+np.clip(u,-.065,.065)
    # Do not let a correlated sleeve cue cancel a contour discrepancy.
    if not fit.model_ok:
        x=np.array([a,b])
        for i,v in enumerate(fit.balance_mm):
            if abs(v)>.10 and (x[i]*v<=0 or abs(x[i])<abs(v)*.8):x[i]=v
        a,b=x
    return float(a),float(b)


def arm_approach(job,t,p,r,now):
    """Acquire a fallback while the rim is directly observed, before motion."""
    if not hasattr(job,'port_lock') or not job.axis_eligible or not job.grip_ready():return
    s=job.tr.latest
    if (not s or not s.live() or s.cam is not job.d.cam or not s.seat or not job.seats.samples
        or s.seat is not job.seats.samples[-1] or s.seat.source!='marks'
        or not 0<=now-s.wrist.ns<150_000_000):return
    q=job.exposure_pose(s.wrist.ns)
    if q is None or np.linalg.norm(tip_pose(q,job.cfg)[0]-p)>.20:return
    if job.port_lock.capture(s,q,t,job.cfg,now):
        job.log('housing_reference',stamp=s.wrist.ns,center=t.xyz,projected_width_px=s.seat.span)
    job.crossing_view=(s.wrist.ns,t)
    job.crossed_rim=False
    job.axial_latched=False;job.capture_count=0;job.last_captured=0

def near_crossing(job,q_current,now):
    """Do not lose the actual tip between the 1.5 mm checkpoint and the rim.
    This is a veto during an existing stroke, never a new motion request.
    """
    if (not job.engaged or job.stroke_stage or getattr(job,'crossed_rim',False)
        or job.baseline is None or not hasattr(job,'port_lock')
        or job.cfg.get('_rim_plane_fix') is not None
        or not getattr(job.arm,'dispatched',False)):return
    from .insertion_guard import Blocked,EntryRecheck,OutsideOffset,NearRimOffset
    origin,_,rim,angle,n=job.baseline
    p,r=tip_pose(q_current,job.cfg)
    p=job.corrected_tip(p,r)
    g=float(n@(p-rim))
    if g>1.75:return
    live=job.crossing_view
    seen=live is not None and 0<=now-live[0]<160_000_000
    bridged=not seen and between_exposures(job,now,live,p,r)
    seen=seen or bridged
    current=live[1] if seen else None
    problem=None
    offset_only=False
    if not seen:
        problem='临近孔口，端面与外壳均无新观测'
    else:
        shift=current.xyz-rim
        motion=p-origin-shift
        error=p-current.xyz
        relative=float(np.linalg.norm(motion-n*(n@motion)))
        radial=float(np.linalg.norm(error-n*(n@error)))
        if (abs(float(shift@n))>.75 or np.linalg.norm(shift-n*(n@shift))>.85
            or axes(current)[:,2]@n<math.cos(math.radians(1.1))):
            problem='入口在下探时移动'
        # The displacement between two aligned points is not their current
        # error. Preserve the swept body and actual radial checks.
        elif not shape_permit(job,current,p,r,in_flight=tracking_window(job)):
            problem=f'孔前相对偏移 {radial:.2f} mm'
            offset_only=radial<=.85
        elif not job.grip_ready():
            problem='临近孔口，夹持相对位置发生变化'
        if problem:
            job.log('crossing_offset',gap=g,relative_mm=relative,radial_mm=radial,reason=problem)
    if problem:
        # No lateral or additional downward movement is issued here.
        if g>.75:
            job.recenter_once=True
            from .rim_choice import current_shot
            shot=current_shot(job,job.tr.latest)
            seat=getattr(shot,'seat',None)
            if (offset_only and g>1.2 and not bridged and job.grip_ready()
                and seat is not None and seat.stamp==live[0] and not seat.hidden
                and not seat.obstructed and not seat.entering and not seat.seated
                and seat.separation>.73 and (seat.visible_metal_px or 0.)>=24.):
                raise OutsideOffset(problem)
            raise EntryRecheck(problem+'，沿轴保持并复测')
        if (job.single_stroke and offset_only and 0.<g<=.75 and not bridged
            and not job.axial_latched and job.grip_ready()):
            raise NearRimOffset(problem)
        raise Blocked(problem+'，复测是否接触')
    if not bridged and g<=-.20 and float((p-current.xyz)@n)<=-.12:
        job.crossed_rim=True
        job.log('crossed_rim',gap=g,stamp=live[0],radial_mm=radial)

def verified_outline_progress(job,now):
    """A new contour cannot establish release without independent evidence."""
    s=getattr(job,'immersion_state',None)
    lock=getattr(job,'port_lock',None)
    return bool(s and lock and lock.choice and s.stamp_ns==lock.choice.stamp
        and 0<=now-s.stamp_ns<150_000_000 and not s.conflict and s.shortened and s.supported
        and s.depth_mm is not None and s.optical_mm is not None and abs(s.depth_mm-s.optical_mm)<.55
        and s.phase in ('immersed','near_seat') and job.baseline is not None
        and getattr(job,'crossed_rim',False) and job.grip_ready())

def between_exposures(job,now,latest,p,r):
    """Bridge a brief inter-frame interval during a verified axial path.

    No new observation, target, entry permission, crossing event, stroke or
    release can originate here. Evidence must already exist at the last real
    exposure and the independent motor monitor must still be running.
    """
    if (not latest or not job.engaged or job.baseline is None or job.stroke_stage
        or not job.arm.dispatched or job.contact_sent or job.hold_for_contact
        or getattr(job,'recheck_before_rim',False) or getattr(job,'recovering',False)
        or job.effort is None or job.effort.error or not job.grip_ready()):return False
    stamp,face=latest
    dt=(now-stamp)*1.e-9
    if not .129<=dt<.205:return False
    shot=job.tr.latest
    if (not shot or shot.cam is not job.d.cam or shot.wrist.ns!=stamp or not shot.live()
        or getattr(shot,'contact_occluded',False) or not shot.face
        or getattr(shot.face,'recenter_only',False)
        or getattr(shot.face,'measured_marks',0)<2 or getattr(shot.face,'edge',None) is None
        or getattr(shot.face,'housing',None) is not None):return False
    from .seating import recent_three
    rows=tuple(job.seats.samples)
    if (not recent_three(rows,now,age_ns=205_000_000,span_ns=215_000_000)
        or rows[-1] is not shot.seat or rows[-1].stamp!=stamp
        or any(s.source!='marks' or s.hidden or s.obstructed or s.seated
               or (s.sleeve_quality or 0.)<.72 or abs(s.side)>.048 for s in rows)
        or np.ptp([s.side for s in rows])>.014 or np.ptp([s.span for s in rows])>2.6
        or np.ptp([s.separation for s in rows])>.046):return False
    m=job.cfg.get('_lateral_monitor')
    if (m is None or len(m.buffer)<7 or not 0<=now*1.e-9-m.last<.045
        or max(abs(x[1]) for x in m.buffer[-7:])>=.46):return False
    q=job.exposure_pose(stamp)
    if q is None:return False
    v,rotation=tip_pose(q,job.cfg)
    v=job.corrected_tip(v,rotation)
    _,_,rim,_,n=job.baseline
    movement=p-v
    travel=-float(movement@n)
    return bool(np.isfinite([movement,face.xyz]).all()
        and np.linalg.norm(face.xyz-rim)<.50
        and -.04<=travel<=min(.96,job.cfg.get('insert_cap_mm_s',6.)*dt+.06)
        and np.linalg.norm(movement+n*travel)<.085
        and np.max(abs(rotation-r))<.004 and shape_permit(job,face,p,r))

