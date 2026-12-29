"""A geometric entry permit is not evidence of actual engagement.

After measured travel AND independent metal shortening, follow the one
already planned normal. This observer cannot add a new depth command or
override torque, motor, feedback, slip or release guards.
"""
from __future__ import annotations
import numpy as np


def _supported(job,shot,mark,tip,now):
    b=job.baseline
    if (b is None or not job.engaged or not job.crossed_rim or mark is None
        or job.recheck_before_rim or not job.grip_ready() or job.effort is None
        or job.effort.error or not shot.seat or shot.seat.obstructed
        or shot.seat.stamp!=shot.wrist.ns or not 0<=now-shot.wrist.ns<160_000_000):return False
    start,_,rim,_,n=b
    if not np.isfinite(tip).all():return False
    d=min(float((rim-tip)@n),float((mark.xyz-tip)@n))
    if d<.45 or d>job.cfg['seat_depth_mm']+.6 or float((start-tip)@n)<.8:return False
    imm=job.immersion_state;seen=job.seat_estimate
    if imm.phase=='lifted' or imm.conflict or seen.phase=='conflict':return False
    optical=bool(imm.supported and imm.shortened and
           imm.phase in ('entering','immersed','near_seat') and imm.confidence>=.57
           and imm.depth_mm is not None and abs(imm.depth_mm-d)<.65)
    collar=bool(seen.confidence>=.70 and seen.shortened
           and seen.phase in ('captured','seated') and seen.depth_mm is not None
           and abs(seen.depth_mm-d)<.65)
    return bool((optical or collar) and (shot.seat.entering or shot.seat.hidden or
            (shot.seat.visible_metal_px is not None and job.stroke_reference
            and (job.stroke_reference.get('metal_px') or 0.)-shot.seat.visible_metal_px>=3.)))


def update_capture(job,shot,mark,tip,now):
    stamp=shot.wrist.ns;current=job.seat_estimate
    if current.phase!=job.last_detailed:
        job.log('sleeve_progress',**current.as_dict())
        job.last_detailed=current.phase
    if not _supported(job,shot,mark,tip,now):
        job.capture_count=0
        return
    job.capture_count=job.capture_count+1 if 0<stamp-job.last_captured<=145_000_000 else 1
    job.last_captured=stamp
    if job.capture_count<2:return
    if not job.axial_latched:
        job.axial_latched=True
        job.log('capture_observed',stamp=stamp,depth=job.immersion_state.depth_mm,
                metal_drop=current.shortened,shoulder=current.phase)
        job.status('确认已入孔','锁定当前孔轴，连续完成剩余行程',.91)
    monitor=job.cfg.get('_lateral_monitor')
    if monitor is not None:
        monitor.capture_stamp=stamp*1.e-9
    if (monitor is not None and len(monitor.buffer)>=5 and 0<=now*1e-9-monitor.last<.045
        and max(abs(x[1]) for x in monitor.buffer[-5:])<.48):
        monitor.capture_ready=True


def fresh_capture(job,now):
    return bool(getattr(job,'axial_latched',False) and
        0<=now-getattr(job,'last_captured',0)<180_000_000 and
        job.seat_estimate is not None and job.seat_estimate.phase!='conflict' and
        job.immersion_state is not None and not job.immersion_state.conflict
        and job.immersion_state.phase!='lifted' and job.grip_ready())


def judge(job,base,p,r,now):
    """Retain the original post-stroke proof; with independently proven
    insertion do not re-run a free-space optical centering test."""
    from .insertion_guard import engagement
    from .torque import sustained_load
    from .seating import recent_three,insertion_progress
    summary=job.last_effort
    samples=tuple(job.seats.samples)
    decision,data=engagement(base,p,r,job.target,job.cfg,samples,job.stroke_reference,
                             summary,now,job.after_stroke_ns)
    if (getattr(job,'frozen_slip',None) is not None
            and abs(job.slip_mm[1]-job.frozen_slip[1])>=.18):
        return 'unknown',dict(data,reason='爪内线头相对滑动，保持轴向位置')
    if (decision!='unknown' or base is None or not fresh_capture(job,now)
        or job.after_stroke_ns is None or not recent_three(samples,now)
        or samples[0].stamp<=job.after_stroke_ns or any(s.obstructed for s in samples)
        or not summary or summary.get('status')!='measured' or summary.get('samples',0)<12
        or not 0<=summary.get('max_gap_ms',np.inf)<=45 or summary.get('peak_nm',np.inf)>=.48
        or abs(summary.get('tail_nm',np.inf))>=.30 or sustained_load(summary)):return decision,data
    travel,d,left=insertion_progress(base,p,job.target,job.cfg['seat_depth_mm'])
    if (travel>.65 and d>.45 and .65<left<job.cfg['seat_depth_mm']
        and abs((job.target.xyz-base[2])@base[-1])<.75
        and all(.395<s.separation<.82 for s in samples)):
        data.update(depth=d,travel=travel,remaining=left,reason='已实测啮合，沿原轴补足')
        return 'captured',data
    return decision,data

