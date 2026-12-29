"""Roll a final extraction window past an intermittent missing metal detection.

This observer cannot move the arm or replace the caller's release conditions.
Every accepted row is a real, time-matched reading through the original
load, sleeve, held-lip and face detectors. A failed refresh returns the
original, still incomplete window or propagates a safety fault.
"""
from collections import deque

import numpy as np

from .insertion_guard import _stationary


def _separated(job, row):
    from .removal import separation
    d = separation(job.start, row, job.n)
    slip = row.slip
    return bool(
        np.isfinite([*d.values(), row.span, slip.lateral_mm, slip.rotation_deg]).all()
        and slip.status in ('stable', 'shift') and slip.stamp_ns == row.stamp
        and abs(slip.lateral_mm) <= .35 and abs(slip.rotation_deg) <= 1.1
        and abs(d['slip_mm']) <= .8 and d['transverse_mm'] <= .85
        and 0. < d['travel'] <= 15.2 and abs(d['face_rise']) <= .8
        and d['face_move_mm'] <= 2.5 and d['span_drop'] > 1.
        and d['relative_mm'] >= 6. and row.gap >= 4.
    )


def _stable(rows):
    a, b, c = rows
    return bool(
        a.stamp < b.stamp < c.stamp and c.stamp - a.stamp < 350_000_000
        and np.max(np.ptp([x.face for x in rows], axis=0)) < .85
        and np.ptp([x.span for x in rows]) < 2.5
        and np.ptp([x.slip.axial_mm for x in rows]) <= .15
        and np.ptp([x.slip.lateral_mm for x in rows]) <= .12
    )


def _clear_view(shot, cam):
    if (shot is None or shot.cam is not cam or not shot.live()
            or getattr(shot, 'contact_occluded', False)):
        return False
    seat = shot.seat
    return bool(seat is not None and seat.stamp == shot.wrist.ns
                and not seat.obstructed and not seat.hidden and not seat.seated
                and not seat.entering and seat.separation > .61)


def _holding(job):
    from .removal import PullFault, loaded, time
    job.arm.poll()
    state = job.arm.read()
    if (job.effort.error or not loaded(state['gripper']) or not _stationary(state)
            or job.monitor is None):
        raise PullFault('拔出复核时夹持或静止状态改变，保持当前位置')
    # Keep the pre-pull bias and all original fault trips, including stuck
    # and off-axis. The quiet-tail limit matches the loaded dropout path.
    job.monitor.check(time.monotonic())
    tail = [x[1] for x in job.monitor.buffer[-6:]]
    if len(tail) < 6 or not np.all(np.abs(tail) < .48):
        raise PullFault('拔出复核时负载尚未解除，保持当前位置')


def _observations(job, samples, period, count):
    from .removal import time
    if (job.clear or not _stable(samples)
            or not all(_separated(job, row) for row in samples)
            or not 0 <= time.monotonic_ns() - samples[-1].stamp < 250_000_000):
        return
    cam = job.d.cam
    last = job.tr.latest
    if not _clear_view(last, cam) or last.wrist.ns < samples[-1].stamp:
        return
    generation = getattr(last.wrist, 'generation', 0)
    started = time.monotonic()
    deadline = started + period
    rows = deque(samples, maxlen=3)
    for _ in range(count):
        _holding(job)
        if time.monotonic() >= deadline:
            break
        shot = job.next_pull_frame(rows[-1].stamp, deadline)
        now = time.monotonic_ns()
        if (time.monotonic() >= deadline or job.d.cam is not cam
                or not _clear_view(shot, cam)
                or getattr(shot.wrist, 'generation', 0) != generation
                or not rows[-1].stamp < shot.wrist.ns <= now
                or now - shot.wrist.ns >= 250_000_000):
            break
        row = job.reading(shot, wait=True)
        if (row is None or row.stamp != shot.wrist.ns or not _separated(job, row)
                or np.linalg.norm(row.tool - samples[-1].tool) > .75):
            break
        rows.append(row)
        if not _stable(rows):
            break
        _holding(job)
        if (time.monotonic() >= deadline or job.d.cam is not cam or not shot.live()
                or not 0 <= time.monotonic_ns() - row.stamp < 250_000_000):
            break
        yield tuple(rows), shot, time.monotonic() - started


def refresh_exposure(job, samples):
    """At a stationary pull endpoint, seek three consecutive clear frames."""
    if len(samples) != 3 or sum(bool(s.metal) for s in samples) not in (1, 2):
        return samples
    for rows, _, elapsed in _observations(job, samples, .50, 12):
        if all(s.metal for s in rows):
            job.log('pull_optical_refresh', stamps=[s.stamp for s in rows],
                    elapsed_s=elapsed)
            return rows
    return samples


def refresh_grip(job, samples, values, last):
    """Recover one missed tip estimate *after* the normal separation proof.

    Never drop a disagreeing measurement. The one good reading must belong
    to the last exposure, so the next two frames still form a 2-of-3 test.
    """
    if len(values) != 1:
        return values
    from .removal import grip_sample, time
    current = job.tr.latest
    if (job.clear or len(samples) != 3 or not _stable(samples)
            or not all(r.metal and _separated(job, r) for r in samples)
            or not _clear_view(current, job.d.cam) or current.wrist.ns != last
            or current.held is None or samples[-1].stamp >= last
            or not 0 <= time.monotonic_ns() - last < 250_000_000):
        return values
    estimate = grip_sample(current.held[1], current.wrist.image.shape, job.cfg)
    if (estimate is None or not np.array_equal(estimate, values[0])
            or not np.isfinite(estimate).all()):
        return values
    _holding(job)
    anchor = job.reading(current, wait=True)
    if (anchor is None or anchor.stamp != last or not anchor.metal
            or np.linalg.norm(anchor.tool - samples[-1].tool) > .75):
        return values
    seed = (*samples[-2:], anchor)
    for rows, shot, elapsed in _observations(job, seed, .25, 2):
        if not rows[-1].metal or shot.held is None:
            continue
        value = grip_sample(shot.held[1], shot.wrist.image.shape, job.cfg)
        if (value is None or not np.isfinite(value).all()
                or np.max(np.abs(value - estimate)) > .9):
            return values
        job.log('pull_grip_refresh', stamps=[last, shot.wrist.ns], elapsed_s=elapsed)
        return [values[0], value]
    return values


def wait_reference(job, goal):
    """Do not chase a passive lateral servo residual with a diagonal lift.

    Only for the unloaded, verified free flight after the separation proof.
    Preserve the current commanded axis and absolute terminal height. The
    full normal-motion and clearance checks still apply to the entire path.
    """
    from .removal import loaded, PullFault
    if not getattr(job, 'clear', False) or not hasattr(job.arm,'commanded_tip'):
        return goal
    p = np.asarray(job.pose()[1], float)
    c = np.asarray(job.arm.commanded_tip(), float)
    n = np.asarray(job.n, float)
    if not np.isfinite([p,c,n,goal]).all() or abs(np.linalg.norm(n)-1.)>1.e-6:
        raise PullFault('高位参考缺少有效反馈，保持当前位置')
    step = goal - p
    drift = c - p
    lateral = drift - n*(n@drift)
    if np.linalg.norm(lateral) <= .40:
        return goal
    state=job.arm.read()
    shot=job.tr.latest
    if (not _stationary(state) or not loaded(state['gripper']) or job.effort.error
            or not shot or not shot.live() or shot.cam is not job.d.cam
            or getattr(shot,'contact_occluded',False) or measured_tip(shot,job.d.cam) is None
            or not 0.<=shot.wrist.age<.23 or job.exposure_pose(shot.wrist.ns) is None
            or n[2]<.96 or (p-job.start.face)@n <= 3.
            or np.linalg.norm(lateral)>.85 or abs(drift@n)>.85
            or np.linalg.norm(step-n*(n@step))>.15 or step@n<=0.):
        return goal
    slip=job.slips.update(shot,state['gripper'])
    if slip.status not in ('stable','shift') or slip.stamp_ns!=shot.wrist.ns:
        return goal
    job.log('wait_reference',cross_mm=float(np.linalg.norm(lateral)),axial_mm=float(drift@n))
    return c+n*((goal-c)@n)


def measured_tip(shot, cam):
    """Fresh optical measurement for the pull only, never for insertion or release.

    A darker slot directly behind the metal can mask part of a side wall.
    Require two independently detected near marks, a real sleeve shoulder,
    both shank walls and three transverse intensity steps at the same end.
    No prior, nominal pixel offset or FK prediction may supply the endpoint.
    """
    if shot is None or shot.cam is not cam or not shot.live() or getattr(shot,'contact_occluded',False):
        return None
    if shot.held is not None:
        return shot.held[1]
    if not _clear_view(shot,cam) or not 0.<=shot.wrist.age<.23:
        return None
    f, s, a = shot.face, shot.sleeve, shot.seat
    image=shot.wrist.image
    if (f is None or getattr(f,'recenter_only',True) or getattr(f,'measured_marks',0)<2
            or getattr(f,'edge',None) is None or a.source!='marks' or a.flush
            or not .82<a.separation<1.03 or not 119.<a.span<204. or abs(a.side)>.08
            or a.visible_metal_px is None or not 27.<=a.visible_metal_px<=41.
            or s is None or not s.shoulder_observed or s.bright_transition
            or not .80<=s.confidence<=1. or not 30.<s.width_px<47.
            or s.support<12 or not 0.<=s.wall_rms_px<.65
            or not isinstance(image,np.ndarray) or image.shape!=(1080,1920,3)
            or image.dtype!=np.uint8):
        return None
    from .overlap import exposed_end
    import cv2 as cv
    if not np.isfinite([a.center,a.shoulder,s.image_tilt_deg,a.side,a.shadow]).all():
        return None
    edge=np.asarray(f.edge,float)
    if (edge.shape!=(2,2) or not np.isfinite(edge).all()
            or abs(np.linalg.norm(edge[1]-edge[0])-a.span)>.6
            or not np.isfinite(s.shoulder).all() or np.shape(s.shoulder)!=(2,)
            or np.linalg.norm(np.array([a.center,a.shoulder])-s.shoulder)>2.5):
        return None
    slope=float(np.tan(np.deg2rad(s.image_tilt_deg)))
    yy=np.arange(-4,56,dtype=np.float32)
    u=(a.center+yy*slope)[:,None]+np.arange(-20,21,dtype=np.float32)
    v=np.broadcast_to(yy[:,None]+a.shoulder,u.shape)
    if u.min()<1 or u.max()>=1919 or v.min()<1 or v.max()>=1079:return None
    crop=cv.remap(image,u,v,cv.INTER_LINEAR)
    strip=cv.GaussianBlur(cv.cvtColor(crop,cv.COLOR_BGR2GRAY),(5,5),1.1).astype(float)
    end=exposed_end(strip,4,a.span,s,a.separation)
    if end is None or abs(end-a.visible_metal_px)>2.:return None
    patch=strip[4:]
    rows=np.arange(5,round(end)-5)
    dx=np.gradient(patch[rows],axis=1)
    l=10+np.argmin(dx[:,10:17],axis=1)
    r=24+np.argmax(dx[:,24:31],axis=1)
    k=np.arange(len(rows))
    good=((dx[k,l]<-2.)&(dx[k,r]>2.)&(r-l>=10)&(r-l<=22)&(abs(l+r-40)<=5))
    if (good.sum()<max(12,.75*len(rows)) or not good[:4].any()
        or not good[-4:].any() or np.count_nonzero(good[:7])<5):return None
    x=float(np.median(.5*(l[:7]+r[:7])[good[:7]])-20.)
    if abs(x)>1.5:return None
    profiles=np.stack([patch[:,i-1:i+2].mean(1) for i in (16,20,24)])
    dv=-np.gradient(profiles,axis=1)
    peaks=22+dv[:,22:42].argmax(axis=1)
    i=np.arange(3)
    if (np.ptp(peaks)>2. or np.max(abs(peaks-end))>2. or np.min(dv[i,peaks])<2.1
        or np.min(profiles[i,peaks-6]-profiles[i,peaks+6])<14.):return None
    y=float(np.median(peaks))-.48
    return np.array([a.center+slope*y+x,a.shoulder+y])


def confirm_shadow(job, samples):
    """Reject any discontinuity in an alternative pull-only tip window."""
    from .removal import PullFault, time
    latest=job.tr.latest
    if (len(samples)!=3 or not _stable(samples) or not _clear_view(latest,job.d.cam)
            or latest.wrist.ns<samples[-1].stamp
            or not 0<=time.monotonic_ns()-samples[-1].stamp<250_000_000
            or not all(x.metal and _separated(job,x) and x.lip_uv is not None
                       and x.generation==getattr(latest.wrist,'generation',0) for x in samples)):
        raise PullFault('金属末端复核不稳定，保持当前位置')
    positions=np.asarray([x.lip_uv for x in samples],float)
    if (positions.shape!=(3,2) or not np.isfinite(positions).all()
            or np.max(np.ptp(positions,axis=0))>2.5):
        raise PullFault('金属末端位置不一致，保持当前位置')
    _holding(job)
    job.log('pull_shadow_verified',stamps=[x.stamp for x in samples])
