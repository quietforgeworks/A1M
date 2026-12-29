"""Resolve lower-edge motion caused by the socket shadow at a settled endpoint.

Only the two height measurements for the current height_conflict check can use
this estimate. The raw slip, engagement, stroke, relative-travel test and jaw
interlock continue to use the original observations. No command is issued.
"""
from dataclasses import dataclass, replace
import numpy as np

from .axial_capture import fresh_capture
from .geometry_usb import tip_pose
from .insertion_guard import _stationary
from .seat_proof import clear_travel, metal_trend, shoulder_contradiction
from .torque import sustained_load


@dataclass(frozen=True)
class _Terminal:
    original: object
    immersion_state: object
    seat_estimate: object

    def __getattr__(self, name):
        return getattr(self.original, name)


def _shift(tracker, slip, stamps):
    """Both sleeve ends are measured in tracker coordinates, in millimetres."""
    if (tracker is None or tracker.reference is None or len(tracker.window) != 3
            or tracker.allow_reference or tracker.prev is not slip
            or slip.status != 'stable' or slip.source != 'sleeve'
            or slip.stamp_ns != stamps[-1] or not 0 <= tracker.jaw_offset_px < .8):
        return None
    ts, xy, widths, angles, openings, confidence = zip(*tracker.window)
    if ts != stamps or min(np.diff(ts)) <= 0 or ts[-1] - ts[0] >= 200_000_000:
        return None
    start, w, angle, opening = tracker.reference
    diff = np.asarray(xy) - start
    if (diff.shape != (3, 2, 2) or not np.isfinite(diff).all()
            or not np.isfinite([widths, angles, openings, confidence]).all()
            or not np.isfinite([w, angle, opening, slip.axial_mm]).all()
            or min(confidence) < .90 or max(confidence) > 1.
            or np.max(abs(np.asarray(widths) - w)) > .6
            or np.max(abs(np.asarray(angles) - angle)) > .18
            or np.max(abs(np.asarray(openings) - opening)) > .003
            or np.max(abs(diff[:, :, 1])) > .07):
        return None
    upper, lower = diff[:, :, 0].T
    # Rigid axial slip moves both ends. Only an apparent contraction at
    # the obscured lower edge with a stationary upper edge qualifies.
    if (np.max(abs(upper)) > .05 or np.ptp(lower) > .06
            or np.min(upper - lower) < .10 or np.max(upper - lower) > .20):
        return None
    top, shoulder = np.median(upper), np.median(lower)
    if abs(.35 * top + .65 * shoulder - slip.axial_mm) > .001:
        return None
    # Same upper-line weight as SlipTracker's adjacent dark-seam case.
    movement = .86 * top + .14 * shoulder
    change = float(movement - slip.axial_mm)
    return change if 0. < change <= .105 else None


def _depth(base, current, tip):
    return min(float((rim - tip) @ base.normal) for rim in (base.rim, current.rim))


def terminal_view(job, tip, face, stamp, now):
    """Return the original job unless a new, stationary optical fit is complete."""
    if (not getattr(job, 'engaged', False) or getattr(job, 'stroke_stage', None) != 2
            or not getattr(job, 'after_stroke_ns', None) or not getattr(job, 'axial_latched', False)
            or not getattr(job, 'crossed_rim', False) or job.completion_sent or job.completion_held
            or getattr(job, 'coupled_shift', None) is not None or getattr(job, 'recovering', False)
            or not job.edge_mode or job.frozen_slip is None or job.effort is None
            or job.effort.error or not 0 <= now - stamp < 150_000_000
            or not fresh_capture(job, now) or not job.seats.confirmed(now)):
        return job
    a, b = job.immersion_state, job.seat_estimate
    goal = job.cfg['seat_depth_mm']
    if (a.phase != 'near_seat' or not a.supported or a.conflict or a.recovered_pair
            or a.tip_suspect or not a.shortened or b.phase != 'seated'
            or not b.shortened or not b.complete or a.stamp_ns != stamp or b.stamp_ns != stamp
            or not .85 <= a.confidence <= 1. or not .90 <= b.confidence <= 1.
            or a.depth_mm is None or b.depth_mm is None or a.optical_mm is None
            or not abs(goal - 5.5) < 1e-5 or job.cfg.get('_depth_recovery')
            or not goal - .45 <= min(a.depth_mm, b.depth_mm) < goal - .30
            or not abs(a.depth_mm - b.depth_mm) < .06
            or not abs(a.optical_mm - a.depth_mm) <= .10
            or not np.linalg.norm(job.slip_mm - job.frozen_slip) <= .16):
        return job
    shot = job.tr.latest
    if (not shot or not shot.live() or shot.cam is not job.d.cam or shot.wrist.ns != stamp
            or getattr(shot, 'contact_occluded', False) or shot.held is not None
            or not shot.face or shot.face.edge is None or shot.face.recenter_only
            or shot.face.measured_marks < 2 or not shot.sleeve
            or not shot.sleeve.shoulder_observed or shot.sleeve.bright_transition
            or not shot.sleeve.wall_rms_px < .35 or shot.sleeve.support < 18):
        return job
    generation = getattr(shot.wrist, 'generation', None)
    if (generation is None or any(getattr(track, '_camera', None) is not shot.cam
            or getattr(track, '_generation', None) != generation
            for track in (job.immersion, job.seat_track))):
        return job
    samples = tuple(job.seats.samples)
    if (len(samples) != 3 or samples[-1] is not shot.seat
            or samples[0].stamp <= job.after_stroke_ns or samples[-1].stamp != stamp
            or not all(s.source == 'marks' and s.seated and s.flush
                       and not s.obstructed and s.visible_metal_px is None
                       and .90 <= (s.sleeve_quality or 0.) <= 1.
                       and s.dark_run_px is not None and 0 < s.dark_run_px <= 9
                       for s in samples)):
        return job
    change = _shift(job.slip_tracker, job.grip_slip, tuple(s.stamp for s in samples))
    if change is None:
        return job
    summary = job.last_effort
    if (not summary or summary.get('status') != 'measured' or summary.get('samples', 0) < 12
            or not 0 <= summary.get('max_gap_ms', np.inf) <= 45
            or not abs(summary.get('tail_nm', np.inf)) < .12
            or not abs(summary.get('peak_nm', np.inf)) < .85 or sustained_load(summary)):
        return job
    bias = metal_trend(job.immersion, goal)
    if (bias is None or not abs(bias) <= .08 or not clear_travel(job, goal, bias)
            or shoulder_contradiction(job, goal, a)):
        return job
    onset = getattr(job.effort, 'onset', None)
    if onset is None:
        return job
    # Require same-stroke metal measurements in the independently retained
    # exposure history, even when the long shank fit is already excellent.
    visible = {s.stamp: s.visible_metal_px for s in job.seats.exposures
               if s.source == 'marks' and not s.hidden and not s.obstructed
               and s.visible_metal_px is not None
               and onset * 1e9 < s.stamp < job.after_stroke_ns}
    if len({ns for ns, _, length, _ in job.immersion.shaft
            if ns in visible and abs(visible[ns] - length) < .4}) < 3:
        return job
    state = job.arm.read()
    from .removal import loaded
    if not _stationary(state) or not loaded(state['gripper']):
        return job
    q = job.exposure_pose(stamp)
    if q is None or not job.seat_track._motion or not job.seat_track._reference:
        return job
    raw, rot = tip_pose(q, job.cfg)
    current = job.seat_track._motion[-1]
    first, second = job.immersion._base, job.seat_track._reference[-1]
    if (current.stamp != stamp or first is None or not np.isfinite(tip).all()
            or not np.linalg.norm(current.tip - tip) <= .10
            or not np.linalg.norm(current.rim - face.xyz) <= .15
            or not np.linalg.norm(job.corrected_tip(raw, rot) - current.tip) <= .001
            or not abs(_depth(first, current, current.tip) - a.depth_mm) <= .001
            or not abs(_depth(second, current, current.tip) - b.depth_mm) <= .001):
        return job
    # Reproject the same measured pose on each original physical datum.
    # No commanded position, expected travel or target residual is added.
    estimated = current.tip + rot[:, 0] * change
    d1, d2 = (_depth(base, current, estimated) for base in (first, second))
    if (not 0. < d1 - a.depth_mm <= .105 or not 0. < d2 - b.depth_mm <= .105
            or not abs(a.optical_mm - d1) <= .10):
        return job
    job.log('terminal_sleeve_measurement', stamp=stamp, upper_weight=.86,
            axial_mm=job.grip_slip.axial_mm, estimate_mm=job.grip_slip.axial_mm + change,
            original_mm=[a.depth_mm, b.depth_mm], measured_mm=[d1, d2], shaft_bias_mm=bias)
    return _Terminal(job, replace(a, depth_mm=d1, remaining_mm=max(0., goal-d1)),
                     replace(b, depth_mm=d2))
