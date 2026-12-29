"""Read-only candidate for one initial free-air view with only two near marks.

Two points cannot determine rotation about their own edge. The tool axis is
only a second hypothesis to assess sensitivity, never an inferred face normal.
The caller owns the single first-alignment opportunity and all motion guards.
"""
import math
import numpy as np

from .geometry_usb import edge_target, tip_pose
from .insertion_guard import _stationary, entry_frames, retreat_visible
from .removal import loaded


def _exposed(job, now):
    shot = job.tr.latest
    if (not shot or not shot.live() or shot.cam is not job.d.cam
            or getattr(shot, 'contact_occluded', False)
            or shot.held is None or not shot.face or not shot.sleeve):
        return None
    f = shot.face
    if (f.measured_marks != 2 or f.edge is None or f.recenter_only
            or getattr(f, 'housing', None) is not None or getattr(f, 'plugged', False)
            or not shot.sleeve.shoulder_observed or shot.sleeve.bright_transition
            or not shot.sleeve.confidence >= .80):
        return None
    rows = tuple(job.seats.samples)
    if (not entry_frames(rows, now) or not retreat_visible(rows, now)
            or rows[-1] is not shot.seat or rows[-1].stamp != shot.wrist.ns
            or not 0 <= now - shot.wrist.ns < 150_000_000
            or not all(s.source == 'marks' and not s.entering and not s.flush
                       and s.visible_metal_px is not None and 24. <= s.visible_metal_px <= 44.
                       and (s.sleeve_quality or 0.) >= .80 for s in rows)
            or not np.ptp([s.visible_metal_px for s in rows]) <= 2.5):
        return None
    slip = getattr(job, 'grip_slip', None)
    if (not slip or slip.status != 'stable' or slip.stamp_ns != shot.wrist.ns
            or not job.grip_ready() or not abs(slip.rotation_deg) < .65
            or not abs(slip.opening_delta) <= .006):
        return None
    return shot


def candidate(job, target, p, r, errors, now):
    """Return a point 15 mm up the current tool axis, or None. No actuation."""
    if (getattr(job, 'occupied', True) or not getattr(job, 'edge_mode', False)
            or getattr(job,'effort',None) is None or job.effort.error
            or not job.free_observation() or job.stroke_stage or job.after_stroke_ns is not None
            or getattr(job, 'recovering', False) or getattr(job, 'recheck_before_rim', False)
            or getattr(job, 'completion_sent', False) or getattr(job, 'crossed_rim', False)
            or getattr(job, 'axial_latched', False)
            or target is None or getattr(target, 'recenter_only', False) or target.slot
            or '_plane_normal' in job.cfg or job.cfg.get('_rim_anchor') is not None
            or getattr(getattr(job, 'face_fit', None), 'plane', None) is not None):
        return None
    along, across, gap, turn, tilt = errors
    if (not 2.4 < gap < 8. or not math.hypot(along, across) < 1.2
            or not abs(turn) < math.radians(3.)
            or not math.radians(1.1) < tilt < math.radians(5.)):
        return None
    p = np.asarray(p, dtype=float)
    r = np.asarray(r, dtype=float)
    if (p.shape != (3,) or r.shape != (3, 3) or not np.isfinite(p).all()
            or not np.isfinite(r).all() or not np.isfinite(target.xyz).all()
            or np.linalg.norm(r.T @ r - np.eye(3)) > 1.e-5
            or np.linalg.det(r) < .99999 or -r[2, 0] < math.cos(math.radians(5.))):
        return None
    shot = _exposed(job, now)
    if shot is None:
        return None
    q = job.exposure_pose(shot.wrist.ns)
    if q is None or np.shape(q) != (7,) or not np.isfinite(q).all():
        return None
    observed, rotation = tip_pose(q, job.cfg)
    if (not np.linalg.norm(observed - p) <= .15
            or not np.linalg.norm(rotation - r) <= .005):
        return None
    # The existing positive height-bias veto is 0.45 mm. A small change
    # of assumed normal with less effect does not justify another view.
    up = -r[:, 0]
    hypothesis = edge_target(q, [shot.face], shot.wrist.image.shape,
                             dict(job.cfg, _plane_normal=up), raw=True)
    if (hypothesis is None or not np.isfinite(hypothesis.xyz).all()
            or not abs(float(target.xyz[2] - hypothesis.xyz[2])) > .45
            or not 2.4 < float((p - hypothesis.xyz) @ up) < 8.
            or not 2.4 < float(p[2] - target.xyz[2]) < 8.):
        return None
    state = job.arm.read()
    if (not _stationary(state) or not loaded(state['gripper'])
            or not np.linalg.norm(job.arm.commanded_tip() - p) <= .20
            or job.tr.latest is not shot or not shot.live() or job.effort.error):
        return None
    return p + up * 15.
