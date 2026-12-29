"""Read-only reconstruction for a known, separately calibrated guide grip.

This is a display observation, never a target, a seat proof, or a permission.
All offsets and the grip identity come from the caller. This module accepts
neither a success flag nor an event number, and keeps no temporal state.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np

from .alignment import axes
from .geometry_usb import project, tip_pose
from .grasp_reference import landmarks, predict
from .plug_axis import plug_rotation
from .seating import expected_pair


@dataclass(frozen=True)
class GuideCalibration:
    """Effective centre shift in the signed marker axes, valid for one grip.

    sleeve_px = shoulder Y minus finger Y, sleeve top Y minus finger Y,
    sleeve width. opening is the measured fraction of jaw travel.
    """
    offset_mm: tuple[float, float]
    sleeve_px: tuple[float, float, float]
    opening: float


@dataclass(frozen=True)
class GuideEstimate:
    stamp_ns: int
    lateral_mm: tuple[float, float]
    depth_mm: float
    weight: float

    @property
    def local_mm(self):
        """Long, short and signed gap, in the original marker basis."""
        return (*self.lateral_mm, -self.depth_mm)


def _finite(values, shape):
    try:
        a = np.asarray(values, dtype=float)
    except (ValueError, TypeError, OverflowError):
        return False
    return a.shape == shape and bool(np.isfinite(a).all())


def _current_pair(s, q, target):
    f = getattr(s, 'face', None)
    if (f is None or target is None or getattr(f, 'measured_marks', 0) < 2
            or getattr(f, 'housing', None) is not None or getattr(f, 'plugged', False)
            or getattr(f, 'recenter_only', False) or getattr(target, 'recenter_only', False)
            or getattr(target, 'registration_mm', None) is not None
            or not _finite(getattr(f, 'edge', None), (2, 2))
            or not _finite(getattr(target, 'points', None), (5, 3))
            or not _finite(getattr(target, 'xyz', None), (3,))):
        return False
    edge = np.asarray(f.edge, float)
    span = float(np.linalg.norm(edge[1] - edge[0]))
    if not 115. < span < 230. or not abs(span - s.seat.span) <= 1.:
        return False
    # A filtered world anchor or a registered (shifted) rim is not the raw pair.
    corners = np.asarray(target.points[:4], float)
    if not np.linalg.norm(corners.mean(0) - target.xyz) <= .01:
        return False
    predicted = project(q, corners, s.wrist.image.shape)
    if predicted is None or not np.isfinite(predicted).all():
        return False
    low = predicted[:2] if predicted[:2, 1].sum() > predicted[2:, 1].sum() else predicted[2:]
    delta = low[np.argsort(low[:, 0])] - edge[np.argsort(edge[:, 0])]
    return bool(np.max(np.linalg.norm(delta, axis=1)) <= .5)


def estimate(s, q, cfg, raw_target, calibration, opening):
    """Estimate the shaft midpoint relative to the calibrated marker centre.

    q is the measured seven-axis pose in degrees at this wrist exposure.
    Positive depth is inward. weight is an optical blend, not a probability.
    Return None if the current evidence does not support this guide model.
    """
    frame = getattr(s, 'wrist', None)
    seat = getattr(s, 'seat', None)
    sleeve = getattr(s, 'sleeve', None)
    stamp = getattr(frame, 'ns', 0)
    if (not isinstance(calibration, GuideCalibration) or not _finite(q, (7,))
            or not _finite(calibration.offset_mm, (2,)) or not _finite(calibration.sleeve_px, (3,))
            or not _finite([opening, calibration.opening], (2,))
            or not 0. <= opening < .375 or not 0. <= calibration.opening < .375
            or abs(opening - calibration.opening) > .005
            or not isinstance(stamp, (int, np.integer)) or stamp <= 0
            or not 0. <= getattr(frame, 'age', 1.) < .23
            or getattr(frame, 'wrist_pts', False) is not True
            or getattr(getattr(frame, 'image', None), 'shape', None) != (1080, 1920, 3)
            or getattr(s, 'occupied', False) or getattr(s, 'contact_occluded', False)
            or getattr(s, 'held', None) is not None or sleeve is None or seat is None
            or seat.stamp != stamp or seat.obstructed or seat.source != 'marks'
            or seat.visible_metal_px is not None or seat.dark_run_px is None
            or not 0 <= seat.dark_run_px <= 16 or not .70 <= (seat.sleeve_quality or 0.) <= 1.
            or not 0. <= seat.shadow < .10 or not .8 < (seat.tail_recovery or 0.) <= 1.5):
        return None
    if not _current_pair(s, q, raw_target):
        return None
    pts = landmarks(sleeve)
    if pts is None or not _finite(pts, (9,)):
        return None
    # Never identify the grip by an absolute row in the camera image.
    if np.any(abs(pts[[3, 5, 6]] - calibration.sleeve_px) > [4., 5., 3.]):
        return None
    hand = predict(pts, int(stamp))
    if hand is None or not _finite(hand.xyz, (3,)):
        return None
    if not _finite([cfg.get(k) for k in ('tip_mm', 'tip_side_mm', 'tip_cross_mm', 'seat_depth_mm')], (4,)):
        return None
    goal = float(cfg['seat_depth_mm'])
    if not 0. < goal <= 6.5 or np.linalg.norm(calibration.offset_mm) > 1.2:
        return None
    local_cfg = dict(cfg, tip_mm=hand.xyz[0], tip_side_mm=hand.xyz[1],
                     tip_cross_mm=hand.xyz[2], _plug_tilt_deg=float(sleeve.tilt_deg),
                     _depth_axis_verified=False)
    # The calibrated relative offset is applied once, never reused as a second rim shift.
    local_cfg.pop('_rim_tool_yz_mm', None)
    B = axes(raw_target)
    if not np.isfinite(B).all() or B[2, 2] < .95:
        return None
    raw = B.T @ (tip_pose(q, cfg)[0] - raw_target.xyz)
    p, R = tip_pose(q, local_cfg)
    error = B.T @ (p - raw_target.xyz)
    direction = B.T @ plug_rotation(R, local_cfg)[:, 0]
    if (not np.isfinite([raw, error, direction]).all() or direction[2] >= -.98
            or not -9. < error[2] < -.75 or not -10. < raw[2] < 0.
            or np.linalg.norm(error[:2]) > 3.):
        return None
    outside = expected_pair(local_cfg, 0., sleeve.shoulder)
    inside = expected_pair(local_cfg, goal, sleeve.shoulder)
    if outside is None or inside is None or not inside[1] - outside[1] > 2.:
        return None
    depth = goal * (seat.span - outside[1]) / (inside[1] - outside[1])
    if not math.isfinite(depth) or not 0. < depth < 9.:
        return None
    # Compare the centre of the engaged segment, halfway from lip to rim.
    midpoint = error[:2] - .5 * error[2] * direction[:2] / direction[2]
    corrected = np.r_[midpoint - calibration.offset_mm, -depth]
    weight = float(np.clip((-error[2] - .75) / 3.5, 0., 1.)
                   * np.clip((.10 - seat.shadow) / .05, 0., 1.)
                   * np.clip((seat.tail_recovery - .80) / .12, 0., 1.))
    if not 0. < weight <= 1.:
        return None
    result = raw + weight * (corrected - raw)
    return GuideEstimate(int(stamp), tuple(map(float, result[:2])), float(-result[2]), weight)
