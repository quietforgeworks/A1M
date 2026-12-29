"""Provisional in-hand optical range for an unregistered, exposed USB-C plug.

Use during the initial free-grip observation only after ordinary jaw
registration has failed. No motion, contact classification, or release
evidence is produced. A subsequent measured jaw registration takes priority.
Lengths and estimates use mm. Features use the original HJ 1920x1080 view.
"""
from __future__ import annotations

from collections import deque
import math
import cv2 as cv
import numpy as np

from .grip_pose import _calibration
from .plug_model import _centres


# Real views from the first three recordings. Each task supplied one median.
# Columns: optical row zero, local axial slope, local transverse-depth slope.
_ROWS = np.array([
    [488.9060604051642, .0845668130989771, .09108512668363977],
    [516.9209710144405, .08860905641157076, .09405866216746078],
    [384.36924309895505, .06916331138820292, .07594729116316543],
])
_ORIGIN = np.array([152.74845111380526, 3.489762216915844])
_KEYS = ('tip_mm', 'tip_side_mm', 'tip_cross_mm')
_FLAG = '_depth_recovery'


def discard_recovery(cfg, *, restore=False):
    """Forget a provisional range. Never undo a measured hand registration."""
    marker = cfg.pop(_FLAG, None)
    if marker is None:
        return False
    if restore and not cfg.get('_grasp_model'):
        # Retain any incremental slip accumulated since the original lookup.
        before, applied = np.asarray(marker['original']), np.asarray(marker['provisional'])
        values = np.asarray([cfg[k] for k in _KEYS]) + (before - applied)
        cfg.update(zip(_KEYS, values.tolist()))
    return True


def _dimensions(points, depth):
    # Project both sleeve ends and the lip to the same near surface, using
    # the original sleeve shear. The ratio is invariant to a common scale.
    K, D, A, _, shear, offset = _calibration()
    uv = points.copy()
    uv[:, 0] += shear * (uv[:, 1] - uv[2, 1])
    rays = cv.undistortPoints((uv + offset).reshape(3, 1, 2), K, D).reshape(3, 2)
    rays = np.c_[rays, np.ones(3)] @ A[:3, :3].T
    if np.min(abs(rays[:, 2])) < .08:
        return None
    delta = rays * ((depth - A[2, 3]) / rays[:, 2:])
    span, metal = np.linalg.norm(np.diff(delta, axis=0), axis=1)
    if not np.isfinite([span, metal]).all() or metal <= 1.:
        return None
    return float(span), float(span / metal)


def _range(points, width, cfg):
    """Estimate range and reproject the other two coordinates on the lip ray."""
    top, shoulder, lip = points
    if (not 480. <= shoulder[1] <= 536. or not 505. <= lip[1] <= 562.
            or not 90. < shoulder[1] - top[1] < 115.
            or not 22. < lip[1] - shoulder[1] < 40. or abs(lip[0] - shoulder[0]) > 5.
            or not 33. < width < 48.):
        return None
    base = float(cfg['tip_cross_mm'])
    teach = cfg.get('entrance_reference', {})
    if (abs(base - 3.08) > 1.e-6 or cfg.get('plug_width_mm') != 8.25
            or cfg.get('_depth_axis_verified')
            or not np.array_equal(teach.get('lip_px'), [928., 506.])
            or not np.array_equal(teach.get('center_mm'), [150.76, .29, 3.08])):
        return None
    a = _centres(lip, (1080, 1920, 3), cfg)
    b = _centres(lip, (1080, 1920, 3), dict(cfg, tip_cross_mm=base + 1.))
    if a is None or b is None:
        return None
    xy = a[0]
    slope = b[0] - xy
    if not np.isfinite([xy, slope]).all() or abs(slope[0]) < .5:
        return None
    observed = np.array([shoulder[1], lip[1], top[1]])
    cues = _ORIGIN + (observed - _ROWS[:, 0])[:, None] * _ROWS[:, 1:]
    depths = np.r_[cues[:, 1], base + (cues[:2, 0] - xy[0]) / slope[0]]
    z = float(np.median(depths))
    mad = float(np.median(abs(depths - z)))
    # Correlated cues. This tests agreement and does not claim a confidence
    # interval. Both the shoulder and the direct metal must support a change.
    lower = min(cues[0, 1], cues[1, 1], z - 1.4826 * mad)
    if (mad > .30 or abs(depths[0] - depths[1]) >= .55
            or lower <= base + .45 or z - base > 2.):
        return None
    prior = _dimensions(points, base + 8.25 / 2.)
    proposed = _dimensions(points, z + 8.25 / 2.)
    if prior is None or proposed is None:
        return None
    length, ratio = proposed
    # The apparent length at the recovered depth must fall within the
    # measured range. For an unfamiliar taper the old depth must also be
    # inconsistent with that range. Otherwise leave the ambiguity unresolved.
    familiar = 2.760957 <= ratio <= 3.044244 and 38.68534 <= width <= 42.574721
    if not 17.193082 <= length <= 18.580256 or (not familiar and prior[0] <= 18.580256):
        return None
    result = np.r_[xy + slope * (z - base), z]
    if (not np.isfinite(result).all() or not 149. < result[0] < 159.
            or abs(result[1]) > 3.9):
        return None
    return result, xy, dict(cues_mm=depths.tolist(), mad_mm=mad,
                            original_length_mm=prior[0], length_mm=length,
                            width_px=float(width), familiar=bool(familiar))


class DepthRecovery:
    """Three current, independent optical readings. No retained images."""

    def __init__(self):
        self.rows = deque(maxlen=3)
        self.key = None
        self.last = 0

    def observe(self, shot, lip, now_ns):
        frame = getattr(shot, 'wrist', None)
        stamp = getattr(frame, 'ns', 0)
        cam = getattr(shot, 'cam', None)
        key = (id(cam), getattr(frame, 'generation', 0))
        if key != self.key:
            self.rows.clear()
            self.last = 0
            self.key = key
        if not isinstance(stamp, (int, np.integer)) or stamp <= self.last:
            return
        if stamp - self.last > 145_000_000:
            self.rows.clear()
        self.last = int(stamp)
        sleeve = getattr(shot, 'sleeve', None)
        seat = getattr(shot, 'seat', None)
        if (cam is None or sleeve is None or lip is None or getattr(shot, 'held', None) is None
                or not 0 <= now_ns - stamp < 230_000_000
                or not 0 <= getattr(frame, 'age', 1.) < .23
                or getattr(getattr(frame, 'image', None), 'shape', ()) != (1080, 1920, 3)
                or getattr(shot, 'occupied', False) or getattr(shot, 'contact_occluded', False)
                or getattr(getattr(shot, 'face', None), 'plugged', False)
                or not sleeve.shoulder_observed or sleeve.bright_transition
                or not .65 <= sleeve.confidence <= 1. or not abs(sleeve.tilt_deg) <= 3.
                or (getattr(sleeve, 'jaw_left_px', None) is not None
                    and getattr(sleeve, 'jaw_right_px', None) is not None)
                or lip.stamp_ns != stamp or lip.source != 'metal_lip'
                or not .65 <= lip.confidence <= 1. or lip.support < 7
                or (seat is not None and (seat.stamp != stamp or seat.hidden
                    or seat.obstructed or seat.entering or seat.seated or seat.flush
                    or not seat.separation >= .98))):
            self.rows.clear()
            return
        points = (sleeve.top, sleeve.shoulder, lip.lip_px)
        if any(np.shape(p) != (2,) for p in points):
            self.rows.clear()
            return
        sample = np.r_[*points, sleeve.width_px, sleeve.tilt_deg]
        if not np.isfinite(sample).all():
            self.rows.clear()
            return
        self.rows.append((int(stamp), sample))

    def apply(self, cfg, hand_fit, slip, now_ns, log):
        """Apply once after ordinary registration fails, before setting grip_origin."""
        if (len(self.rows) != 3 or self.rows[-1][0] != self.last or _FLAG in cfg
                or cfg.get('_grasp_model') or hand_fit is None or hand_fit.initial is not None
                or hand_fit.last != self.last or hand_fit.fit(now_ns) is not None
                or (id(hand_fit.cam), hand_fit.generation) != self.key
                or not 0 <= now_ns - self.last < 160_000_000
                or not 0 <= now_ns - self.rows[0][0] < 290_000_000
                or slip is None or slip.status != 'stable' or slip.stamp_ns != self.last
                or slip.source != 'sleeve' or not .65 <= slip.confidence <= 1.
                or not abs(slip.rotation_deg) < .65 or not abs(slip.opening_delta) <= .008
                or not abs(slip.axial_mm) < .35 or not abs(slip.lateral_mm) < .18):
            return False
        bank = np.stack([x for _, x in self.rows])
        if np.any(np.ptp(bank, axis=0) > [1.8, 1.8, 1.8, 1.8, 1.5, 1.5, 1.5, .65]):
            return False
        data = np.median(bank, axis=0)
        old = np.array([cfg[k] for k in _KEYS], dtype=float)
        if not np.isfinite(old).all():
            return False
        result = _range(data[:6].reshape(3, 2), data[6], cfg)
        if result is None:
            return False
        tip, observed, details = result
        if np.linalg.norm(old[:2] - observed) >= .8 or np.any(abs(tip - old) > [2., .70, 2.]):
            return False
        marker = dict(original=old.tolist(), provisional=tip.tolist(), stamp_ns=self.last)
        cfg.update(zip(_KEYS, marker['provisional']))
        cfg[_FLAG] = marker
        log('provisional_depth', **marker, **details)
        return True
