"""Calibrated longitudinal edge directions and near-bar registration in mm."""

from collections import deque
from dataclasses import dataclass

import numpy as np
import wrist

from .wrist_lens import rays


@dataclass(frozen=True)
class Rails:
    stamp: int
    local: np.ndarray
    vanishing: np.ndarray
    widths: tuple
    near_sign: int
    plane_distance: float
    support: tuple


def line(points, weights):
    """Robust weighted orthogonal fit in normalized, undistorted image space."""
    if len(points) < 7:
        return None
    active = weights.copy()
    for _ in range(3):
        mean = active @ points / active.sum()
        diff = points - mean
        _, vectors = np.linalg.eigh((diff.T * active) @ diff)
        normal = vectors[:, 0]
        errors = np.abs(diff @ normal)
        active = weights * np.minimum(1.0, 0.0015 / np.maximum(errors, 1.0e-9))
    keep = errors < 0.003
    if keep.sum() < max(7, 0.65 * len(points)) or np.ptp(diff[keep] @ vectors[:, 1]) < 0.065:
        return None
    return np.r_[normal, -mean @ normal], int(keep.sum())


def measure(edges, pair, groups, C, K, B, stamp, pitch=19.5):
    """Use a real current marker chord to fix scale and reject false perspective."""
    if (
        edges is None
        or np.shape(pair) != (2, 2)
        or not 17.0 <= pitch <= 22.0
        or not np.isfinite(B).all()
        or not np.isfinite(C).all()
        or not np.isfinite(edges.weight).all()
        or min(edges.side_counts[2:]) < 7
        or max(edges.side_counts[:2]) < 7
    ):
        return None
    active = (groups < 4) & (edges.weight > 0)
    pixels = np.vstack((pair, edges.pixels[active]))
    uv = rays(pixels, K, wrist.D)
    if uv is None:
        return None
    view = C[:3, :3].T @ B
    chord = np.column_stack((uv[:2], np.ones(2)))
    # In homogeneous coordinates even parallel image lines have a valid
    # direction at infinity. Never divide a vanishing point by its z.
    sides = groups[active]
    weights = edges.weight[active]
    fits = []
    for k in (2, 3):
        fit = line(uv[2:][sides == k], weights[sides == k])
        if fit is None:
            return None
        fits.append(fit)
    left, right = (f[0] for f in fits)
    long = np.cross(left, right)
    size = np.linalg.norm(long)
    if size < 0.05:
        return None
    long /= size
    if long @ view[:, 0] < 0:
        long = -long
    if long @ view[:, 0] < 0.996:
        return None
    # Choose the physical near bar from the measured lower-row direction,
    # including the case of a front-facing plate (vanishing z close to zero).
    direction_y = long[1] - chord[:, 1].mean() * long[2]
    if abs(direction_y) < 0.20:
        return None
    sign = 1 if direction_y > 0 else -1
    near = 0 if sign == -1 else 1
    bar = line(uv[2:][sides == near], weights[sides == near])
    if bar is None:
        return None
    eq, count = bar
    chord_line = np.cross(chord[0], chord[1])
    chord_norm = np.linalg.norm(chord_line[:2])
    if chord_norm < 0.06:
        return None
    chord_line /= chord_norm
    short = np.cross(chord_line, long)
    if np.linalg.norm(short) < 0.15:
        # For a shallow view the two transverse lines directly constrain
        # the second vanishing direction. A single line cannot do this.
        short = np.cross(chord_line, eq)
        if np.linalg.norm(short) < 0.012:
            return None
        short -= (short @ long) * long
    if np.linalg.norm(short) < 0.01:
        return None
    short /= np.linalg.norm(short)
    if short @ view[:, 1] < 0:
        short = -short
    normal = np.cross(long, short)
    if normal @ view[:, 2] < 0.996:
        return None
    den = chord @ normal
    if np.any(den >= -0.2):
        return None
    scaled = chord / -den[:, None]
    distance = pitch / np.linalg.norm(scaled[1] - scaled[0])
    if not 35.0 < distance < 235.0:
        return None
    mid = scaled.mean(0) * distance
    if abs(eq @ short) > 0.06 or abs(eq @ long) < 0.25:
        return None
    longitudinal = -float(eq @ mid) / float(eq @ long)
    if not 1.0 < sign * longitudinal < 6.0:
        return None
    # Evaluate both extended rails at common rectified stations. Their
    # observed widths must change with perspective and remain consistent
    # with the marker pitch at both stations.
    lines = np.stack((left, right))
    denom = lines @ short
    if min(abs(denom)) < 0.25:
        return None
    center = mid - sign * 16.5 * long
    lateral = -(lines @ center) / denom
    width = lateral[1] - lateral[0]
    if not 23.0 < width < 29.0 or not lateral[0] < 0 < lateral[1]:
        return None
    # Check that both measured rails actually span the upper and lower
    # halves. Extrapolation across a tiny cluster cannot establish taper.
    profile = np.column_stack((uv[2:], np.ones(len(sides))))
    depths = -(profile @ normal)
    if np.min(depths) <= 0.2:
        return None
    samples = (profile @ long) * distance / depths - center @ long
    for k in (2, 3):
        on_side = samples[sides == k]
        if np.count_nonzero(on_side < -2.0) < 2 or np.count_nonzero(on_side > 2.0) < 2:
            return None
    stations = center + np.array([-10.0, 10.0])[:, None] * long
    ends = stations[:, None, :] + lateral[None, :, None] * short
    if np.min(ends[:, :, 2]) <= 1.0:
        return None
    projected = ends[:, :, :2] / ends[:, :, 2:]
    widths = np.linalg.norm((projected[:, 1] - projected[:, 0]) * K.diagonal()[:2], axis=1)
    if np.min(widths) < 55.0 or np.max(widths) / np.min(widths) > 1.6:
        return None
    return Rails(
        stamp,
        np.array([longitudinal, lateral.mean()]),
        long,
        tuple(widths),
        sign,
        distance,
        (fits[0][1], fits[1][1], count),
    )


class RailTrack:
    """Compare independent exposures against a single, non-chaining reference."""

    def __init__(self):
        self.rows = deque(maxlen=3)
        self.baseline = None
        self.stamp = 0
        self.delta = None

    def update(self, observation, anchor):
        self.delta = None
        if observation is None or anchor is None:
            self.rows.clear()
            return
        if self.baseline is None or anchor != self.baseline[0]:
            self.rows.clear()
            self.baseline = (anchor, observation)
        base = self.baseline[1]
        if (
            observation.stamp <= self.stamp
            or base.near_sign != observation.near_sign
            or observation.stamp - base.stamp > 950_000_000
        ):
            self.rows.clear()
            return
        if observation.stamp - self.stamp > 140_000_000:
            self.rows.clear()
        self.stamp = observation.stamp
        self.rows.append(observation.local - base.local)
        if len(self.rows) == 3:
            current = np.array(self.rows)
            value = np.median(current, axis=0)
            valid = (
                (np.ptp(current, axis=0) <= 0.16)
                & (abs(value) <= 0.62)
                & np.all(current * value > 0.0, axis=0)
            )
            if valid.any():
                self.delta = np.where(valid, value, 0.0)
