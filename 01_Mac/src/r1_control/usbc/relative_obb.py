"""Sub-pixel aperture OBB from a current, four-marker perspective view.

Image coordinates are native wrist pixels. The major direction is axial
(modulo pi). A dark blob alone cannot supply a box.
"""

from dataclasses import dataclass
import math

import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class ApertureBox:
    stamp_ns: int
    center: np.ndarray
    corners: np.ndarray
    axis_px: np.ndarray
    length_px: float
    width_px: float
    angle_deg: float
    rms_px: float
    support: int


# Rectify only the small central crop, at 8 pixels/mm.
_RECT = np.float32([[-78, -132], [78, -132], [-78, 132], [78, 132]]) + [52.0, 68.0]
_ZERO = np.array([52.0, 68.0])
_OFFSET = np.arange(-5.0, 5.1, 0.5)
_WALL = np.linspace(-17.0, 17.0, 19)
_END = np.linspace(-4.0, 4.0, 9)


def _opposite(gray, center, line, outward, positions, radius):
    """Measure both step edges with independently observed polarities."""
    base = center + positions[:, None] * line
    distances = radius + _OFFSET
    grid = (
        base[None, :, None, :]
        + np.array([-1.0, 1.0])[:, None, None, None] * distances[None, None, :, None] * outward
    )
    if np.min(grid) < 2 or np.any(grid > np.array(gray.shape[::-1]) - 3):
        return None
    profiles = (
        cv.remap(
            gray, grid.reshape(-1, len(distances), 2).astype(np.float32), None, cv.INTER_LINEAR
        )
        .reshape(2, len(positions), -1)
        .astype(float)
    )
    response = profiles[:, :, 4:] - profiles[:, :, :-4]
    k = response.argmax(axis=2)
    index = np.clip(k, 1, response.shape[-1] - 2)
    left, mid, right = (
        np.take_along_axis(response, (index + d)[..., None], axis=2)[..., 0] for d in (-1, 0, 1)
    )
    peak = np.clip(0.5 * (left - right) / np.minimum(left + right - 2 * mid, -1e-6), -0.5, 0.5)
    distance = distances[index + 2] + 0.5 * peak
    valid = ((k == index) & (mid >= 10.0) & (profiles[:, :, -1] - profiles[:, :, 0] >= 16.0)).all(
        axis=0
    )
    centers = 0.5 * (distance[1] - distance[0])
    widths = distance.sum(axis=0)
    if valid.sum() < len(positions) * 0.6:
        return None
    valid &= abs(widths - np.median(widths[valid])) <= 3.0
    if valid.sum() < len(positions) * 0.6 or np.ptp(positions[valid]) < np.ptp(positions) * 0.55:
        return None
    return positions[valid], centers[valid], float(np.median(widths[valid]))


def detect_obb(image, corners, stamp_ns):
    """Use the four real marks only for rectification, never as a slot centre."""
    points = np.asarray(corners, dtype=np.float32)
    if (
        points.shape != (4, 2)
        or not np.isfinite(points).all()
        or stamp_ns <= 0
        or not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or points.min() < 0
        or np.any(points >= image.shape[1::-1])
    ):
        return None
    hull = points[[0, 1, 3, 2]]
    if not cv.isContourConvex(hull) or cv.contourArea(hull) < 1800:
        return None
    H = cv.getPerspectiveTransform(points, _RECT.astype("float32"))
    chip = cv.warpPerspective(image, H, (105, 137), flags=cv.INTER_LINEAR)
    gray = cv.GaussianBlur(cv.cvtColor(chip, cv.COLOR_BGR2GRAY), (3, 3), 0.75)
    surround = np.median(np.r_[gray[:, 3:15], gray[:, -15:-3]])
    core = np.percentile(gray[40:97, 42:63], 5)
    if surround - core < 22:
        return None
    binary = (gray < surround - 0.46 * (surround - core)).astype("uint8")
    binary = cv.morphologyEx(
        binary, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
    )
    for contour in sorted(
        cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0],
        key=cv.contourArea,
        reverse=True,
    )[:4]:
        center, (w, h), theta = cv.minAreaRect(contour)
        length, width = max(w, h), min(w, h)
        center = np.asarray(center)
        if (
            not 48.0 < length < 80.0
            or not 13.0 < width < 30.0
            or np.linalg.norm(center - _ZERO) > 11.0
            or cv.contourArea(contour) < 0.50 * width * length
        ):
            continue
        angle = math.radians(theta + (90 if h > w else 0))
        axis = np.array([math.cos(angle), math.sin(angle)])
        if axis[1] < 0:
            axis = -axis
        if abs(axis[0]) > 0.32:
            continue
        across = np.array([axis[1], -axis[0]])
        walls = _opposite(gray, center, axis, across, _WALL, 0.5 * width)
        if walls is None:
            continue
        run, offset, width = walls
        slope, intercept = np.polyfit(run, offset, 1)
        rms = float(np.sqrt(np.mean((offset - intercept - run * slope) ** 2)))
        if not (14.0 <= width <= 27.0 and abs(slope) < 0.12 and rms <= 1.15):
            continue
        center = center + intercept * across
        axis = axis + slope * across
        axis /= np.linalg.norm(axis)
        across = np.array([axis[1], -axis[0]])
        ends = _opposite(gray, center, across, axis, _END, 0.5 * length)
        if ends is None:
            continue
        _, offsets, length = ends
        if not 51.0 < length < 77.0 or np.ptp(offsets) > 3.5:
            continue
        center = center + np.median(offsets) * axis
        raw = np.stack(
            [
                center,
                center - 0.5 * length * axis,
                center + 0.5 * length * axis,
                center - 0.5 * width * across,
                center + 0.5 * width * across,
            ]
        )
        box = center + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) @ np.stack(
            [0.5 * length * axis, 0.5 * width * across]
        )
        uv = cv.perspectiveTransform(np.vstack([raw, box])[None], np.linalg.inv(H))[0]
        if (
            not np.isfinite(uv).all()
            or uv.min() < 1
            or np.any(uv >= np.array(image.shape[1::-1]) - 1)
        ):
            continue
        vector = uv[2] - uv[1]
        lp = float(np.linalg.norm(vector))
        wp = float(np.linalg.norm(uv[4] - uv[3]))
        if not (12 <= lp <= 135 and 4 <= wp <= 60 and lp > wp * 1.35):
            continue
        return ApertureBox(
            int(stamp_ns),
            uv[0],
            uv[5:],
            vector / lp,
            lp,
            wp,
            math.degrees(math.atan2(vector[1], vector[0])) % 180,
            rms * wp / width,
            len(run) + len(offsets),
        )
    return None
