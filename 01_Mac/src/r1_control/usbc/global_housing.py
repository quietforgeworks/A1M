"""Local registration of the rounded A2244 top and upper casing.

A visible aperture initializes the target. A matching perimeter can then
carry an observation-camera hint across short occlusions. A contour never
creates a new target or updates the aperture measurement timestamp.
"""

from dataclasses import dataclass
from functools import lru_cache

import cv2 as cv
import numpy as np

# Nominal exterior, millimetres. The 4.3 mm fillet is a rendering prior,
# not a measured manufacturing tolerance. Side depth is projected in 3D.
_LONG, _SHORT, _HEIGHT, _RADIUS = 42.25, 27.10, 41.25, 4.3
_TOP_M = 0.074
_ROI = 26


def _rounded():
    # Equal representation per quadrant, including the two straight flanks.
    a, b = _LONG / 2, _SHORT / 2
    t = np.linspace(0.0, np.pi / 2, 5, endpoint=False)
    n = np.stack((np.cos(t), np.sin(t)), axis=1)
    curve = np.array([a - _RADIUS, b - _RADIUS]) + _RADIUS * n
    q = np.vstack(
        (
            np.c_[np.full(3, a), np.linspace(0, b - _RADIUS, 3, endpoint=False)],
            curve,
            np.c_[np.linspace(a - _RADIUS, 0, 6, endpoint=False), np.full(6, b)],
        )
    )
    normal = np.vstack((np.tile([1.0, 0.0], (3, 1)), n, np.tile([0.0, 1.0], (6, 1))))

    def mirror(p):
        return np.vstack((p, p[::-1] * [-1.0, 1.0], -p, p[::-1] * [1.0, -1.0]))

    return mirror(q), mirror(normal)


_FACE, _NORMAL = _rounded()
_N = len(_FACE)
_MARKS = np.array([[-16.5, -9.75], [-16.5, 9.75], [16.5, -9.25], [16.5, 9.25]])
_DOT = np.zeros((5, 5), np.uint8)
_DOT[2, [0, 4]] = 1
_DOT[[0, 4], 2] = 1
_DOT_PEAK = np.ones((3, 3), np.uint8)
_ANGLES = np.arange(18) * np.pi / 18.0
_ROT = np.stack(
    [np.cos(_ANGLES), np.sin(_ANGLES), -np.sin(_ANGLES), np.cos(_ANGLES)], axis=1
).reshape(-1, 2, 2)


# Ray and projection are deliberately from the installed global camera
# model. The wrist camera's radial coefficients belong to a different lens.
@lru_cache(maxsize=1)
def _projection():
    from transfer import CAM

    return CAM.P.copy(), np.linalg.inv(CAM.H(_TOP_M))


def _project_bank(xy):
    projection, inv = _projection()
    uv = np.array([xy[0], xy[1], 1.0], dtype=float)
    p = inv @ uv
    xyz = np.array([p[0] / p[2], p[1] / p[2], _TOP_M, 1.0])
    origin = projection @ xyz
    # Exact plane homography for both rounded perimeter and its normals.
    B = _ROT @ (projection[:, :2].T * 0.001)
    local = _FACE @ B
    top = local + origin
    edge = top[:, :, :2] / top[:, :, 2:] - xy
    # Project tangents, then rotate by 90 degrees in the image plane.
    tangent = (_NORMAL[:, ::-1] * [1.0, -1.0]) @ B
    normal = (tangent[:, :, :2] - (xy + edge) * tangent[:, :, 2:])[:, :, ::-1] * [1.0, -1.0]
    normal *= np.sign((normal * edge).sum(2, keepdims=True))
    normal /= np.maximum(1.0e-9, np.linalg.norm(normal, axis=2, keepdims=True))
    # Two silhouette generators are tangent to the upper casing. Retain only
    # the top 65% of the extruded side; its table support is outside the ROI.
    drop = projection[:, 2] * (-0.001 * _HEIGHT)
    down = (origin + drop)[:2] / (origin + drop)[2] - xy
    side = down[::-1] * [1.0, -1.0]
    side /= np.linalg.norm(side)
    u = edge @ side
    corners = np.stack([u.argmin(1), u.argmax(1)], axis=1)
    vertices = top[np.arange(len(top))[:, None], corners]
    walls = vertices[:, :, None, :] + np.linspace(0.08, 0.65, 7)[:, None] * drop
    walls = walls[:, :, :, :2] / walls[:, :, :, 2:] - xy
    walls = walls.reshape(len(top), -1, 2)
    wall_normal = np.broadcast_to(np.repeat([-side, side], 7, axis=0), walls.shape)
    dots = _MARKS @ B + origin
    marks = dots[:, :, :2] / dots[:, :, 2:] - xy
    return (
        np.concatenate((edge, walls), axis=1).astype(np.float32),
        np.concatenate((normal, wall_normal), axis=1).astype(np.float32),
        marks,
    )


def _dots(gray, xy, offsets):
    # A second location must carry the same separated marks. The paired
    # spacings differ by <1 pixel here, so use a small neighbourhood.
    x, y = np.rint(xy).astype(int)
    tile = gray[y - 18 : y + 19, x - 18 : x + 19]
    if tile.shape != (37, 37):
        return np.zeros(4, dtype=bool)
    # A genuine mark is darker on both axes. A blackhat alone can
    # confuse a dark edge at the corner of an unrelated rectangular box.
    response = cv.subtract(cv.erode(tile, _DOT), tile)
    peaks = cv.dilate(response, _DOT_PEAK)
    px, py = np.rint(offsets).astype(int).T
    if np.max(np.abs(offsets)) > 16.0:
        return np.zeros(4, dtype=bool)
    return peaks[18 + py, 18 + px] >= max(8.0, 0.048 * float(tile.mean()))


def _occlusion_or_texture(gray, x, y):
    """Reject a blank unmarked plane when no occluder edge is visible.

    This test only vetoes, and never proposes a location. Opposite samples
    around the centre suppress uniform regions and single straight steps.
    """
    chip = gray[y - 5 : y + 6, x - 6 : x + 7]
    smooth = cv.GaussianBlur(chip, (3, 3), 0.65).astype(np.int16)
    middle = smooth[4:7, 5:8]
    cutoff = max(7.0, 0.045 * float(smooth.mean()))
    for a, b in ((smooth[4:7, 1:4], smooth[4:7, 9:12]), (smooth[1:4, 5:8], smooth[7:10, 5:8])):
        outside = (middle > np.maximum(a, b) + cutoff) | (middle < np.minimum(a, b) - cutoff)
        if np.count_nonzero(outside) >= 3:
            return True
    return False


def _patch(im, xy, half):
    if im is None or im.shape != (480, 640, 3) or im.dtype != np.uint8:
        return None
    x, y = np.rint(xy).astype(int)
    if not 0 <= x < 640 or not 0 <= y < 480:
        return None
    tile = im[max(0, y - half) : y + half + 1, max(0, x - half) : x + half + 1]
    if tile.shape[:2] != (2 * half + 1, 2 * half + 1):
        tile = cv.copyMakeBorder(
            tile,
            max(0, half - y),
            max(0, y + half - 479),
            max(0, half - x),
            max(0, x + half - 639),
            cv.BORDER_REPLICATE,
        )
    gray = cv.cvtColor(tile, cv.COLOR_BGR2GRAY)
    g = cv.GaussianBlur(gray, (3, 3), 0.58)
    gx = cv.Sobel(g, cv.CV_32F, 1, 0, scale=0.25)
    gy = cv.Sobel(g, cv.CV_32F, 0, 1, scale=0.25)
    strength = cv.magnitude(gx, gy)
    denom = np.maximum(max(10.0, min(19.0, 0.103 * float(gray.mean()))), strength)
    return gray, cv.merge((gx / denom, gy / denom)), np.array([x, y], float)


@dataclass(frozen=True)
class Hull:
    xy: np.ndarray
    outline: np.ndarray
    score: float
    velocity: np.ndarray
    stamp_ns: int
    sigma_px: float


class HousingTrack:
    """A fixed profile with independent visible-contour updates."""

    def __init__(self):
        self.reference = None
        self.last = None
        self.proposal = None
        self.wide_stamp = None

    def observe(self, im, xy, axis, stamp):
        xy = np.asarray(xy, dtype=float)
        self.reference = None
        self.last = None
        self.proposal = None
        self.wide_stamp = None
        patch = _patch(im, xy, _ROI)
        if patch is None:
            return None
        gray, field, center = patch
        points, normal, markers = _project_bank(xy)
        sample = points + (xy - center + _ROI).astype(np.float32)
        grad = cv.remap(field, sample, None, cv.INTER_LINEAR)
        # Reject edges with an obscured or dark interior. A bright region
        # without gradients, or one straight boundary, cannot supply a hull.
        inside = cv.remap(gray, sample - normal * 1.55, None, cv.INTER_LINEAR)
        projected = np.einsum("ijk,ijk->ij", grad, normal)
        usable = (inside >= 48) & (np.abs(projected) >= 0.35)
        weights = np.abs(projected) * usable
        groups = weights[:, :_N].reshape(len(weights), 4, -1).mean(2)
        score = (
            0.7 * weights[:, :_N].mean(1) + 0.16 * groups.min(1) + 0.14 * weights[:, _N:].mean(1)
        )
        if axis is not None:
            long_axis = points[:, 0]
            direction = long_axis / np.linalg.norm(long_axis, axis=1, keepdims=True)
            score += 0.052 * np.square(direction @ axis)
        k = int(np.argmax(score))
        if score[k] < 0.30 or np.count_nonzero(groups[k] > 0.22) < 3:
            return None
        rel = points[k]
        outline = xy + rel[:_N]
        if np.any(outline < [1.0, 1.0]) or np.any(outline > [638.0, 478.0]):
            return None
        pos = np.rint(rel).astype(np.intp) + _ROI
        active = usable[k] & np.all((pos >= 0) & (pos <= _ROI * 2), axis=1)
        if active.sum() < 23:
            return None
        # Matched filter on bounded gradient directions, not pixel brightness.
        # Only the last directly observed template is ever used for matching.
        vectors = grad[k] * weights[k, :, None]
        kernel = np.zeros_like(field)
        np.add.at(kernel, (pos[active, 1], pos[active, 0]), vectors[active])
        norm = np.linalg.norm(kernel, axis=2).sum()
        if norm < 12.0:
            return None
        kernel /= norm
        quality = min(1.0, float(score[k]) / 0.65)
        self.interior = inside[k].astype(float)
        self.markers = markers[k]
        self.marks = _dots(gray, [_ROI, _ROI], self.markers)
        self.reference = (kernel, rel, normal[k], projected[k], active, stamp)
        self.last = Hull(xy.copy(), outline, quality, np.zeros(2), stamp, 1.6)
        return self.last

    def follow(self, im, prior, stamp, *, local_only=False):
        if self.reference is None or self.last is None:
            return None
        start = self.reference[-1]
        dt = (stamp - self.last.stamp_ns) * 1.0e-9
        age = (stamp - start) * 1.0e-9
        if not 0.0 < dt <= 0.52 or age > 1.1:
            return None
        first = self.last.stamp_ns == start
        expected = prior if first else self.last.xy + self.last.velocity * min(dt, 0.09)
        if dt <= 0.20:
            hit = self._match(im, expected, min(17, int(5.0 + 190.0 * dt)), stamp)
            if hit is not None:
                self.proposal = None
                self.last = hit
                return hit
        # A currently visible candidate only needs a local consistency
        # check. It cannot use or create a wide relocation proposal here.
        if local_only:
            return None
        # Larger displacement is only a search proposal. Confirm it using a
        # new exposure before returning a contour. The real aperture stamp is
        # unchanged, including when the visual origin has moved.
        if self.proposal is not None:
            candidate, self.proposal = self.proposal, None
            gap = (stamp - candidate.stamp_ns) * 1.0e-9
            if 0.008 <= gap <= 0.15:
                hit = self._match(
                    im, candidate.xy, min(17, int(4.0 + 185.0 * gap)), stamp, broad=True
                )
                if hit is not None:
                    self.last = hit
                    return hit
        if (
            dt < 0.06
            or age > 0.90
            or (self.wide_stamp is not None and stamp - self.wide_stamp < 140_000_000)
        ):
            return None
        if np.count_nonzero(self.marks) < 2:
            return None
        self.wide_stamp = stamp
        center = np.clip(expected, [98.0, 276.0], [541.0, 381.0])
        candidate = self._match(im, center, 70, stamp, broad=True)
        if candidate is not None and np.linalg.norm(candidate.xy - self.last.xy) <= 74.0:
            self.proposal = candidate
        return None

    def _match(self, im, expected, radius, stamp, *, broad=False):
        kernel, rel, normal, signed, active, start = self.reference
        dt = (stamp - self.last.stamp_ns) * 1.0e-9
        age = (stamp - start) * 1.0e-9
        patch = _patch(im, expected, _ROI + radius)
        if patch is None:
            return None
        gray, field, center = patch
        response = cv.matchTemplate(field, kernel, cv.TM_CCORR)
        _, peak, _, (x, y) = cv.minMaxLoc(response)
        if peak < (0.78 if broad else 0.60):
            return None
        yy, xx = np.ogrid[: 2 * radius + 1, : 2 * radius + 1]
        runner = float(response[(xx - x) ** 2 + (yy - y) ** 2 > 16].max())
        if peak - runner < (0.20 if broad else 0.14):
            return None
        # Quadratic interpolation stays inside the accepted peak's pixel.
        offset = np.zeros(2)
        if 0 < x < 2 * radius and 0 < y < 2 * radius:
            left = np.array([response[y, x - 1], response[y - 1, x]])
            right = np.array([response[y, x + 1], response[y + 1, x]])
            offset = np.clip(
                0.5 * (right - left) / np.maximum(2 * peak - left - right, 0.001), -0.45, 0.45
            )
        pos = center + [x - radius, y - radius] + offset
        if not 16.0 <= pos[0] <= 624.0 or not 235.0 <= pos[1] <= 453.0:
            return None
        outline = pos + rel[:_N]
        if np.any(outline < [1.0, 1.0]) or np.any(outline > [638.0, 478.0]):
            return None
        if not broad and np.linalg.norm(pos - self.last.xy) > 3.4 + dt * 235.0:
            return None
        sample = (rel + [x + _ROI, y + _ROI] + offset).astype(np.float32)[None]
        grad = cv.remap(field, sample, None, cv.INTER_LINEAR)[0]
        inside = cv.remap(gray, sample - normal[None] * 1.55, None, cv.INTER_LINEAR)[0]
        agree = ((grad * normal).sum(1) * np.sign(signed) > 0.25) & active & (inside > 46)
        sectors = agree[:_N].reshape(4, -1).sum(1)
        if (
            agree.sum() < max(16, (0.77 if broad else 0.63) * active.sum())
            or np.count_nonzero(sectors >= 3) < 3
        ):
            return None
        # A flat rectangle can resemble the top. Verify the projected
        # side generators and the appearance of the shell after allowing
        # a common exposure change. No centre pixels are used here.
        if np.count_nonzero(agree[_N:]) < (5 if broad else 3):
            return None
        good = active & (inside > 45)
        gain = inside[good] / self.interior[good]
        shift = float(np.median(gain))
        if not 0.65 <= shift <= 1.32:
            return None
        if np.count_nonzero(np.abs(gain - shift) > 0.115) > 0.25 * len(gain):
            return None
        if broad and (not 0.79 <= shift <= 1.22 or np.count_nonzero(sectors >= 4) < 4):
            return None
        # If the reference resolved several distinct marks, a plain
        # rectangular substitute with no surviving mark is not the target.
        # Broad relocation always needs two matching marks. A local hint
        # tolerates one visible mark and uses a contour-only template when
        # no reliable constellation was visible in the reference.
        now = _dots(gray, [x + _ROI, y + _ROI], self.markers)
        if broad or np.count_nonzero(self.marks) >= 2:
            if np.count_nonzero(self.marks & now) < (2 if broad else 1):
                return None
        elif not now.any() and not _occlusion_or_texture(gray, x + _ROI, y + _ROI):
            return None
        measured_speed = (pos - self.last.xy) / dt
        velocity = 0.54 * measured_speed + 0.46 * self.last.velocity
        if broad or np.linalg.norm(velocity) < 7.0:
            velocity[:] = 0.0
        velocity *= min(1.0, 235.0 / max(np.linalg.norm(velocity), 1.0e-6))
        quality = min(0.76 if broad else 0.94, peak)
        sigma = (5.0 if broad else 2.0) + (1.0 - quality) * 3.0 + age * 4.0
        return Hull(pos, outline, quality, velocity, stamp, sigma)
