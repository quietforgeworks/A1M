"""Read-only A2244 fiducial pitch evidence. Never authorizes movement or changes a fit.

The caller supplies a real, same-exposure four-dot group, ordered near left,
near right, far left, far right. An independent height is optional, but it
must come from a measurement outside this four-dot solve. A nominal workbench
height or the output of near_plane() must not serve as independent evidence.
"""
from dataclasses import dataclass
import numpy as np
import cv2 as cv
import wrist

from .geometry_usb import camera
from .wrist_lens import rays, normalized, radius, METRIC_RADIUS

PITCHES = ((19.5, 18.5), (18.5, 19.5), (19.5, 19.5), (19.5, 20.5))
_HALF = 33. / 2.
_FACE = 27.10 - 2. * .98
_BEZEL = .5 * (27.10 - _FACE)
_OBJECT = tuple(np.array([[-_HALF, -n/2., 0.], [-_HALF, n/2., 0.],
                          [_HALF, -f/2., 0.], [_HALF, f/2., 0.]]) for n, f in PITCHES)
_ZERO = np.zeros(3)
_T = np.linspace(.17, .83, 17)[:, None, None]
_CROSS = np.linspace(.50, .845, 65)
_ANGLE = np.arange(16) * (np.pi / 8.)
_UNIT = np.column_stack((np.cos(_ANGLE), np.sin(_ANGLE)))


@dataclass(frozen=True)
class PitchObservation:
    stamp: int
    near_mm: float
    far_mm: float
    rms_px: float
    height_mm: float
    edge_error_mm: float
    margin: float
    counts: tuple[int, int]
    height_error_mm: float | None
    center_mm: tuple[float, float, float]
    normal: tuple[float, float, float]


def _gray(image, uv):
    grid = np.asarray(uv, np.float32)
    if (np.min(grid) < 2 or np.max(grid[..., 0]) >= image.shape[1] - 2 or
            np.max(grid[..., 1]) >= image.shape[0] - 2):
        return None
    crop = cv.remap(image, grid, None, cv.INTER_LINEAR)
    return cv.cvtColor(crop, cv.COLOR_BGR2GRAY).astype(float)


def _mark_contrast(im, uv, spans):
    scale = np.repeat(spans, 2)[:, None, None]
    offsets = np.vstack((.012 * _UNIT[::4], .067 * _UNIT))
    samples = _gray(im, uv[:, None, :] + offsets * scale)
    if samples is None:
        return False
    # The supplied dot must surround the centre on all four sides. A
    # displaced ray through one flank of a real dark island is not a match.
    inside = np.max(samples[:, :4], axis=1)
    return bool(np.all(np.median(samples[:, 4:], axis=1) - inside >= 12.))


def _wall_rays(image, uv, K):
    # Extract a single independent set of observed seams before trying any
    # pitch. Do not run four prior-centred edge searches and score each on
    # its own preferred pixels.
    lines = (1. - _T) * uv[None, :2] + _T * uv[None, 2:]
    center = lines.mean(axis=1)
    span = lines[:, 1] - lines[:, 0]
    grid = center[:, None, :] + span[:, None, :] * _CROSS[None, :, None]
    both = np.concatenate((2. * center[:, None, :] - grid, grid))
    strip = _gray(image, both)
    if strip is None:
        return None
    g = cv.GaussianBlur(strip.astype(np.float32), (7, 1), 1.05)
    diff = g[:, 6:] - g[:, :-6]
    j = np.argmax(diff[:, 3:-3], axis=1) + 3
    i = np.arange(len(g))
    d = diff[i, j].astype(float)
    left = diff[i, j-1].astype(float)
    right = diff[i, j+1].astype(float)
    sub = np.clip(.5 * (left - right) / np.minimum(-.0001, left - 2.*d + right), -.5, .5)
    before, after = g[i, j-3], g[i, j+9]
    ok = ((d > 4.) & (before > 39.) & (after < 249.) & (after - before > 6.) &
          (j > 4) & (j < diff.shape[1] - 5))
    ok = ok.reshape(2, -1)
    if np.min(ok.sum(axis=1)) < 9 or np.count_nonzero(ok[0] & ok[1]) < 6:
        return None
    p = both[i, j+3] + sub[:, None] * (both[i, j+4] - both[i, j+3])
    if np.max(radius(normalized(p, K))) >= METRIC_RADIUS:
        return None
    a = rays(p, K, wrist.D)
    if a is None:
        return None
    return np.column_stack((a, np.ones(len(a)))), ok


def _fit(model, uv, C, K, support, height, sigma):
    ok, r, t = cv.solvePnP(model, uv, K, wrist.D, flags=cv.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    rot = cv.Rodrigues(r)[0]
    translation = t.ravel()
    if not np.isfinite(translation).all() or np.min((model @ rot.T)[:, 2] + translation[2]) < 36.:
        return None
    normal = C[:3, :3] @ rot[:, 2]
    if normal[2] < 0:
        normal = -normal
    world = C[:3, 3] + C[:3, :3] @ translation
    if normal[2] < .975 or (C[:3, 3] - world) @ normal < 26.:
        return None
    reproj = cv.projectPoints(model, r, t, K, wrist.D)[0].reshape(4, 2)
    error = np.linalg.norm(reproj - uv, axis=1)
    rms = float(np.sqrt(np.mean(error**2)))
    ray, mask = support
    den = ray @ rot[:, 2]
    if np.min(abs(den)) < .18:
        return None
    surface = ray * ((translation @ rot[:, 2])/den)[:, None]
    v = ((surface - translation) @ rot[:, 1]).reshape(2, -1)
    sides = [a[good] for a, good in zip(v, mask)]
    l, r = (float(np.median(v)) for v in sides)
    spread = max(float(np.median(abs(a - mid))) for a, mid in zip(sides, (l, r)))
    edge = r - l - _FACE
    center = .5 * (l + r)
    dz = None if height is None else float(world[2] - height)
    # A brightness maximum can sit at the matte boundary or on the
    # intermediate bevel. The outer wall itself is never accepted as a
    # substitute for the end face. Use one shared physical layer per pair.
    optical = min(abs(edge), abs(edge - _BEZEL))
    score = np.hypot(rms/.42, optical/.45)
    if dz is not None:
        score = np.hypot(score, dz/max(.40, sigma))
    if not np.isfinite([score, center, spread, *world, *normal]).all():
        return None
    return (float(score), rms, float(error.max()), edge, center, spread, dz,
            tuple(map(float, world)), tuple(map(float, normal)))


def observe_pitch(q, pixels, cfg, stamp, *, image, height_mm=None, height_sigma_mm=None):
    """Return advisory geometry or None. None always means retain existing settings."""
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or
            image.shape != (1080, 1920, 3)):
        return None
    try:
        uv = np.ascontiguousarray(pixels, float)
        pose = np.asarray(q, float)
        if (uv.shape != (4, 2) or pose.shape != (7,) or not np.isfinite(uv).all()
                or not np.isfinite(pose).all() or not isinstance(stamp, (int, np.integer))
                or stamp <= 0 or not np.isclose(float(cfg['dot_length_mm']), 33.)):
            return None
        height = None if height_mm is None else float(height_mm)
        sigma = None if height_sigma_mm is None else float(height_sigma_mm)
        if (height is None) != (sigma is None):
            return None
        if height is not None and (not np.isfinite([height, sigma]).all() or not .05 <= sigma <= .85):
            return None
        C, K = camera(pose, image.shape)
        if np.max(radius(normalized(uv, K))) >= METRIC_RADIUS:
            return None
        a, b = uv[1] - uv[0], uv[3] - uv[2]
        span = np.array([np.linalg.norm(a), np.linalg.norm(b)])
        if not (70. < span[0] < 224. and 45. < span[1] < 208. and
                a[0] > .85*span[0] and b[0] > .85*span[1] and a @ b > .93*np.prod(span)
                and uv[:2, 1].mean() - uv[2:, 1].mean() > 65.
                and _mark_contrast(image, uv, span)):
            return None
        support = _wall_rays(image, uv, K)
        if support is None:
            return None
        fits = []
        for key, model in zip(PITCHES, _OBJECT):
            item = _fit(model, uv, C, K, support, height, sigma)
            if item is not None:
                fits.append((item, key))
        if len(fits) < 2:
            return None
        fits.sort(key=lambda z: z[0][0])
        val, key = fits[0]
        score, rms, peak, edge, mid, spread, dz, world, normal = val
        difference = fits[1][0][0] - score
        # A wide-far row can look square under a scale error. Only the
        # well-separated narrow-far geometry may rely on the bevel alone.
        bevel = (key == (19.5, 18.5) and abs(edge - _BEZEL) <= .30 and rms <= .64 and peak <= 1.1
                 and abs(mid) <= .26 and spread <= .22 and difference >= 1.55)
        if not (rms <= .82 and peak <= 1.55 and (abs(edge) <= .55 or bevel) and
                abs(mid) <= .48 and spread <= .26 and difference >= 1.1):
            return None
        if abs(world[2]-float(cfg['face_z_mm'])) > 10.:
            return None
        if dz is not None and abs(dz) > min(1.5, 2.*sigma+.12):
            return None
        # The two wide-far alternatives have almost identical width ratios.
        # Nominal workspace Z cannot disambiguate this alias.
        if key in ((18.5, 19.5), (19.5, 20.5)) and height is None:
            return None
        if height is None and any(k[0] != key[0] and f[1] <= 1.2 and f[2] <= 2.2
                                  for f, k in fits[1:]):
            # A conflicting near row still fits the four dots within the
            # legacy reprojection envelope. The same exposure cannot resolve it.
            return None
        if key in ((18.5, 19.5), (19.5, 20.5)) and (abs(edge) > .55 or abs(dz) > .90):
            # A stale height displaced by one pitch hypothesis can make the
            # wrong scale's bevel appear plausible. Both aliases need the
            # inner seam itself, even when the proposed near row is nominal.
            return None
        return PitchObservation(int(stamp), *key, rms, world[2], float(edge), difference,
                                tuple(map(int, support[1].sum(axis=1))), dz, world, normal)
    except (ValueError, TypeError, AttributeError, KeyError, IndexError, cv.error, np.linalg.LinAlgError):
        return None


def consistent_pitch(samples):
    """Use the caller's last three consecutive observations from the same camera.
    The caller clears its history on a missed frame, source change or new approach.
    Never wait here or carry a previous vote across an unknown observation.
    """
    rows = tuple(samples)[-3:]
    if len(rows) != 3 or not all(isinstance(z, PitchObservation) for z in rows):
        return None
    if not all((x.near_mm, x.far_mm) == (rows[0].near_mm, rows[0].far_mm) for x in rows):
        return None
    if not all(0 < b.stamp - a.stamp <= 150_000_000 for a, b in zip(rows, rows[1:])):
        return None
    if rows[-1].stamp - rows[0].stamp > 300_000_000:
        return None
    if (np.linalg.norm(np.ptp([s.center_mm for s in rows], axis=0)) > 1.25 or
            np.ptp([s.height_mm for s in rows]) > .65 or
            any(np.dot(s.normal, rows[0].normal) < .99925 for s in rows)):
        return None
    return rows[-1]

