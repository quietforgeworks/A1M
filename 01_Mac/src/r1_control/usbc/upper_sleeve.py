"""Localise the upper rim of the visible white sleeve, independently of the lip."""
import cv2 as cv
import numpy as np


def measured_top(image, sleeve):
    """Refine only the x coordinate at the detected upper rim.

    Finger shadows can move the strongest gradient on just one sleeve wall.
    Estimate both walls at half of their *local* contrast near the rim.
    Do not infer an endpoint if either flank or the rim itself is absent.
    """
    if (not isinstance(image, np.ndarray) or image.shape != (1080, 1920, 3)
            or image.dtype != np.uint8 or not sleeve.shoulder_observed
            or getattr(sleeve, 'bright_transition', False)):
        return None
    top, shoulder = np.asarray(sleeve.top, float), np.asarray(sleeve.shoulder, float)
    if not np.isfinite([top, shoulder]).all():
        return None
    height = shoulder[1] - top[1]
    if not 85. < height < 145. or abs(shoulder[0] - top[0]) > .25 * height:
        return None
    x, y = np.rint(top).astype(int)
    if not (37 <= x < 1883 and 8 <= y < 1056):
        return None
    patch = cv.cvtColor(image[y-8:y+24, x-37:x+38], cv.COLOR_BGR2GRAY)
    patch = cv.GaussianBlur(patch, (5, 5), 1.).astype(np.float32)
    if patch[13:17, 32:43].mean() - patch[:4, 32:43].mean() < 20.:
        return None
    rows = patch[15:30]
    inner = rows[:, 33:42].mean(axis=1)
    # Seek the first outward crossing on each side. A second bright ridge
    # outside the plug cannot replace a weak or discontinuous flank.
    profiles = np.stack((rows[:, 37::-1], rows[:, 37:]), axis=1)
    outer = profiles[:, :, -6:].mean(axis=2)
    half = (inner[:, None] + outer) * .5
    k = (profiles < half[:, :, None]).argmax(axis=2)
    rr = np.arange(len(rows))[:, None]
    sides = np.arange(2)
    hi = profiles[rr, sides, k-1]
    lo = profiles[rr, sides, k]
    valid = ((inner[:, None]-outer > 30.) & (k >= 8) & (k <= 30)
             & (hi-lo > 2.)).all(axis=1)
    edge = k - 1 + (hi-half) / np.maximum(hi-lo, 1.)
    width = edge.sum(axis=1)
    valid &= (width >= 24.) & (width <= 50.)
    if valid.sum() < 9:
        return None
    # Intersect these local centre lines with the *measured* upper rim.
    # Its vertical location and the observed shoulder stay untouched.
    dy = (y + 7 - top[1]) + np.flatnonzero(valid)
    mid = x + .5 * (edge[valid, 1] - edge[valid, 0])
    xs = mid + (mid - shoulder[0]) * dy / (height - dy)
    cx = float(np.median(xs))
    if (abs(cx-top[0]) > 7. or np.median(np.abs(xs-cx)) > .75
            or np.ptp(dy) < 8. or np.ptp(width[valid]) > 6.):
        return None
    return np.array([cx, top[1]])


def measured_sides(image, sleeve, top):
    """Refit the axis inside the *observed* rim and shoulder heights.

    Both opposed flanks are required over most of the finger opening. A
    reflection can truncate one wall in the first fit while leaving this
    longer, local-contrast centreline intact. No metal length is inferred.
    """
    shoulder = np.asarray(sleeve.shoulder, float)
    if (top is None or shoulder[1]-top[1] < 105.
            or abs(top[0]-sleeve.top[0]) < 1.5):
        return None
    x = int(round(.5*(top[0]+shoulder[0])))
    if not 43 <= x < image.shape[1]-43 or shoulder[1] >= image.shape[0]:
        return None
    y = np.arange(round(top[1])+9, round(shoulder[1])-40, 2)
    tile = cv.cvtColor(image[y,x-43:x+44], cv.COLOR_BGR2GRAY).astype(np.float32)
    wall = np.stack((tile[:,43::-1],tile[:,43:]),axis=1)
    outer = wall[:,:,-5:].mean(axis=2)
    centre = tile[:,39:48].mean(axis=1)
    half = .5*(centre[:,None]+outer)
    k = (wall < half[:,:,None]).argmax(axis=2)
    row, side = np.arange(len(y))[:,None], np.arange(2)
    hi, lo = wall[row,side,k-1], wall[row,side,k]
    valid = ((centre[:,None]-outer > 45.) & (k > 8) & (k < 31)
             & (hi-lo > 2.)).all(axis=1)
    edge = k-1+(hi-half)/np.maximum(hi-lo,1.)
    width = edge.sum(axis=1)
    valid &= (width > 25.) & (width < 49.)
    if valid.sum() < 23 or np.ptp(y[valid]) < 50:
        return None
    yy = y[valid]
    mid = x+.5*(edge[valid,1]-edge[valid,0])
    dy = yy-yy.mean()
    slope = float(dy @ mid / (dy @ dy))
    if abs(slope)>.2 or np.std(mid-slope*dy)>.46:
        return None
    measured = np.array([top,shoulder])
    cx = mid.mean() + slope*(measured[:,1]-yy.mean())
    if abs(cx[0]-top[0])>1.5 or abs(cx[1]-shoulder[0])>6.:
        return None
    measured[:,0] = cx
    return measured


def paired_corners(image, sleeve):
    """Recover both observed pad/bevel intersections above a background stripe.

    When a dark line crosses the distant part of a bevel, the nearest part
    can still be measured. The sleeve only selects a search window. Neither
    the pad location nor the bevel slope comes from the plug's position.
    """
    if (not isinstance(image, np.ndarray) or image.shape != (1080, 1920, 3)
            or image.dtype != np.uint8 or not sleeve.shoulder_observed
            or getattr(sleeve, 'bright_transition', False)
            or not np.isfinite([sleeve.top, sleeve.shoulder]).all()
            or not 90. < sleeve.shoulder[1]-sleeve.top[1] < 140.):
        return None
    x = round(float((sleeve.top[0]+sleeve.shoulder[0])*.5))
    y = round(float(sleeve.shoulder[1]))
    if not (100 <= x < 1820 and 140 <= y < 1080):
        return None
    roi = image[y-135:y, x-98:x+99]
    corners = _fit_pair(cv.cvtColor(roi, cv.COLOR_BGR2GRAY), sleeve, x, y)
    if corners is not None:
        return corners
    # A blue fiducial directly under the pad merges with it in luminance.
    # Blue preserves the first dark-to-light transition there. A lit pad
    # must still have strong relative contrast against its own background.
    return _fit_pair(roi[:, :, 0], sleeve, x, y, blue=True)


def _fit_pair(patch, sleeve, x, y, *, blue=False):
    patch = cv.GaussianBlur(patch, (5, 5), 1.).astype(np.float32)
    offset = np.arange(27, 93)
    pixels = patch[:, 98+np.array([[-1], [1]])*offset]
    diff = pixels[8:-4]-pixels[4:-8]
    # Require a genuine dark finger interior and a sustained bright exterior.
    if blue:
        ok = ((diff>26.) & (pixels[:-12]<104.) & (pixels[12:]>72.)
              & (pixels[:-12]<.55*pixels[12:]) & (pixels[12:]-pixels[:-12]>47.))
    else:
        ok = (diff > 35) & (pixels[:-12] < 65) & (pixels[12:] > 84)
    ok[1:-1] &= (diff[1:-1] >= diff[:-2]) & (diff[1:-1] > diff[2:])
    ok[0] = ok[-1] = False
    idx = np.argmax(ok, axis=0)
    sides = np.arange(2)[:, None]
    cols = np.arange(len(offset))
    valid = ok[idx, sides, cols] & (idx > 0) & (idx < len(diff)-1)
    k = np.clip(idx, 1, len(diff)-2)
    a, b, c = (diff[k+j, sides, cols] for j in (-1, 0, 1))
    z = y - 129 + idx + np.clip(.5*(a-c)/np.minimum(a+c-2*b, -1e-6), -.5, .5)
    corners = []
    for side, sign in enumerate((-1, 1)):
        good, pos = valid[side], z[side]
        pad = good & (offset >= 30) & (offset <= 44)
        if pad.sum() < 11:
            return None
        level = float(np.median(pos[pad]))
        if blue:
            pad &= np.abs(pos-level)<2.
            if pad.sum()<11 or np.ptp(offset[pad])<11:
                return None
            level = float(np.median(pos[pad]))
        if not sleeve.top[1]+15 < level < y-13 or np.ptp(pos[pad]) > 4.:
            return None
        # The bevel may extend on both sides of a dark cable. Fit only
        # collinear samples, without filling gaps from the opposite pad.
        sloping = good & (offset >= 51) & (pos < level-3.)
        if sloping.sum() < 17:
            return None
        residual = pos + (.99 if sign < 0 else 1.18)*offset
        bins = np.bincount(np.rint(residual[sloping]).astype(int))
        mode = np.argmax(np.convolve(bins, [1, 2, 3, 2, 1], mode='same'))
        sloping &= np.abs(residual-mode) < 2.45
        if sloping.sum() < 17:
            return None
        u, v = offset[sloping], pos[sloping]
        if np.ptp(u) < 17 or u.min() > 68 or np.max(np.diff(u)) > 17:
            return None
        du = u - u.mean()
        slope = float(du @ v / (du @ du))
        if not -1.31 < slope < -.86:
            return None
        bias = float(np.median(v-slope*u))
        rms = np.sqrt(np.mean((v-slope*u-bias)**2))
        corner = (level-bias)/slope
        if rms > 1. or not 40. < corner < 62. or u.min()-corner > 14.:
            return None
        corners.append([x+sign*corner, level])
    left, right = np.array(corners)
    if not 93. < right[0]-left[0] < 107. or abs(right[1]-left[1]) > 4.:
        return None
    return left, right


class CornerRegistration:
    """Map two current short-bevel observations into an existing long-bevel datum.

    Samples are differences between simultaneously observed *finger* landmarks.
    They contain no plug position and can never serve as a replacement for
    missing pad images, or change the initial grip reference.
    """
    def __init__(self):
        from collections import deque
        self.samples = deque(maxlen=11)
        self.last = 0
        self.applied = False

    def reset(self):
        self.samples.clear()
        self.applied = False
        self.last = 0

    def observe(self, stamp, anchor, native, local):
        self.applied = False
        if self.last and not 0 < stamp-self.last < 260_000_000:
            self.reset()
        self.last = stamp
        if local is None:
            return native
        centre, span, phi = local
        if (abs(span-anchor[1])>3.5 or abs(phi-anchor[2])>.035
                or np.linalg.norm(centre-anchor[0])>28.):
            return native
        if native is not None:
            ref, width, angle = native
            if (abs(width-anchor[1])<=3.5 and abs(angle-anchor[2])<=.035
                    and np.linalg.norm(ref-anchor[0])<=28.):
                delta = np.array([*(centre-ref),span-width,phi-angle])
                if np.all(np.abs(delta) <= [6.,1.5,4.,.023]):
                    self.samples.append((stamp,delta))
            return native
        while self.samples and stamp-self.samples[0][0] > 4_000_000_000:
            self.samples.popleft()
        if len(self.samples)<6 or stamp-self.samples[-1][0]>2_400_000_000:
            return None
        offsets = np.array([value for _,value in self.samples])
        bias = np.median(offsets,axis=0)
        mad = np.median(np.abs(offsets-bias),axis=0)
        if np.any(mad>[.6,.25,1.1,.005]):
            return None
        self.applied = True
        return centre-bias[:2],span-bias[2],phi-bias[3]
