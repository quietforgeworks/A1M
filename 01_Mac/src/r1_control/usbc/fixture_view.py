"""Confirm an A2244 on its cream carrier using the current scene exposure.

The carrier limits the visual search area. Only an observed aperture can
produce a new location. All dimensions here are in native 640x480 pixels.
"""
import cv2 as cv
import numpy as np

from .global_motion import Observation
from .vision import skin_on_target, slot_moments


_CLOSE = cv.getStructuringElement(cv.MORPH_ELLIPSE, (9,9))


def _warm(image):
    b,g,r = cv.split(image)
    return ((cv.subtract(r,b) >= 14) & (cv.subtract(g,b) >= 8) &
            (cv.subtract(r,g) < 25) & (b > 105) & (r >= 170)).astype(np.uint8)


def support(image, point):
    x,y = np.rint(point).astype(int)
    if not (25 <= x < 615 and 224 <= y <= 440):
        return False
    tile = image[y-6:y+40,x-25:x+26]
    ring = _warm(tile[13:])
    if (ring.sum() < 210 or np.count_nonzero(ring.sum(axis=0) >= 5) < 17
            or ring[10:28].sum() < 115):
        return False
    # The light, nearly neutral sidewall is between the face and carrier.
    wall = tile[14:21,20:31]
    return bool(np.median(wall) > 145 and np.median(np.ptp(wall,axis=2)) < 22
                and not skin_on_target(tile[1:14,18:33]))


def _centres(image):
    mask = cv.morphologyEx(_warm(image[222:]), cv.MORPH_CLOSE, _CLOSE)
    stats = cv.connectedComponentsWithStats(mask)[2]
    for x,y,w,h,n in stats[1:]:
        if (32 <= w <= 56 and 23 <= h <= 46 and .39*w*h < n < .91*w*h
                and 1.0 < w/h < 1.85 and x >= 4 and x+w < 636):
            yield x+w//2, 222+y+h//2


def _slot(image, x, y):
    """Resolve a thin slit on a bright face, including washed-out highlights."""
    if not (34 <= x < 606 and 260 <= y <= 456):
        return None
    patch = image[y-42:y+1,x-30:x+31]
    gray = cv.cvtColor(patch,cv.COLOR_BGR2GRAY)
    valley = cv.subtract(cv.morphologyEx(gray,cv.MORPH_CLOSE,_CLOSE),gray)
    peaks = (valley == cv.dilate(valley,np.ones((5,5),np.uint8))) & (valley >= 26)
    yy,xx = np.nonzero(peaks[12:32,17:44])
    hits = []
    for u,v in zip(xx+17,yy+12):
        if not 72 <= gray[v,u] <= 218:
            continue
        area = gray[v-5:v+6,u-6:u+7]
        if area.min() < 52 or np.median(area) < 145:
            continue
        fit = slot_moments(gray,np.array([u,v]))
        if fit is None or not (.14 <= fit[0] <= .65 and 1.35 <= fit[1] <= 3.5):
            continue
        point = fit[2] + [x-30,y-42]
        if not support(image,point):
            continue
        # Reject streaks extending beyond the two physical ends of the slit.
        span = gray[v-5:v+6,u-5:u+6]
        if np.count_nonzero(span < np.median(span)-22.) > 23:
            continue
        if not any(np.linalg.norm(point-p)<2. for p in hits):
            hits.append(point)
    if len(hits) == 1:
        return Observation(hits[0],.95,source='fixture_slot')
    return None


class FixtureView:
    def __init__(self):
        self.confirmations = 0
        self.last = 0
        self.position = None

    def refine(self, image, cues, stamp):
        if image is None or image.shape != (480,640,3):
            return cues
        if stamp <= self.last or stamp-self.last > 400_000_000:
            self.confirmations = 0
            self.position = None
        self.last = stamp
        supported = [c for c in cues if c.confidence >= .64 and support(image,c.xy)]
        if not any(c.confidence >= .945 for c in supported):
            for x,y in _centres(image):
                found = _slot(image,x,y)
                if found is not None:
                    supported = [c for c in supported if np.linalg.norm(found.xy-c.xy)>3.]
                    supported.append(found)
        strongest = max(supported,key=lambda c:c.confidence,default=None)
        if strongest is not None:
            if self.position is not None and np.linalg.norm(strongest.xy-self.position)<10.:
                self.confirmations = min(3,self.confirmations+1)
            elif self.confirmations < 3:
                self.confirmations = 1
            self.position = strongest.xy.copy()
        if self.confirmations < 3:
            return supported if supported else cues
        # Keep an existing nearby identity through partial occlusion. A
        # different object cannot steal it solely from a far-away dark slit.
        if not supported:
            return [c for c in cues if np.linalg.norm(c.xy-self.position)<7.]
        return supported
