"""Fresh rim agreement for an attended battery cycle."""
import numpy as np


class MovingRim(RuntimeError):
    """Current transfer must settle before using a newly observed rim pose."""


def same_rim(first,second):
    a=np.asarray(first["marker_px"],dtype=float)
    b=np.asarray(second["marker_px"],dtype=float)
    if a.shape!=(4,2) or b.shape!=(4,2):
        return False
    corners=min(float(np.max(np.linalg.norm(a-np.roll(points,k,axis=0),axis=1)))
                for points in (b,b[::-1]) for k in range(4))
    return corners<=3.5 and np.linalg.norm(np.asarray(first["center"])-second["center"])<=5.


def current_rim(image, prior=None, *, wide=True):
    import cv2
    from perception import box_detect
    try:
        return box_detect(image,prior=None if prior is None else prior["marker_px"])
    except (ValueError,RuntimeError,cv2.error):
        if not wide:
            raise
        return box_detect(image,slow=True)


class StableRim:
    def __init__(self):
        self.first=None
        self.previous=None
        self.samples=0

    def add(self,frame,box):
        token=frame.generation,frame.seq,frame.ns
        if self.previous is not None and token[:2]==self.previous[:2]:
            return None
        continuous=(self.previous is not None and token[0]==self.previous[0]
                    and token[1]>self.previous[1] and 0<token[2]-self.previous[2]<=450_000_000)
        self.previous=token
        if box is None:
            self.first=None
            self.samples=0
            return None
        if not continuous or self.first is None or not same_rim(self.first,box):
            self.first=box
            self.samples=0
        self.samples+=1
        return box if self.samples>=3 else None
