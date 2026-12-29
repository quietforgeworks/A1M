"""Timestamped consistency of directly observed wrist geometry.

No extrapolated or low-pass filtered image can establish a contact. An
isolated detection far from both motion models is omitted from the metric
stream, even when the original tracker would accept it against a stale prior.
"""
from __future__ import annotations
import numpy as np
from .motion_filter import MotionFilter

def chord(face):
    if face is None or getattr(face,'recenter_only',False):return None
    pair=getattr(face,'edge',None)
    if pair is None:
        if (getattr(face,'measured_marks',0)!=4 or getattr(face,'inferred',False)):
            return None
        corners=np.asarray(face.corners,float)
        if corners.shape!=(4,2):return None
        pair=corners[2:4] if corners[0:2,1].sum()<corners[2:4,1].sum() else corners[:2]
    pts=np.asarray(pair,float)
    if pts.shape!=(2,2) or not np.isfinite(pts).all():return None
    a,b=pts if pts[0,0]<pts[1,0] else pts[::-1]
    span=float(np.linalg.norm(b-a))
    if not 60.<span<228. or b[0]-a[0]<.80*span:return None
    return np.array([.5*(a[0]+b[0]),.5*(a[1]+b[1]),.5*(b[0]-a[0]),.5*(b[1]-a[1])])

class ObservationTrack:
    def __init__(self):
        self.reset()
    def reset(self):
        self.filter=None;self.last=None;self.suspect=None;self.rejected=False
    def accept(self,f,stamp,prior=None):
        self.rejected=False
        point=chord(f)
        if point is None:
            if self.last is not None and stamp-self.last>185_000_000:self.reset()
            return f
        if self.last is not None and stamp<=self.last:return None
        dt=(stamp-self.last)*1.e-9 if self.last is not None else 1.
        if self.filter is not None and dt<.20:
            jump=np.abs(point-self.filter.value)
            plausible=(np.max(jump[:2])<max(14.,dt*265.) and np.max(jump[2:])<max(5.,dt*90.))
            updated=self.filter.update(point,dt)
            if updated is not None or plausible:
                if updated is None:self.filter=None
            else:
                match=chord(prior)
                support=bool(match is not None and np.max(abs(point-match))<5.)
                old=self.suspect
                confirmed=bool(old and 0<stamp-old[0]<140_000_000 and
                               np.max(abs(point-old[1]))<max(5.,dt*125.))
                if not support and not confirmed:
                    self.suspect=(stamp,point)
                    self.rejected=True
                    return None
                self.filter=None
        if self.filter is None or dt>=.20:
            self.filter=MotionFilter(point,[1.05,1.25,.92,.90],accel=3900.,max_rate=1300.,still=90.)
        self.suspect=None
        self.last=stamp
        return f
