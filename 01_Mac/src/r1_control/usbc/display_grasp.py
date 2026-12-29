"""One render-only rigid transform in the tool frame; never feeds a planner."""
from collections import deque
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation

class DisplayGrasp:
    def __init__(self):
        self.offset=self.basis=self.width=None
        self.history=deque(maxlen=3)
        self.last=0

    def observe(self,s,origin,r,opening):
        if s.stamp<=self.last or not s.held or s.estimated:return
        offset=r.T@(s.tip-origin)
        basis=r.T@s.plug
        if (not np.isfinite(offset).all() or not 137.<offset[0]<164.
            or abs(offset[1])>7. or abs(offset[2])>10.
            or not np.isfinite(basis).all() or np.linalg.det(basis)<.995):return
        if s.stamp-self.last>350_000_000:self.history.clear()
        self.last=s.stamp
        if self.offset is None:
            self.offset=offset;self.basis=basis;self.width=opening
        # Choose the same equivalent USB-C orientation before filtering.
        if basis[:,0]@self.basis[:,0]<0:basis[:,:2]*=-1.
        self.history.append((offset,basis))
        if len(self.history)<3:return
        offsets,rotations=zip(*self.history)
        if np.linalg.norm(np.ptp(offsets,axis=0))>.55:return
        rv=Rotation.from_matrix(np.asarray(rotations)@self.basis.T).as_rotvec()
        if np.linalg.norm(np.ptp(rv,axis=0))>.035:return
        delta=np.median(offsets,axis=0)-self.offset
        angle=np.median(rv,axis=0)
        self.offset+=delta*min(.26,.12/max(np.linalg.norm(delta),1e-8))
        self.basis=Rotation.from_rotvec(angle*min(.22,.006/max(np.linalg.norm(angle),1e-8))).as_matrix()@self.basis

    def apply(self,s,origin,r):
        if self.offset is None:return s
        tip=origin+r@self.offset
        pad=origin+r@np.array([137.,0.,0.])
        return replace(s,tip=tip,plug=r@self.basis,pad=pad,
                       axes=np.column_stack([r[:,2],r[:,1],-r[:,0]]),
                       distance=float(np.linalg.norm(tip-s.target.center)))
