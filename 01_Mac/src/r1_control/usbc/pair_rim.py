"""Same-exposure transfer of a visible aperture to the near marker plane.

A homography from four printed marks does not in general have the origin
or the tilt of a plane constrained by the two near marks. Transfer the
measured optical ray, and keep a separate history for each observable axis.
Only this class's live relative offsets are carried. It cannot add a mark,
change the measured plane height, or certify contact.
"""
from collections import deque
from dataclasses import dataclass
import numpy as np
from .alignment import axes
from .rim_model import RimEstimate

@dataclass(frozen=True)
class Reading:
    stamp:int
    center:np.ndarray
    basis:np.ndarray
    offset:np.ndarray
    span:tuple
    full:bool

def transfer(C,H,xy,origin,basis):
    """Intersect a measured undistorted ray with the actual marker plane."""
    ray=H@np.array([xy[0],xy[1],1.])
    if not np.isfinite(ray).all() or abs(ray[2])<1.e-8:return None
    u=C[:3,:3]@(ray/ray[2])
    n=basis[:,2]
    k=float(u@n)
    if not np.isfinite(k) or k>=-.25:return None
    dist=float((origin-C[:3,3])@n/k)
    if not 30.<dist<420.:return None
    lateral=basis[:,:2].T@(C[:3,3]-origin+dist*u)
    return lateral if np.isfinite(lateral).all() else None

class PairRim:
    def __init__(self):
        self.rows=deque(maxlen=10)
        self.last=0
        self.anchor=[None,None]

    def clear(self):
        self.rows.clear()
        self.anchor=[None,None]
        self.last=0

    @staticmethod
    def same(center,B,row):
        return (np.linalg.norm(row.center-center)<4. and abs(B[:,0]@row.basis[:,0])>.995
                and B[:,2]@row.basis[:,2]>.9995)

    def observe(self,stamp,mark,read):
        if stamp<=self.last or mark is None or read is None or stamp!=read[0]:return
        if getattr(mark,'registration_mm',None) is not None or getattr(mark,'recenter_only',False):return
        _,C,H,full,values=read
        short,width,ends=values
        B=axes(mark)
        if not np.isfinite(B).all() or B[2,2]<.96:return
        lo,hi=ends
        # Two opposing side walls constrain Y even when a cap is covered.
        # A valid end differentiates an aperture from an indefinite line.
        if lo is None and hi is None:return
        if not 1.85<width<3.5 or not abs(short)<=.70:return
        if any(v is not None and not 2.65<abs(v)<5.7 for v in ends):return
        length=None
        if lo is not None and hi is not None:
            if not 7.35<hi-lo<9.5 or hi-lo<2.15*width:return
            length=hi-lo
        x=0. if length is None else .5*(lo+hi)
        offset=transfer(C,H,(x,short),mark.xyz,B)
        if offset is None:return
        if length is None or not full or abs(x)>.8 or abs(offset[0])>.65:offset[0]=np.nan
        if abs(offset[1])>.68:offset[1]=np.nan
        if not np.isfinite(offset).any():return
        if self.rows and (stamp-self.last>400_000_000 or not self.same(mark.xyz,B,self.rows[-1])):
            self.clear()
        self.last=stamp
        row=Reading(stamp,mark.xyz.copy(),B,offset,(length,width),full)
        self.rows.append(row)
        while self.rows and stamp-self.rows[0].stamp>360_000_000:self.rows.popleft()
        # No extra waiting: take samples already obtained during the approach.
        for j in (0,1):
            if not np.isfinite(offset[j]):continue
            recent=[a for a in self.rows if np.isfinite(a.offset[j]) and self.same(mark.xyz,B,a)][-5:]
            if len(recent)<3:continue
            v=np.array([a.offset[j]*np.sign(a.basis[:,j]@B[:,j]) for a in recent])
            m=float(np.median(v))
            inlier=abs(v-m)<(.13 if j==0 else .085)
            if not inlier[-1] or np.count_nonzero(inlier)<3:continue
            spans=np.array([a.span[j] for a in recent])[inlier]
            if np.ptp(spans)>(.48 if j==0 else .34):continue
            self.anchor[j]=(row,float(np.median(v[inlier])),float(np.median(spans)))

    def current(self,mark,now):
        if mark is None or getattr(mark,'recenter_only',False):return None
        B=axes(mark)
        values=[0.,0.];valid=[False,False];span=[None,None];times=[]
        for j,data in enumerate(self.anchor):
            if data is None:continue
            row,value,length=data
            if not 0<=now-row.stamp<780_000_000 or not self.same(mark.xyz,B,row):continue
            values[j]=value if row.basis[:,j]@B[:,j]>0 else -value
            valid[j]=True;span[j]=length;times.append(row.stamp)
        if not times:return None
        return RimEstimate(tuple(values),tuple(valid),tuple(span),'local_walls',
                           .85 if all(valid) else .77,max(times),min(times))

