"""WristVision measure.py adapted to the actual lens and live port plane.
Use both grey-to-white housing edges. Never substitute a sleeve pixel for
the centre of the tip. No motor interface or tracking authority here.
"""
import cv2 as cv
import numpy as np
from .axis_vision import _image_points

# Both scans run from inside to outside, along the rectified short axis.
_D=np.arange(10.4,15.61,.13)
_L=np.linspace(-7.,7.,25)
_S=np.array([-1,1])[:,None,None]*_D
_PLANAR=np.stack(np.broadcast_arrays(_L[None,:,None],_S),axis=-1).reshape(-1,2)
_I=np.arange(50)

def features(image,C,K,origin,basis,top,shoulder,edge,offset=(0.,0.)):
    if (np.shape(edge)!=(2,2) or np.shape(top)!=(2,) or np.shape(shoulder)!=(2,)
        or not np.isfinite(edge).all() or not np.isfinite([top,shoulder]).all()
        or not isinstance(image,np.ndarray) or image.ndim!=3 or image.shape[2]!=3):return None
    span=np.linalg.norm(edge[1]-edge[0])
    if not 115.<span<230. or abs(edge[1,1]-edge[0,1])>.35*span:return None
    dy=shoulder[1]-top[1]
    if not 80.<dy<153.:return None
    slope=(shoulder[0]-top[0])/dy
    pts=_image_points(C,K,origin+_PLANAR@basis[:,:2].T)
    if pts is None or not np.isfinite(pts).all():return None
    grid=pts.reshape(50,-1,2)-offset
    if grid.min()<3 or np.any(grid.max(axis=(0,1))>np.array(image.shape[1::-1])-4):return None
    strip=cv.remap(image,grid.astype('f'),None,cv.INTER_LINEAR)
    g=cv.GaussianBlur(cv.cvtColor(strip,cv.COLOR_BGR2GRAY),(5,3),1.05).astype(float)
    grad=g[:,4:]-g[:,:-4]
    i=grad[:,4:-4].argmax(1)+6
    a,b,c=[grad[_I,i+j] for j in (-3,-2,-1)]
    sub=np.clip(.5*(a-c)/np.minimum(a+c-2*b,-1.e-6),-.5,.5)
    radius=_D[i]+.13*sub
    inner=g[_I,i-5];outer=g[_I,i+5]
    blue,green,red=strip[_I,i].astype(float).T
    good=((outer-inner>=8)&(b>=4.)&(inner>55)&(outer>90)&
          ~((red-blue>32)&(red-green>13)&(red>65)))
    ok=good.reshape(2,-1).all(0)
    l,r=radius.reshape(2,-1)
    ok&=(l+r>22.)&(l+r<30.)
    if ok.sum()<8:return None
    ok&=(abs(l-np.median(l[ok]))<.55)&(abs(r-np.median(r[ok]))<.55)
    if ok.sum()<8 or np.ptp(_L[ok])<5.:return None
    mid=.5*(r[ok]-l[ok]);m=np.median(mid)
    spread=np.percentile(abs(mid-m),85)
    if abs(m)>.95 or spread>.30:return None
    # Project the sleeve centreline separately for L/R diagnostics. The
    # optical centre at the aperture depth is not at the sleeve depth.
    xy=pts.reshape(50,-1,2)[_I,i].reshape(2,25,2)[:,ok]
    x,y=xy[:,:,0],xy[:,:,1]
    left=np.min(x,axis=0);right=np.max(x,axis=0)
    pin=top[0]+slope*(y.mean(0)-top[1])
    L=float(np.median(pin-left));R=float(np.median(right-pin))
    if min(L,R)<10 or not 1.1<(L+R)/span<1.6:return None
    # Features refer to marker coordinates, not an already corrected goal.
    return np.array([m,np.median(l[ok]+r[ok]),(edge[1,1]-edge[0,1])/span,
                     span,spread,ok.sum(),L,R,(L-R)/(L+R)],float)

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
from .axis_vision import AxisObservation,measure_axes
from .alignment import axes
from .geometry_usb import camera

def weights():
    try:
        model=json.loads(Path(__file__).with_name('symmetry_fit.json').read_text(encoding='utf8'))
        c=np.asarray(model['coef'],float)
        if model['version']==1 and c.shape==(4,) and np.isfinite(c).all() and np.max(abs(c))<1:return c
    except (KeyError,ValueError,OSError,TypeError):pass
    return None

def innovation(a,b,c):
    if c is None or not np.isfinite([a,b]).all():return None
    if (max(abs(a[0]),abs(b[0]))>.85 or max(a[4],b[4])>.18 or min(a[5],b[5])<12):return None
    delta=b[:4]-a[:4]
    if np.any(abs(delta)>[.42,.45,.04,13.]):return None
    return float(np.clip(c@[delta[0],delta[2]*10,delta[1],delta[3]*.02],-.18,.18))

@dataclass
class Sample:
    ns:int
    center:np.ndarray
    B:np.ndarray
    x:np.ndarray
    offset:float|None
    tip_delta:float
    direct:bool

def consistent(a,b):
    return (0<b.ns-a.ns<=850_000_000 and np.linalg.norm(a.center-b.center)<3.
            and a.B[:,0]@b.B[:,0]>.996 and a.B[:,2]@b.B[:,2]>.998)

class Symmetry:
    def __init__(self):
        self.coef=weights()
        self.clear()
    def clear(self):
        self.key=None;self.last=0;self.anchor=None;self.prev=None
        self.history=deque(maxlen=3)
    def observe(self,s,q,t,cfg,now):
        w=s.wrist;ns=w.ns;f=s.face;seat=s.seat;sl=getattr(s,'sleeve',None)
        key=(id(s.cam),getattr(w,'generation',0))
        if key!=self.key or ns-self.last>280_000_000:self.clear()
        if ns<=self.last:return None
        self.key=key;self.last=ns
        if (not 0<=now-ns<200_000_000 or not 0<=w.age<.20 or not f or
            f.edge is None or getattr(f,'measured_marks',0)<2 or
            getattr(f,'recenter_only',False) or getattr(f,'housing',None) is not None
            or getattr(s,'occupied',False) or not seat or seat.stamp!=ns or
            seat.obstructed or seat.entering or seat.seated or seat.hidden or sl is None
            or not sl.shoulder_observed or sl.bright_transition or sl.confidence<.65):
            self.clear();return None
        obs=measure_axes(s,q,t,cfg,now)
        if obs.reason not in ('','no_paired_slit_walls','no_slot_termination'):
            self.clear();return None
        C,K=camera(q,w.image.shape);B=axes(t)
        x=features(w.image,C,K,t.xyz,B,sl.top,sl.shoulder,np.asarray(f.edge))
        if x is None or innovation(x,x,self.coef) is None:
            self.history.clear();self.prev=None;return None
        a=obs.short
        direct=(a.rim_offset_mm is not None and abs(a.rim_offset_mm)<=.65
                and .70<=a.confidence<=1. and a.sigma_mm is not None and 0<a.sigma_mm<=.35)
        value=Sample(ns,t.xyz.copy(),B,x,a.rim_offset_mm if direct else None,
                     a.tip_adjustment_mm or 0.,direct)
        if self.anchor is not None and not consistent(self.anchor,value):self.anchor=None
        if direct:
            if (self.prev is not None and self.prev.direct and consistent(self.prev,value)
                and ns-self.prev.ns<=145_000_000 and abs(value.offset-self.prev.offset)<.15):
                self.anchor=value
        elif self.anchor is not None:
            change=innovation(self.anchor.x,x,self.coef)
            if change is not None:value.offset=self.anchor.offset+change
        self.prev=value;self.history.append(value)
        return (ns,float(x[6]),float(x[7]),float(x[8]))

    def alternate(self,target,tip,stamp,now):
        # No chained estimates. A reference must come from a real clear rim.
        if (len(self.history)<2 or self.anchor is None or target is None or np.shape(tip)!=(3,)
            or not np.isfinite(tip).all() or not np.isfinite(target.points).all()):return None
        a,b=list(self.history)[-2:]
        if (b.ns!=stamp or not 0<=now-b.ns<150_000_000 or now-self.anchor.ns>850_000_000
            or b.direct or a.offset is None or b.offset is None or abs(b.offset)>.55
            or not consistent(a,b) or b.ns-a.ns>145_000_000 or abs(a.offset-b.offset)>.14
            or not consistent(self.anchor,b) or abs(a.x[8]-b.x[8])>.045):return None
        B=axes(target);origin=target.points[:4].mean(0)
        if (np.linalg.norm(b.center-origin)>.40 or B[:,1]@b.B[:,1]<.999
            or getattr(target,'registration_mm',None) is not None):return None
        mid=b.offset-float((target.xyz-origin)@B[:,1])
        err=float((tip-target.xyz)@B[:,1])-mid
        return AxisObservation(err,.72,.21,'sleeve+symmetry',mid,0.,2)
