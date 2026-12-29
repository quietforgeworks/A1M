"""Measure aperture offsets relative to observed charger marks.

No world-space centre is propagated. Full observations are expressed in the
printed rectangle, in the same signed axes as alignment.errors(). A later
partial view may validate an existing observation, never create a new span.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, asdict

import cv2 as cv
import numpy as np
import wrist

from .alignment import axes
from .geometry_usb import camera
from .edge import dot_center

@dataclass(frozen=True)
class RimEstimate:
    offset_mm: tuple[float,float]   # aperture minus marked centre
    valid: tuple[bool,bool]
    span_mm: tuple[float|None,float|None]
    source: str
    confidence: float
    stamp_ns: int=0
    reference_ns: int=0

    def as_dict(self):
        return asdict(self)


# Local millimetres. A 0.2 mm grid is subpixel in the higher approach views.
_L=np.arange(-32,33)*.20
_S=np.arange(-20,21)*.20
_GRID=np.stack(np.meshgrid(_L,_S,indexing='ij'),axis=2).reshape(-1,2)
_IX=np.arange(len(_L))
_ZERO=np.zeros(3)
_SIGNS=np.array([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]],np.float32)
_FRESH=250_000_000


def _mark(gray,point,search):
    """Subpixel dark island. A projected point alone is never evidence."""
    x,y=np.rint(point).astype(int)
    if min(x,y)<15 or x>=gray.shape[1]-15 or y>=gray.shape[0]-15:return None
    if not search:return dot_center(gray,point)
    # A previous normal can project the two far marks ~18 px away in
    # the last centimetre. Search locally, never count a clipped finger.
    x0=max(0,x-33);y0=max(0,y-33)
    area=gray[y0:y+34,x0:x+34]
    bw=cv.threshold(area,103,255,cv.THRESH_BINARY_INV)[1]
    found=[]
    for c in cv.findContours(bw,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
        u,v,w,h=cv.boundingRect(c)
        if not (4<=w<=22 and 4<=h<=22 and .45<w/h<2.25):continue
        if cv.contourArea(c)<.36*w*h:continue
        candidate=np.array([x0+u+.5*(w-1),y0+v+.5*(h-1)])
        if np.linalg.norm(candidate-point)>25.:continue
        p=dot_center(gray,candidate)
        if p is not None:found.append(p)
    return found[0] if len(found)==1 else None


def _observed(shot,predicted_uv):
    f=getattr(shot,'face',None)
    image=getattr(getattr(shot,'wrist',None),'image',None)
    pred=np.asarray(predicted_uv,float)
    if (not isinstance(image,np.ndarray) or image.shape!=(1080,1920,3)
        or pred.shape!=(4,2) or not np.isfinite(pred).all()
        or f is None or getattr(f,'recenter_only',False) or getattr(f,'measured_marks',0)<2):return None
    if (np.any(pred<38.) or np.any(pred>[1881.,1041.]) or
            np.ptp(pred[:,0])>420 or np.ptp(pred[:,1])>420):return None
    direct=getattr(f,'measured_marks',0)>=4 and not getattr(f,'inferred',False)
    anchors=np.asarray(getattr(f,'corners' if direct else 'edge',None),float)
    if anchors.shape!=((4,2) if direct else (2,2)) or not np.isfinite(anchors).all():return None
    dist=np.linalg.norm(anchors[:,None]-pred[None],axis=2)
    ids=np.argmin(dist,axis=1)
    if len(set(ids))!=len(ids) or np.max(np.min(dist,axis=1))>(25. if direct else 3.):return None
    if not direct and ids[0]//2!=ids[1]//2:return None
    # Reuse only this exposure's verified dark islands. The caller may
    # reorder the same physical rectangle when selecting an axis branch.
    cache=getattr(shot,'_rim_marks',None)
    key=(shot.wrist.ns,id(image),id(f))
    if cache is not None and cache[0]==key:
        points=cache[1]
        d=np.linalg.norm(points[:,None]-pred[None],axis=2)
        rank=np.argmin(d,axis=0)
        if (len(set(rank))==4 and np.min(d,axis=0).max()<8. and
                np.linalg.norm(points[rank[ids]]-anchors,axis=1).max()<3.):
            return list(points[rank])
    # Limit all gray conversion and island work to the measured face ROI.
    x,y=np.floor(np.min(pred,axis=0)-38).astype(int)
    w,h=np.ceil(np.max(pred,axis=0)+39).astype(int)
    crop=cv.cvtColor(image[y:h,x:w],cv.COLOR_BGR2GRAY)
    start=np.array([x,y])
    seeds=pred.copy()
    seeds[ids]=anchors
    observed=[]
    for i,p in enumerate(seeds):
        marked=i in ids
        q=_mark(crop,p-start,not marked)
        if marked and q is None:return None
        observed.append(None if q is None else q+start)
    if all(v is not None for v in observed):
        pts=np.asarray(observed)
        # A substantial change of scale or a crossed correspondence is
        # inconsistent with the measured pair and the camera projection.
        inds=np.array([[0,1],[2,3],[0,2],[1,3]])
        actual=pts[inds[:,0]]-pts[inds[:,1]]
        expected=pred[inds[:,0]]-pred[inds[:,1]]
        scale=np.linalg.norm(actual,axis=1)/np.maximum(np.linalg.norm(expected,axis=1),1.e-8)
        if (np.any(scale<.78) or np.any(scale>1.24) or
                (np.sum(actual*expected,axis=1)<=0).any() or
                np.min(np.linalg.norm(pts[:,None]-pts[None],axis=2)+np.eye(4)*1000.)<44.):
            return None
        try:shot._rim_marks=(key,pts)
        except (AttributeError,TypeError):pass
    return observed


def measured_corners(shot,predicted_uv):
    """Four independent dark marks ordered as the four predicted image points."""
    obs=_observed(shot,predicted_uv)
    if obs is None or any(p is None for p in obs):return None
    return np.asarray(obs)


def _registration(shot,q,target,cfg,B):
    C,K=camera(q,shot.wrist.image.shape)
    dims=np.array([cfg['dot_length_mm'],cfg['dot_width_mm']],np.float32)
    refs=_SIGNS*(.5*dims)
    # Use the measured marker locations supplied by the plane solver.
    # Corner order is independent of the signed local long/short axes.
    points=np.asarray(target.points[:4],float)
    if points.shape!=(4,3) or not np.isfinite(points).all():return None
    planar=(points-target.xyz)@B[:,:2]
    distances=np.linalg.norm(planar[:,None]-refs[None],axis=2)
    ids=np.argmin(distances,axis=0)
    if len(set(ids))!=4 or np.min(distances,axis=0).max()>1.8:return None
    xyz=points[ids]
    local=(xyz-C[:3,3])@C[:3,:3]
    if (local[:,2].min()<35 or not np.isfinite(local).all()):return None
    pred=cv.projectPoints(local,_ZERO,_ZERO,K,wrist.D)[0].reshape(-1,2)
    far_width=cfg.get('_far_width_mm',cfg['dot_width_mm'])
    if far_width is not None and far_width!=cfg['dot_width_mm']:
        if not np.isfinite(far_width) or not .82*dims[1]<far_width<1.12*dims[1]:return None
        row=pred[:,1].reshape(2,2).mean(1)
        if abs(row[0]-row[1])<28.:return None
        far=slice(0,2) if row[0]<row[1] else slice(2,4)
        refs[far,1]=_SIGNS[far,1]*(.5*far_width)
    obs=_observed(shot,pred)
    if obs is None:return None
    ids=np.array([i for i,v in enumerate(obs) if v is not None])
    uv=np.array([obs[i] for i in ids])
    error=np.linalg.norm(uv-pred[ids],axis=1)
    # This module cannot correct a bad plane. The out-of-plane component
    # can reverse the sign of the apparent longitudinal displacement.
    if len(ids)<4:
        if len(ids)<2 or error.max()>2.5:return None
        edge=getattr(shot.face,'edge',None)
        if edge is None:return None
        ray=local[:,:2]/local[:,2:]
        return cv.getPerspectiveTransform(refs,ray.astype(np.float32)),K,False
    if error.max()>7.5 or np.sqrt(np.mean(error**2))>4.5:return None
    ray=cv.undistortPoints(uv[:,None,:],K,wrist.D).reshape(4,2)
    H=cv.getPerspectiveTransform(refs,ray.astype(np.float32))
    center=(target.xyz-C[:3,3])@C[:3,:3]
    residual=cv.perspectiveTransform((center[:2]/center[2]).reshape(1,1,2),np.linalg.inv(H))[0,0]
    if not np.isfinite(residual).all() or np.any(abs(residual)>[.45,.34]):return None
    return H,K,True


def _patch(im,H,K):
    rays=cv.perspectiveTransform(_GRID[None],H)[0]
    uv=cv.projectPoints(np.c_[rays,np.ones(len(rays))],_ZERO,_ZERO,K,wrist.D)[0].reshape(len(_L),len(_S),2)
    if not np.isfinite(uv).all() or np.any(uv<3.) or np.any(uv>[1916,1076]):return None
    scales=np.linalg.norm(uv[[37,32],[20,25]]-uv[32,20],axis=1)
    if np.any(scales<3.2) or np.any(scales>13.):return None
    tile=cv.remap(im,uv.astype(np.float32),None,cv.INTER_LINEAR)
    light=cv.GaussianBlur(cv.cvtColor(tile,cv.COLOR_BGR2GRAY),(3,3),.65).astype(float)
    return uv,light


def _profile(shot,uv,img):
    s=getattr(shot,'sleeve',None)
    h=getattr(shot,'held',None)
    if (s is None or not s.shoulder_observed or getattr(s,'bright_transition',False)
            or not s.confidence>=.6 or abs(s.tilt_deg)>5.):return None
    lip=s.shoulder[1]+32.
    if h is not None and abs(h[1][1]-lip)<=6.:lip=float(h[1][1])
    axis=s.shoulder[0]+np.tan(np.deg2rad(s.image_tilt_deg))*(uv[:,:,1]-s.shoulder[1])
    covered=(uv[:,:,1]<lip+2.5)&(abs(uv[:,:,0]-axis)<12.5)
    # Only a continuous run of opposite-polarity walls is a slit.
    grad=img[:,2:]-img[:,:-2]
    a=7+np.argmax(-grad[:,6:17],axis=1)
    b=23+np.argmax(grad[:,22:33],axis=1)
    bg=np.minimum(img[:,:4].mean(1),img[:,-4:].mean(1))
    width=(b-a)*.20
    ok=((abs(_L)<3.)&(bg>48)&(width>=1.8)&(width<=3.6)
        &(-grad[_IX,a-1]>12.)&(grad[_IX,b-1]>12.)
        &(img[_IX,a+2]<bg*.70)&(img[_IX,b-2]<bg*.70)
        &~covered[_IX,a]&~covered[_IX,b]&~covered[_IX,a+2]&~covered[_IX,b-2])
    ix=np.flatnonzero(ok)
    if len(ix)<4:return None
    ix=max(np.split(ix,np.flatnonzero(np.diff(ix)>1)+1),key=len)
    if len(ix)<4:return None
    def peak(k,sign):
        c=k[ix]
        dx=grad[ix]*sign
        j=np.arange(len(ix))
        x,y,z=dx[j,c-2],dx[j,c-1],dx[j,c]
        return _S[c]+.2*np.clip(.5*(x-z)/np.minimum(x-2*y+z,-1.e-5),-.5,.5)
    left,right=peak(a,-1.),peak(b,1.)
    center=(left+right)*.5
    side=float(np.median(center))
    width=float(np.median(right-left))
    if (np.ptp(center)>.40 or abs(side)>.70 or not 1.85<width<3.5 or
            np.ptp(right-left)>.85):return None
    band=abs(_S-side)<.94
    col=np.percentile(img[:,band],32,axis=1)
    hidden=covered[:,band].mean(1)>.1
    ends=[]
    for direction in (-1,1):
        order=np.arange(43,61)
        if direction<0:order=64-order
        values=col[order]
        outer=float(np.median(values[-3:]))
        depth=outer-float(np.min(values[:5]))
        stop=None
        if outer>48. and depth>=35. and not hidden[order[-4:]].any():
            # At a recessed mouth the maximum derivative often follows the
            # inner tongue. Use the outer quarter-contrast crossing instead.
            threshold=outer-.25*depth
            dark=np.flatnonzero(values<threshold)
            if len(dark)>=3 and dark[-1]<len(order)-2:
                j=order[dark[-1]]
                strength=col[j+direction]-col[j]
                if not hidden[j-2:j+3].any() and strength>3. and abs(_L[j])>2.8:
                    stop=float(_L[j]+.2*direction*(threshold-col[j])/strength)
        ends.append(stop)
    if ends==[None,None]:return None
    return side,width,ends


class RimTracker:
    """One task, one charger. Validate the current pair even during occlusion."""
    def __init__(self):
        self.clear()

    def clear(self):
        self._rows=deque(maxlen=7)
        self._basis=self._center=self._anchor=self._last=None
        self._stamp=self._full_ns=self._seen_ns=0
        self._camera=None
        self._last_seq=0
        self._dims=None
        self.visible=None

    def _same(self,target,B):
        return (self._basis is not None and np.linalg.norm(target.xyz-self._center)<5.
            and abs(B[:,0]@self._basis[:,0])>.991 and B[:,2]@self._basis[:,2]>.996)

    def current(self,target,now_ns):
        if (target is None or self._last is None or getattr(target,'recenter_only',False)
            or not 0<=now_ns-self._last.stamp_ns<_FRESH
            or now_ns-self._full_ns>=6_000_000_000
            or now_ns-self._seen_ns>=1_600_000_000):return None
        B=axes(target)
        if not self._same(target,B):return None
        if B[:,0]@self._basis[:,0]>0:return self._last
        prev=self._last
        return RimEstimate(tuple(-x for x in prev.offset_mm),prev.valid,prev.span_mm,
                           prev.source,prev.confidence,prev.stamp_ns,prev.reference_ns)

    def update(self,shot,q_deg,target,cfg,now_ns):
        frame=getattr(shot,'wrist',None)
        stamp=int(getattr(frame,'ns',0) or 0)
        if stamp<=self._stamp:return None
        cam=getattr(shot,'cam',None)
        seq=getattr(frame,'generation',0)
        if (stamp-self._stamp>480_000_000 or cam is not self._camera or seq!=self._last_seq):
            self.clear()
        self._stamp=stamp
        self._camera=cam;self._last_seq=seq
        self._last=None
        self.visible=None
        q=np.asarray(q_deg,float)
        if (target is None or getattr(target,'recenter_only',False)
            or not 0<=now_ns-stamp<_FRESH or not 0<=getattr(frame,'age',1.)<.25
            or q.shape!=(7,) or not np.isfinite(q).all()
            or getattr(shot,'occupied',False) or getattr(getattr(shot,'face',None),'plugged',False)
            or getattr(frame,'image',None) is None):
            self._rows.clear()
            return None
        B=axes(target)
        if not np.isfinite(B).all():return None
        # Changing the assumed marker geometry changes the coordinate
        # origin. Never average offsets from different panel models.
        dims=(cfg['dot_length_mm'],cfg['dot_width_mm'],
              cfg.get('_far_width_mm') or cfg['dot_width_mm'])
        if (self._dims!=dims or (self._basis is not None and not self._same(target,B))
                or (self._anchor is not None and now_ns-self._full_ns>=6_000_000_000)):
            self._rows.clear()
            self._anchor=None;self._full_ns=self._seen_ns=0
        self._dims=dims
        self._basis=B.copy()
        self._center=target.xyz.copy()
        if self._rows and B[:,0]@self._rows[-1][1]<0:
            self._rows=deque(((t,-axis,np.array([-a[0],-a[1],a[2],a[3]]))
                              for t,axis,a in self._rows),maxlen=7)
        if self._anchor is not None and B[:,0]@self._anchor[0]<0:
            x=self._anchor[1]
            self._anchor=(B[:,0].copy(),np.array([-x[0],-x[1],x[2],x[3]]))
        seat=getattr(shot,'seat',None)
        if seat and (seat.obstructed or seat.stamp!=stamp):return None
        registered=_registration(shot,q,target,cfg,B)
        if registered is None:return None
        H,K,full=registered
        buried=bool(seat and (seat.hidden or seat.entering or seat.seated))
        optical=None
        if not buried:
            patch=_patch(frame.image,H,K)
            if patch is not None:optical=_profile(shot,*patch)
        if optical is not None:
            C,_=camera(q,frame.image.shape)
            self.visible=(stamp,C,H,full,optical)
            y,w,ends=optical
            lo,hi=ends
            if lo is not None and hi is not None and full:
                span=hi-lo
                x=(hi+lo)*.5
                if not 7.35<span<9.5 or abs(x)>.80 or span<2.15*w:return None
                row=np.array([x,y,span,w])
                while self._rows and stamp-self._rows[0][0]>430_000_000:self._rows.popleft()
                self._rows.append((stamp,B[:,0].copy(),row))
                if len(self._rows)<3:return None
                values=np.stack([v for _,_,v in self._rows])
                if np.any(np.ptp(values,axis=0)>[.26,.22,.49,.36]):return None
                self._anchor=(B[:,0].copy(),np.median(values,axis=0))
                self._full_ns=self._seen_ns=stamp
                mode='both_ends_four_marks';confidence=.89
            else:
                # One observed boundary may confirm the earlier local model
                # only. Never re-learn from an inferred or hidden end.
                if self._anchor is None:return None
                u,v,length,width=self._anchor[1]
                if (abs(y-v)>.24 or abs(w-width)>.40 or
                    (lo is not None and abs(lo-u+.5*length)>.30) or
                    (hi is not None and abs(hi-u-.5*length)>.30)):return None
                self._seen_ns=stamp
                mode='verified_partial_four_marks' if full else 'verified_partial_pair'
                confidence=.80 if full else .71
        elif (buried and self._anchor is not None and
              now_ns-self._seen_ns<1_600_000_000):
            mode='occluded_registered';confidence=.56
        else:return None
        x,y,length,width=map(float,self._anchor[1])
        self._last=RimEstimate((x,y),(True,True),(length,width),mode,confidence,stamp,self._full_ns)
        return self._last

