"""Within-stroke registration of the visible charger housing.

Measure three sides of the face independently of the slit, sleeve and dots.
The far edge is normally behind the fingers. The template is fixed at arm()
and never learns from its own estimates. The calibrated arm pose supplies
perspective, not a substitute for this image's boundary observations.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import cv2 as cv
import wrist

from .alignment import axes
from .geometry_usb import Target,camera
from .shell_model import registered


@dataclass(frozen=True)
class HousingEstimate:
    target: Target
    confidence: float
    sigma_mm: float
    support: int
    source: str
    span_px: float
    edge_px: np.ndarray
    stamp_ns: int=0
    age_ms: float=0.
    area_px: float=0.
    reference_area_px: float=0.
    shift_mm: tuple[float,float]=(0.,0.)
    turn_deg: float=0.

    def as_dict(self):
        return dict(xyz=self.target.xyz.tolist(),corners=self.target.points[:4].tolist(),
                    confidence=self.confidence,sigma_mm=self.sigma_mm,support=self.support,
                    source=self.source,span_px=self.span_px,edge_px=self.edge_px.tolist(),
                    stamp_ns=self.stamp_ns,age_ms=self.age_ms,area_px=self.area_px,
                    reference_area_px=self.reference_area_px,shift_mm=self.shift_mm,turn_deg=self.turn_deg)


# Search ranges and profile spacing are in the measured marker plane, mm.
# The centres below are only search priors. Every retained contour point is
# independently located on the current charger's illuminated top boundary.
_X=np.linspace(-11.8,11.8,29)
_Y=np.linspace(-7.1,7.1,21)
_G=np.repeat([0,1,2],[len(_Y),len(_X),len(_X)])
_N=np.array([[-1.,0.],[0.,1.],[0.,-1.]])[_G]
_P=np.vstack([np.c_[np.full(len(_Y),-19.5),_Y],
              np.c_[_X,np.full(len(_X),13.)],
              np.c_[_X,np.full(len(_X),-13.)]])
_T=np.where(_G==0,_P[:,1],_P[:,0])
_I=np.arange(len(_G))
_ZERO=np.zeros(3)
_STEP=.20
_INIT=np.arange(-24,25)*_STEP
_SCAN=np.arange(-30,31)*_STEP
_HALF=7
_OFF=np.arange(-_HALF,_HALF+1)
_GROUPS=tuple(np.flatnonzero(_G==k) for k in range(3))


def _project(C,K,world):
    local=(np.asarray(world,float).reshape(-1,3)-C[:3,3])@C[:3,:3]
    if not np.isfinite(local).all() or local[:,2].min()<=40.:return None
    uv=cv.projectPoints(local,_ZERO,_ZERO,K,wrist.D)[0].reshape(-1,2)
    if not np.isfinite(uv).all() or np.any(uv<4.) or np.any(uv>[1915.,1075.]):return None
    return uv


def _ordered(uv):
    pair=uv[:2] if uv[:2,1].mean()>uv[2:,1].mean() else uv[2:]
    return pair[np.argsort(pair[:,0])]


def _frame(shot,q_deg,now_ns):
    w=getattr(shot,'wrist',None)
    image=getattr(w,'image',None)
    q=np.asarray(q_deg,float)
    ns=int(getattr(w,'ns',0) or 0)
    if (not 0<ns<=now_ns or now_ns-ns>=200_000_000 or not 0<=getattr(w,'age',1.)<.20
        or not isinstance(image,np.ndarray) or image.shape!=(1080,1920,3)
        or image.dtype!=np.uint8 or q.shape!=(7,) or not np.isfinite(q).all()
        or getattr(getattr(shot,'seat',None),'obstructed',False)
        or getattr(shot,'contact_occluded',False)):return None
    return image,q,ns,(id(getattr(shot,'cam',None)),getattr(w,'generation',0))


def _skin(im,polygon):
    # Only monitor the actual projected face, not a nearby person's hand
    # outside the charger. The white support below can be warm-coloured.
    a,b=np.min(polygon,axis=0).astype(int)
    x,y=np.max(polygon,axis=0).astype(int)
    roi=im[b:y+1:4,a:x+1:4]
    if min(roi.shape[:2])<16:return True
    B,G,R=cv.split(roi.astype(np.int16))
    reddish=(R-B>32)&(R-G>13)&(R>65)
    if reddish.sum()<5:return False
    mask=np.zeros(roi.shape[:2],np.uint8)
    cv.fillConvexPoly(mask,np.rint((polygon-[a,b])/4.).astype(np.int32),1)
    return np.count_nonzero(reddish&mask)>max(5,.004*int(mask.sum()))


def _sample(im,C,K,origin,plane,points,grid):
    local=points[:,None,:]+_N[:,None,:]*grid[None,:,None]
    uv=_project(C,K,origin+local@plane.T)
    if uv is None:return None
    uv=uv.reshape(len(points),len(grid),2)
    # There must be room to measure each direction; edge-on estimates
    # would turn a single pixel of blur into an arbitrary displacement.
    scale=np.linalg.norm(uv[:,0]-uv[:,-1],axis=1)/(grid[-1]-grid[0])
    if np.min(scale)<3. or np.max(scale)>13.:return None
    samples=cv.remap(im,uv.astype(np.float32),None,cv.INTER_LINEAR)
    gray=cv.cvtColor(samples,cv.COLOR_BGR2GRAY)
    g=cv.GaussianBlur(gray,(5,1),.88).astype(np.float32)
    grad=g[:,4:]-g[:,:-4]
    return g,grad,uv,scale


def _area(pts):
    return float(cv.contourArea(cv.convexHull(np.asarray(pts,np.float32))))


def _support(selected):
    for group in _GROUPS:
        keep=group[selected[group]]
        if len(keep)<max(9,.45*len(group)):return False
        a,b=_T[keep[0]],_T[keep[-1]]
        # Close to the housing the fingers occlude the far half of the
        # two long edges. Require a 10 mm tangential baseline on each,
        # plus a near wall sampled on both sides of the optical centre.
        if _G[group[0]]==0:
            if a>-3.6 or b<3.6:return False
        elif b-a<10. or a>-5. or b<-.9:return False
    return True


def _quadratic(values,idx):
    lo,mid,hi=values[_I,idx-1],values[_I,idx],values[_I,idx+1]
    return np.clip(.5*(lo-hi)/np.minimum(lo-2*mid+hi,-1.e-6),-.5,.5)


def _anchor(grad,gray):
    # Select a coherent outward face-to-bevel gradient on each side.
    # Preserve polarity and the measured profile for the stroke, including
    # a dark housing on a lighter background or the opposite contrast.
    local=grad[:,11:-11]
    signs=np.ones(len(_G),np.float32)
    for ids in _GROUPS:
        if np.median(np.max(-local[ids],axis=1))>np.median(np.max(local[ids],axis=1)):
            signs[ids]=-1.
    signed=grad*signs[:,None]
    centre=(grad.shape[1]-1)//2
    indices=np.arange(centre-11,centre+12)
    k=indices[np.argmax(signed[:,indices]-.85*abs(indices-centre),axis=1)]
    peak=signed[_I,k]
    location=_INIT[k+2]+_STEP*_quadratic(signed,k)
    valid=(peak>=6.)&(peak<218.)&(gray[_I,k-4]>35)&(gray[_I,k-4]<250)
    for ids in _GROUPS:
        good=ids[valid[ids]]
        if len(good)<8:return None
        mid=np.median(location[good])
        valid[ids]&=abs(location[ids]-mid)<.92
        if abs(mid)>1.85:return None
    if not _support(valid):return None
    sample=grad[_I[:,None],k[:,None]+_OFF].copy()
    norm=np.linalg.norm(sample,axis=1)
    sample/=np.maximum(1.e-6,norm)[:,None]
    return valid,k,sample,norm,location


def _match(grad,template,norm,eligible):
    # Normalised gradient correlation is invariant to local brightness
    # offsets and positive contrast scaling. Competing peaks are rejected.
    n=template.shape[1]
    windows=np.lib.stride_tricks.sliding_window_view(grad,n,axis=1)
    dot=np.einsum('ijk,ik->ij',windows,template)
    sums=np.cumsum(np.pad(grad*grad,((0,0),(1,0))),axis=1)
    mag=np.sqrt(np.maximum(sums[:,n:]-sums[:,:-n],1.e-6))
    score=dot/mag
    best=np.argmax(score,axis=1)
    strength=mag[_I,best]
    corr=score[_I,best]
    other=np.max(np.where(abs(np.arange(score.shape[1])-best[:,None])>5,score,-1.),axis=1)
    valid=(eligible&(best>0)&(best<score.shape[1]-1)&(corr>.74)
          &(corr-other>.035)&(strength>11.)&(strength>norm*.36)&(strength<norm*2.65))
    idx=np.clip(best,1,score.shape[1]-2)
    shift=_SCAN[idx+_HALF+2]+_STEP*_quadratic(score,idx)
    return valid,shift,corr


def _motion(valid,shift,corr,design,radius):
    if not _support(valid):return None
    selected=valid.copy()
    for limit in (.60,.36,.26):
        M=design[selected]
        y=shift[selected]
        w=corr[selected].astype(float)**2
        try:params=np.linalg.solve(M.T@(w[:,None]*M),M.T@(w*y))
        except np.linalg.LinAlgError:return None
        residual=shift-design@params
        selected=valid&(abs(residual)<limit)
        if not _support(selected):return None
    rms=float(np.sqrt(np.mean(residual[selected]**2)))
    if rms>.19 or np.linalg.norm(params[:2])>3.75 or abs(params[2])>math.sin(math.radians(5.)):
        return None
    # Reject a changing projected width, e.g. the wrong edge of the bevel.
    if abs(np.mean(residual[selected&(_G==1)])+np.mean(residual[selected&(_G==2)]))>.22:
        return None
    # For a wall n.p=d rotated by theta, sampled along its old normal,
    # the intercept adds d*(sec(theta)-1) and translation is represented
    # by (I - tan(theta)*J). Correct both terms before projecting the port.
    u=params[2]
    corrected=shift-radius*(math.hypot(1.,u)-1.)
    M=design[selected]
    w=corr[selected].astype(float)**2
    try:params=np.linalg.solve(M.T@(w[:,None]*M),M.T@(w*corrected[selected]))
    except np.linalg.LinAlgError:return None
    return params,selected,rms


_ANGLE=np.deg2rad(np.linspace(29.,64.,9))
_COS=np.tile(np.cos(_ANGLE),2)
_SIN=np.r_[np.sin(_ANGLE),-np.sin(_ANGLE)]
_CN=np.c_[-_COS,_SIN]
_CD=.12*np.arange(-16,17)
_CI=np.arange(len(_CN))

def _caps(im,C,K,center,plane,outline,reference=None):
    # Sample the curved ends independently of the three straight lines.
    # Opposite edge signs are possible under oblique illumination.
    rays=outline[:,None,:]+_CN[:,None,:]*_CD[None,:,None]
    uv=_project(C,K,center+rays@plane.T)
    if uv is None:return None
    grid=uv.reshape(len(_CN),len(_CD),2)
    bgr=cv.remap(im,grid.astype(np.float32),None,cv.INTER_LINEAR)
    gray=cv.cvtColor(bgr,cv.COLOR_BGR2GRAY)
    val=cv.GaussianBlur(gray,(5,1),.88).astype(np.float32)
    grad=val[:,6:]-val[:,:-6]
    if reference is None:
        band=np.arange(7,20)
        peak=band[np.argmax(abs(grad[:,band])-.8*abs(band-13),axis=1)]
        strength=grad[_CI,peak]
        ok=(abs(strength)>4.)&(abs(strength)<125.)&(val[_CI,peak]>36.)
        if ok.sum()<6:return None
        return peak,strength,ok
    peak,strength,ok=reference
    band=peak[:,None]+np.arange(-3,4)
    sign=np.sign(strength)
    best=np.max(grad[_CI[:,None],band]*sign[:,None],axis=1)
    aligned=grad[_CI,peak]*sign
    accepted=(ok&(best>3.)&(aligned>.23*best)&(best>abs(strength)*.22)
                 &(best<abs(strength)*3.5)&(val[_CI,peak]>36.))
    for ids in (slice(0,9),slice(9,18)):
        n=ok[ids].sum()
        if n>=5 and accepted[ids].sum()<max(2,.32*n):return None
    if accepted.sum()<.38*ok.sum():return None
    return int(accepted.sum())


def _bevel(gray,indices):
    # The central part of the lip must retain the bright raised rim
    # relative to the lower outer casing if it was visible at capture.
    j=_GROUPS[0]
    k=indices[j]
    if k.min()<1 or k.max()+12>=gray.shape[1]:return None
    rim=gray[j[:,None],k[:,None]+np.arange(3,6)].mean(1)
    exterior=gray[j[:,None],k[:,None]+np.arange(9,13)]
    # A completely clipped patch contains no evidence of the surface
    # behind a learned bevel. Never treat its masking line as the rim.
    if np.ptp(exterior)==0:return None
    side=exterior.mean(1)
    return float(np.median(rim-side))


def _arc_points(pos,eligible):
    extent=[]
    for ids in _GROUPS:
        extent.append(float(np.median(pos[ids[eligible[ids]]])))
    near,left,right=extent
    radius=4.5
    sides=np.where(_SIN>0,13.+left,13.+right)
    return np.c_[-(19.5+near-radius)-radius*_COS,
                 np.sign(_SIN)*(sides-radius)+radius*_SIN]


class HousingReference:
    """One fresh, independently measured in-hand alignment per stroke."""
    def __init__(self):
        self.clear()

    def clear(self):
        self._reference=None
        self._last=0

    def arm(self,shot,q_deg,target,cfg,now_ns):
        data=_frame(shot,q_deg,now_ns)
        f=getattr(shot,'face',None)
        if (data is None or target is None or f is None or getattr(target,'recenter_only',False)
            or getattr(f,'measured_marks',0)<2 or getattr(f,'recenter_only',False)
            or getattr(f,'plugged',False)):return False
        im,q,ns,key=data
        if self._reference is not None and ns<=self._reference[0]:return False
        C,K=camera(q,im.shape)
        points=np.asarray(target.points,float)
        if points.shape!=(5,3) or not np.isfinite(points).all():return False
        uv=_project(C,K,points[:4])
        if uv is None:return False
        if getattr(f,'edge',None) is not None:
            near=np.asarray(f.edge,float)
            if near.shape!=(2,2) or not np.isfinite(near).all():return False
            if np.linalg.norm(_ordered(uv)-near[near[:,0].argsort()],axis=1).max()>3.:return False
        elif f.measured_marks==4 and not getattr(f,'inferred',False):
            obs=np.asarray(f.corners,float)
            if obs.shape!=(4,2) or not np.isfinite(obs).all():return False
            if np.max(np.min(np.linalg.norm(obs[:,None]-uv[None],axis=2),axis=1))>3.:return False
        else:return False
        B=axes(target)
        if not np.isfinite(B).all() or B[2,2]<.96:return False
        sign=1. if uv[:2,1].mean()>uv[2:,1].mean() else -1.
        plane=sign*B[:,:2]
        center=points[:4].mean(0)
        # Geometry and registered optical centre are independent of the
        # current exposure. Keep their relative location, never the lip.
        target=registered(target,cfg)
        local=(np.asarray(target.points)-center)@plane
        if np.linalg.norm(local[-1])>1.1:return False
        if np.ptp(local[:4,0])<30. or not 17.5<np.ptp(local[:4,1])<22.:return False
        hull=np.array([[-19.5,-13.],[-19.5,13.],[14.,13.],[14.,-13.]])
        polygon=_project(C,K,center+hull@plane.T)
        if polygon is None or _skin(im,polygon):return False
        values=_sample(im,C,K,center,plane,_P,_INIT)
        if values is None:return False
        g,grad,uv_start,scale=values
        result=_anchor(grad,g)
        if result is None:return False
        eligible,k,template,norm,pos=result
        arcs=_arc_points(pos,eligible)
        corners=_caps(im,C,K,center,plane,arcs)
        if corners is None:return False
        bevel=_bevel(g,k+2)
        base=_P+_N*_INIT[k+2,None]
        boundary=_P+_N*pos[:,None]
        cross=_N[:,1]*boundary[:,0]-_N[:,0]*boundary[:,1]
        design=np.c_[_N,cross]
        radius=np.sum(_N*boundary,axis=1)
        self._reference=(ns,key,center,plane,local,base,eligible,template,norm,design,radius,hull,arcs,corners,bevel,
                         uv_start[_I,k+2].copy(),getattr(target,'registration_mm',None))
        self._last=ns
        return True

    def estimate(self,shot,q_deg,cfg,now_ns):
        if self._reference is None:return None
        data=_frame(shot,q_deg,now_ns)
        if data is None:return None
        im,q,ns,key=data
        stamp,ref_key,center,plane,local,base,eligible,template,norm,design,radius,hull,arcs,corners,bevel,reference_px,bias=self._reference
        if key!=ref_key or now_ns-stamp>=3_000_000_000:
            self.clear()
            return None
        if ns<=self._last:return None
        self._last=ns
        C,K=camera(q,im.shape)
        polygon=_project(C,K,center+hull@plane.T)
        if polygon is None or _skin(im,polygon):return None
        values=_sample(im,C,K,center,plane,base,_SCAN)
        if values is None:return None
        gray,grad,uv,scale=values
        valid,offset,corr=_match(grad,template,norm,eligible)
        motion=_motion(valid,offset,corr,design,radius)
        if motion is None:return None
        params,ids,rms=motion
        # The contour residual is a normal displacement. Its rotation
        # coefficient is sin(theta) to first order along the measured wall.
        angle=math.atan(float(params[2]))
        c,s=math.cos(angle),math.sin(angle)
        rotation=np.array([[c,-s],[s,c]])
        shift=c*(rotation@params[:2])
        P=center+plane@shift
        orient=plane@rotation
        if _caps(im,C,K,P,orient,arcs,corners) is None:return None
        model=P+local@orient.T
        projected=_project(C,K,model[:4])
        if projected is None:return None
        expected=_ordered(projected)
        span=float(np.linalg.norm(expected[1]-expected[0]))
        if not 95.<span<232.:return None
        # Keep this estimate independent of the held-out dots. The caller
        # can compare competing measurements without overwriting either.
        # Compare actual visible footprint and its camera-warped prediction
        # over the exact same inlier strips, so missing patches cannot create
        # artificial shrinkage. A substantial scale change rejects the fit.
        index=np.clip(np.rint(offset/_STEP).astype(int)+len(_SCAN)//2,0,len(_SCAN)-1)
        current_bevel=_bevel(gray,index)
        if bevel is not None and abs(bevel)>5. and (current_bevel is None or
                current_bevel*math.copysign(1.,bevel)<.15*abs(bevel)):return None
        observed_area=_area(uv[_I[ids],index[ids]])
        predicted_area=_area(uv[ids,len(_SCAN)//2])
        ratio=observed_area/max(1.,predicted_area)
        if not .91<ratio<1.09:return None
        current=_project(C,K,P+hull@orient.T)
        if current is None or _skin(im,current):return None
        count=int(np.sum(ids))
        support=count/len(_G)
        score=float(np.clip(.49+.32*support+.16*np.mean(corr[ids])-.8*rms,.0,.94))
        uncertainty=float(math.hypot(rms,1.1/np.min(scale[ids]))+.08*(1.-support))
        if score<.60 or uncertainty>.40:return None
        target=Target(model,False)
        if bias is not None:target.registration_mm=np.array(bias,float)
        return HousingEstimate(target,score,uncertainty,count,'registered_housing',span,
                    expected,ns,(now_ns-stamp)*1.e-6,observed_area,_area(reference_px[ids]),
                    tuple(map(float,shift)),math.degrees(angle))

