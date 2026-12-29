"""Time-stamped global charger observations and bounded image-only forecasts.

All coordinates are in the calibrated 640 x 480 image. No table, pedestal,
gripper, hand or prior image location is a positive detection feature.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import cv2 as cv
import numpy as np

from . import global_appearance as appearance
from .global_housing import HousingTrack

# Only the central face and the central strip of visible housing. The support
# and area below the housing are outside this footprint.
_dy,_dx=np.mgrid[-5:12,-7:8]
_keep=((_dx/7.)**2+(_dy/5.1)**2<=1.)|((_dy>=4)&(np.abs(_dx)<=4))
_DY=_dy[_keep];_DX=_dx[_keep]
_CENTRAL=(_DY>=-3)&(_DY<=3)&(abs(_DX)<=4)
_KERNEL=cv.getStructuringElement(cv.MORPH_ELLIPSE,(9,9))
_SMALL=np.ones((3,3),np.uint8)
_MODEL=Path(__file__).with_name('global_face_motion.npz')

def _proposals(im,*,include_brightness=False,cast_only=False):
    """Local dark-feature maxima inside neutral, visible end faces."""
    if im is None or im.shape!=(480,640,3) or im.dtype!=np.uint8:return None
    roi=im[220:480]
    gray=cv.cvtColor(roi,cv.COLOR_BGR2GRAY)
    g=cv.GaussianBlur(gray,(3,3),.48)
    valley=cv.morphologyEx(g,cv.MORPH_BLACKHAT,_KERNEL)
    peak=(valley>=11)&(cv.dilate(valley,_SMALL)==valley)&(g>46)
    peak[:16]=False;peak[-21:]=False;peak[:,:15]=False;peak[:,-15:]=False
    # Gather sparse maxima directly, preserving image scan order.
    coords=cv.findNonZero(peak.view(np.uint8))
    if coords is None or len(coords)>16000:return None
    x,y=coords.reshape(-1,2).astype(np.intp,copy=False).T
    wall=cv.blur(gray,(7,7))[y+9,x]
    b,c,r=cv.split(roi)
    chroma=cv.subtract(cv.max(b,cv.max(c,r)),cv.min(b,cv.min(c,r)))
    hue=cv.blur(chroma,(5,5))
    body_level=float(np.percentile(gray[16::10,::10],90))
    face=cv.blur(gray,(7,5))[y,x]
    select=((wall>max(59.,body_level*.53))&(hue[y+9,x]<24)&(hue[y,x]<22)
        &(face>max(51.,body_level*.37)))
    if cast_only:
        # Image is balanced by (-11,0,+9). Only classify local maxima
        # inside the blue-grey face mask. This is an upper bound on the
        # later 84/117 pixel support check, not a new detection source.
        delta=b.astype(np.int16)-r
        support=cv.boxFilter(((delta>-12)&(delta<18)).view(np.uint8),cv.CV_16U,(13,9),normalize=False)
        select &= (support[y,x]>=84)
    x=x[select];y=y[select]
    if not len(x) or len(x)>2500:return None
    data=gray,valley,np.c_[x,y],chroma
    if include_brightness:
        # Reuse the two full-ROI box filters above for the glare fallback.
        return data,(face[select]>200)&(wall[select]>216),body_level
    return data

def _crops(gray,valley,uv,chroma,visible=None):
    x,y=uv.T
    yy=y[:,None]+_DY;xx=x[:,None]+_DX
    if visible is not None:
        # Score only the intact flank when one edge is covered. The middle
        # five columns and the physical slit fit always use original pixels.
        xx=x[:,None]+np.where(abs(_DX)>=3,visible[:,None]*abs(_DX),_DX)
    gray_crop=gray[yy,xx].astype(np.float32)
    dark=valley[yy[:,_CENTRAL],xx[:,_CENTRAL]].astype(np.float32)
    # Relative levels preserve contrast across camera exposure changes.
    mean=gray_crop.mean(1,keepdims=True)
    sigma=np.maximum(10.,gray_crop.std(axis=1,keepdims=True))
    luminance=(gray_crop-mean)/sigma
    response=dark/np.maximum(14.,dark.max(axis=1,keepdims=True))
    color=chroma[yy,xx]
    stats=np.column_stack((mean[:,0]/140.-1.,sigma[:,0]/20.,color.mean(axis=1)/12.,
        np.max(dark,axis=1)/80.,gray_crop.min(axis=1)/130.-1.))
    out=np.concatenate((luminance,response*2.,stats),axis=1).astype(np.float32)
    return np.clip(out,-4.,4.,out=out)

def _classify(features,weights):
    a,b,c,d,e,f=weights
    h=np.maximum(features@a+b,0.)
    u=np.maximum(h@c+d,0.)
    return (1./(1.+np.exp(np.clip(-(u@e+f),-40,40)))).ravel()

@lru_cache(maxsize=1)
def load_weights():
    from hashlib import sha256
    from io import BytesIO
    raw=_MODEL.read_bytes()
    if sha256(raw).hexdigest()!='1ad097d4c34e689ff4af654b5abac3bc18fcae5550d2fa30b583e6ae25a0c411':
        raise ValueError('全局充电器检测模型校验失败')
    with np.load(BytesIO(raw),allow_pickle=False) as z:
        w=tuple(z[f'w{i}'].astype(np.float32) for i in range(6))
    if tuple(p.shape for p in w)!=((241,48),(48,),(48,16),(16,),(16,1),(1,)) or not all(np.isfinite(p).all() for p in w):
        raise ValueError('全局充电器模型格式错误')
    return w

def _limit(v,r):
    return v*min(1.,r/max(float(np.linalg.norm(v)),1e-9))

@dataclass(frozen=True)
class Observation:
    xy:np.ndarray
    confidence:float
    axis_px:np.ndarray|None=None
    axis_confidence:float=0.
    source:str='port'

def _ellipse(gray,valley,chroma,uv,score,body_level=None):
    """Refine the slot centre on visible native pixels. Never fit the arm."""
    u,v=map(int,uv)
    chip=gray[v-3:v+4,u-4:u+5]
    wall=gray[v+6:v+12,u-4:u+5]
    response=valley[v-3:v+4,u-4:u+5].astype(np.float32)
    depth=float(valley[v,u])
    brightness=float(np.median(chip))
    level=float(np.median(wall))
    central_color=float(chroma[v-1:v+2,u-1:u+2].mean())
    if (brightness<65. or float(chip[2:5,3:6].min())<38. or level<.78*brightness
        or level>1.79*brightness or wall.std()>36 or central_color>23
        or float(chroma[v+5:v+11,u-3:u+4].mean())>21):return None
    if depth<max(14.,.085*brightness) or depth>.72*brightness:return None
    for limit in (.29,.43,.58):
        weights=np.clip(response/depth-limit,0.,.85)
        n,labels,stats,_=cv.connectedComponentsWithStats(np.uint8(weights>0))
        k=labels[3,4]
        if k and 3<=stats[k,4]<=35:break
    else:return None
    weights[labels!=k]=0.
    m=cv.moments(weights)
    if m['m00']<1.25:return None
    delta=np.array([m['m10']/m['m00']-4,m['m01']/m['m00']-3])
    if delta@delta>6.25:return None
    cov=np.array([[m['mu20'],m['mu11']],[m['mu11'],m['mu02']]])/m['m00']
    values,axes=np.linalg.eigh(cov)
    ratio=float(np.sqrt((values[1]+.07)/(values[0]+.07)))
    if ratio>4.5 or values[1]<.28:return None
    xy=uv+[0.,220.]+delta
    axis=axes[:,1]
    if axis[0]<0:axis=-axis
    # Uniform patches and near-round marks cannot supply an orientation.
    quality=float(np.clip((ratio-1.15)/.72,0,1)*min(1.,depth/32.))
    if ratio<1.24 or quality<.2:
        axis=None;quality=0.
        # Round mounting dots must never win against the real slit.
        score=min(float(score),.80)
    # Clipping removes housing texture under strong light. A short, isolated
    # elongated depression on a neutral, uniformly lit face still has direct
    # image evidence even when the appearance classifier is uncertain.
    if (.015<=score<.955 and brightness>=209. and level>=218. and wall.std()<15.
        and 1.48<ratio<3.4 and 28<=depth<=132. and central_color<=17 and
        np.percentile(chip,8)>brightness*.65 and stats[k,4]<23):
        x,y,w,h,area=stats[k]
        if x>0 and y>0 and x+w<9 and y+h<7:score=.956
    if body_level is None:body_level=float(np.percentile(gray[16::10,::10],90))
    if (depth<.12*brightness or chip.std()<.029*brightness or
            (quality<.60 and level<.65*body_level)):
        # Low-contrast reflections may maintain an existing local track
        # briefly but cannot acquire a new charger.
        score=min(.72,float(score))
    if score<.8 and not (ratio>=1.32 and depth>=21. and wall.std()<19.):return None
    return Observation(xy,float(score),axis,quality)

def detect_candidates(im,legacy=None):
    hits=_detect(im,legacy)
    if (any(h.confidence>=.945 for h in hits) or im is None or
        im.shape!=(480,640,3) or im.dtype!=np.uint8):return hits
    # Cold reflections on the insert can violate the neutral colour gate.
    # Re-evaluate candidates under a bounded white balance, then verify
    # the colour field in the original frame, not on the corrected copy.
    roi=im[220::3,::3]
    b,g,r=cv.split(roi)
    cast=(g>=110)&(g<215)&(b>g)&(g>r)&(cv.subtract(b,r)>=13)&(cv.subtract(b,r)<=34)
    if np.count_nonzero(cast)<8:return hits
    balanced=cv.add(im,(-11.,0.,9.,0.))
    for h in _detect(balanced,None,cast_only=True):
        if h.confidence<.945 or h.axis_px is None or h.axis_confidence<.45:continue
        x,y=np.rint(h.xy).astype(int)
        tile=im[y-4:y+5,x-6:x+7].astype(float)
        delta=tile[:,:,0]-tile[:,:,2]
        if not (13<=np.median(delta)<=34 and np.count_nonzero((delta>8)&(delta<38))>=84
                and 110<np.median(tile[:,:,1])<215):continue
        if appearance.cable_line(cv.cvtColor(im[220:],cv.COLOR_BGR2GRAY),h.xy,independent_slit=True):continue
        hits=[a for a in hits if np.linalg.norm(a.xy-h.xy)>=4.]
        hits.append(Observation(h.xy,min(h.confidence,.96),h.axis_px,h.axis_confidence,'cool_face'))
    return sorted(hits,key=lambda cue:-cue.confidence)[:4]

def _detect(im,legacy=None,*,cast_only=False):
    weights=appearance.load_weights()
    if weights is not None:im=appearance.normalize_light(im)
    proposal=_proposals(im,include_brightness=True,cast_only=cast_only)
    if proposal is None:
        # Preserve the independent original end-face detector on exceptionally
        # low-contrast frames. A flat image has no physical aperture.
        if im is None or im.shape!=(480,640,3) or legacy is None:return []
        spot=legacy(im)
        return [] if spot is None else [Observation(np.asarray(spot,float),.965,source='end_face')]
    data,bright,body_level=proposal
    gray,valley,uv,chroma=data
    scores=_classify(_crops(*data),load_weights())
    u,v=uv.T
    bright&=(valley[v,u]>=28)&(valley[v,u]<=132)&(gray[v,u]>=104)
    # A dark foreground edge may clip one side of an otherwise clear slot.
    # Use one side for classification only. Never extrapolate the centre.
    left=gray[v,u-6];right=gray[v,u+6]
    partial=np.flatnonzero((np.minimum(left,right)<95)&(np.maximum(left,right)>185)&
          (valley[v,u]>=32)&(valley[v,u]<=100)&(gray[v,u]>112)&(gray[v+9,u]>200)&(gray[v+6,u]>190)&(scores<.945))
    split=np.zeros(len(uv),bool)
    if len(partial):
        partial=partial[:64]
        side=np.where(left[partial]>right[partial],-1,1)
        alt=_classify(_crops(gray,valley,uv[partial],chroma,visible=side),load_weights())
        for i in partial[alt>.987]:
            x,y=uv[i]
            shell=gray[y+6:y+16,x-5:x+6]
            if (187<shell.mean()<248 and 4.<shell.std()<22. and
                gray[y-2:y+3,x-2:x+3].min()>100 and
                chroma[y+6:y+15,x-5:x+6].mean()<16):
                scores[i]=.951
                split[i]=True
    # Require a neutral, sufficiently bright, directly visible housing.
    # Only the most promising peaks need the second visual classifier.
    # A large local gradient is expected under directional light or glare.
    gradient=np.abs(left.astype(np.int16)-right)
    uneven=(gradient>=24)&(gray[v+8,u]>=105)
    promising=((scores>=.002)|uneven)&(valley[v,u]>=23)&(gray[v,u]>=83)&~split
    check=np.flatnonzero(promising|(scores>=.945)|(bright&(scores>=.015)))
    secondary=np.full(len(uv),.5,np.float32)
    if weights is not None and len(check):
        if len(check)>64:
            check=check[np.argsort(-scores[check])[:64]]
        secondary[check]=appearance.predict(gray,valley,uv[check],chroma,weights)
    ranked=np.flatnonzero((scores>.13)|(bright&(scores>=.015)))
    hits=[]
    rank=np.maximum(scores[ranked],.42*bright[ranked])
    for idx in ranked[np.argsort(-rank)[:16]]:
        p=_ellipse(gray,valley,chroma,uv[idx],scores[idx],body_level)
        if p is None:continue
        if split[idx]:
            if p.axis_confidence<.68:continue
            p=Observation(p.xy,p.confidence,p.axis_px,p.axis_confidence,'visible_side')
        # An isolated dark speck on a uniform plane can look like a slot.
        # Weak or disputed cues may sustain a track but cannot seed one.
        if p.confidence>=.945 and weights is not None and (
                not appearance.consistent(gray,uv[idx],scores[idx],secondary[idx])
                or appearance.cable_line(gray,p.xy,
                    independent_slit=(scores[idx]*secondary[idx] >= .995))):
            p=Observation(p.xy,.76,p.axis_px,p.axis_confidence,p.source)
        if any(np.linalg.norm(item.xy-p.xy)<4. for item in hits):continue
        hits.append(p)
        if len(hits)>=4:break
    if not any(p.confidence>=.945 for p in hits):
        # Recover around changing light or an occluded flank only on
        # simultaneous slit shape and directly visible housing evidence.
        new=np.flatnonzero(promising&(scores<.945)&(secondary>.998))
        for idx in new[np.argsort(-secondary[new])[:3]]:
            x,y=uv[idx]
            wall=gray[y+6:y+12,x-4:x+5]
            # A centred dark foreground above the slit can be the gripper.
            # Never promote that shadow when the primary model is uncertain.
            if np.count_nonzero(gray[y-12:y-4,x-3:x+4]<72)>24:continue
            if scores[idx]<.002 and secondary[idx]<.9997:continue
            if wall.std()<3.5 and abs(.5*(int(left[idx])+int(right[idx]))-wall.mean())<8.:continue
            if gray[y,x]<.455*wall.mean() or np.abs(np.diff(wall.astype(float),axis=1)).mean()>12.:continue
            p=_ellipse(gray,valley,chroma,uv[idx],.951,body_level)
            if p is None or p.axis_confidence<.57 or p.confidence<.945:continue
            if appearance.cable_line(gray,p.xy):continue
            hits=[h for h in hits if np.linalg.norm(h.xy-p.xy)>=4.]
            hits.append(Observation(p.xy,p.confidence,p.axis_px,p.axis_confidence,'relight'))
    return sorted(hits,key=lambda x:-x.confidence)[:4]

def _duration(age):
    """Ballistic for 80 ms; then brake to a bounded displaced position."""
    return min(age,.08)+.16*(-np.expm1(-max(0.,age-.08)/.16))

@dataclass(frozen=True)
class Forecast:
    xy:np.ndarray
    velocity:np.ndarray
    confidence:float
    uncertainty_px:float
    measured_ns:int
    stamp_ns:int
    observed:bool
    source:str
    axis_px:np.ndarray|None
    axis_confidence:float
    history:tuple
    motion_consistency:float=1.
    housing_ns:int|None=None
    housing_outline:np.ndarray|None=None
    housing_score:float=0.

    @property
    def coasting(self):
        return not self.observed
    @property
    def age_s(self):
        return max(0.,(self.stamp_ns-self.measured_ns)*1.e-9)
    @property
    def direction_rad(self):
        return None if self.axis_px is None else float(np.arctan2(self.axis_px[1],self.axis_px[0]))
    def predict_ahead(self,seconds):
        """Pixel estimate only. Uncertain long-gap hints are display-only."""
        s=float(seconds)
        if not 0<=s<=3 or self.age_s>1.25 or self.confidence<.20 or self.uncertainty_px>26:return None
        horizon=_duration(s+self.age_s)-_duration(self.age_s)
        if self.age_s>.08:horizon=min(.16,s)
        # Abrupt stops and reversals are common when the charger is moved
        # by hand. Extrapolate only a short distance on a nonuniform track.
        horizon=min(horizon,.12)*self.motion_consistency
        p=self.xy+_limit(self.velocity*horizon,26.)
        return p if 12<=p[0]<=627 and 224<=p[1]<=466 else None

def _new_body(im,cue,stamp):
    """Confirm a new identity from the charger, never the pedestal or table position."""
    x,y=np.rint(cue.xy).astype(int)
    tile=im[y-9:y+13,x-11:x+12]
    if tile.shape!=(22,23,3):return False
    b,g,r=cv.split(tile.astype(np.int16))
    delta=b-r
    top=delta[5:14,5:18]
    # End-face insert on the white housing is slightly blue-grey. Compare
    # it to its own white sidewall so warm illumination cancels out.
    cool=float(np.median(top))
    wall=float(np.median(delta[16:22,6:17]))
    if np.median(np.ptp(tile[5:14,5:18],axis=2))>32:return False
    if cool-wall<-7 and cool<-6:return False
    gray=cv.cvtColor(tile,cv.COLOR_BGR2GRAY)
    if (cool>=11 and cool-wall>=4 and gray[5:14,5:18].std()>=13.
        and np.median(gray[16:22,6:17])>np.median(gray[5:14,5:18])+9):
        return True
    hull=HousingTrack().observe(im,cue.xy,cue.axis_px,stamp)
    return hull is not None and hull.score>.45

class GlobalMotion:
    """One camera generation, one task type, one confirmed charger."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.stamp=None;self.last=None;self.filtered=None
        self.speed=np.zeros(2);self.trail=deque(maxlen=30)
        self.samples=deque(maxlen=7)
        self.pending=deque(maxlen=3)
        self.axis=None;self.axis_quality=0.;self.axis_ns=None;self.confidence=0.
        self.last_observation=None
        self.housing=HousingTrack()
        self.flow_template=None;self.flow_xy=None
        self.flow_score=0.;self.flow_stamp=None

    def _prior(self,stamp):
        dt=max(0.,(stamp-self.last)*1.e-9)
        return self.filtered+_limit(self.speed*_duration(dt),30.)

    def _sample_axis(self,cue,stamp):
        if cue.axis_px is None:
            if self.axis_ns is not None and stamp-self.axis_ns>350_000_000:
                self.axis=None;self.axis_quality=0.
            return
        axis=cue.axis_px.copy()
        if self.axis is None or stamp-self.axis_ns>350_000_000:
            self.axis=axis;self.axis_quality=.45*cue.axis_confidence
        else:
            if self.axis@axis<0:axis=-axis
            same=bool(self.axis@axis>.92)
            if not same:
                self.axis=axis;self.axis_quality=.38*cue.axis_confidence
            else:
                a=.6*self.axis+.4*axis
                self.axis=a/max(float(np.linalg.norm(a)),1e-9)
                self.axis_quality=.55*self.axis_quality+.45*cue.axis_confidence
        self.axis_ns=stamp

    def _velocity(self,stamp):
        rows=[(t,p) for t,p in self.samples if stamp-t<=235_000_000]
        if len(rows)<2 or stamp-rows[0][0]<28_000_000:return np.zeros(2)
        pos=np.stack([p for t,p in rows])
        # Suppress apparent motion from subpixel quantisation and alternating
        # corners. If the charger stopped, discard the pre-stop slope promptly.
        if (len(rows)>=3 and np.linalg.norm(np.ptp(pos[-3:],axis=0))<1.85) or np.linalg.norm(np.ptp(pos,axis=0))<1.5:
            return np.zeros(2)
        t=np.array([(r[0]-stamp)*1e-9 for r in rows])
        weight=np.exp(t/.07)
        t-=np.average(t,weights=weight)
        speed=((weight*t)@pos)/max(1.e-7,(weight*t)@t)
        if np.linalg.norm(speed)<6.:return np.zeros(2)
        return _limit(speed,235.)

    def _motion_consistency(self):
        length=float(np.linalg.norm(self.speed))
        if length<1. or len(self.samples)<2:return 0.
        t,p=self.samples[-1];before,q=self.samples[-2]
        latest=(p-q)/max(.001,(t-before)*1e-9)
        projected=float(latest@self.speed)/length**2
        if projected<.25:return 0.
        if len(self.samples)>=4 and projected>.68:
            err=[np.linalg.norm(x-p-self.speed*((ti-t)*1.e-9))
                 for ti,x in self.samples if t-ti<=235_000_000]
            if len(err)>=4 and max(err)<1.1:return 1.
        return .24 if projected<.60 else .50

    def _record(self,cue,stamp):
        if self.last is not None and stamp-self.last>260_000_000:
            self.samples.clear();self.speed[:]=0.
        self.samples.append((stamp,cue.xy.copy()))
        self.speed=self._velocity(stamp)
        if self.last is not None and stamp-self.last<190_000_000:
            prior=self._prior(stamp)
            # The measurement always retains most of the weight in motion.
            alpha=.90 if np.linalg.norm(self.speed)>8 or np.linalg.norm(prior-cue.xy)>3 else .52
            self.filtered=alpha*cue.xy+(1-alpha)*prior
        else:self.filtered=cue.xy.copy()
        self.last=stamp
        self.confidence=.64+.32*cue.confidence
        self.last_observation=cue
        self.trail.append((stamp,tuple(self.filtered)))
        self._sample_axis(cue,stamp)

    def _match(self,cues,stamp):
        if not cues or self.last is None:return None
        age=(stamp-self.last)*1.e-9
        if age>.52:return None
        expected=self._prior(stamp)
        gate=min(22.,4.2+age*(49.+.73*np.linalg.norm(self.speed)))
        candidates=[]
        for c in cues:
            offset=np.linalg.norm(c.xy-expected)
            if offset>gate:continue
            if c.confidence<(.18 if age<.12 and offset<=3.2 else .64 if offset<6 and age<.25 else .86):continue
            candidates.append((offset-2.*c.confidence,c))
        return min(candidates,key=lambda row:row[0])[1] if candidates else None

    def _acquire(self,cues,stamp,im=None):
        qualifying=[c for c in cues if c.confidence>=.945]
        if im is not None and qualifying:
            retained=[]
            for cue in qualifying:
                # The independent end-face detector already requires
                # housing_valid(...,require_slot=True) and global_evidence.
                # A second colour veto on the unnormalised frame would
                # discard a valid low-light recovery after relighting.
                if cue.source in ('plugged','end_face','cnn_housing','fixture_slot') or (self.last is not None and np.linalg.norm(self.filtered-cue.xy)<7.):
                    retained.append(cue);continue
                if _new_body(im,cue,stamp):retained.append(cue)
            qualifying=retained
        if self.pending and stamp-self.pending[-1][0]>180_000_000:self.pending.clear()
        if not qualifying:return False
        if self.pending:
            gap=(stamp-self.pending[-1][0])*1.e-9
            last=self.pending[-1][1].xy
            nearest=min(qualifying,key=lambda c:np.linalg.norm(c.xy-last))
            if np.linalg.norm(nearest.xy-last)<=min(26.,3.+320.*gap):
                qualifying=[nearest]
            else:self.pending.clear()
        if (not self.pending and len(qualifying)>1 and np.linalg.norm(qualifying[0].xy-qualifying[1].xy)>10
            and qualifying[0].confidence-qualifying[1].confidence<.03):
            return False
        self.pending.append((stamp,qualifying[0]))
        if len(self.pending)<3:return False
        (t0,a),(t1,b),(t2,c)=self.pending
        # A linear trajectory can cross a large part of the frame. Test
        # consistency at the middle timestamp instead of requiring stasis.
        expected=a.xy+(c.xy-a.xy)*((t1-t0)/(t2-t0))
        if np.linalg.norm(b.xy-expected)>5.5:return False
        if self.last is not None and np.linalg.norm(c.xy-self.filtered)>10:
            self.trail.clear()
        self.samples.clear();self.last=None
        self.axis=self.axis_ns=None;self.axis_quality=0.
        for tm,obs in self.pending:self._record(obs,tm)
        self.pending.clear()
        return True

    def _support(self,im,stamp,observed,prior):
        # Optical registration uses only the last *observed* upper shell and
        # face. No template update while coasting. No image outside that
        # footprint is retained as evidence of the target.
        if im is None:return None
        if observed:
            x,y=np.rint(self.filtered).astype(int)
            tile=im[y-4:y+12,x-6:x+7]
            self.flow_template=None;self.flow_xy=None;self.flow_stamp=None
            if tile.shape!=(16,13,3):return None
            gray=cv.cvtColor(tile,cv.COLOR_BGR2GRAY)
            if gray.std()<7 or np.percentile(gray,10)<55:return None
            self.flow_template=gray.copy();self.flow_xy=self.filtered.copy();self.flow_stamp=stamp
            return None
        if self.flow_template is None or stamp-self.last>520_000_000:return None
        x,y=np.rint(prior).astype(int);margin=10
        tile=im[y-4-margin:y+12+margin,x-6-margin:x+7+margin]
        if tile.shape!=(36,33,3):return None
        gray=cv.cvtColor(tile,cv.COLOR_BGR2GRAY)
        response=cv.matchTemplate(gray,self.flow_template,cv.TM_CCOEFF_NORMED)
        _,strength,_,(u,v)=cv.minMaxLoc(response)
        if strength<.79:return None
        patch=gray[v:v+16,u:u+13]
        if np.mean(abs(patch.astype(np.int16)-self.flow_template))>14 or np.percentile(patch,10)<55:return None
        yy,xx=np.ogrid[:response.shape[0],:response.shape[1]]
        if np.max(response[(xx-u)**2+(yy-v)**2>=16])>strength-.08:return None
        pos=np.array([x+u-margin,y+v-margin],float)
        if np.linalg.norm(pos-self.flow_xy)>min(22.,3.+260.*(stamp-self.flow_stamp)*1e-9):return None
        self.flow_xy=pos;self.flow_stamp=stamp;self.flow_score=strength
        return pos

    def update(self,stamp,cues,im=None):
        """Return this frame's real xy or None, plus a separate estimate."""
        stamp=int(stamp)
        if self.stamp is not None:
            if stamp<=self.stamp:return None,None
            if stamp-self.stamp>400_000_000:self.reset()
        self.stamp=stamp
        valid=[x for x in cues if np.isfinite(x.xy).all() and 0<=x.confidence<=1
               and 12<=x.xy[0]<=627 and 224<=x.xy[1]<=466]
        cue=self._match(valid,stamp)
        hull=None
        # A dark reflection can become the strongest local slit for one
        # exposure. Check the previous shape against CURRENT image gradients
        # before allowing a large local jump to overwrite its reference.
        previous=self.housing.last
        if (cue is not None and previous is not None and previous.stamp_ns==self.last
                and stamp-self.last<=100_000_000
                and np.linalg.norm(cue.xy-previous.xy)>=2.7):
            verified=self.housing.follow(im,self._prior(stamp),stamp,local_only=True)
            if (verified is not None and verified.score>=.78
                    and np.linalg.norm(verified.xy-previous.xy)<=1.2
                    and np.linalg.norm(cue.xy-verified.xy)>=2.65):
                # Never manufacture a hole measurement from the contour.
                # A persistent nearby displacement may be admitted on the
                # next exposure, without waiting for a new acquisition.
                close=[p for p in valid if np.linalg.norm(p.xy-verified.xy)<=1.8]
                cue=self._match(close,stamp)
                if cue is None:
                    hull=verified
        if cue is not None:
            self.pending.clear();self._record(cue,stamp)
        elif hull is None and self._acquire(valid,stamp,im):
            cue=self.last_observation
        if self.last is None:return None,None
        age=(stamp-self.last)*1.e-9
        speed=float(np.linalg.norm(self.speed))
        # Keep a clearly marked LAST location through a longer arm occlusion.
        # This is display-only. The control horizon is much shorter.
        if age>6.:
            occluded=False
            if im is not None and age<=15.:
                x,y=np.rint(self.filtered).astype(int)
                patch=im[max(0,y-15):y+12,max(0,x-18):x+19]
                occluded=bool(patch.size and np.mean(patch.mean(axis=2)<90.)>.05)
            if not occluded:
                self.last=None;self.filtered=None;self.trail.clear();self.samples.clear()
                return None,None
        pos=self._prior(stamp)
        # A housing fit is never a hole observation and never refreshes
        # self.last. No registration template is learned during occlusion.
        if cue is not None:
            hull=self.housing.observe(im,cue.xy,self.axis,stamp)
        elif hull is None:
            hull=self.housing.follow(im,pos,stamp)
        support=self._support(im,stamp,cue is not None,pos) if cue is not None or self.housing.reference is None else None
        source=cue.source if cue is not None else 'coast'
        if support is not None:
            pos=.88*support+.12*pos
            source='housing'
        v=self.speed*np.exp(-max(0.,age-.08)/.16)
        confidence=float(self.confidence*np.exp(-age/(.48 if speed>20 else .93)))
        uncertainty=1.3+age*(19.+min(110.,speed*.62))
        if support is not None:
            confidence=max(confidence,.68*self.flow_score)
            uncertainty=min(uncertainty,4.+age*6.)
        if cue is None and hull is not None:
            support=pos=hull.xy.copy()
            source='housing'
            v=hull.velocity.copy()
            confidence=max(.32,.86*hull.score)
            uncertainty=hull.sigma_px
        if cue is None:
            uncertain=bool(self.pending and np.linalg.norm(self.pending[-1][1].xy-pos)>12)
            previous=self.housing.last
            if hull is None and previous is not None and previous.stamp_ns>self.last:
                # Do not spring back to a stale hole after a visual move.
                gap=(stamp-previous.stamp_ns)*1.e-9
                pos=previous.xy+_limit(previous.velocity*_duration(gap),7.)
                v=np.zeros(2)
                uncertain=True
            if age>1.25:
                uncertain=True
                pos=self.filtered.copy() if previous is None else previous.xy.copy()
                v=np.zeros(2)
            if support is None and age>.32 and np.linalg.norm(self.speed)>8:uncertain=True
            if support is None and any(x.confidence>.65 and 13.<np.linalg.norm(x.xy-pos)<76. for x in valid):
                uncertain=True
            if im is not None and support is None:
                x,y=np.rint(pos).astype(int)
                patch=im[y-3:y+11,x-5:x+6]
                # An unchanged open field where the charger used to be is
                # evidence of displacement, not an arm hiding the same pose.
                if patch.size:
                    # A plain unoccluded patch with no aperture is a lost
                    # target. The last position may still be shown in grey.
                    shell=patch[8:]
                    hidden=np.mean(patch[:7].mean(2)<95.)>.08
                    if patch.mean(2).std()<3.5:uncertain=True
                    if not hidden and (age>.20 or
                            (np.percentile(patch,10)>153 and patch.std()<12)):
                        uncertain=True
                    if age>.20 and (np.median(shell)<88. or np.mean(np.ptp(shell,axis=2)>35)>.6):
                        uncertain=True
            if uncertain:
                confidence=min(confidence,.16);uncertainty=max(uncertainty,28.)
                source='last'
        if not (12<=pos[0]<=627 and 224<=pos[1]<=466):return None,None
        history=tuple(p for t,p in self.trail if stamp-t<=1_000_000_000)
        axis_age=(stamp-self.axis_ns)*1e-9 if self.axis_ns is not None else float('inf')
        axis=self.axis.copy() if self.axis is not None and axis_age<.50 else None
        axis_conf=float(self.axis_quality*np.exp(-axis_age/.28)) if axis is not None else 0.
        contour=hull if source!='last' else None
        consistency=.46 if cue is None and contour is not None else self._motion_consistency()
        forecast=Forecast(pos.copy(),v.copy(),confidence,float(uncertainty),
                          self.last,stamp,cue is not None,source,axis,axis_conf,history,consistency,
                          None if self.housing.last is None else self.housing.last.stamp_ns,
                          None if contour is None else contour.outline.copy(),
                          0. if contour is None else contour.score)
        return (None if cue is None else cue.xy.copy()),forecast
