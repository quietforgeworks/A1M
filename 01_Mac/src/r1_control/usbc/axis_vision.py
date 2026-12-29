"""Pre-contact optical residuals in the live socket axes, millimetres.

No motion, no feedback collection and no release or insertion decisions.
Project the rim in its *own* plane and the exposed lip on the wrist tool.
The printed marks supply registration, not an invented aperture boundary.
Positive means tip minus port, exactly as in alignment.errors().
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import math
import numpy as np
import cv2 as cv
from .alignment import axes
from .geometry_usb import camera, grip_sample, tip_pose
from .plug_axis import plug_rotation
import wrist


@dataclass(frozen=True)
class AxisObservation:
    error_mm: float | None = None
    confidence: float = 0.
    sigma_mm: float | None = None
    source: str = 'unavailable'
    rim_offset_mm: float | None = None
    tip_adjustment_mm: float | None = None
    support: int = 0


@dataclass(frozen=True)
class AxisEvidence:
    long: AxisObservation = AxisObservation()
    short: AxisObservation = AxisObservation()
    stamp_ns: int = 0
    reason: str = ''
    frames: int = 0

    def as_dict(self):
        return asdict(self)


# Scale is in millimetres at the calibrated charger plane. The image grid
# is sampled using the full lens model, not an affine pixels-per-mm factor.
_LONG=np.linspace(-6.5,6.5,105)
_SHORT=np.linspace(-4.,4.,65)
_PLANE=np.stack(np.meshgrid(_LONG,_SHORT,indexing='ij'),axis=2).reshape(-1,2)
_ZERO=np.zeros(3)
_INDEX=np.arange(len(_LONG))


def _image_points(C,K,points):
    local=(np.asarray(points)-C[:3,3])@C[:3,:3]
    if not np.isfinite(local).all() or local[:,2].min()<=30.:return None
    return cv.projectPoints(local,_ZERO,_ZERO,K,wrist.D)[0].reshape(-1,2)


def _sample_rim(im,C,K,center,basis):
    uv=_image_points(C,K,center+_PLANE@basis[:,:2].T)
    if uv is None or uv.min()<3 or np.max(uv[:,0])>im.shape[1]-4 or np.max(uv[:,1])>im.shape[0]-4:
        return None
    uv=uv.reshape(len(_LONG),len(_SHORT),2)
    # A highly foreshortened axis cannot support millimetre alignment.
    u=uv[52,32]
    scales=np.linalg.norm(np.stack((uv[60,32],uv[52,40]))-u,axis=1)
    if np.any(scales<3.6) or np.any(scales>14.):return None
    bgr=cv.remap(im,uv.astype(np.float32),None,cv.INTER_LINEAR)
    gray=cv.GaussianBlur(cv.cvtColor(bgr,cv.COLOR_BGR2GRAY),(5,5),.95).astype(float)
    return gray,uv,scales


def _reference_lip(cfg,K):
    # Predict only the lip row at the current measured extension. It is
    # used to mask occlusion and compare a measured sleeve centreline.
    a=wrist.A
    teach=cfg['entrance_reference']
    p=np.array(teach['center_mm'],float)
    p[2]+=.5*cfg['plug_width_mm']
    p[0]-=143.3
    q=p.copy()
    q[:2]+=[cfg['tip_mm']-teach['center_mm'][0],cfg['tip_side_mm']-teach['center_mm'][1]]
    uv=_image_points(a,K,np.array([p,q]))
    if uv is None:return None
    return np.asarray(teach['lip_px'],float)+uv[1]-uv[0]


def _tool_observation(shot,K,cfg,R,basis):
    sleeve=getattr(shot,'sleeve',None)
    if (sleeve is None or not sleeve.shoulder_observed or getattr(sleeve,'bright_transition',False)
            or not np.isfinite([sleeve.confidence,sleeve.wall_rms_px,sleeve.tilt_deg]).all()
            or sleeve.confidence<.65
            or sleeve.wall_rms_px>1. or sleeve.support<9 or abs(sleeve.tilt_deg)>5.):
        return None
    shoulder=np.asarray(sleeve.shoulder,float)
    top=np.asarray(sleeve.top,float)
    if (shoulder.shape!=(2,) or top.shape!=(2,) or not np.isfinite([shoulder,top]).all()
            or not 80.<shoulder[1]-top[1]<153.):return None
    ref=_reference_lip(cfg,K)
    fitted=cfg.get('_grasp_model',False)
    if fitted:
        # The observed front edge is distinct from the hidden section centre.
        # Use the shoulder only as a mask prior for measuring the walls.
        if cfg.get('_paired_grip'):
            from .grasp_reference import paired_lip_length
            length = paired_lip_length(cfg['_grasp_blend'])
            ref = shoulder + (shoulder-top)*(length/(shoulder[1]-top[1]))
        else:
            ref=shoulder+np.array([0.,30.-3.7*cfg['_grasp_blend']])
    if ref is None or not 17.<ref[1]-shoulder[1]<52.:
        return None
    slope=float((shoulder[0]-top[0])/(shoulder[1]-top[1]))
    pin=shoulder[0]+slope*(ref[1]-shoulder[1])
    if not np.isfinite(pin) or abs(ref[0]-pin)>7.:return None
    h=getattr(shot,'held',None)
    lip=None
    if h is not None and getattr(h,'confidence',0.)>=.62:
        p=np.asarray(h[1],float)
        # A tip detector can snap to the dark lower port instead of metal.
        # The lip must agree with the measured extension and sleeve axis.
        if (p.shape==(2,) and np.isfinite(p).all() and
                22.<p[1]-shoulder[1]<45. and abs(p[1]-ref[1])<=5.2 and
                abs(p[0]-pin)<=2.0):
            lip=p
    if lip is None:
        # A sleeve alone can constrain the lateral coordinate only. Its
        # projected length cannot measure the hidden metal or penetration.
        s=getattr(shot,'seat',None)
        if not s or s.shadow<=.10 or s.separation<=.64:return None
        point=np.array([pin,ref[1]])
        confidence=min(.78,float(sleeve.confidence)*.88)
        source='sleeve'
    else:
        point=lip
        confidence=min(float(h.confidence),float(sleeve.confidence))
        source='lip'
    xy=grip_sample(point,shot.wrist.image.shape,cfg)
    if xy is None or not np.isfinite(xy).all():return None
    delta=xy-np.array([cfg['tip_mm'],cfg['tip_side_mm']])
    if fitted or cfg.get('_fixed_tip'):
        # The jaw-relative fit already includes the visible lip and sleeve.
        # Applying the legacy fixed-Z hand offset here a second time is wrong.
        delta=np.zeros(2)
    if abs(delta[1])>.75 or abs(delta[0])>1.3:return None
    if source=='sleeve':delta[0]=0.
    adjust=basis[:,:2].T@(R[:,:2]@delta)
    # One unobservable grip dimension (tool Z) stays at its calibrated
    # value. Do not treat recovered motion on that axis as independently
    # observed. It contributes to the uncertainty in the long direction.
    mask_end=max(ref[1],lip[1]) if lip is not None else ref[1]
    return np.asarray(adjust),source,confidence,float(pin),float(mask_end),slope


def _edges(gray,uv,guard):
    """Measure the axis across the slit from paired side edges.

    Scores combine edge contrast, support and residual consistency.
    Neither the predicted centre nor a missing edge provides a vote.
    """
    pin,mask_end,slope=guard
    # Reject pixels occupied by the connector, before measuring a rim.
    covered=(uv[:,:,1]<mask_end+1.8)&(abs(uv[:,:,0]-pin-(uv[:,:,1]-mask_end)*slope)<11.)
    gradient=(gray[:,4:]-gray[:,:-4])*.5
    a=10+np.argmax(-gradient[:,8:29],axis=1)
    b=34+np.argmax(gradient[:,32:53],axis=1)
    v1=-gradient[_INDEX,a-2];v2=gradient[_INDEX,b-2]
    span=(b-a)*.125
    # The centre tongue may be lighter than the two visible dark valleys.
    bg=np.minimum(np.median(gray[:,:7],axis=1),np.median(gray[:,-7:],axis=1))
    left=gray[_INDEX,a+3];right=gray[_INDEX,b-3]
    ok=((abs(_LONG)<4.5)&(span>=1.55)&(span<=3.65)&(v1>=6.)&(v2>=6.)&
        (bg>=44)&(left<bg*.66)&(right<bg*.66)&
        ~covered[_INDEX,a]&~covered[_INDEX,b]&
        ~covered[_INDEX,a+3]&~covered[_INDEX,b-3])
    # Keep a connected strip. A coincidental edge pair on two different
    # objects should not be counted as an observed slit.
    ids=np.flatnonzero(ok)
    if len(ids)<5:return None
    runs=np.split(ids,np.flatnonzero(np.diff(ids)>2)+1)
    j=max(runs,key=len)
    if len(j)<5 or _LONG[j[-1]]-_LONG[j[0]]<.5:return None
    def peak(sign,chosen):
        x=chosen[j]
        r=sign*gradient
        u,v,w=r[j,x-3],r[j,x-2],r[j,x-1]
        shift=np.clip(.5*(u-w)/np.minimum(u+w-2.*v,-1.e-6),-.5,.5)
        return _SHORT[x]+shift*.125
    first,last=peak(-1.,a),peak(1.,b)
    center=.5*(first+last)
    spread=float(np.ptp(center))
    observed=float(np.median(center))
    width=float(np.median(last-first))
    # The two semicircular caps taper, but their midlines must agree
    # with the straight walls. Only exclude width changes at those caps.
    straight=abs(_LONG[j])<=2.65
    if (spread>.55 or abs(observed)>1.15 or
        np.count_nonzero(straight)<4 or np.ptp((last-first)[straight])>1.):return None
    # A clipped horizontal end of the metal is not a pair of slot walls.
    if width<1.65 or width>3.6:return None
    return observed,spread,len(j),covered


def _ends(gray,covered,short_mid):
    # A truly visible front and back termination are needed to get an
    # independent longitudinal centre. A single visible end can only
    # corroborate the marked reference. Do not invent a hidden end.
    across=np.abs(_SHORT-short_mid)<.92
    valley=np.percentile(gray[:,across],32,axis=1)
    derivative=np.gradient(valley)
    measured=[]
    for direction in (-1.,1.):
        zone=np.flatnonzero((_LONG*direction>2.2)&(_LONG*direction<5.5))
        index=int(zone[np.argmax(direction*derivative[zone])])
        out=index+int(direction*6)
        inside=index-int(direction*5)
        if (direction*derivative[index]<4. or valley[out]<48. or
                valley[out]-valley[inside]<24. or
                covered[index-2:index+3,across].mean()>.12 or
                covered[inside,across].mean()>.12):
            continue
        measured.append(float(_LONG[index]))
    return measured


def _measurement(value,conf,sigma,source,offset,change,support):
    if not np.isfinite([value,conf,sigma,offset,change]).all():return AxisObservation()
    return AxisObservation(float(value),float(np.clip(conf,0.,.98)),float(sigma),source,
                           float(offset),float(change),int(support))


def measure_axes(shot,q_deg,target,cfg,now_ns):
    """Latest synchronized feedback angles in degrees, timestamp in host ns."""
    stamp=int(getattr(getattr(shot,'wrist',None),'ns',0) or 0)
    def fail(reason):return AxisEvidence(stamp_ns=stamp,reason=reason)
    if (not 0<stamp<=now_ns or now_ns-stamp>=250_000_000 or
            not 0<=getattr(shot.wrist,'age',0.)<.25):return fail('stale')
    image=getattr(shot.wrist,'image',None)
    if not isinstance(image,np.ndarray) or image.shape!=(1080,1920,3):return fail('image')
    f=getattr(shot,'face',None)
    s=getattr(shot,'seat',None)
    if (f is None or target is None or getattr(f,'recenter_only',False) or
            getattr(target,'recenter_only',False) or getattr(shot,'occupied',False)
            or getattr(f,'plugged',False) or getattr(f,'radius',0.)>.65
            or getattr(f,'measured_marks',0)<2):
        return fail('no_metric_face')
    if (not s or s.stamp!=stamp or s.hidden or s.obstructed or s.entering or s.seated
            or not np.isfinite([s.shadow,s.side,s.separation,s.span]).all()):
        return fail('no_exposed_plug')
    q=np.asarray(q_deg,float)
    if q.shape!=(7,) or not np.isfinite(q).all():return fail('unpaired_pose')
    edge=np.asarray(getattr(f,'edge',None),float)
    if edge.shape!=(2,2) or not np.isfinite(edge).all():return fail('unpaired_marks')
    fr=axes(target)
    if not np.isfinite(fr).all():return fail('invalid_plane')
    p,R=tip_pose(q,cfg)
    raw=fr.T@(p-target.xyz)
    plug=plug_rotation(R,cfg)
    if (not np.isfinite(raw).all() or not .85<raw[2]<18. or np.linalg.norm(raw[:2])>8.
            or float(-fr[:,2]@plug[:,0])<.992 or abs(float(fr[:,0]@plug[:,2]))<.98):
        return fail('out_of_range')
    C,K=camera(q,image.shape)
    UV=_image_points(C,K,target.points[:4])
    if UV is None:return fail('projection')
    lower=UV[:2] if UV[:2,1].sum()>UV[2:,1].sum() else UV[2:]
    dif=np.linalg.norm(lower[np.argsort(lower[:,0])]-edge[np.argsort(edge[:,0])],axis=1)
    if (np.max(dif)>2.5 or not 115.<np.linalg.norm(edge[1]-edge[0])<230.):
        return fail('mark_mismatch')
    # grip_sample is in the actual gripper frame, even when the active
    # connector orientation includes a per-grasp angular correction.
    tool=_tool_observation(shot,K,cfg,R,fr)
    if tool is None:return fail('no_sleeve')
    adjust,source,score,pin,mask_end,slope=tool
    grid=_sample_rim(image,C,K,target.xyz,fr)
    if grid is None:return fail('oblique')
    gray,uv,scale=grid
    walls=_edges(gray,uv,(pin,mask_end,slope))
    if walls is None:return fail('no_paired_slit_walls')
    mid,spread,n,occluded=walls
    short_sigma=math.hypot((.85+float(np.max(dif))*.5)/scale[1],.14 if source=='sleeve' else .08)
    short_sigma=math.hypot(short_sigma,spread*.45)
    conf=min(.96,.45+.52*score,.70+.015*n)-min(.2,spread*.22)
    short=_measurement(raw[1]+adjust[1]-mid,conf,short_sigma,source+'+slot_walls',
                       mid,adjust[1],n)
    ends=_ends(gray,occluded,mid)
    if not ends:return fail('no_slot_termination')
    long=AxisObservation()
    if len(ends)==2 and 5.8<=ends[1]-ends[0]<=9.6:
        offset=float(np.mean(ends))
        if abs(offset)<=1.0:
            sigma=math.hypot(1.15/scale[0],.21)
            long=_measurement(raw[0]+adjust[0]-offset,min(.88,.52+.36*score),
                              sigma,source+'+slot_ends',offset,adjust[0],2)
    elif len(ends)==1 and 2.9<=abs(ends[0])<=4.9:
        # The near pair is registered to the fused frame, so this is
        # correlated evidence only. A half-visible rim does not set a new
        # centre or replace the other endpoint.
        long=_measurement(raw[0]+adjust[0],min(.60,.42+.20*score),.45,
                          source+'+registered_pair',0.,adjust[0],1)
    return AxisEvidence(long,short,stamp,'',1)


def combine_axes(entries,now_ns):
    """Fuse only fresh, unambiguous views. Newest exposure required per axis."""
    entries=tuple(entries)[-3:]
    if not entries or any(not isinstance(e,AxisEvidence) for e in entries):
        return AxisEvidence(reason='missing')
    stamp=entries[-1].stamp_ns
    ts=[e.stamp_ns for e in entries]
    if (len(ts)<2 or not 0<ts[0]<=stamp<=now_ns or
        any(b<=a for a,b in zip(ts,ts[1:])) or stamp-ts[0]>350_000_000 or
        now_ns-stamp>=250_000_000):
        return AxisEvidence(stamp_ns=stamp,reason='inconsistent_exposures')
    def combine(key):
        observations=[getattr(e,key) for e in entries]
        newest=observations[-1]
        if newest.error_mm is None:return AxisObservation()
        usable=[v for v in observations if v.error_mm is not None and v.source==newest.source]
        if len(usable)<2:return AxisObservation()
        if any(v.sigma_mm is None or not np.isfinite([v.error_mm,v.sigma_mm,v.confidence]).all()
               or v.sigma_mm<=0 or not 0<v.confidence<=1. for v in usable):return AxisObservation()
        y=np.array([v.error_mm for v in usable])
        if np.ptp(y)>(.35 if key=='long' else .24):return AxisObservation()
        sigma=math.hypot(max(v.sigma_mm for v in usable),float(np.std(y)))
        return _measurement(np.median(y),min(v.confidence for v in usable),sigma,
             newest.source,np.median([v.rim_offset_mm or 0. for v in usable]),
             np.median([v.tip_adjustment_mm or 0. for v in usable]),len(usable))
    return AxisEvidence(combine('long'),combine('short'),stamp,'',len(entries))
