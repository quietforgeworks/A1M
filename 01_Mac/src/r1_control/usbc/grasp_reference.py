"""Per-grasp wrist registration from independent finger and sleeve outlines.

The two local anchors are derived from the first engaged portions of the
26-Dec manual approaches, before the socket hides the metal. Units mm at
the hand and native pixels in the image. Do not re-fit while pressing.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, replace
import numpy as np

@dataclass(frozen=True)
class HandFit:
    stamp:int
    xyz:np.ndarray
    jaw:np.ndarray
    sleeve:np.ndarray
    blend:float
    confidence:float
    paired_group:str = ''


@dataclass(frozen=True)
class GripAnchor:
    name: str
    shoulder_above_pad: float
    top_above_pad: float
    shoulder_x: float
    jaw_y: float
    lip_length: float
    tool_xyz: tuple[float, float, float]


# Two independent hand settings, observed on Dec 28 with the lateral mount.
# Each dwell contributes one median, irrespective of its frame count.
# Tool coordinates use the same near-marker convention as geometry_usb.
SHORT = GripAnchor('short', 34.42, -77.64, 898.13, 443.78, 32.0, (149.901,-2.753,3.792))
LONG = GripAnchor('long', 69.49, -32.46, 899.86, 439.88, 28.8, (155.827,-3.124,4.433))


def paired_lip_length(blend):
    """Projected exposed length in the native image, only a wall-search prior."""
    return SHORT.lip_length + (LONG.lip_length - SHORT.lip_length)*blend


def _registered_tip(fit, old, pixel, cfg):
    """Compare the measured lip and the finger model in the *same* depth plane."""
    from .plug_model import _centres

    projected = _centres(pixel, (1080,1920), cfg)
    moved = _centres(pixel, (1080,1920), dict(cfg, tip_cross_mm=float(fit.xyz[2])))
    if projected is None or moved is None:
        return None
    # Preserve the actual measured residual of the exposed metal end. The
    # shoulder prediction supplies only the local change of ray intersection.
    ray_xy = old[:2] + moved[0] - projected[0]
    mismatch = ray_xy - fit.xyz[:2]
    bounds = np.array([1.65, .70, 2.0])
    if not np.isfinite(mismatch).all() or np.any(np.abs(mismatch) > 2*bounds[:2]):
        return None
    weight = 1. / (1. + float(np.sum((mismatch / bounds[:2])**2)))
    estimate = np.r_[ray_xy + weight*(fit.xyz[:2]-ray_xy), fit.xyz[2]]
    # Use the same innovation envelope as the existing recovered-grasp path.
    # A shorter predicted extension must never request extra axial travel.
    delta = estimate-old
    delta[0] = max(0.,delta[0])
    scale = max(1.,float(np.max(np.abs(delta)/bounds)))
    corrected = old + delta/scale
    return replace(fit, xyz=corrected), estimate, mismatch


def paired_fit(points, stamp):
    """Fit both sleeve ends in the measured finger frame, then reproject the tip."""
    jx,jy,hx,hy,tx,ty,width,quality,jaw = points
    if not (np.isfinite(points).all() and 883. <= jx <= 903. and 432. <= jy <= 455.
            and .65 <= quality <= 1. and .70 <= jaw <= 1. and abs(hx-tx) < 13.
            and 26. <= hy <= 76. and -93. <= ty <= -24.):
        return None
    lower = (hy-SHORT.shoulder_above_pad)/(LONG.shoulder_above_pad-SHORT.shoulder_above_pad)
    upper = (ty-SHORT.top_above_pad)/(LONG.top_above_pad-SHORT.top_above_pad)
    blend = float(np.clip(.65*lower+.35*upper, 0., 1.))
    # A shortened sleeve or inconsistent top/shoulder cannot be explained by
    # translating the fingers. Require both silhouettes to support this fit.
    if (abs(lower-upper) > .24 or not 104.-10.*blend <= hy-ty <= 121.-11.*blend
            or not 34.+3.*blend <= width <= 41.+4.*blend):
        return None
    x_at_pad = hx - hy*(hx-tx)/(hy-ty)
    if abs(x_at_pad) > 7.5:
        return None

    def between(a, b):
        return a + blend*(b-a)

    shoulder_y = between(SHORT.shoulder_above_pad, LONG.shoulder_above_pad)
    top_y = between(SHORT.top_above_pad, LONG.top_above_pad)
    shoulder_x = between(SHORT.shoulder_x, LONG.shoulder_x)
    jaw_y = between(SHORT.jaw_y, LONG.jaw_y)
    extension = .65*(hy-shoulder_y) + .35*(ty-top_y)
    xyz = between(np.array(SHORT.tool_xyz), np.array(LONG.tool_xyz)) + [
        .175*extension,
        .125*(jx+hx-shoulder_x),
        .11*(jy-jaw_y),
    ]
    group = SHORT.name if hy <= 43. else LONG.name if hy >= 60. else 'intermediate'
    return HandFit(int(stamp), xyz, np.array([jx,jy]), np.array([hx,hy,tx,ty]),
                   blend, float(min(quality,jaw)), group)

def landmarks(obs):
    if (obs is None or not obs.shoulder_observed or getattr(obs,'bright_transition',False)
        or getattr(obs,'confidence',0.)<.65 or getattr(obs,'jaw_confidence',0.)<.70
        or not 33.<obs.width_px<48. or not abs(obs.tilt_deg)<4.8):return None
    pts=[getattr(obs,k,None) for k in ('jaw_center_px','jaw_left_px','jaw_right_px','shoulder','top')]
    if any(x is None or np.shape(x)!=(2,) for x in pts):return None
    if not np.isfinite(pts).all():return None
    j,l,r,s,t=map(np.asarray,pts)
    if (not 90.<np.linalg.norm(r-l)<103. or abs(r[1]-l[1])>6.
        or np.linalg.norm((l+r)*.5-j)>1.
        or not 419.<j[1]<465.):return None
    # Registration is in the gripper, not at a fixed row in a camera image.
    h=s-j;u=t-j
    if j[0] <= 908.:
        points = np.r_[j,h,u,obs.width_px,obs.confidence,obs.jaw_confidence]
        return points if paired_fit(points,0) is not None else None
    if j[0] >= 956.:return None
    if not (47.<=h[1]<=84. and -59.<=u[1]<=-11.):return None
    # A tilted connector can cross the jaw correctly even though one
    # endpoint is far from the centre. Test its measured axis at the pad.
    if abs(h[0])>6. or abs(u[0])>7.:
        slope=(h[0]-u[0])/(h[1]-u[1])
        if (abs(h[0]-h[1]*slope)>2.8 or abs(slope)>.18
            or getattr(obs,'wall_rms_px',np.inf)>.50
            or getattr(obs,'support',0)<12 or obs.jaw_confidence<.78):return None
    return np.r_[j,h,u,obs.width_px,obs.confidence,obs.jaw_confidence]

def _overhang(hy,ty,width,quality,jaw):
    # The sleeve top is a rounded transition. The short projection
    # recorded in 105939/105948 is ~4.9 px shorter than guide A at the
    # same measured shoulder. Use the projected shoulder as the independent
    # coordinate. Taper the correction out before guide B, never extrapolate.
    low=(hy-53.35)/25.20
    high=(ty+52.58)/33.81
    if (quality>=.70 and jaw>=.72 and 37.0<=width<=43.5
        and 49.5<=hy<64. and -53.<=ty<=-34. and 98.5<=hy-ty<=105.):
        delta=np.clip((high-low-.06)*33.81,0.,4.9)
        ty-=delta*np.clip((64.-hy)/5.,0.,1.)
        high=(ty+52.58)/33.81
    if abs(low-high)>.16:return None
    return float(np.clip(.55*low+.45*high,0.,1.)),ty


def _tip_shift(hx,hy,tx,ty,a):
    # Forward project the measured axis from the shoulder to the lip.
    # Retain the two taught zero-angle offsets inside a pixel of jitter.
    delta=hx-tx-(1.19-1.68*a)
    extension=(30.-3.7*a)/(hy-ty)
    return float(np.clip(np.sign(delta)*max(0.,abs(delta)-1.)*extension,-3.5,3.5))


def predict(points,stamp):
    """Interpolate only inside the band independently supported by both ends."""
    jx,jy,hx,hy,tx,ty,width,quality,jaw=points
    if jx <= 908.:
        return paired_fit(points,stamp) if np.isfinite(points).all() else None
    if not np.isfinite(points).all() or not (47.<=hy<=84. and -59.<=ty<=-11.):return None
    projected=_overhang(hy,ty,width,quality,jaw)
    if projected is None:return None
    a,upper=projected
    at=lambda u,v:float(u+(v-u)*a)
    if abs(hy-upper-at(105.93,97.32))>4.2 or abs(width-at(40.,42.4))>4.4:return None
    # Optical anchors refer to a REGISTERED aperture. The local offset of
    # the port is applied to the marker model only, never to these values.
    # Vertical drift of both finger corners mainly changes apparent Z, not
    # extension. The sleeve's relative translation handles changes in grasp.
    z=at(4.26,6.92)+at(.130,.108)*np.clip(jy-at(441.,449.6),-9.,6.)
    z=float(np.clip(z,at(3.0,6.25),at(5.05,7.65)))
    y=at(-.17,2.15)+(jx-at(923.05,941.50))*.130
    y+=.105*(hx-at(.88,.05)+_tip_shift(hx,hy,tx,ty,a))
    x=at(152.50,156.57)+.175*(.65*(hy-at(53.35,78.55))+.35*(upper-at(-52.58,-18.77)))
    if not (149.<x<159. and abs(y)<=3.9):return None
    return HandFit(int(stamp),np.array([x,y,z]),np.array([jx,jy]),
                   np.array([hx,hy,tx,ty]),a,float(min(quality,jaw)))

class GraspReference:
    def __init__(self):
        self.rows=deque(maxlen=5);self.last=0;self.initial=None;self.current=None
        self.cam=None;self.generation=None;self.last_applied=0
        self.paint=deque(maxlen=5)
    def observe(self,s,now):
        frame=getattr(s,'wrist',None)
        stamp=int(getattr(frame,'ns',0) or 0)
        if stamp<=self.last:return
        self.last=stamp
        key=getattr(frame,'generation',0)
        if self.cam is not s.cam or self.generation!=key:
            self.rows.clear();self.paint.clear()
            if self.initial is not None:return
            self.cam=s.cam;self.generation=key
        seat=getattr(s,'seat',None)
        if (not 0<=now-stamp<230_000_000 or not 0<=frame.age<.23 or
            (seat is not None and (seat.stamp!=stamp or seat.obstructed or
                                    seat.hidden or seat.seated or seat.entering))):
            self.rows.clear();self.paint.clear();return
        pts=landmarks(getattr(s,'sleeve',None))
        if pts is None:return
        self.rows.append((stamp,pts))
        if self.initial is None and pts[0]<=908. and pts[3]<43.:
            from .fixed_grip import paint_features
            self.paint.append((stamp,paint_features(s)))
    def fit(self,now):
        selected=[row for stamp,row in self.rows if 0<=now-stamp<290_000_000]
        if len(selected)<3 or not 0<=now-self.rows[-1][0]<160_000_000:return None
        a=np.array(selected)
        mid=np.median(a,axis=0)
        support=np.all(abs(a[:,:6]-mid[:6])<=[1.8,2.2,1.35,1.8,1.35,1.8],axis=1)
        if support.sum()<3 or not support[-1]:return None
        return predict(np.median(a[support],axis=0),self.rows[-1][0])

    def establish(self,cfg,now,log):
        f=self.fit(now)
        if f is None:return False
        # The independently detected free metal end must be consistent.
        from .geometry_usb import grip_sample
        v=f.jaw[1]+f.sleeve[1]+30.-3.7*f.blend
        u=f.jaw[0]+f.sleeve[0]-.5-.5*f.blend+_tip_shift(*f.sleeve,f.blend)
        if f.paired_group:
            length = paired_lip_length(f.blend)
            hx,hy,tx,ty = f.sleeve
            u = f.jaw[0] + hx + (hx-tx)*length/(hy-ty)
            v = f.jaw[1] + hy + length
        prior=grip_sample([u,v],(1080,1920),cfg)
        old=np.array([cfg['tip_mm'],cfg['tip_side_mm'],cfg['tip_cross_mm']])
        if (prior is None or not np.isfinite(old).all()
            or np.any(abs(prior-old[:2])>[1.65,.70])):return False
        if f.paired_group:
            registered = _registered_tip(f, old, np.array([u,v]), cfg)
            if registered is None:
                return False
            f, optical, mismatch = registered
            log('paired_grasp_estimate',stamp=f.stamp,group=f.paired_group,blend=f.blend,
                optical_mm=optical,ray_minus_hand_mm=mismatch,measured_mm=old,applied_mm=f.xyz)
        return self.set_reference(cfg,f,old,log,'measured_tip')

    def establish_from_sleeve(self,cfg,now,log):
        """Use the calibrated grip family when the distal highlight is unreliable."""
        f=self.fit(now)
        if f is None or f.paired_group=='intermediate' or f.confidence<.82 or len(self.rows)<4:return False
        recent=np.asarray([points for stamp,points in self.rows if 0<=now-stamp<210_000_000])
        if len(recent)<4 or np.max(np.ptp(recent[:,2:6],axis=0))>1.6:return False
        old=np.array([cfg['tip_mm'],cfg['tip_side_mm'],cfg['tip_cross_mm']])
        # A different fallback used to move the stored tool origin by ~4.7 mm
        # on the same short grip when the socket merged with the metal lip.
        if self.paint and f.paired_group=='short' and self.paint[-1][0]==f.stamp:
            rows=[v for t,v in self.paint if v is not None and 0<=now-t<210_000_000]
            if (len(rows)>=3 and self.paint[-1][1] is not None
                    and np.all(np.ptp(rows,axis=0)<=[2.,2.5,5.])):
                from .fixed_grip import projected_lip
                from .plug_model import _centres
                pixel=projected_lip(f,np.median(rows,axis=0))
                ray=None if pixel is None else _centres(pixel,(1080,1920),cfg)
                if ray is not None:
                    prior=np.r_[ray[0],old[2]]
                    aligned=_registered_tip(f,prior,pixel,cfg)
                    if aligned is not None and aligned[0].xyz[0]>=f.xyz[0]:
                        f,_,_=aligned
                        cfg['_marked_grip']=True
                        log('marked_grip_estimate',stamp=f.stamp,observations=len(rows),
                            projected_px=pixel,estimated_mm=f.xyz)
                        return self.set_reference(cfg,f,old,log,'marked_sleeve')
        return self.set_reference(cfg,f,old,log,'jaw_sleeve')

    def set_reference(self,cfg,f,old,log,source):
        cfg['tip_mm'],cfg['tip_side_mm'],cfg['tip_cross_mm']=f.xyz.tolist()
        self.initial=self.current=f
        self.last_applied=f.stamp
        cfg['_grasp_model']=True
        cfg['_grasp_blend']=f.blend
        cfg['_grasp_jaw']=f.jaw.tolist()
        cfg['_grasp_shoulder']=(f.jaw+f.sleeve[:2]).tolist()
        if f.paired_group:
            cfg['_paired_grip'] = f.paired_group
            source = 'paired_' + f.paired_group + '_' + source
        else:
            cfg.pop('_paired_grip',None)
        log('manual_registration',jaw=f.jaw,sleeve=f.sleeve,confidence=f.confidence,
            blend=f.blend,nominal=old,tip=f.xyz,source=source)
        return True

    def correct(self,cfg,estimate,now,log):
        """Compensate camera-to-hand change only between free-space paths.
        SlipTracker has already measured actual motion relative to the jaw.
        """
        if self.initial is None:return estimate
        f=self.fit(now)
        if (f is not None and f.stamp>self.last_applied and bool(f.paired_group)==bool(self.initial.paired_group)
            and abs(f.blend-self.initial.blend)<.12):
            current=self.current
            change=f.jaw-current.jaw
            if np.any(abs(change)>[.8,1.15]) and np.all(abs(f.jaw-self.initial.jaw)<[13.,15.]):
                # Absolute deltas from the original reference, no integration.
                a=self.initial.blend
                dz=float((f.jaw[1]-self.initial.jaw[1])*(.13-.022*a))
                if f.paired_group:
                    cross = float(self.initial.xyz[2] + np.clip(.11*(f.jaw[1]-self.initial.jaw[1]),-.5,.5))
                else:
                    cross=float(np.clip(self.initial.xyz[2]+dz,3.+3.25*a,5.05+2.60*a))
                cfg['tip_cross_mm']=cross
                self.current=f
                cfg['_grasp_jaw']=f.jaw.tolist()
                log('hand_projection',jaw=f.jaw,cross=cross,shift_px=change)
            self.last_applied=f.stamp
        out=np.asarray(estimate,float).copy()
        out[1]+=(self.current.jaw[0]-self.initial.jaw[0])*.13
        return out

