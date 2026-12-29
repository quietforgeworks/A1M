"""Relative cable slip using the sleeve in the fixed wrist camera and jaw feedback.

The reference is the first stable grip. Occlusion never implies separation.
All displacements are cumulative in the tool plane. No motor writes.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import math
import numpy as np
import cv2 as cv
import wrist
from .upper_sleeve import measured_top, measured_sides, paired_corners, CornerRegistration

@dataclass(frozen=True)
class Slip:
    status:str
    axial_mm:float=0.
    lateral_mm:float=0.
    confidence:float=0.
    rotation_deg:float=0.
    opening_delta:float=0.
    stamp_ns:int=0
    source:str='none'

def _metric(points):
    # Intersect both visible sleeve edges with the taught tool-facing surface.
    K=wrist.K.copy();K[:2]*=3.
    A=wrist.A
    rays=cv.undistortPoints(np.asarray(points,float).reshape(-1,1,2),K,wrist.D).reshape(-1,2)
    rays=np.c_[rays,np.ones(len(rays))]@A[:3,:3].T
    if np.any(np.abs(rays[:,2])<.08):return None
    return (A[:3,3]+rays*((3.08+8.25/2.-A[2,3])/rays[:,2:]))[:,:2]


def _finger_frame(sleeve):
    confidence=getattr(sleeve,'jaw_confidence',0.)
    if not .67<=confidence<=1.:return None
    l=getattr(sleeve,'jaw_left_px',None);r=getattr(sleeve,'jaw_right_px',None)
    if l is None or r is None:return None
    a,b=np.asarray(l,float),np.asarray(r,float)
    if a.shape!=(2,) or b.shape!=(2,) or not np.isfinite([a,b]).all():return None
    d=b-a;span=math.hypot(*d)
    if not 88.<span<119. or abs(d[1])>6.:return None
    return (a+b)*.5,span,math.atan2(d[1],d[0])

class SlipTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.pending_reason=None
        self.window=deque(maxlen=3)
        self.reference=None
        self.jaw_anchor=None
        self.local_corners=False
        self.corner_map=CornerRegistration()
        self._corner_camera=None
        self.anchor_samples=deque(maxlen=3)
        self.jaw_offset_px=0.
        self.registered_shoulder_px=None
        self.registration_stamp_ns=-1
        self._pixel_frame=None
        self.allow_reference=True
        self.last_translation=(0.,0.)
        self.prev=Slip('initializing')
        self.last_stamp=-1
        self.opening=None
        self.jaw_count=0
        self.jaw_stamp=-1

    def _unknown(self,stamp,name='unknown'):
        self.prev=Slip(name,self.prev.axial_mm,self.prev.lateral_mm,0.,
                       self.prev.rotation_deg,self.prev.opening_delta,stamp)
        return self.prev

    def _registered(self,sleeve,opening,image=None,*,visible=True):
        # A wrist camera can move relative to the fingers. Recover only
        # the image-frame translation and roll measured on the fingers.
        # The sleeve is never a registration feature.
        from .grip_pose import _tilt
        top=measured_top(image,sleeve)
        raw=measured_sides(image,sleeve,top)
        if raw is None:
            raw=np.array([sleeve.top if top is None else top,sleeve.shoulder],float)
        def unregistered():
            if top is None:
                return raw,float(sleeve.tilt_deg)
            tilt=_tilt(raw[0],raw[1],raw[1]+[0.,34.])
            return (raw,tilt) if tilt is not None else None
        frame=_finger_frame(sleeve)
        # A background stripe can interrupt both long bevels on the first
        # frame after reacquisition. An independent short-bevel registration
        # must keep its own datum for the entire hold: switching between the
        # two algorithms can shift the corner by several pixels.
        if self.local_corners and not visible:
            return None
        if self.local_corners or (visible and frame is None and self.reference is None
                and self.jaw_anchor is None and self.allow_reference and top is not None):
            pair=paired_corners(image,sleeve)
            if pair is not None:
                a,b=pair
                d=b-a
                frame=((a+b)*.5,math.hypot(*d),math.atan2(d[1],d[0]))
                if not self.local_corners:
                    self.anchor_samples.clear()
                    self.window.clear()
                    self.local_corners=True
            elif self.local_corners:
                return None
        elif (self.reference is not None and self.jaw_anchor is not None
                and visible and image is not None and abs(opening-self.opening)<.005):
            # Transfer only a measured geometry offset, never a previous
            # frame's finger positions. Both current image corners are
            # required even when the longer bevel is hidden.
            pair=paired_corners(image,sleeve)
            local=None
            if pair is not None:
                a,b=pair
                d=b-a
                local=((a+b)*.5,math.hypot(*d),math.atan2(d[1],d[0]))
            if frame is not None or getattr(sleeve,'jaw_confidence',0.)<.67:
                frame=self.corner_map.observe(self.last_stamp,self.jaw_anchor,frame,local)
        if self.reference is None and self.allow_reference and frame is not None:
            self.anchor_samples.append(frame)
            centers,widths,angles=zip(*self.anchor_samples)
            if len(widths)==3 and np.ptp(widths)<2. and np.ptp(angles)<.025 and np.max(np.ptp(centers,axis=0))<2.:
                self.jaw_anchor=(np.median(centers,axis=0),float(np.median(widths)),float(np.median(angles)))
            elif len(widths)==3 and (np.ptp(widths)>2. or np.ptp(angles)>.025):
                # Do not freeze a transient bevel as the width of the grasp.
                self.jaw_anchor=None
                return None
        if self.jaw_anchor is None:
            if frame is None or self.reference is not None:
                return unregistered()
            self.jaw_anchor=frame
        if frame is None:
            # A displaced camera must show a new pair. Never extrapolate
            # the last correction through a blackout.
            if self.jaw_offset_px>.8:return None
            return unregistered()
        c0,w0,a0=self.jaw_anchor
        c,w,angle=frame
        shift=math.hypot(*(c-c0))
        if abs(opening-self.opening)>.008 or abs(w-w0)>3.5 or abs(angle-a0)>.035 or shift>28.:
            return None
        self.jaw_offset_px=shift
        theta=angle-a0
        u,v=math.cos(theta),math.sin(theta)
        transform=np.array([[u,-v],[v,u]])
        points=(raw-c)@transform+c0
        self._pixel_frame=(c,c0,transform)
        tilt=_tilt(points[0],points[1],points[1]+[0.,34.])
        if tilt is None:return None
        return points,tilt

    def register_pixel(self,point,stamp_ns):
        """Map a *current measured* pixel into the first grip's finger frame.

        No translation is inferred from the plug itself. Callers must not
        apply this shift a second time to the cumulative slip measurement.
        """
        if (self._pixel_frame is None or stamp_ns!=self.registration_stamp_ns
            or stamp_ns!=self.prev.stamp_ns or self.prev.status not in ('stable','shift')
            or self.prev.confidence<.65 or abs(self.prev.rotation_deg)>1.1):
            return None
        p=np.asarray(point,float)
        if p.shape!=(2,) or not np.isfinite(p).all():return None
        c,anchor,T=self._pixel_frame
        return (p-c)@T+anchor

    def update(self,shot,gripper):
        g=gripper or {}
        frame=getattr(shot,'wrist',None)
        stamp=int(getattr(frame,'ns',0))
        opening=float(g.get('opening',math.nan))
        if not(g.get('active') and g.get('mode')==1 and not g.get('fault')
                and not g.get('error_code') and 0.<=opening<.375):
            self.corner_map.reset()
            return self._unknown(stamp,'lost')
        if self.opening is None:self.opening=opening
        jaw_stamp=int(g.get('stamp_ns',stamp))
        if jaw_stamp>self.jaw_stamp:
            self.jaw_stamp=jaw_stamp
            self.jaw_count=self.jaw_count+1 if abs(opening-self.opening)>.025 else 0
        if self.jaw_count>=3:
            self.corner_map.reset()
            return self._unknown(stamp,'lost')
        if stamp<=0 or not 0<=getattr(frame,'age',0.)<.25:
            self.window.clear()
            return self._unknown(stamp)
        if stamp==self.last_stamp:return self.prev
        if stamp<self.last_stamp:return Slip('unknown',stamp_ns=stamp)
        if stamp-self.last_stamp>200_000_000:self.window.clear()
        self.last_stamp=stamp
        self.corner_map.applied=False
        camera=(id(getattr(shot,'cam',None)),getattr(frame,'generation',None))
        if camera!=self._corner_camera:
            self.corner_map.reset()
            self._corner_camera=camera
        self.pending_reason=None
        self.registered_shoulder_px=None
        self.registration_stamp_ns=-1
        self._pixel_frame=None
        if self.reference is None and not self.allow_reference:
            self.window.clear()
            return self._unknown(stamp)
        sleeve=getattr(shot,'sleeve',None)
        seat=getattr(shot,'seat',None)
        if seat is not None and getattr(seat,'obstructed',False):
            self.corner_map.reset()
            self.window.clear();return self._unknown(stamp)
        if sleeve is None or not sleeve.shoulder_observed or sleeve.confidence<.65:
            self.pending_reason='套管肩部轮廓不清'
            self.window.clear();return self._unknown(stamp)
        visible=not (getattr(shot,'contact_occluded',False) or getattr(shot,'occupied',False))
        if not visible or abs(opening-self.opening)>=.005:
            self.corner_map.reset()
        measurement=self._registered(sleeve,opening,getattr(frame,'image',None),visible=visible)
        if measurement is None:
            self.pending_reason='双指定位或开度未通过配准'
            self.window.clear();return self._unknown(stamp)
        raw,tilt=measurement
        points=_metric(raw)
        if points is None or not np.isfinite(points).all() or not np.isfinite(
                [sleeve.width_px,sleeve.tilt_deg,sleeve.confidence]).all():
            self.window.clear();return self._unknown(stamp)
        # This is the current shoulder in the initial grip's pixel frame.
        # Consumers must check registration_stamp_ns against the exposure.
        self.registered_shoulder_px=raw[1].copy()
        self.registration_stamp_ns=stamp
        self.window.append((stamp,points,float(sleeve.width_px),tilt,opening,float(sleeve.confidence)))
        if len(self.window)<3:
            return self._unknown(stamp,'initializing' if self.reference is None else 'unknown')
        ts,xy,widths,angles,opens,conf=zip(*self.window)
        if (ts[-1]-ts[0]>350_000_000 or np.ptp(angles)>1.35 or np.ptp(widths)>3.5
                or np.ptp(opens)>.015 or np.max(np.ptp(xy,axis=0))>.60):
            return self._unknown(stamp)
        obs=(np.median(xy,axis=0),float(np.median(widths)),
             float(np.median(angles)),float(np.median(opens)))
        if self.reference is None:self.reference=obs
        start,w,theta,gap=self.reference
        position,width,angle,current=obs
        diff=position-start
        da=angle-theta
        # For a rigidly rotating sleeve the shoulder and the upper edge
        # have *different* translations. Compare the observed inter-endpoint
        # vector with R(delta) @ baseline and retain the same 0.68 mm veto
        # for a changed shape, one moving edge or a specular highlight.
        c,s=math.cos(math.radians(da)),math.sin(math.radians(da))
        expected=np.array([[c,-s],[s,c]])@(start[1]-start[0])
        mismatch=np.linalg.norm(position[1]-position[0]-expected)
        # A dark slot merging with the lower edge lengthens the apparent
        # sleeve. Only a stationary, jaw-registered upper end can disambiguate
        # this from coherent slip. Never update the reference from this cue.
        if (.68<mismatch<1.45 and self._pixel_frame is not None and self.jaw_offset_px<1.5
            and abs(current-gap)<.005 and abs(opening-gap)<.005 and abs(width-w)<1.8
            and min(conf)>.82 and getattr(sleeve,'jaw_confidence',0.)>.80
            and getattr(sleeve,'wall_rms_px',1.)<.45 and not getattr(sleeve,'bright_transition',True)
            and abs(da)<.62 and abs(diff[0,0])<.14 and np.max(abs(diff[:,1]))<.12
            and .55<diff[1,0]<1.45 and seat is not None and seat.stamp==stamp
            and seat.source=='marks' and not seat.hidden and not seat.entering and not seat.seated
            and .72<seat.separation<.99 and abs(seat.side)<.085 and .10<seat.shadow<.22
            and (seat.dark_run_px or 0)>=30 and seat.visible_metal_px is None):
            self.prev=Slip('stable',float(diff[0,0]),float(np.mean(diff[:,1])),.76,
                           da,current-gap,stamp,'jaw_upper_shadow')
            return self.prev
        # Lower edge may merge with a dark opening or a bright reflection.
        # Use the registered upper end only while the two physical fingers
        # and the straight white walls agree across three real exposures.
        if (.68<mismatch<1.55 and self._pixel_frame is not None and self.jaw_offset_px<3.
            and abs(current-gap)<.004 and abs(opening-gap)<.005 and abs(width-w)<1.55
            and min(conf)>=.72 and getattr(sleeve,'jaw_confidence',0.)>.8
            and getattr(sleeve,'wall_rms_px',1.)<.5 and getattr(sleeve,'support',0)>=13
            and not getattr(sleeve,'bright_transition',True) and abs(da)<.65
            and np.linalg.norm(diff[0])<.17 and abs(diff[1,1]-diff[0,1])<.16
            and seat is not None and seat.stamp==stamp and seat.source=='marks'
            and not seat.hidden and not seat.entering and not seat.seated
            and .77<seat.separation<.98 and abs(seat.side)<.085
            and .10<seat.shadow<.21 and seat.visible_metal_px is None
            and np.ptp(np.asarray(xy)[:,0],axis=0).max()<.16):
            self.prev=Slip('stable',float(diff[0,0]),float(np.mean(diff[:,1])),.70,
                           da,current-gap,stamp,'registered_upper_walls')
            return self.prev
        if abs(width-w)>4. or mismatch>.68:
            return self._unknown(stamp)
        axial,lateral=.35*diff[0]+.65*diff[1]
        source='sleeve'
        # A shrinking dark seam moves the *lower* edge estimator by up to
        # two pixels even with a stationary rigid sleeve. Keep full weight
        # for coherent displacement of both ends or any sideways slip.
        if (seat is not None and getattr(seat,'hidden',False)
            and getattr(seat,'visible_metal_px',None) is None
            and abs(da)<.25 and abs(width-w)<.8 and abs(current-gap)<.004
            and abs(diff[0,0])<.085 and abs(diff[1,0])<.52
            and abs(diff[1,0]-diff[0,0])>.20 and abs(lateral)<.10):
            axial=.86*diff[0,0]+.14*diff[1,0]
            source='upper_and_seam'
        if abs(axial)>1.6 or abs(lateral)>.70 or abs(da)>2.:
            state='slip'
        elif abs(axial)>=.35 or abs(lateral)>=.18 or abs(da)>=.65:
            state='shift'
        else:state='stable'
        if abs(da)>=.65:
            # Keep the angle as a separate risk signal. Its pivot is unknown,
            # so never turn this apparent displacement into an axial target.
            source='sleeve_rotation'
            axial,lateral=self.last_translation
        elif state!='slip':
            self.last_translation=(float(axial),float(lateral))
        self.prev=Slip(state,float(axial),float(lateral),float(min(conf)),da,current-gap,stamp,source)
        return self.prev
