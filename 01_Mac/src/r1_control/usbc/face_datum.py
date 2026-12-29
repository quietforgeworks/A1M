"""Measure the sleeve and charger on the same wrist exposure."""
from collections import deque
from copy import copy
from dataclasses import dataclass
import math

import cv2 as cv
import numpy as np

from .alignment import axes
from .geometry_usb import intersections, project
from .reference_depth import _bottom_boundary, _find_port_lower
from .vision import skin_on_target


@dataclass(frozen=True)
class Reading:
    stamp: int
    center_px: float
    sleeve_offset_px: float | None
    width_px: float
    side_correction_mm: float | None
    depth_ratio: float | None
    optical_gap_mm: float | None
    port_source: str
    metal_visible: bool
    long_correction_mm: float | None = None
    rectified_width_mm: float | None = None
    port_to_border_ratio: float | None = None
    long_source: str = ''
    optical_long_mm: float | None = None
    optical_short_mm: float | None = None
    width_source: str = 'sides'


def measured_offset(shot, q, target, cfg):
    # The visible lip and the centre of the metal end are distinct points.
    from .plug_model import measure_lip
    from .geometry_usb import tip_pose

    lip = measure_lip(shot, cfg)
    if lip is None or lip.stamp_ns != shot.wrist.ns:
        return None
    local = dict(cfg, tip_mm=float(lip.center_xy_mm[0]),
                 tip_side_mm=float(lip.center_xy_mm[1]))
    point, _ = tip_pose(q, local)
    offset = axes(target).T @ (point - target.xyz)
    return offset if np.isfinite(offset).all() else None


def side_borders(gray, left, right, inward, sleeve_top, sleeve_tilt):
    """Locate paired gray/white boundaries with opposite edge polarity."""
    span = np.linalg.norm(right-left)
    across = (right-left)/span
    rows = np.linspace(.09, .43, 15)*span
    offsets = np.arange(.05*span, .30*span, 1.)
    edges = []
    support = []
    for point, sign in ((left,-1), (right,1)):
        border = point + rows[:,None]*inward
        pixels = border[:,None,:] + sign*offsets[None,:,None]*across
        strip = cv.remap(gray, pixels[:,:,0].astype('float32'),
                         pixels[:,:,1].astype('float32'), cv.INTER_LINEAR).astype(float)
        grad = strip[:,2:]-strip[:,:-2]
        index = np.argmax(grad,axis=1)+1
        idx = np.arange(len(rows))
        contrast = strip[idx,np.minimum(index+6,len(offsets)-1)]-strip[idx,np.maximum(index-6,0)]
        good = (contrast>=8.) & (grad[idx,index-1]>=2.) & (index>=4) & (index<len(offsets)-4)
        distance = offsets[index]
        if np.count_nonzero(good)<5:return None
        center = np.median(distance[good])
        support.append(good & (abs(distance-center)<4.5))
        edges.append(distance)
    paired = support[0] & support[1]
    if np.count_nonzero(paired)<5:return None
    l,r = (float(np.median(edge[paired])) for edge in edges)
    width = span+l+r
    if not 1.10*span<width<1.60*span:return None
    # Width and midpoint come from the same supported row on the face.
    center = .5*(left+right)+.5*(r-l)*across+np.median(rows[paired])*inward
    offset=None
    if sleeve_top is not None:
        sleeve_axis=np.array([np.tan(np.deg2rad(sleeve_tilt)),1.])
        alignment=float(sleeve_axis@inward)
        if abs(alignment)>.55:
            sleeve=sleeve_top+sleeve_axis*((center-sleeve_top)@inward/alignment)
            offset=float((sleeve-center)@across)
    return center,width,offset


class FaceDatum:
    def __init__(self):
        self.key = None
        self.last = 0
        self.reading = None
        self.side = deque(maxlen=5)
        self.depth = deque(maxlen=5)
        self.axis = None
        self.corrections = deque(maxlen=2)
        self.long_reference=deque(maxlen=7)
        self._refresh_left=0
        self.long_reference_direction=None
        self.long_corrections=deque(maxlen=2)
        self.width_ratios=deque(maxlen=5)

    def final_target(self,target,stamp):
        short=self.stable_shift(self.corrections,target,stamp,.18)
        long=self.stable_shift(self.long_corrections,target,stamp,.26)
        return apply_shift(target,short,long)

    @staticmethod
    def stable_shift(rows,target,stamp,spread):
        if (len(rows)!=2 or not 0<=stamp-rows[-1][0]<=85_000_000
            or rows[-1][0]-rows[0][0]>120_000_000 or abs(rows[-1][1]-rows[0][1])>spread
            or np.linalg.norm(target.xyz-rows[-1][2])>.55):
            return None
        return .5*(rows[0][1]+rows[1][1])

    def _need_rim(self):
        return (len(self.long_reference)<self.long_reference.maxlen or self._refresh_left>0
                or np.ptp(self.long_reference)>.038)

    def long_datum(self,q,target,shape,origin,center,base,across,inward,width,bottom,
                   port,stamp,*,learn,visible_center=None):
        basis=axes(target)
        alpha=float((center-base)@across)
        lower=base+alpha*across-np.polyval(bottom,alpha)*inward
        pixels=[lower,center-.5*width*across,center+.5*width*across]
        if visible_center is not None:pixels.append(visible_center)
        elif port is not None:pixels.append(port['point'])
        points=intersections(q,np.asarray(pixels)+origin,shape,target.xyz,normal=basis[:,2])
        if points is None:return None,None,None,''
        width_mm=abs(float((points[2]-points[1])@basis[:,1]))
        if not 21.<width_mm<29.5:return None,None,None,''
        bottom_mm=float((points[0]-target.xyz)@basis[:,0])
        if abs(bottom_mm)<8.:return None,width_mm,None,''
        inward_sign=-np.sign(bottom_mm)
        ref_direction=inward_sign*basis[:,0]
        if self.long_reference_direction is not None and ref_direction@self.long_reference_direction<.98:
            self.long_reference.clear()
            self._refresh_left=0
            self.long_reference_direction=None
            self.long_corrections.clear()
        # Move from the observed lower lip to the socket center in its
        # own plane. The CAD outer dimensions constrain scale, not centering.
        if learn and len(points)==4 and self._need_rim():
            lower_mm=float((points[3]-points[0])@basis[:,0])
            center_mm=lower_mm if visible_center is not None else lower_mm+np.copysign(.5*self.port_span_mm,lower_mm)
            ratio=inward_sign*center_mm/width_mm
            # The port candidate must independently agree with the local
            # aperture projection before it can define the hidden datum.
            # A single lower edge can also be the near wall of the plug.
            # Require the same longitudinal agreement as a directly fitted
            # aperture in shell_model.bind_rim before learning its ratio.
            if .38<ratio<.95 and abs(bottom_mm+center_mm)<=.65:
                if self.long_reference and abs(ratio-np.median(self.long_reference))>.052:
                    self.long_reference.clear()
                    self._refresh_left=0
                # Once an inconsistent full window is detected, replace all
                # of its observations. Preserve an already consistent window
                # while the plug progressively covers the real aperture.
                if not self._refresh_left and len(self.long_reference)==self.long_reference.maxlen:
                    self._refresh_left=self.long_reference.maxlen
                if self._refresh_left:self._refresh_left-=1
                self.long_reference.append(float(ratio))
                self.long_reference_direction=ref_direction
        # A clipped width at the far end of the approach must not freeze
        # an inconsistent ratio for the entire insertion. Keep sampling
        # real aperture edges and require a majority at one scale.
        samples=np.asarray(self.long_reference,float)
        if len(samples)>=5:
            middle=float(np.median(samples))
            valid=samples[abs(samples-middle)<=.019]
            if len(valid)>=max(3,math.ceil(.66*len(samples))):
                samples=valid
        observed=len(samples)>=3 and np.ptp(samples)<=.038
        nominal=bottom_mm-np.copysign(19.5,bottom_mm)
        compatible=23.5<width_mm<28.1 and 17.7<abs(bottom_mm)<21.1
        if observed:
            ratio=float(np.median(samples))
            shift=bottom_mm+inward_sign*ratio*width_mm
            source='registered_rim'
            # With a covered mouth both the physical near edge and the
            # measured marker plane remain visible. If they agree but an
            # earlier scale would place the aperture outside both supported
            # intervals, keep the weaker housing observation explicitly.
            if (compatible and visible_center is None and abs(nominal)<=.65
                    and abs(shift)>.65 and abs(shift-nominal)>.65):
                shift,ratio,source=nominal,None,'housing_cad'
        elif compatible:
            # Nominal near edge of the existing A2244 housing model.
            # Serves only as a bounded alignment estimate until the
            # actual metal aperture has been registered in these edges.
            shift=float(np.clip(nominal,-1.05,1.05))
            ratio=None
            source='housing_cad'
        else:return None,width_mm,None,''
        if abs(shift)>1.65:
            self.long_corrections.clear()
            return None,width_mm,ratio,''
        self.long_corrections.append((stamp,shift,target.xyz.copy()))
        return shift,width_mm,ratio,source

    def observe(self,shot,q,target,tip,now,*,free,gap,cfg=None):
        w,face,sl = shot.wrist,shot.face,getattr(shot,'sleeve',None)
        key = (id(shot.cam),getattr(w,'generation',0))
        orientation=axes(target)
        moved=float(np.linalg.norm(target.xyz-self.axis[0])) if self.axis is not None else 0.
        if (self.key!=key or (self.axis is not None and (moved>9. or
            orientation[:,2]@self.axis[1]<.998 or abs(orientation[:,0]@self.axis[2])<.985))):
            self.__init__()
            self.key=key
        elif moved>2.:
            # A small displacement of the same tracked body invalidates
            # world-coordinate corrections, not its calibrated edge ratio.
            self.side.clear()
            self.corrections.clear()
            self.long_corrections.clear()
        self.axis=(target.xyz.copy(),orientation[:,2].copy(),orientation[:,0].copy())
        if self.last and w.ns-self.last<50_000_000:return self.reading
        self.last=w.ns
        self.reading=None
        if (not 0<=now-w.ns<180_000_000 or face is None
            or getattr(shot,'contact_occluded',False) or getattr(shot.seat,'obstructed',False)):
            return None
        self.port_span_mm=float((cfg or {}).get('socket_shell_mm',(8.34,2.56))[0])
        visible_center=(np.asarray(face.center,float) if face.slot and not face.inferred and
                        getattr(face,'rim',None) is not None and getattr(face,'measured_marks',0)==4 else None)
        pair=face.edge
        if pair is None and visible_center is not None:
            corners=np.asarray(face.corners,float).reshape(2,2,2)
            pair=corners[int(np.argmax(corners[:,:,1].mean(axis=1)))]
        pair=np.asarray(pair,float)
        if pair.shape!=(2,2) or not np.isfinite(pair).all():return None
        left,right=pair[pair[:,0].argsort()]
        span=float(np.linalg.norm(right-left))
        if not 75.<span<265.:return None
        across=(right-left)/span
        inward=np.array([across[1],-across[0]])
        x0,y0=np.floor(pair.min(axis=0)-[.42*span,1.45*span]).astype(int)
        x1,y1=np.ceil(pair.max(axis=0)+[.42*span,.55*span]).astype(int)
        im=w.image
        if not (0<=x0<x1<im.shape[1] and 0<=y0<y1<im.shape[0]):return None
        crop=im[y0:y1,x0:x1]
        if skin_on_target(crop[::3,::3]):return None
        gray=cv.cvtColor(crop,cv.COLOR_BGR2GRAY)
        origin=np.array([x0,y0])
        sleeve_ok=sl is not None and sl.shoulder_observed and sl.confidence>=.65
        measured=side_borders(gray,left-origin,right-origin,inward,
                              sl.top-origin if sleeve_ok else None,sl.image_tilt_deg if sleeve_ok else 0.)
        baseline=.5*(left+right)-origin
        paired_grip = (cfg or {}).get('_paired_grip')
        if measured is not None:
            center,width,sleeve_offset=measured
            if (paired_grip and free and getattr(face,'measured_marks',0)>=2
                    and getattr(face,'housing',None) is None):
                self.width_ratios.append((w.ns, width/span))
        elif (paired_grip and len(self.width_ratios)>=3 and
              0 < w.ns-self.width_ratios[-1][0] < 250_000_000 and
              getattr(face,'measured_marks',0)>=2 and getattr(face,'housing',None) is None):
            # Carry the scale ratio only. Both fiducials and the lower seam
            # must be observed again. No lateral centre is inferred here.
            ratios = [v for ts,v in self.width_ratios if 0 < w.ns-ts < 500_000_000]
            if len(ratios)<3 or np.ptp(ratios)>.035:return None
            center=baseline+.26*span*inward
            width=float(np.median(ratios))*span
            sleeve_offset=None
        else:return None
        B=axes(target)
        projected=project(q,np.stack((target.xyz,target.xyz+B[:,1])),im.shape)
        if projected is None:return None
        gain=float((projected[1]-projected[0])@across)
        if abs(gain)<2.:return None
        port_offset=float((projected[0]-origin-center)@across/width)
        direct=bool(measured is not None and free and getattr(face,'measured_marks',0)>=2
                    and getattr(face,'housing',None) is None and not getattr(shot.seat,'hidden',False)
                    and not getattr(shot.seat,'entering',False))
        correction=None
        if (measured is not None and len(self.side)>=3
                and np.ptp(self.side)*width/abs(gain)<=.18):
            shift=(float(np.median(self.side))*width-port_offset*width)/gain
            if abs(shift)<=.65:
                correction=float(shift)
                self.corrections.append((w.ns,correction,target.xyz.copy()))
            else:
                self.corrections.clear()
        reference = port_offset
        if visible_center is not None:
            reference = float((visible_center-origin-center)@across/width)
        # Only an actually observed aperture may calibrate the left/right
        # ratio. Learning from the projected mark centre here fed its own
        # perspective error back as a second compensation near the mouth.
        if (direct and visible_center is not None and
            abs(reference)<.12 and abs(reference-port_offset)*width/abs(gain)<.65 and
            len(self.side)<self.side.maxlen):
            self.side.append(reference)
            if len(self.side)>=3 and np.ptp(self.side)>.025:self.side.popleft()

        depth_ratio=None
        optical_gap=None
        source=''
        # The uploaded method measures a/W and b/W in image space. Keep the
        # end of the metal from the existing detector; do not track a hidden tip.
        held=shot.held
        metal=bool(held is not None and not getattr(held,'foreshortened',True)
                   and not getattr(shot.seat,'hidden',False)
                   and (getattr(shot.seat,'visible_metal_px',None) or 0)>17.)
        clear_port=(face.slot and not face.inferred) or (gap>5. and metal)
        learn=direct and clear_port and len(self.depth)<self.depth.maxlen
        bottom=_bottom_boundary(gray,baseline,across,inward,span)
        long_shift=metric_width=ratio=None
        long_source=''
        if measured is None and (bottom is None or len(self.long_reference)<3):
            return None
        if bottom is not None:
            port=None
            if learn or (direct and clear_port and visible_center is None and self._need_rim()):
                port=_find_port_lower(gray,baseline,across,inward,span,-bottom[1])
            long_shift,metric_width,ratio,long_source=self.long_datum(q,target,im.shape,origin,center,baseline,
                across,inward,width,bottom,port,w.ns,learn=direct and clear_port,
                visible_center=None if visible_center is None else visible_center-origin)
            if port is not None:
                a=(port['s_lower']+np.polyval(bottom,port['alpha']))/width
                if .15<a<1.5 and (not self.depth or abs(a-np.median(self.depth))<.075):
                    self.depth.append(float(a))
                    source='direct'
            if metal and len(self.depth)>=3:
                metal_pos=np.asarray(held.lip)-origin-baseline
                b=(metal_pos@inward+np.polyval(bottom,metal_pos@across))/width
                if .05<b<1.6:
                    depth_ratio=float(b-np.median(self.depth))
                    source=source or 'scaled'
        optical_long = optical_short = None
        if cfg and cfg.get('_fixed_tip') and free:
            face_target=self.final_target(target,w.ns)
            relative=axes(face_target).T@(tip-face_target.xyz)
            if np.isfinite(relative).all():
                optical_long,optical_short,optical_gap=map(float,relative)
                source='fixed_tool'
        elif metal and cfg and free and not getattr(shot.seat, 'entering', False):
            observed = measured_offset(shot, q, self.final_target(target, w.ns), cfg)
            if observed is not None:
                optical_long, optical_short, optical_gap = map(float, observed)
        self.reading=Reading(w.ns,float(center[0]+x0),sleeve_offset,width,correction,
                             depth_ratio,optical_gap,source,metal,long_shift,metric_width,ratio,long_source,
                             optical_long,optical_short, 'sides' if measured is not None else 'marks_ratio')
        return self.reading

    def has_current_center(self,stamp,now,*,allow_cad=False):
        reading=self.reading
        rows=self.long_corrections
        return bool(reading and reading.rectified_width_mm is not None
            and (reading.long_source=='registered_rim' or (allow_cad and reading.long_source=='housing_cad'))
            and len(rows)==2
            and 0<=stamp-reading.stamp<=75_000_000 and 0<=now-reading.stamp<=150_000_000
            and 0<rows[-1][0]-rows[0][0]<=150_000_000
            and abs(rows[-1][1]-rows[0][1])<=.26)


def apply_shift(target,shift,long=None):
    old=getattr(target,'outline_shift_mm',0.)
    previous_long=getattr(target,'outline_long_mm',0.)
    offset=np.array([0. if long is None else long-previous_long,
                     0. if shift is None else shift-old])
    if not np.any(offset):return target
    adjusted=copy(target)
    # This is the socket-centre offset relative to the measured fiducials.
    # Moving the four fiducials with the centre corrupts their reprojection,
    # making a fully visible marker pair appear missing near the shoulder.
    # Keep the same convention as shell_model.registered.
    adjusted.points=np.array(target.points,dtype=float,copy=True)
    adjusted.points[-1]+=axes(target)[:,:2]@offset
    adjusted.xyz=adjusted.points[-1]
    adjusted.outline_shift_mm=old if shift is None else shift
    adjusted.outline_long_mm=previous_long if long is None else long
    return adjusted
