"""Independent, stationary reprojection of the sleeve, metal and aperture.

A blurred bottom edge can move while the top and both walls stay fixed.
Use the measured upper edge only for this optical check. Never modify the
drive, baseline, slip tracker, or the three raw observations. No reliance on
reference positions, elapsed time as progress, or a predicted socket.
"""
from __future__ import annotations
import math
import numpy as np
from .alignment import axes,errors
from .geometry_usb import delta,project,tip_pose
from .seating import expected_pair,recent_three,metal_contradiction
from .seat_proof import measured_bias,shoulder_contradiction,exterior_peak
from .axial_capture import fresh_capture
from .torque import sustained_load


def shoulder_offset(tracker,slip,samples):
    """Fit a rigid upper edge, requiring three paired lower-edge contractions."""
    if (not tracker or tracker.reference is None or len(tracker.window)!=3
        or tracker.allow_reference or tracker.prev is not slip or slip.status!='stable'
        or slip.source not in ('sleeve','upper_and_seam') or slip.stamp_ns!=samples[-1].stamp
        or abs(slip.rotation_deg)>.24 or abs(slip.opening_delta)>.003
        or not 0.<=tracker.jaw_offset_px<.7):return None
    t,xy,w,a,g,c=zip(*tracker.window)
    start,width,angle,opening=tracker.reference
    delta=np.asarray(xy)-start
    if (t!=tuple(s.stamp for s in samples) or delta.shape!=(3,2,2)
        or not np.isfinite(delta).all() or not np.isfinite([w,a,g,c]).all()
        or not np.isfinite([width,angle,opening,slip.axial_mm,slip.lateral_mm]).all()
        or min(c)<.88 or max(c)>1. or max(abs(np.asarray(w)-width))>.55
        or max(abs(np.asarray(a)-angle))>.24 or max(abs(np.asarray(g)-opening))>.003
        or max(abs(delta[:,:,1]).ravel())>.06):return None
    upper,lower=delta[:,:,0].T
    if (max(abs(upper))>.045 or np.ptp(upper)>.04 or np.ptp(lower)>.08
        or not np.all((upper-lower>.115)&(upper-lower<.33))):return None
    # Same upper-edge weighting as the low-shadow path in SlipTracker.
    top,low=np.median(upper),np.median(lower)
    gain=.35 if slip.source=='sleeve' else .86
    if abs(gain*top+(1.-gain)*low-slip.axial_mm)>.003:return None
    return float(.86*top+.14*low)


def contact_series(job,onset,bias):
    shaft=np.asarray(job.immersion.shaft,float)
    if (len(shaft)<14 or shaft.shape[1:]!=(4,) or not np.isfinite(shaft).all()
        or bias is None or not -1.<bias<.32):return False
    t,z,l,ref=shaft.T
    if (not onset*1.e9<t[0]<t[-1]<job.after_stroke_ns or job.after_stroke_ns-t[-1]>1_350_000_000
        or np.min(np.diff(t))<=0 or np.max(np.diff(t))>155_000_000 or np.ptp(ref)>.4
        or not 23.<ref[0]<43. or not .20<z[0]<1.45 or not 3.4<z[-1]<4.65
        or z[-1]-z[0]<2.6 or l[0]-l[-1]<10. or l[-1]>.58*ref[0]
        or np.min(np.diff(z))<-.08 or np.max(np.diff(l))>1.1):return False
    # The metal endpoint and its appearance history must be timestamp-linked.
    observed={s.stamp:s.visible_metal_px for s in job.seats.shaft_history if s.source=='marks'
              and not s.hidden and not s.obstructed and s.visible_metal_px is not None}
    if sum(ns in observed and abs(observed[ns]-length)<.4 for ns,length in zip(t,l))<.92*len(t):return False
    if np.corrcoef(z,l)[0,1]>-.95:return False
    if bias<-.60:
        # A negative intercept can only be explained by a measured dark
        # opening already overlapping the end *before* reaching the plane.
        lip=np.asarray(job.immersion.lip_transition,float)
        if len(lip)<5 or lip.shape[1:]!=(4,) or not np.isfinite(lip).all():return False
        ts,air,edge,orig=lip.T
        if (np.min(np.diff(ts))<=0 or np.max(np.diff(ts))>145_000_000
            or not 0<t[0]-ts[-1]<600_000_000 or min(np.diff(air))<-.08
            or not air[0]<-1.15 or not -.85<air[-1]<-.25 or np.ptp(air)<.7
            or max(abs(orig-ref[0]))>.4 or np.median(edge[:3])-edge[-1]<3.
            or edge[-1]>ref[0]+.5 or max(np.diff(edge))>1.):return False
    return True


def fit(job,tip,face,stamp,now):
    """Return numerical evidence or None. All markers must be current."""
    if (not getattr(job,'axial_latched',False) or not getattr(job,'crossed_rim',False)
        or not getattr(job,'engaged',False) or job.contact_sent or not job.edge_mode
        or job.baseline is None or job.stroke_stage!=2 or not job.after_stroke_ns
        or not 0<now-job.after_stroke_ns<780_000_000 or job.completion_sent or job.completion_held
        or getattr(job,'recovering',False) or getattr(job,'coupled_shift',None) is not None
        or job.frozen_slip is None or job.effort is None or job.effort.error or not job.grip_ready()
        or not fresh_capture(job,now) or not 0<=now-stamp<150_000_000):return None
    cfg=job.cfg
    datum=getattr(job,'observed_grip',None)
    if (abs(cfg['seat_depth_mm']-5.5)>1.e-5 or not datum or datum[0] is not job.d.cam
        or datum[1]!=job.tr.latest.wrist.generation or not 0<stamp-datum[2]<35_000_000_000
        or np.linalg.norm(datum[3]-job.grip_origin)>.15):return None
    a=job.immersion_state;b=job.seat_estimate
    if (not a or not b or a.stamp_ns!=stamp or b.stamp_ns!=stamp or a.conflict
        or a.phase not in ('occluded','near_seat','immersed') or b.phase not in ('captured','seated')
        or not a.shortened or not b.shortened or a.tip_suspect or a.recovered_pair
        or a.metal_px is not None or a.optical_mm is None or a.depth_mm is None or b.depth_mm is None
        or not min(a.depth_mm,b.depth_mm)>=5.10 or not abs(a.depth_mm-b.depth_mm)<.085
        or not 5.24<=a.optical_mm<=5.78 or a.lateral_mm is None or not a.lateral_mm<=.32
        or b.gain_px is None or b.gain_px<6. or b.ratio_drop is None or b.ratio_drop<.15
        or b.confidence<.74 or metal_contradiction(job) or shoulder_contradiction(job,5.5,a)):return None
    samples=tuple(job.seats.samples)
    shot=job.tr.latest
    if (not recent_three(samples,now,age_ns=150_000_000,span_ns=200_000_000)
        or samples[0].stamp<=job.after_stroke_ns or samples[-1].stamp!=stamp
        or not job.seats.open_stamp or not 0<now-job.seats.open_stamp<8_000_000_000
        or not shot or not shot.live() or shot.cam is not job.d.cam or shot.wrist.ns!=stamp
        or shot.seat is not samples[-1] or getattr(shot,'contact_occluded',False)
        or shot.held is not None or not shot.face or shot.face.edge is None or shot.face.recenter_only
        or shot.face.measured_marks<2 or getattr(shot.face,'housing',None) is not None
        or not shot.sleeve or shot.sleeve.bright_transition or not shot.sleeve.shoulder_observed
        or not shot.sleeve.wall_rms_px<=.32 or shot.sleeve.support<18):return None
    gen=getattr(shot.wrist,'generation',None)
    if gen is None or any(getattr(m,'_camera',None) is not shot.cam or getattr(m,'_generation',None)!=gen
                          for m in (job.immersion,job.seat_track)):return None
    if (not all(s.source=='marks' and not s.obstructed and s.visible_metal_px is None
             and (s.sleeve_quality or 0.)>=.88 and 160.<s.span<185. and .49<s.separation<.60
             and .014<s.shadow<.078 and s.dark_run_px is not None and 2<=s.dark_run_px<=10
             and s.tail_darkness is not None and 0<=s.tail_darkness<.32
             and s.tail_recovery is not None and .96<s.tail_recovery<1.05 for s in samples)
        or np.ptp([s.side for s in samples])>.005 or np.ptp([s.span for s in samples])>.65
        or np.ptp([s.separation for s in samples])>.01):return None
    upper=shoulder_offset(job.slip_tracker,job.grip_slip,samples)
    if (upper is None or not abs(upper-job.frozen_slip[0])<.09 or abs(job.slip_mm[1]-job.frozen_slip[1])>.055
        or abs(job.slip_mm[0]-job.frozen_slip[0])>.21 or abs(upper-job.slip_mm[0])>.17):return None
    eff=job.last_effort
    onset=getattr(job.effort,'onset',None)
    if (not eff or not onset or eff.get('status')!='measured' or eff.get('samples',0)<40
        or not 0<=eff.get('max_gap_ms',np.inf)<=45 or sustained_load(eff)
        or not abs(eff.get('tail_nm',np.inf))<.12 or eff.get('load_break')):return None
    bias=measured_bias(job,5.5)
    if not contact_series(job,onset,bias):return None
    start,_,rim,angle,n=job.baseline
    if (np.linalg.norm(rim-face.xyz)>.18 or not abs(delta(angle,face.angle))<math.radians(.45)
        or axes(face)[:,2]@n<math.cos(math.radians(.45)) or not .6<(start-rim)@n<=6.
        or abs(eff['axial_travel_mm']-float((start-rim)@n)-5.5)>.25):return None
    # With the same independently observed grip after extraction, both
    # witnesses can positively identify the end of the stroke. In this
    # case use the locked rim in 3-D, not a zero lateral pixel offset.
    extraction=cfg.get('_depth_recovery') or {}
    reseat=bool(extraction.get('source')=='verified_extraction'
        and 0<onset*1.e9-extraction.get('stamp_ns',0)<25_000_000_000
        and a.phase=='near_seat' and a.supported and b.phase=='seated' and b.complete
        and a.confidence>=.75 and b.confidence>=.90 and a.lateral_mm<=.24
        and abs(a.depth_mm-b.depth_mm)<.06 and np.linalg.norm(rim-face.xyz)<.085
        and max(abs(s.side) for s in samples)<.044 and abs(bias)<.60
        and abs(eff.get('peak_nm',np.inf))<.48)
    depth=[]
    for s in samples:
        q=job.exposure_pose(s.stamp)
        if q is None:return None
        measured,R=tip_pose(q,cfg)
        corrected=measured+R[:,:2]@(np.array([upper,job.slip_mm[1]])-job.frozen_slip)
        if np.linalg.norm(job.corrected_tip(measured,R)-tip)>.10:return None
        for pos in (measured,corrected):
            u,v,g,y,t=errors(face,pos,R,cfg)
            depth.extend([-g,float((rim-pos)@n)])
            if not max(abs(y),abs(t))<math.radians(.65):return None
            if reseat:
                if (not abs(v)<.12 or not np.hypot(u,v)<min(.50,cfg['trial_entry_mm'])):return None
            elif not np.hypot(u,v)<.32:return None
        anchor=np.array([s.center,s.shoulder])
        if np.linalg.norm(shot.sleeve.shoulder-anchor)>1.35:return None
        if reseat:
            # Project the pre-stroke centre and the measured pitch onto
            # the plane at terminal depth along the locked normal. The
            # depth of the currently observed rim is not an input here.
            centre=rim+n*(5.5+float((corrected-rim)@n))
            pair=project(q,centre+face.points[:2]-face.xyz,shot.wrist.image.shape)
            if pair is None or not np.isfinite(pair).all():return None
            edge=pair[np.argsort(pair[:,0])]
            direction=edge[1]-edge[0]
            length=np.linalg.norm(direction)
            if not abs(length-s.span)<.65:return None
            rel=(edge.mean(axis=0)-anchor)/(length*length)
            if (not abs(rel@direction-s.side)<.006
                or not abs(rel@[-direction[1],direction[0]]-s.separation)<.008):return None
        else:
            model=expected_pair(cfg,5.5,anchor)
            if (model is None or abs(model[1]-s.span)>.86 or abs(model[2]-s.side)>.012
                or abs(model[3]-s.separation)>.012):return None
    if (not np.isfinite(depth).all() or min(depth)<5.25 or max(depth)>5.61 or np.ptp(depth)>.14
        or abs(a.optical_mm-np.median(depth))>.22):return None
    if reseat:
        from dataclasses import replace
        from .seam_reference import _Terminal
        from .seat_proof import height_conflict
        change=float((tip-corrected)@n)
        if not 0.<change<.17 or min(depth)<5.35 or np.ptp(depth)>.10:return None
        h1,h2=a.depth_mm+change,b.depth_mm+change
        if min(h1,h2)<5.35 or max(h1,h2)>5.61:return None
        if height_conflict(_Terminal(job,replace(a,depth_mm=h1),replace(b,depth_mm=h2))):return None
    image=project(q,face.points[:2],shot.wrist.image.shape)
    edge=np.asarray(shot.face.edge,float)
    if image is None or edge.shape!=(2,2) or not np.isfinite([image,edge]).all():return None
    error=max(np.linalg.norm(image[np.argsort(image[:,0])]-edge[np.argsort(edge[:,0])],axis=1))
    if not error<1.5:return None
    if not abs(eff.get('peak_nm',np.inf))<.48 and not exterior_peak(job,eff,now):return None
    state=job.arm.read()
    job.check_held(state)
    if state.get('motion_active',True) or any(not abs(j['dq_rad_s'])<=.04 for j in state['joints']):return None
    return dict(same_grip_projection=reseat,minimum_mm=min(depth),maximum_mm=max(depth),optical_mm=a.optical_mm,
                projection_px=error,shaft_bias=bias,upper_mm=upper,original_mm=job.slip_mm[0])

