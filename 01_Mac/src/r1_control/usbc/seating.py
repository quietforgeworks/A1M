"""Visual evidence of seating on the fixed, four-mark charger."""
from dataclasses import dataclass
from collections import deque
import math
import numpy as np
import cv2 as cv

@dataclass(frozen=True)
class Contact:
    stamp:int
    center:float
    shoulder:float
    span:float
    side:float
    separation:float
    shadow:float
    hidden:bool
    obstructed:bool
    flush:bool=False
    visible_metal_px:float|None=None
    sleeve_quality:float|None=None
    source:str='marks'
    # Direct centre-strip photometry, in sleeve coordinates. A dark run can
    # include the mouth of the socket. It is not an inferred metal length.
    dark_run_px:int|None=None
    tail_darkness:float|None=None
    tail_recovery:float|None=None
    @property
    def seated(self):
        return (self.hidden and not self.obstructed and abs(self.side)<.047 and
                ((.455<=self.separation<=.540 and self.shadow<.09) or
                 (self.flush and .49<=self.separation<=.60 and self.shadow<.082)))
    @property
    def entering(self):
        return abs(self.side)<.068 and .395<=self.separation<.64 and self.shadow<.16

_UNSET=object()


def _visible_length(strip, column, shoulder):
    """Length to a measured transverse end. A hidden tip has no inferred length."""
    outer=(strip[:,4:8].mean(1)+strip[:,-8:-4].mean(1))*.5
    # At least four rows of metallic sidewalls and a matching end edge.
    # Do not turn the short seam of a seated shoulder into exposed metal.
    contrast=outer-column
    grad=np.gradient(column)
    y=shoulder
    band=np.arange(y+9,y+45)
    score=abs(grad[band])+.08*(abs(contrast[band-4])-abs(contrast[band+5]))
    end=int(band[np.argmax(score)])
    # A blurred seam at the shoulder produces 9--12 px of correlated
    # contrast. A metallic section must extend beyond that seam, and the
    # maximum cannot be a clipped search-window endpoint.
    if end-y<14 or end==band[-1]:return None
    if abs(grad[end])<1.6 or abs(contrast[end-4])-abs(contrast[end+5])<5.:return None
    rows=np.arange(y+3,end-2)
    if len(rows)<4:return None
    dx=.5*(strip[rows,2:]-strip[rows,:-2])
    left=dx[:,5:15];right=dx[:,24:34]
    ok=((left.min(1)<-1.25)&(right.max(1)>1.25)&(contrast[rows]>8.))|(
        (left.max(1)>1.25)&(right.min(1)<-1.25)&(contrast[rows]<-8.))
    if np.count_nonzero(ok)<max(4,math.ceil(len(rows)*.56)):return None
    if not (np.any(ok[:5]) and np.any(ok[-5:])):return None
    return float(end-y)


def contact(im,edge,stamp,*,sleeve=_UNSET):
    """Evaluate an observed sleeve in its own image axis, independently of the tip."""
    if edge is None or im.shape[:2]!=(1080,1920):return None
    if sleeve is _UNSET:
        from .grip_pose import measure_sleeve
        sleeve=measure_sleeve(im)
    if sleeve is None or not sleeve.shoulder_observed or sleeve.confidence<.50:return None
    # A bright transition is useful for slip tracking only. It cannot
    # establish a seated dark seam or license a stroke.
    if getattr(sleeve,'bright_transition',False):return None
    a,b=sorted(np.asarray(edge,dtype=float),key=lambda pt:pt[0])
    w=b-a;span=np.linalg.norm(w)
    if not 115<span<230 or abs(w[1])>.25*span:return None
    mid=(a+b)/2
    slope=float(np.tan(np.deg2rad(sleeve.image_tilt_deg)))
    # Rectify the sampling strip, not the evidence. Evaluate the gradients
    # independently because a metal edge may be absent after seating.
    x0,y0=map(float,sleeve.shoulder)
    yy=np.arange(-16,63,dtype=np.float32)
    uu=(x0+yy*slope)[:,None]+np.arange(-20,21,dtype=np.float32)
    vv=np.broadcast_to(yy[:,None]+y0,uu.shape)
    if uu.min()<1 or uu.max()>=1919 or vv.min()<1 or vv.max()>=1079:return None
    raw=cv.remap(im,uu,vv,cv.INTER_LINEAR)
    strip=cv.GaussianBlur(cv.cvtColor(raw,cv.COLOR_BGR2GRAY),(5,5),1.1).astype(float)
    col=strip[:,14:27].mean(1)
    rise=np.gradient(col)
    band=np.arange(12,21)
    y=int(band[np.argmax(-rise[band]-.20*abs(band-16))])
    if -rise[y]<2.0:return None
    shoulder=np.array([x0+(y-16)*slope,y0+y-16])
    tail=col[y:y+45]
    bg=np.median(tail[30:44])
    trough=int(np.argmin(tail[:24]))
    recovery=np.flatnonzero(tail[trough:]>=bg*.73)
    shadow=(trough+int(recovery[0]) if len(recovery) else 45)/span
    exposed=_visible_length(strip,col,y)
    # Measured metal always vetoes flush/seated appearance.
    hidden=bool(exposed is None and bg>47 and tail[trough]<bg*.52 and np.median(tail[13:25])>bg*.72)
    rel=mid-shoulder
    from .post_safety import hand_at_contact
    covered=hand_at_contact(im,sleeve,a,b)
    side=float(rel@(w/span)/span)
    separation=float(rel@np.array([-w[1],w[0]])/span**2)
    if not covered and not hidden and shadow<=.10 and separation>.66:
        from .overlap import exposed_end
        lit=exposed_end(strip,y,span,sleeve,separation)
        if lit is not None:
            exposed=lit
            shadow=lit/span
    flush=bool(exposed is None and not covered and 169.5<span<181.5 and abs(side)<.044
        and .49<=separation<=.60 and shadow<.082 and bg>47
        and np.median(tail[13:25])>.78*bg and -rise[y]>=2.)
    run=darkness=returned=None
    if not covered and len(col)>=y+58:
        line=col[y:y+60]
        background=float(np.median(line[44:60]))
        if background>=65:
            value=np.maximum(0.,1.-line/background)
            dark=value>.13
            run=next((k-2 for k in range(2,46) if not dark[k:k+4].any()),44)
            darkness=float(np.sum(value[16:40]))
            returned=float(np.mean(line[16:32])/background)
    return Contact(stamp,float(shoulder[0]),float(shoulder[1]),float(span),side,separation,
                   float(shadow),hidden or flush,covered,flush,exposed,sleeve.confidence,
                   dark_run_px=run,tail_darkness=darkness,tail_recovery=returned)


def recent_three(samples,now_ns,*,age_ns=250_000_000,span_ns=350_000_000):
    """Only independent exposures from one fresh window can authorise motion."""
    return (len(samples)==3 and samples[0].stamp<samples[1].stamp<samples[2].stamp
            and 0<=now_ns-samples[-1].stamp<age_ns
            and samples[-1].stamp-samples[0].stamp<=span_ns
            and all(np.isfinite((s.span,s.side,s.separation,s.shadow)).all()
                    and s.span>0 and s.shadow>=0 for s in samples))


class SeatHistory:
    def __init__(self):
        self.samples=deque(maxlen=3)
        self.open_stamp=None;self.exposures=deque(maxlen=96)
        self.shaft_history=deque(maxlen=96)
        self.last_stamp=None
        self._verified_window=None
    def add(self,sample):
        self._verified_window=None
        if sample is None:
            self.samples.clear()
            return
        if self.last_stamp is not None:
            if sample.stamp<=self.last_stamp:return
            if sample.stamp-self.last_stamp>550000000:self.samples.clear()
        self.last_stamp=sample.stamp
        if sample.separation>.69 and not sample.obstructed and not sample.hidden:
            self.open_stamp=sample.stamp
        if not sample.hidden and not sample.obstructed and .63<sample.separation<.9 and abs(sample.side)<.05:
            self.exposures.append(sample)
        # Verification of a changing metal length is not tied to a
        # narrow shoulder offset. Retain only independently visible ends.
        if (not sample.hidden and not sample.obstructed and getattr(sample,'source',None)=='marks'
            and getattr(sample,'visible_metal_px',None) is not None
            and (getattr(sample,'sleeve_quality',0.) or 0.)>=.80
            and .52<sample.separation<.95 and abs(sample.side)<.068):
            self.shaft_history.append(sample)
        self.samples.append(sample)
    def seated_frames(self,now_ns):
        if self._verified_window is not None:
            when,frames=self._verified_window
            if (0<=now_ns-when<100_000_000 and len(self.samples)==3
                    and all(a is b for a,b in zip(frames,self.samples))
                    and recent_three(self.samples,now_ns,age_ns=150_000_000,span_ns=200_000_000)):
                return True
        return (recent_three(self.samples,now_ns,age_ns=300_000_000,span_ns=400_000_000)
                and self.samples[-1].stamp-self.samples[0].stamp<400000000
                and all(s.seated for s in self.samples)
                and np.ptp([s.separation for s in self.samples])<.02
                and np.ptp([s.side for s in self.samples])<.02)
    def confirmed(self,now_ns=None):
        if len(self.samples)!=3 or self.open_stamp is None:return False
        # A recorded frame can explicitly serve as the replay clock. Live
        # callers must supply their own monotonic time, including after holds.
        if now_ns is None:now_ns=self.samples[-1].stamp
        if not self.seated_frames(now_ns):return False
        if not self.open_stamp<self.samples[0].stamp or now_ns-self.open_stamp>=12_000_000_000:return False
        if any(s.flush for s in self.samples):
            ratio=np.median([s.separation for s in self.samples])
            width=np.median([s.span for s in self.samples])
            if not any(0<self.samples[0].stamp-s.stamp<3_000_000_000 and
                       s.separation-ratio>=.09 and width-s.span>=3.0 for s in self.exposures):return False
        return True


def expected_pair(cfg,depth,shoulder):
    """Expected near marks in the calibrated wrist frame for an aligned plug.

    The sleeve stays in the gripper while perspective shifts the marker pair.
    The model only evaluates evidence and never changes camera measurements.
    """
    import wrist
    from .geometry_usb import tool_offset
    w,h=cfg['dot_width_mm']/2.,cfg['dot_length_mm']/2.
    from .plug_axis import local_rotation
    # The contact origin is the measured aperture. The printed markers are
    # relative to their own centre, which may be offset in the plug's YZ plane.
    offset=np.asarray(cfg.get('_rim_tool_yz_mm',(0.,0.)),float)
    if offset.shape!=(2,) or not np.isfinite(offset).all():return None
    marks=np.array([[-depth,-w,h],[-depth,w,h]])-[0.,offset[0],offset[1]]
    xyz=tool_offset(cfg)+marks@local_rotation(cfg).T
    C=wrist.A;K=wrist.K.copy();K[:2]*=3.
    local=(xyz-C[:3,3])@C[:3,:3]
    if not np.isfinite(local).all() or np.min(local[:,2])<=0:return None
    edge=cv.projectPoints(local,np.zeros(3),np.zeros(3),K,wrist.D)[0].reshape(2,2)
    edge=edge[np.argsort(edge[:,0])]
    d=edge[1]-edge[0];span=float(np.linalg.norm(d))
    if not 115.<span<230.:return None
    rel=edge.mean(0)-shoulder
    side=float(rel@d/span**2)
    ratio=float(rel@np.array([-d[1],d[0]])/span**2)
    return edge,span,side,ratio


def metal_contradiction(job):
    """Veto an apparent seam if the measured metal stayed fully exposed.

    The same three real exposures must show substantial approach of the rim
    AND an almost unchanged exposed ferrule. A missing edge by itself is
    deliberately not interpreted as a contradiction.
    """
    ref=getattr(job,'stroke_reference',None)
    onset=getattr(getattr(job,'effort',None),'onset',None)
    if (not ref or onset is None or job.after_stroke_ns is None
        or (ref.get('metal_px') or 0.)<22.):return False
    rows=[s for s in job.seats.exposures if onset<s.stamp*1.e-9 and s.stamp<job.after_stroke_ns
          and s.visible_metal_px is not None and (s.sleeve_quality or 0.)>=.80
          and ref['ratio']-s.separation>.125 and s.span-ref['span']>6.]
    if len(rows)<3:return False
    return (all(0<b.stamp-a.stamp<=130_000_000 for a,b in zip(rows[-3:],rows[-2:]))
            and min(s.visible_metal_px for s in rows[-3:])>=.90*ref['metal_px'])


def verified_projection(job,tip,face,stamp,now_ns):
    """Independent completion proof for a stationary, observed full stroke.

    This path uses a stricter mechanical and visual test. In particular it is
    not an alternative to the common-motion or re-grip safety checks. A
    short seam without observed progressive shortening is insufficient.
    """
    from .alignment import axes,errors
    from .geometry_usb import tip_pose,delta
    if (not job.engaged or job.contact_sent or job.stroke_stage!=2
        or job.baseline is None or job.effort is None or job.effort.error
        or getattr(job,'coupled_shift',None) is not None or getattr(job,'recovering',False)
        or getattr(job,'completion_sent',False) or getattr(job,'completion_held',False)
        or getattr(job,'slip_tracker',None) is None or job.frozen_slip is None
        or not job.edge_mode or not job.grip_ready()):return False
    samples=tuple(job.seats.samples)
    if (not recent_three(samples,now_ns,age_ns=150_000_000,span_ns=200_000_000)
        or job.seats.open_stamp is None or not 0<now_ns-job.seats.open_stamp<3_000_000_000
        or samples[-1].stamp!=stamp or job.after_stroke_ns is None
        or not job.after_stroke_ns<samples[0].stamp
        or now_ns-job.after_stroke_ns>750_000_000):return False
    if not all(s.hidden and not s.obstructed and s.visible_metal_px is None
        and (s.sleeve_quality or 0.)>=.80 and 169.5<s.span<181.5
        and .49<=s.separation<=.60 and s.shadow<.082 for s in samples):return False
    if (np.ptp([s.side for s in samples])>.006 or np.ptp([s.span for s in samples])>.6
        or np.ptp([s.separation for s in samples])>.012):return False
    slip=job.grip_slip
    change=job.slip_mm-job.frozen_slip
    if not (slip.status=='stable' and slip.stamp_ns==stamp and slip.confidence>=.80
        and abs(slip.rotation_deg)<.4 and abs(slip.opening_delta)<.006
        and abs(change[0])<.15 and abs(change[1])<.08):return False
    shot=job.tr.latest
    if (not shot or not shot.live() or shot.cam is not job.d.cam
        or shot.wrist.ns!=stamp or shot.held is not None or shot.seat is not samples[-1]
        or not shot.face or shot.face.edge is None or getattr(shot.face,"recenter_only",False)
        or getattr(shot.face,"measured_marks",0)<2):return False
    summary=job.last_effort
    onset=getattr(job.effort,"onset",None)
    if (not summary or summary.get('status')!='measured' or onset is None
        or summary.get('samples',0)<30 or not 0<=summary.get('max_gap_ms',math.inf)<=45
        or not abs(summary.get('peak_nm',math.inf))<.48
        or not abs(summary.get('tail_nm',math.inf))<.20
        or summary.get('load_break') or not 0<now_ns*1.e-9-onset<3.):return False
    start,rotation,rim,angle,n=job.baseline
    gap=float((start-rim)@n)
    goal=job.cfg['seat_depth_mm']
    rolling=getattr(job,'rolling_proof',None)
    window=None
    if gap>3.5:
        if (gap>6. or not getattr(job,'rolling_entry',False) or not rolling
                or rolling[0] is not job.baseline):return False
        window,gaps=rolling[1:]
        from .insertion_guard import entry_frames
        if (len(window)!=3 or len(gaps)!=3 or not entry_frames(window,window[-1].stamp)
                or not onset<window[0].stamp*1.e-9 or window[-1].stamp>=job.after_stroke_ns
                or not all(0.<z<=3.5 for z in gaps) or np.ptp(gaps)>.75):return False
    if (abs(goal-5.5)>1.e-8 or not 0.<gap or
        np.linalg.norm(face.xyz-rim)>.20 or abs(delta(angle,face.angle))>math.radians(.5)
        or axes(face)[:,2]@n<math.cos(math.radians(.5))):return False
    travel,depth,remaining=insertion_progress(job.baseline,tip,face,goal)
    if not (abs(remaining)<=.12 and abs(float((rim-tip)@n)-goal)<=.12
        and abs(float((face.xyz-tip)@n)-goal)<=.12
        and abs(summary.get('axial_travel_mm',math.inf)-gap-goal)<=.15):return False
    # Validate the final three distinct exposure poses independently rather
    # than inferring depth from the same image feature in question.
    for s in samples:
        q=job.exposure_pose(s.stamp)
        if q is None:return False
        raw,r=tip_pose(q,job.cfg)
        da,db,g,yaw,tilt=errors(face,raw,r,job.cfg)
        if not (abs(da)<=.15 and abs(db)<=.10 and abs(g+goal)<=.12
            and abs(float((rim-raw)@n)-goal)<=.12 and np.linalg.norm(tip-raw)<.15
            and abs(yaw)<math.radians(.5) and tilt<math.radians(.5)):return False
    prior=window if window is not None else [s for s in job.seats.exposures if 0<onset-s.stamp*1.e-9<=.35][-3:]
    if len(prior)!=3 or not all(s.visible_metal_px is not None and s.visible_metal_px>=22.
                              and (s.sleeve_quality or 0.)>=.80 for s in prior):return False
    prior_end=window[-1].stamp if window is not None else round(onset*1.e9)
    if not recent_three(prior,prior_end,age_ns=150_000_000,span_ns=200_000_000):return False
    shoulder=np.median([[s.center,s.shoulder] for s in prior],axis=0)
    before=expected_pair(job.cfg,-float(np.median(gaps)) if window is not None else -gap,shoulder)
    after=expected_pair(job.cfg,goal,shoulder)
    if before is None or after is None:return False
    edge=np.asarray(shot.face.edge,float)
    if (edge.shape!=(2,2) or not np.isfinite(edge).all()
        or np.max(np.linalg.norm(edge[np.argsort(edge[:,0])]-after[0],axis=1))>1.5):return False
    for group,expected in ((prior,before),(samples,after)):
        for i,s in enumerate(group):
            prediction=(expected_pair(job.cfg,-gaps[i],shoulder)
                        if window is not None and group is prior else expected)
            if (prediction is None or not abs(s.span-prediction[1])<.85 or not abs(s.side-prediction[2])<.008
                or not abs(s.separation-prediction[3])<.015
                or not np.linalg.norm([s.center-shoulder[0],s.shoulder-shoulder[1]])<1.6):return False
    s0=np.median([s.side for s in prior])
    sf=np.median([s.side for s in samples])
    if abs((sf-s0)-(after[2]-before[2]))>=.006:return False
    # Require real shortening in the same stroke, between the initial
    # visible head and its disappearance. A fabricated seam alone fails.
    metal=float(np.median([s.visible_metal_px for s in prior]))
    mid=[s for s in job.seats.exposures if onset<s.stamp*1.e-9 and s.stamp<job.after_stroke_ns
         and s.visible_metal_px is not None and s.visible_metal_px<metal*.8
         and s.span>before[1]+3. and s.separation<before[3]-.09
         and (s.sleeve_quality or 0.)>=.80]
    if len(mid)<3 or not all(0<b.stamp-a.stamp<=130_000_000 for a,b in zip(mid[-3:],mid[-2:])):return False
    if (mid[0].visible_metal_px-mid[-1].visible_metal_px<3.
        or mid[-1].visible_metal_px>metal*.65):return False
    # Check that exposed metal became shorter *while* advancing. A static
    # dark line or a late overlay cannot replace this independent history.
    depths=[]
    for s in mid[-3:]:
        q=job.exposure_pose(s.stamp)
        if q is None:return False
        raw,_=tip_pose(q,job.cfg)
        d=float((rim-raw)@n)
        model=expected_pair(job.cfg,d,shoulder)
        if (model is None or not .6<d<4.5 or abs(s.side-model[2])>.008
            or abs(s.separation-model[3])>.015 or abs(s.span-model[1])>1.2
            or abs(s.visible_metal_px/metal-(1.-d/goal))>.18):return False
        depths.append(d)
    if not depths[0]<depths[1]<depths[2]:return False
    state=job.arm.read()
    job.check_held(state)
    if state.get('motion_active') or any(abs(j["dq_rad_s"])>.04 for j in state['joints']):return False
    job.log("projected_seat",travel_mm=travel,depth_mm=depth,visible_before_px=metal,
            intermediate_frames=len(mid),side_before=s0,side_final=sf,
            expected_side_before=before[2],expected_side_final=after[2])
    # The immediate jaw interlock may consume this exact window once. Any
    # new frame or time expiry invalidates it. Raw contact data is unchanged.
    job.seats._verified_window=(now_ns,samples)
    return True

def relative_seat(baseline,tip,target,depth_mm,*,partial=False):
    """Do not count base motion, lateral slip or a moving face as insertion."""
    start,_,face,angle,n=baseline
    travel,depth,remaining=insertion_progress(baseline,tip,target,depth_mm)
    face_shift=target.xyz-face
    move=tip-start-face_shift
    lateral=float(np.linalg.norm(move-n*(move@n)))
    relative=float(-move@n)
    stable=bool(np.linalg.norm(face_shift[:2])<=3 and abs(face_shift@n)<.75
                and abs(np.sin(target.angle-angle))<=np.sin(.14) and lateral<.95)
    good=(stable and abs(remaining)<=.65 and travel>=.65 and relative>=.65)
    return bool(good),dict(travel=travel,penetration=depth,remaining=remaining,
                           stable=stable,lateral=lateral,relative=relative,partial=partial)

def insertion_progress(baseline,tip,target,depth_mm):
    """Positive penetration along the locked axis. Count only the smaller
    of travel relative to the initial rim and the currently observed rim."""
    start,_,face,_,n=baseline
    measured=float((start-tip)@n)
    gap=float((start-face)@n)
    live=float((target.xyz-tip)@n)
    depth=min(measured-gap,live)
    return measured,depth,depth_mm-depth

def seated_after_settling(history,baseline,tip,target,effort,now_ns):
    """Independent check for a partly captured connector moving with the face.
    Require recent exposure, an observed load break with travel, a stable
    seated shoulder, and low transverse motion in the workpiece frame."""
    if not baseline or not effort or effort.get('status')!='measured':return False
    event=effort.get('load_break')
    if not event or not (0<=now_ns*1e-9-event['end_s']<2.):return False
    if not history.seated_frames(now_ns):return False
    if history.samples[0].stamp*1e-9<event["end_s"]:return False
    # Use the last sample BEFORE the load break, not a later frame where
    # the metal tip is already partly hidden.
    prev=next((s for s in reversed(history.exposures)
               if 0<=event['start_s']-s.stamp*1e-9<3.),None)
    if prev is None:return False
    if prev.separation-np.median([s.separation for s in history.samples])<.09:return False
    start,_,face,angle,n=baseline
    move=target.xyz-face
    relative=(tip-start)-move
    lateral=relative-n*(relative@n)
    gap=float((start-face)@n)
    gap_ok=0<gap<1.5
    if all(s.flush for s in history.samples) and (not gap_ok or any(s.separation>.54 for s in history.samples)):
        # A full stroke may start higher. Subtract the entire free motion
        # before testing depth, and require a real width change since entry.
        gap_ok=(0<gap<=6. and history.confirmed(now_ns) and
                np.median([s.span for s in history.samples])-prev.span>=3. and
                float((start-tip)@n)-gap>=3.2)
    return bool(gap_ok and float((start-tip)@n)-gap>=3.2 and
                float((start-tip)@n)>=3.2 and float((target.xyz-tip)@n)>=3.2 and
                np.linalg.norm(lateral)<.95 and np.linalg.norm(move)<5 and
                abs(move@n)<.75 and abs(np.sin(target.angle-angle))<.055 and
                event['drop_nm']>=.15 and event['travel_mm']>=1.5)
