"""Independent post-stroke evidence. No new motion, no increase in stroke depth.

A fixed tool offset can bias both forward kinematics and a marker-based
projection in the same direction. Compare with the measured *change* in the
length of exposed metal during the same stroke. Only synchronized, live
measurements are accepted. This module has no hardware writer.
"""
import numpy as np
from .axial_capture import fresh_capture
from .alignment import axes,errors
from .geometry_usb import tip_pose,project,delta
from .seating import recent_three
from .torque import sustained_load

def metal_trend(tracker,goal):
    """A length ratio is a cross-check, never an absolute depth sensor."""
    rows=getattr(tracker,'shaft',None)
    if rows is None or len(rows)<4:return None
    v=np.asarray(rows,float)
    if v.ndim!=2 or v.shape[1]!=4 or not np.isfinite(v).all():return None
    value=_shaft_fit(v,goal)
    if value is not None or len(v)<20:return value
    # A short reflection may stop the apparent metal end near the lip.
    # If it then rejoins the actual edge, the remainder must be a long
    # uninterrupted contraction with a uniquely fitted onset. Retain no
    # out-of-order, reversed, delayed or unregistered sequence.
    ns,z,mm,ref=v.T
    jumps=np.flatnonzero(np.diff(mm)>1.5)
    if (len(jumps)!=1 or np.min(np.diff(ns))<=0 or np.max(np.diff(ns))>145_000_000
        or np.ptp(ref)>.5 or np.min(np.diff(z))<-.10 or np.any(mm<3.)
        or z[0]<.25 or np.max(np.diff(mm))>2.5):return None
    start=int(jumps[0])+1
    if (start>len(v)//5 or z[start]>=1.4 or z[-1]-z[start]<2.5
        or mm[start]-mm[-1]<10. or np.max(np.diff(mm[start:]))>1.):return None
    tail=_shaft_fit(v[start:],goal)
    return tail if tail is not None and abs(tail)<=.28 else None

def _shaft_fit(v,goal):
    ns,z,mm,ref=v.T
    if (np.min(np.diff(ns))<=0 or np.ptp(ref)>.5 or not 18.<ref[0]<48.
        or np.ptp(z)<.88 or mm[0]-mm[-1]<4. or np.min(np.diff(z))<-.20
        or np.any(mm<3.)):return None
    # When the dark slot first overlaps the lip, a few early rows can
    # follow its reflection. Retain only a long, strictly supported later
    # series; never bridge a jump at depth or a reopened gap.
    jumps=np.flatnonzero(np.diff(mm)>2.5)
    if len(jumps):
        first=int(jumps[0])+1
        if (len(jumps)!=1 or first>len(z)//5 or z[first]>=1.40 or
            mm[first]-mm[first-1]>3.2 or len(z)-first<15 or
            mm[first]-mm[-1]<9. or np.ptp(z[first:])<2.5 or
            np.max(np.diff(ns[first:]))>145_000_000 or
            np.max(np.diff(mm[first:]))>1.):return None
        ns,z,mm,ref=v[first:].T
    residual=z-goal*(1.-mm/ref)
    # The projection rate changes with grip depth and a visible black
    # socket. Fit that slope as a nuisance parameter. The first intersection
    # with the original exposed length is the optical estimate of the rim.
    if len(z)>=6 and np.min(z)<1.45 and np.ptp(z)>1.6:
        drop=goal*(1.-mm/ref)
        X=np.column_stack((np.ones(len(z)),z))
        coef=np.linalg.lstsq(X,drop,rcond=None)[0]
        for _ in range(2):
            w=np.minimum(1.,.12/np.maximum(1.e-6,np.abs(drop-X@coef)))
            coef=np.linalg.lstsq(X*w[:,None],drop*w,rcond=None)[0]
        intercept,rate=coef
        if (not .58<rate<1.35 or np.percentile(abs(drop-X@coef),85)>.24):return None
        return float(-intercept/rate)
    middle=float(np.median(residual))
    if np.median(abs(residual-middle))>.25:return None
    return middle

def measured_bias(job,goal):
    """Resolve a one-pixel changing-background bias in exposed length.

    Retain raw numbers. A common optical response can only be measured
    before entry, with a just re-registered grip and a calibrated plane.
    Original estimated depth, stop position and motor signals stay intact.
    """
    tracker=getattr(job,'immersion',None)
    raw=metal_trend(tracker,goal)
    if raw is None or raw<=0. or raw>.65:return raw
    cfg=getattr(job,'cfg',{})
    ref=cfg.get('_depth_recovery') or {}
    if (ref.get('source')!='verified_extraction' or cfg.get('_plane_normal') is None
        or not getattr(job,'crossed_rim',False) or getattr(job,'completion_sent',False)
        or getattr(job,'coupled_shift',None) is not None or getattr(job,'frozen_slip',None) is None
        or np.linalg.norm(job.slip_mm-job.frozen_slip)>.15):return raw
    evidence=getattr(tracker,'lip_transition',())
    shaft=tracker.shaft
    if len(evidence)<3 or len(shaft)<12:return raw
    t,d,l,r=np.asarray(evidence,float).T
    if (not np.isfinite([t,d,l,r]).all() or np.min(np.diff(t))<=0
        or np.max(np.diff(t))>145_000_000 or not 0<shaft[0][0]-t[-1]<570_000_000
        or np.min(np.diff(d))<-.07 or np.ptp(d)<.34 or d[-1]<-.72
        or np.max(abs(r-shaft[0][3]))>.4 or np.any(abs(l-r)>7.)):
        return raw
    # In the last air frames the lit shaft blends into the dark mouth.
    # Use the common lower bound of the last two actual readings. Cap the
    # correction at one quantized sensor row, never at the residual itself.
    if (np.count_nonzero(l-r>=2.)<2 or np.max(l-r)<3.
        or l[-1]>l[-2]+1. or max(l[-2:])-min(l[-2:])>3.):return raw
    extra=min(1.,float(np.min((l-r)[-2:]))*.5)
    if extra<=0.:return raw
    adjusted=np.array(shaft,float)
    adjusted[:,3]+=extra
    value=_shaft_fit(adjusted,goal)
    if value is None or not 0.<raw-value<.26:return raw
    if not getattr(job,'_lip_correction_recorded',False):
        job.log('air_lip_transition',raw_mm=raw,corrected_mm=value,reference_px=r[-1],
                measured_px=l.tolist(),gap_mm=(-d).tolist(),delta_px=extra)
        job._lip_correction_recorded=True
    return value

def shoulder_contradiction(job,goal,state):
    """A one-way veto for an overestimated grasp extension. A shoulder
    measurement alone never establishes depth or authorizes any motion."""
    if (not state or state.depth_mm is None or not state.supported
        or state.phase!='near_seat' or not getattr(job,'_grasp_verified',False)
        and not getattr(job,'cfg',{}).get('_grasp_model',False)):return False
    shot=getattr(getattr(job,'tr',None),'latest',None)
    sleeve=getattr(shot,'sleeve',None)
    if (not sleeve or not getattr(sleeve,'shoulder_observed',False)
        or getattr(sleeve,'bright_transition',True) or sleeve.confidence<.76
        or shot.wrist.ns!=state.stamp_ns):return False
    rows=tuple(getattr(job.seats,'samples',()))
    if len(rows)!=3 or any(s.source!='marks' or s.obstructed or s.visible_metal_px is not None
                           for s in rows):return False
    if (np.ptp([s.shoulder for s in rows])>1.25 or np.ptp([s.center for s in rows])>1.25
        or abs(float(sleeve.shoulder[1])-np.median([s.shoulder for s in rows]))>2.5):return False
    import cv2 as cv
    import wrist
    from .geometry_usb import tool_offset
    from .plug_axis import local_rotation
    cfg=job.cfg
    P=local_rotation(cfg)
    origin=tool_offset(cfg)
    if getattr(job,'frozen_slip',None) is not None:
        origin[:2]+=job.slip_mm-job.frozen_slip
    # Cap at the independently calibrated in-hand reference where present.
    nominal=origin+P@np.array([-6.65,0.,.5*cfg['plug_width_mm']])
    k=wrist.K.copy();k[:2]*=3.
    def ray_point(pixel):
        r=cv.undistortPoints(np.asarray(pixel,float)[None,None,:],k,wrist.D)[0,0]
        line=wrist.A[:3,:3]@np.r_[r,1.]
        if abs(line[2])<.25:return None
        return wrist.A[:3,3]+line*((nominal[2]-wrist.A[2,3])/line[2])
    observed=ray_point(sleeve.shoulder)
    if observed is None:return False
    anchor=cfg.get('_grasp_shoulder')
    if anchor is not None:
        ref=ray_point(anchor)
        if ref is None:return False
        old=getattr(getattr(job,'hand_fit',None),'initial',None)
        if old is None:return False
        nominal=ref+(origin-(np.asarray(old.xyz)-[143.3,0.,0.]))
    error=P.T@(nominal-observed)
    if abs(error[1])>.25 or not np.isfinite(error).all():return False
    return bool(error[0]>.38 and state.depth_mm-error[0]<goal-.58)

def clear_travel(job,goal,bias):
    """Corroborate terminal movement using the whole measured shank history.
    Neither a contact torque nor the requested encoder endpoint is a vote.
    """
    if (bias is None or abs(bias)>.28 or abs(goal-5.5)>1.e-5
        or getattr(job,'completion_sent',False) or getattr(job,'completion_held',False)
        or getattr(job,'coupled_shift',None) is not None or getattr(job,'recovering',False)
        or getattr(job,'stroke_stage',None)!=2 or not getattr(job,'after_stroke_ns',0)):return False
    source=getattr(getattr(job,'immersion',None),'shaft',())
    if len(source)<14:return False
    frames=getattr(getattr(job,'seats',None),'shaft_history',())
    if len(frames)<12:return False
    marks={s.stamp:s.visible_metal_px for s in frames if s.visible_metal_px is not None}
    a=np.array([r for r in source if r[0] in marks and abs(marks[r[0]]-r[2])<.4],float)
    if len(a)<12 or not np.isfinite(a).all():return False
    ts,z,metal,ref=a.T
    if (np.min(np.diff(ts))<=0 or np.max(np.diff(ts))>150_000_000
        or not 0<job.after_stroke_ns-ts[-1]<1_450_000_000
        or not .25<z[0]<1.45 or z[-1]<3.25 or z[-1]-z[0]<2.35
        or np.min(np.diff(z))<-.10 or np.max(np.diff(metal))>1.
        or metal[0]-metal[-1]<11. or np.ptp(ref)>.4):return False
    # At least three independent samples in each half must progress,
    # with a common sign and small optical residuals.
    split=(z[-1]+z[0])*.5
    if min(np.sum(z>split),np.sum(z<=split))<3:return False
    slope,offset=np.polyfit(z,metal,1)
    return bool(-7.5<slope<-3. and np.percentile(abs(metal-(offset+slope*z)),90)<1.1)


def height_conflict(job):
    state=getattr(job,'immersion_state',None)
    other=getattr(job,'seat_estimate',None)
    if (state and other and state.stamp_ns==other.stamp_ns and state.supported and state.shortened
            and state.phase in ('entering','immersed') and other.phase in ('entering','captured')):
        # Visible shortening and capture alone are not terminal observations,
        # even if the nominal FK depth has entered the old success band.
        return True
    goal=getattr(job,'cfg',{}).get('seat_depth_mm',5.5)
    bias=measured_bias(job,goal)
    # A positive intercept means that the metal stayed fully exposed
    # after crossing the estimated plane. Apply the same one-sided veto to
    # every release path, including marker-projection-only confirmations.
    # A negative intercept can come from early occlusion by a bevel.
    if bias is not None and bias>.45:
        if not getattr(job,'depth_mismatch_reported',False):
            job.log('terminal_height_mismatch',metal_delta_mm=bias)
            job.depth_mismatch_reported=True
        return True
    if shoulder_contradiction(job,goal,state):
        if not getattr(job,'shoulder_discrepancy',False):
            job.log('shoulder_height_mismatch',depth_mm=state.depth_mm,metal_delta_mm=bias)
            job.shoulder_discrepancy=True
        return True
    if state and other and state.stamp_ns==other.stamp_ns and state.supported:
        # A residual while the tool is still loaded is not a bottom receipt.
        # Negative intercepts also occur on real beveled sockets: a portion
        # of the shaft is occluded *before* the tip crosses the plane.
        terminal=(state.phase=='near_seat' and other.phase=='seated'
                  and state.shortened and other.shortened and state.confidence>=.67
                  and other.confidence>=.7 and not state.conflict
                  and state.depth_mm is not None and other.depth_mm is not None)
        if terminal:
            depth=min(state.depth_mm,other.depth_mm)
            if depth<goal-.30:
                # The two views can carry different sub-millimetre origins.
                # Require a full optical history and pass through the stricter
                # release audit below. Never clear a large residual here.
                if not (goal-.36<=depth and bias is not None and abs(bias)<=.08
                        and abs(state.depth_mm-other.depth_mm)<.06
                        and clear_travel(job,goal,bias)):return True
            if bias is not None and bias<-.30:
                # The negative offset does not establish either depth or
                # contact. Accept only simultaneous independent seating
                # evidence and near-terminal axial travel, then apply every
                # existing jaw, motion, progress and force check below.
                if depth<goal-.15:return True
                if bias>=-2. and abs(state.depth_mm-other.depth_mm)<=.18:return False
    if bias is None or abs(bias)<=.6:return False
    if not getattr(job,'depth_mismatch_reported',False):
        job.log('terminal_height_mismatch',metal_delta_mm=bias)
        job.depth_mismatch_reported=True
    return True

def at_rest(job,tip,target,stamp,now):
    """A terminal proof for a closed-loop completion or small compensated slip."""
    if (not getattr(job,'crossed_rim',False) or not getattr(job,'engaged',False)
        or job.baseline is None or job.stroke_stage!=2 or not job.edge_mode
        or not fresh_capture(job,now) or getattr(job,'recovering',False)
        or getattr(job,'coupled_shift',None) is not None or not job.grip_ready()
        or job.effort is None or job.effort.error or job.frozen_slip is None
        or job.after_stroke_ns is None or not 0<now-job.after_stroke_ns<900_000_000):return False
    goal=job.cfg['seat_depth_mm']
    if abs(goal-5.5)>.0001:return False
    residual=measured_bias(job,goal)
    if residual is None or abs(residual)>.45:return False
    stamps=job.immersion.shaft
    if (not 0<now-stamps[-1][0]<1_500_000_000 or stamps[-1][0]>=job.after_stroke_ns
        or len(stamps)<6):return False
    # Cross-check against the independently retained contact exposures.
    # A copied terminal frame or reversed history cannot stand in for motion.
    exposures=tuple(job.seats.exposures)
    if (len(exposures)<3 or any(b.stamp<=a.stamp for a,b in zip(exposures,exposures[1:]))):return False
    visible={s.stamp:s.visible_metal_px for s in exposures if s.visible_metal_px is not None}
    linked=[v for v in stamps if v[0] in visible and abs(v[2]-visible[v[0]])<.4]
    # No auxiliary trajectory can substitute for direct measurements
    # retained by the independent contact observer. Cross-check the same
    # timestamps and metal values, including the start of this stroke.
    if len(linked)<2:return False
    if not job.completion_sent:
        onset=getattr(job.effort,'onset',None)
        if onset is None or not any(row[0]*1.e-9>onset for row in linked):return False
    continuous=clear_travel(job,goal,residual)
    if not continuous and (len(linked)<3 or linked[0][2]-linked[-1][2]<1.8):return False
    motion=job.immersion_state
    dual=getattr(job,'seat_estimate',None)
    paired=bool(continuous and abs(residual)<=.08 and dual is not None
        and dual.phase=='seated' and dual.stamp_ns==stamp and dual.shortened
        and dual.confidence>=.70 and dual.depth_mm is not None and dual.depth_mm>=goal-.36)
    band=.35 if paired else .25
    if (motion.phase!='near_seat' or not motion.shortened or not motion.supported
        or motion.conflict or motion.tip_suspect or motion.recovered_pair
        or motion.stamp_ns!=stamp or not motion.confidence>=.82
        or motion.depth_mm is None or motion.optical_mm is None or motion.lateral_mm is None
        or not motion.lateral_mm<=.32 or not -band<=motion.depth_mm-goal<=.25
        or not -band-.01<=motion.optical_mm-goal<=.26):return False
    # A round-off or sub-pixel shift at the visual seam is recoverable
    # only when the complete in-stroke metal history independently agrees.
    if max(abs(motion.depth_mm-goal),abs(motion.optical_mm-goal))>.205:
        if (not continuous and (abs(residual)>.13 or len(stamps)<10 or len(linked)<5
            or abs(linked[-1][2]-linked[0][2])<5.)):return False
        if abs(motion.depth_mm-motion.optical_mm)>(.09 if paired else .06) or motion.lateral_mm>.12:return False
    sample=tuple(job.seats.samples)
    if (not recent_three(sample,now,age_ns=150_000_000,span_ns=220_000_000)
        or sample[-1].stamp!=stamp or sample[0].stamp<=job.after_stroke_ns
        or job.seats.open_stamp is None or not 0<now-job.seats.open_stamp<8_000_000_000):return False
    from .overlap import short_seam
    if not all(s.source=='marks' and (s.hidden or short_seam(s)) and not s.obstructed and s.visible_metal_px is None
            and (s.sleeve_quality or 0.)>=.80 and 160.<s.span<185.
            and abs(s.side)<.052 and .48<s.separation<.61 and s.shadow<.078
            and s.dark_run_px is not None and 0<=s.dark_run_px<=11
            and s.tail_darkness is not None and 0<=s.tail_darkness<.65
            and s.tail_recovery is not None and .93<s.tail_recovery<1.10 for s in sample):return False
    if (np.ptp([s.span for s in sample])>.70 or np.ptp([s.side for s in sample])>.005
        or np.ptp([s.separation for s in sample])>.012):return False
    # Original aperture and new opening, no compensation for workpiece height.
    start,_,rim,angle,n=job.baseline
    a,b=(float((pt-tip)@n) for pt in (rim,target.xyz))
    tolerance=.25 if (abs(residual)<=.13 and len(stamps)>=10 and len(linked)>=5 and
                     abs(a-b)<.06 and min(a,b)>=goal-.25 and motion.lateral_mm<=.12
                     and linked[0][2]-linked[-1][2]>=5.) else .205
    if (continuous and abs(a-b)<.06 and motion.lateral_mm<=.12 and
        min(a,b)-max(0.,residual)>=goal-.54 and max(a,b)<=goal+.10):
        tolerance=band
    if (not max(abs(goal-a),abs(goal-b))<tolerance or np.linalg.norm(target.xyz-rim)>.20
        or abs(delta(target.angle,angle))>np.deg2rad(.5) or axes(target)[:,2]@n<.99995
        or (start-rim)@n<=0 or (start-tip)@n<goal-.10):return False
    shift=job.slip_mm-job.frozen_slip
    slip=job.grip_slip
    if (slip.stamp_ns!=stamp or slip.status not in ('stable','shift') or slip.confidence<.76
        or abs(slip.rotation_deg)>.92 or abs(slip.opening_delta)>.008
        or abs(shift[0])>.65 or abs(shift[1])>.10 or not np.isfinite(shift).all()
        or abs(slip.axial_mm-job.slip_mm[0])>.04 or abs(slip.lateral_mm-job.slip_mm[1])>.04):return False
    # A changed grip must have been independently re-observed before the last
    # bounded completion. A new slip during that movement vetoes this proof.
    if abs(shift[0])>.18 and (not job.completion_sent or not job.completion_held
            or job.motion_slip is None or np.linalg.norm(job.motion_slip-job.slip_mm)>.16):return False
    shot=job.tr.latest
    if (not shot or not shot.live() or shot.cam is not job.d.cam or shot.wrist.ns!=stamp
        or shot.seat is not sample[-1] or shot.held is not None or not shot.face
        or shot.face.edge is None or getattr(shot.face,'recenter_only',False)
        or getattr(shot.face,'measured_marks',0)<2 or getattr(shot.face,'housing',None) is not None
        or shot.sleeve is None or not shot.sleeve.shoulder_observed
        or shot.sleeve.bright_transition or shot.sleeve.confidence<.78):return False
    shoulder=np.array([sample[-1].center,sample[-1].shoulder])
    if np.linalg.norm(shoulder-shot.sleeve.shoulder)>2.5:return False
    for s in sample:
        q=job.exposure_pose(s.stamp)
        if q is None:return False
        raw,r=tip_pose(q,job.cfg)
        fitted=job.corrected_tip(raw,r)
        if np.linalg.norm(fitted-tip)>.125:return False
        along,across,gap,yaw,tilt=errors(target,fitted,r,job.cfg)
        if (not np.isfinite([along,across,gap,yaw,tilt]).all() or np.hypot(along,across)>.32
            or abs(gap+goal)>max(.21,tolerance) or max(abs(yaw),abs(tilt))>np.deg2rad(1.1)):return False
    uv=project(q,target.points[:2],shot.wrist.image.shape)
    measured=np.asarray(shot.face.edge,float)
    if uv is None or measured.shape!=(2,2) or not np.isfinite(measured).all():return False
    if np.max(np.linalg.norm(uv[np.argsort(uv[:,0])]-measured[np.argsort(measured[:,0])],axis=1))>1.5:return False
    effort=job.last_effort or {}
    if (effort.get('status')!='measured' or effort.get('samples',0)<25
        or not 0<=effort.get('max_gap_ms',np.inf)<=45 or sustained_load(effort)
        or not abs(effort.get('tail_nm',np.inf))<.20
        or not effort.get('axial_travel_mm',0.)>.60):return False
    if not abs(effort.get('peak_nm',np.inf))<.48 and not exterior_peak(job,effort,now):return False
    state=job.arm.read()
    job.check_held(state)
    if state.get('motion_active') or any(abs(j['dq_rad_s'])>.04 for j in state['joints']):return False
    job.log('registered_seat',depth_mm=min(a,b),shaft_delta_mm=residual,
            shoulder_mm=motion.optical_mm,slip_mm=shift,completion=job.completion_sent,
            verified_trajectory=continuous,paired_seating=paired)
    job.seats._verified_window=(now,sample)
    return True

def exterior_peak(job,summary,now_ns):
    """Distinguish an old approach transient from an in-socket obstruction.

    This is a read-only *post*-stroke check. It cannot unstop an interrupted
    path, authorize travel, clear a fault or increase effort. A high command
    following error with no new sensor samples cannot pass.
    """
    if (not job.baseline or not job.after_stroke_ns or job.completion_sent or
            job.completion_held or job.effort.error or not job.rolling_entry or
            not getattr(job,'rolling_proof',None) or job.rolling_proof[0] is not job.baseline
            or not .48<=summary.get('peak_nm',0.)<=.90 or summary.get('load_break')
            or not abs(summary.get('tail_nm',np.inf))<.12
            or not .1<summary.get('peak_after_s',0.)<2.5
            or not job.crossed_rim or not job.axial_latched or job.stroke_stage!=2):
        return False
    trace=job.effort
    if (not getattr(trace,'onset',None) or not hasattr(trace,'samples')
        or not hasattr(trace,'kin') or not hasattr(trace,'lock')):return False
    now=now_ns*1.e-9
    peak=trace.onset+summary['peak_after_s']
    if not .65<now-peak<5.:return False
    with trace.lock:
        rows=[r for r in trace.samples if trace.onset-.42<=r[0]<=now]
    if len(rows)<64 or now-rows[-1][0]>.045:return False
    x,q,v=map(np.asarray,zip(*rows))
    if (not all(np.isfinite(a).all() for a in (x,q,v)) or np.max(np.diff(x))>.045
        or np.min(np.diff(x))<=0 or np.count_nonzero(x<trace.onset)<12):return False
    from .torque import tool_projection
    _,_,rim,_,n=job.baseline
    torque=v[:,:7]-np.array([trace.kin.gravity_torque(a) for a in q])
    torque-=np.median(torque[x<trace.onset],axis=0)
    # All motor readings, not a fitted peak or an image extrapolation.
    points,jac=map(np.array,zip(*(tool_projection(a,n,job.cfg) for a in q)))
    norm=np.linalg.norm(jac,axis=1)
    if norm.min()<1.e-8:return False
    load=-np.sum(jac*torque,axis=1)/norm
    gap=(points-rim)@n
    index=np.argmin(abs(x-peak))
    large=(abs(load)>=.48)&(x>=trace.onset)
    final=(x>=now-.14)
    if not large.any() or not np.isfinite([load,gap]).all():return False
    confirmed_air_peak=False
    if np.min(gap[large])<1.5:
        # Reconstruct the last approach interval, even if the encoder log
        # contains a modest plateau. Require continuous measured advance,
        # still-visible metal on BOTH sides and a subsequent unloaded
        # interval before the lip. No motor torque cutoff is changed.
        tails=large&(gap<1.5)
        window=(x>=np.min(x[tails])-.025)&(x<=np.max(x[tails])+.025)
        if (np.min(gap[tails])<.75 or np.max(load[tails])>.60 or np.median(load[tails])>.55
            or np.min(load[tails])<0.
            or np.ptp(x[tails])>.18 or np.max(abs(load[gap<=.65]),initial=0.)>.38
            or np.count_nonzero(window)<4 or np.max(np.diff(gap[window]))>.005
            or gap[window][0]-gap[window][-1]<2.*np.ptp(x[window])):return False
        stamps=[s.stamp*1.e-9 for s in job.seats.exposures
                if s.source=='marks' and s.visible_metal_px is not None and
                s.visible_metal_px>=26. and not s.obstructed and not s.hidden and not s.entering]
        if not (any(0.<np.min(x[tails])-t<.10 for t in stamps) and
                any(0.<t-np.max(x[tails])<.10 for t in stamps) and
                sum(np.min(x[tails])-.04<t<np.max(x[tails])+.04 for t in stamps)>=3):return False
        if np.count_nonzero((x>np.max(x[tails]))&(gap>.1)&(abs(load)<.24))<4:return False
        if gap[index]<1.5 or np.max(load[tails])>.55:
            # A re-grasp can put the same free-motion peak closer to the
            # measured rim. It must finish before the final approach and
            # stay unloaded throughout insertion. This cannot authorize a
            # stopped path to move again.
            confirmed_air_peak=bool((job.cfg.get('_depth_recovery') or {}).get('source')=='verified_extraction'
                 and job.cfg.get('_plane_normal') is not None
                 and np.max(abs(load[gap<=.65]),initial=0.)<.20
                 and np.min(gap[tails])>=.80 and np.ptp(gap[tails])>.30
                 and min(gap[index],float(gap[window][0]))>1.
                 and clear_travel(job,job.cfg['seat_depth_mm'],measured_bias(job,job.cfg['seat_depth_mm'])))
            if not confirmed_air_peak:return False
    if ((gap[index]<1.5 and not confirmed_air_peak) or np.min(x[final])<=peak
        or np.max(load[abs(x-peak)<.035])<summary['peak_nm']-.04
        or np.max(abs(load[final]))>.24 or np.ptp(gap[final])>.12
        or np.max(abs(load[gap<.5]),initial=0.)>.38
        or not np.any((x>peak+.08)&(gap>0.)&(abs(load)<.22))
        or gap[index]-gap[-1]<6.5):return False
    job.log('exterior_peak_confirmed',gap_at_peak_mm=float(gap[index]),
            current_nm=float(np.median(load[final])),travel_after_peak_mm=float(gap[index]-gap[-1]))
    return True
