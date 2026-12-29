"""Contact monitoring and withdrawal via the existing Cartesian adapter."""
import math,time
import numpy as np
from .torque import tool_projection
from .seating import recent_three

from .continuation import AwaitObservation
from .overlap import visible_shank

class Blocked(RuntimeError):
    """Request cancellation of the current axial path before re-observing."""

class LostRetreatView(Blocked):
    pass

class EntryRecheck(Blocked):
    """Revoke a rolling approach before entry and require a fresh landing."""

class OutsideOffset(EntryRecheck):
    """A geometric offset with the metal tip still observed outside."""

class NearRimOffset(OutsideOffset):
    """An offset near the rim eligible for a checked in-plane correction."""

def entry_axes(along,across,gap,turn,tilt):
    return (0<gap<=6 and abs(along)<=.32 and abs(across)<=.24
            and abs(turn)<=math.radians(1.1) and tilt<=math.radians(1.1))

def entry_frames(samples,now):
    return bool(recent_three(samples,now)
        and all(not s.obstructed and not s.hidden and abs(s.side)<.048 and .64<s.separation<.98 for s in samples)
        and np.ptp([s.side for s in samples])<=.018
        and np.ptp([s.separation for s in samples])<=.035
        and np.ptp([s.span for s in samples])<=2.5)

def grip_entry(job,samples,now,gap):
    """Use the expected off-axis shoulder of this grasp, only for free entry.
    Do not alter the raw frames, the geometric fit, or any release evidence.
    """
    if entry_frames(samples,now):return True
    if (not .75<gap<=3.5 or not recent_three(samples,now) or not job.grip_ready()
        or not getattr(job,'edge_mode',False) or not getattr(job,'axis_eligible',False)
        or getattr(job,'occupied',False) or getattr(job,'contact_sent',False)
        or getattr(job,'crossed_rim',False) or getattr(job,'stroke_stage',0)):return False
    from .seating import expected_pair
    from dataclasses import replace
    corrected=[]
    for s in samples:
        if (s.source!='marks' or s.obstructed or s.hidden or s.entering or s.seated
            or (s.sleeve_quality or 0.)<.75 or (s.visible_metal_px or 0)<22.
            or abs(s.side)>.065 or not .70<s.separation<.95):return False
        fit=expected_pair(job.cfg,-gap,np.array([s.center,s.shoulder]))
        if fit is None:return False
        _,span,side,ratio=fit
        if not (abs(s.span-span)<2. and abs(s.separation-ratio)<.022
                and abs(s.side-side)*job.cfg['dot_width_mm']<min(.30,job.cfg['trial_entry_mm'])):return False
        corrected.append(replace(s,side=s.side-side))
    return entry_frames(corrected,now)

def rolling_start(job,tip,now_ns):
    """Start an axial path from current, paired entry measurements.

    This check authorises the free part of the path. RollingEntry checks the
    near-rim portion independently while approaching, before either the
    reference or the measured tip can reach the rim.
    """
    if (getattr(job,'step_to_rim',False) or job.effort is None or job.effort.error
        or not job.edge_mode or not job.grip_ready() or job.contact_sent
        or job.hold_for_contact or job.contact_start is not None
        or job.baseline is not None
        or (not getattr(job,'single_stroke',False) and not entry_frames(job.seats.samples,now_ns))
        or not retreat_visible(job.seats.samples,now_ns)):return False
    stamp=job.seats.samples[-1].stamp
    from .rim_choice import current_shot
    s=current_shot(job,job.tr.latest)
    if (not s or not s.live() or s.cam is not job.d.cam or s.wrist.ns!=stamp
        or not 0<=now_ns-stamp<130_000_000 or not s.face or s.face.edge is None
        or getattr(s.face,"recenter_only",False) or getattr(s.face,'terminal_only',False)
        or s.seat is not job.seats.samples[-1]):return False
    from .geometry_usb import tip_pose
    from .alignment import axes
    q=job.exposure_pose(stamp)
    if q is None:return False
    paired,_=tip_pose(q,job.cfg)
    if np.linalg.norm(tip-paired)>.20:return False
    n=axes(job.target)[:,2]
    lead=job.arm.commanded_tip()-tip
    return bool(np.isfinite(lead).all() and abs(lead@n)<2.
                and np.linalg.norm(lead-n*(lead@n))<2.
                and (tip+lead-job.target.xyz)@n>2.2 and rolling_start_at_commit(job,now_ns))

def rolling_start_at_commit(job,now):
    from .alignment import errors
    from .geometry_usb import edge_target,tip_pose
    from .rim_choice import current_shot
    s=current_shot(job,job.tr.latest)
    observed=getattr(job,'entry_vision',None)
    # The producer can publish a newer image between watch() and commit.
    # Use the exposure that watch() paired with the exact seat in the window.
    if (observed is not None and s is not None and s.wrist is not None and s.cam is observed[0].cam
        and getattr(s.wrist,'generation',None)==getattr(observed[0].wrist,'generation',None)
        and not getattr(s,'contact_occluded',False) and not getattr(s.seat,'obstructed',False)
        and 0<=s.wrist.ns-observed[0].wrist.ns<=60_000_000
        and job.seats.samples and observed[0].seat is job.seats.samples[-1]):
        s=observed[0]
        q=observed[1]
    else:
        q=None
    if (not job.grip_ready() or not s or not s.live() or s.cam is not job.d.cam
        or not s.face or s.face.edge is None or getattr(s.face,"recenter_only",False)
        or getattr(s.face,'terminal_only',False)
        or not s.seat or s.seat.stamp!=s.wrist.ns or s.seat is not job.seats.samples[-1]
        or not 0<=now-s.wrist.ns<130_000_000):return False
    samples=job.seats.samples
    if getattr(job,'single_stroke',False):
        if not retreat_visible(samples,now) or any(row.entering for row in samples):return False
    elif not entry_frames(samples,now):return False
    if getattr(s.seat,'source','marks')=='housing' and job.port_lock.shell_count<2:return False
    if q is None:q=job.exposure_pose(s.wrist.ns)
    if q is None:return False
    face=edge_target(q,[s.face],s.wrist.image.shape,job.cfg)
    if face is None:return False
    p,r=tip_pose(q,job.cfg)
    from .mating import capture_geometry,final_target
    tip=job.corrected_tip(p,r)
    face=final_target(job,face,s.wrist.ns)
    return capture_geometry(job,face,tip,r,errors(face,tip,r,job.cfg))

class RollingEntry:
    """Gate the uninterrupted last approach with post-launch observations."""
    def __init__(self,job):
        from collections import deque
        origin,_,rim,_,n=job.baseline
        self.gap_mm=float((origin-rim)@n)
        self.command_gap_mm=float((job.arm.commanded_tip()-rim)@n)
        self.allow_entry=False
        self.heartbeat_s=time.monotonic()
        self.rows=deque(maxlen=3)
        self.gaps=deque(maxlen=3)
        self.contour_rows=deque(maxlen=2)
        self.last=job.seats.samples[-1].stamp
        self.approved=False;self.crossed=False
        self.pace_scale=1.
        self.pending_since=None
        self.wait_expired=False
        self.last_good=None
        job.rolling_proof=None

    def check(self,job,now):
        if self.crossed:
            # The caller has already verified motor, torque and camera health.
            # An inserted connector may hide the free-space reference.
            self.heartbeat_s=now*1.e-9
            self.pace_scale=1.
            return
        from .geometry_usb import tip_pose,edge_target,delta
        from .alignment import errors,axes
        _,_,rim,angle,n=job.baseline
        _,physical,r=job.pose()
        physical=job.corrected_tip(physical,r)
        measured=float((physical-rim)@n)
        reference=float((job.arm.commanded_tip()-rim)@n)
        from .rim_choice import current_shot
        s=current_shot(job,job.tr.latest)
        fresh=(s and s.live() and s.cam is job.d.cam and s.wrist.ns>=self.last and s.face and s.face.edge is not None
               and not getattr(s.face,'recenter_only',False)
               and not getattr(s.face,'terminal_only',False)
               and s.seat and s.seat.stamp==s.wrist.ns and not s.seat.obstructed
               and 0<=now-s.wrist.ns<130_000_000 and job.grip_ready())
        if (not fresh and self.approved and self.last_good==self.last and s and
            s.wrist.ns==self.last and getattr(job,'crossing_view',None) is not None
            and job.crossing_view[0]==self.last):
            from .mating import between_exposures
            if between_exposures(job,now,job.crossing_view,physical,r):
                # Maintain a previously granted permit only while the real
                # kinematic and force guards are live. Do not append a row,
                # move last_good, count a crossing or renew the camera time.
                self.allow_entry=True
                self.heartbeat_s=now*1.e-9
                self.pace_scale=1.
                self.pending_since=None
                self.wait_expired=False
                return
        if fresh and s.wrist.ns>self.last:
            q=job.exposure_pose(s.wrist.ns)
            face=edge_target(q,[s.face],s.wrist.image.shape,job.cfg) if q is not None else None
            if face is not None:
                from .mating import capture_geometry,final_target
                face=final_target(job,face,s.wrist.ns)
                self.last=s.wrist.ns
                p,rot=tip_pose(q,job.cfg);p=job.corrected_tip(p,rot)
                a,b,g,yaw,tilt=errors(face,p,rot,job.cfg)
                shift=face.xyz-rim
                # Reject a stale/different pair stitched to this exposure.
                # This is an image identity check, not a second XY tolerance.
                pair=np.asarray(s.face.edge,float)
                u,v=pair[np.argsort(pair[:,0])]
                span=np.linalg.norm(v-u)
                rel=(u+v)*.5-[s.seat.center,s.seat.shoulder]
                same_pair=(span>0 and abs(span-s.seat.span)<.9 and
                           abs(rel@(v-u)/span**2-s.seat.side)<.006)
                visual=(same_pair and not s.seat.hidden and not s.seat.entering and (s.seat.shadow>.10 or visible_shank(s.seat))
                        and abs(shift@n)<.75 and np.linalg.norm(shift-n*(shift@n))<.85
                        and abs(delta(face.angle,angle))<=math.radians(1.1)
                        and axes(face)[:,2]@n>=math.cos(math.radians(1.1)))
                aligned=capture_geometry(job,face,p,rot,(a,b,g,yaw,tilt))
                if not aligned or not visual:
                    job.log('rim_in_flight',stamp=s.wrist.ns,along=a,across=b,gap=g,
                            yaw_deg=math.degrees(yaw),tilt_deg=math.degrees(tilt),visual=bool(visual),
                            aligned=bool(aligned),shift=shift)
                datum=getattr(job,'face_datum',None)
                contour=bool(job.cfg.get('_outline_datum') and datum
                    and datum.has_current_center(s.wrist.ns,now,allow_cad=True) and aligned
                    and not getattr(s,'contact_occluded',False)
                    and abs(shift@n)<.65
                    and np.linalg.norm(shift-n*(shift@n))<
                        (.72 if datum.reading.long_source=='registered_rim' else .39)
                    and abs(delta(face.angle,angle))<=math.radians(1.1))
                if contour:
                    self.contour_rows.append(s.wrist.ns)
                else:
                    self.contour_rows.clear()
                registered_contour=(len(self.contour_rows)==2
                    and self.contour_rows[-1]-self.contour_rows[0]<=120_000_000)
                if visual and aligned:
                    self.rows.append(s.seat)
                    self.gaps.append(float(g))
                    multiple=(getattr(s.seat,'source','marks')!='housing' or
                              getattr(getattr(job,'port_lock',None),'shell_count',0)>=2)
                    if g<=3.5 and multiple and entry_frames(self.rows,now):
                        if not self.approved:
                            job.log('rolling_entry_verified',gap=g,along=a,across=b,stamp=s.wrist.ns,
                                    reference_gap=reference,measured_gap=measured)
                        self.approved=True;self.last_good=s.wrist.ns
                        # Retain a genuine near-rim window from this stroke,
                        # not an artificial estimate at nominal clearance.
                        if (job.rolling_proof is None and max(self.gaps)<=3.5
                                and s.seat.separation>.69 and
                                all(getattr(row,'source','marks')=='marks' for row in self.rows)):
                            job.rolling_proof=(job.baseline,tuple(self.rows),tuple(self.gaps))
                    else:
                        self.approved=False
                        job.rolling_proof=None
                else:
                    self.rows.clear();self.gaps.clear()
                    self.approved=False
                    job.rolling_proof=None
                if registered_contour and 0.<g<=3.5:
                    if not self.approved:
                        job.log('outline_entry_verified',gap=g,along=a,across=b,stamp=s.wrist.ns)
                    self.approved=True
                    self.last_good=s.wrist.ns
            else:fresh=False
        if not fresh:
            self.rows.clear();self.gaps.clear()
            self.contour_rows.clear()
            self.approved=False
            job.rolling_proof=None
        self.allow_entry=bool(self.approved and self.last_good is not None and 0<=now-self.last_good<130_000_000)
        self.pace_scale=1.
        if getattr(job,'single_stroke',False) and not self.allow_entry:
            gap=min(measured,reference)
            level=float(np.clip((gap-1.95)/1.10,0.,1.))
            self.pace_scale=level**3*(10.+level*(-15.+6.*level))
            if gap<2.4:
                if self.pending_since is None:self.pending_since=now
                self.wait_expired=now-self.pending_since>800_000_000
        else:
            self.pending_since=None
            self.wait_expired=False
        # This heartbeat represents the running guard, not the result
        # of grip classification. Only allow_entry can authorize crossing.
        # A stale camera still revokes the permit and stops the heartbeat.
        if (s and s.live() and s.cam is job.d.cam and
            0<=now-s.wrist.ns<130_000_000):self.heartbeat_s=now*1.e-9
        # At the 6 mm/s insertion ceiling 1.5 mm reserves 250 ms. Include
        # the command lead so a stalled measured tip cannot mask reference
        # progress. No further movement is sent by the recheck state.
        if min(measured,reference)<=1.5:
            if not self.allow_entry:
                job.log("rolling_entry_recheck",measured=measured,reference=reference,
                        observations=len(self.rows),stamp=self.last)
                raise EntryRecheck("接近入口时未确认同步对中，按实测位置复测")
            if measured<=1.5:
                self.crossed=True

def relative_motion(baseline,tip,target):
    start,_,face,angle,n=baseline
    translation=target.xyz-face
    relative=tip-start-translation
    lateral=np.linalg.norm(relative-n*(relative@n))
    translation_xy=np.linalg.norm(translation[:2])
    shared=(translation_xy>3 and translation_xy<=5 and lateral<=.95 and
            abs(translation@n)<.75 and abs(np.sin(target.angle-angle))<.055)
    return bool(shared),float(lateral)

def contact_reference(samples):
    """Reference from visible metal before advancing, in the same camera."""
    if len(samples)!=3 or any(s.obstructed or s.hidden for s in samples):return None
    metal=[getattr(s,'visible_metal_px',None) for s in samples]
    return dict(span=float(np.median([s.span for s in samples])),
                ratio=float(np.median([s.separation for s in samples])),
                shadow_px=float(np.median([s.shadow*s.span for s in samples])),
                metal_px=float(np.median(metal)) if all(v is not None for v in metal) else None)

def engagement(baseline,tip,rotation,target,cfg,samples,reference,summary,now,after):
    """Classify a stationary post-stroke observation. Never command motion here.

    The absolute rim and the live rim both cap a continuation. A disappearing
    metal edge alone cannot prove either capture or release.
    """
    from .alignment import errors,axes
    from .seating import insertion_progress
    from .torque import sustained_load
    if baseline is None or after is None or not recent_three(samples,now) or samples[0].stamp<=after:
        return 'unknown',dict(reason='等待推进后的三帧实测')
    if not summary or summary.get('status')!='measured' or not 0<=summary.get('max_gap_ms',math.inf)<=45:
        return 'unknown',dict(reason='等待连续的推进反馈')
    if any(s.obstructed for s in samples):return 'unknown',dict(reason='等待遮挡移开')
    origin,_,face,angle,n=baseline
    travel,depth,remaining=insertion_progress(baseline,tip,target,cfg['seat_depth_mm'])
    da,db,_,yaw,tilt=errors(target,tip,rotation,cfg)
    shift=target.xyz-face
    _,transverse=relative_motion(baseline,tip,target)
    pose_ok=(np.linalg.norm(shift[:2])<=3 and abs(shift@n)<.75 and
             abs(np.sin(target.angle-angle))<=np.sin(math.radians(1.1)) and
             axes(target)[:,2]@n>=np.cos(math.radians(1.1)))
    data=dict(depth=depth,travel=travel,remaining=remaining,relative_slip=transverse,
              along=da,across=db,angle_deg=math.degrees(yaw),tilt_deg=math.degrees(tilt))
    if not pose_ok:return 'unknown',dict(data,reason='端面位置或方向变化')
    if not reference:return 'unknown',dict(data,reason='缺少推进前线头参照')
    visible=contact_reference(samples)
    if visible is None:return 'unknown',dict(data,reason='复核贴合状态')
    span_gain=visible['span']-reference['span']
    ratio_drop=reference['ratio']-visible['ratio']
    shadow_drop=reference['shadow_px']-visible['shadow_px']
    metal_drop=None
    if visible['metal_px'] is not None and reference['metal_px'] is not None:
        metal_drop=reference['metal_px']-visible['metal_px']
    data.update(span_gain=span_gain,ratio_drop=ratio_drop,shadow_drop_px=shadow_drop,metal_drop_px=metal_drop)
    shortened=shadow_drop>=2. if metal_drop is None else metal_drop>=2.
    # A definitely exterior tip can be withdrawn, including a lateral miss.
    # A positive depth or shortened metal vetoes a blind retreat.
    if (depth<=.10 and float((target.xyz-tip)@n)<=.10 and not shortened
        and retreat_visible(samples,now) and all(not s.entering for s in samples)):
        return 'outside',data
    tight=(abs(da)<=.32 and abs(db)<=.24 and abs(yaw)<=math.radians(1.1)
        and tilt<=math.radians(1.1) and transverse<=.55 and
        all(abs(s.side)<.048 and .54<s.separation<.82 for s in samples)
        and np.ptp([s.side for s in samples])<=.018
        and np.ptp([s.separation for s in samples])<=.035 and np.ptp([s.span for s in samples])<=2.5)
    low=(summary.get('samples',0)>=12 and summary.get('peak_nm',math.inf)<.48
         and abs(summary.get('tail_nm',math.inf))<.30 and not sustained_load(summary))
    if not low:return 'unknown',dict(data,reason='阻力尚未排除')
    if (tight and travel>.25 and depth>.25 and remaining>.65 and shortened
        and ratio_drop>.025 and span_gain>=1.):
        return 'captured',data
    return 'unknown',dict(data,reason='套管、金属露出与相对行程尚未一致')

def resistance(ts,load,progress):
    """Return a reason from simultaneous, contiguous feedback only."""
    if len(ts)<10 or ts[-1]-ts[0]<.15:return None
    if (not np.isfinite([ts,load,progress]).all() or np.any(np.diff(ts)<=0)
            or np.max(np.diff(ts))>.045):return '反馈不连续'
    tail=load[ts>=ts[-1]-.10]
    if len(tail)<5:return None
    gain=float(np.median(progress[-3:])-np.median(progress[:3]))
    if np.percentile(tail,15)>=.85:return '持续高阻力'
    if np.median(tail)>=.48 and gain<.12:return '受力但轴向无进展'
    return None

def advancing_under_load(t,load,progress,capture_stamp):
    """Distinguish slow sliding from a jam only during fresh confirmed entry."""
    if (capture_stamp is None or not 0<=t[-1]-capture_stamp<.13 or
        len(t)<16 or t[-1]-t[0]<.19 or np.max(abs(load))>=.85):return False
    a,b,c=np.median(progress[:4]),np.median(progress[len(t)//2-2:len(t)//2+2]),np.median(progress[-4:])
    return bool(c-a>=.08 and min(b-a,c-b)>=.03 and c>=max(progress)-.025)

def reference_settled(references,start,stamp,*,already_settled=False):
    """Only real, continuous, post-motion references can establish path end."""
    rows=[]
    for row in reversed(references):
        if row[0]>stamp:continue
        if row[0]<max(start,stamp-.32):break
        rows.append(row)
    if len(rows)<7 or abs(rows[0][0]-stamp)>.015:return False
    t,q,v=map(np.asarray,zip(*reversed(rows)))
    if (q.shape!=(len(t),7) or v.shape!=q.shape or not np.isfinite(t).all()
        or not np.isfinite(q).all() or not np.isfinite(v).all()
        or np.any(np.diff(t)<=0.) or np.max(np.diff(t))>.045):return False
    hold=t>=t[-1]-.08
    return bool(np.count_nonzero(hold)>=5 and np.ptp(t[hold])>=.05
                and (already_settled or np.any(np.abs(v)>.0001)) and np.max(abs(v[hold]))<1.e-7
                and np.max(np.ptp(q[hold],axis=0))<1.e-7)

class StrokeMonitor:
    """Short rolling window on the existing read-only torque trace."""
    def __init__(self,trace,n,cfg,now):
        self.start_tip=None;self.off_axis=0
        self.carrier=None
        self.transverse_scale=1.
        self.endpoint_check=None
        self.endpoint_observed=False
        self.trace=trace;self.axis=np.array(n,float);self.cfg=cfg
        self.last=0.;self.start=now;self.buffer=[];self.last_read=0.
        with trace.lock:pre=[x for x in trace.samples if now-.35<=x[0]<=now]
        if len(pre)<5 or now-pre[-1][0]>.08 or trace.error:
            raise Blocked('缺少新鲜的推进前反馈')
        # After a dropout, only use the latest uninterrupted suffix. A short
        # fragment cannot establish a bias for either pressing or pulling.
        for i in range(len(pre)-1,0,-1):
            if not 0<pre[i][0]-pre[i-1][0]<=.045:
                pre=pre[i:]
                break
        if (len(pre)<5 or not np.isfinite(self.axis).all()
                or abs(np.linalg.norm(self.axis)-1)>1.e-5
                or not all(np.isfinite(q).all() and np.isfinite(tau[:7]).all() for _,q,tau in pre)):
            raise Blocked("推进前反馈或孔轴无效")
        self.bias=np.median([np.asarray(tau[:7])-trace.kin.gravity_torque(q) for _,q,tau in pre],axis=0)
        if not np.isfinite(self.bias).all():raise Blocked("推进前反馈无效")
        self.last=pre[-1][0]
    def stationary_bias(self):
        """New zero only for a separately observed free, stationary plug.

        Use encoder positions, not exact zero velocity of the MIT setpoint.
        The latter contains the drive's small static corrections. An actual
        contact retreat always keeps the original pre-load reference.
        """
        with self.trace.lock:
            rows=[x for x in self.trace.samples if self.start-.15<=x[0]<=self.start]
        if len(rows)<8 or self.start-rows[-1][0]>.045 or rows[-1][0]-rows[0][0]<.08:
            raise Blocked('退离前静态反馈不足')
        stamp,q,tau=map(np.asarray,zip(*rows))
        if (not np.isfinite(q).all() or not np.isfinite(tau[:,:7]).all()
                or np.any(np.diff(stamp)<=0.) or np.max(np.diff(stamp))>.045):
            raise Blocked('退离前反馈不连续')
        tip,jac=map(np.asarray,zip(*(tool_projection(x,self.axis,self.cfg) for x in q)))
        if not np.isfinite(tip).all() or np.linalg.norm(np.ptp(tip,axis=0))>.12:
            raise Blocked('退离前尖端尚未停稳')
        # The quiet hold uses the calibrated rev488 gravity feedforward.
        # Keep the stroke's original differential bias and hard trips intact.
        rt=getattr(getattr(self.trace,'arm',None),'_rt',None)
        ratio=float(getattr(rt,'params',{}).get('gravity_ratio',1.))
        # Simulated feedback is generated as unscaled model gravity + reaction.
        if getattr(getattr(self.trace,"arm",None),"mock",False) is True:ratio=1.
        if not np.isfinite(ratio) or not 0.95<=ratio<=1.10:raise Blocked('重力补偿反馈异常')
        bias=tau[:,:7]-ratio*np.array([self.trace.kin.gravity_torque(x) for x in q])
        if not np.isfinite(bias).all():raise Blocked('退离前静态负载无效')
        norm=np.linalg.norm(jac,axis=1)
        if not np.isfinite(norm).all() or np.any(norm<1.e-9):
            raise Blocked('退离前孔轴反馈无效')
        projected=np.einsum('ij,ij->i',bias,jac)/norm
        # A stalled, loaded axis must not become the new zero. Check both
        # directions before accepting even a visually unengaged reference.
        if np.percentile(np.abs(projected),85)>=.48:
            raise Blocked('退离前原有轴向负载尚未解除')
        # Keep the original local 350 ms estimator from __init__. The last
        # 150 ms validate rest only. Shortening that estimator can move a
        # real sustained-load percentile below its established limit.
    def check(self,now):
        if now-self.last_read<.012:return
        self.last_read=now
        with self.trace.lock:
            rows=[]
            for row in reversed(self.trace.samples):
                if row[0]<=self.last:break
                rows.append(row)
            reference=next(iter(reversed(getattr(self.trace,'references',()))),None)
        if self.trace.error or now-(rows[0][0] if rows else self.last)>.09:raise Blocked('推进反馈过期')
        for stamp,q,tau in reversed(rows):
            if not 0<stamp-self.last<=.045:raise Blocked('反馈不连续')
            if not np.isfinite(q).all() or not np.isfinite(tau[:7]).all():raise Blocked('接触反馈无效')
            self.last=stamp
            if stamp<self.start:continue
            p,j=tool_projection(np.asarray(q),self.axis,self.cfg)
            if self.start_tip is None:self.start_tip=p.copy()
            drift=p-self.start_tip
            transverse=np.linalg.norm(drift-self.axis*(drift@self.axis))
            if self.carrier is not None:
                relative=self.carrier.residual(p,self.axis)
                if relative is not None:transverse=relative
            if (self.cfg.get('_single_stroke') and self.axis[2]>0 and reference is not None
                and stamp==reference[0] and (transverse>.18 or self.transverse_scale<.995)):
                commanded=tool_projection(reference[1],self.axis,self.cfg)[0]
                tracking=p-commanded
                lateral=float(np.linalg.norm(tracking-self.axis*(tracking@self.axis)))
                u=np.clip((lateral-.27)/.44,0.,1.)
                desired=1.-.58*u**3*(10.+u*(-15.+6.*u))
                self.transverse_scale+=.20*(desired-self.transverse_scale)
            self.off_axis=self.off_axis+1 if transverse>.85 else 0
            if self.off_axis>=4:raise Blocked(("推进" if self.axis[2]>0 else "退离")+"时横向偏离孔轴")
            change=np.asarray(tau[:7])-self.trace.kin.gravity_torque(q)-self.bias
            val=-float(j@change)/max(np.linalg.norm(j),1.e-9)
            if not np.isfinite(val) or not np.isfinite(p).all():raise Blocked("接触反馈投影无效")
            self.buffer.append((stamp,val,-float(p@self.axis)))
            self.buffer=[x for x in self.buffer if stamp-x[0]<=.22]
            t,load,progress=np.asarray(self.buffer).T
            reason=resistance(t,load,progress)
            if (reason=='受力但轴向无进展' and self.axis[2]>0 and self.carrier is not None
                and advancing_under_load(t,load,progress,getattr(self,'capture_stamp',None))):
                reason=None
            # The old .22 s no-progress window ran into the commanded hold.
            # Retain every in-motion, contact, and high-load trip. Only a
            # motion already complete, visibly free and with measured travel
            # can return to observation instead of being treated as jammed.
            if (reason=='受力但轴向无进展' and self.carrier is None
                and self.endpoint_check is not None and np.max(np.abs(load))<.85
                and -float(drift@self.axis)>=.65 and transverse<.85):
                with self.trace.lock:
                    refs=tuple(getattr(self.trace,'references',()))
                if (reference_settled(refs,self.start,stamp,already_settled=self.endpoint_observed) and
                    self.endpoint_check(p,stamp,float(np.median(load[t>=stamp-.10])))):
                    self.endpoint_observed=True
                    continue
            if reason:raise Blocked(reason)
            if (self.axis[2]>0 and self.carrier is not None and len(t)>=10 and t[-1]-t[0]>=.15
                    and np.count_nonzero(t>=t[-1]-.10)>=5 and np.percentile(load[t>=t[-1]-.10],85)<=-.85):
                raise Blocked("推进时反向负载持续异常")

def continuation_frames(samples,now):
    """One shared optical rule at planning and commit for the remaining stroke."""
    return bool(recent_three(samples,now) and all(
        not s.obstructed and not s.hidden and not s.seated
        and abs(s.side)<.048 and .54<s.separation<.82 for s in samples))

def retreat_visible(samples,now):
    return (recent_three(samples,now,age_ns=300_000_000,span_ns=499_999_999)
            and all(0<b.stamp-a.stamp<250000000 for a,b in zip(samples,list(samples)[1:]))
            and all(not s.hidden and not s.obstructed and not s.seated
                    and s.separation>.61 and (s.shadow>.10 or visible_shank(s)) for s in samples)
            and np.ptp([s.span for s in samples])<3
            and np.ptp([s.side for s in samples])<.025)

def _stationary(state):
    joints=state.get('joints',())
    return bool(len(joints)==7 and not state.get('motion_active',True)
                and not state.get('cartesian_trajectory_active',True)
                and not state.get('j2_blocked',False) and not state.get('fault')
                and all(abs(j.get('dq_rad_s',math.inf))<=.04 for j in joints))

def _exterior_samples(shots,cam,now,*,require_metal=True):
    """Independent observations of the same free extension before a short lift."""
    samples=[s.seat for s in shots]
    if (len(shots)!=3 or any(s is None for s in samples)
        or not recent_three(samples,now,age_ns=180_000_000)
        or not retreat_visible(samples,now)):return False
    lengths=[]
    for shot,s in zip(shots,samples):
        if (getattr(shot,'cam',None) is not cam or not shot.live() or s.stamp!=shot.wrist.ns
            or not shot.face or getattr(shot.face,'recenter_only',False)
            or shot.face.edge is None or getattr(shot.face,'measured_marks',0)<2
            or s.entering or s.separation<=.70 or s.shadow<=.11
            or not (s.sleeve_quality or 0.)>=.70):return False
        if not require_metal:continue
        length=s.visible_metal_px
        if length is None:
            held=getattr(shot,'held',None)
            if held is None or not getattr(held,'confidence',0.)>=.70:return False
            x,y=held[1]
            if not abs(x-s.center)<=6.:return False
            length=y-s.shoulder
        if not 21.<length<48.:return False
        lengths.append(length)
    return bool(not lengths or np.ptp(lengths)<=3.)

def _untouched(job):
    return not (getattr(job,'occupied',False) or job.engaged or job.contact_sent
        or getattr(job,'hold_for_contact',False) or getattr(job,'contact_goal',None) is not None
        or getattr(job,'partial_baseline',None) is not None or job.baseline is not None
        or job.stroke_stage or getattr(job,'completion_sent',False)
        or getattr(job,'recheck_before_rim',False))

def _reobserve_free(job,face,gap,travel):
    """Use the last verified rim only as the search hint for a new fit."""
    # A verified exterior observation begins a new alignment episode.
    # Replanning, cancellation and elapsed time alone never issue this token.
    job.separation_epoch=getattr(job,'separation_epoch',0)+1
    job.log('precontact_reobserve',gap=gap,travel=travel,attempt=job.precontact_retries)
    after_drift=bool(getattr(job,'recenter_once',False))
    reset_target(job)
    job.recenter_once=after_drift
    if after_drift and getattr(job,'attended_recheck',False):
        job.step_to_rim=True
        job.cfg['_slow_entry']=True
    job.target=face;job.near=True
    job.mark('approach')
    job.status('重新对中',f'尖端外露，距端面 {gap:.2f} mm，按当前画面修正',.68)

def _retreat_frame(job,shot,now):
    """Record the exposure actually consumed, independent of video cadence."""
    wrist=getattr(shot,'wrist',None)
    seat=getattr(shot,'seat',None)
    face=getattr(shot,'face',None)
    stamp=getattr(wrist,'ns',None)
    reason=None
    if shot is None or wrist is None:reason='no_wrist'
    elif not shot.live():reason='stale_wrist'
    elif getattr(shot,'contact_occluded',False):reason='contact_occluded'
    elif getattr(face,'recenter_only',False):reason='peripheral'
    elif seat is None:
        if face is None or getattr(face,'edge',None) is None:reason='no_face_pair'
        elif not getattr(getattr(shot,'sleeve',None),'shoulder_observed',False):reason='no_shoulder'
        else:reason='no_seam'
    elif seat.obstructed:reason='obstruction'
    elif seat.stamp!=stamp:reason='stamp_mismatch'
    elif seat.hidden or seat.seated:reason='hidden_or_seated'
    elif not 0<=now-seat.stamp<300_000_000:reason='stale_seat'
    if reason is None:return
    info=dict(stamp=stamp,reason=reason,decision_ns=now,
              age_ms=None if stamp is None else (now-stamp)*1.e-6,
              seat_stamp=getattr(seat,'stamp',None),sequence=getattr(wrist,'seq',None),
              generation=getattr(wrist,'generation',None),marks=getattr(face,'measured_marks',0),
              direct_tip=getattr(shot,'held',None) is not None,
              grip_locked=getattr(job,'fixed_grip',None) is not None)
    if hasattr(job,'log_view'):job.log_view('withdraw_view_lost',shot,**info)
    elif hasattr(job,'log'):job.log('withdraw_view_lost',**info)
    raise LostRetreatView('退出时视野不清')

def watch_axis(job,point,rotation,axis,rate,*,withdraw=False,retain=False):
    """Reuse the single Cartesian executor's cancellation/hold path."""
    trace=job.effort
    original=job.arm.watch
    monitor=None
    from collections import deque
    visible=deque(maxlen=3)
    def endpoint_check(p,stamp,residual):
        if not job.arm.dispatched or not job.grip_ready():return False
        snap=job.tr.latest
        if (snap is None or not snap.live() or not snap.face or snap.face.edge is None
            or getattr(snap.face,'recenter_only',False) or not snap.seat
            or not visible or visible[-1].stamp!=snap.wrist.ns
            or not retreat_visible(visible,time.monotonic_ns()) or any(s.entering for s in visible)):
            return False
        arm_state=job.arm.read()
        if (arm_state.get('cartesian_trajectory_active',True) or arm_state.get('motion_active',True)
            or arm_state.get('j2_blocked',False)
            or any(abs(j['dq_rad_s'])>.04 for j in arm_state['joints'])):return False
        if abs(float((job.arm.commanded_tip()-point)@axis))>.04:return False
        q=job.exposure_pose(snap.wrist.ns)
        if q is None:return False
        from .geometry_usb import edge_target
        face=edge_target(q,[snap.face],snap.wrist.image.shape,job.cfg)
        if face is None:return False
        gap=float((p-face.xyz)@(-axis if withdraw else axis))
        if gap<2.4:return False
        if not monitor.endpoint_observed:
            job.log("axis_hold_observation",withdraw=withdraw,gap_mm=gap,
                    reference_stopped=True,tail_nm=residual,stamp=stamp)
        return True
    def observe():
        nonlocal monitor
        job.arm.poll()
        if trace is None:raise Blocked('缺少接触反馈')
        first=monitor is None
        if monitor is None:
            monitor=StrokeMonitor(trace,axis,job.cfg,time.monotonic())
            # Reversing the axis must not count removal of the original
            # compressive load as new tensile force on the connector.
            if withdraw and job.cfg.get('_precontact_recover'):
                if not (retain and _untouched(job) and job.grip_ready()
                        and _stationary(job.arm.read())):
                    raise Blocked('入口复位前位置或夹持未确认')
                monitor.stationary_bias()
                job.log('free_lift_bias',baseline=monitor.bias,stamp=monitor.last)
            elif withdraw and getattr(job,'free_bias',None) is not None:
                monitor.bias=job.free_bias.copy()
            elif not withdraw and not job.stroke_stage:
                job.free_bias=monitor.bias.copy()
            if not withdraw and (getattr(job,'engaged',False) or getattr(job,'partial_baseline',None) is not None):
                from .coupled import MovingSocket
                monitor.carrier=MovingSocket(job)
                job.cfg['_lateral_monitor']=monitor
            if (hasattr(job,'grip_ready') and not job.occupied and
                (withdraw or (not job.engaged and not job.contact_sent and job.baseline is None
                              and not job.stroke_stage and job.contact_start is not None))):
                monitor.endpoint_check=endpoint_check
        if monitor.endpoint_check is endpoint_check:
            s=job.tr.latest
            if not s or not s.live() or not s.seat or s.seat.stamp!=s.wrist.ns:
                visible.clear()
            elif not visible or visible[-1].stamp<s.wrist.ns:
                visible.append(s.seat)
        if getattr(monitor,'carrier',None) is not None:
            monitor.carrier.observe(job,time.monotonic_ns())
        monitor.check(time.monotonic())
        if withdraw:
            shot=job.tr.latest
            _retreat_frame(job,shot,time.monotonic_ns())
            if hasattr(job,"check_held"):
                grip=job.check_held(job.arm.read())
                if hasattr(job,"track_slip"):job.track_slip(shot,grip,moving=True)
            if job.cfg.get('_precontact_recover') and (
                    not job.grip_ready() or shot.cam is not job.d.cam
                    or not shot.face or shot.face.edge is None
                    or getattr(shot.face,'measured_marks',0)<2 or shot.seat.entering):
                raise LostRetreatView('入口复位时夹持或端面证据变化')
        else:
            original()
            if gate is not None and not first:gate.check(job,time.monotonic_ns())
            # If the reference is already below the rim but the stationary
            # tip is still visibly outside, do not wait for a generic motion
            # timeout. Do not apply this shortcut to a partly captured plug.
            if (not first and job.engaged and job.baseline is not None
                    and monitor.buffer and monitor.buffer[-1][0]-monitor.buffer[0][0]>=.18
                    and np.ptp([x[2] for x in monitor.buffer])<.08
                    and retreat_visible(job.seats.samples,time.monotonic_ns())
                    and all(not s.entering for s in job.seats.samples)):
                n=job.baseline[-1];face=job.baseline[2]
                tip=job.pose()[1]
                if ((tip-face)@n>.25 and (job.arm.commanded_tip()-face)@n<-.25
                        and all(abs(row[1])<.48 for row in monitor.buffer)):
                    raise Blocked("入孔前跟随停滞且金属头外露")
            if first:
                # Planning can take longer than the observation window. Check
                # again at the commit point, after the last vision poll.
                stamp=time.monotonic_ns();samples=job.seats.samples
                valid=recent_three(samples,stamp) and all(
                    not s.obstructed and not s.hidden and not s.seated for s in samples)
                if getattr(job,"completion_sent",False):
                    valid=continuation_frames(samples,stamp)
                elif gate is not None:
                    valid=valid and rolling_start_at_commit(job,stamp)
                elif job.engaged and not job.stroke_stage:
                    if valid and not entry_frames(samples,stamp) and job.baseline is not None:
                        _,tip,rot=job.pose()
                        from .mating import shape_permit
                        gap=float((tip-job.target.xyz)@job.baseline[-1])
                        valid=grip_entry(job,samples,stamp,gap) and shape_permit(job,job.target,tip,rot)
                    else:valid=valid and entry_frames(samples,stamp)
                elif job.stroke_stage or job.contact_goal is not None:
                    valid=valid and all(abs(s.side)<.048 and .40<s.separation<.82 for s in samples)
                    if job.contact_goal is not None:valid=valid and all(s.entering for s in samples)
                else:valid=valid and retreat_visible(samples,stamp)
                if not valid:
                    from .cartesian import Replan
                    exc=Replan("规划后入口证据失效，重新采帧")
                    exc.dispatched=False
                    raise exc
                if gate is not None:
                    gate.heartbeat_s=time.monotonic()
    gate=(RollingEntry(job) if not withdraw and getattr(job,"rolling_entry",False)
          and not getattr(job,"stroke_stage",0) and not getattr(job,"completion_sent",False) else None)
    if gate is not None:job.cfg['_rolling_gate']=gate
    job.arm.watch=observe
    try:
        return job.arm.go(point,rotation,rate,axial=axis if not withdraw or retain else None,withdraw=withdraw)
    except Blocked as exc:
        if (not withdraw and getattr(job,'single_stroke',False) and job.engaged
            and not getattr(job,'crossed_rim',False) and not isinstance(exc,OutsideOffset)
            and (str(exc) in ('推进时横向偏离孔轴','插头与孔口发生相对侧移',
                             '入孔前跟随停滞且金属头外露')
                 or getattr(exc,'outside_window',False))
            and clear_for_recenter(job,monitor,time.monotonic_ns())):
            raise OutsideOffset(str(exc)) from exc
        raise
    finally:
        job.arm.watch=original
        if gate is not None:job.cfg.pop('_rolling_gate',None)
        job.cfg.pop('_lateral_monitor',None)

def clear_for_recenter(job,monitor,now):
    """Only an unloaded, visibly exterior tip may use the one correction."""
    from .rim_choice import current_shot
    if monitor is None or monitor.trace.error or not job.grip_ready():return False
    tail=[value for stamp,value,_ in monitor.buffer if 0<=now*1.e-9-stamp<.12]
    if len(tail)<5 or max(abs(np.asarray(tail)))>=.48:return False
    shot=current_shot(job,job.tr.latest)
    view=job.crossing_view
    seat=getattr(shot,'seat',None)
    if (not view or not shot or shot.cam is not job.d.cam
        or getattr(shot,'contact_occluded',False) or seat is None
        or seat.stamp!=view[0] or not 0<=now-seat.stamp<170_000_000
        or seat.hidden or seat.obstructed or seat.entering or seat.seated
        or seat.separation<=.73 or (seat.visible_metal_px or 0.)<24.):return False
    _,tip,r=job.pose()
    face=view[1].xyz
    n=job.baseline[-1]
    return min((job.corrected_tip(tip,r)-face)@n,(job.arm.commanded_tip()-face)@n)>1.25

def trim_at_rim(job,target,raw_tip,tip,r,now):
    """Correct a verified exterior tip in the rim plane, at its current height."""
    from .alignment import axes
    from .cartesian import Replan
    from .rim_choice import current_shot
    from .shell_model import section_fit
    rows=tuple(job.seats.samples)
    n=axes(target)[:,2]
    if (job.effort is None or job.effort.error or getattr(job,'crossed_rim',False)
        or getattr(job,'axial_latched',False)
        or not job.grip_ready() or not _stationary(job.arm.read())
        or not retreat_visible(rows,now) or any(s.entering or s.hidden or s.seated for s in rows)):
        return False
    shape=section_fit(target,tip,r,job.cfg)
    if shape is None or shape.low_lip_gap_mm<=.06:
        return False
    # Stable exposed metal or a live registered outer contour with a sleeve
    # independently tracking the tool. Neither uses a predicted tip image.
    metal=all((s.visible_metal_px or 0.)>=21. for s in rows)
    datum=getattr(job,'face_datum',None)
    contour=(datum is not None and datum.has_current_center(rows[-1].stamp,now)
             and all((s.sleeve_quality or 0.)>=.78 and s.separation>.70 for s in rows))
    if not (metal or contour):return False
    command=job.arm.commanded_tip()
    if (command-target.xyz)@n<=.07 or np.linalg.norm(command-raw_tip)>.55:return False
    residual=-axes(target)[:,:2]@np.asarray(shape.balance_mm)
    size=float(np.linalg.norm(residual))
    if not .12<=size<=1.45:return False
    direction=residual/size
    old=getattr(job,'rim_trim_last',None)
    command_size,probe=trim_request(old,tip,target.xyz,direction,size,now,rows[-1].stamp,
                                   sent=getattr(job,'rim_reference_followed',True))
    if command_size is None:return False
    if probe:
        direction=old[4]-n*float(old[4]@n)
        direction/=np.linalg.norm(direction)
        command_size=min(.14,command_size-min(size,.68))
    correction=direction*command_size
    try:
        monitor=StrokeMonitor(job.effort,n,job.cfg,now*1.e-9)
        monitor.stationary_bias()
    except Blocked:
        return False
    original=job.arm.watch
    def monitor_trim():
        original()
        shot=current_shot(job,job.tr.latest)
        if (not shot or not shot.live() or shot.cam is not job.d.cam
            or getattr(shot,'contact_occluded',False)
            or getattr(shot.seat,'obstructed',False) or getattr(shot.seat,'entering',False)):
            raise Replan('回正过程中端面观测变化')
        if float((job.pose()[1]-raw_tip)@n)<-.14:
            raise Blocked('同高度回正时实测尖端向端面移动')
        monitor.check(time.monotonic())
    # Anchor to the actual nose, compensating only the in-plane difference
    # between the new target and the last encoder-followed tip.
    goal=(command if probe else raw_tip)+correction
    goal+=n*float((command-goal)@n)
    job.cfg['_rim_plane_fix']=(n.copy(),command.copy())
    job.arm.watch=monitor_trim
    try:
        job.status('孔前同高度回正',
                   f'编码器未见位移，沿原方向试探 {command_size:.2f} mm' if probe
                   else f'平面修正 {command_size:.2f} mm',.79)
        job.log('near_rim_trim',gap=shape.gap_mm,correction_mm=correction,metal=metal,
                contour=contour,probe=probe)
        try:job.arm.go(goal,r,.16)
        except Replan as exc:
            if not getattr(exc,'dispatched',False):raise
        _,landed,landed_rotation=job.pose()
        actual=job.corrected_tip(landed,landed_rotation)-tip
        travel=float(actual@direction)
        reference=float((job.arm.commanded_tip()-command)@direction)
        job.rim_reference_followed=reference>=.045
        basis=axes(target)
        job.rim_trim_last=(tip.copy(),target.xyz.copy(),rows[-1].stamp,time.monotonic_ns(),
                           direction.copy(),travel,probe)
        job.log('near_rim_trim_receipt',requested_mm=command_size,along_mm=travel,actual_mm=actual,
                reference_along_mm=reference,
                relative_before_mm=basis.T@(tip-target.xyz),
                relative_after_mm=basis.T@(tip+actual-target.xyz),target_stamp=rows[-1].stamp,
                no_motion=travel<.07,probe=probe)
        return True
    finally:
        job.arm.watch=original
        job.cfg.pop('_rim_plane_fix',None)


def trim_request(old,tip,target,direction,size,now,stamp,*,sent=True):
    amount=min(size,.68)
    if old is None:return amount,False
    start,prior_target,prior_image,completed_ns,prior_dir,travel,probe=old
    if stamp<=prior_image or now<completed_ns:return None,False
    same=np.linalg.norm(target-prior_target)<.18 and float(direction@prior_dir)>.965
    if not same or np.linalg.norm(tip-start)>=.10:return amount,False
    if travel<.07 and not probe and sent:
        return min(.82,amount+min(.14,.35*amount)),True
    return None,False

def reset_target(job):
    from .cartesian_guidance import controller
    from .seating import SeatHistory
    if hasattr(job,'reset_models'):job.reset_models()
    job.axis_lock=job.axis_evidence=None
    job.seats=SeatHistory()
    job.coupled_shift=None;job.coupled_anchor=False
    job.baseline=None;job.engaged=False;job.stroke_stage=0
    job.contact_start=job.contact_goal=None;job.contact_sent=False
    job.entry_stamp=job.approach_sample=job.approach_since=job.approach_gap=None
    controller(job).reset_target()
    job.global_lock=job.anchor=job.stable_scene=job.target=None
    job.history.clear();job.progress.clear();job.fit.clear()
    job.tr.prediction=None
    job.approach_gap=job.settle_review=job.check_since=job.best_depth=None
    job.latest_global=None;job.seq=-1;job.misses=job.fails=0
    job.entry_checks=0;job.free_bias=None;job.seat_seen=False
    job.partial_baseline=job.after_stroke_ns=job.contact_review_since=None
    job._stationary_review=None
    job._rim_review_ns=None
    job._takeover_reported=False
    job.axis_no_motion=0;job.hold_for_contact=False
    job.rolling_entry=job.recheck_before_rim=job.step_to_rim=False
    job.rolling_proof=None
    job.frozen_slip=None
    job.air_break_kind=None
    job.completion_sent=job.completion_held=False
    job.stroke_reference=job.capture_progress=job.contact_decision=None
    job.last_assessment_ns=0
    job.unpaired_since=None
    job.center_history=None;job.center_attempts=0;job.confirmed_approach=False
    if hasattr(job,'motion_frames'):job.motion_frames.clear()
    job.cfg.pop('_live_face',None)
    job.shift=job.global_hits=job.search=job.misses=0
    job.found=job.vision_lost=job.last_effort=job.check_since=None
    job.near=job.observing=job.edge_mode=job.pending_view=job.direct_axis=False

def _recovery_marks(job,shots,now):
    """A stationary, currently paired window. Never an entry permission."""
    if (not hasattr(job,'exposure_pose') or not hasattr(job,'grip_ready')
        or not job.grip_ready() or len(shots)!=3 or not _stationary(job.arm.read())):return False
    samples=[s.seat for s in shots]
    return bool(recent_three(samples,now,age_ns=180_000_000) and retreat_visible(samples,now)
        and all(s.cam is job.d.cam and s.live() and s.wrist.ns==s.seat.stamp
            and s.face and s.face.edge is not None and not getattr(s.face,'recenter_only',False)
            and getattr(s.face,'measured_marks',0)>=2 and s.seat.source=='marks'
            and not s.seat.entering and (s.seat.sleeve_quality or 0.)>=.70 for s in shots))

def _observed_extension(shots):
    """Three dark lengths must agree with a directly measured metal end.

    A dark aperture underneath the grip can extend a single dark stripe.
    This evidence is useful only outside the rim, never for engagement.
    """
    lengths=[];edges=[]
    for shot in shots:
        s=shot.seat
        if (s.dark_run_px is None or not 21.<s.dark_run_px<45.
            or not (s.tail_darkness or 0.)>=2. or s.tail_recovery is None
            or not 0.<s.tail_recovery<.88 or (s.sleeve_quality or 0.)<.80):return False
        lengths.append(s.dark_run_px)
        if s.visible_metal_px is not None:
            edges.append(s.visible_metal_px)
        else:
            lip=getattr(shot,'held',None)
            if lip is not None and getattr(lip,'confidence',0.)>=.70:
                x,y=lip[1]
                if not abs(x-s.center)<=6.:return False
                edges.append(y-s.shoulder)
    return bool(edges and np.ptp(lengths)<=3. and all(
        21.<v<48. and abs(v-np.median(lengths))<=4. for v in edges))

def _separation_check(travel,cross,gain,span_drop,shift,normal,actual,commanded):
    """Check physical separation independently of a sideways target change."""
    if not np.isfinite([travel,cross,gain,span_drop,actual,commanded,*shift]).all():return False
    return bool(travel>=.65 and cross<=.85 and gain>=.55 and span_drop>=.35
        and float(shift@normal)<=.50 and actual>2.4 and commanded>2.4)

def retry_after_contact(job,reason,*,precontact=False):
    """Withdraw only an observed, unseated tip; no lateral correction under load."""
    from .cartesian import Replan
    from ..cartesian_pacing import hold_measured
    from .geometry_usb import edge_target
    job.arm.poll()
    job.arm.read()
    if hasattr(job,'motion_frames'):job.motion_frames.clear()
    job.cfg.pop('_live_face',None)
    if getattr(job,"finishing",False) or getattr(job,"opened",False) or getattr(job,"release_started",False):
        raise RuntimeError("已进入松爪阶段，禁止重新退离")
    # A completed alignment move is already stationary. Re-entering the mode
    # here used to release the lateral reference before the first lift.
    untouched=precontact and _untouched(job)
    if precontact and not untouched:
        raise RuntimeError('接触状态未解除，禁止按空中对中复位')
    if not untouched:hold_measured(job.d.arm)
    job.log('alignment_recheck' if untouched else 'blocked_insert',
            reason=str(reason),precontact=precontact,contact_retries=job.contact_retries,
            precontact_retries=getattr(job,'precontact_retries',0))
    job.status('入口复测' if precontact else '遇阻卸力','停止推进，复测插头和端面',.85)
    if precontact and job.contact_start is not None:
        normal=job.contact_start[1]
    elif job.baseline is not None:
        normal=job.baseline[-1]
    elif job.contact_start is not None:
        normal=job.contact_start[1]
    else:raise RuntimeError('无有效孔轴，保持夹持')
    if job.effort is None or job.effort.error or '反馈' in str(reason):
        raise RuntimeError('接触反馈不可用，已停止推进')
    # A stop at the end of travel can also mean a seated connector. Resolve
    # that case with the normal multi-sensor release checks before withdrawal.
    if not precontact and (getattr(job,'engaged',False) or getattr(job,'contact_sent',False)):
        job.recovering=True
        try:
            job.report_effort()
            job.refine()
        finally:
            job.recovering=False
        if job.finishing:return
    latest_face=None
    latest_shots=()
    def observe(*,initial=False):
        nonlocal latest_face,latest_shots
        from .scene_transfer import Transfer,displaced_before_retry
        relocation=Transfer(job.d.cam) if initial and untouched and getattr(job.d,'cam',None) is not None else None
        start=time.monotonic_ns()
        # Wait without pushing for a consistent *new* window. Displacement
        # accumulated before the hold is not evidence of current movement.
        shots=[];stamp=None;hidden=0
        while True:
            job.arm.poll()
            if job.effort.error:raise RuntimeError('退离前反馈不可用，保持夹持')
            shot=job.fresh(stamp);stamp=shot.wrist.ns
            lock=getattr(job,'port_lock',None)
            if (initial and untouched and getattr(lock,'free_reference',False) and shot.face is None):
                paired=job.exposure_pose(stamp,wait=True)
                if paired is not None:shot=lock.evaluate(job,shot,paired,time.monotonic_ns())
            if hasattr(job,"check_held"):
                grip=job.check_held(job.arm.read())
                if hasattr(job,"track_slip"):
                    job.track_slip(shot,grip)
                    if (relocation is not None and time.monotonic_ns()-start>300_000_000
                        and displaced_before_retry(job,relocation,shot,time.monotonic_ns())):
                        return None
                    if not job.grip_ready():
                        shots.clear()
                        job.status("复核夹持","待夹持位置可确认后再判断退离",.76)
                        continue
            hidden=hidden+1 if shot.seat and shot.seat.hidden and not shot.seat.obstructed else 0
            if hidden>=3:raise AwaitObservation('连续遮住金属头，不能排除已插入，保持夹持')
            if (not shot.seat or shot.seat.stamp!=stamp or not shot.face or shot.face.edge is None
                    or getattr(shot.face,'recenter_only',False)):
                shots.clear()
                if relocation is None or stamp-getattr(relocation,'reported_ns',0)>750_000_000:
                    job.status("退离前复测","保持不动，等待端面和线头同时可见",.76)
                continue
            if shot.seat.hidden or shot.seat.obstructed:
                shots.clear()
                job.status("等待遮挡移开","保持不动，恢复视野后复核",.76)
                continue
            shots=(shots+[shot])[-3:]
            if len(shots)<3:continue
            evidence=[s.seat for s in shots]
            if not retreat_visible(evidence,time.monotonic_ns()):
                if all(s.separation<=.61 or s.shadow<=.10 for s in evidence):
                    raise AwaitObservation("无法排除啮合，保持夹持")
                job.status("等待端面稳定","保持不动，复测相对运动",.76)
                continue
            q,p,r=job.pose()
            frames=[s.face for s in shots]
            shape=shots[-1].wrist.image.shape
            if hasattr(job,"exposure_pose"):
                from .geometry_usb import register_edges
                poses=[job.exposure_pose(s.wrist.ns,wait=True) for s in shots]
                if any(pose is None for pose in poses):
                    shots.clear()
                    job.status("等待退离位姿同步","等待双标记对应的实测关节反馈",.76)
                    continue
                q=poses[-1]
                seed=edge_target(q,[frames[-1]],shape,job.cfg)
                if seed is None:continue
                frames=register_edges(poses,frames,shape,seed.xyz[2],plane=(seed.xyz,normal))
                if len(frames)<2:continue
            face=edge_target(q,frames,shape,job.cfg)
            if face is not None and retreat_visible(evidence,time.monotonic_ns()):
                latest_face=face;latest_shots=tuple(shots)
                return p,r,face.xyz,float(np.median([s.span for s in evidence])),evidence
            job.status("重新确认孔轴","当前点对不稳定，等待新观测",.76)
    initial_view=observe(initial=True)
    if initial_view is None:return
    p,r,face,span,evidence=initial_view
    def exterior(*,require_metal=True):
        return bool(untouched and hasattr(job,'exposure_pose') and hasattr(job,'grip_ready')
            and job.grip_ready() and _exterior_samples(latest_shots,job.d.cam,
                time.monotonic_ns(),require_metal=require_metal))
    def extension():
        return bool(exterior() or (exterior(require_metal=False)
            and _observed_extension(latest_shots)))
    clear=bool(untouched and (p-face)@normal>.75 and all(
        s.separation>.70 and s.shadow>.11 and not s.entering for s in evidence))
    retain=False;reanchored=False
    if clear:
        lead=job.arm.commanded_tip()-p
        cross=float(np.linalg.norm(lead-normal*(lead@normal)))
        retain=bool(cross<4.9 and abs(lead@normal)<3.)
        # A previous error >4.9 mm used to fall back to a generic MoveL:
        # its first movement was a sideways pull toward the old command.
        # Never replay that command. At a verified observation height a
        # stationary re-anchor and a fresh view can be the whole recovery.
        if not retain or (float((p-face)@normal)>=4.6 and cross>.85):
            if (not np.isfinite(lead).all() or not _stationary(job.arm.read())
                or not exterior(require_metal=float((p-face)@normal)<4.6)):
                raise RuntimeError('旧指令与实测位置不符，未确认可复位，保持夹持')
            job.arm.poll()
            hold_measured(job.d.arm)
            old_p=p.copy();old_face=face.copy()
            p,r,face,span,evidence=observe()
            lead=job.arm.commanded_tip()-p
            gap=float((p-face)@normal)
            new_cross=float(np.linalg.norm(lead-normal*(lead@normal)))
            if (not exterior(require_metal=gap<4.6) or gap<=.75
                or np.linalg.norm(face-old_face)>2.5 or (face-old_face)@normal>.5
                or np.linalg.norm(p-old_p)>.85 or not _stationary(job.arm.read())
                or not new_cross<=.85 or not abs(lead@normal)<.85):
                raise RuntimeError('复位后尖端或端面仍在移动，保持夹持')
            reanchored=retain=True
            job.log('alignment_reanchored',previous_lead=cross,lead=new_cross,gap=gap)
    if untouched and not clear:
        hold_measured(job.d.arm)
        p,r,face,span,evidence=observe()
    from .plug_axis import plug_rotation
    if (p-face)@normal < -2. or normal@plug_rotation(r,job.cfg)[:,0]>-.9968:
        raise AwaitObservation('退出轴线或啮合深度不确定，保持夹持')
    if job.baseline is not None:
        drift=(face-job.baseline[2])-(p-job.baseline[0])
        job.log('contact_relative_shift',lateral=float(np.linalg.norm(drift-normal*(drift@normal))))
    if not precontact and job.contact_retries>=2:
        # Each further attempt needs freshly verified separation, a current
        # grip and feedback. The counter is for reporting only. A new trial
        # cannot be authorized by an old verdict or by the retry count.
        if not hasattr(job,'exposure_pose') or not hasattr(job,'grip_ready'):
            raise RuntimeError('缺少当前夹持和相机反馈，不能盲目重复退离')
        while not _recovery_marks(job,latest_shots,time.monotonic_ns()):
            job.arm.poll()
            job.status("复核退离","仍保持夹持，重新观察孔轴和外露段",.74)
            p,r,face,span,evidence=observe()
            if (p-face)@normal < -2. or normal@plug_rotation(r,job.cfg)[:,0]>-.9968:
                raise AwaitObservation('退出轴线或啮合深度不确定，保持夹持')
        job.cfg['_slow_entry']=True
    if not precontact:
        job.contact_retries+=1
        job.status("沿轴退离",f"第 {job.contact_retries} 次重新对准，确认脱离后自动继续",.71)
    else:job.precontact_retries=getattr(job,"precontact_retries",0)+1
    gap=float((p-face)@normal)
    if (clear and retain and gap>=4.6 and float((p+lead-face)@normal)>2.4
            and (reanchored or (_recovery_marks(job,latest_shots,time.monotonic_ns())
                                and exterior(require_metal=False)))):
        job.recenter_once=True
        _reobserve_free(job,latest_face,gap,0.)
        return
    short_lift=bool(clear and retain and 1.2<gap<4.6 and extension())
    # If the lip is intermittent, keep the original contact-level safeguards
    # for a short trial. Do not re-zero the load using this weaker evidence.
    guarded_probe=bool(clear and retain and not short_lift and 1.2<gap<4.6
        and _recovery_marks(job,latest_shots,time.monotonic_ns())
        and all(s.dark_run_px is not None for s in evidence))
    # A stopped high-load attempt can still be well above the opening. Keep
    # its first monitored withdrawal and contact retry count unconditionally.
    dive=getattr(job,'immersion_state',None)
    summary=getattr(job,'last_effort',None) or {}
    exterior_break=bool(not precontact and job.baseline is not None
        and getattr(job,'engaged',False) and not getattr(job,'contact_sent',False)
        and not getattr(job,'hold_for_contact',False) and gap>1.2
        and dive is not None and dive.phase=='exposed' and not dive.shortened
        and 0<=time.monotonic_ns()-dive.stamp_ns<500_000_000
        and not dive.conflict and dive.depth_mm is not None and dive.depth_mm<-.75
        and summary.get('status')=='measured' and summary.get('axial_travel_mm',0.)>.20
        and not summary.get('load_break')
        and _recovery_marks(job,latest_shots,time.monotonic_ns()))
    if short_lift and not _stationary(job.arm.read()):
        raise RuntimeError('入口复位前关节未停稳，保持夹持')
    # Grip displacement that triggered a stopped approach is already
    # included in the free-view recheck. Do not count that SAME displacement
    # again as a new slip during withdrawal. Keep the original depth anchor.
    if (getattr(job,'slip_tracker',None) is not None and job.grip_ready()
            and retreat_visible(evidence,time.monotonic_ns())):
        job.motion_slip=job.slip_mm.copy()
        job.frozen_angle=job.grip_slip.rotation_deg
        job.shift_warning=None
    job.mark('withdraw')
    try:
        if not untouched:job.status('沿孔轴退离','先小幅退出，确认充电器没有随动',.68)
        def retreat(goal,rate):
            retries=0
            last_gap=None;stationary_retries=0
            while True:
                try:
                    if retries and short_lift and retain:
                        # The first hold changed both measured and commanded
                        # origins. Re-project at the planner's actual start.
                        job.cfg['_verified_lift_retry']=True
                    try:watch_axis(job,goal,r,-normal,rate,withdraw=True,retain=retain)
                    finally:job.cfg.pop('_verified_lift_retry',None)
                    return
                except (LostRetreatView,Replan) as exc:
                    # Never resume an uncertain command. A missed commit can
                    # be re-planned once from fresh, stationary observations.
                    if isinstance(exc,Replan) and (getattr(exc,'dispatched',None) is not False or retries>=1):
                        raise
                    retries+=1
                    job.log("withdraw_recheck",reason=str(exc),goal=goal,recheck=retries)
                    hold_measured(job.d.arm)
                    here,_,current,width,_=observe()
                    if short_lift and not extension():
                        if getattr(job,'attended_recheck',False):
                            job.status('重测线头外露','等待新的金属端、套管和双标记测量',.73)
                            while not extension():
                                job.arm.poll()
                                if job.effort.error:raise RuntimeError('退离前反馈不可用')
                                here,_,current,width,_=observe()
                        else:raise Blocked('入口复位途中未确认完全外露')
                    moved=float((here-p)@normal)
                    if (np.linalg.norm(current-face)>2.5 or (current-face)@normal>.5
                            or (moved>=.65 and (width>=span-.35 or moved-(current-face)@normal<.55))):
                        raise Blocked("退离期间端面随动")
                    outstanding=float((goal-here)@normal)
                    if outstanding<.25:return
                    if short_lift and retain:
                        lateral=float(np.linalg.norm((here-p)-normal*moved))
                        if (not _stationary(job.arm.read()) or lateral>.85 or not job.grip_ready()
                            or not _untouched(job) or job.effort.error):
                            raise Blocked('退离复测未确认静止、外露或轴向位置')
                        job.log('withdraw_reproject',remaining=outstanding,lateral=lateral,
                                moved=moved,goal=goal,axis=normal,tip=here)
                    if last_gap is not None:
                        stationary_retries=stationary_retries+1 if last_gap-outstanding<.15 else 0
                        if stationary_retries>=2:
                            raise Blocked("退离视野反复中断，实测退距未增加")
                    last_gap=outstanding
                    job.status("恢复退离","核对外露线头，仅沿孔轴完成剩余退距",.68)
        def separation(*,side_stopped=False):
            # A changed pair can imply a physically impossible height jump.
            # Discard the projection, re-observe at rest, never pull again
            # to clear a bad view. A moving target needs a second matching
            # post-lift window before it can become a new search hint.
            previous=None
            for trial in range(3):
                p2,_,face2,span2,_=observe()
                shift=face2-face
                travel=float((p2-p)@normal)
                gain=travel-float(shift@normal)
                actual=float((p2-face2)@normal)
                cross=float(np.linalg.norm((p2-p)-normal*travel))
                commanded=float((job.arm.commanded_tip()-face2)@normal)
                good=_separation_check(travel,cross,gain,span-span2,shift,normal,actual,commanded)
                visual=_recovery_marks(job,latest_shots,time.monotonic_ns())
                strong=visual and _exterior_samples(latest_shots,job.d.cam,
                                        time.monotonic_ns(),require_metal=False)
                lateral=float(np.linalg.norm(shift-normal*(shift@normal)))
                stable=previous is not None and np.linalg.norm(previous-face2)<.55
                relative_cross=float(np.linalg.norm(p2-p-shift-normal*gain))
                if side_stopped:
                    # The original path has been cancelled at the hardware
                    # guard. Never resume it. Only a newly confirmed common
                    # displacement at rest can seed a different observation.
                    good=bool(_separation_check(travel,relative_cross,gain,span-span2,
                                    shift,normal,actual,commanded)
                        and stable and travel>=1.5 and gain>=1.5 and actual>=4.6
                        and relative_cross<=.55 and .45<=lateral<=5.
                        and (p2-p-normal*travel)@(shift-normal*(shift@normal))>0.
                        and visual and extension())
                    if good:
                        stopped=StrokeMonitor(job.effort,-normal,job.cfg,time.monotonic())
                        stopped.stationary_bias()
                optical_clear=bool(short_lift and stable and actual>=4.6
                    and span-span2>=3. and travel>=2. and gain>=2.
                    and all(s.seat.separation>.70 and (s.seat.sleeve_quality or 0.)>=.80
                            and (s.seat.dark_run_px or 0.)>21 for s in latest_shots))
                # Independent span and motion evidence can replace a lost
                # lip only after reaching a verified free observation pose.
                separated=good and visual and ((strong and np.linalg.norm(shift)<=2.5)
                    or (stable and actual>=4. and gain>=1.5 and travel>=1.5 and lateral<=5.
                        and span-span2>=1.5 and abs(float(shift@normal))<=.50
                        and (strong or optical_clear or _observed_extension(latest_shots))))
                job.log('withdraw_check',precontact=precontact,clear=clear,retain=retain,
                        travel=travel,separation_gain=gain,span_drop=span-span2,face_shift=shift,
                        actual_gap=actual,lateral=cross,face_lateral=lateral,review=trial,
                        visual=visual,confirmed=bool(separated),side_stopped=side_stopped,
                        relative_lateral=relative_cross)
                if separated:
                    if exterior_break:
                        job.log('reacquire_after_resistance',attempt=job.contact_retries,
                            precontact_retries=job.precontact_retries,withdraw_mm=travel)
                    job.recenter_once=True
                    _reobserve_free(job,latest_face,actual,travel)
                    return
                if (not side_stopped and cross>.85) or travel<.65:break
                previous=face2.copy()
                job.tr.prediction=None
                job.status('原位复测端面','已停止抬升，重新确认双点、实际退距和相对位置',.69)
            raise Blocked('端面或退距尚未确认，停止抬升')
        if short_lift or guarded_probe:
            # Move only to the local observation height. No second lift is
            # scheduled unless an actual contact recovery requires one.
            step=max(1.,4.8-gap)
            if guarded_probe:step=min(step,2.5)
            goal=p+normal*step
            if float((goal-job.arm.commanded_tip())@normal)<=0.:
                raise Blocked('入口复位旧指令超过目标，保持夹持')
            job.status('沿轴重新对中',f'线头仍在孔外，沿原轴抬起 {step:.2f} mm 后复测',.68)
            job.log('precontact_lift',gap=gap,step=step,lead=lead,goal=goal)
            key='_precontact_recover' if short_lift else '_guarded_probe'
            job.cfg[key]=True
            side_stopped=False
            try:
                retreat(goal,.20)
            except Blocked as exc:
                if str(exc)!='退离时横向偏离孔轴' or not short_lift:raise
                job.arm.poll()
                state=job.arm.read()
                if (state.get('motion_active',True) or state.get('fault')
                    or state.get('j2_blocked',False) or job.effort.error):raise
                side_stopped=True
                job.log('withdraw_stopped_review',reason=str(exc))
            finally:job.cfg.pop(key,None)
            separation(side_stopped=side_stopped)
            return
        if clear:
            job.status('入口退离','未推进且金属头外露，沿原轴抬起再对中',.68)
        retreat(p+normal*(5.5 if clear else 2.5),.32 if clear else .20)
        if exterior_break:
            separation()
            return
        p2,_,face2,span2,_=observe()
        travel=float((p2-p)@normal)
        gain=float((p2-p-face2+face)@normal)
        job.log("withdraw_check",precontact=precontact,clear=clear,retain=retain,travel=travel,
                separation_gain=gain,span_drop=span-span2,face_shift=face2-face)
        if (not clear and 0<=travel<.65 and np.linalg.norm(face2-face)<.55 and
                abs((face2-face)@normal)<.25 and gain>=-.05 and span2<=span+.25):
            job.status('补足试退','端面已稳定，按原轴复核实际退距',.68)
            retreat(p+normal*4.,.20)
            p2,_,face2,span2,_=observe()
            travel=float((p2-p)@normal)
            gain=float((p2-p-face2+face)@normal)
        if (face2-face)@normal>.5 or travel<.65 or gain<.55 or span2>=span-.35 or np.linalg.norm(face2-face)>2.5:
            raise RuntimeError('插头未明确脱开或充电器随动，停止抬升')
        # A less certain lip retains the original guarded first lift. Once
        # that lift has independently demonstrated separation at an actual
        # observation height, there is no reason to command another 7 mm.
        if (clear and retain and exterior(require_metal=False)
            and float((p2-face2)@normal)>=4.6
            and float((job.arm.commanded_tip()-face2)@normal)>2.4
            and np.linalg.norm((p2-p)-normal*travel)<=.85):
            _reobserve_free(job,latest_face,float((p2-face2)@normal),travel)
            return
        job.status('抬高重定位','保持方向，重新获取端面',.50)
        retreat(p2+normal*(7. if clear else 9.),.48 if clear else .32)
        q3,p3,_=job.pose()
        if (p3-p2)@normal<3.:
            # The first lift is already confirmed. Re-measure actual clearance
            # rather than discarding it because the second leg fell short.
            p3,_,face3,span3,_=observe()
            clearance=float((p3-face3)@normal)
            relative=float((p3-p-face3+face)@normal)
            job.log('withdraw_clearance',gap=clearance,relative=relative,span_drop=span-span3)
            if ((face3-face)@normal>.5 or np.linalg.norm(face3-face)>2.5
                    or relative<.55 or span3>=span-.35):
                raise Blocked("复测未确认分离")
            if clearance<4.:
                # One absolute goal, measured along the initial axis only.
                retain=False
                retreat(p3+normal*(6.-clearance),.32)
                p3,_,face3,span3,_=observe()
                if ((p3-face3)@normal<4. or (face3-face)@normal>.5 or
                    np.linalg.norm(face3-face)>2.5 or span3>=span-.35):
                    raise Blocked("端面未脱离")
    except (Blocked,Replan,AwaitObservation) as exc:
        if isinstance(exc,AwaitObservation) and not getattr(job,"attended_recheck",False):raise
        job.log("withdraw_interrupted",reason=str(exc),kind=type(exc).__name__,
                dispatched=getattr(exc,'dispatched',None))
        # A halted lift may already have cleared the rim. Never replay it.
        # Reacquire only from a new, unloaded, stationary exterior window.
        visual_retry=(getattr(job,'attended_recheck',False) and untouched and
            (isinstance(exc,Replan) and getattr(exc,'dispatched',None) is False or
             isinstance(exc,(AwaitObservation,LostRetreatView)) or
             str(exc) in ('入口复位途中未确认完全外露','退离视野反复中断，实测退距未增加',
                '退离复测未确认静止、外露或轴向位置','退离时横向偏离孔轴','端面或退距尚未确认，停止抬升')))
        if ((visual_retry or isinstance(exc,Blocked) and str(exc) in ('受力但轴向无进展','持续高阻力','退离前原有轴向负载尚未解除'))
            and hasattr(job,'exposure_pose') and getattr(job,'slip_tracker',None) is not None
            and not getattr(job,'axial_latched',False) and not job.effort.error):
            job.arm.poll()
            hold_measured(job.d.arm)
            stopped_ns=time.monotonic_ns()
            job.status('退离后复测','核对外露长度和卸力反馈，确认后重新对准',.69)
            previous=None
            checks=0
            while checks<6 or getattr(job,'attended_recheck',False):
                job.arm.poll()
                if checks>=6:
                    # Passive observation only. Do not replay either stroke.
                    # Every exit below requires the original clearance and
                    # load predicates, even after many observation windows.
                    if checks==6:
                        job.log('withdraw_monitoring',reason=str(exc),motion=False)
                    job.status("等待卸力 · 持续复核","保持夹持，未确认脱离前不再推进。按暂停可接管。",.70)
                    job.d.cancel.wait(.06)
                    job.arm.poll()
                checks+=1
                try:
                    resumed=observe(initial=bool(untouched and getattr(job,'attended_recheck',False)))
                    if resumed is None:return
                    here,_,current,width,frames=resumed
                except AwaitObservation:
                    if not getattr(job,'attended_recheck',False):raise
                    previous=None
                    continue
                stamp=time.monotonic_ns()
                if frames[0].stamp<=stopped_ns or not _stationary(job.arm.read()):
                    previous=None
                    continue
                height=float((here-current)@normal)
                moved=float((here-p)@normal)
                shift=current-face
                if not (height>1.2 and _recovery_marks(job,latest_shots,stamp)
                    and _exterior_samples(latest_shots,job.d.cam,stamp,require_metal=True)
                    and abs(shift@normal)<.5 and np.linalg.norm(shift)<2.
                    and job.grip_ready() and job.grip_slip.status=='stable'):continue
                if (previous is None or not 0<stamp-previous[0]<450_000_000
                    or np.linalg.norm(previous[1]-current)>.45):
                    previous=(stamp,current.copy())
                    continue
                if not untouched and not (moved>=.65 and height>=2.5 and span-width>=.35
                    and moved-shift@normal>=.55 and np.linalg.norm(here-p-normal*moved)<.85):continue
                # Only a confirmed, still-unentered, independently unloaded
                # tip may return to a guarded lift. No pressure replay.
                # The paired observations above already require height > 1.2.
                near_rim = height <= 2.4
                check_lateral = visual_retry and (
                    near_rim or float((job.arm.commanded_tip() - current) @ normal) <= 2.4
                )
                if (near_rim or check_lateral) and (not untouched or getattr(job,'rest_retry',False)):
                    continue
                if check_lateral and np.linalg.norm(here-p-normal*moved) > .85:
                    continue
                try:
                    monitor=StrokeMonitor(job.effort,-normal,job.cfg,time.monotonic())
                    monitor.stationary_bias()
                except Blocked:
                    continue
                job.arm.poll()
                job.rest_retry=near_rim
                job.recenter_once=True
                job.cfg['_slow_entry']=True
                job.log('withdraw_at_rest',gap=height,travel=moved,reason=str(exc))
                _reobserve_free(job,latest_face,height,moved)
                return
        if untouched:
            raise RuntimeError('入口复位未完成，保持夹持 · '+str(exc)) from exc
        raise RuntimeError('退离受阻或未到位，停止并保持夹持 · '+str(exc)) from exc
    job.separation_epoch=getattr(job,'separation_epoch',0)+1
    job.log('reacquire_after_resistance',attempt=job.contact_retries,
            precontact_retries=getattr(job,'precontact_retries',0),withdraw_mm=float((p3-p)@normal))
    reset_target(job)

def finishing_rate(default,depth,travel,samples,summary,now_ns):
    """Only the second segment with measured entry may use the faster feed.
    This scales reference speed, never motor torque or the endpoint.
    """
    if not summary or summary.get('status')!='measured':return default
    if summary.get('samples',0)<12 or summary.get('max_gap_ms',1e6)>45:return default
    if summary.get('load_break') or summary.get('peak_nm',1.)>=.48:return default
    if abs(summary.get('tail_nm',1.))>=.30 or summary.get('axial_travel_mm',0)<1.:return default
    if not (.75<=depth<4.85 and travel>=1. and len(samples)==3):return default
    if not (0<=now_ns-samples[-1].stamp<250000000 and
            0<samples[-1].stamp-samples[0].stamp<=350000000 and
            samples[0].stamp<samples[1].stamp<samples[2].stamp):return default
    if not all(s.entering and not s.hidden and not s.obstructed and abs(s.side)<.03
               and s.separation>.54 for s in samples):return default
    return min(.28,default*1.12)
