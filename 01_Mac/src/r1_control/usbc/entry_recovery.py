"""Observation and transition policy strictly before contact, no bus access.

A nominally covered aperture does not prove either clearance or engagement.
Compare a fresh physical shoulder, both current finger bevels and metal edge
with the original grasp. Never modify an input image or supply synthetic seats.
"""
from collections import deque
from dataclasses import dataclass,replace
import math

import cv2 as cv
import numpy as np

from .alignment import axes
from .geometry_usb import tip_pose
from .grip_pose import _tilt
from .slip import _metric,Slip
from .upper_sleeve import paired_corners


@dataclass(frozen=True)
class Section:
    stamp: int
    jaw: np.ndarray
    span: float
    roll: float
    tube: np.ndarray
    width: float
    exposed_px: float
    quality: float


def _bevels(image,x,top,shoulder):
    """Intersect both actual pad plateaux and their outer diagonals.

    Clutter under one bevel can win a strongest-edge search. Use only a
    sustained first transition which has the dark pad directly above it.
    """
    y0=top-42
    g=cv.cvtColor(image[y0:shoulder-5,x-98:x+99],cv.COLOR_BGR2GRAY)
    pad=cv.GaussianBlur(g,(5,5),1.).astype(float)
    offset=np.arange(26,94)
    lines=pad[:,98+np.array([[-1],[1]])*offset]
    slope=lines[8:-4]-lines[4:-8]
    ok=(slope>31.)&(lines[:-12]<85.)&(lines[12:]>92.)&(lines[12:]-lines[:-12]>50.)
    ok[1:-1]&=(slope[1:-1]>slope[2:])&(slope[1:-1]>=slope[:-2])
    ok[0]=ok[-1]=False
    loc=ok.argmax(axis=0)
    idx=np.arange(len(offset));sides=np.arange(2)[:,None]
    valid=ok[loc,sides,idx]
    k=np.maximum(1,loc)
    a,b,c=(slope[k+j,sides,idx] for j in (-1,0,1))
    y=y0+6+loc+np.clip(.5*(a-c)/np.minimum(a+c-2.*b,-1.e-6),-.5,.5)
    points=[]
    for sign,keep,z in zip((-1,1),valid,y):
        flat=keep&(offset>=29)&(offset<=41)
        if flat.sum()<10 or np.ptp(z[flat])>3.8:return None
        level=float(np.median(z[flat]))
        if not top+16.<level<shoulder-12.:return None
        edge=keep&(offset>=50)&(z<level-3.)
        u,v=offset[edge],z[edge]
        if len(u)<15:return None
        bins=np.arange(.81,1.345,.035)
        candidates=v[None,:]+u[None,:]*bins[:,None]
        intercept=np.median(candidates,axis=1)
        hits=np.abs(candidates-intercept[:,None])<1.8
        use=hits[hits.sum(axis=1).argmax()]
        u,v=u[use],v[use]
        if len(u)<15 or np.ptp(u)<20 or u[0]>67:return None
        a,b=np.polyfit(u,v,1)
        corner=(level-b)/a
        if (not -1.34<a<-.80 or not 39.<corner<63. or u[0]-corner>13.
                or np.std(v-(a*u+b))>1.05):return None
        points.append(np.array([x+sign*corner,level]))
    return points


def _peak(v,index):
    a,b,c=v[index-1:index+2]
    return index+float(np.clip(.5*(a-c)/min(-1.e-8,a+c-2*b),-.5,.5))


def section(image,sleeve,stamp):
    """Measure two pad corners and two distinct tube transitions on this image.

    The supplied silhouette is only a crop hint. Each edge must have fresh
    contrast with matching polarity across independent pixel columns.
    """
    if (sleeve is None or not isinstance(image,np.ndarray) or image.shape!=(1080,1920,3)
            or not np.isfinite([sleeve.top,sleeve.shoulder]).all()):return None
    x,y=np.rint(sleeve.top).astype(int)
    sy=int(round(sleeve.shoulder[1]))
    if not (135<x<1785 and 48<y<955 and 85<sy-y<143 and sy<1010):return None
    pair=_bevels(image,x,y,sy)
    if pair is None:pair=paired_corners(image,sleeve)
    # The measured, independently tracked pad pair may remain visible even
    # when a distant pattern prevents a new full-bevel fit.
    if pair is None and getattr(sleeve,'jaw_confidence',0.)>=.70:
        pair=sleeve.jaw_left_px,sleeve.jaw_right_px
    if pair is None or any(np.shape(v)!=(2,) for v in pair):return None
    left,right=np.array(pair,float)
    diff=right-left
    mid=(left+right)*.5
    if (not np.isfinite(pair).all() or abs(diff[1])>5. or not 89.<diff[0]<107.
            or abs(mid[0]-x)>12. or not y+30<mid[1]<sy-10):return None
    # Refine the white sleeve axis between the two dark pads by fitting
    # opposed half-height transitions. The aperture never enters this fit.
    gray=cv.cvtColor(image[y-18:sy+50,x-45:x+46],cv.COLOR_BGR2GRAY)
    gray=cv.GaussianBlur(gray,(5,5),1.).astype(np.float32)
    yy=np.arange(y+8,int(mid[1])-7,2)
    scan=gray[yy-y+18]
    band=np.stack((scan[:,45::-1],scan[:,45:]),axis=1)
    middle=scan[:,40:51].mean(axis=1)
    outside=band[:,:,31:39].mean(axis=2)
    level=.5*(middle[:,None]+outside)
    j=(band<level[:,:,None]).argmax(axis=2)
    I=np.arange(len(yy))[:,None]
    J=np.arange(2)
    a,b=band[I,J,j-1],band[I,J,j]
    valid=((middle[:,None]-outside>45.)&(outside<77.)&(j>=8)&(j<=29)&(a-b>2.)).all(1)
    edges=j-1+(a-level)/np.maximum(1.,a-b)
    width=edges.sum(1)
    valid&=(width>25.)&(width<47.)
    if valid.sum()<10 or np.ptp(yy[valid])<20.:return None
    dy=yy[valid]-y
    centres=x+.5*(edges[valid,1]-edges[valid,0])
    slope,intercept=np.polyfit(dy,centres,1)
    residual=float(np.std(centres-(intercept+slope*dy)))
    if residual>.45 or abs(slope)>.16:return None
    z=np.arange(y-18,sy+50,dtype=np.float32)
    xx=intercept+slope*(z-y)
    uu=xx[:,None]-x+45+np.arange(-7,8,dtype=np.float32)
    sample=cv.remap(gray,uu.astype('f'),np.broadcast_to(np.arange(len(z),dtype='f')[:,None],uu.shape),cv.INTER_LINEAR)
    column=sample[:,3:12].mean(1)
    grad=np.gradient(column)
    top=11+int(np.argmax(grad[11:26]))
    j0=sy-y+18
    neck=j0-7+int(np.argmin(grad[j0-7:j0+8]))
    if (grad[top]<4. or -grad[neck]<1.8 or
            np.sum(sample[top+4]-sample[top-4]>25.)<11 or
            np.sum(sample[neck-4]-sample[neck+4]>9.)<9):return None
    # An end transition is a contraction warning or independent visual
    # witness only. No depth value or release vote is derived from it.
    window=np.arange(neck+14,min(neck+46,len(grad)-4))
    end=int(window[np.argmax(abs(grad[window]))])
    if (abs(grad[end])<2. or np.sum(abs(sample[end-3]-sample[end+3])>7.)<7
            or end in (window[0],window[-1])):return None
    top_y=_peak(grad,top)+y-18
    shoulder_y=_peak(-grad,neck)+y-18
    y2=np.array([top_y,shoulder_y])
    tube=np.column_stack((intercept+slope*(y2-y),y2))
    if not 88.<shoulder_y-top_y<142.:return None
    return Section(int(stamp),mid,float(np.linalg.norm(diff)),math.atan2(diff[1],diff[0]),
                   tube,float(np.median(width[valid])),float(end-neck),min(.83,.89-.32*residual))


def outside(job):
    return bool(getattr(job,'single_stroke',False) and job.cfg.get('_servo_entry')
                and not job.occupied and job.free_observation() and not job.finishing
                and not getattr(job,'crossed_rim',False) and not getattr(job,'axial_latched',False)
                and not getattr(job,'recheck_before_rim',False) and not getattr(job,'stroke_stage',0)
                and getattr(job,'partial_baseline',None) is None and not getattr(job,'recovering',False)
                and not getattr(job,'grip_reseat_required',False)
                and getattr(job,'effort',None) is not None and not job.effort.error)


class GripWindow:
    def __init__(self):
        self.samples=deque(maxlen=3)
        self.reference=None
        self.previous=None
        self.original=None
        self.last=0
        self.report=0
        self.key=None
        self.hint=None
        self.auxiliary=None

    def reset_window(self):
        self.samples.clear()
        self.auxiliary=None

    def observe(self,job,shot,gripper,slip,now):
        """Do not replace a loss, shift, obstruction, or active stroke."""
        frame=shot.wrist
        stamp=frame.ns
        key=(id(shot.cam),getattr(frame,"generation",0))
        if self.key!=key:
            self.__init__()
            self.key=key
        if stamp<=self.last:return slip
        self.auxiliary=None
        if stamp-self.last>155_000_000:self.reset_window()
        self.last=stamp
        lock=getattr(job,"fixed_grip",None)
        initial=lock is None and getattr(job.slip_tracker,"allow_reference",False)
        if not initial and slip.status!="unknown":
            self.reset_window()
            return slip
        if (not initial and (lock is None or not lock.same_hold(shot,gripper) or not outside(job)
            or self.original is None or job.target is None or not job.edge_mode or job.frozen_slip is not None)):
            return slip
        if (getattr(shot,'contact_occluded',False) or getattr(shot,'occupied',False)
            or shot.cam is not job.d.cam or not 0<=now-stamp<165_000_000
            or not 0<=frame.age<.17 or slip.stamp_ns!=stamp):return slip
        if initial:
            if (slip.status!='stable' or slip.confidence<.65 or shot.held is None
                or shot.sleeve is None or not shot.sleeve.shoulder_observed
                or shot.sleeve.bright_transition):return slip
            if self.reference is None and shot.sleeve.confidence>=.65:
                self.hint=shot.sleeve
                self.original=slip
                self.initial_length=float(shot.held[1][1]-shot.sleeve.shoulder[1])
        else:
            seat=shot.seat
            face=shot.face
            if ((seat is not None and (seat.stamp!=stamp or seat.hidden or seat.seated or seat.entering
                or seat.obstructed or seat.separation<=.70 or seat.source!="marks")) or
                face is None or face.edge is None or face.measured_marks<2 or face.recenter_only
                or getattr(face,'terminal_only',False) or abs(slip.opening_delta)>.004
                or abs(slip.rotation_deg)>1.1):return slip
            q=job.exposure_pose(stamp)
            if q is None:return slip
            p,_=tip_pose(q,job.cfg)
            n=axes(job.target)[:,2]
            gap=float((p-job.target.xyz)@n)
            if not 2.4<gap<=16.:return slip
        hint=shot.sleeve if shot.sleeve is not None else self.hint
        if hint is None or not hint.shoulder_observed or hint.bright_transition:return slip
        observed=section(frame.image,hint,stamp)
        if observed is None:return slip
        if initial:
            if 22.<=observed.exposed_px<=43. and observed.quality>=.70:
                self.reference=observed
                self.original=slip
                self.hint=hint
            return slip
        ref=self.reference
        # Never infer a contact from a missing detector. Independent strip
        # measurements are kept only as diagnostics in this case.
        length=ref.exposed_px if ref is not None else self.initial_length
        if (not 22.<=length<=43. or observed.exposed_px<22. or
                abs(observed.exposed_px-length)>3.):
            if now-self.report>360_000_000:
                job.log("entry_strip",stamp=stamp,gap=gap,span=observed.span,
                        measured_px=observed.exposed_px,
                        reference_px=length,
                        shoulder=observed.tube[1],contact_available=seat is not None,
                        reference_confirmed=ref is not None)
                self.report=now
            return slip
        if seat is None:
            # Re-run the original photometric measurement on a new strip
            # only for non-contact grip observation. Do not append the
            # result to the task's seat or immersion histories.
            from .seating import contact
            dy=observed.tube[1]-observed.tube[0]
            tube=replace(self.hint,top=observed.tube[0],shoulder=observed.tube[1],
                image_tilt_deg=math.degrees(math.atan2(dy[0],dy[1])),
                width_px=observed.width,confidence=observed.quality)
            seat=contact(frame.image,face.edge,stamp,sleeve=tube)
            if (seat is None or seat.hidden or seat.obstructed or seat.entering or seat.seated
                    or seat.separation<=.70 or seat.shadow<=.10 or (seat.visible_metal_px or 0.)<24.):
                return slip
        if ref is None:
            # Some starts have a direct, measured metal edge but one
            # finger touches a dark background. Never invent its position.
            # Compare both measured sleeve ends in the original camera
            # frame, with no putative jaw translation or rotation.
            prior=np.array([self.hint.top,self.hint.shoulder])
            current=observed.tube
            if (np.max(abs(current-prior))>2. or observed.quality<.76
                    or abs(self.hint.width_px-observed.width)>3.5):return slip
        else:
            if (abs(ref.span-observed.span)>2.5 or np.linalg.norm(ref.jaw-observed.jaw)>6.
                    or abs(observed.roll-ref.roll)>.029 or abs(observed.width-ref.width)>1.8):
                return slip
            rot=observed.roll-ref.roll
            M=np.array([[math.cos(rot),-math.sin(rot)],[math.sin(rot),math.cos(rot)]])
            current=(observed.tube-observed.jaw)@M+ref.jaw
            prior=ref.tube
        if (observed.quality<.7 or abs(observed.tube[1,1]-seat.shoulder)>2.5
            or abs(observed.tube[1,0]-seat.center)>5.):return slip
        direct=seat.visible_metal_px
        if direct is None and shot.held is not None and getattr(shot.held,"confidence",0.)>=.65:
            direct=float(shot.held[1][1])-seat.shoulder
        if direct is None or not 21.<=direct<=45. or abs(direct-observed.exposed_px)>3.:return slip
        x0=_metric(prior)
        x1=_metric(current)
        if x0 is None or x1 is None:return slip
        diff=x1-x0
        if np.linalg.norm(diff[0]-diff[1])>.30 or not np.isfinite(diff).all():return slip
        angle=[]
        for pair in (prior,current):
            theta=_tilt(pair[0],pair[1],pair[1]+[0.,30.])
            if theta is None:return slip
            angle.append(theta)
        da=angle[1]-angle[0]
        a,b=diff.mean(axis=0)
        if abs(a)>.25 or abs(b)>.14 or abs(da)>.60:return slip
        if self.samples and stamp-self.samples[-1][0]>110_000_000:self.samples.clear()
        self.samples.append((stamp,a,b,da,observed.quality,*observed.jaw,observed.roll,observed.span))
        if len(self.samples)<3 or stamp-self.samples[0][0]>180_000_000:return slip
        values=np.asarray(self.samples)
        if (np.any(np.ptp(values[:,1:4],axis=0)>[.17,.12,.35])
                or np.any(np.ptp(values[:,5:],axis=0)>[1.5,1.5,.022,2.5])):return slip
        a,b,da=np.median(values[:,1:4],axis=0)
        base=self.original
        if abs(base.rotation_deg+da)>1.1:return slip
        if now-self.report>400_000_000:
            job.log("entry_grip_observed",stamp=stamp,reference=ref.stamp if ref else base.stamp_ns,
                    span=observed.span,exposed_px=observed.exposed_px,gap=gap,
                    axial_mm=a,lateral_mm=b,rotation_deg=da)
            self.report=now
        self.auxiliary=seat if shot.seat is None else None
        return Slip("shift",float(base.axial_mm+a),float(base.lateral_mm+b),
                    float(min(values[:,4])),float(base.rotation_deg+da),
                    float(gripper["opening"]-lock.opening),stamp,"reobserved_jaws")


def standoff(gap,along,across,turn,tilt):
    """Bound the ordinary pre-contact route, never a permitted insertion."""
    if not np.isfinite([gap,along,across,turn,tilt]).all():return None
    angle=math.degrees(max(abs(turn),abs(tilt)))
    radius=math.hypot(along,across)
    if angle>5. or radius>6.:return 14.
    if angle>2. or radius>2.:return 10.
    if angle>1.1 or radius>.8:return 7.
    return None


def remaining_alignment(previous,current,old_face,new_face,n):
    """One more measured, same-direction correction after a large move."""
    if previous is None or old_face is None:return False
    if not np.isfinite([previous,current,old_face,new_face,n]).all():return False
    if np.linalg.norm(new_face-old_face)>.35:return False
    a=np.linalg.norm(previous)
    b=np.linalg.norm(current)
    return bool(.55<a<4. and .18<b<=.45 and b<a-.12
                and previous@current>.8*a*b and abs(current@n)<.01)

def clear_windows(job,now):
    """Only confirmed free shank + fresh real poses, never a contact guess."""
    from .insertion_guard import retreat_visible
    from .precision import exposed_free_window
    shots=getattr(job,'_entry_views',())
    if (len(shots)!=3 or not outside(job) or not job.grip_ready()
            or not getattr(job,'fixed_grip',None)):return False
    if any(not s.live() or s.cam is not job.d.cam or getattr(s,'contact_occluded',False)
           or getattr(s,'occupied',False) or getattr(s.wrist,'generation',0)!=job.fixed_grip.generation
           or (s.seat is not None and (s.seat.stamp!=s.wrist.ns or s.seat.obstructed
               or s.seat.entering or s.seat.hidden or s.seat.seated))
           or job.exposure_pose(s.wrist.ns) is None for s in shots):
        return False
    if not 0<=now-shots[-1].wrist.ns<150_000_000:return False
    if job.tr.latest is None or job.tr.latest.wrist.ns!=shots[-1].wrist.ns:return False
    if exposed_free_window(shots,job.d.cam,now):return True
    seats=[s.seat for s in shots]
    return bool(all(v is not None and v.source=='marks' and v.separation>.70 and
                    (v.visible_metal_px or 0.)>=24 and (v.sleeve_quality or 0.)>=.7 for v in seats)
                and retreat_visible(seats,now))


def reobserve_angled(controller,job,t,p,r,gap,along,across,turn,tilt,now):
    """Consume a grossly wrong low approach with a single monitored high re-view."""
    from .insertion_guard import _stationary
    if not (2.4<gap<14. and outside(job) and getattr(job,"fixed_grip",None) is not None):
        return False
    need=standoff(gap,along,across,turn,tilt)
    if need!=14.:return False
    # The conventional near pose rotates and translates at once. At this
    # scale an oblique pair can put the reconstructed face below the table.
    job.approach_sample=job.entry_stamp=None
    controller.reset()
    state=job.arm.read()
    command=job.arm.commanded_tip()
    n=axes(t)[:,2]
    safe=bool(clear_windows(job,now) and _stationary(state)
        and min((command-t.xyz)@n,gap)>2.4 and
        min(command[2],p[2])-max(job.cfg['face_z_mm'],t.xyz[2])>2.4
        and np.linalg.norm(command-p)<2.5)
    last=controller.outside_view
    same=last is not None and np.linalg.norm(t.xyz-last[0])<3.
    if not safe or same or now<getattr(controller,'next_view_check',0):
        job.status("复核入口方向","保持夹持，确认金属端外露及参考位置后重新对中",.72)
        return True
    job.check_held(state)
    job.arm.poll()
    if not outside(job) or not clear_windows(job,job.clock.monotonic_ns()):return True
    goal=p.copy()
    goal[2]+=max(6.,18.-gap)
    job.log("entry_reobserve",gap=gap,planar=math.hypot(along,across),yaw=math.degrees(turn),
            tilt=math.degrees(tilt),tip=p,goal=goal,stamp=job._entry_views[-1].wrist.ns)
    controller.next_view_check=now+450_000_000
    if controller._rise_for_plane(job,goal,r):
        controller.outside_view=(t.xyz.copy(),now)
        job.tr.prediction=None
        job.motion_frames.clear()
        job.seats.samples.clear()
        job._entry_views=()
        job.fit.clear()
    return True


def constrained_options(options,t,minimum):
    """Move no deeper than the required stand-off even with a stored lead."""
    if minimum is None or not options:return options
    n=axes(t)[:,2]
    result=[]
    for cost,point,rotation,free in options:
        if free:
            result.append((cost,point,rotation,free))
            continue
        # Reserve clearance both from the measured point and the last
        # command. Never integrate the axial discrepancy into the target.
        h=float((point-t.xyz)@n)
        final=point+n*max(0.,minimum-h)
        result.append((cost,final,rotation,free))
    return result


def check_flight(job,planned,minimum):
    """Revoke an ordinary approach that follows below the free-space margin."""
    from .cartesian import Replan
    if (not job.arm.dispatched or not job.free_observation() or job.occupied
            or job.engaged or job.contact_sent or job.finishing):return
    shot=job.tr.latest
    if not shot or not shot.live() or shot.cam is not job.d.cam:
        raise Replan("接近时缺少同步画面，复测当前位置")
    seat=shot.seat
    if (getattr(shot,"contact_occluded",False) or (seat is not None and
            (seat.obstructed or seat.seated or seat.entering or seat.hidden))):
        raise Replan("接近时金属端或端面被遮挡，保持并复测")
    _,p,_=job.pose()
    gap=float((p-planned.xyz)@axes(planned)[:,2])
    if gap<minimum:
        job.log("entry_margin",gap_mm=gap,floor_mm=minimum,stamp=shot.wrist.ns)
        raise Replan("已到孔外复测高度，按实测端面重新对中")


