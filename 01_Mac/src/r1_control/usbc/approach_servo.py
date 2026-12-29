"""Non-contact servo. Only a checked future suffix can change, never a stroke."""
from collections import deque
from copy import copy
import math,time
import numpy as np
from scipy.interpolate import BSpline
from transfer import OBS
from ..rev123 import DT,geometry_core
from ..rev123_path import peaks,transform
from .geometry_usb import tip_pose
from .alignment import axes
from .cartesian import tool_frame,Replan,Unreachable
from .insertion_guard import StrokeMonitor,Blocked,retreat_visible,_stationary,trim_request
from .path_safety import verify_usb_trace
from .seating import SeatHistory

def lateral(d,n):
    return d-n*(d@n)

def bounded(d,limit):
    return d*min(1.,limit/max(1.e-10,np.linalg.norm(d)))

def residual(actual,command,target,n):
    err=lateral(actual-target,n)
    lead=lateral(command-actual,n)
    # Reduce the stored lateral preload separately from the camera error.
    # The normal component is never increased by an image correction.
    return err,lead,bounded(-.74*err-.54*lead,.32)


def height_request(actual,command,face,n,*,settle_only=False):
    """A command-frame handoff. It cannot cross the rim or grant entry."""
    if (not np.isfinite([actual,command,face,n]).all() or abs(n@n-1.)>1.e-5):
        return None
    gap=float((actual-face)@n)
    height=float((command-face)@n)
    if settle_only:
        if not (3.5<gap<=6. and 2.65<height<=9.):return None
    elif not (6.<gap<=14. and 4.<height<=18.):return None
    pending=command-actual
    side=lateral(pending,n)
    # Do not pour another optical residual into a reference already ahead.
    # Ease the provisional reference back in free space before descending.
    # No mode switch, no abrupt re-entry to a new measured origin.
    if np.linalg.norm(side)>.85 or height<gap-.80:
        excess=side+min(0.,height-gap)*n
        return 'settle',command-bounded(excess,.55)
    if settle_only:return None
    # Keep the current cross-axis command and rotation. With a slow motor,
    # subtract the outstanding travel from the next bounded axial step.
    next_gap=max(4.90,gap-3.0)
    travel=min(3.0,height-next_gap)
    if travel<.10:return None
    return 'descend',command-travel*n


def height_handoff(job,t,p,r,along,across,gap,turn,tilt,now):
    """Separate XY alignment at stand-off from the actual crossing gate."""
    from .cartesian_guidance import controller
    if (not job.single_stroke or not job.cfg.get('_servo_entry') or not job.edge_mode
        or not 3.5<gap<=14. or not job.free_observation() or job.recheck_before_rim
        or job.crossed_rim or job.axial_latched or job.effort is None or job.effort.error
        or not all(abs(a)<=.32 and abs(b)<=.24 for a,b in
                   ((along,across),job.axis_geometric,job.axis_entrance))
        or abs(turn)>math.radians(1.1) or tilt>math.radians(1.1)):
        return False
    settle_only=gap<=6.
    if settle_only and not getattr(job,'fixed_grip',None):return False
    if not job.grip_ready():
        job.status('平面对正','保持当前平面，更新套管与夹指位置',.73)
        return True
    if not proof(job,now) or not _stationary(job.arm.read()):return False
    n=axes(t)[:,2]
    cmd=job.arm.commanded_tip()
    # The normal approach already targets the free 4.9 mm plane. When
    # measured and commanded origin agree, a second servo adds no new data.
    if np.linalg.norm(cmd-p)<=.18:return False
    if settle_only:
        # Keep an already admissible short handoff intact. Only a command
        # that would fail the original lead limits gets a measured unwind.
        if (np.linalg.norm(lateral(cmd-p,n))<2. and abs(float((cmd-p)@n))<2.):
            return False
        from .entry_recovery import clear_windows
        if not clear_windows(job,now):return False
    request=height_request(p,cmd,t.xyz,n,settle_only=settle_only)
    if request is None:return False
    mode,goal=request
    stamp=job.seats.samples[-1].stamp
    old=controller(job).height_receipt
    if old is not None and np.linalg.norm(t.xyz-old[0])<1.:
        if stamp<=old[1]:return True
        if old[2]>=2:
            # No repeated sweep or descent against an unchanged controller.
            # Let the regular recovery branch use a new free-space window.
            return False
    previous=job.arm.watch
    try:
        monitor=StrokeMonitor(job.effort,n,job.cfg,job.clock.monotonic())
        monitor.stationary_bias()
    except Blocked as exc:
        job.status('孔外等待卸力',str(exc),.74)
        return True
    def watch():
        previous()
        monitor.check(job.clock.monotonic())
        shot=job.tr.latest
        if (not shot or not shot.live() or shot.cam is not job.d.cam
            or getattr(shot,'contact_occluded',False) or (shot.seat and
               (shot.seat.entering or shot.seat.seated or shot.seat.obstructed or shot.seat.hidden))):
            raise Replan('孔外高度调整时目标变化，复测当前落点')
        if float((job.pose()[1]-t.xyz)@n)<3.65:
            raise Replan('接近入口，更新相对位置')
    job.status('平面对正','消除旧指令跟随差' if mode=='settle' else '保持当前横向位置，沿轴接近',.74)
    job.log('height_transition',kind=mode,stamp=stamp,tip=p,command=cmd,goal=goal,
            pending_mm=cmd-p,requested_mm=goal-cmd,gap_mm=gap)
    job.approach_sample=job.entry_stamp=None
    controller(job).reset()
    job.arm.watch=watch
    try:
        # Preserve the wrist's command orientation. Reapplying the measured
        # orientation here would turn a nominal height step into a tilt.
        with job.arm.io.arm._lock:
            command_q=np.degrees(job.arm.io.arm._q_cmd.copy())
        _,rc=tip_pose(command_q,job.cfg)
        job.arm.go(goal,rc,.20)
    finally:
        job.arm.watch=previous
    _,landed,_=job.pose()
    final=job.arm.commanded_tip()
    gain=float((p-landed)@n)
    reduced=float(np.linalg.norm(cmd-p)-np.linalg.norm(final-landed))
    stalled=(gain<.10 if mode=='descend' else reduced<.08)
    streak=(old[2]+1 if old is not None and np.linalg.norm(t.xyz-old[0])<1. else 1) if stalled else 0
    controller(job).height_receipt=(t.xyz.copy(),stamp,streak)
    job.log('height_feedback',kind=mode,measured_mm=landed-p,
            pending_mm=final-landed,descent_mm=gain,lead_reduction_mm=reduced)
    job.motion_frames.clear()
    job.seats=SeatHistory()
    return True

def proof(job,now):
    rows=tuple(job.seats.samples)
    return (job.free_observation() and not job.crossed_rim and not job.axial_latched
            and not job.recheck_before_rim and job.partial_baseline is None
            and job.edge_mode and job.grip_ready() and job.effort and not job.effort.error
            and retreat_visible(rows,now) and now-rows[-1].stamp<150_000_000
            and all((s.source=='marks' or (s.source=='housing' and job.port_lock.shell_count>=3)) and not s.entering and not s.seated
                    and s.separation>.70 for s in rows))

def candidate(route,delta_q,join):
    """Shift only basis functions whose entire support is in the future."""
    curve,rate=route.spline
    start=int(np.searchsorted(curve.t,join*rate))
    count=len(curve.c)-3-start
    if count<10:return None
    controls=curve.c.copy()
    u=np.linspace(0.,1.,count)
    controls[start:start+count]+=np.outer(u**3*(10.-15.*u+6.*u**2),delta_q)
    controls[-3:]=controls[-4]
    spline=BSpline(curve.t,controls,7,extrapolate=False,axis=0)
    hull=np.stack([np.max(abs(spline.derivative(i).c),axis=0)*rate**i for i in (1,2,3)])
    if not np.isfinite(hull).all() or np.any(hull>route.limits+1.e-8):return None
    x=np.linspace(0.,curve.t[-1],len(route.samples))
    packet=np.stack((spline(x),spline(x,1)*rate,spline(x,2)*rate**2),axis=1)
    peak=np.maximum(hull,peaks(packet[:,0],packet[:,1],packet[:,2]))
    if np.any(peak>route.limits+1.e-8):return None
    packet.setflags(write=False)
    new=copy(route)
    new.samples=new._spline_samples=packet
    new.spline=[spline,rate];new.peaks=peak;new.goal=packet[-1,0].copy()
    return new

class Hover:
    def __init__(self,job,face,normal,goal,*,adjust=True):
        self.job=job;self.face=face.copy();self.n=normal.copy();self.initial=goal.copy()
        self.tool=tool_frame(job.cfg)
        self.last=0;self.updated=0;self.history=deque(maxlen=3)
        self.engine=geometry_core()
        self.adjust=adjust

    def validate(self,route):
        if (not route.spline or route.axis is not None or route.kind!='MoveL'
            or route.departing):raise Replan('孔前轨迹类型变化')
        for path in route.validation_paths():
            verify_usb_trace(path,'孔外闭环')
            pts=self.engine.batch_fk(np.radians(path),OBS,self.tool)[:,:3]*1000.+[0.,0.,26.]
            gap=(pts-self.face)@self.n
            radial=pts-self.face-gap[:,None]*self.n
            if (not np.isfinite(pts).all() or min(gap)<2.55 or max(gap)>7.
                or np.max(np.linalg.norm(radial,axis=1))>1.55):
                raise Replan('孔前净空发生变化')
        path=route.samples[:,0]
        pts=self.engine.batch_fk(path,OBS,self.tool)[:,:3]*1000.+[0.,0.,26.]
        if np.max(np.linalg.norm(np.diff(pts,axis=0),axis=1))>4.5*DT+1e-6:
            raise Replan('孔前速度需重新规划')
        return pts[-1]

    def update(self,route):
        job=self.job
        if not self.adjust or route.done or route.duration-route.elapsed<.29:return None
        view=job.crossing_view
        now=time.monotonic_ns()
        if not view or view[0]<=self.last or not proof(job,now):return None
        stamp,t=view
        if stamp!=job.seats.samples[-1].stamp or not 0<=now-stamp<125_000_000:return None
        self.last=stamp
        q=job.exposure_pose(stamp)
        if q is None:return None
        p,_=tip_pose(q,job.cfg)
        if ((p-t.xyz)@self.n<2.55 or axes(t)[:,2]@self.n<.9995
            or abs((t.xyz-self.face)@self.n)>.45
            or np.linalg.norm(lateral(t.xyz-self.face,self.n))>.85):return None
        if self.history and stamp-self.history[-1][0]>100_000_000:self.history.clear()
        self.history.append((stamp,lateral(p-t.xyz,self.n)))
        if len(self.history)<3 or stamp-self.updated<90_000_000:return None
        offsets=np.array([e for _,e in self.history])
        if np.linalg.norm(np.ptp(offsets,axis=0))>.28:return None
        error=np.median(offsets,axis=0)
        if not .11<np.linalg.norm(error)<.8:return None
        # Never integrate a stale error. Account for correction still pending.
        current=job.arm.commanded_tip()
        if (current-t.xyz)@self.n<2.55:return None
        end,r=tip_pose(np.degrees(route.goal),job.cfg)
        correction=bounded(-.5*error-lateral(end-current,self.n),.13)
        if (np.linalg.norm(correction)<.045 or correction@error>=0
            or np.linalg.norm(end+correction-self.initial)>.25):return None
        join=route.elapsed+.06
        goal=transform((end+correction-[0,0,26.])*.001,r)
        try:
            nodes=self.engine.line(route.goal,OBS,self.tool,goal,math.radians(2.65),
                                   float(route.limits[0].max()),.004,.50,.16)
            if len(nodes)<2:return None
            new=candidate(route,nodes[-1]-route.goal,join)
            if new is None:return None
            point=self.validate(new)
            if np.linalg.norm(point-end-correction)>.02 or abs((point-end)@self.n)>.01:return None
        except (ValueError,RuntimeError,Replan):return None
        arm=job.arm.io.arm
        job.arm.poll()
        if not proof(job,time.monotonic_ns()) or job.seats.samples[-1].stamp!=stamp:return None
        with arm._lock:
            if (arm._cartesian_trajectory is not route or route.done or route.elapsed>=join
                or arm._stop_unconfirmed or arm._stale_channels or arm._stream_blocked
                or time.monotonic_ns()-stamp>=150_000_000):return None
            fk=arm.kin.fk(new.goal)
            route.samples=route._spline_samples=new.samples
            route.spline=new.spline;route.peaks=new.peaks;route.goal=new.goal
            arm._cart_pos=fk.position.copy();arm._cart_rot=fk.rotation.copy()
        self.updated=stamp
        job.log('hover_update',stamp=stamp,innovation=error,step=correction,join=join)
        return point

def before_entry(job,p,r,t,gap):
    """Return True if this observation was consumed, never grant entry."""
    if not job.cfg.get('_servo_entry') or not 2.4<gap<=6.:return False
    n=axes(t)[:,2];cmd=job.arm.commanded_tip()
    err,lead,step=residual(p,cmd,t.xyz,n)
    bias=float(np.linalg.norm(lead));radial=float(np.linalg.norm(err))
    descend=gap>3.55
    if not descend and bias<=.18 and radial<=.18:return False
    job.approach_sample=job.entry_stamp=None
    now=time.monotonic_ns()
    if not proof(job,now) or not _stationary(job.arm.read()):
        job.status('复核孔外净空','核对连续标记、夹持和实测关节',.76)
        return True
    height=float((cmd-t.xyz)@n)
    normal_task=getattr(job,'single_stroke',False)
    last=getattr(job,'_hover_state',None)
    same=last is not None and np.linalg.norm(last[0]-t.xyz)<1.
    cost=max(bias,radial)
    stagnant=last[2]+1 if same and cost>last[1]-.035 else 0
    if (min(height,gap)<2.65 or max(height,gap)>6.8 or bias>.9
        or (not normal_task and (stagnant>=2 or (not descend and np.linalg.norm(step)<.04)))):
        job._hover_state=None
        job.recenter_once=True;job.contact_start=(p.copy(),n)
        from .tasks import retry_after_contact
        retry_after_contact(job,'孔前跟随偏差未消除',precontact=True)
        return True
    # A lateral update never seeks a deeper goal. Only the preflight can
    # schedule a descent, and it stops in the known free observation band.
    dz=min(0.,3.05-height) if descend and bias<=.35 and radial<.3 else 0.
    goal=cmd+step+dz*n
    planar=lateral(goal-p,n)
    amount=float(np.linalg.norm(planar))
    probe=False
    stamp=job.seats.samples[-1].stamp
    if normal_task and abs(dz)<.01 and .08<amount<.70:
        direction=planar/amount
        old=getattr(job,'hover_receipt',None)
        requested,probe=trim_request(old,p,t.xyz,direction,amount,now,stamp,
                                     sent=getattr(job,'hover_reference_followed',True))
        if requested is None:
            job.status('更新孔前相对位置','上一条横向指令位移不足，保留高度并更新位置',.76)
            return True
        if probe:
            direction=lateral(old[4],n)
            direction/=np.linalg.norm(direction)
            extra=min(.14,requested-amount)
            goal=cmd+direction*extra
            job.log('hover_probe',stamp=stamp,previous_travel_mm=old[5],increment_mm=extra,direction=direction)
    if np.linalg.norm(goal-cmd)<.04:
        job.status('复核孔前参考','等待跟随误差稳定',.76)
        return True
    servo=Hover(job,t.xyz,n,goal,adjust=not probe)
    previous=job.arm.watch
    try:
        monitor=StrokeMonitor(job.effort,n,job.cfg,time.monotonic())
        monitor.stationary_bias()
    except Blocked as exc:
        job.status('孔外待卸力',str(exc),.76)
        return True
    def watch():
        previous()
        monitor.check(time.monotonic())
        s=job.tr.latest
        if (not s or not s.live() or s.cam is not job.d.cam or s.wrist.age>=.2
            or getattr(s,'contact_occluded',False) or (s.seat and
                (s.seat.entering or s.seat.seated or s.seat.obstructed or s.seat.hidden))):
            raise Replan('孔前视野变化，重新确认')
    job.status('孔外闭环校准',f'横向误差 {radial:.2f} mm · 指令偏差 {bias:.2f} mm',.77)
    job.log('hover_start',lead=lead,error=err,goal=goal,gap=gap)
    job.arm.watch=watch;job.arm.hover=servo
    try:
        try:job.arm.go(goal,r,.20)
        except Replan as exc:
            if not normal_task or not getattr(exc,'dispatched',False):raise
        job._hover_state=(t.xyz.copy(),cost,stagnant)
        sent=lateral(goal-p,n)
        if normal_task and abs(dz)<.01 and np.linalg.norm(sent)>.08:
            direction=sent/np.linalg.norm(sent)
            _,position,_=job.pose()
            actual=lateral(position-p,n)
            advance=float(actual@direction)
            reference=float((job.arm.commanded_tip()-cmd)@direction)
            job.hover_reference_followed=reference>=.045
            job.hover_receipt=(p.copy(),t.xyz.copy(),stamp,time.monotonic_ns(),direction,advance,probe)
            job.log('hover_receipt',requested_mm=float(np.linalg.norm(sent)),encoder_along_mm=advance,
                    reference_along_mm=reference,
                    relative_before_mm=lateral(p-t.xyz,n),relative_after_mm=lateral(position-t.xyz,n),probe=probe)
    except Blocked:
        job.contact_start=(p.copy(),n)
        raise
    finally:
        job.arm.watch=previous;job.arm.hover=None
        job.seats=SeatHistory();job.motion_frames.clear()
    return True
