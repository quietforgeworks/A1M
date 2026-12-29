"""Near-field approach decisions. Lengths in mm, angles in degrees."""
import numpy as np

def axis_window(shots,poses,target,cfg,cam,tip,now_ns):
    """Match visible two-mark observations to actual, settled exposure poses.

    Only use the current suffix. An older valid frame cannot substitute for a
    missing current pair, and a moving camera cannot bias a stationary error.
    """
    from .geometry_usb import tip_pose
    from .axis_vision import measure_axes,combine_axes
    if len(shots)!=len(poses) or len(shots)<2:return None
    rows=[]
    for shot,q in zip(reversed(shots),reversed(poses)):
        face=shot.face
        if (q is None or shot.cam is not cam or not face or face.edge is None
            or getattr(face,'recenter_only',False) or getattr(face,'measured_marks',0)<2
            or shot.seat is None or shot.seat.stamp!=shot.wrist.ns
            or shot.seat.hidden or shot.seat.entering or shot.seat.obstructed
            or not 0<=now_ns-shot.wrist.ns<350_000_000
            or not np.linalg.norm(tip_pose(q,cfg)[0]-tip)<=.20):break
        rows.append(measure_axes(shot,q,target,cfg,now_ns))
    if len(rows)<2:return None
    return combine_axes(rows[::-1],now_ns)

def fuse_planar_axis(geometric,legacy,observation,limit):
    """Use one image estimate per axis, never two weights for the same pixel.

    The optical residual is local to the observed face. Limit its innovation
    and preserve a genuine out-of-band error for the next measured correction.
    """
    if abs(geometric)>limit and (abs(legacy)<=limit or geometric*legacy<0.):legacy=geometric
    if observation is None or observation.error_mm is None or observation.sigma_mm is None:return legacy
    value,confidence,sigma=observation.error_mm,observation.confidence,observation.sigma_mm
    if (not np.isfinite([geometric,value,confidence,sigma]).all()
        or not .65<=confidence<=1. or not 0.<sigma<=.45):return legacy
    if (abs(value-geometric)>min(1.1,.55+.25*abs(geometric))
            or (geometric*value<0 and max(abs(geometric),abs(value))>limit)):
        return geometric
    # Use less of an uncertain visual estimate than an accurate one. Bound
    # even the most confident update to a fraction of the current residual.
    weight=confidence*min(.55,.20**2/(.20**2+sigma**2))
    change=min(.25,max(.04,.40*abs(geometric)))
    fused=float(geometric+np.clip(weight*(value-geometric),-change,change))
    if abs(geometric)>limit and abs(fused)<=limit:return geometric
    return fused

def locked_planar_goal(point,tip,command,basis,lock,minor_error=0.):
    """Keep the held axis in the command frame, with no extra descent.

    Also applies when the small-step solver falls back to a Cartesian line.
    """
    keep=basis[:,0 if lock=='along' else 1]
    normal=basis[:,2]
    # A strict lock requests zero. A soft priority explicitly requests a
    # small secondary correction, expressed as an error, not a displacement.
    lateral=float((command-point)@keep)-float(minor_error)
    height=max(0.,float((tip-point)@normal),float((command-point)@normal))
    return point+lateral*keep+height*normal

def observed_along(along,gap,turn,tilt,samples,now):
    """Near-field residual from the fixed 1080p sleeve and marker geometry.
    Interpolate only near the observed hand-guided entrance range. Keep the
    measured port unchanged for tracking, depth and force projection.
    """
    if not (1.<gap<=5. and abs(turn)<.035 and tilt<.035
            and stable_axis(samples,now)):return along
    span=float(np.median([s.span for s in samples]))
    if not 160.<=span<=168. or any(s.shadow<.11 for s in samples):return along
    ratio=float(np.median([s.separation for s in samples]))
    expected=.72+.018*(165.-span)
    image_error=(ratio-expected)*16.
    if abs(image_error-along)>1.1:return along
    # A visual cue cannot reverse the sign or cancel a large geometric miss.
    if abs(along)>.55 and along*image_error<=0:return along
    return float(along+np.clip(.35*(image_error-along),-.25,.25))

def observed_across(across,gap,turn,tilt,samples,width,now):
    """Fuse a near-threshold geometric residual with the measured sleeve.
    Both coordinates run along the measured left-to-right mark pair.
    """
    if not (2.<gap<=5. and abs(turn)<.019 and tilt<.018 and
            abs(across)<=.36 and stable_axis(samples,now)):return across
    sides=np.asarray([s.side*width for s in samples])
    side=float(np.median(sides))
    if (np.ptp(sides)>.22 or abs(side)>.21 or abs(side-across)>.50
            or any(s.shadow<.11 for s in samples)):return across
    return .6*across+.4*side

def corridor(along,across,gap,yaw,tilt):
    return (3.5<gap<=6 and abs(along)<=.35 and abs(across)<=.26
            and abs(yaw)<=1.1 and tilt<=1.1)

def exposed_free_window(shots,cam,now_ns):
    """Three real views of the complete protruding metal AND sleeve.

    A high-confidence brace without a true lip, or a short dark seam, cannot
    authorise lifting away after the socket disappears.
    """
    if len(shots)!=3:return False
    times=np.asarray([s.wrist.ns for s in shots])
    if (np.any(np.diff(times)<=0) or times[-1]-times[0]>230_000_000
        or not 0<=now_ns-times[-1]<150_000_000):return False
    points=[]
    for shot in shots:
        h=shot.held;s=getattr(shot,'sleeve',None)
        if (shot.cam is not cam or h is None or s is None or not s.shoulder_observed
            or getattr(s,'bright_transition',False) or not s.confidence>=.70
            or not getattr(h,'confidence',0.)>=.70
            or (shot.seat is not None and (shot.seat.hidden or shot.seat.entering or
                                           shot.seat.seated or shot.seat.obstructed))):return False
        lip=np.asarray(h[1],float);d=lip-np.asarray(s.shoulder,float)
        if (not np.isfinite(d).all() or not 21.<d[1]<48. or abs(d[0])>6.):return False
        points.append(lip)
    return bool(np.max(np.ptp(points,axis=0))<=2.)

def consistent_pair(edges):
    """Never discard the newest edge in favour of a stale pair."""
    a=np.asarray(edges,float)
    if a.shape not in ((2,2,2),(3,2,2)) or not np.isfinite(a).all():return None
    if np.max(np.ptp(a,axis=0))>7:
        if len(a)!=3 or np.max(np.abs(a[-1]-a[-2]))>2:return None
        a=a[-2:]
    if len(a)==3 and np.max(np.ptp(a,axis=0))<=1.25:
        return a.mean(axis=0)
    return np.median(a,axis=0)

def approach_locked(old,t,now):
    if old is None:return False
    stamp,xyz,theta=old
    return (0<now-stamp<1.5 and np.linalg.norm(t.xyz[:2]-xyz[:2])<.6
            and abs(t.xyz[2]-xyz[2])<.8 and abs(np.sin(t.angle-theta))<.02)

def stable_axis(samples,now_ns):
    """Qualify fresh observed geometry only. No extrapolated or obstructed frames."""
    if len(samples)!=3:return False
    times=np.array([s.stamp for s in samples])
    return bool(np.all(np.diff(times)>0) and 0<=now_ns-times[-1]<250_000_000
        and times[-1]-times[0]<=350_000_000
        and all(not s.obstructed and not s.hidden and abs(s.side)<.048
                and .64<s.separation<.98 for s in samples)
        and np.ptp([s.separation for s in samples])<.035
        and np.ptp([s.span for s in samples])<2.5
        and np.ptp([s.side for s in samples])<.022)

def paired_motion(old_point, new_point, old_angle, new_angle):
    return (np.linalg.norm(old_point-new_point)<.8 and abs(np.sin(new_angle-old_angle))<.025)

def damp_reversal(last,error):
    """Scale only in-plane corrections that have crossed the target."""
    if last is None or np.linalg.norm(last)<.25:return 1.
    return .55 if error@last<-.35*np.linalg.norm(error)*np.linalg.norm(last) else 1.

def planar_increment(lead,error,previous):
    """Return offset relative to a measured target, in the face plane."""
    gain=damp_reversal(previous,error)
    distance=np.linalg.norm(error)
    gain*=min(.75 if distance<2. else .90,2.5/max(distance,1e-6))
    candidate=lead+gain*error
    bound=max(4.,np.linalg.norm(lead))
    if np.linalg.norm(candidate)>bound:candidate*=bound/np.linalg.norm(candidate)
    return candidate-error

class ApproachProgress:
    """Distinguish repeatable stiction from a moving target before contact."""
    def __init__(self):
        self.clear()

    def clear(self):
        self.last=None
        self.repeats=0
        self.reset_at=None

    def observe(self,p,face,goal,gap,lateral,samples,*,angle=0.):
        # The short-edge gate is 0.24 mm. A residual just outside this
        # gate can stall indefinitely even if its total norm is below .32.
        if (not 2.0<gap<16.0 or (lateral<=.24 and angle<=1.1) or len(samples)!=3 or
            not all(not s.obstructed and not s.hidden and (s.separation>.65 or (gap>=4. and abs(s.side)>.15 and s.separation>.61)) and s.shadow>.10 for s in samples)):
            self.last=None;self.repeats=0
            return False
        if self.reset_at is not None and np.linalg.norm(face-self.reset_at)>4:
            self.clear()
        current=np.array([p,face,goal],float)
        matched=(self.last is not None and
                 np.linalg.norm(current[0]-self.last[0])<.45 and
                 np.linalg.norm(current[1]-self.last[1])<.55 and
                 self.last_lateral-lateral<.12 and self.last_angle-angle<.15
                 and self.last_gap-gap<.20)
        self.repeats=self.repeats+1 if matched else 0
        self.last=current
        self.last_lateral=lateral;self.last_angle=angle;self.last_gap=gap
        if self.repeats<3:return False
        self.repeats=0;self.last=None
        if self.reset_at is not None:
            return None
        self.reset_at=face.copy()
        return True
