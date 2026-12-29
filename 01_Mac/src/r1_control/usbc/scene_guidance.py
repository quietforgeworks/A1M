"""Use global measurements or a short forecast for observation only. No entry commands."""
from dataclasses import dataclass,replace
import math
import time
import numpy as np
from scipy.spatial.transform import Rotation
import wrist
from .geometry_usb import orientation,delta,top,tool_offset
from .search import nearby_views

@dataclass(frozen=True)
class SceneHint:
    pixel:np.ndarray
    world:np.ndarray
    measured:bool
    age:float
    aim_time:float
    angle:float|None
    stamp:int
    source:str
    uncertainty:float
    heading_confirmed:bool=False

def coarse_world(pixel,cfg):
    # Local registration from the 26 Dec paired wrist/global recording.
    # The mechanical and wrist calibration files remain untouched.
    from .scene_registration import offset
    return top(np.asarray(pixel,float)-offset(cfg),cfg)

def scene_hint(shot,cfg,now_ns,*,occupied=False):
    scene=getattr(shot,'scene',None)
    hint=getattr(shot,'forecast',None)
    if (scene is None or not 0<=scene.age<.30 or not 0<=now_ns-scene.ns<300_000_000
        or hint is None or hint.stamp_ns!=scene.ns):return None
    age=(now_ns-hint.measured_ns)/1e9
    if (not np.isfinite([hint.uncertainty_px,hint.confidence,age]).all() or
            not 0<=age<1.25 or hint.uncertainty_px>20. or hint.confidence<.29):return None
    if not hint.observed and age>(1.20 if hint.source=='housing' else .68):return None
    if hint.observed and shot.point is None:return None
    # Estimate at the camera-to-planner latency plus a bounded look-ahead.
    # Long motion does not authorise extrapolating to an unseen position.
    advance=min(.38,max(.08,(now_ns-hint.stamp_ns)*1e-9+.18))
    pixel=hint.predict_ahead(advance)
    if pixel is None or not np.isfinite(pixel).all():return None
    xy=coarse_world(pixel,cfg)
    if not np.isfinite(xy).all() or np.linalg.norm(xy[:2])>660.:return None
    theta=None
    if (hint.observed and not occupied and hint.axis_px is not None
            and hint.axis_confidence>=.60 and np.isfinite(hint.axis_px).all()):
        vec=coarse_world(pixel+5.*hint.axis_px,cfg)-coarse_world(pixel-5.*hint.axis_px,cfg)
        if np.linalg.norm(vec[:2])>1.:theta=math.atan2(vec[1],vec[0])
    return SceneHint(np.asarray(pixel,float),xy,bool(hint.observed),age,advance,theta,
                     int(hint.measured_ns),hint.source,float(hint.uncertainty_px))

def aim_wrist(anchor,R,cfg,height,offset=(0.,.155)):
    """Project the centre of the socket into the visible part below the fingers."""
    origin=R@(wrist.A[:3,3]-tool_offset(cfg))
    ray=R@wrist.A[:3,:3]@np.r_[offset,1.]
    if ray[2]>=-.30:return None
    depth=(-height-origin[2])/ray[2]
    if not 50.<depth<355.:return None
    point=anchor-origin-depth*ray
    if np.linalg.norm(point[:2]-anchor[:2])>70:return None
    return point

def guided_views(hint,cfg,p,r,index):
    theta=math.atan2(r[1,2],r[0,2])
    delta_yaw=0. if hint.angle is None else float(np.clip(delta(hint.angle,theta),-.65,.65))
    scan=index%5
    desired=theta+delta_yaw
    offset=(0.,.155) if not index else [(.0,.155),(.12,.105),(-.12,.105),(0.,.28),(0.,.03)][scan]
    items=[]
    # Predictions change only the high camera viewpoint. Even with a direct
    # global measurement, no one descends to the rim from this list.
    for i,(yaw,h) in enumerate(((desired,49.),(theta,49.),(desired,62.),
                  (theta+.30,55.),(theta-.30,55.),(np.pi,51.),(0.,51.))):
        if i==1 and abs(delta_yaw)<.01:continue
        R=orientation(yaw)
        pt=aim_wrist(hint.world,R,cfg,h,offset)
        if pt is None or np.linalg.norm(pt-p)<3.:continue
        score=3.2*i+.043*np.linalg.norm(pt-p)+7.*Rotation.from_matrix(R@r.T).magnitude()
        items.append((score,pt,R,True))
    # A modest lateral move is preferable to a large elbow inversion.
    if -r[2,0]>.91:
        near=aim_wrist(hint.world,r,cfg,48.,offset)
        if near is not None and np.linalg.norm(near-p)>3.:
            items.append((1.+.04*np.linalg.norm(near-p),near,r,True))
    for cost,pt,R,free in nearby_views(hint.world,index,cfg,p,r):
        if pt[2]-hint.world[2]>=40. and np.linalg.norm(pt-p)>4.:
            items.append((cost+16.,pt,R,free))
    if hint.heading_confirmed and hint.angle is not None and hint.measured:
        # The cheapest angular route can be the very same view that failed
        # to expose the near chord. Give the two physically equivalent USB-C
        # headings priority only during a high, positively observed reframe.
        axis=theta+float(delta(hint.angle,theta))
        directed=[]
        for h in (49.,62.):
            for sign in (0.,math.pi):
                R=orientation(axis+sign)
                pt=aim_wrist(hint.world,R,cfg,h,offset)
                if pt is None:continue
                change=Rotation.from_matrix(R@r.T).magnitude()
                if np.linalg.norm(pt-p)<3. and change<.08:continue
                directed.append((.04*np.linalg.norm(pt-p)+3.*change+.16*(h-49.),pt,R,True))
        if directed:
            items=directed+[(cost+24.,pt,R,free) for cost,pt,R,free in items]
    return sorted(items,key=lambda x:x[0])

def coverage_view(job,shot,hint,previous,p,now_ns,*,unresolved=False):
    """Expand only after local views failed on the SAME real scene point.

    A near-field intercept correction is local to the original work surface.
    Under a changed translation or crop it can miss an otherwise observable
    object repeatedly. Bracket the uncorrected projection at observation
    height. Never change calibration, target, entry pose or contact state.
    """
    if (job.search<2 or previous is None or not hint.measured or hint.uncertainty>4.
        or (getattr(shot,'face',None) is not None and
            not (unresolved and getattr(shot.face,'recenter_only',False)))
        or getattr(shot,'contact_occluded',False)
        or getattr(job,'target',None) is not None or not getattr(job,'observing',False) or not 0<=hint.age<.21
        or np.linalg.norm(previous-hint.pixel)>3. or p[2]-hint.world[2]<37.
        or getattr(job,'air_break_kind',None) or getattr(job,'recheck_before_rim',False)
        or not 0<=now_ns-hint.stamp<210_000_000):return hint,job.search
    raw=top(hint.pixel,job.cfg)
    separation=np.linalg.norm(raw[:2]-hint.world[:2])
    if (not np.isfinite(raw).all() or not 12.<separation<110. or
        np.linalg.norm(raw[:2])>600.):return hint,job.search
    # Sweep from high-confidence registered view to the original optical
    # bearing, then fill the gap between. No repeat from a frozen frame.
    if getattr(job,'_coverage_stamp',0)>=hint.stamp:return hint,job.search
    job._coverage_stamp=hint.stamp
    phase=(job.search-2)%8
    weight,index=((1.,0),(1.,1),(.5,0),(.5,2),(0.,3),(0.,4),(1.,3),(1.,4))[phase]
    world=hint.world+(raw-hint.world)*weight
    job.log('coverage_view',pixel=hint.pixel,registered=hint.world,physical=raw,
            observed=world,index=job.search)
    old=getattr(job,'_previous_scene_angle',None)
    heading=bool(old and hint.angle is not None and not job.occupied and
         0<hint.stamp-old[0]<4_000_000_000 and abs(delta(old[1],hint.angle))<.12
         and getattr(shot.forecast,'axis_confidence',0.)>=.65)
    return replace(hint,world=world,heading_confirmed=heading),index

def guide(job,shot,p,r,now_ns,*,unresolved=False):
    """Return True if this exposure was consumed by the high observation state."""
    if (job.engaged or job.contact_sent or job.hold_for_contact or job.finishing or
            job.contact_start is not None or job.baseline is not None):return False
    from .camera_priority import wrist_owns
    if wrist_owns(job,shot) and not unresolved:return False
    hint=scene_hint(shot,job.cfg,now_ns,occupied=job.occupied)
    if hint is None:return False
    if unresolved:
        # Called only after the wrist solver and its recentering options
        # failed on this frame. Never descend on global coordinates.
        from .scene_transfer import Transfer
        if (not hint.measured or job.occupied or not job.grip_ready()
            or not job.free_observation() or getattr(shot,'contact_occluded',False)
            or getattr(job,'crossed_rim',False) or not shot.live()
            or min(p[2],job.arm.commanded_tip()[2])<hint.world[2]+33.
            or shot.cam is not job.d.cam or job.target is not None):return False
        history=getattr(job,'_global_fallback',None)
        if history is None or history.cam is not shot.cam:
            history=job._global_fallback=Transfer(shot.cam)
        measured=history.sample([shot],now_ns)
        if measured is None:return False
        # Avoid steering toward an extrapolation when the fallback has
        # just established three consistent measurements at rest.
        world=coarse_world(measured,job.cfg)
        if not np.isfinite(world).all() or np.linalg.norm(world[:2])>660.:return False
        hint=replace(hint,pixel=measured,world=world,aim_time=0.)
        history.reset_window(now_ns)
        job.log('wrist_unresolved',global_pixel=hint.pixel,stamp=hint.stamp)
    if not hint.measured and hint.source=='last':return False
    if not hint.measured and getattr(job,'used_prediction',None)==hint.stamp:
        # A recent, currently observed rigid shell can move while the centre
        # remains hidden. Only accept a fresh, independently displaced hull
        # at viewing height. Don't reuse a single predicted position.
        track=getattr(shot,'forecast',None)
        last=getattr(job,'guide_location',None)
        if (p[2]>=hint.world[2]+36. and hint.source=='housing' and last is not None
            and getattr(track,'housing_ns',None)==track.stamp_ns
            and getattr(track,'housing_score',0.)>=.75 and hint.uncertainty<=6.
            and 10.<np.linalg.norm(last-hint.pixel)<60.):
            pair=getattr(job,'_next_hull',None)
            job._next_hull=(track.stamp_ns,hint.pixel.copy())
            if (pair and 0<track.stamp_ns-pair[0]<155_000_000
                and np.linalg.norm(pair[1]-hint.pixel)<4.):
                job.used_prediction=None
                job._next_hull=None
    if not hint.measured and getattr(job,'used_prediction',None)==hint.stamp:
        # Do not run repeated searches on the same invisible object.
        job.status("追踪遮挡目标","保留最后方向，等待腕部实测或新的全局证据",.20)
        return True
    if p[2]<hint.world[2]+30.:
        if (job.occupied or (getattr(shot,'held',None) is not None and job.grip_ready())):
            # A prediction never commands withdrawal from a possible engagement.
            if not hint.measured and not job.pending_view:
                job.status("保留遮挡位置","低位不跟随推算，等待腕部新观测",.21)
                return True
            if not job.occupied and (shot.seat is not None and
                        (shot.seat.hidden or shot.seat.entering or shot.seat.obstructed)):
                job.status("核对线头","低位线头可能已接触，等待套管和端面可见",.25)
                return True
            job.pending_view=False
            job.reacquire(p,r)
            return True
        job.status("重新取景","等待确认线头仍外露，再调整观察位置",.23)
        return True
    if hint.measured and hint.stamp<=getattr(job,'_last_global_view',0):
        job.status('全局定位','等待下一次独立曝光',.20)
        return True
    previous=getattr(job,'guide_location',None)
    if previous is None or np.linalg.norm(previous-hint.pixel)>8.:
        job.search=0
    job.guide_location=hint.pixel.copy()
    job.anchor=np.array(shot.point if hint.measured else hint.pixel,float)
    job.anchor_stamp=hint.stamp
    job.shift=job.global_hits=0
    if not hint.measured:job.used_prediction=hint.stamp
    job.pending_view=False
    job.status('全局跟随' if hint.measured else '遮挡预测 · 腕部找孔',
               '移至高位观察，腕部看到端面后重新定位',.25)
    observation,index=coverage_view(job,shot,hint,previous,p,now_ns,unresolved=unresolved)
    job._previous_scene_angle=(hint.stamp,hint.angle) if hint.angle is not None and hint.measured else None
    candidates=guided_views(observation,job.cfg,p,r,index)
    job.log('guided_view',measured=hint.measured,origin=hint.source,
        pixel=hint.pixel,estimated_world=hint.world,age_ms=hint.age*1.e3,
        uncertainty_px=hint.uncertainty,heading=hint.angle,lookahead_ms=hint.aim_time*1.e3)
    if not candidates:return False
    job.scanning=True;job.found=job.scan_hint=None
    job.arm.observation_only=True
    try:
        if hint.measured:job._last_global_view=hint.stamp
        job.search+=1
        job.arm.go(None,None,1.45,options=candidates)
        job.observing=True
    except BaseException:
        job.scan_hint=None
        raise
    finally:
        job.arm.observation_only=False
        job.scanning=False
        seen=job.scan_hint
        job.scan_hint=None
        if seen is not None and 0<=time.monotonic_ns()-seen[0]<350_000_000:
            job.tr.prediction=seen[1].predict(job.pose()[0],seen[2])
    return True
