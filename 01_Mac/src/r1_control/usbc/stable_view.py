"""Single owner for a high, non-contact view of a confirmed charger."""
from collections import deque
import time
import numpy as np
from .scene_transfer import _point
from .scene_guidance import coarse_world,SceneHint,guided_views


class ViewHistory:
    def __init__(self):
        self.rows=deque(maxlen=5)
    def allowed(self,q,end,point,face):
        if face is None or not self.rows:return True
        old,previous,goal,prior=self.rows[-1]
        if np.linalg.norm(face[:2]-old[:2])>18.:return True
        direction=end-q
        if np.max(abs(direction))<5.:return True
        reverse=float((goal-previous)@direction)<-.65*np.linalg.norm(goal-previous)*np.linalg.norm(direction)
        # Do not reverse a just-completed sweep to get another oblique
        # picture of the same face. A closer on-axis approach is useful.
        if (reverse and np.linalg.norm(q-previous)>5.
            and np.linalg.norm(point-face)>=np.linalg.norm(prior-face)-6.):
            return False
        for observed,start,finish,place in self.rows:
            if (np.linalg.norm(face[:2]-observed[:2])<13.
                and np.linalg.norm(place-point)<10. and np.max(abs(end-finish))<9.):return False
        return True
    def record(self,q,end,point,face):
        if face is None:return
        self.rows.append(tuple(np.asarray(v,float).copy() for v in (face,q,end,point)))

def confirmed(job,s):
    now=time.monotonic_ns()
    key=(id(s.cam),getattr(s.scene,'generation',0))
    if getattr(job,'_scene_key',None)!=key:
        job._scene_key=key;job._direct_scene=deque(maxlen=3)
        job._view_pixel=None
    history=job._direct_scene
    point=_point(s,now)
    if point is None:return None
    stamp=s.scene.ns
    if history and stamp>history[-1][0] and (stamp-history[-1][0]>180_000_000
            or np.linalg.norm(point-history[-1][1])>4.):history.clear()
    if not history or stamp>history[-1][0]:history.append((stamp,point))
    if (len(history)!=3 or stamp!=history[-1][0] or not 40_000_000<=stamp-history[0][0]<=300_000_000):return None
    points=np.array([x[1] for x in history])
    if np.linalg.norm(np.ptp(points,axis=0))>5.:return None
    return np.median(points,axis=0)

def high_view(job,s,p,r):
    retry=getattr(job,"_redirect_view",False)
    if (not job.cfg.get('_servo_entry') or not job.free_observation() or job.target is not None
        or getattr(job.arm,"departing",None) or getattr(job.arm,"wrist_anchor",None) is not None or not job.grip_ready()
        or s.cam is not job.d.cam or not s.live() or getattr(s,"contact_occluded",False) or not s.scene
        or job.recheck_before_rim or job.partial_baseline is not None or job.crossed_rim
        or s.seat and (s.seat.hidden or s.seat.entering or s.seat.seated or s.seat.obstructed)
        or min(p[2],job.arm.commanded_tip()[2])<job.cfg['face_z_mm']+(34. if retry else 42.)):return False
    from .removal import loaded
    if not loaded(job.arm.read()['gripper']):return False
    point=confirmed(job,s)
    if point is None:
        return bool(s.point is not None and s.face is None and _point(s,time.monotonic_ns()) is not None)
    world=coarse_world(point,job.cfg)
    if not np.isfinite(world).all() or np.linalg.norm(world[:2])>600:return False
    previous=job._view_pixel
    changed=previous is not None and np.linalg.norm(point-previous)>12.
    if not changed and previous is not None and np.linalg.norm(point-previous)<8.:return False
    if not retry and not changed and s.face and not getattr(s.face,'recenter_only',False) and (p[2]<world[2]+80. or
            np.linalg.norm(p[:2]-world[:2])<48.):return False
    hint=SceneHint(point,world,True,s.scene.age,0.,None,s.scene.ns,s.forecast.source,s.forecast.uncertainty_px)
    index=1+(job.view_misses-2)%4 if retry else 0
    options=guided_views(hint,job.cfg,p,r,index)
    if not options:return False
    job.arm.view_face=world.copy()
    job.guide_location=job._view_pixel=job.anchor=point.copy()
    job.anchor_stamp=s.scene.ns;job.global_hits=0
    job.status('全局引导取景','靠近充电器，使用腕部可见轮廓对位',.24)
    job.log('confirmed_high_view',pixel=point,world=world,source=s.forecast.source)
    job.scanning=job.arm.observation_only=True
    job.scan_hint=job.found=None
    try:
        job.arm.go(None,None,.95,options=options)
        job.observing=True
        job._redirect_view=False;job.view_misses=0
    finally:
        job.arm.observation_only=job.scanning=False
        job.arm.view_face=None;job.scan_hint=None
    return True
