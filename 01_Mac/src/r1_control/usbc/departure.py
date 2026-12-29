"""First requested high observation from an SDK-enabled pose.

Enabling the arm never sends this segment. An actual task and an actual
high target are required. There is no intermediate forced wrist position.
"""
import numpy as np
from transfer import OBS
from model import LOW,HIGH,sigma
from .geometry_usb import tip_pose

def needs_departure(q):
    vec=np.stack([q,q+np.degrees(OBS)])
    return bool(np.min(np.minimum(vec-LOW,HIGH-vec))<=2.05)

def start_window(s,arm,cfg):
    rt=getattr(arm,'_rt',None)
    if rt is None or rt.start_plan is None or rt.startup_aborted or rt.starting:return None
    pose=rt.start_plan
    if not needs_departure(np.degrees(pose.goal)):return None
    active=arm._cartesian_trajectory
    if active is not None and not getattr(active,'departing',False):return None
    if not getattr(rt,'allow_departure',False):return None
    lo,hi=np.radians(LOW),np.radians(HIGH)
    origin=pose.goal
    q=np.array([j['q_rad'] for j in s['joints']])
    cmd=arm._q_cmd.copy()
    if active is None and np.max(abs(origin-cmd))>.035:return None
    if not (needs_departure(np.degrees(q)) or needs_departure(np.degrees(cmd))):return None
    # No real joint may be outside its physical range or moving outwards.
    for v in (q,cmd):
        if not np.isfinite(v).all() or np.any(v<=lo) or np.any(v>=hi):return None
        if tip_pose(np.degrees(v),cfg)[0][2]<cfg['face_z_mm']+34.:return None
        for bias in (0.,OBS):
            if sigma(v+bias)<=.029:return None
            gap=np.minimum(v+bias-lo,hi-v-bias)
            start=np.minimum(origin+bias-lo,hi-origin-bias)
            if np.any(gap<np.minimum(start,np.deg2rad(2.05))-.012):return None
    return 'observing'

def verify_departure(path,opening):
    """Accept an inward high departure up to the first ordinary observation point only."""
    from clearance import sweep,ENV
    from ..startup_motion import folded,upper_fold,validate
    q=np.radians(np.asarray(path,float))
    if (q.ndim!=2 or q.shape[1]!=7 or len(q)<2 or not np.isfinite(q).all()
        or np.max(abs(np.diff(q,axis=0)))>=np.deg2rad(3.2)):
        raise RuntimeError('初始转场轨迹不连续')
    lo,hi=np.radians(LOW),np.radians(HIGH)
    if np.any(q<=lo) or np.any(q>=hi):raise RuntimeError('超出实际关节范围')
    folded_origin=folded(q[0]) or upper_fold(q[0])
    if folded_origin:validate(q,opening,launch=False)
    # The native verifier checks the same singular-value floor on both FK
    # projections. Leave the exceptional inward-only prefix to the scalar path.
    from ..rev123 import geometry_core
    inside=np.minimum(np.minimum(q,q+OBS)-lo,hi-np.maximum(q,q+OBS))
    prefix=np.flatnonzero(np.min(inside,axis=1)<=np.deg2rad(2.))
    first=int(prefix[-1])+1 if len(prefix) else 0
    if len(q)-first>=2:
        if geometry_core().path_check(q[first:],OBS):raise RuntimeError('观察转场路径复核失败')
    else:first=len(q)
    for v in (q,q+OBS):
        gap=np.minimum(v-lo,hi-v)
        if np.min(gap[-1])<=np.deg2rad(2.):raise RuntimeError('观察位未留足余量')
        # A joint can start next to a limit, but its entire prefix has to
        # move inwards until the ordinary guard is satisfied.
        limited=gap[0]<np.deg2rad(2.05)
        if np.any(limited) and np.min(np.diff(np.minimum(gap[:,limited],np.deg2rad(2.05)),axis=0))< -1e-8:
            raise RuntimeError('贴近限位的关节未持续向内移动')
        if np.any(gap[:,~limited]<np.deg2rad(2.)):raise RuntimeError('其他关节进入限位区')
        if first and min(sigma(x) for x in v[:first])<=.029:raise RuntimeError('观察转场接近奇异位')
        if folded_origin:continue
        distances=sweep(v,opening*81.+1.6,stride=max(1,len(v)//80),env={k:ENV[k] for k in ('desk','left')})
        if any(distances[k][0]<=x for k,x in [('desk',8.),('left',30.),('self',7.),('shoulder',4.)]):
            raise RuntimeError('观察转场净空不足')

def wrist_window(state,arm,cfg,anchor=None):
    """Only allow the task-local J6 recovery planner, never a normal move."""
    rt=getattr(arm,'_rt',None)
    if (rt is None or rt.startup_aborted or rt.starting or state.get('mode')!='cartesian'
        or state.get('fault') or state.get('stale_channels') or state.get('stream_blocked')
        or state.get('stop_unconfirmed') or state.get('j2_blocked') or len(state['joints'])!=7):return None
    route=arm._cartesian_trajectory
    if route is not None and (anchor is None or not getattr(route,'wrist_exit',False)):return None
    q=np.array([j['q_rad'] for j in state['joints']])
    cmd=arm._q_cmd.copy()
    if not np.isfinite([q,cmd]).all() or np.max(abs(cmd-q))>np.deg2rad(.75):return None
    if anchor is None:
        if (state.get('motion_active') or any(not abs(j['dq_rad_s'])<.04 for j in state['joints'])
            or not (needs_departure(np.degrees(q)) or needs_departure(np.degrees(cmd)))):return None
        anchor=cmd.copy()
    if route is None and np.max(abs(cmd-anchor))>1.e-6:return None
    for v in (q,cmd):
        deg=np.degrees(v)
        if (np.min(np.minimum(deg-LOW,HIGH-deg))<=2.05 or v[5]<anchor[5]-.012
            or deg[5]>-34. or tip_pose(deg,cfg)[0][2]<cfg['face_z_mm']+8.):return None
        for x in (v,v+OBS):
            gap=np.minimum(np.degrees(x)-LOW,HIGH-np.degrees(x))
            if np.min(np.delete(gap,5))<=2.05 or sigma(x)<=.029:return None
    return anchor

def wrist_route(q,command,cfg,opening,velocity):
    from .cartesian import plan
    if min(tip_pose(v,cfg)[0][2] for v in (q,command))<cfg['face_z_mm']+34.:
        return vertical_escape(q,command,cfg,opening,velocity)
    end=command.copy()
    end[5]=LOW[5]-np.degrees(OBS[5])+4.
    if not 0.<end[5]-command[5]<7.:raise RuntimeError('腕部回限方向无效')
    p,r=tip_pose(end,cfg)
    route=plan(q,command,p,r,cfg,min(.10,velocity),True,branch=np.radians(end),departure_opening=opening)
    if route is None:raise RuntimeError('未确认腕部回限路径')
    verify_departure(np.linspace(q,end,121),opening)
    if p[2]<tip_pose(q,cfg)[0][2]:raise RuntimeError('腕部回限可能降低尖端')
    route.wrist_exit=True
    return route,p,r

def vertical_escape(q,command,cfg,opening,velocity):
    """Move the calibrated tip vertically while J6 returns inwards."""
    from model import fk
    from .cartesian import tool_frame
    from ..rev123_path import RobotunePath,geometry_core
    from scipy.spatial.transform import Rotation
    start=np.radians(command)
    actual=np.radians(q)
    target=np.radians(LOW[5]+4.)-OBS[5]
    if not 0.<target-start[5]<np.deg2rad(7.):raise RuntimeError('腕部回限方向无效')
    origin,R=tip_pose(command,cfg)
    lift=cfg['face_z_mm']+51.-origin[2]
    if not 0.<lift<=43. or R[2,0]>-.98 or np.max(abs(actual-start))>np.deg2rad(.35):raise RuntimeError('低位需确认竖直净空')
    idx=[0,1,2,3,4,6]
    cur=start.copy()
    knots=[start.copy()]
    for fraction in np.linspace(0,1,21)[1:]:
        cur[5]=start[5]+fraction*(target-start[5])
        for _ in range(3):
            point,rot,J=fk(cur+OBS,cfg['tip_mm'],True)
            offset=rot[:,1]*cfg['tip_side_mm']+rot[:,2]*cfg['tip_cross_mm']
            J[:3]+=np.cross(J[3:].T,offset).T
            error=np.r_[origin+[0.,0.,fraction*lift]-point-offset,Rotation.from_matrix(R@rot.T).as_rotvec()]
            try:step=np.linalg.solve(J[:,idx],error)
            except np.linalg.LinAlgError as exc:raise RuntimeError('腕部回限构型不可解') from exc
            if not np.max(abs(step))<.05:raise RuntimeError('腕部回限关节增量异常')
            cur[idx]+=step
        knots.append(cur.copy())
    from scipy.interpolate import CubicSpline
    t=np.linspace(0,1,161);u=t**3*(10.+t*(-15.+6.*t))
    nodes=CubicSpline(np.linspace(0,1,len(knots)),knots)(u)
    route=RobotunePath(nodes,actual,min(.10,velocity),'MoveJ',protect=True,minimum=1.,departure_opening=opening)
    tool=tool_frame(cfg);core=geometry_core()
    for i,path in enumerate(route.validation_paths()):
        trace=np.radians(path)
        if i:
            trace=np.vstack((trace,route.samples[len(trace):,0]))
            verify_departure(np.degrees(trace),opening)
        for bias in [OBS,np.zeros(7)]:
            p=core.batch_fk(trace,bias,tool)[:,:3]*1000.+[0.,0.,26.]
            if (not np.isfinite(p).all() or p[-1,2]<cfg['face_z_mm']+34.
                or np.min(np.diff(p[:,2]))<-.01 or np.max(np.linalg.norm(p[:,:2]-p[0,:2],axis=1))>(.5 if bias is OBS else 6.)):
                raise RuntimeError('腕部回限竖直路径未通过')
    route.wrist_exit=True
    route.lowest_tip=origin[2]
    return route,*tip_pose(np.degrees(route.goal),cfg)
