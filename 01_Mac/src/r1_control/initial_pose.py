"""Explicitly requested, grip-preserving transfer to a camera-clear work pose.

The stored angle vector is an endpoint only. Each invocation uses a new
rev488 path from the current reference, checks both measured and commanded
starts, and monitors feedback until arrival. No camera, gripper or bus writer.
"""
from __future__ import annotations
import math
import time
import numpy as np
from transfer import OBS
from .rev123 import geometry_core
from .rev123_path import RobotunePath
from .usbc.geometry_usb import profile
from .usbc.cartesian import tool_frame
from .usbc.path_safety import verify_usb_trace
from .usbc.departure import needs_departure,verify_departure
from . import startup_motion

# Encoder coordinates, in degrees. OBS is applied once only by FK and checks.
INITIAL_DEG=(-28.,30.,24.,60.,-64.,-14.,-63.)
INITIAL_XYZ_MM=(124.78974419,-131.29759399,309.74793384)
def cartesian_goal():
    from .usbc.cartesian import transform
    from .usbc.geometry_usb import tip_pose
    cfg=profile()
    _,rot=tip_pose(INITIAL_DEG,cfg)
    target=transform((np.asarray(INITIAL_XYZ_MM)-[0.,0.,26.])*.001,rot)
    seed=np.radians(INITIAL_DEG)
    solutions=geometry_core().branches(seed[None,:],OBS,tool_frame(cfg),target,target,.045,False)
    if not len(solutions):raise RuntimeError('初始位目标不可达')
    goal=solutions[0,:7]
    xyz,r=tip_pose(np.degrees(goal),cfg)
    if not (np.linalg.norm(xyz-INITIAL_XYZ_MM)<.05 and np.linalg.norm(r-rot)<.001
            and np.max(abs(goal-seed))<.01):
        raise RuntimeError('初始位目标校验失败')
    return goal

MAX_RATE=.36
ARRIVAL=math.radians(1.0)

def _cancelled(check):
    if check():raise RuntimeError('现场已取消')

class NotSettled(RuntimeError):pass

def _inspect(operator,cancelled,*,rest=False,retain_grip=False):
    deadline=time.monotonic()+.45
    while True:
        try:return _read_state(operator,cancelled,rest=rest,retain_grip=retain_grip)
        except NotSettled:
            if not rest or time.monotonic()>=deadline:raise
            time.sleep(.012)

def _read_state(operator,cancelled,*,rest=False,retain_grip=False):
    _cancelled(cancelled)
    state,stamps=operator.feedback(grip=True)
    fingers=state['gripper']
    joints=state['joints']
    if (state['mode']!='cartesian' or state.get('fault') or state.get('stop_unconfirmed')
        or state.get('stale_channels') or state.get('stream_blocked') or state.get('startup_recovery')
        or state.get('startup_aborted') or state.get('j2_blocked') or len(joints)!=7
        or any(j['mode']!=1 or j['error_code'] or j['temp_c']>=j['thermal_limit_c'] for j in joints)):
        raise RuntimeError('初始位转场缺少有效反馈，保持当前位置')
    speed=abs(fingers['dq_rad_s'])
    if (not fingers.get('detected') or fingers.get('fault') or fingers.get('error_code')
        or not 0<=fingers['opening']<=1 or not np.isfinite(speed)
        or fingers.get('mode')!=int(bool(fingers.get('active')))):
        raise RuntimeError('夹爪反馈异常，保持当前位置')
    if not retain_grip and (fingers.get('grasping') or fingers.get('torque_limited')
        or (fingers.get('active') and fingers['opening']<.18 and fingers.get('tau_nm',0.)<-.12)):
        raise RuntimeError('启动展开仅限空载')
    # Once the route is running, _follow monitors the actual aperture
    # and power mode against the committed snapshot. A single noisy jaw
    # velocity sample must not cancel all seven arm axes.
    if rest and (speed>.06 or (not retain_grip and fingers.get('active')
                              and abs(fingers['goal_opening']-fingers['opening'])>.03)):
        raise NotSettled('夹爪仍在运动，未回位')
    q=np.array([j['q_rad'] for j in joints])
    v=np.array([j['dq_rad_s'] for j in joints])
    if not np.isfinite([q,v]).all():raise RuntimeError('缺少完整关节反馈')
    quiet=bool(not state.get('motion_active') and not state.get('cartesian_trajectory_active')
               and np.max(abs(v))<=.04)
    if rest and not quiet:raise NotSettled('请等当前运动结束后再回初始位')
    return state,q,stamps,quiet

def _clear(path,opening,*,departure=False,vertical=False,validated=False):
    import clearance as cl
    from wrist_envelope import enabled
    if not enabled():raise ValueError('腕部附件模型不可用')
    if departure:
        if not validated:verify_departure(np.degrees(path),opening)
    else:verify_usb_trace(np.degrees(path),'初始位')
    engine=geometry_core()
    tool=tool_frame(profile())
    for offset in (np.zeros(7),OBS):
        p=engine.batch_fk(path,offset,tool)[:,:3]*1000.+[0.,0.,26.]
        if not np.isfinite(p).all():raise ValueError('转场几何无效')
        if vertical:
            if (np.max(np.linalg.norm(p[:,:2]-p[0,:2],axis=1))>(.50 if np.any(offset) else 6.)
                or np.min(np.diff(p[:,2]))<-.018 or p[-1,2]<116.):
                raise ValueError('未能沿竖直方向离开低位')
        elif np.min(p[:,2])<min(115.,p[0,2]-.25) or p[-1,2]<160.:
            raise ValueError('此转场会先向下移动')
        # verify_departure already checked every folded sample, including
        # nested shells. Applying flying margins at rest rejects that same path.
        if departure and (startup_motion.folded(path[0]) or startup_motion.upper_fold(path[0])):continue
        startup_motion._check(path+offset,opening,fold=False,launch=False)

def _route(actual,start,end,cap,opening,*,depart=False):
    engine=geometry_core()
    nodes=engine.joint(start,end,cap,.60)
    if np.max(abs(end-np.radians(INITIAL_DEG)))<.01:
        # Keep the joint line and its native endpoints. Integrate a quintic
        # velocity ramp over each outer quarter before rev488 retiming.
        u=np.linspace(0.,1.,241)
        x=np.minimum(1.,4.*np.minimum(u,1.-u))
        speed=x**3*(10.-15.*x+6.*x*x)
        phase=np.cumsum(np.r_[0.,speed[:-1]+speed[1:]])
        nodes=nodes[0]+(phase/phase[-1])[:,None]*(nodes[-1]-nodes[0])
        cap=min(cap,.30)
    route=RobotunePath(nodes,actual,cap,'MoveJ',protect=True,minimum=.60,
                      departure_opening=opening if depart else None)
    if np.max(abs(end-route.goal))>1.e-8:raise ValueError('初始位终点未通过核查')
    for trace in route.validation_paths():
        # The measured-start correction is only a prefix, not the destination.
        path=np.radians(trace)
        if len(path)<len(route.samples):path=np.vstack((path,route.samples[len(path):,0]))
        _clear(path,opening,departure=depart)
    return route

def _rise(actual,start,cap,opening):
    from .usbc.cartesian import plan
    from .usbc.geometry_usb import tip_pose
    cfg=profile()
    point,r=tip_pose(np.degrees(start),cfg)
    if point[2]>=117.:return None
    if point[2]<35.:raise RuntimeError('低位过近，请先核对当前空爪位置')
    goal=point.copy();goal[2]=132.
    # An empty open gripper can leave a low observation along its own
    # vertical first. No sideways motion or joint branch change down here.
    from .usbc.cartesian import Unreachable
    last=None
    for height in (132.,124.,118.):
        goal[2]=height
        try:
            route=plan(np.degrees(actual),np.degrees(start),goal,r,cfg,min(cap,.24))
            if route is None:continue
            for trace in route.validation_paths():
                path=np.radians(trace)
                if len(path)<len(route.samples):path=np.vstack((path,route.samples[len(path):,0]))
                _clear(path,opening,vertical=True)
            return route
        except (Unreachable,ValueError) as exc:last=exc
    raise RuntimeError('低位未能规划竖直离开路径') from last

def curve(start,mid,goal):
    u=np.linspace(0.,1.,241)
    v=np.minimum(1.,np.minimum(u,1.-u)/.18)
    rate=v*v*(3.-2.*v)
    s=np.cumsum(np.r_[0.,rate[1:]+rate[:-1]])
    x=np.linspace(0.,1.,4097)[:,None]
    deriv=(1.-x)**2*(mid-start)+x**2*(goal-mid)
    speed=np.linalg.norm(deriv,ord=8,axis=1)
    length=np.cumsum(np.r_[0.,speed[:-1]+speed[1:]])
    t=np.interp(s/s[-1],length/length[-1],x[:,0])[:,None]
    return (1-t)**3*start+3*t*(1-t)*mid+t**3*goal

def upper_transfer(actual,start,goal,opening,cap,cancelled):
    # Cubic control vertices shape the elbow clearance, never a stop or
    # a commanded waypoint. Retime and validate the entire sampled curve.
    for bend in ([100,159,127,72,20,-2,5],[47,112,159,110,1,-29,-53]):
        _cancelled(cancelled)
        mid=np.radians(bend)
        nodes=curve(start,mid,goal)
        try:
            route=RobotunePath(nodes,actual,cap,'MoveJ',protect=True,minimum=.60,departure_opening=opening)
            for index,trace in enumerate(route.validation_paths()):
                _cancelled(cancelled)
                path=np.radians(trace)
                if len(path)<len(route.samples):path=np.vstack((path,route.samples[len(path):,0]))
                _clear(path,opening,departure=True,validated=index==0)
            return route
        except (ValueError,RuntimeError) as exc:last=exc
    raise RuntimeError('收拢回位路径未通过 · '+str(last))

def plan_next(actual,command,opening,cap,*,departure=False,cancelled=lambda:False):
    """Resolve a complete checked branch before committing its next leg."""
    q,start=np.asarray(actual,float),np.asarray(command,float)
    if (q.shape!=(7,) or start.shape!=(7,) or not np.isfinite([q,start]).all()
        or not np.isfinite(cap) or not cap>.005 or not 0<=opening<=1.):
        raise ValueError('初始位起点反馈无效')
    if np.max(abs(q-start))>math.radians(2.0):
        raise ValueError('指令与实测姿态偏离，已保持，等待确认')
    cap=min(MAX_RATE,float(cap))
    goal=cartesian_goal()
    if np.max(abs(goal-q))<=ARRIVAL and np.max(abs(goal-start))<=ARRIVAL:return None
    _cancelled(cancelled)
    limited=needs_departure(np.degrees(start)) or needs_departure(np.degrees(q))
    if (startup_motion.upper_fold(start) and startup_motion.upper_fold(q) or
        (start[0]>1.8 and start[1]>2.15 and abs(start[2]-math.pi)<.46
         and .30<=start[3]<1.35)):
        return upper_transfer(q,start,goal,opening,cap,cancelled)
    if limited and not departure:raise RuntimeError('当前关节需要先完成向内回限')
    first=None
    if not limited:
        first=_rise(q,start,cap,opening)
        if first is not None:q=start=first.goal
    try:
        route=_route(q,start,goal,cap,opening,depart=limited)
    except (RuntimeError,ValueError) as original:
        # Work around a folded elbow or a low intermediate point only via
        # an independently verified high waypoint. No guessed joint replay.
        for via in _alternatives(start,goal):
            _cancelled(cancelled)
            try:
                step=_route(q,start,via,cap,opening,depart=limited)
                _route(via,via,goal,cap,opening)
            except (RuntimeError,ValueError):continue
            route=step
            break
        else:raise RuntimeError('未找到可通过的初始位路径，保持当前位置 · '+str(original)) from original
    _cancelled(cancelled)
    return first or route

def _alternatives(start,end):
    for fraction in (.35,.58,.77):
        mid=start+fraction*(end-start)
        for j in ((1,3),(0,1,3),(1,2,3,5)):
            via=mid.copy();via[list(j)]=end[list(j)]
            if np.max(abs(via-start))>.045 and np.max(abs(via-end))>.045:yield via

def _follow(operator,route,opening,active,cancelled,retain_grip=False):
    from .cartesian_pacing import hold_measured
    arm=operator.arm
    _cancelled(cancelled)
    if not arm.start_cartesian_trajectory(route):return False
    try:
        end=time.monotonic()+route.duration+5.
        last=None;quiet=0;lag_since=None
        while time.monotonic()<end:
            state,q,stamps,calm=_inspect(operator,cancelled,retain_grip=retain_grip)
            g=state['gripper']
            if bool(g['active'])!=active or abs(g['opening']-opening)>.02:
                raise RuntimeError('转场时夹爪状态变化，已请求保持')
            with arm._lock:
                following=float(np.max(abs(q-arm._q_cmd)))
                if arm._cartesian_trajectory not in (None,route):
                    raise RuntimeError('初始位轨迹已失去控制权')
            if following>math.radians(4.):raise RuntimeError('转场实测跟随差过大')
            if following>math.radians(2.):
                if lag_since is None:lag_since=time.monotonic()
                if time.monotonic()-lag_since>.38:raise RuntimeError('转场未能跟随，保持当前位置')
            else:lag_since=None
            if route.done and calm and np.max(abs(q-route.goal))<=ARRIVAL:
                if last is None or all(a>b for a,b in zip(stamps,last,strict=True)):
                    quiet+=1;last=stamps
                if quiet>=3:return True
            else:quiet=0;last=None
            time.sleep(.010)
        raise RuntimeError('尚未确认初始位，保持当前位置')
    except BaseException:
        arm.cancel_cartesian_trajectory()
        if not arm._stop_unconfirmed and arm.mode.value=='cartesian':hold_measured(arm)
        raise

def move(operator,cancelled,notice,*,startup=False,retain_grip=False):
    """Called only from the desktop command gate after explicit confirmation."""
    operator.usable()
    arm=operator.arm
    runtime=getattr(arm,'_rt',None)
    s,q,_,_=_inspect(operator,cancelled,rest=True,retain_grip=retain_grip)
    if retain_grip:
        # Carry the measured aperture through the entire transfer. Do not
        # compare a grasp against an unreachable fully closed jaw command.
        start_open=s['gripper']['opening']
        start_active=s['gripper']['active']
    folded_start=bool(runtime and runtime.allow_departure and startup_motion.folded(q))
    started=time.monotonic()
    stages=[];renew=0
    while True:
        s,q,_,_=_inspect(operator,cancelled,rest=True,retain_grip=retain_grip)
        opening=s['gripper']['opening']
        active=bool(s['gripper']['active'])
        if retain_grip and (active!=start_active or abs(opening-start_open)>.02):
            raise RuntimeError('回位中夹爪开度变化，保持当前位置')
        with arm._lock:
            if arm._cartesian_trajectory is not None:raise RuntimeError('尚有轨迹进行中')
            command=arm._q_cmd.copy()
            departure=bool(runtime and runtime.allow_departure and runtime.start_plan is not None)
        if folded_start and not stages:
            try:route=_route(q,command,cartesian_goal(),min(MAX_RATE,s['stream_cap']),opening,depart=True)
            except (ValueError,RuntimeError):
                startup_motion.unfold(operator,cancelled,notice)
                folded_start=False
                continue
        else:route=plan_next(q,command,opening,s['stream_cap'],departure=departure,cancelled=cancelled)
        if route is None:break
        if len(stages)>=4:raise RuntimeError('未确认到达初始位，保持当前位置')
        notice('initialPose','回到初始位','保持夹爪开度，移动至半折叠工作位',.74 if startup else .40)
        state,_,_,_=_inspect(operator,cancelled,rest=True,retain_grip=retain_grip)
        if (abs(state['gripper']['opening']-opening)>.01 or bool(state['gripper']['active'])!=active
            or state['stream_cap']<route.limits[0].max()-1.e-7):
            raise RuntimeError('回位前设备状态变化，保持当前位置')
        route.home_transfer=True
        if not _follow(operator,route,opening,active,cancelled,retain_grip=retain_grip):
            # Let startup settling finish before solving another path.
            for _ in range(8):
                _cancelled(cancelled)
                time.sleep(.015)
                _,measured,_,quiet=_inspect(operator,cancelled,retain_grip=retain_grip)
                if quiet and np.max(abs(measured-q))<math.radians(.035):break
                q=measured
            renew+=1
            if renew>=3:raise RuntimeError('起点仍在移动，保持当前位置')
            continue
        if folded_start and not stages and startup:
            operator.startup_receipt['unfold']=dict(continuous=True,duration=route.duration,goal_deg=np.degrees(route.goal).tolist())
        stages.append(dict(kind=route.kind,seconds=route.duration, gated_ticks=route.blocked_count,
                           min_scale=route.home_min_scale, max_step_s=route.home_max_step))
    operator.trail.clear()
    if startup:operator.park=q.copy()
    result=dict(outcome='已到初始位',target_deg=list(INITIAL_DEG),actual_deg=np.degrees(q).tolist(),
                stages=stages,elapsed_s=time.monotonic()-started)
    if startup:operator.startup_receipt['initial_pose']=result
    return result

# Near the repeatedly recovered low-J2 fold, inside both encoder and lens margins.
STOW_DEG=(4.,10.,-5.,16.,2.,-32.,-10.)

def stow_lifts(q,c,opening,cap,cancel):
    from .usbc.cartesian import plan,Unreachable
    from .usbc.geometry_usb import tip_pose
    cfg=profile()
    point,r=tip_pose(np.degrees(c),cfg)
    if min(point[2],tip_pose(np.degrees(q),cfg)[0][2])>=117.:
        yield None
        return
    if point[2]<35.:return
    for height in (126.,132.,124.,118.):
        _cancelled(cancel)
        try:base=plan(np.degrees(q),np.degrees(c),np.r_[point[:2],height],r,cfg,min(cap,.24))
        except (ValueError,RuntimeError,Unreachable):continue
        if base is None:continue
        for blend in (0.,.55):
            try:
                route=base
                if blend:
                    # Meet both the measured and commanded vertical corridors
                    # while keeping the initial reference and its derivatives.
                    nodes=base.samples[:,0]
                    u=np.clip(np.linspace(0,5,len(nodes)),0.,1.)
                    gain=blend*u**3*(10.+u*(-15.+6.*u))
                    route=RobotunePath(nodes+gain[:,None]*(q-c),q,min(cap,.24),
                        'MoveL',protect=True,minimum=base.duration,c3=True)
                for trace in route.validation_paths():
                    path=np.radians(trace)
                    if len(path)<len(route.samples):path=np.vstack((path,route.samples[len(path):,0]))
                    _clear(path,opening,vertical=True)
                yield route
                break
            except (ValueError,RuntimeError):continue

def stow_plan(q,c,opening,cap,cancel):
    goal=np.radians(STOW_DEG)
    # Proposals only. No joint angle is sent without checking every leg.
    mids=np.radians([[48,100,66,100,-65,-15,-64],[40,90,55,86,-70,0,-55],
        [46,96,64,100,-70,0,-65],INITIAL_DEG,[12,65,20,75,-42,-8,-55]])
    last='低位抬升净空不足'
    for lift in stow_lifts(q,c,opening,cap,cancel):
        actual,start=(q,c) if lift is None else (lift.goal,lift.goal)
        stops=sorted(mids,key=lambda m:max(abs(m-start))+max(abs(goal-m)))
        near=max(abs(start-goal))<.55 or max(abs(start-np.radians(INITIAL_DEG)))<.04
        candidates=([()] if near else [])+[(m,) for m in stops]+[()]
        for via in candidates:
            _cancelled(cancel)
            a,b=actual,start
            routes=[] if lift is None else [lift]
            try:
                for endpoint in (*via,goal):
                    if max(abs(endpoint-b))<1e-7:continue
                    step=_route(a,b,endpoint,cap,opening,depart=needs_departure(np.degrees(b)))
                    routes.append(step)
                    a=b=step.goal
                if routes:return routes
            except (ValueError,RuntimeError) as exc:last=str(exc)
    raise RuntimeError('未通过整条收纳路径预检，保留连接 · '+last)

def stow(operator,cancelled,notice):
    operator.usable()
    arm=operator.arm
    notice('stow','预检收纳路线','检查抬升、绕行、收纳的关节限位和净空',.12)
    s,q,_,_=_inspect(operator,cancelled,rest=True,retain_grip=True)
    with arm._lock:c=arm._q_cmd.copy()
    if max(abs(c-q))>math.radians(2.):raise RuntimeError('回收前跟随误差过大')
    goal=np.radians(STOW_DEG)
    if max(abs(q-goal))<ARRIVAL and max(abs(c-goal))<ARRIVAL:return
    g=s['gripper'];opening=g['opening']
    routes=stow_plan(q,c,opening,min(MAX_RATE,s['stream_cap']),cancelled)
    index=0
    renew=0
    while index<len(routes):
        _cancelled(cancelled)
        step=routes[index]
        state,actual,_,_=_inspect(operator,cancelled,rest=True,retain_grip=True)
        with arm._lock:command=arm._q_cmd.copy()
        if (abs(state['gripper']['opening']-opening)>.01 or state['gripper']['active']!=g['active']
            or max(abs(command-actual))>math.radians(2.)):
            raise RuntimeError('收纳起点或夹持发生变化，保持连接')
        cap=min(MAX_RATE,state['stream_cap'])
        if max(abs(command-step.start))>1e-6 or cap<step.limits[0].max()-1e-7:
            renew+=1
            if renew>2:raise RuntimeError('收纳起点持续变化，保持连接')
            routes=stow_plan(actual,command,opening,cap,cancelled)
            index=0
            continue
        if index and step.kind!='MoveL':
            step=_route(actual,command,step.goal,min(MAX_RATE,state['stream_cap']),
                        state['gripper']['opening'],depart=needs_departure(np.degrees(command)))
        step.home_transfer=True
        notice('stow',f'正在收纳 {index+1}/{len(routes)}',
               '竖直抬升' if step.kind=='MoveL' else '转至收纳位' if index+1==len(routes) else '绕开受限姿态',.25+.65*index/len(routes))
        if not _follow(operator,step,opening,g['active'],cancelled,retain_grip=True):
            renew+=1
            if renew>2:raise RuntimeError('收纳起点持续变化，保持连接')
            fresh,actual,_,_=_inspect(operator,cancelled,rest=True,retain_grip=True)
            with arm._lock:command=arm._q_cmd.copy()
            if (abs(fresh['gripper']['opening']-opening)>.01 or fresh['gripper']['active']!=g['active']
                or max(abs(command-actual))>math.radians(2.)):
                raise RuntimeError('收纳起点或夹持发生变化，保持连接')
            routes=stow_plan(actual,command,opening,min(MAX_RATE,fresh['stream_cap']),cancelled)
            index=0
            continue
        renew=0
        index+=1
    _cancelled(cancelled)
    _,actual,_,_=_inspect(operator,cancelled,rest=True,retain_grip=True)
    if max(abs(actual-goal))>ARRIVAL:raise RuntimeError('收纳未到位，保持连接')
    operator.trail.clear()
    notice('stow','收纳已到位','已核对七轴反馈，准备断开',.96)
