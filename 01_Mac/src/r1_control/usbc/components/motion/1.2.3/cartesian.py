"""USB-C Robotune routes. The shared ArmController is the only writer."""
import numpy as np
from scipy.spatial.transform import Rotation
from drive import qdeg
from collections import deque
from .path_safety import verify_usb_trace as verify_paper_trace
import time
from transfer import OBS
from hardware import StopRequest,healthy
from ..rev123_path import RobotunePath,transform,geometry_core
from ..cartesian_micro import landing_metrics,TipWindow,approach_reference
from ..cartesian_pacing import arrived,hold_measured
from .. import arrival
from .geometry_usb import tip_pose

from .contracts import Replan, Unreachable

def route_score(cost,change,duration,transit):
    score=cost+.09*np.linalg.norm(change)+.09*abs(change[6])+.3*duration
    if transit:
        # A small TCP turn can hide a very large seven-axis branch change.
        score+=.21*np.max(abs(change))+1.25*duration
    return score

def axial_reference(actual,commanded,goal,normal):
    """The controller alone maps an absolute height onto the held command axis.

    Idempotent even when a caller supplied a point already in the command
    frame. Keep the commanded transverse coordinates and the requested depth.
    """
    actual,commanded,goal,normal=(np.asarray(v,float) for v in (actual,commanded,goal,normal))
    if (not np.isfinite([actual,commanded,goal,normal]).all()
        or abs(normal@normal-1.)>1.e-5):
        raise Replan("孔轴或尖端位置无效")
    offset=commanded-actual
    lateral=offset-normal*(offset@normal)
    if np.linalg.norm(lateral)>5.:
        raise Replan("横向跟随差过大，沿原轴复测")
    return commanded+normal*float((goal-commanded)@normal)

def remaining_lift(origin,cmd,goal,axis):
    """Keep only the untravelled height in the original withdrawal plane."""
    if (not np.isfinite([origin,cmd,goal,axis]).all() or abs(np.linalg.norm(axis)-1.)>1.e-6):
        raise Unreachable('退离复测轴线无效')
    delta=goal-origin
    travel=float(delta@axis)
    if np.linalg.norm(delta-travel*axis)>.85:
        raise Unreachable('退离复测实测横移过大')
    if travel<.0 or (goal-cmd)@axis<=.0:
        raise Unreachable('退离已到目标平面，禁止反向补偿')
    # axial_reference then preserves the command lead. No cross-axis catch-up.
    return origin+axis*travel

def tool_frame(cfg):
    # The calibrated coordinates are in tabletop millimetres. Only the FK/IK
    # branch sees OBS; serial calibration and dynamics use the URDF joint vector.
    from model import RFG,T0
    v=np.array([cfg['tip_mm'],cfg['tip_side_mm'],cfg['tip_cross_mm']])
    return transform((T0+RFG@v)*.001,RFG)

def _transit_candidates(engine,meas,q,xyz,tool,goal,margin,local):
    """Defer the remaining ten IK seeds when the original loop stops on seed 0.

    The native solver initializes each row independently. Keep the exact
    original ordering, cost expression, break rule and downstream checks.
    """
    from .approach_pose import redundant_seeds
    candidates=[]
    for first in ((True,False) if local else (False,)):
        if first:
            seeds=meas[None,:]
        else:
            seeds=redundant_seeds(meas,xyz)[int(local):11]
        if not len(seeds):continue
        solved=engine.branches(seeds,OBS,tool,goal,goal,margin,False)
        for j in solved[:,:7]:
            if not np.isfinite(j).all():continue
            try:
                change=np.degrees(j)-q
                cost=np.linalg.norm(change)+.6*np.max(abs(change))+.35*abs(change[6])
                candidates.append((cost,j))
                if cost<25:return candidates
            except (RuntimeError,ValueError):continue
    return candidates


def _remaining_branches(engine, meas, start, q, xyz, tool, goal, margin):
    """Search the same endpoint on other elbows, without moving the target."""
    from .approach_pose import _branch_seeds
    seeds = _branch_seeds(start, meas, xyz)
    # Preserve the original order when two numerical seeds are identical.
    _, order = np.unique(seeds, axis=0, return_index=True)
    rows = engine.branches(seeds[np.sort(order)], OBS, tool, goal, goal, margin, False)
    extra = []
    for end in rows[:, :7]:
        if np.isfinite(end).all():
            change = np.degrees(end) - q
            cost = np.linalg.norm(change) + .6*np.max(abs(change)) + .35*abs(change[6])
            extra.append((cost, end))
    return extra


def _transit_endpoint(engine, meas, start, q, command, xyz, tool, goal, margin,
                       local, departure_opening, poll):
    choices = _transit_candidates(engine, meas, q, xyz, tool, goal, margin, local)
    checked = set()
    for extension in (False, True):
        if extension:
            if departure_opening is not None:
                break
            if poll is not None:
                poll()
            choices = _remaining_branches(engine, meas, start, q, xyz, tool, goal, margin)
        for _, end in sorted(choices, key=lambda row: row[0]):
            if poll is not None:
                poll()
            key = end.tobytes()
            if key in checked:
                continue
            checked.add(key)
            try:
                degrees = np.degrees(end)
                if departure_opening is not None:
                    from .departure import verify_departure
                    verify_departure(np.linspace(command, degrees, 111), departure_opening)
                    verify_departure(np.linspace(q, degrees, 111), departure_opening)
                else:
                    verify_paper_trace(np.linspace(command, degrees, 111), 'USB-C 转场')
                    verify_paper_trace(np.linspace(q, degrees, 111), 'USB-C 反馈转场')
            except StopRequest:
                raise
            except RuntimeError:
                continue
            return end, extension
    raise Unreachable("转场路径未通过校验" if checked else "无可达转场构型")


def plan(q,command,xyz,R,cfg,velocity,transit=False,*,axial=None,micro=None,withdraw=False,branch=None,departure_opening=None,hover=False,poll=None):
    q,command,xyz,R=map(lambda v:np.asarray(v,float),(q,command,xyz,R))
    origin,r0=tip_pose(q,cfg)
    cmd,rc=tip_pose(command,cfg)
    step=None
    regulated=None
    if micro is not None and axial is None and not transit:
        solution=micro.resolve(origin,r0,cmd,rc,xyz,R)
        if solution is None and getattr(micro,'lock',None) is not None:
            raise Replan("分轴微调超出有效范围，按实测位置复核")
        if solution is not None:
            xyz,R,step=solution
        if (getattr(micro,'regulate',False) and cfg.get('_single_stroke')
                and not withdraw and not hover and departure_opening is None):
            old=xyz
            xyz=approach_reference(origin,cmd,xyz,micro.target,micro.normal)
            if xyz is not old:
                regulated=(cmd-origin,old-cmd,xyz-cmd)
                if step is not None:step=xyz-cmd
        if (step is not None
            and np.linalg.norm(step)<.04 and Rotation.from_matrix(R@rc.T).magnitude()<.0005):
            raise Replan("微调余量已用尽，从新帧复测实测位移")
    if axial is not None:
        if withdraw and cfg.get('_verified_lift_retry'):
            xyz=remaining_lift(origin,cmd,xyz,-axial)
        xyz=axial_reference(origin,cmd,xyz,axial)
        R=rc
    start,meas=np.radians([command,q])
    distance=np.linalg.norm(xyz-cmd)
    if distance<.0001 and Rotation.from_matrix(R@rc.T).magnitude()<1.e-6:
        return None
    if not np.isfinite(velocity) or velocity<.001:raise Unreachable("速度超出允许范围")
    engine=geometry_core()
    tool=tool_frame(cfg)
    goal=transform((xyz-[0.,0.,26.])*.001,R)
    margin=np.deg2rad(2.65)
    extended=False
    try:
        if transit and branch is not None:
            end=np.asarray(branch,float)
            if end.shape!=(7,) or not np.isfinite(end).all():raise Unreachable("预插构型无效")
            nodes=engine.joint(start,end,velocity,.16)
            kind='MoveJ'
        elif transit:
            end, extended = _transit_endpoint(
                engine, meas, start, q, command, xyz, tool, goal, margin,
                distance <= 25., departure_opening, poll)
            nodes=engine.joint(start,end,velocity,.16)
            kind='MoveJ'
        else:
            # Preserve the existing slider and rate caps, with a separate
            # tip-space ceiling for insertion, inspection and withdrawal.
            limit=.10
            if axial is not None:
                if withdraw:limit=.0045 if (cfg.get('_precontact_recover') or cfg.get('_guarded_probe')) else .010
                else:
                    # A stored command offset and real mechanical following
                    # are different. Ease into the rim while the former is
                    # appreciable, without increasing Kp, force or target depth.
                    lead=cmd-origin
                    side=np.linalg.norm(lead-axial*(lead@axial))
                    limit=(.0032 if cfg.get('_slow_entry') else
                           .0042 if abs(float(lead@axial))>.30 or side>.30 else .006)
                    if cfg.get('_grasp_model') and not cfg.get('_slow_entry'):limit=.006
                    limit=min(limit,.001*float(cfg.get('insert_cap_mm_s',6.)))
            elif withdraw:limit=.010
            elif step is not None:limit=.015
            else:
                u=np.clip((np.linalg.norm(xyz-origin)-8.)/34.,0.,1.)
                limit=.023+.077*u**3*(10.+u*(-15.+6.*u))
            limit=min(limit,.10*velocity/.336)
            if hover:limit=min(limit,.0035);R=rc;goal=transform((xyz-[0.,0.,26.])*.001,rc)
            nodes=engine.line(start,OBS,tool,goal,margin,velocity,limit,.50,.16 if step is not None else .10)
            kind='MoveL'
        if len(nodes)<2:
            if np.linalg.norm(xyz-cmd)>.02:raise Unreachable("未生成有效的笛卡尔轨迹")
            return None
        positions=engine.batch_fk(nodes,OBS,tool)[:,:3]*1000.+[0.,0.,26.]
        distances=None
        live=cfg.get('_live_face')
        if live is not None and axial is None and not withdraw and step is None:
            distances=np.linalg.norm(positions-np.asarray(live,float),axis=1)
        route=None
        if (kind=='MoveL' and axial is None and not withdraw and micro is None
            and '_released_lift' in cfg and '_open_exit' not in cfg and departure_opening is None):
            from .exit_profile import candidate as smooth_exit
            try:route=smooth_exit(nodes,meas,engine,tool,velocity,limit,cfg['_released_lift'])
            except (ValueError,RuntimeError,np.linalg.LinAlgError):pass
        pull=cfg.get('_clear_pull')
        if (pull is not None and kind=='MoveL' and axial is None and not withdraw
                and micro is None and departure_opening is None and route is None):
            from .exit_profile import candidate as smooth_pull
            try:route=smooth_pull(nodes,meas,engine,tool,velocity,limit,pull[0],pull_axis=pull[1])
            except (ValueError,RuntimeError,np.linalg.LinAlgError):pass
        if route is None:
            route=RobotunePath(nodes,meas,velocity,kind,protect=True,axis=axial,
                               minimum=.48 if hover else .16 if step is not None else .10,distances=distances,
                               departure_opening=departure_opening,
                               c3=bool(cfg.get('_single_stroke') or (cfg.get('_servo_entry') and kind=='MoveL')))
        route.lowest_tip=min(float(positions[:,2].min()),float(origin[2]))
        if np.max(abs(start-route.start))>1e-10:
            raise Unreachable("首个指令点与现有参考不一致")
        route.micro_step=step
        route.regulated=regulated
        endpoint,rot=tip_pose(np.degrees(route.goal),cfg)
        if np.linalg.norm(endpoint-xyz)>.04 or Rotation.from_matrix(R@rot.T).magnitude()>.0003:
            raise Unreachable("逆解未达到尖端精度")
        if departure_opening is not None:
            # Measured start and command use independent projections. Test
            # the position at every actual clock tick as well.
            if route.lowest_tip<cfg['face_z_mm']+33.:
                raise Unreachable('离开起姿的路径过低')
            calibrated=engine.batch_fk(route.samples[:,0],OBS,tool)[:,2]*1000.+26.
            if min(calibrated)<cfg['face_z_mm']+33.:raise Unreachable('高位路径净空不足')
        else:
            for trace in route.validation_paths():
                verify_paper_trace(trace,'USB-C '+kind)
        rim_fix=cfg.get('_rim_plane_fix')
        if rim_fix is not None:
            norm,reference=rim_fix
            pts=engine.batch_fk(route.samples[:,0],OBS,tool)[:,:3]*1000.+[0.,0.,26.]
            if (min((pts-reference)@norm)<-.025 or max((pts-reference)@norm)>.055
                or np.linalg.norm(pts-reference,axis=1).max()>.88):
                raise Unreachable('孔前回正轨迹未能保持同一高度')
        if pull is not None:
            from .exit_pose import check
            check(route,engine,tool,pull[0],pull_axis=pull[1])
        if '_open_exit' in cfg:
            from .exit_pose import check
            check(route,engine,tool,cfg['_open_exit'])
        if axial is not None:
            # Endpoint projection never authorises an off-axis intermediate point.
            pts=engine.batch_fk(route.samples[:,0],OBS,tool)[:,:3]*1000.+[0.,0.,26.]
            deltas=pts-cmd
            lateral=deltas-np.outer(deltas@axial,axial)
            if np.max(np.linalg.norm(lateral,axis=1))>.04:
                raise Unreachable("沿孔轴指令存在横向偏移")
            advance=-deltas@axial
            if np.min(np.diff(advance))<-.005 or np.min(advance)<-.005 or advance[-1]<-.001:
                raise Unreachable("沿孔轴目标方向异常，保持复核")
            if cfg.get('_rolling_gate') is not None and not withdraw:
                from .axial_posture import prefer_axial
                route=prefer_axial(route,nodes,tool,goal,cfg,velocity,withdraw=withdraw)
                route.protect_entry(cfg['_rolling_gate'],tool,OBS)
        elif (kind=='MoveL' and cfg.get('_servo_entry') and cfg.get('_single_stroke')
              and not withdraw and not hover and micro is None and departure_opening is None
              and route.duration>=5. and pull is None and rim_fix is None
              and not any(cfg.get(k) is not None for k in (
                  '_released_lift','_open_exit','_rolling_gate','_precontact_recover',
                  '_guarded_probe','_lateral_monitor'))):
            from .view_pacing import prefer_view
            route=prefer_view(route,nodes,engine,tool,velocity,limit,cfg,margin)
        if extended:
            route.extra_ik=True
        return route
    except StopRequest:
        raise
    except (RuntimeError,ValueError) as exc:
        raise Unreachable(str(exc)) from exc

def tip_receipt(start,landed,requested,*,axial=None,micro=False):
    """Measured FK of the actual held tip. Never use the generic 120 mm TCP as a seat proof."""
    metrics=landing_metrics(start,landed,requested)
    if axial is not None:
        travel=float((landed-start)@(-axial))
        expected=float(requested@(-axial))
        cross=float(np.linalg.norm(landed-start+axial*travel))
        residual=float(np.hypot(expected-travel,cross))
        ok=expected>0. and travel>0. and abs(expected-travel)<=.20 and cross<=.20
    else:
        travel=metrics['travel_mm'];expected=metrics['request_mm']
        cross=metrics['cross_mm']; residual=metrics['residual_mm']
        ok=metrics['within_micro'] and (expected<.04 or travel>0.)
    result=dict(tip_travel_mm=travel,tip_requested_mm=expected,tip_cross_mm=cross,
                tip_error_mm=residual,tip_within=bool(ok))
    if micro:result['micro']=metrics
    return result

class AlignmentRepeated(Replan):
    """An already dispatched correction from the same measured pose."""
    repeat_alignment = True


class AlignmentHistory:
    """Reject a stalled correction or closed loop, never a productive microstep."""
    def __init__(self):
        self.rows = deque(maxlen=8)

    @staticmethod
    def sample(q, goal, cfg, context):
        tip = tip_pose(q, cfg)[0]
        end = tip_pose(goal, cfg)[0]
        return (np.array(q,copy=True), np.array(goal,copy=True), tip, end, context)

    def repeated(self, sample):
        q, goal, tip, end, context = sample
        epoch, face, angle = context
        for period, (old_q, old_goal, old_tip, old_end, old_context) in enumerate(reversed(self.rows),1):
            old_epoch, old_face, old_angle = old_context
            if (epoch == old_epoch and abs(angle-old_angle) < np.deg2rad(.5)
                    and np.linalg.norm(face-old_face) < .04
                    and np.max(abs(q-old_q)) < .05 and np.max(abs(goal-old_goal)) < .05
                    and np.linalg.norm(tip-old_tip) < .04 and np.linalg.norm(end-old_end) < .04):
                return period
        return 0


class ViewSearch:
    """One job's free-observation history. No route, motion or safety verdict is reused."""

    def __init__(self):
        self.scene = None
        self.center = None
        self.visited = []
        self.origin = None
        self.failed = set()

    def begin(self, identity, center, q, command, cfg, velocity):
        # Compare to the fixed start of this group, not the preceding noisy frame.
        if self.scene != identity or (center is not None and self.center is not None
                                     and np.linalg.norm(center-self.center)>8.):
            self.visited.clear()
            self.failed.clear()
            self.center = None
        self.scene = identity
        if self.center is None and center is not None:
            self.center = np.array(center, copy=True)
        origin = (q.tobytes(), command.tobytes(), tool_frame(cfg).tobytes(), velocity)
        if self.origin != origin:
            self.failed.clear()
            self.origin = origin

    @staticmethod
    def key(point, rotation, joint):
        return (np.asarray(point,dtype=float).tobytes(),
                np.asarray(rotation,dtype=float).tobytes(), bool(joint))

    def repeated(self, point, rotation):
        # Compare complete tool poses, not just height or wrist angles.
        # The tolerances are those used by the existing fine arrival check.
        return any(np.linalg.norm(point-p) <= .45 and
                   Rotation.from_matrix(rotation @ r.T).magnitude() <= np.deg2rad(.5)
                   for p,r in self.visited)

    def remember(self, point, rotation):
        if not self.repeated(point, rotation):
            self.visited.append((np.array(point,copy=True), np.array(rotation,copy=True)))

    def reject(self, key):
        if len(self.failed) < 512:
            self.failed.add(key)


class ViewsExhausted(Unreachable):
    """All available views were already sampled or failed at this same origin."""
    exhausted = True


class Cartesian:
    def __init__(self,io,op,cancel,cfg,feed,log):
        self.io,self.op,self.cancel,self.cfg,self.feed,self.log=io,op,cancel,cfg,feed,log
        self.watch=lambda:None
        self.clear_flight=False
        self.observation_only=False
        from .stable_view import ViewHistory
        self.views=ViewHistory()
        self.alignment_context=None
        self.corrections=AlignmentHistory()
        self.view_context=None
        self.search_views=ViewSearch()
        self.preinsert_views=ViewSearch()
        self.view_face=None
        self.wrist_anchor=None
        self.return_wrist=False
        self.last_tip_report=None
        self.dispatched=False
    def poll(self):
        if self.cancel.is_set():raise StopRequest("已暂停本轮，保持当前姿态")
    def read(self):
        self.poll()
        s,_=self.op.feedback(grip=True)
        from .departure import start_window
        with self.io.arm._lock:
            self.departing=start_window(s,self.io.arm,self.cfg) if getattr(getattr(self.io.arm,'_rt',None),'allow_departure',False) else None
            if self.wrist_anchor is not None:
                from .departure import wrist_window,needs_departure
                if wrist_window(s,self.io.arm,self.cfg,self.wrist_anchor) is not None:
                    self.departing='observing'
                elif needs_departure(qdeg(s)):
                    raise RuntimeError("腕部回限状态变化，请核对当前姿态")
        return healthy(s,modes=('cartesian',),moving=True,native_cartesian=True,departure=self.departing)
    def commanded_tip(self):
        with self.io.arm._lock:
            q=np.degrees(self.io.arm._q_cmd.copy())
        return tip_pose(q,self.cfg)[0]
    def go_view(self,spec):
        return self.go(None,None,1.35,view_goal=spec)

    def go(self,xyz,R,rate=1.,transit=False,options=None,*,free_alignment=False,axial=None,micro=None,withdraw=False,view_goal=None):
        self.dispatched=False
        self.clear_flight=False
        try:
            return self._execute(xyz,R,rate,transit,options,free_alignment,axial,micro,withdraw,view_goal)
        except Replan as exc:
            exc.dispatched=self.dispatched
            self.log('replan',reason=str(exc),dispatched=self.dispatched,withdraw=withdraw)
            raise
        finally:
            self.clear_flight=False

    def _execute(self,xyz,R,rate,transit,options,free_alignment,axial,micro,withdraw,view_goal):
        started=time.monotonic()
        s=self.read()
        q=qdeg(s)
        # Same unrounded origin as R8.6 _execute. q_cmd_deg is for display.
        with self.io.arm._lock:
            command=np.degrees(self.io.arm._q_cmd.copy())
        velocity=min(s['stream_cap'],.28*self.feed*rate)
        hover=getattr(self,'hover',None)
        face=self.view_face if self.view_face is not None else self.cfg.get('_live_face')
        high=bool(self.cfg.get('_servo_entry') and face is not None and not withdraw and axial is None and micro is None)
        if high:face=np.asarray(face,float)
        opening=None
        if self.departing:
            if not self.observation_only or (options is None and not self.return_wrist) or axial is not None or withdraw or view_goal is not None:
                raise Unreachable('启动边缘需要先进入高位观察区')
            opening=s['gripper']['opening']
        search=None
        if (self.view_context is not None and not self.return_wrist and opening is None
                and not withdraw and axial is None and micro is None and hover is None
                and not free_alignment and not getattr(self,'extracting',False)):
            context=self.view_context(view_goal)
            if context is not None:
                search=self.preinsert_views if view_goal is not None else self.search_views
                search.begin(*context,q,command,self.cfg,velocity)
                search.remember(*tip_pose(q,self.cfg))
        def solve_view(point, rotation, joint):
            key=None
            if search is not None:
                key=search.key(point,rotation,joint)
                if key in search.failed or search.repeated(point,rotation):
                    raise ViewsExhausted("当前取景已观察或在同一起点被拒绝")
            try:
                return plan(q,command,point,rotation,self.cfg,velocity,joint,
                            micro=micro if not joint else None,departure_opening=opening,
                            poll=self.poll)
            except Unreachable:
                if key is not None:
                    search.reject(key)
                raise

        if self.return_wrist:
            if opening is None or self.wrist_anchor is None:raise RuntimeError('腕部回限起点已变化')
            from .departure import wrist_route
            route,xyz,R=wrist_route(q,command,self.cfg,opening,velocity)
            transit=True
        elif view_goal is not None:
            from .approach_pose import route_to_view
            # Do not solve an identical, already rejected pre-insertion task
            # just because a timer elapsed. No positive result is ever reused.
            if search is not None:
                key=(view_goal.center.tobytes(), view_goal.normal.tobytes(),
                     view_goal.angle, view_goal.height, view_goal.depth, view_goal.confidence,
                     self.cfg.get("plug_twist_deg"), self.cfg.get("face_z_mm"))
                if key in search.failed:
                    raise ViewsExhausted("预插位姿和起点未变化，等待重新定位")
            try:
                route,xyz,R,count=route_to_view(view_goal,q,command,self.cfg,velocity,self.poll)
            except Unreachable:
                if search is not None:
                    search.reject(key)
                raise
            transit=route.kind=='MoveJ'
            self.log("preinsert_preview",choices=count,center=view_goal.center,depth=view_goal.depth,
                     hover=view_goal.height,mode=view_goal.confidence,xyz=xyz,axis=R[:,0])
        elif options is None:
            if search is not None:
                route=solve_view(np.array(xyz),R,transit)
            else:
                route=plan(q,command,np.array(xyz),R,self.cfg,velocity,transit,axial=axial,withdraw=withdraw,hover=hover is not None,poll=self.poll)
            if hover is not None and route is not None:hover.validate(route)
        else:
            viable=[]
            attempted=set()
            duplicates=failures=0
            for cost,point,rotation,free in options:
                self.poll()
                if viable and cost>min(v[0] for v in viable):break
                try:
                    if opening is not None and not free:continue
                    if search is not None:
                        key=search.key(point,rotation,free)
                        if key in attempted:
                            duplicates+=1
                            continue
                        attempted.add(key)
                    candidate=solve_view(point,rotation,free)
                except ViewsExhausted:
                    duplicates+=1
                    continue
                except Unreachable:
                    failures+=1
                    continue
                if candidate is None:continue
                if (not free and not withdraw and micro is None and not free_alignment
                    and axial is None and (self.cfg.get('_depth_recovery') or {}).get('source')=='verified_extraction'):
                    from .return_approach import glide
                    try:candidate=glide(candidate,self.cfg,self.log)
                    except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError):
                        self.log('return_path_unchanged')
                if self.observation_only and candidate.lowest_tip<self.cfg['face_z_mm']+27.:
                    if search is not None:
                        search.reject(key)
                        failures+=1
                    continue
                change=np.degrees(candidate.goal)-q
                if high and free and not self.views.allowed(q,q+change,point,face):
                    if search is not None:
                        duplicates+=1
                    continue
                score=route_score(cost,change,candidate.duration,free)
                if high and free:
                    from .view_recovery import wrist_cost
                    score+=12.*wrist_cost(candidate.samples[:,0])
                viable.append((score,point,rotation,candidate,free))
                if opening is not None or not free or (len(viable)>=2 and np.max(abs(change))<32) or len(viable)>=(6 if np.max(abs(change))>50 else 3):break
            if search is not None and (duplicates or failures):
                self.log('view_candidates',skipped=duplicates,unreachable=failures,viable=len(viable))
            if not viable:
                if search is not None and duplicates and not failures:
                    raise ViewsExhausted('没有新的可用取景姿态')
                raise Unreachable("正在重新测量插口方向并选择可达姿态")
            _,xyz,R,route,transit=min(viable,key=lambda v:v[0])
            if getattr(route,'regulated',None) is not None:
                lag,raw,final=route.regulated
                self.log('pending_reference',pending_mm=lag,original_mm=raw,requested_mm=final)
                xyz=tip_pose(np.degrees(route.goal),self.cfg)[0]
            if route.micro_step is not None:
                xyz=tip_pose(np.degrees(route.goal),self.cfg)[0]
                self.log("micro_reference",step=route.micro_step,goal=xyz)
            self.log("selected",choices=len(viable),axis=R[:,0],xyz=xyz)
            now=self.read()
            with self.io.arm._lock:
                current_command=np.degrees(self.io.arm._q_cmd.copy())
            if np.max(abs(qdeg(now)-q))>=.075 or np.max(abs(current_command-command))>1.e-8:
                raise Replan("从最新反馈重算")
            s=now
        if route is None:
            self.log("no_new_reference",axial=axial is not None,withdraw=withdraw,xyz=xyz)
            if axial is not None or withdraw:raise Replan("沿轴指令未产生新参考，复核实测位置")
            return
        self.poll()
        if getattr(route,"extra_ik",False):
            self.log("alternate_ik",xyz=xyz,goal_deg=np.degrees(route.goal))
        self.watch()
        if axial is not None and not withdraw and self.cfg.get('_lateral_monitor') is not None:
            route.compliance=self.cfg['_lateral_monitor']
            route.calibrated_tool=tool_frame(self.cfg)
            route.calibrated_offsets=OBS.copy()
            if self.cfg.get('_grasp_model') or self.cfg.get('_slow_entry'):
                initial=.54 if self.cfg.get('_slow_entry') else .66
                route.set_capture_clock(initial)
            from .stroke_posture import select_stroke
            original=route
            route=select_stroke(original,self.cfg,time.monotonic(),self.poll,self.log)
            if route is not original:
                self.poll()
                self.watch()
        if withdraw and axial is not None and getattr(self,'extract_monitor',None) is not None:
            from .stroke_posture import select_pull
            original=route
            route=select_pull(original,self.cfg,self.extract_monitor,time.monotonic(),self.poll,self.log)
            if route is not original:
                self.poll()
                self.watch()
        if free_alignment and options is not None and not transit:
            route.free_alignment=True
        if search is not None and search.repeated(*tip_pose(np.degrees(route.goal),self.cfg)):
            raise ViewsExhausted('该观察姿态已经到过，等待新的目标信息')
        if high and transit and not self.views.allowed(q,np.degrees(route.goal),xyz,face):
            raise Unreachable("本次取景将退回刚才的姿态")
        if high and transit:route.home_transfer=True
        correction = None
        if (self.alignment_context is not None and axial is None and not withdraw
                and not self.return_wrist and view_goal is None and opening is None):
            correction = self.corrections.sample(q, np.degrees(route.goal), self.cfg, self.alignment_context)
            period = self.corrections.repeated(correction)
            if period:
                self.log('alignment_repeat', period=period, current=correction[2], goal=correction[3])
                raise AlignmentRepeated('实测起点和对准目标都未变化，跳过重复动作')
        line_window=getattr(self,'line_window',None)
        if (line_window is not None and not transit and not withdraw and axial is None
                and hover is None and view_goal is None and opening is None
                and not self.observation_only and not self.return_wrist):
            from .line_approach import execute
            result=execute(self,line_window,route,q,command,velocity,rate,started,micro)
            if result is not None:
                if correction is not None and self.dispatched:
                    self.corrections.rows.append(correction)
                return result
        if not self.io.cartesian_trajectory(route):raise Replan("从最新实测位姿接续")
        self.dispatched=True
        if correction is not None:
            self.corrections.rows.append(correction)
        if high and transit:self.views.record(q,np.degrees(route.goal),xyz,face)
        face_z=max(float(self.cfg['face_z_mm']),float(self.cfg.get('_live_face',[0,0,0])[2]))
        self.clear_flight=bool(axial is None and not withdraw and route.micro_step is None
            and route.lowest_tip>=face_z+(27. if high and transit else 33.) and not getattr(self,'extracting',False))
        report={}
        try:
            sent=time.monotonic()
            initial_tip=tip_pose(q,self.cfg)[0]
            goal_tip=tip_pose(np.degrees(route.goal),self.cfg)[0]
            self.log('dispatch',controller=self.io.arm.config.cartesian_backend,kind=route.kind,velocity_rad_s=velocity,rate=rate,
                     axial_reference=axial is not None,withdraw=withdraw,free_alignment=bool(route.free_alignment),
                     xyz=xyz,q=q,goal=np.degrees(route.goal),duration=route.duration,planning_ms=(sent-started)*1000,
                     tip_before=initial_tip,tip_goal=goal_tip,peaks=route.peaks,
                     range_easing=route.range_easing,clear_flight=self.clear_flight,
                     interpolation='septic_C3' if getattr(route,'spline',None) and route.samples is route._spline_samples else 'quintic_C2',lateral_compliance=route.compliance is not None,
                     capture_clock=route.capture_clock,axial_posture=getattr(route,'axial_posture',None))
            self.poll()
            redirected=None
            def check_permit():
                if route.entry_rejected is not None:
                    from .insertion_guard import EntryRecheck,Blocked
                    gate=route.entry_gate
                    self.log('entry_guard_hold',reason=route.entry_rejected,elapsed=route.elapsed,
                             crossed=gate.crossed,allow_entry=gate.allow_entry)
                    if gate.crossed or gate.allow_entry:
                        raise Blocked('入孔过程中监测反馈超时')
                    exc=EntryRecheck(route.entry_rejected+'，在孔口之前重新观测')
                    exc.outside_window=route.entry_rejected in ('等待入口新帧超时','未取得连续新帧确认')
                    raise exc
            def poll():
                nonlocal redirected,brake_target,goal_tip
                self.poll()
                check_permit()
                if redirected is not None:return
                try:
                    self.watch()
                    if hover is not None:
                        updated=hover.update(route)
                        if updated is not None:
                            brake_target=np.degrees(route.goal)
                            goal_tip=updated
                except Replan as exc:
                    if not self.clear_flight:raise
                    redirected=exc
                    self._request_brake(route,exc)
            window=TipWindow()
            def read_landing():
                nonlocal stamps
                state=self.read()
                stamps=[j['stamp_ns'] for j in state['joints']]
                return state
            stamps=None
            def tip_ready(measured):
                return window.add(tip_pose(measured,self.cfg)[0],stamps)
            fine=hover is not None or route.micro_step is not None or axial is not None or withdraw or (not transit and np.linalg.norm(goal_tip-initial_tip)<18.)
            prefs=arrival.load()
            tol=arrival.Tolerance(min(prefs.position_mm,.45 if fine else 1.5),
                                  min(prefs.rotation_deg,.5 if fine else 1.5))
            brake_target=np.degrees(route.goal)
            arc_progress=None
            if (route.kind.startswith('MoveJ') and axial is None and not withdraw
                and not getattr(self,'extracting',False)
                and getattr(route,'lowest_tip',-np.inf)>=self.cfg['face_z_mm']+6.):
                from .high_recovery import MeasuredArc
                arc=MeasuredArc(route)
                def arc_progress(measured,ticks,now):
                    if redirected is not None or not arc.enabled:return False
                    bus=getattr(self.io.arm,'_bus',None)
                    if bus is None or not hasattr(bus,'feedback_clock_ns'):return False
                    return arc.advance(measured,ticks,now,native_ns=bus.feedback_clock_ns())
            final=arrived(self.op.planner,read_landing if fine else self.read,brake_target,
                since=[j['stamp_ns'] for j in s['joints']],timeout=route.duration+12.,
                poll=poll,report=report,observe_settled=True,poll_interval=.012,tolerance=tol,
                ready=tip_ready if fine else None,live_goal=lambda:brake_target if redirected is None else self._brake_target,
                replan_paced_stall=bool(self.cfg.get('_servo_entry') and not withdraw and axial is None
                    and hover is None and not self.departing and route.lowest_tip>=face_z+12.),
                arc_progress=arc_progress)
            check_permit()
            if redirected is not None:
                self.log('redirect_ready',reason=str(redirected),q=qdeg(final))
                raise redirected
            landed=tip_pose(qdeg(final),self.cfg)[0]
            report.update(controller_within=report.get('within'),move_s=time.monotonic()-sent,
                blocked_ticks=route.blocked_count,measured_deg=qdeg(final),
                compliant_ticks=route.compliant_ticks,peak_relief_nm=route.peak_relief,
                capture_feed=route.capture_started,progressive_feed=route.max_capture_fraction,
                command_deg=[j['q_cmd_deg'] for j in final['joints']],
                command_stationary=not final.get('cartesian_trajectory_active'))
            if fine:
                step=route.micro_step if route.micro_step is not None else (
                    np.asarray(xyz)-initial_tip if axial is not None else goal_tip-initial_tip)
                report.update(tip_receipt(initial_tip,landed,step,axial=axial,micro=route.micro_step is not None))
                report["within"]=bool(report['tip_within'] and report['rotation_deg']<=tol.rotation_deg)
                report["arrival_check"]="tip_reached" if report["within"] else "tip_reobserve"
            else:
                report.update(tip_error_mm=float(np.linalg.norm(landed-goal_tip)))
            if route.micro_step is not None and micro is not None and getattr(micro,'basis',None) is not None:
                report['axis_request_mm']=micro.basis.T@route.micro_step
                report['axis_actual_mm']=micro.basis.T@(landed-initial_tip)
                report['axis_error_mm']=report['axis_actual_mm']-report['axis_request_mm']
                report['axis_lock']=micro.lock
            self.last_tip_report=report
            if search is not None:
                search.remember(*tip_pose(qdeg(final),self.cfg))
                if report.get('within'):
                    search.remember(*tip_pose(np.degrees(route.goal),self.cfg))
            self.log('receipt',actual=landed,report=report)
            return report
        except BaseException as exc:
            if isinstance(exc,Replan) and self.clear_flight and route.done:
                raise
            self.io.arm.cancel_cartesian_trajectory()
            if not self.io.arm._stop_unconfirmed and self.io.arm.mode.value=='cartesian':
                hold_measured(self.io.arm)
            self.log('route_interrupted',reason=str(exc),stage='withdraw' if withdraw else 'axial' if axial is not None else 'approach')
            if isinstance(exc,TimeoutError):
                self.read()
                self.log('paced_stall',reason=str(exc),ticks=route.blocked_count,elapsed=route.elapsed,
                         seconds=route.duration,axis=report.get('pace_blocked_joint'),fraction=report.get('pace_fraction'))
                raise Replan("重新观察实际落点") from exc
            raise

    def _request_brake(self,route,reason):
        """Only for visual redirects above the workpiece, never for a safety stop."""
        arm=self.io.arm
        previous=route.duration
        proposal=route.brake_suffix()
        applied=False
        if getattr(route,'departing',False):proposal=None
        if proposal is not None:
            index,ref,_=proposal
            try:
                verify_paper_trace(np.degrees(ref[index:,0]),'USB-C 视觉改道')
            except RuntimeError:proposal=None
        self.poll()
        with arm._lock:
            if (arm._cartesian_trajectory is route and proposal is not None and
                    route.install_brake(proposal)):
                target=arm.kin.fk(route.goal)
                arm._cart_pos=target.position.copy()
                arm._cart_rot=target.rotation.copy()
                applied=True
        self._brake_target=np.degrees(route.goal)
        self.log('visual_deceleration',reason=str(reason),retimed=applied,
                 original_duration=previous,new_duration=route.duration,elapsed=route.elapsed)
