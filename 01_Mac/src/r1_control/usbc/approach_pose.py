"""Select a reachable pre-insertion pose from a paired wrist observation.

The target at full depth is tested in IK only. Hardware receives one path to
a clear viewing height. Entry, loading and release remain separate decisions.
"""
from __future__ import annotations
from dataclasses import dataclass
import math,time
import numpy as np
from scipy.spatial.transform import Rotation
from transfer import OBS
from .path_safety import verify_usb_trace as verify_paper_trace
from ..rev123_path import geometry_core,transform
from .geometry_usb import tip_pose,delta
from .alignment import axes
from .plug_axis import plug_rotation,hand_rotation,local_rotation

# These are starting guesses for a redundant 7-DOF optimisation. They are
# never used as positions, waypoints, limits or empirical pixel corrections.
_GUESSES=np.deg2rad(np.array([
 [10,105,15,82,-87,8,-68], [5,104,12,81,-101,36,-64],
 [37,110,45,81,-59,-16,-65], [56,127,84,79,-40,-31,-76],
 [125,58,108,78,70,31,69], [120,47,96,79,43,-30,76],
 [145,45,105,91,42,-23,78], [7,104,13,80,86,-13,63],
 [36,110,47,82,120,36,62], [66,129,94,83,-30,-36,-80],
 [92,85,112,86,37,12,58],[18,108,10,95,-82,-5,-77],
 [60,122,78,82,-48,-23,-71], [134,64,118,80,78,30,65],
 [110,35,78,82,28,-34,82], [-31,89,-5,82,65,22,79],
 [52,135,91,67,-28,-35,-77],[118,41,75,66,30,-34,82]],float))
MARGIN=np.deg2rad(2.65)

@dataclass(frozen=True)
class ViewGoal:
    center:np.ndarray
    normal:np.ndarray
    angle:float
    height:float
    depth:float
    confidence:str

def choose_view(target,tip,rotation,cfg,confirmed,face=None):
    """Use the normal supported by multiple views, or approach upright.
    An uncertain tilted quadrilateral cannot define the final insertion axis.
    """
    a=axes(target)
    normal=np.array(cfg.get('_plane_normal',[0.,0.,1.]),float)
    normal/=max(1.e-8,np.linalg.norm(normal))
    if normal[2]<.95:normal=np.array([0.,0.,1.])
    center=np.array(target.xyz,float)
    if not np.isfinite(center).all() or abs(center[2]-cfg['face_z_mm'])>18:return None
    # A conservative stand-off when a single oblique view understates height.
    close=bool(confirmed and a[:,2]@normal>.996 and abs(center[2]-cfg['face_z_mm'])<7.)
    base=float(cfg['face_z_mm'])
    center[2]=max(center[2],base)
    height=8.5 if close else 13.
    if face is not None and (getattr(face,'inferred',False) or getattr(face,'radius',0.)>.55):
        height=max(18.,height)
    if abs(a[2,2])<.94:height=max(18.,height)
    if np.linalg.norm(tip[:2]-center[:2])>95.:height=max(19.,height)
    return ViewGoal(center,normal,float(target.angle),height,float(cfg['seat_depth_mm']),
                    'multiview' if close else 'upright_observation')

def pose_rotation(spec,r,flip):
    n=spec.normal
    z=np.array([np.cos(spec.angle),np.sin(spec.angle),0.])
    z-=n*(z@n)
    z/=np.linalg.norm(z)
    if bool(z@r[:,2]<0)!=flip:z=-z
    return np.column_stack([-n,np.cross(z,-n),z])

def redundant_seeds(q,xyz):
    # Compensate the solver's shoulder seed for the target bearing. Keep
    # both mirror choices for a USB-C connector and prioritise the live arm.
    a=np.arctan2(xyz[0],-xyz[1])
    guesses=_GUESSES.copy()
    guesses[:,0]-=a
    order=np.argsort(np.linalg.norm(guesses-q,axis=1))
    return np.vstack([q,guesses[order]])

def pose_at(pose,R):
    return transform((pose-[0.,0.,26.])*.001,R)

def _branch_seeds(command,measured,center):
    """Explore the measured elbow and adjacent redundant wrist solutions.

    Seeds are numerical guesses only. Neither they nor the intermediate
    poses are dispatched. Every accepted branch still has both exact endpoints.
    """
    limits=geometry_core().params()
    lo=limits['lo']+MARGIN+np.maximum(-OBS,0.)
    hi=limits['hi']-MARGIN-np.maximum(OBS,0.)
    base=redundant_seeds(command,center)
    bearing=math.atan2(center[0],-center[1])
    shifted=_GUESSES.copy()
    shifted[:,0]+=bearing
    # Keep the measured and commanded vectors separate and inspect two
    # opposing redundant starts for the nearest numerical hypotheses.
    change=np.deg2rad([14.,-6.,12.,0.,11.,-7.,8.])
    seeds=np.vstack([measured,base,shifted,base[:7]+change,base[:7]-change])
    return np.clip(seeds,lo,hi)


def solutions(spec,q,command,cfg,cap,poll):
    """Search in both directions and rank by travel and wrist loading."""
    from .cartesian import tool_frame
    from .view_recovery import wrist_cost
    engine=geometry_core()
    tool=tool_frame(cfg)
    q0=np.radians(command)
    meas=np.radians(q)
    _,r=tip_pose(q,cfg)
    seeds=_branch_seeds(q0,meas,spec.center)
    limits=engine.params()
    speed=np.minimum(cap,limits['joint_vel'])
    lo=limits['lo']+np.maximum(-OBS,0.)
    hi=limits['hi']-np.maximum(OBS,0.)
    result=[]
    n=spec.normal
    hover=spec.center+n*spec.height
    final=spec.center-n*spec.depth
    for flip in (False,True):
        R=hand_rotation(pose_rotation(spec,plug_rotation(r,cfg),flip),cfg)
        seat_goal=pose_at(final,R);pre_goal=pose_at(hover,R)
        known=[]
        for reverse in (False,True):
            poll()
            first,second=(pre_goal,seat_goal) if reverse else (seat_goal,pre_goal)
            solved=engine.branches(seeds,OBS,tool,first,second,MARGIN,True)
            for solution in solved[np.isfinite(solved).all(axis=1)]:
                end,pre=(solution[7:],solution[:7]) if reverse else (solution[:7],solution[7:])
                if np.max(abs(end-pre))>.5:continue
                both=np.r_[pre,end]
                if known and np.min(np.max(abs(both-np.asarray(known)),axis=1))<.018:continue
                known.append(both)
                change=abs(pre-q0)
                # The command can be preloaded. Estimate both command and
                # measured paths instead of assuming identical initial poses.
                risk=wrist_cost(np.vstack([np.linspace(q0,pre,13),np.linspace(meas,pre,13),
                                           np.linspace(pre,end,9)]))
                reserve=min(np.min(np.minimum(v-lo,hi-v)) for v in (end,pre))
                cost=float(np.max(change/speed)+.16*np.linalg.norm(change)+.14*change[6]
                           +.04*flip+.10*max(0.,.14-reserve)/.10+2.25*risk)
                result.append((cost,pre.copy(),end.copy(),R,hover))
    return sorted(result,key=lambda t:t[0])

def raise_knot(seed,z,cfg):
    """Minimum-displacement height constraint; free rotation only in open space."""
    from model import fk
    limits=geometry_core().params()
    q=seed.copy()
    m=math.radians(2.12)
    lo=limits['lo']+m+np.maximum(-OBS,0.)
    hi=limits['hi']-m-np.maximum(OBS,0.)
    for _ in range(5):
        x,R,J=fk(q+OBS,cfg['tip_mm'],True)
        extra=R[:,1]*cfg['tip_side_mm']+R[:,2]*cfg['tip_cross_mm']
        J[:3]+=np.cross(J[3:].T,extra).T
        dz=z-(x+extra)[2]
        if abs(dz)<.015:return q
        reg=J[:2].T@J[:2]+(110.**2)*(J[3:].T@J[3:])+(46.**2)*np.eye(7)
        move=np.linalg.solve(reg,J[2])
        den=float(move@J[2])
        if den<1.e-6:break
        q=np.clip(q+move*(dz/den),lo,hi)
    if abs(dz)>.5:raise ValueError("抬高路径不可达")
    return q

def lifted_route(spec,q,command,pre,R,hover,cfg,cap,poll):
    """Resolve a clearance violation with one continuous elevated path.
    No movement is dispatched while computing or validating these samples.
    """
    from scipy.interpolate import make_interp_spline
    from .cartesian import tool_frame,Unreachable
    from ..rev123_path import RobotunePath,DT
    core=geometry_core()
    tool=tool_frame(cfg)
    q0=np.radians(command)
    p0,r0=tip_pose(command,cfg)
    arc=Rotation.from_matrix(R@r0.T).as_rotvec()
    if min(p0[2],hover[2])<=cfg['face_z_mm']+6.:return None
    joint_delta=abs(pre-q0)
    # Robotune's synchronised jerk-limited clock, with IK at branch-biased
    # intermediate poses. Preserve both endpoints and avoid stopping mid-path.
    profile=core.joint(q0,pre,cap,.32)
    main=int(np.argmax(joint_delta))
    if joint_delta[main]<1.e-7:return None
    phase=np.clip((profile[:,main]-q0[main])/(pre[main]-q0[main]),0.,1.)
    phase[0]=0.;phase[-1]=1.
    knots=np.linspace(0.,1.,17)
    # Try a smooth quadratic elbow lift first: one free-space height solve
    # over the whole command instead of letting sixteen clipped IK knots
    # inject high joint jerk. Recheck the actual curve after retiming.
    for extra in (16.,26.,36.):
        poll()
        seed=(q0+pre)*.5
        z=max(.5*(p0[2]+hover[2])+extra,spec.center[2]+35.)
        try:
            bend=raise_knot(seed,z,cfg)-seed
            if np.max(abs(bend))>.38:continue
            qpoints=profile+np.outer(4.*phase*(1.-phase),bend)
            points=core.batch_fk(qpoints,OBS,tool)[:,:3]*1000.+[0.,0.,26.]
            if points[:,2].min()<cfg['face_z_mm']+6.:continue
            ranges=np.linalg.norm(points-spec.center,axis=1)
            route=RobotunePath(qpoints,np.radians(q),cap,'MoveJ/arc',protect=True,distances=ranges)
            route.lowest_tip=min(float(points[:,2].min()),float(tip_pose(q,cfg)[0][2]))
            if route.duration>max(5.,2.2*len(profile)*DT):continue
            for trace in route.validation_paths():verify_paper_trace(trace,'抬肘接近预插位')
            if route_clear(route,spec,cfg,tool):return route
        except (ValueError,RuntimeError):continue
    for height,interpolate in ((18.,None),(36.,None),(18.,True),(30.,False),(13.,False)):
        mid=[]
        for u in knots[1:-1]:
            poll()
            plan_seed=(1.-u)*q0+u*pre
            base=core.fk(plan_seed+OBS,tool)
            pos=(1.-u)*p0+u*hover
            pos[2]+=4.*u*(1.-u)*height
            if interpolate:
                rotation=Rotation.from_rotvec(arc*u).as_matrix()@r0
            else:
                rotation=base[:3,:3]
                pos[:2]=.6*pos[:2]+.4*base[:2,3]*1000.
            try:
                if interpolate is None:middle=raise_knot(plan_seed,pos[2],cfg)
                else:middle=core.solve(plan_seed,OBS,tool,pose_at(pos,rotation),np.deg2rad(2.16))
            except (ValueError,RuntimeError):break
            if np.max(abs(middle-plan_seed))>.53:break
            mid.append(middle)
        if len(mid)!=len(knots)-2:continue
        qpoints=make_interp_spline(knots,np.vstack([q0,*mid,pre]),k=5)(phase)
        qpoints[0]=q0;qpoints[-1]=pre
        points=core.batch_fk(qpoints,OBS,tool)[:,:3]*1000.+[0.,0.,26.]
        ranges=np.linalg.norm(points-spec.center,axis=1)
        try:
            route=RobotunePath(qpoints,np.radians(q),cap,'MoveL/arc',protect=True,distances=ranges)
            route.lowest_tip=min(float(points[:,2].min()),float(tip_pose(q,cfg)[0][2]))
            if route.duration>max(6.,3.*len(profile)*DT):continue
            for trace in route.validation_paths():verify_paper_trace(trace,'沿弧靠近')
            if route_clear(route,spec,cfg,tool):return route
        except (ValueError,RuntimeError):continue
    return None

def route_to_view(spec,q,command,cfg,cap,poll=lambda:None):
    from .cartesian import plan,Unreachable,tool_frame
    engine=geometry_core()
    tool=tool_frame(cfg)
    candidates=solutions(spec,q,command,cfg,cap,poll)
    # A noticeable measured following difference can change which elbow
    # posture will track best. Retain all preflight and exit checks.
    lag=np.max(abs(np.radians(np.asarray(command)-q)))
    if lag<.009 and (lag>.00025 or (spec.height>=18. and spec.confidence in ('multiview','upright_observation'))):
        from .stroke_posture import rank_views
        candidates=rank_views(candidates,command,tool,spec,cap,poll)
    from .exit_pose import rank
    candidates=rank(candidates,engine,tool,spec,cfg)
    origin,r=tip_pose(q,cfg)
    reasons=[]
    for score,pre,end,R,hover in candidates[:9]:
        poll()
        # Verify an actual axial MoveL preview at the target. It is never
        # committed to the arm, even if it would fit all feedback tolerances.
        try:
            check=engine.line(pre,OBS,tool,pose_at(spec.center-spec.normal*spec.depth,R),
                              MARGIN,min(cap,.14),.035,.50,.15)
            verify_paper_trace(np.degrees(check),'插入可达性预览')
            if np.max(abs(check[-1]-end))>.15:continue
            # For a small local turn prefer a Cartesian straight line. For
            # a different elbow branch, validate the entire synchronised move.
            local=(Rotation.from_matrix(R@r.T).magnitude()<.17 and
                   np.linalg.norm(origin-hover)<65 and np.max(abs(np.radians(q)-pre))<.5)
            for use_joint in ((False,True) if local else (True,)):
                try:
                    route=plan(q,command,hover,R,cfg,cap,use_joint,branch=pre if use_joint else None)
                    if route is None:continue
                    # Even a slightly different shoulder solution may have
                    # enough room to reach the viewing pose but not to insert.
                    if not use_joint and np.max(abs(route.goal-pre))>.015:
                        probe=engine.line(route.goal,OBS,tool,pose_at(spec.center-spec.normal*spec.depth,R),
                                            MARGIN,min(cap,.14),.035,.50,.15)
                        verify_paper_trace(np.degrees(probe),'入孔分支复核')
                    if not route_clear(route,spec,cfg,tool):
                        if not use_joint:continue
                        route=lifted_route(spec,q,command,pre,R,hover,cfg,cap,poll)
                        if route is None:continue
                    return route,hover,R,len(candidates)
                except (Unreachable,ValueError,RuntimeError) as exc:reasons.append(str(exc))
        except (ValueError,RuntimeError) as exc:reasons.append(str(exc))
    from .branch_recovery import alternative
    extra=alternative(spec,q,command,cfg,cap,poll,candidates)
    poll()
    if extra is not None:return extra
    raise Unreachable("当前角度无可连续入孔的身位"+(' · '+reasons[-1][:48] if reasons else ''))

def route_clear(route,spec,cfg,tool):
    # A joint-space interpolation can sag under the rim even if its endpoints
    # are clear. Test tip height and approach angle at every reference sample.
    c=geometry_core()
    poses=c.batch_fk(route.samples[:,0],OBS,tool)
    pts=poses[:,:3]*1000.+[0.,0.,26.]
    delta_p=pts-spec.center
    gaps=delta_p@spec.normal
    lateral=np.linalg.norm(delta_p-np.outer(gaps,spec.normal),axis=1)
    tilt=-((poses[:,3:].reshape(-1,3,3).transpose(0,2,1)@local_rotation(cfg)[:,0])@spec.normal)
    if np.any(pts[:,2]<cfg['face_z_mm']+6.) or np.any(gaps<6.):return False
    if np.any((gaps<12.) & ((lateral>7.) | (tilt<.985))):return False
    if np.any((gaps<18.) & ((lateral>24.) | (tilt<.93))):return False
    # A large change must not take an unobserved shortcut through the tray
    # or a folded wrist. Use the existing workbench collision hulls.
    if np.max(abs(route.goal-route.start))>.65:
        from clearance import sweep, ENV
        path=route.samples[:,0]
        for bias in (np.zeros(7),OBS):
            distances=sweep(path+bias,6.,stride=max(1,len(path)//60),env={k:ENV[k] for k in ('desk','left')})
            if any(distances[k][0]<=v for k,v in [('desk',8.),('left',30.),('self',7.),('shoulder',4.)]):
                return False
    return True

def _same_view(blocked,center,angle):
    # A 180-degree mark permutation is the same physical connector.
    return (blocked is not None and np.linalg.norm(center[:2]-blocked['xy'])<13.
            and abs(delta(angle,blocked['angle']))<math.radians(8.))


def _wait_view(job):
    job.status("等待可达姿态","保持高位自动复测，可小幅转动或移动充电器",.48)
    return True


def _failed_view(job,spec,p,r,exc):
    """One bounded change of viewpoint, then re-solve on new observations.

    Repeating a large wrist turn cannot make an infeasible mating pose
    reachable. Keep observing while stationary, including after user motion.
    """
    from .cartesian_guidance import controller
    from .cartesian import Unreachable
    from .view_recovery import recovery_options
    old=getattr(job,'_blocked_view',None)
    if not _same_view(old,spec.center,spec.angle):
        old=dict(xy=spec.center[:2].copy(),angle=spec.angle,count=0,looked=False)
        job._blocked_view=old
    old['count']+=1
    old['retry_s']=time.monotonic()+(.24 if old['count']==1 else .85)
    job.log('preinsert_unreachable',reason=str(exc),center=spec.center,angle=spec.angle,
            retries=old['count'],height=spec.height,normal=spec.normal)
    # Permit a single short, orientation-preserving parallax observation
    # only in free space. Do not infer clearance from a stale lateral view.
    if old['count']==2 and not old['looked']:
        old['looked']=True
        clear=min(p[2],job.arm.commanded_tip()[2])-max(spec.center[2],job.cfg['face_z_mm'])
        if clear>=19. and job.grip_ready() and job.free_observation():
            opts=[(float(i),p+np.array([0.,0.,h]),r,False) for i,h in enumerate((9.,6.))]
            try:
                ranked=recovery_options(job,p,r,opts)
                if ranked:
                    job.status("高位复测","小幅抬高，重新确认端面和可达身位",.49)
                    job.arm.go(None,None,.85,options=ranked)
                    controller(job).reset()
                    job.entry_stamp=job.approach_sample=None
                    old['retry_s']=time.monotonic()+.10
                    return True
            except Unreachable:pass
    return _wait_view(job)


def try_approach(job,p,r,target):
    """Only a fresh unobstructed wrist view can authorise this non-contact leg."""
    from .cartesian_guidance import controller
    if (not hasattr(job.arm,'go_view') or not job.free_observation() or job.edge_mode
            or job.effort is None):return False
    old=getattr(job,'_blocked_view',None)
    repeat=_same_view(old,target.xyz,target.angle)
    if old is not None and not repeat:job._blocked_view=None
    if repeat and time.monotonic()<old['retry_s']:return _wait_view(job)
    shot=job.tr.latest
    f=getattr(shot,'face',None)
    if (not target.slot or not f or not f.slot or getattr(f,'recenter_only',False)
        or getattr(f,'measured_marks',0)<3 or getattr(f,'radius',1.)>.75
        or not 0<=shot.wrist.age<.23 or (shot.seat is not None and
           (shot.seat.obstructed or shot.seat.entering or shot.seat.seated))
        or not job.grip_ready()):
        return _wait_view(job) if repeat else False
    spec=choose_view(target,p,r,job.cfg,job.confirmed_approach,f)
    if spec is None:return _wait_view(job) if repeat else False
    h=(p-spec.center)@spec.normal
    shift=np.linalg.norm(p[:2]-spec.center[:2])
    turn=abs(delta(np.arctan2(r[1,2],r[0,2]),target.angle))
    if h<max(spec.height+4.,19.) or (h<28. and shift<3. and turn<.06):
        return False
    prior=getattr(job,'preinsert_attempt',None)
    if not repeat and prior is not None and np.linalg.norm(prior[0]-spec.center)<6. and abs(delta(prior[1],spec.angle))<.14:
        if h<prior[2]+6.:return False
    job.preinsert_attempt=(spec.center.copy(),spec.angle,spec.height)
    if not repeat:job.status("直达预插位置","同一身位预检至孔底，先停在端面上方复测",.51)
    try:
        job.arm.go_view(spec)
    except Exception as exc:
        from .cartesian import Unreachable
        if not isinstance(exc,Unreachable):raise
        return _failed_view(job,spec,p,r,exc)
    job._blocked_view=None
    controller(job).reset()
    job.entry_stamp=job.approach_sample=None
    job.near=True
    return True
