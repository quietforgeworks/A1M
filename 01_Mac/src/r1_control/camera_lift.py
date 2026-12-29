"""Plan the first, upward-only acquisition leg of an empty-hand board survey.

No motor or camera interface. The caller owns departure permission, verifies
the measured empty hand and rechecks the origin before committing one route.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation
from model import LOW,HIGH,sigma
from transfer import OBS
from . import initial_pose as transfer
from .r1line.core import Model,rotation_error
from .rev123_path import RobotunePath
from .usbc.cartesian import plan,Unreachable
from .usbc.departure import needs_departure
from .usbc.geometry_usb import profile


def _poll(cancelled):
    if cancelled():raise InterruptedError('桌面巡拍已取消')


def _check_start(a,c,permission):
    need=any(needs_departure(np.degrees(v)) for v in (a,c))
    if need and not (isinstance(permission,(bool,np.bool_)) and permission):
        raise RuntimeError('尚未取得腕部向内回限许可')
    for q in (a,c):
        raw=np.degrees(q)
        if np.min(np.minimum(raw-LOW,HIGH-raw))<=2.05:
            raise RuntimeError('实测关节或保持指令接近物理限位')
        corrected=raw+np.degrees(OBS)
        margin=np.minimum(corrected-LOW,HIGH-corrected)
        if min(sigma(q),sigma(q+OBS))<=.029:
            raise RuntimeError('当前姿态接近奇异位')
        if need and (np.min(np.delete(margin,5))<=2.05 or margin[5]<=0.
                     or raw[5]>-34. or np.max(abs(a-c))>np.deg2rad(.75)):
            raise RuntimeError('当前起点不属于可向内恢复的腕部窗口')
    return need


def _wrist(a,c,opening,cap,model,height,penalty,cancelled):
    # Keep translation as a hard equality. The wrist is redundant only
    # until J6 is prescribed; minimize the remaining tilt in the nullspace
    # of the translational Jacobian. No independent wrist twist at low Z.
    target=np.deg2rad(LOW[5]+4.)-OBS[5]
    if not 0.<target-c[5]<np.deg2rad(7.):raise ValueError('腕部回限方向无效')
    origin,R,_=model.fk(c)
    if origin[2]<profile()['face_z_mm']+8. or height<=origin[2]:
        raise ValueError('低位腕部恢复缺少向上净空')
    idx=[0,1,2,3,4,6]
    u=np.linspace(0.,1.,33)
    knots=[c.copy()]
    cur=c.copy()
    for fraction in u[1:]:
        _poll(cancelled)
        cur[5]=c[5]+fraction*(target-c[5])
        for _ in range(4):
            p,current,J=model.fk(cur)
            desired=origin+[0.,0.,fraction*(height-origin[2])]
            A=J[:3,idx];C=J[3:,idx]
            pinv=np.linalg.pinv(A)
            linear=pinv@(desired-p)
            null=np.eye(6)-pinv@A
            extra=np.linalg.solve(np.eye(6)*penalty+null@C.T@C@null,
                                  null@C.T@(rotation_error(R,current)-C@linear))
            step=linear+null@extra
            if np.max(abs(step))>.05:raise ValueError('腕部回限步长不连续')
            cur[idx]+=step
        model.check(cur)
        knots.append(cur.copy())
    t=np.linspace(0.,1.,161)
    nodes=CubicSpline(u,knots)(t**3*(10.-15.*t+6.*t*t))
    if np.max(abs(nodes-c))>np.deg2rad(20.):raise ValueError('低位转腕幅度过大')
    route=RobotunePath(nodes,a,min(cap,.10),'MoveJ',protect=True,minimum=1.,
                        departure_opening=opening)
    route.wrist_exit=True
    return route


def _checked(route,opening,depart,cancelled):
    if route is None:raise ValueError('未生成上升轨迹')
    tool=transfer.tool_frame(profile())
    core=transfer.geometry_core()
    for trace in route.validation_paths():
        _poll(cancelled)
        path=np.radians(trace)
        if len(path)<len(route.samples):
            path=np.vstack((path,route.samples[len(path):,0]))
        if depart and np.min(np.diff(path[:,5]))<-1.e-8:
            raise ValueError('腕部回限必须连续向内')
        transfer._clear(path,opening,departure=depart,vertical=True)
        for offset in (np.zeros(7),OBS):
            _poll(cancelled)
            pose=core.batch_fk(path,offset,tool)
            rotations=pose[:,3:].reshape(-1,3,3).transpose(0,2,1)
            angle=Rotation.from_matrix(rotations@rotations[0].T).magnitude()
            if np.max(angle)>np.deg2rad(10.):
                raise ValueError('低位姿态变化过大')
    _poll(cancelled)
    route.home_transfer=True
    return route


def lift(actual_rad,cmd_rad,opening,cap,*,departure=False,cancelled=lambda:False):
    """Return one validated leg, or None at a high, ordinary observation pose."""
    _poll(cancelled)
    a=np.asarray(actual_rad,float);c=np.asarray(cmd_rad,float)
    if (a.shape!=(7,) or c.shape!=(7,) or not np.isfinite([a,c]).all()
        or not np.isfinite([opening,cap]).all() or not 0.<=opening<=1.
        or cap<=.005 or np.max(abs(a-c))>np.deg2rad(2.)):
        raise ValueError('巡拍起点、开度或限速无效')
    need=_check_start(a,c,departure)
    cfg=profile()
    model=Model(tip=[cfg[k] for k in ('tip_mm','tip_side_mm','tip_cross_mm')],obs=OBS)
    p,R,_=model.fk(c)
    low=min(p[2],model.fk(a)[0][2])
    if low>=115. and not need:return None
    if low<35. or (need and low<cfg['face_z_mm']+8.):
        raise RuntimeError('巡拍起点过低，请核对空爪及桌面净空')
    last=None
    for arg in ((4.,6.,9.,2.) if need else (132.,129.,125.)):
        _poll(cancelled)
        try:
            if need:route=_wrist(a,c,opening,cap,model,125.,arg,cancelled)
            else:
                goal=p.copy();goal[2]=arg
                route=plan(np.degrees(a),np.degrees(c),goal,R,cfg,min(cap,.24))
            return _checked(route,opening,need,cancelled)
        except (Unreachable,ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
            last=exc
    raise RuntimeError('巡拍起升未通过整臂路径检查 · '+str(last)) from last
