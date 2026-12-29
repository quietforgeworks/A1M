"""Faster shadow forecast for the marker, with the original Pink bound fallback."""
import ctypes
from functools import lru_cache
import math
from pathlib import Path

import numpy as np
import pinocchio as pin

from .cartesian_pacing import CannotRoute, pose_match, predict_native_leg


@lru_cache(maxsize=1)
def _native_solver():
    path = Path(__file__).with_name("marker_forecast.dylib")
    try:
        library=ctypes.CDLL(str(path))
    except OSError:
        return None
    solve=library.marker_forecast_native
    array=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    callback=ctypes.CFUNCTYPE(ctypes.c_int)
    solve.argtypes=[array]*10+[ctypes.c_int,callback,array]
    solve.restype=ctypes.c_int
    return solve,callback


def native_marker_leg(kin,start,reference,*,rate,peak,floor_m,timeout,poll):
    backend=_native_solver()
    if backend is None:
        return None
    model=kin._pink_model
    if kin.solver!="daqp" or kin._config_limit.config_limit_gain!=.5:
        return None
    definitions={"JointModelRX":[1.,0.,0.],"JointModelRY":[0.,1.,0.],"JointModelRZ":[0.,0.,1.]}
    axes=[]
    for i,joint in enumerate(list(model.joints)[1:],1):
        if joint.nq!=1 or joint.nv!=1 or model.parents[i]!=i-1:
            return None
        name=joint.shortname()
        if name=="JointModelRevoluteUnaligned":
            axes.append(joint.extract().axis)
        elif name in definitions:
            axes.append(definitions[name])
        else:
            return None
    frame=model.frames[model.getFrameId("tcp")]
    if frame.parentJoint!=7 or len(axes)!=7:
        return None
    target=kin.fk(np.radians(reference))
    pack=lambda r,p:np.r_[np.asarray(r).ravel(),p]
    chain=np.array([pack(p.rotation,p.translation) for p in
                    (*list(model.jointPlacements)[1:],frame.placement)])
    dest=pack(kin._R_bw@target.rotation,kin._R_bw@target.position)
    params=np.array([peak/rate,floor_m,kin.default_damping,kin.default_posture_cost**2,
                     kin.default_position_cost,kin.default_orientation_cost])
    n=min(16000,math.ceil(timeout*rate))
    trace=np.empty((n,7))
    errors=[]
    solve,callback=backend

    @callback
    def interrupted():
        try:
            poll()
            return 0
        except BaseException as error:
            errors.append(error)
            return 1

    count=solve(chain,np.asarray(axes,dtype=float),np.radians(start),dest,
                kin.lower_limits+np.radians(2.),kin.upper_limits-np.radians(2.),
                kin.soft_lower_limits,kin.soft_upper_limits,kin.posture_ref,params,
                n,interrupted,trace)
    if errors:
        raise errors[0]
    if count>0:
        result=np.degrees(trace[:count])
        if not pose_match(kin,result[-1],reference,check_branch=False):
            return None
        return target,result
    return None


def forecast_marker_leg(kin, start, reference, *, rate, peak, floor_m, timeout, poll):
    """Evaluate the same Pink objective and avoid a QP when no bound is active."""
    native=native_marker_leg(kin,start,reference,rate=rate,peak=peak,
                             floor_m=floor_m,timeout=timeout,poll=poll)
    if native is not None:
        return native
    model = kin._pink_model
    data = kin._pink_data
    # The closed form below assumes seven scalar revolute joints, as in R1.
    if (kin.solver != "daqp" or any(j.nq != 1 or j.nv != 1 for j in list(model.joints)[1:])
            or kin._config_limit.config_limit_gain != .5):
        return predict_native_leg(kin,start,reference,rate=rate,peak=peak,
                                  floor_m=floor_m,timeout=timeout,poll=poll)
    lo, hi = np.degrees(kin.lower_limits)+2., np.degrees(kin.upper_limits)-2.
    soft_lo, soft_hi = kin.soft_lower_limits, kin.soft_upper_limits
    weights = np.repeat([kin.default_position_cost,kin.default_orientation_cost],3)
    post = kin.default_posture_cost**2
    fid = model.getFrameId("tcp")
    target = kin.fk(np.radians(reference))
    target_local = pin.SE3(kin._R_bw @ target.rotation, kin._R_bw @ target.position)
    eye = np.eye(7)
    max_step = peak / rate
    q = np.radians(start)
    trace = []
    for sample in range(min(16000, math.ceil(timeout*rate))):
        if sample % 12 == 0:
            poll()
        deg = np.degrees(q)
        if not np.isfinite(deg).all():
            raise CannotRoute("直达预测返回无效关节角")
        margin = np.minimum(deg-lo, hi-deg)
        if (margin<=0).any():
            axis = int(np.argmin(margin))
            raise CannotRoute(f"直达预测触及 J{axis+1} 保护边界：{deg[axis]:.2f}°，范围 {lo[axis]:.2f}°–{hi[axis]:.2f}°")
        pin.computeJointJacobians(model,data,q)
        pose = pin.updateFramePlacement(model,data,fid)
        position, rotation = kin._R_wb@pose.translation, kin._R_wb@pose.rotation
        if position[2] < floor_m:
            raise CannotRoute(f"直达预测低于工作平面：TCP Z {position[2]*1000:.1f} mm，底限 {floor_m*1000:.1f} mm")
        trace.append(deg)
        if np.linalg.norm(position-target.position)<=5e-4 and (
                kin.orientation_error_rad(target.rotation,rotation)<=math.radians(.25)):
            if not pose_match(kin,deg,reference,check_branch=False):
                raise CannotRoute("末端预测误差超过设置")
            return target,np.asarray(trace)

        jac = pin.getFrameJacobian(model,data,fid,pin.ReferenceFrame.LOCAL)
        # LOCAL and LOCAL_WORLD_ALIGNED differ by orthogonal row rotations.
        singular = np.linalg.svd(jac,compute_uv=False)[-1]
        scale = float(np.clip(singular/.02,.35,1.)) if singular<.02 else 1.
        damping = kin.default_damping+.07*(1.-scale)
        delta = None
        if np.all(q>=soft_lo+1e-4) and np.all(q<=soft_hi-1e-4):
            local_error = pin.log(pose.actInv(target_local)).vector * weights
            jac_err = (weights[:,None] * pin.Jlog6(target_local.actInv(pose))) @ jac
            hessian = jac_err.T@jac_err + (post+damping*(1.+local_error@local_error))*eye
            rhs = jac_err.T@local_error + post*(kin.posture_ref-q)
            guess = np.linalg.solve(hessian,rhs)
            if np.all(guess>=.5*(soft_lo-q)+1e-9) and np.all(guess<=.5*(soft_hi-q)-1e-9):
                delta = guess
        if delta is None:
            next_q = kin.solve_ik_step(q,target.position,target.rotation,dt=1./rate,
                orientation_cost=kin.default_orientation_cost,damping=damping)
            delta = next_q-q
        q = q + np.clip(delta,-max_step,max_step)
    raise CannotRoute("原笛卡尔模型未到位")
