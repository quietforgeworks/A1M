"""R1Line hand-off for a verified, fixed-attitude free-space translation."""
from __future__ import annotations

import time
import numpy as np
from scipy.spatial.transform import Rotation
from transfer import OBS
from drive import qdeg
from ..rev123 import geometry_core
from .geometry_usb import tip_pose
from .path_safety import verify_usb_trace
from .alignment import axes


def service(job):
    if getattr(job,'cfg',{}).get('_calibration_only'):return None
    return getattr(getattr(getattr(job,'d',None),'lines',None),'live',None)


def sync_tool(job, *, released=False):
    line=service(job)
    if line is None:return
    line.end_series()
    if released:line.reset_tool()
    else:line.set_tool(job.cfg)


def choose(job):
    """The tool transform is valid until this grasp ends. No contact moves."""
    line=service(job)
    if line is None:return None
    if (not job.single_stroke or job.occupied or not job.free_observation()
        or job.target is None or not job.edge_mode or not job.grip_ready()
        or getattr(job,'fixed_grip',None) is None or job.effort is None or job.effort.error
        or job.recheck_before_rim or job.hold_for_contact or job.crossed_rim
        or job.scanning or job.finishing):
        return None
    return line,job.target.xyz.copy(),axes(job.target)[:,2].copy()


def free_translation(cfg,route,q,command,face,n):
    if (route.kind!='MoveL' or getattr(route,'axis',None) is not None
            or getattr(route,'departing',False) or getattr(route,'compliance',None) is not None
            or getattr(route,'regulated',None) is not None or np.shape(face)!=(3,)
            or np.shape(n)!=(3,) or not np.isfinite([face,n]).all() or abs(n@n-1.)>1.e-5):
        return None
    start,R=tip_pose(q,cfg)
    cmd,rc=tip_pose(command,cfg)
    goal,rg=tip_pose(np.degrees(route.goal),cfg)
    # Never substitute a translation for a deliberate change in attitude.
    if (Rotation.from_matrix(rg@rc.T).magnitude()>np.deg2rad(.12)
        or Rotation.from_matrix(R@rc.T).magnitude()>np.deg2rad(.50)):
        return None
    # MicroMove is an increment relative to the current command. Line
    # already retains the command bias. Adding it again distorts the path.
    delta=goal-start if route.micro_step is None else np.asarray(route.micro_step,float)
    distance=np.linalg.norm(delta)
    # A 0.500 mm request can round to 0.499995 mm after the IK/FK roundtrip.
    # This tolerance is for choosing the planner, not for accepting arrival.
    if not np.isfinite(delta).all() or not .5-1.e-5<=distance<=42.+1.e-5:return None
    if (min(float((p-face)@n) for p in (start,cmd,goal,start+delta,cmd+delta))<4.
            or np.linalg.norm(cmd-start)>2.5):
        return None
    return start,delta


def execute(arm,window,route,q,command,velocity,rate,started,micro):
    """Return None only before dispatch. A rejected/aborted line is never replayed."""
    from .cartesian import Replan,tip_receipt,tool_frame
    from ..r1line.host import LineCancelled
    from hardware import StopRequest
    line,face,normal=window
    move=free_translation(arm.cfg,route,q,command,face,normal)
    if move is None:return None
    start,delta=move
    # The long approach already has a swept seventh-order path with its own
    # deceleration and vision redirection. Replacing a 32.5 mm approach by a
    # 5 mm/s terminal probe made it take twelve seconds on an ideal drive.
    # Keep that path intact, using the same calibrated tip and payload.
    if (route.micro_step is None and float((start-face)@normal)>18.
            and np.linalg.norm(delta)>15. and getattr(route,'spline',None)):
        return None
    if getattr(line,'arm',None) is not None:
        if line.arm is not arm.io.arm:
            raise RuntimeError('直线控制会话不属于当前机械臂')
        # The USB-C lease remains authoritative even though the R1Line
        # producer hands off to the same writer through a different object.
        arm.io._owned()
    expected=[arm.cfg[k] for k in ('tip_mm','tip_side_mm','tip_cross_mm')]
    if not np.allclose(line.model.tip,expected,atol=1.e-8,rtol=0):
        raise Replan('夹持工具基准变化，按最新夹持重新规划')
    length=float(np.linalg.norm(delta))
    speed=2. if length<=1. else 5. if abs(delta@normal)>.5*length else 8.
    speed=min(speed,40.*velocity)
    if speed<.5:return None
    def preview(nodes,phase):
        data=np.asarray(nodes,float)
        if data.ndim!=2 or data.shape[1]!=7 or not len(data) or not np.isfinite(data).all():
            return False
        verify_usb_trace(np.degrees(data),'R1Line 孔外定姿')
        positions=geometry_core().batch_fk(data,OBS,tool_frame(arm.cfg))[:,:3]*1000.+[0.,0.,26.]
        return bool(np.isfinite(positions).all() and np.min((positions-face)@normal)>=3.65)
    def begin():
        arm.poll()
        arm.watch()
        if np.max(abs(qdeg(arm.read())-q))>=.075:raise Replan('按最新反馈重新对准')
    def sent():
        arm.dispatched=True
        arm.log('dispatch',controller=arm.io.arm.config.cartesian_backend,kind='MoveL',
                planner='R1Line',speed_mm_s=speed,velocity_rad_s=velocity,rate=rate,
                axial_reference=False,withdraw=False,free_alignment=True,
                q=q,xyz=start+delta,tip_before=start,tip_goal=start+delta,
                planning_ms=(time.monotonic()-started)*1000)
    def watch():
        arm.poll()
        arm.watch()
    line.end_series()
    try:
        metrics=line.move(delta,speed=speed,watch=watch,preview=preview,start=begin,
                          first_sent=sent,velocity_limit=velocity,clear_normal=normal)
    except LineCancelled as exc:
        arm.log('route_interrupted',reason=str(exc),stage='approach',planner='R1Line',
                dispatched=arm.dispatched)
        arm.poll()
        raise StopRequest('已暂停本轮，保持当前姿态') from exc
    except BaseException as exc:
        arm.log('route_interrupted',reason=str(exc),stage='approach',planner='R1Line',
                dispatched=arm.dispatched)
        raise
    finally:
        line.end_series()
    final=arm.read()
    landed,rot=tip_pose(qdeg(final),arm.cfg)
    report=tip_receipt(start,landed,delta,micro=route.micro_step is not None)
    report.update(planner='R1Line',position_mm=report['tip_error_mm'],
                  rotation_deg=float(np.rad2deg(Rotation.from_matrix(rot@tip_pose(q,arm.cfg)[1].T).magnitude())),
                  command_deg=[j['q_cmd_deg'] for j in final['joints']],
                  command_stationary=not final.get('cartesian_trajectory_active'),
                  arrival_check='tip_reached' if report['tip_within'] else 'tip_reobserve',
                  within=report['tip_within'])
    if getattr(micro,'basis',None) is not None:
        report.update(axis_request_mm=micro.basis.T@delta,axis_actual_mm=micro.basis.T@(landed-start),
                      axis_error_mm=micro.basis.T@(landed-start-delta),axis_lock=micro.lock)
    arm.last_tip_report=report
    arm.log('receipt',actual=landed,report=report,line_metrics=metrics)
    return report
