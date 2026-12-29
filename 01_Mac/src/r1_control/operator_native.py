"""Local attended Cartesian console. Separate SIM and REAL, never fall back."""
import argparse
from datetime import datetime
import signal
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import pinocchio as pin

from . import arrival
from .protection import limits as user_limits
from .bus import is_native_available
from .config import load_config, repo_root
from .camera_calibration import diagnostics as calibration_diagnostics
from .controller import ArmController, ControlMode

POLL=.025
MAX_AGE_NS=120_000_000
JOURNAL=None


def moved_toward(start,goal,current):
    """For a jog, crossing the midpoint distinguishes the requested side from the starting side."""
    delta=goal-start
    return bool(delta@delta<1e-16 or (current-start)@delta>.5*(delta@delta))


def jog_progress(p0,r0,goal,rotation,now):
    return (moved_toward(p0,goal,now.position) and
            moved_toward(np.zeros(3),pin.log3(rotation@r0.T),pin.log3(now.rotation@r0.T)))


class ArrivalTimeout(TimeoutError):
    """Elapsed wait for a measurement; not a transport timeout."""

def jaw_clock_rate(state):
    return min(1.,state["gripper"].get("speed_percent",100.)/100.)


def settling_receipt(read, predicate, *, wait_s, tick=time.monotonic, sleep=time.sleep, clock_rate=None):
    previous_tick=tick()
    end=previous_tick+wait_s
    good=0
    seen=None
    state={}
    while tick() < end:
        state, stamps=read()
        rate=1.
        if clock_rate is not None:
            now=tick()
            rate=clock_rate(state)
            end+=(now-previous_tick)*(1.-rate)
            previous_tick=now
        if rate==0. or not predicate(state):
            good=0
            seen=None
        elif seen is None or all(a>b for a,b in zip(stamps,seen,strict=True)):
            seen=stamps
            good+=1
            if good>=3:
                return state
        sleep(POLL)
    action=getattr(predicate,'__name__','')
    goal='夹爪到位或夹持负载' if action=='enough' else '关节停稳或动作到位'
    raise ArrivalTimeout(f"{goal}未确认，连续有效反馈 {good}/3。已停止等待，不重发动作")


class Operator:
    """No HTTP server, remote writer, buffered replay, or automatic re-arm."""
    def __init__(self, arm):
        self.arm=arm
        self.sealed=False
        self.stop_before_ns=None
        self.retry_manual=False
        self.last_move=None
        self.retry_goal=None
        self.park=None
        self.trail=[]

    def feedback(self, *, grip=False):
        with self.arm._lock:
            snapshot=self.arm._mode_entry_feedback_locked()
            stamps=tuple(m.stamp_ns for m in snapshot.arm)
            if grip:
                g=snapshot.gripper
                if not (g and g.ready and not g.error_code and
                        0 <= self.arm._bus.feedback_clock_ns()-g.stamp_ns <= MAX_AGE_NS and
                        g.max_temp < self.arm.config.gripper.max_temperature_c):
                    raise RuntimeError("Dex1 缺失新鲜无故障反馈")
                stamps+= (g.stamp_ns,)
            state=self.arm.state_dict()
            if getattr(self.arm,"_rt",None) is not None:
                # Rounded telemetry is for the display only. The task, IK
                # anchor and stationary startup guard consume raw feedback.
                for j,f in zip(state['joints'],snapshot.arm,strict=True):
                    j.update(q_rad=float(f.q),q_deg=math.degrees(f.q),dq_rad_s=float(f.dq),tau_nm=float(f.tau))
            return state, stamps

    @staticmethod
    def brief(state):
        fields="name mock connected mode fault stop_unconfirmed tcp gripper stale_channels joints".split()
        result={k:state.get(k) for k in fields}
        if result["joints"]:
            result["joints"]=[{k:j.get(k) for k in ("name","q_rad","dq_rad_s","stamp_ns","error_code")} for j in result["joints"]]
        tcp=result.get("tcp")
        if tcp:
            result["tcp"]={k:tcp.get(k) for k in ("xyz_m","rpy_deg","target_xyz_m","target_rpy_deg")}
        return result

    def usable(self):
        if self.sealed:
            raise RuntimeError("本会话已停车，不会自动恢复或重放")

    def activate(self,*,recover=False,cancelled=lambda:False,notice=None):
        self.usable()
        if recover and getattr(self.arm,"_rt",None) is not None:
            from .rev123_startup import settled
            state,_=settled(self,cancelled)
        else:state,_=self.feedback()
        if state["mode"]!="idle" or state["fault"] or any(j["mode"]!=0 or abs(j["dq_rad_s"])>.04 or j["temp_c"]>=j["thermal_limit_c"] for j in state["joints"]):
            raise RuntimeError("仅可从有新鲜反馈、停稳的 IDLE 显式使能")
        from .kinematics import ArmKinematics
        self.planner=ArmKinematics.from_config(self.arm.config)
        if recover and getattr(self.arm,"_rt",None) is not None:
            from .rev123_startup import prepare,verify
            plan=prepare(self,cancelled)
            if cancelled():raise RuntimeError("现场已取消")
            self.arm.set_mode(ControlMode.CARTESIAN,startup_plan=plan)
            plan=self.arm._rt.start_plan
            if plan.axes and notice:
                notice("startup","Robotune 启动","、".join(f"J{i}" for i in plan.axes)+" 按原版软限位向内恢复",.18)
            try:
                enabled=verify(self,plan,cancelled)
                if enabled.get("startup_aborted"):raise RuntimeError("回限偏离预定路径，保持当前位置")
                with self.arm._lock:
                    rt=self.arm._rt
                    rt.protected=False
                    rt.record_enable=False
                    measured_span=(rt.start_min,rt.start_max,rt.start_samples)
                    trace=rt.enable_trace
                    rt.enable_trace=None
                from .rev123 import GRAVITY_RAMP_S
                q=np.array([j['q_rad'] for j in enabled['joints']])
                self.startup_receipt=dict(q_start_deg=np.degrees(plan.initial).tolist(),
                    q_target_deg=np.degrees(plan.goal).tolist(),q_end_deg=np.degrees(q).tolist(),
                    sdk_axes=plan.axes,trajectory_s=self.arm._rt.start_duration,
                    z_min_mm=measured_span[0],z_max_mm=measured_span[1],samples=measured_span[2],
                    gravity_ramp_s=GRAVITY_RAMP_S,stiffness_ramp_s=self.arm.config.soft_start_s,
                    reference_delta_mm=((self.planner.fk(plan.goal).position-self.planner.fk(plan.initial).position)*1000.).tolist(),
                    measured_delta_mm=((self.planner.fk(q).position-self.planner.fk(plan.initial).position)*1000.).tolist())
                # The existing desktop receipt writer runs outside motor control.
                # Diagnostics must not convert a verified enable into a fault.
                try:
                    detail=trace.report(self.planner) if trace is not None else dict(error="unavailable")
                except Exception as exc:
                    detail=dict(error=type(exc).__name__)
                self.startup_receipt["enable_trace"]=detail
            except BaseException:
                self.arm._rt.abort_start(self.arm)
                raise
        else:
            enabled=self.arm.set_mode(ControlMode.CARTESIAN)
        self.park=np.array([j["q_rad"] for j in enabled["joints"]])
        self.trail=[]
        return {**self.brief(enabled),"park_rad":self.park.tolist()}

    def resume_manual(self):
        """Explicitly accept the current hold; never replay a missed target."""
        if not (self.sealed and self.retry_manual and self.hold_requested):
            raise RuntimeError("没有可恢复的手动到位超时")
        def quiet(s):
            return (s["mode"]=="cartesian" and not s["fault"] and not s["stale_channels"]
                and not s.get("stop_unconfirmed") and not s.get("stream_blocked")
                and not s["motion_active"] and len(s["joints"])==7
                and all(j["mode"]==1 and abs(j["dq_rad_s"])<=.04 for j in s["joints"]))
        current=settling_receipt(self.feedback,quiet,wait_s=1.)
        self.sealed=False
        self.retry_goal=None
        self.retry_manual=False
        self.hold_requested=False
        return self.brief(current)

    def hold(self):
        self.usable()
        from .cartesian_pacing import hold_measured
        hold_measured(self.arm)
        return {"outcome":"HOLD_REQUESTED",**self.brief(self.arm.state_dict())}

    def home_step(self,*,preserve_on_error=False,cancelled=lambda:False):
        """Re-solve one Cartesian step from current feedback. Never send stored joints."""
        from .cartesian_pacing import pose_match
        self.usable()
        if self.park is None:raise ValueError("尚未记录本次使能位")
        state,_=self.feedback()
        q=np.array([j["q_rad"] for j in state["joints"]])
        if state["mode"]!="cartesian" or state["fault"]:raise RuntimeError("当前不能执行回位")
        while self.trail and pose_match(self.planner,np.degrees(q),np.degrees(self.trail[-1])):
            self.trail.pop()
        ref=self.trail[-1] if self.trail else self.park
        if not self.trail and pose_match(self.planner,np.degrees(q),np.degrees(self.park)):
            return {"outcome":"AT_ENABLE_POSE","at_park":True,**self.brief(state)}
        current=self.planner.fk(q)
        goal=self.planner.fk(ref)
        delta=(goal.position-current.position)*1000
        rv=pin.log3(goal.rotation@current.rotation.T)
        scale=max(1.,np.linalg.norm(delta)/9.99,math.degrees(np.linalg.norm(rv))/4.95)
        angles=np.degrees(pin.rpy.matrixToRpy(pin.exp3(rv/scale)))
        result=self.move(delta/scale,angles,preserve_on_error=preserve_on_error,
                         cancelled=cancelled,return_ref=ref,partial=scale>1.)
        return result

    def move(self, delta_mm, drpy_deg=(0.,0.,0.), *, preserve_on_error=False, cancelled=lambda:False,
             return_ref=None,partial=False,retry_absolute=None,mcp=False,absolute_mm=None,absolute_rpy=None,
             mcp_min_speed_rad_s=None, dispatched=None):
        self.usable()
        state, initial=self.feedback()
        if state["mode"]!="cartesian" or state["fault"]:
            raise RuntimeError("尚未处于无故障笛卡尔模式")
        q=np.array([j["q_rad"] for j in state["joints"]])
        kin=self.planner
        here=kin.fk(q)
        origin=(here.position.copy(),here.rotation.copy())
        if retry_absolute is not None:
            xyz,rot=retry_absolute[:2]
            if len(retry_absolute)>2:origin=retry_absolute[2:]
            delta_mm=(xyz-here.position)*1000
            drpy_deg=np.degrees(pin.rpy.matrixToRpy(rot@here.rotation.T))
            if jog_progress(*origin,xyz,rot,here) and arrival.load().accepts(np.linalg.norm(delta_mm),math.degrees(kin.orientation_error_rad(rot,here.rotation))):
                return {"outcome":"ALREADY_WITHIN_TOLERANCE","writes":0}
        if mcp and delta_mm is None:
            xyz=np.asarray(absolute_mm,dtype=float)
            rpy_abs=np.asarray(absolute_rpy,dtype=float) if absolute_rpy is not None else None
            if xyz.shape!=(3,) or not np.isfinite(xyz).all() or (rpy_abs is not None and
                    (rpy_abs.shape!=(3,) or not np.isfinite(rpy_abs).all())):
                raise ValueError("需要有限的 XYZ 和可选完整 RPY")
            absolute_rotation=here.rotation if rpy_abs is None else kin.rpy_to_matrix(np.radians(rpy_abs))
            delta_mm=xyz-here.position*1000
            drpy_deg=np.degrees(pin.rpy.matrixToRpy(absolute_rotation@here.rotation.T))
        elif absolute_mm is not None or absolute_rpy is not None:
            raise ValueError("绝对目标和增量不能混用")
        delta=np.asarray(delta_mm,dtype=float)/1000
        angles=np.asarray(drpy_deg,dtype=float)
        if (delta.shape!=(3,) or angles.shape!=(3,) or not np.isfinite(np.r_[delta,angles]).all() or
                (not mcp and (np.linalg.norm(delta)>.010 or np.linalg.norm(angles)>5 or not np.any(np.r_[delta,angles])))):
            raise ValueError("每步最多 10 mm、5°，且不能是零动作")
        goal=here.position+delta
        rotation=kin.rpy_to_matrix(np.radians(angles))@here.rotation
        if absolute_mm is not None:
            goal,rotation=xyz/1000.,absolute_rotation
        if retry_absolute is not None:goal,rotation=retry_absolute[:2]
        if return_ref is not None and not partial:
            target=kin.fk(return_ref)
            goal,rotation=target.position,target.rotation
        rpy=pin.rpy.matrixToRpy(rotation)
        if any(abs(j["dq_rad_s"])>.04 for j in state["joints"]):
            raise RuntimeError("上一动作还未停稳")
        if goal[2]<self.arm.config.workspace_min_z_m:
            raise ValueError("目标低于原控制器工作平面边界")
        if mcp and np.linalg.norm(goal-here.position)<1e-7 and kin.orientation_error_rad(rotation,here.rotation)<1e-7:
            return {"outcome":"ALREADY_AT_TARGET","writes":0,**self.brief(state)}
        exact=kin.solve_ik(q,goal,rotation)
        if (not exact.converged or exact.position_error_m>.001 or exact.orientation_error_deg>1
            or (not mcp and np.max(abs(exact.q-q))>math.radians(10))):
            raise ValueError("末端目标逆解未收敛" if mcp else "目标未通过近邻笛卡尔预检")
        from .cartesian_pacing import pose_match
        # The previous measured pose already has a checked route home.
        # Verify the new link in the opposite direction before sending.
        if mcp:
            pass
        elif return_ref is None:
            reverse=kin.solve_ik(exact.q,here.position,here.rotation)
            if not reverse.converged or not pose_match(kin,np.degrees(reverse.q),np.degrees(q)):
                raise ValueError("本步未找到能回到上一实测构型的逆解，未下发")
        elif not partial and not pose_match(kin,np.degrees(exact.q),np.degrees(return_ref)):
            raise ValueError("回程构型不符，未下发")
        if cancelled():raise RuntimeError("现场已取消")
        tolerance=arrival.load()
        error={}
        self.retry_manual=False
        self.retry_goal=None
        self.hold_requested=False
        self.last_move=dict(delta_mm=(delta*1000).tolist(),drpy_deg=angles.tolist(),
                            start_mm=(here.position*1000).tolist(),goal_mm=(goal*1000).tolist(),
                            goal_rpy_deg=np.degrees(rpy).tolist(),samples=0)
        # Jog translation uses the same calibrated physical tip as USB-C.
        # The UI expresses deltas in the yaw-rotated operator frame, whereas
        # R1Line uses the tabletop frame. Rotate vectors only, once.
        line=getattr(self.arm,'_line_service',None)
        direct_line=(line is not None and not mcp and return_ref is None
                     and retry_absolute is None and not np.any(angles))
        if direct_line:
            line.arm_run()
            def supervise_line():
                if cancelled():raise RuntimeError('现场已取消')
            move=kin._R_bw@(delta*1000.)
            speed=2. if np.linalg.norm(move)<=.5 else 5. if abs(move[2])>.9*np.linalg.norm(move) else 8.
            self.last_move['line']=line.move(move,speed=speed,watch=supervise_line)
        else:
            if line is not None:line.end_series()
            self.arm.set_cartesian_target(goal,rpy)
        if mcp and dispatched is not None:
            dispatched()
        def evidence():
            if cancelled():raise RuntimeError("现场已取消")
            s,stamps=self.feedback()
            if s["mode"]!="cartesian" or s["fault"] or s["stale_channels"]:
                raise RuntimeError(s.get("fault") or "运动模式已退出")
            return s,stamps
        settled=[]
        def reached(s):
            measured=kin.fk(np.array([j["q_rad"] for j in s["joints"]]))
            pos=np.linalg.norm(measured.position-goal)
            rot_now=measured.rotation
            rot_goal=kin.rpy_to_matrix(rpy)
            theta=math.acos(float(np.clip((np.trace(rot_now.T@rot_goal)-1)/2,-1,1)))
            error.update(tolerance.report(pos*1000,math.degrees(theta)))
            self.last_move.update(samples=self.last_move["samples"]+1,
                measured_mm=(measured.position*1000).tolist(),error=dict(error),
                measured_deg=[j["q_deg"] for j in s["joints"]],
                command_deg=[j["q_cmd_deg"] for j in s["joints"]])
            if return_ref is not None and not partial:
                error["branch_max_deg"]=float(np.max(abs(np.degrees(
                    np.array([j["q_rad"] for j in s["joints"]])-return_ref))))
            progress=(return_ref is not None or jog_progress(*origin,goal,rot_goal,measured))
            self.last_move["progress_confirmed"]=progress
            self.last_move["residual_mm"]=((measured.position-goal)*1000).tolist()
            if not (not s.get("cartesian_trajectory_active") and progress and error["within"] and error.get("branch_max_deg",0)<=user_limits["branch"]
                    and all(j["stamp_ns"]>n and abs(j["dq_rad_s"])<=.04
                            for j,n in zip(s["joints"],initial,strict=True))):
                settled.clear()
                return False
            # Reuse the automatic workflow's stillness band; do not accept
            # a single transient crossing of the position tolerance.
            now=time.monotonic()
            settled.append((now,[j["q_deg"] for j in s["joints"]]))
            while len(settled)>2 and now-settled[1][0]>=.18:settled.pop(0)
            return now-settled[0][0]>=.18 and np.ptp([v for _,v in settled],axis=0).max()<.075
        try:
            wait=user_limits["wait"]
            if mcp:
                speed=max(.001,float(state["stream_cap"]) if mcp_min_speed_rad_s is None
                          else mcp_min_speed_rad_s)
                wait=min(90.,wait+3.*float(np.max(abs(exact.q-q)))/speed)
            final=settling_receipt(evidence,reached,wait_s=wait)
        except (RuntimeError,TimeoutError,KeyboardInterrupt) as exc:
            if preserve_on_error:
                self.sealed=True
                from .cartesian_pacing import hold_measured
                hold_measured(self.arm)
                self.hold_requested=True
                self.retry_manual=(isinstance(exc,ArrivalTimeout) and bool(error)
                                   and not cancelled() and not self.arm._stop_unconfirmed)
                if self.retry_manual and return_ref is None:
                    self.retry_goal=(goal.copy(),rotation.copy(),*origin)
                    if retry_absolute is None:self.trail.append(q.copy())
            else:self.stop()
            if isinstance(exc,ArrivalTimeout) and error:
                cause="未确认有效位移" if not self.last_move.get("progress_confirmed") else "到位或停稳未确认"
                raise ArrivalTimeout(f"{cause}。位置误差 {error['position_mm']:.2f} mm，姿态误差 {error['rotation_deg']:.2f}°。未确认到位，已取消后续动作。") from exc
            raise
        if return_ref is None and retry_absolute is None:self.trail.append(q if self.trail else self.park.copy())
        elif return_ref is not None and not partial and self.trail:self.trail.pop()
        actual=np.degrees([j["q_rad"] for j in final["joints"]])
        parked=pose_match(kin,actual,np.degrees(self.park),tolerance)
        if parked:self.trail.clear()
        return {"outcome":"TCP_REACHED_BY_FEEDBACK","arrival":error,"at_park":parked,"writes":1,
                "return_steps":len(self.trail),**self.brief(final)}

    def grip(self, pct):
        self.usable()
        s, start=self.feedback(grip=True)
        if s["mode"]!="cartesian" or s["fault"] or not math.isfinite(pct) or not 0<=pct<=100:
            raise ValueError("夹爪需要已使能无故障，开度 0–100")
        closing=pct/100<s["gripper"]["opening"]
        if s["gripper"].get("speed_percent",100)==0:
            return {"outcome":"GRIPPER_PAUSED","grasp_verified":False,**self.brief(s)}
        self.arm.set_gripper_opening(pct/100)
        def evidence():
            s,stamps=self.feedback(grip=True)
            if s["mode"]!="cartesian" or s["fault"] or s["gripper"]["fault"]:
                raise RuntimeError("夹爪或机械臂异常")
            return s,stamps
        try:
            s=settling_receipt(evidence,lambda s: s["gripper"]["stamp_ns"]>start[-1]
                and s["gripper"]["active"] and s["gripper"]["mode"]==1
                and (abs(s["gripper"]["opening"]-pct/100)<=.025 or
                     closing and (s["gripper"]["grasping"] or s["gripper"]["torque_limited"])),wait_s=5,clock_rate=jaw_clock_rate)
        except (RuntimeError,TimeoutError,KeyboardInterrupt):
            self.stop()
            raise
        outcome="OPENING_REACHED_BY_FEEDBACK" if abs(s["gripper"]["opening"]-pct/100)<=.025 else "CONTACT_REPORTED"
        return {"outcome":outcome,"grasp_verified":False,**self.brief(s)}

    def stop(self, *, hard=False):
        self.sealed=True
        # Same monotonic clock domain as RX stamps. If unavailable the
        # evidence path must not report the pre-stop cache as a new result.
        try:
            self.stop_before_ns=self.arm._bus.feedback_clock_ns()
        except (AttributeError,RuntimeError,OSError):
            self.stop_before_ns=None
        state=self.arm.estop("本机监督控制台停车",hard=hard)
        return {"outcome":"HARD_STOP_REQUESTED" if hard else "SOFT_STOP_REQUESTED",
                "drive_ack":False, **self.brief(state)}

    def stop_receipt(self):
        reason=getattr(self.arm,"_stop_unconfirmed",None)
        if reason:return {"outcome":"STOP_NOT_CONFIRMED","drive_ack":False,"latched":True,"reason":reason}
        if self.stop_before_ns is None:
            with self.arm._lock:self.arm._latch_stop_locked("停车时反馈时钟不可用")
            return {"outcome":"STOP_NOT_CONFIRMED","drive_ack":False,"latched":True}
        def read():
            with self.arm._lock:
                if self.arm._stop_unconfirmed:raise RuntimeError(self.arm._stop_unconfirmed)
                b=self.arm._bus
                snap=b.snapshot() if b is not None and b.is_open() else None
                now=b.feedback_clock_ns() if snap else 0
                arm=tuple(snap.arm) if snap else ()
                g=snap.gripper if snap else None
                fb=arm+((g,) if g else ())
                good=(len(arm)==7 and (not self.arm.config.gripper.enabled or g is not None)
                     and all(m.ready and m.mode==0 and not m.error_code and abs(m.dq)<=.04
                             and self.stop_before_ns<m.stamp_ns and 0<=now-m.stamp_ns<=MAX_AGE_NS for m in fb))
                return {"good":good},tuple(m.stamp_ns for m in fb) if good else ()
        try:
            settling_receipt(read,lambda v:v["good"],wait_s=self.arm.config.settle_timeout_s+1)
            if self.arm._stop_unconfirmed:raise RuntimeError(self.arm._stop_unconfirmed)
            return {"outcome":"FEEDBACK_SHOWS_MODE_0_AND_STILL","drive_ack":False}
        except (TimeoutError,OSError,RuntimeError):
            with self.arm._lock:self.arm._latch_stop_locked("停车后未取得新鲜停稳回执")
            return {"outcome":"STOP_NOT_CONFIRMED","drive_ack":False,"latched":True}


def say(o):
    print(json.dumps(o,ensure_ascii=False),flush=True)
    if JOURNAL is not None:
        try:
            with JOURNAL.open("a",encoding="utf-8") as f:
                f.write(json.dumps({"time":datetime.now().astimezone().isoformat(), "record":o},
                                   ensure_ascii=False)+"\n")
        except OSError as exc:
            print(f"本地记录写入失败：{exc}",file=sys.stderr,flush=True)


def standby(op,emit=say):
    """Keep ownership after cancellation. Ctrl-D must not trap an operator."""
    arm=op.arm
    if getattr(arm,"_stop_unconfirmed",None):emit(op.stop_receipt())
    while arm.is_connected:
        try:
            line=input("待命，不自动松爪。STATUS 查看实测，确认空爪且已承托后 STOP 缓停断开：").strip().upper()
        except EOFError:
            # Ctrl-D on a live tty is recoverable. A permanently lost tty
            # cannot authorize releasing a load.
            if sys.stdin.isatty():
                time.sleep(.2)
                continue
            time.sleep(1)
            continue
        if line=="STATUS":emit(op.brief(arm.state_dict()))
        if line=="STOP":return


def loop(arm):
    op=Operator(arm)
    error=0
    try:
        say({"event":"begin","mock":arm.mock,"operators":"status / enable / hold / home / move X Y Z [Roll Pitch Yaw] (mm deg) / grip 开度 / stop / hard-stop / exit"})
        say(op.brief(arm.connect()))
        for line in sys.stdin:
            words=line.lower().split()
            if not words: continue
            cmd,*args=words
            try:
                if cmd=="status" and not args: say(op.brief(arm.state_dict()))
                elif cmd=="enable" and not args: say(op.activate())
                elif cmd=="home" and not args:
                    for _ in range(2*len(op.trail)+2):
                        result=op.home_step()
                        say(result)
                        if result["at_park"]:break
                    else:say({"error":"回程未完成，检查实测状态"})
                elif cmd=="hold" and not args: say(op.hold())
                elif cmd=="move" and len(args) in (3,6):
                    v=list(map(float,args))
                    say(op.move(v[:3],v[3:] or [0.,0.,0.]))
                elif cmd=="grip" and len(args)==1: say(op.grip(float(args[0])))
                elif cmd in ("stop","hard-stop","exit") and not args:
                    say(op.stop(hard=cmd=="hard-stop")); say(op.stop_receipt()); break
                else: say({"error":"可用：status / enable / hold / home / move X Y Z [Roll Pitch Yaw] (基座系增量 mm deg) / grip 开度 / stop / hard-stop / exit"})
            except (ValueError,RuntimeError,TimeoutError) as e:
                say({"error":str(e)})
                if op.sealed:
                    say(op.stop_receipt()); error=1; break
    except KeyboardInterrupt:
        error=130
    finally:
        if arm.is_connected:
            try:
                if not op.sealed:
                    say(op.stop()); say(op.stop_receipt())
            finally:
                arm.disconnect(graceful=False)
        say({"event":"closed","mock":arm.mock,"disconnected":not arm.is_connected})
    return error


from .protection import configured_arm

def main():
    global JOURNAL
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=("sim","real","preflight","calibration"))
    args=ap.parse_args()
    real=args.mode=="real"
    if real and (os.getenv("R1_SIM_ONLY")=="1" or sys.platform!="darwin" or
                 not sys.stdin.isatty()):
        ap.error("REAL 要求 Mac 本机交互终端；不会回退仿真")
    if real and not is_native_available():
        ap.error("Mac 原生扩展不可用；不会回退仿真")
    if args.mode=="calibration":
        try:
            say(calibration_diagnostics(full=True))
        except (OSError,ValueError,KeyError) as exc:
            say({"integrity":"FAILED","error":str(exc)})
            return 2
        return 0
    cfg=configured_arm(load_config(repo_root()/"config"/"profile.yaml").get_arm("arm3"))
    if args.mode=="preflight":
        try:
            calibration=calibration_diagnostics()
        except (OSError,ValueError,KeyError) as exc:
            calibration={"integrity":"FAILED","error":str(exc)}
        say({"joint_limits_config":{"max_speed_rad_s":cfg.max_joint_speed_rad_s,"max_temperature_c":cfg.max_temperature_c},"camera_calibration":calibration,"native_importable":is_native_available(),"arm":cfg.name,
             "config_files_present":cfg.calibration.is_file() and cfg.urdf.is_file(),
             "port_opened":False})
        return 0 if calibration.get("integrity")=="OK" else 2
    if real and input("REAL 会打开串口并发停止帧；确认旧控制台已断开、设备由现场人员看护。输入 REAL 继续：")!="REAL":
        return 2
    if real:
        JOURNAL=Path.home()/"Library/Logs/R1-7A/operator-native.jsonl"
        JOURNAL.parent.mkdir(parents=True,exist_ok=True)
        def terminate(_sig,_frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM,terminate)
        from .auto_pick_native import legacy
        hw,*_=legacy()
        lock=hw.LeaseLock()
        lock.acquire()
        try:
            return loop(ArmController(cfg,mock=False))
        finally:
            lock.close()
    return loop(ArmController(cfg,mock=True))


if __name__=="__main__":
    sys.exit(main())
