"""Sequence XYZ/RPY goals through the unchanged native Cartesian controller."""
import math
import time
import numpy as np

from . import arrival
from .protection import limits as user_limits

def pose_match(kin, q_deg, expect, tolerance=None, report=None, check_branch=True, *, goal_fk=None):
    a,b=[np.asarray(v,float) for v in (q_deg,expect)]
    if a.shape!=(7,) or b.shape!=(7,) or not np.isfinite(np.r_[a,b]).all():return False
    joint=float(np.max(np.abs(a-b)))
    p=kin.fk(np.radians(a))
    t=kin.fk(np.radians(b)) if goal_fk is None else goal_fk
    limits=tolerance or arrival.load()
    mm=np.linalg.norm(p.position-t.position)*1000
    deg=math.degrees(abs(kin.orientation_error_rad(p.rotation,t.rotation)))
    if report is not None:
        report.update(limits.report(mm,deg),branch_max_deg=joint,branch_limit_deg=user_limits["branch"] if check_branch else None,branch_axis=int(np.argmax(abs(a-b)))+1)
    return (not check_branch or joint<=user_limits["branch"]) and limits.accepts(mm,deg)

def goal_samples(kin,path,*,floor_m):
    """Subdivide the collision-checked legacy geometry; no newly invented route."""
    lo=np.degrees(kin.lower_limits)+2.; hi=np.degrees(kin.upper_limits)-2.
    def node(u):
        q=np.asarray(path(u),float)
        if q.shape!=(7,) or not np.isfinite(q).all() or np.any(q<=lo) or np.any(q>=hi):
            raise ValueError("分步目标超出原关节范围")
        f=kin.fk(np.radians(q))
        if f.position[2]<floor_m:raise ValueError("分步目标低于工作平面")
        return q,f
    u=np.linspace(0,1,65)
    nodes=[node(t) for t in u]; start=nodes[0][0]
    q0,f0=nodes[0]; out=[]
    for j,(q,f) in enumerate(nodes[1:],start=1):
        prev,fp=nodes[j-1]
        n=max(1,math.ceil(np.max(abs(q-prev))/1.4),math.ceil(np.linalg.norm(f.position-fp.position)/.007))
        for k in range(1,n+1):
            a,b=node(u[j-1]+(u[j]-u[j-1])*k/n)
            if (j!=len(u)-1 or k!=n) and np.max(abs(a-q0))<.75 and np.linalg.norm(b.position-f0.position)<.004:
                continue
            out.append((a,b));q0,f0=a,b
    if len(out)>160:raise ValueError("分步路径需要重算")
    return start,out

class SettledMiss(TimeoutError):
    """Fresh stopped feedback outside endpoint tolerance, eligible for replanning."""

class PickupRegionMiss(SettledMiss):
    """The empty jaws settled outside the pickup region and must withdraw."""

def arrived(kin,read,goal,*,since,timeout=3.,poll=lambda:None,tolerance=None,report=None,observe=None,ready=None,region=None,region_name="placement_region",
            region_failure="已停稳，电池未进入桶口投放范围",observe_settled=False,
            measured_tolerance=None,measured_ready=None,poll_interval=.030,wait_feedback=None,
            replan_paced_stall=False,live_goal=None,arc_progress=None):
    tolerance=tolerance or arrival.load()
    if report is None:report={}
    end=time.monotonic()+timeout; count=0; seen=np.asarray(since); previous=None; started=time.monotonic(); advanced=started; tick=started; best=float("inf")
    samples=[]; last_fresh=seen.copy()
    match_options={"goal_fk":kin.fk(np.radians(goal))} if wait_feedback is not None and kin is not None else {}
    while time.monotonic()<end:
        poll()
        s=read();js=s["joints"]
        if live_goal is not None:
            updated=live_goal()
            if updated is not goal:
                goal=updated
                match_options={"goal_fk":kin.fk(np.radians(goal))}
                samples.clear()
                count=0
                best=float("inf")
                advanced=time.monotonic()

        q=np.degrees([j["q_rad"] for j in js]); stamps=np.array([j["stamp_ns"] for j in js])
        if s["mode"]!="cartesian" or s["fault"] or s["stale_channels"]:
            raise RuntimeError("原笛卡尔控制器退出或反馈失效")
        # Low-speed travel can be slower than the stillness threshold.
        # Require unchanged command samples as well as fresh feedback.
        command=tuple(j.get("q_cmd_deg") for j in js)
        stationary=(not s.get("cartesian_trajectory_active") and
                    (all(x is None for x in command) or (None not in command and command==previous)))
        # Count a feedback frame once, including a moving or out-of-range frame.
        matched=pose_match(kin,q,goal,tolerance,report,False,**match_options)
        measured_match=(not matched and stationary and measured_tolerance is not None
                        and not s.get("j2_blocked")
                        and measured_tolerance.accepts(report["position_mm"],report["rotation_deg"])
                        and (measured_ready is None or measured_ready(q)))
        if measured_match:
            matched=True
        if region is not None:
            matched=bool(region(q))
            command_matched=None not in command and region(command)
            report.update(within=matched,arrival_check=region_name)
        pickup_miss = region is not None and region_name=="pickup_region" and not (matched and command_matched)
        fresh=np.all(stamps>last_fresh)
        if fresh:
            last_fresh=stamps.copy()
            previous=command
            if (not matched or pickup_miss) and stationary and None not in command and not s.get("j2_blocked") and max(abs(j["dq_rad_s"]) for j in js)<user_limits["still"]:
                samples.append((time.monotonic(),q.copy()))
                # The window is time-based. At 100 Hz, 20 frames cannot
                # establish a 300 ms hold, even with perfect feedback.
                if np.max(np.ptp([row[1] for row in samples],axis=0))>=.075:
                    samples=samples[-1:]
                if (len(samples)>=3 and samples[-1][0]-samples[0][0]>=.3):
                    if observe_settled and region is None:
                        report["arrival_check"]="measured_landing_observation"
                        return s
                    if pickup_miss:
                        raise PickupRegionMiss(region_failure)
                    if region is not None and command_matched:
                        raise SettledMiss(region_failure)
                    if region is None and pose_match(kin,command,goal,tolerance,None,False,**match_options):
                        raise SettledMiss(f"停稳后末端偏差 {report['position_mm']:.2f} mm / {report['rotation_deg']:.2f}°")
            else:samples.clear()
        if stationary and matched and (region is None or (command_matched and not s.get("j2_blocked"))) and (ready is None or ready(q)) and max(abs(j["dq_rad_s"]) for j in js)<user_limits["still"]:
            if fresh:
                count+=1
                if count==3:
                    if measured_match:
                        report["arrival_check"]="measured_landing_fast"
                    return s
        else:count=0
        now=time.monotonic()
        if "branch_max_deg" in report and None not in command:
            # Use physical residuals, independent of command rounding and encoder jitter.
            score=math.hypot(report["position_mm"],report["rotation_deg"])
            if score<best-.08:
                best=score;advanced=now
            if (arc_progress is not None and fresh and not stationary
                and s.get('cartesian_trajectory_active') and not s.get('j2_blocked')
                and arc_progress(q,stamps,now)):
                # A validated free-space arc can first move away from the
                # endpoint. Encoder progress only updates the stall timer.
                # Arrival still needs the original endpoint and stillness.
                advanced=now
            if now>=tick:
                tick=now+.5
                report.update(elapsed_s=round(now-started,2),no_progress_s=round(now-advanced,2),
                              settled_samples=count,command_stationary=stationary,
                              j2_lead_deg=round(command[1]-q[1],3),j2_blocked=s.get("j2_blocked",False),measured_deg=q.tolist(),command_deg=list(command))
                axis,fraction=s.get("cartesian_pace",(None,1.))
                report["pace_blocked_joint"]=None if axis is None else int(axis)+1
                report["pace_fraction"]=float(fraction)
                if observe:observe(dict(report))
            if replan_paced_stall and now-advanced>=1.2 and count==0:
                axis,fraction=s.get("cartesian_pace",(None,1.))
                if (axis is not None and fraction<.08 and s.get("cartesian_trajectory_active")
                        and not s.get("cartesian_transition_waiting")):
                    raise SettledMiss(f"J{axis+1} 跟随限速后仍无有效进展，从实测姿态重算")
            if now-advanced>=user_limits["wait"] and count==0:
                reason="J2 跟随等待，" if s.get("j2_blocked") else ""
                raise TimeoutError(f"{reason}连续 {now-advanced:.1f} 秒未取得有效进展，未继续。位置 {report['position_mm']:.2f} mm，姿态 {report['rotation_deg']:.2f}°")
        if wait_feedback is None:
            time.sleep(poll_interval)
        else:
            wait_feedback(s)
    raise TimeoutError(f"实测末端未到位，未发送下一步。末次误差 {report}")

def hold_measured(arm):
    """Re-anchor via the original mode entry, preserving jaw state."""
    with arm._lock:
        arm._mode_entry_feedback_locked()
        if arm.mode.value!="cartesian":raise RuntimeError("未处于笛卡尔模式，未请求保持")
        arm.set_mode("cartesian")

class CheckedPath:
    """Polyline of the planner's already verified joint branch (degrees)."""
    def __init__(self,kin,path):
        self.kin=kin
        self.has_transition=hasattr(path,"paper_transition")
        self.q=np.array([path(t) for t in np.linspace(0.,1.,111)],dtype=float)
        if self.q.shape!=(111,7) or not np.isfinite(self.q).all():raise ValueError("规划路径不完整")
        self.a=self.q[:-1]
        self.d=np.diff(self.q,axis=0)
        self.n=np.maximum(np.einsum("ij,ij->i",self.d,self.d),1e-14)

    def route_distance(self,q):
        x=np.asarray(q,float)
        u=np.clip(np.einsum("ij,ij->i",x-self.a,self.d)/self.n,0.,1.)
        return float(np.min(np.max(np.abs(x-self.a-u[:,None]*self.d),axis=1)))

    def predict_single_goal(self,start_deg,*,rate,peak,floor_m,timeout,poll):
        """No port I/O: forecast endpoint-only use of original controller IK.

        Fixed tick software model, not physical proof. The observed runtime
        path must also remain in the checked tube. No fallback to many goals.
        """
        q=np.radians(start_deg)
        target=self.kin.fk(np.radians(self.q[-1]))
        dt=1./rate
        worst=0.
        forecast=[]
        lo=np.degrees(self.kin.lower_limits)+2.;hi=np.degrees(self.kin.upper_limits)-2.
        for i in range(min(16000,math.ceil(timeout/dt))):
            if i%10==0:poll()
            q_deg=np.degrees(q)
            forecast.append(q_deg)
            f=self.kin.fk(q)
            distance=self.route_distance(q_deg)
            worst=max(worst,distance)
            if (not np.isfinite(q_deg).all() or np.any(q_deg<=lo) or np.any(q_deg>=hi)
                or f.position[2]<floor_m or distance>.80):
                raise ValueError("本段只发终点会离开已核验路径；未下发，须重算过渡位")
            dxy=np.linalg.norm(f.position-target.position)
            dr=abs(self.kin.orientation_error_rad(target.rotation,f.rotation))
            if dxy<=5e-4 and dr<=math.radians(.25):
                if not pose_match(self.kin,q_deg,self.q[-1]): break
                fqs=np.asarray(forecast)
                if any(np.min(np.max(np.abs(fqs-r),axis=1))>1.25 for r in self.q):
                    raise ValueError("单终点会跳过已核验的关键过渡；未下发")
                return target,worst
            s=self.kin.min_singular_value(q)
            scale=float(np.clip(s/.02,.35,1.)) if s<.02 else 1.
            damping=self.kin.default_damping+.07*(1.-scale)
            nxt=self.kin.solve_ik_step(q,target.position,target.rotation,dt=dt,
                 orientation_cost=self.kin.default_orientation_cost,damping=damping)
            q=q+np.clip(nxt-q,-peak*dt,peak*dt)
        raise ValueError("本段终点在原笛卡尔模型下未收敛；未下发")

class CannotRoute(ValueError): pass

class BranchMismatch(CannotRoute):
    """Diagnostic residual only. No failed trajectory can become a leg."""
    def __init__(self,q):
        super().__init__("终点逆解构型与任务交接不符")
        self.predicted=q.copy()


def corrected_vias(start,mid,goal,forecast,speed,poll):
    """Bounded shooting method for free space only, no controller writes.

    Optimize the intermediate FK pose, keeping the requested endpoint fixed.
    Finite differences measure how the native solver's joint-branch residual
    at BOTH handoffs responds to changes in the via. All proposed vias must
    subsequently pass the ordinary forecasts and full geometry validation.
    """
    def residual(x):
        q=start
        errors=[]
        for ref in (mid+x,goal):
            poll()
            try:
                _,trace=forecast(q,ref,speed)
                q=trace[-1]
            except BranchMismatch as exc:
                q=exc.predicted
            except CannotRoute:
                return None
            errors.extend(q-ref)
        return np.r_[errors,.025*x]

    x=np.zeros(7)
    for _ in range(7):
        e=residual(x)
        if e is None or np.max(abs(e[:14]))<=.65:return
        columns=[]
        for step in 2.*np.eye(7):
            trial=residual(x+step)
            columns.append(np.zeros_like(e) if trial is None else (trial-e)/2.)
        try:dx=np.linalg.lstsq(np.column_stack(columns),-e,rcond=.03)[0]
        except np.linalg.LinAlgError:return
        if not np.isfinite(dx).all() or np.linalg.norm(dx)<.01:return
        x=np.clip(x+dx,-12.,12.)
        yield mid+x


def tcp_only(kin,q):
    """Same configured TCP and transform without serializing visual link poses."""
    import pinocchio as pin
    pin.forwardKinematics(kin.model,kin.data,q)
    frame=pin.updateFramePlacement(kin.model,kin.data,kin.model.getFrameId("tcp"))
    return kin._R_wb@frame.translation,kin._R_wb@frame.rotation


def branch_step(kin,q,position,rotation,dt,damping,max_step,reference):
    """One Pink Cartesian step. Preserve the velocity direction under saturation."""
    nxt=kin.solve_ik_step(q,position,rotation,dt=dt,orientation_cost=kin.default_orientation_cost,
                          damping=damping,posture_cost=.12,q_posture=reference)
    delta=nxt-q
    return q+delta*min(1.,max_step/max(1e-12,float(np.max(np.abs(delta)))))

def predict_native_leg(kin,start,reference,*,rate,peak,floor_m,timeout,poll,guided=False):
    """Model original (unchanged) Cartesian interpolation for sweep validation."""
    q=np.radians(start)
    target=kin.fk(np.radians(reference))
    if guided:
        from types import SimpleNamespace
        target=SimpleNamespace(position=target.position,rotation=target.rotation,rpy=target.rpy,
                               posture=np.radians(reference))
    dt=1./rate
    trace=[]
    lo=np.degrees(kin.lower_limits)+2.;hi=np.degrees(kin.upper_limits)-2.
    for i in range(min(16000,math.ceil(timeout/dt))):
        if i%12==0:poll()
        deg=np.degrees(q); position,rotation=tcp_only(kin,q)
        if (not np.isfinite(deg).all() or np.any(deg<=lo) or np.any(deg>=hi)
                or position[2]<floor_m):
            raise CannotRoute("原生直达会触及工作范围或关节保护")
        trace.append(deg)
        if (np.linalg.norm(position-target.position)<=5e-4 and
            abs(kin.orientation_error_rad(target.rotation,rotation))<=math.radians(.25)):
            if not pose_match(kin,deg,reference,check_branch=False):
                raise CannotRoute("末端预测误差超过设置")
            return target,np.asarray(trace)
        s=kin.min_singular_value(q)
        scale=float(np.clip(s/.02,.35,1.)) if s<.02 else 1.
        if guided:
            q=branch_step(kin,q,target.position,target.rotation,dt,
                          kin.default_damping+.07*(1.-scale),peak*dt,target.posture)
            continue
        nxt=kin.solve_ik_step(q,target.position,target.rotation,dt=dt,
             orientation_cost=kin.default_orientation_cost,damping=kin.default_damping+.07*(1.-scale))
        q=q+np.clip(nxt-q,-peak*dt,peak*dt)
    raise CannotRoute("原笛卡尔模型未到位")

def sparse_plan(start,path,forecast,check,*,poll=lambda:None,options=((1.,),(.50,1.),(.33,.67,1.))):
    """Longer plans are tried only if the whole shorter candidate is rejected."""
    last=None
    for fractions in options:
        if not 1<=len(fractions)<=3 or fractions[-1]!=1.:raise ValueError("无效的过渡位")
        legs=[]; q=np.asarray(start)
        try:
            for t in fractions:
                poll()
                ref=np.asarray(path(t),float)
                f,trace=forecast(q,ref)
                check(trace)
                legs.append((ref,f,trace));q=trace[-1]
            return legs
        except CannotRoute as exc:
            last=exc
    raise CannotRoute(f"直达与最多两个过渡位均不合适；未下发：{last}")

def trace_distance(trace,q):
    t=np.asarray(trace)
    return float(np.min(np.max(abs(t-np.asarray(q)),axis=1)))


def paced_plan(start,path,forecast,validate,*,rate,peak,thresholds,feed,poll,free=False,hint=None,check_timing=None):
    """Search in order of write count. Cache only within one observation.
    Forecast all legs before spending time on cloud and swept-volume checks.
    """
    reduced=float(min(thresholds))*min(.9,feed/2.)
    reduced=min(peak,reduced)
    rates=tuple(dict.fromkeys((peak,min(peak,reduced),min(peak,reduced*2/3))))
    cache={}
    def candidate(refs,speed):
        legs=[]
        q=np.asarray(start,float)
        for ref in refs:
            poll()
            key=(speed,q.tobytes(),ref.tobytes())
            if key not in cache:
                try:
                    target,trace=forecast(q,ref,speed)
                    velocities=np.abs(np.radians(np.diff(trace,axis=0)))*rate
                    if np.any(velocities>thresholds+1.e-9):
                        raise CannotRoute("预测速度与阶段反馈上限冲突")
                    cache[key]=(target,trace)
                except CannotRoute as exc:
                    cache[key]=str(exc)
            value=cache[key]
            if isinstance(value,str):raise CannotRoute(value)
            target,trace=value
            legs.append((ref,target,trace))
            q=trace[-1]
        return legs,speed

    goal=np.asarray(path(1.),float)
    def candidates():
        for speed in rates:yield [goal],speed
        if hint is not None:
            vias,preferred=hint
            if len(vias)==1 and preferred<=peak:
                yield [*vias,goal],preferred
        for t in (.5,.33,.67,.15,.85):
            via=np.asarray(path(t),float)
            for speed in rates[:2]:yield [via,goal],speed
        if free:
            # Refine a previously feasible via against the new measured
            # start before exploring other initial guesses.
            seeds=[(np.asarray(path(t),float),reduced) for t in (.5,.33,.67,.4,.6)]
            if rate<100 and best is None:
                # Match the angular increment of a nominal 100 Hz tick and
                # recompute the forecast at the measured rate.
                matched=max(.075,reduced*rate/100.)
                if matched<reduced:
                    seeds.extend((np.asarray(path(t),float),matched) for t in (.5,.33,.67))
            if hint is not None and len(vias)==1 and preferred<=peak:
                seeds.insert(0,(vias[0],preferred))
            for mid,v in seeds:
                for via in corrected_vias(start,mid,goal,forecast,v,poll):
                    yield [via,goal],v
        if hint is not None and len(vias)==2 and preferred<=peak:
            yield [*vias,goal],preferred
        for a,b in ((.33,.67),(.25,.75),(.15,.5),(.5,.85)):
            for speed in rates:
                yield [np.asarray(path(a),float),np.asarray(path(b),float),goal],speed
        if free and best_error>=1.1:
            # A short first leg provides an alternative seed for a two-leg
            # finish, still within the three-target budget.
            for a in (.15,.3,.1):
                via=np.asarray(path(a),float)
                try:
                    _,prefix=forecast(start,via,reduced)
                except CannotRoute:continue
                for b in (.5,.7):
                    for mid in corrected_vias(prefix[-1],np.asarray(path(b),float),goal,forecast,reduced,poll):
                        yield [via,mid,goal],reduced
    reasons={}
    best=None
    best_error=math.inf
    for refs,speed in candidates():
        if best is not None and len(refs)>len(best[0]) and (len(best[0])==1 or best_error<1.1):
            return best
        try:
            legs,speed=candidate(refs,speed)
            worst=max(float(np.max(abs(ref-trace[-1]))) for ref,_,trace in legs)
            if worst>=best_error:continue
            if check_timing is not None:
                worst=max(worst,check_timing(legs,speed))
            if worst<best_error:
                for _,_,trace in legs:
                    poll()
                    validate(trace)
                best=(legs,speed)
                best_error=worst
            # Prefer margin, never reject a qualified route on this score.
            if best_error<=.85:return best
        except CannotRoute as exc:
            key=str(exc)
            reasons[key]=reasons.get(key,0)+1
    if best is not None:return best
    summary=sorted(reasons,key=reasons.get,reverse=True)[:3]
    raise CannotRoute("未下发，候选失败："+" / ".join(summary))


def timing_sensitivity(kin,legs,speed,rate,floor,timeout,poll):
    # The native loop uses wall time. Compare alternatives under modest tick
    # jitter without changing the configured servo rate or arrival tolerance.
    worst=0.
    for factor in (1.05,1.10,1.025,1.075):
        start=legs[0][2][0]
        for ref,target,nominal_trace in legs:
            _,trace=predict_native_leg(kin,start,ref,rate=rate/factor,peak=speed,
                floor_m=floor,timeout=timeout,poll=poll,guided=hasattr(target,"posture"))
            start=trace[-1]
            worst=max(worst,float(np.max(abs(start-nominal_trace[-1]))))
    # An initially busy host can also speed up during the motion. Rank
    # shorter-period sensitivity without modifying any arrival gate.
    if rate<100:
        for faster in (min(100.,rate+5),min(100.,rate+10)):
            start=legs[0][2][0]
            for ref,target,nominal_trace in legs:
                try:
                    _,trial=predict_native_leg(kin,start,ref,rate=faster,peak=speed,
                        floor_m=floor,timeout=timeout,poll=poll,guided=hasattr(target,"posture"))
                except CannotRoute:
                    return max(worst,2.)
                start=trial[-1]
                worst=max(worst,float(np.max(abs(start-nominal_trace[-1]))))
    return worst


def observed_rate(arm,nominal):
    """Estimate planning dt from recent actual send intervals, no bus I/O."""
    ring=getattr(arm,"_cycle_log",None)
    if ring is None:return nominal
    recent=getattr(ring,"recent",None)
    rows=recent(128)[::-1] if recent else ring.read(max(0,ring.counter-128),128)["rows"]
    if len(rows)<25:return nominal
    periods=np.diff([r[1] for r in rows])
    periods=periods[(periods>0)&(periods<.05)]
    if len(periods)<24:return nominal
    # Quantize the estimate to avoid changing plans for sampling noise.
    return min(nominal,max(20.,5.*round(1./np.mean(periods)/5.)))


def automatic_plan(origin,path,forecast,validate,rate,peak,thresholds,feed,poll,timing,contact=True,direct_only=False,prefer_guided=False,**kw):
    # Keep the original one-pose case first, then try the same IK with a
    # branch reference. The reference is never sent as a joint setpoint.
    # Operator feed selects a nominal pace, not a measured speed fault limit.
    # Keep familiar 200% behaviour. Every segment has the same 1.5 ceiling.
    nominal=.207 if contact else .36
    speed=min(peak,nominal*feed/2. if feed<=2 else nominal+(peak-nominal)*(feed-2.)/3.)
    reasons=[]
    for fractions in ((1.,),(.5,1.),(.33,.67,1.)):
        if direct_only and len(fractions)>1:break
        choices=[(False,speed),(True,speed)] if len(fractions)==1 else [(True,speed)]
        if direct_only and speed>nominal:choices.extend([(False,nominal),(True,nominal)])
        for guided,v in (choices[::-1] if prefer_guided else choices):
            try:
                q=origin
                legs=[]
                for u in fractions:
                    poll()
                    ref=np.asarray(path(u),float)
                    target,trace=forecast(q,ref,v,guided)
                    if np.any(abs(np.radians(np.diff(trace,axis=0)))*rate>thresholds+1.e-9):
                        raise CannotRoute("预测速度超出该阶段反馈上限")
                    legs.append((ref,target,trace))
                    q=trace[-1]
                if timing(legs,v)>1.5:raise CannotRoute("时序变化下交接不稳")
                for _,_,trace in legs:validate(trace)
                return legs,v
            except CannotRoute as exc:reasons.append(str(exc))
    if direct_only:raise CannotRoute("单目标预演失败："+"/".join(dict.fromkeys(reasons)))
    try:
        return paced_plan(origin,path,forecast,validate,rate=rate,peak=speed,thresholds=thresholds,
                          feed=feed,poll=poll,check_timing=timing,**kw)
    except CannotRoute as exc:
        raise CannotRoute(str(exc)+"；构型引导候选："+reasons[-1]) from exc
