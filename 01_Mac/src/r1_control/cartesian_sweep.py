"""One-click, real-arm low-speed identification with independent verification.
Use the existing Cartesian route writer. No home, mode, gripper or bus changes.
"""
import math,time,json
from pathlib import Path
from datetime import datetime
import numpy as np
from .cartesian_trajectory import CartesianTrajectory
from .legacy_local_transport import InProcessArm
from .protection import ARM_SPEED_LIMIT_RAD_S

AXES=tuple(range(7))
SPEEDS=(.019,.025,.025,.019)
CHECK_SPEED=.022
RADIUS=4.0

def targets(origin,axis,radius,sign):
    for offset in (sign*radius,-sign*radius,0.):
        point=origin.copy()
        point[axis]+=offset
        yield point

def segment(command,actual,goal,speed,trial):
    from geometry import verify_paper_trace
    route=CartesianTrajectory.build(np.linspace(command,goal,7),command,actual,
        speed,np.full(7,ARM_SPEED_LIMIT_RAD_S),smooth_pacing=True,jerk_continuous=True)
    for trace in route.validation_paths():
        verify_paper_trace(trace,'低速标定')
    route.free_alignment=trial
    route.compare_hold=trial
    return route

def score(record):
    t,q,tau,cmd,axis,_=record
    if len(t)<40 or not all(np.isfinite(x).all() for x in (t,q,tau,cmd)):return None
    if np.min(np.diff(t))<=0 or np.max(np.diff(t))>.045:return None
    x,y=cmd[:,axis],q[:,axis]
    if np.ptp(y)<max(math.radians(.12),.2*np.ptp(x)):return None
    moving=np.abs(np.gradient(x,t))>.002
    if moving.sum()<24:return None
    errors=np.degrees(np.abs(x-y))
    return np.array([np.mean(errors[moving]),np.percentile(errors,95)])

def improves(old,new):
    a,b=score(old),score(new)
    if a is None or b is None or new[4]!=old[4]:return False
    return bool(b[0]<.98*a[0] and b[1]<=a[1]+.015)

class Recording(tuple):
    """Preserve the six-field identification input alongside control telemetry."""

def experiment_goals(center,axis,radius,sign,group):
    goals=list(targets(center,axis,radius,sign))
    # Two signed step-and-return experiments on the large validation pair.
    if group in {phase+str(k) for phase in ('old','new','final') for k in (0,1)}:
        goals.insert(1,center.copy())
    return goals

class Sweep:
    def __init__(self,desktop,notify):
        self.d=desktop
        self.arm=desktop.arm
        self.io=InProcessArm(self.arm)
        self.notify=notify
        self.archive={}
        self.report={}
        self.centers={}
        self.paths={}
        self.sequence=-1
        self.stamps=None
    def poll(self):
        if self.d.cancel.is_set() or self.d.stop.is_set():raise InterruptedError
    def read(self):
        from hardware import healthy
        self.poll()
        state,_=self.d.op.feedback(grip=True)
        s=healthy(state,modes=('cartesian',),moving=True,native_cartesian=True)
        return s
    def sample(self,rows):
        with self.arm._lock:
            snap=self.arm._snapshot
            if not snap or not snap.all_arm_ready:return
            seq=self.arm._feedback_sequence
            stamps=np.array([j.stamp_ns for j in snap.arm])
            if seq==self.sequence or (self.stamps is not None and np.any(stamps<=self.stamps)):return
            self.sequence=seq;self.stamps=stamps
            commands=getattr(self.arm,'_alignment_commands',None)
            if not commands:return
            stamp,commands=commands
            rows.append((stamp,*[np.array([getattr(j,key) for j in snap.arm])
                         for key in ('q','tau')],self.arm._q_cmd.copy(),
                         np.array([j.dq for j in snap.arm]),
                         *[np.array([getattr(c,k) for c in commands]) for k in ('tau','kp','kd')]))
    def route(self,goal,speed,trial,rows,*,path=None,tool=None):
        from drive import qdeg
        for _ in range(5):
            s=self.read()
            if s.get('cartesian_trajectory_active'):raise RuntimeError('已有轨迹在执行')
            with self.arm._lock:cmd=np.degrees(self.arm._q_cmd.copy())
            speed=min(speed,s['stream_cap'])
            if path is None:
                r=segment(cmd,qdeg(s),goal,speed,trial)
            else:
                from geometry import verify_paper_trace
                from .usbc.geometry_usb import tip_pose
                actual=qdeg(s)
                if max(abs(cmd-path[0]))>.04 or max(abs(actual-path[0]))>.35:
                    raise RuntimeError('末端轨迹起点与模板不一致')
                r=CartesianTrajectory.build(path,cmd,actual,speed,
                    np.full(7,ARM_SPEED_LIMIT_RAD_S),smooth_pacing=True,jerk_continuous=True)
                for trace in r.validation_paths():
                    verify_paper_trace(trace,'末端轨迹复测')
                    if any(tip_pose(q,tool)[0][2]<tool['face_z_mm']+12 for q in trace):
                        raise RuntimeError('末端轨迹净空不足')
                r.free_alignment=r.compare_hold=True
            self.poll()
            if self.io.cartesian_trajectory(r):break
            self.arm.wait_feedback(s['feedback_sequence'],.03)
        else:raise RuntimeError('起点仍在移动')
        end=time.monotonic()+r.duration*2+3
        quiet=None
        while time.monotonic()<end:
            s=self.read()
            self.sample(rows)
            if not s['cartesian_trajectory_active']:
                if r.elapsed+1.e-7<r.duration:raise InterruptedError
                if max(abs(j['dq_rad_s']) for j in s['joints'])<.035:
                    if quiet is None:quiet=time.monotonic()
                    if time.monotonic()-quiet>(.84 if trial else .12):return
                else:quiet=None
            self.io.wait_feedback(s['feedback_sequence'],.024)
        raise RuntimeError('未能确认停稳')
    def cycle(self,axis,radius,speed,sign,group,trial=False):
        rows=[]
        self.sample(rows)
        center=self.centers.get(axis,self.origin)
        if not np.array_equal(center,self.origin):
            self.route(center,.035,False,[])
            rows.clear()
            self.sample(rows)
        for goal in experiment_goals(center,axis,radius,sign,group):
            self.route(goal,speed,trial,rows)
        self.poll()
        if not np.array_equal(center,self.origin):self.route(self.origin,.035,False,[])
        if len(rows)<10:raise RuntimeError('反馈数据不足')
        t,q,tau,cmd,dq,ff,kp,kd=map(np.asarray,zip(*rows))
        self.archive[f'J{axis+1}_{group}']=np.column_stack([t,q,tau,cmd,dq,ff,kp,kd])
        data=Recording((t,q,tau,cmd,axis,group))
        data.telemetry=(dq,ff,kp,kd)
        return data
    def allowed(self,axis,actual,tool):
        from geometry import verify_paper_trace
        from .usbc.geometry_usb import tip_pose
        for radius in (RADIUS,3.,2.,1.4,.9,.65,.45):
            center=self.origin.copy()
            if axis==5:
                center[axis]=np.clip(center[axis],-27.8+radius,27.8-radius)
                if abs(center[axis]-self.origin[axis])+radius>RADIUS+1e-6:continue
            trace=np.tile(self.origin,(25,1))
            trace[:,axis]=np.linspace(min(self.origin[axis],center[axis]-radius),
                                      max(self.origin[axis],center[axis]+radius),len(trace))
            try:
                verify_paper_trace(trace,'标定范围')
                verify_paper_trace(trace+actual-self.origin,'实测范围')
            except RuntimeError:continue
            # Check both measured and command envelopes at this pose.
            paths=[trace,trace+actual-self.origin]
            if min(tip_pose(q,tool)[0][2] for path in paths for q in path)<tool['face_z_mm']+12.:continue
            if any(np.linalg.norm(tip_pose(q,tool)[0]-tip_pose(self.origin if path is trace else actual,tool)[0])>42.
                   for path in paths for q in path[::3]):continue
            self.centers[axis]=center
            return radius
        return None
    def path_bench(self, phase, plans, tool):
        from .cartesian_validation import measure
        for name, segments in plans.items():
            self.notify('末端轨迹复测',f'{phase} · {name}',.94 if phase=='复测' else .115)
            rows=[]
            for path in segments:
                self.route(path[-1],.025,True,rows,path=path,tool=tool)
            self.archive[f'{name}_{phase}']=np.column_stack(list(map(np.asarray,zip(*rows))))
            self.paths.setdefault(phase,{})[name]=measure(rows,tool)

    def run(self):
        from .cartesian_calibration import fit_samples,trial_fitted,apply_fitted
        from .usbc.geometry_usb import profile
        from drive import qdeg
        self.d.op.usable()
        self.d.confirm_still()
        s=self.read()
        if s.get('cartesian_trajectory_active'):raise RuntimeError('已有轨迹在执行')
        with self.arm._lock:self.origin=np.degrees(self.arm._q_cmd.copy())
        tool=profile()
        from .precision_tuning import BENCH,ladder,choose,measure,passed,aggregate
        from .cartesian_calibration import live_parameters
        self.baseline=dict(live_parameters())
        options={i:self.allowed(i,qdeg(s),tool) for i in AXES}
        active=[i for i in AXES if options[i] is not None]
        report=self.report
        for i in AXES:
            report[str(i+1)]={'radius':options[i],'old':[],'new':[],'final':[],
                'result':'待复测' if i in active else '超出该轴标定范围'}
        if not active:return unchanged('当前位置无可用往返空间，保留原值')
        if not self.arm.config.cartesian_alignment_friction:
            return unchanged("精调补偿开关已关闭，参数未改动")
        def bench(name,base):
            for j,i in enumerate(active):
                for k,(amp,speed,sign) in enumerate(BENCH):
                    title={'old':'旧参数基准','new':'候选参数同轨迹复测','final':'最终参数同轨迹复测'}[name]
                    kind='双向阶跃与静置' if k<2 else '微动往返与静置'
                    self.notify(title,f'J{i+1} · {k+1}/4 · {kind}' ,base+.115*(j+k/4)/len(active))
                    data=self.cycle(i,min(options[i],amp),speed,sign,f'{name}{k}',True)
                    report[str(i+1)][name].append(measure(data,tool))
        samples=[];candidates={};kept={}
        with self.io.lease():
            from .cartesian_validation import plans, passes
            path_plans=plans(self.origin,qdeg(self.read()),tool)
            if len(path_plans)!=2:
                return unchanged('当前位置无法安全完成直线和八字，保留原参数')
            bench('old',0.)
            self.path_bench('基准',path_plans,tool)
            for i in active:
                rec=report[str(i+1)]
                if any(x is None for x in rec['old']):
                    rec['result']='基准反馈不足'
                    return unchanged(f'J{i+1} 基准反馈不足，停止搜索，保留原值')
            for j,i in enumerate(active):
                schedule=list(ladder(options[i]))
                for k,(amp,speed,sign) in enumerate(schedule):
                    self.notify('多尺度辨识',f'J{i+1} · ±{amp:g}° · {speed:.3f} rad/s',
                                .12+.34*(j+k/len(schedule))/len(active))
                    data=self.cycle(i,amp,speed,sign,f'train{k}')
                    samples.append(data)
                    from .motion_identification import summarize_cycle
                    report[str(i+1)].setdefault('response',[]).append(summarize_cycle(data))
            self.notify('拟合摩擦与死区','分角度、速度、正反方向留组验证',.46)
            fitted=fit_samples(samples)
            for j,i in enumerate(active):
                self.poll()
                key=str(i+1)
                if key not in fitted:
                    report[key]['result']='双向辨识证据不足'
                    continue
                def notify(detail, fraction, *, index=j):
                    self.notify('robotune 自动调参',detail,.47+.28*(index+fraction)/len(active))
                candidate=choose(key,fitted[key],options[i],self.cycle,notify,report[key])
                if candidate:candidates[key]=candidate
            self.poll()
            if not candidates:
                return unchanged('无有效候选，保留原值')
            with trial_fitted(candidates):
                bench('new',.76)
            for key,value in candidates.items():
                item=report[key]
                if passed(item['old'],item['new']):
                    kept[key]=value
                    item['result']='通过'
                else:item['result']='独立复测未改善或样本不足，保留原值'
            self.poll()
            if kept and kept.keys()!=candidates.keys():
                with trial_fitted(kept):
                    bench('final',.88)
            else:
                for item in report.values():item['final']=item['new']
            # Reject the whole remaining combination on a failed final retest.
            # Do not persist a different subset that has never been tested.
            from .precision_tuning import stable_pair
            for i in active:
                key=str(i+1)
                rec=report[key]
                pairs=list(zip(rec['old'],rec['final']))
                ok=(passed(rec['old'],rec['final']) if key in kept else
                    len(pairs)==len(BENCH) and all(stable_pair(a,b) for a,b in pairs))
                if kept and not ok:
                    for k in kept:report[k]['result']=f'最终组合 J{key} 未通过，全部回滚'
                    kept.clear()
                    break
            with trial_fitted(kept):
                self.path_bench('复测',path_plans,tool)
            if kept and not passes(self.paths['基准'],self.paths['复测']):
                for key in kept:report[key]['result']='末端组合复测退化，全部回滚'
                kept.clear()
            self.d.confirm_still()
            self.poll()
            result=apply_fitted(kept) if kept else unchanged('未通过组合复测，沿用原值')
            if not result['applied']:
                for rec in report.values():
                    rec['rejected_final']=rec['final']
                    rec['final']=[]
                    if rec['result']=='通过':rec['result']='保存失败，已回滚'
        metrics=aggregate(report)
        result['comparison']=metrics
        if not metrics:
            result['comparisonText']='沿用原参数，本轮无已应用的改善数据'
        if metrics:
            a,b,change=metrics['tip_rms_mm']
            desc=f'末端反算 RMS {a:.2f} → {b:.2f} mm'
            if change is not None:desc+=f' · 改善 {change:+.1f}%'
            result['comparisonText']=desc
        return result

def unchanged(message):
    return dict(applied=False,message=message,axes=[],samples=0)

def run_active(desktop,notify,directory):
    if (desktop.sim or not desktop.arm or desktop.block or desktop.kind!='manual'
            or desktop.ai or desktop.pending_ai):
        return unchanged('请在真机原位使能、手动空闲时标定')
    sweep=Sweep(desktop,notify)
    try:
        result=sweep.run()
        return result
    except InterruptedError:
        return unchanged('标定已暂停，保留原参数')
    finally:
        # Lease cancellation leaves the active command held. Never issue a
        # blind return move after cancellation or a feedback fault.
        if sweep.archive:
            try:
                path=Path(directory)/'calibration'
                path.mkdir(exist_ok=True,parents=True)
                stem=path/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                np.savez_compressed(stem.with_suffix('.npz'),**sweep.archive)
                from .precision_tuning import aggregate
                stem.with_suffix('.json').write_text(json.dumps(dict(axes=sweep.report,
                    baseline=sweep.baseline,tool_paths=sweep.paths,columns='time_s q tau q_cmd dq tau_ff kp kd (7 per vector)',
                    applied=bool(result.get('applied')) if 'result' in locals() else False,
                    comparison=aggregate(sweep.report),source='encoder_FK',cancelled=desktop.cancel.is_set()),
                    ensure_ascii=False,indent=2,allow_nan=False))
                from .precision_tuning import report_html
                if 'result' in locals() and sweep.report:
                    from html import escape
                    rows=''.join(
                        '<tr>'+''.join(f'<td>{escape(str(v))}</td>' for v in
                            (phase,name,*(f'{m[k]:.3f}' for k in
                              ('rms_mm','p95_mm','max_mm','end_mm','angle_rms_deg'))))+'</tr>'
                        for phase,paths in sweep.paths.items() for name,m in paths.items())
                    stem.with_suffix('.html').write_text(report_html(sweep.report)+
                        '<h2>直线和八字末端复测</h2><p>误差来自编码器和工具模型反算。</p>'
                        '<table><tr><th>阶段</th><th>轨迹</th><th>RMS mm</th><th>P95 mm</th>'
                        '<th>峰值 mm</th><th>回位 mm</th><th>姿态 RMS °</th></tr>'+rows+'</table>')
                    result['report']=str(stem.with_suffix('.html'))
            except (OSError,ValueError,TypeError) as exc:
                if 'result' in locals():result['message']+=f'；报告写入失败 {exc}'
