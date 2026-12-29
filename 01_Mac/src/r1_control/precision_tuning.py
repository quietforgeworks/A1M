"""R1-7A adapter for Black AI robotune, not a second hardware controller."""
from __future__ import annotations
import math
import numpy as np
from .robotune_core.data import LogData,STATES,MOTIONS
from .robotune_core.analysis import analyze
from .robotune_core.objective import cost
from .robotune_core.search import BayesOpt
from .motion_identification import summarize_cycle,accept,compare
from .cartesian_calibration import trial_fitted

BUDGET=10
# Joint half-range (degrees), reference peak speed (rad/s). Each cycle
# traverses centre -> one extreme -> opposite extreme -> centre.
LADDER=((4.,.080),(4.,.051),(2.4,.045),(2.4,.033),(1.6,.030),(1.6,.024),
        (.90,.019),(.45,.012),(.20,.008),(.08,.004),(.025,.002))
WEIGHTS={'track_rms_moving_mrad':.42,'track_max_mrad':.12,
         'stop_error_mrad':.25,'reverse_error_mrad':.16,'tail_jitter_mrad':.05}

def ladder(radius):
    for k,(amp,speed) in enumerate(LADDER):
        r=min(radius,amp)
        yield r,min(speed,math.radians(r)*2.1875/.48),(-1)**k

def analyze_run(record):
    summary=summarize_cycle(record)
    if not summary:return None
    t,q,tau,cmd,i,label=record
    # Condition the drive by going to the first extreme. Do not use that
    # leg to compare candidates with different prior loading histories.
    index=int(np.argmax(cmd[:,i]*summary['direction']))
    # Compute reference velocity before slicing so the last incoming sample
    # at the first extreme is not misclassified as a long rest.
    ref=np.gradient(cmd,t,axis=0)[index:]
    t=t[index:]-t[index]; q=q[index:]; tau=tau[index:];cmd=cmd[index:]
    if len(t)<20:return None
    dq=np.gradient(q,t,axis=0)
    ff=kp=np.full_like(q,np.nan)
    missing=['gripper_width']
    if hasattr(record,'telemetry'):
        dq,ff,kp,kd=(x[index:] for x in record.telemetry)
        if not all(np.isfinite(x).all() for x in (dq,ff,kp,kd)):return None
        summary['command_peaks']={name:float(np.max(abs(x[:,i]))) for name,x in
                                  [('kp',kp),('kd',kd),('tau_ff_nm',ff)]}
    else:missing+=['tau_ff','kp']
    moving=abs(ref[:,i])>1.e-4
    log=LogData(t,np.where(moving,STATES.index('MOVING'),STATES.index('ENABLED')),
        np.where(moving,MOTIONS.index('TRAJECTORY'),MOTIONS.index('HOLD')),
        q,dq,tau,cmd,ref,ff,kp,
        np.full(len(t),np.nan),meta={'imported':{'missing':missing}})
    analysis=analyze(log,joints=[i+1])
    measures=analysis['joints'][f'j{i+1}']
    for key,source in [('stop_error_mrad','end'),('tail_jitter_mrad','jitter')]:
        measures[key]=math.radians(summary[source])*1000
    measures['reverse_error_mrad']=math.radians(max(summary['positive'],summary['negative']))*1000
    if 'track_rms_moving_mrad' not in measures:return None
    complete=all(measures.get(k) is not None for k in ('settle_ms','overshoot_pct','rest_vel_noise_mrad_s'))
    # Robotune ignores steps below 0.5 degrees. Do not score absent features as zero.
    if hasattr(record,'telemetry') and (measures.get('rest_vel_noise_mrad_s') is None
            or (summary['amplitude']>1.2 and not complete)):return None
    objective='tracking' if complete else WEIGHTS
    summary['ref_peak']=float(np.max(abs(ref[:,i])))
    summary['ref_travel']=float(np.sum(abs(np.diff(cmd[:,i]))))
    summary['move_s']=float(np.sum(np.diff(t)[moving[:-1]]))
    summary.update(robotune=measures,observations=analysis['observations'],
                   objective='tracking' if complete else 'micro',
                   cost=cost(analysis,objective)['cost'],rms_mrad=measures['track_rms_moving_mrad'],
                   max_mrad=measures['track_max_mrad'])
    return summary

def proposal(base,point):
    # Bound the adjustment to the existing free-motion feed-forward budget.
    return dict(base,gain_mode='motor_v1',scale=float(.85+.30*point[0]),knee=float(.004+.020*point[1]),
                reversal_gain=float(.15*point[2]),kp_trim=float(.14*point[3]),
                kd_trim=float(.18*point[4]),ki=float(1.4*point[5]))

def choose(key,base,radius,cycle,notify,report):
    i=int(key)-1
    optimizer=BayesOpt(6,x0=np.array([np.clip((base['scale']-.85)/.30,0.,1.),.4,.55,.35,.35,.3]),
                       n_init=6,seed=329+i)
    history=report['search']=[]
    best=None
    reference=None
    for k in range(BUDGET):
        point=optimizer.ask()
        candidate=proposal(base,point)
        notify(f'J{key} · 贝叶斯搜索 {k+1}/{BUDGET}',k/(BUDGET+8))
        with trial_fitted({key:candidate}):
            data=cycle(i,min(radius,1.75),.039,1,f'candidate{k}',True)
        metrics=analyze_run(data)
        valid=(metrics and metrics['response']>=.2*metrics['amplitude']
               and math.isfinite(metrics['cost']))
        if valid:
            if reference is None:reference=metrics
            valid=same_reference(reference,metrics)
        value=metrics['cost'] if valid else 1.e6
        optimizer.tell(point,value)
        history.append(dict(point=point.tolist(),parameters=candidate,metrics=metrics,valid=bool(valid)))
        if valid and (best is None or value<best[0]):best=(value,candidate)
    if best is None:
        report['result']='搜索未取得有效响应'
        return None
    candidate=best[1]
    report['candidate']=candidate
    return candidate

BENCH=((2.1,.043,1),(2.1,.043,-1),(.36,.014,1),(.36,.014,-1))

def measure(record,tool):
    from .usbc.geometry_usb import tip_pose
    item=analyze_run(record)
    if item is None:return None
    t,q,tau,c,i,label=record
    start=int(np.argmax(c[:,i]*item['direction']))
    mm=[];degrees=[]
    for k in range(start,len(t),3):
        p,r=tip_pose(np.degrees(q[k]),tool)
        dest,ref=tip_pose(np.degrees(c[k]),tool)
        mm.append(np.linalg.norm(dest-p))
        degrees.append(np.degrees(np.arccos(np.clip((np.trace(ref.T@r)-1)*.5,-1.,1.))))
    item.update(tip_rms_mm=float(np.sqrt(np.mean(np.square(mm)))),
        tip_p95_mm=float(np.percentile(mm,95)),angle_rms_deg=float(np.sqrt(np.mean(np.square(degrees)))),
        tip_end_mm=float(np.median(mm[-3:])))
    return item

def same_reference(a,b):
    if a.get('objective')!=b.get('objective'):return False
    for k,relative,absolute in [('ref_peak',.12,.001),('ref_travel',.01,1e-5),('move_s',.12,.06)]:
        if abs(a[k]-b[k])>max(absolute,relative*a[k]):return False
    return True

def stable_pair(a,b):
    if not compare(a,b) or not same_reference(a,b):return False
    for flag in ('ringing','chatter','rest_oscillation'):
        if b['robotune']['diagnosis'][flag] and not a['robotune']['diagnosis'][flag]:return False
    return all(b[k]<=a[k]+margin for k,margin in
               [('jitter',.015),('overshoot',.02),('end',.025),('p95',.015),('effort',.12)])

def passed(old,new):
    if len(old)!=len(BENCH) or len(new)!=len(old):return False
    pairs=list(zip(old,new))
    if not accept(pairs[:2]):return False
    for a,b in pairs:
        if not stable_pair(a,b):return False
    for block in (pairs[:2],pairs[2:]):
        if sum(b['cost'] for a,b in block)>=sum(a['cost'] for a,b in block):return False
    return all(np.mean([b[k] for a,b in pairs])<=np.mean([a[k] for a,b in pairs])+eps
               for k,eps in [('angle_rms_deg',.01),('tip_rms_mm',.03),('mean',0.)])

def aggregate(report):
    valid=[(a,b) for rec in report.values() for a,b in zip(rec.get('old',[]),rec.get('final',[])) if a and b]
    if not valid:return {}
    out={}
    for key in ('tip_rms_mm','tip_p95_mm','angle_rms_deg','positive','negative','end','mean'):
        before,after=[float(np.mean([pair[i][key] for pair in valid])) for i in range(2)]
        out[key]=[before,after,round(100*(1.-after/before),2) if before>1.e-9 else None]
    return out

def report_html(report):
    from html import escape
    fields=[('tip_rms_mm','末端位置 RMS · mm'),('angle_rms_deg','末端角度 RMS · °'),
            ('positive','正向角误差 · °'),('negative','反向角误差 · °'),
            ('end','回位角误差 · °'),('tip_p95_mm','末端位置 P95 · mm')]
    def fmt(a,b):
        v=f'{a:.4f} → {b:.4f}'
        if a>1e-8:v+=f' ({100*(1-b/a):+.1f}%)'
        return v
    def table(items):
        rows=''
        for axis,rec in items:
            summary=aggregate({axis:rec})
            rows+='<tr><th>'+escape(axis)+'</th><td>'+escape(rec['result'])+'</td>'+''.join(
                '<td>'+(fmt(*summary[k][:2]) if k in summary else '—')+'</td>' for k,_ in fields)+'</tr>'
        return '<table><tr><th>轴</th><th>结果</th>'+''.join('<th>'+n+'</th>' for k,n in fields)+'</tr>'+rows+'</table>'
    html="""<!doctype html><meta charset=utf-8><title>R1-7A 运动精度复测</title>
    <style>body{font:15px system-ui;color:#173557;background:#f3f6fa;padding:24px}
    table{background:white;border-collapse:collapse;font-variant-numeric:tabular-nums}
    th,td{text-align:left;padding:12px;border-bottom:1px solid #e0e8ef}th{color:#086d69}
    p{max-width:930px;line-height:1.6}h1{font-size:26px}</style><h1>R1-7A 运动精度复测</h1>
    <p>旧参数 → 最终参数（误差下降比例，负数表示变差）。只统计有前后配对的轨迹，按段等权。角度来自关节反馈，末端位置和方向由编码器及工具模型反算，不能代替外部测量。各轴的“通过”指独立验证通过，是否持久化以工作台提示为准。</p>"""
    total=aggregate(report)
    for k,n in fields[:2]:
        if k in total:html+=f'<h2>{n}　{fmt(*total[k][:2])}</h2>'
    html+=table(report.items())
    for i,(radius,speed,sign) in enumerate(BENCH):
        rows=[(key,dict(result=rec['result'],old=rec['old'][i:i+1],final=rec['final'][i:i+1])) for key,rec in report.items()]
        html+=f'<h2>第 {i+1} 组 · 最大 ±{radius}° · {speed} rad/s · 首段{"正向" if sign>0 else "反向"}</h2>'+table(rows)
    html+='<h2>原版诊断 · 旧参数 → 候选</h2><p>前两组为双向阶跃回中，后两组为微动往返。静置窗口从停止后 0.5 秒开始。— 表示无有效数据。候选可能已回滚。</p>'
    for key,rec in report.items():
        for n,(a,b) in enumerate(zip(rec['old'],rec.get('new',[])),1):
            if not a or not b:continue
            def describe(x):
                m=x['robotune']
                return escape(str(m['diagnosis']['regime']))+f" · 跟踪 RMS {x['rms_mrad']} mrad · 超调 {m.get('overshoot_pct','—')}% · 稳定时间 {m.get('settle_ms','—')} ms · 静止误差 RMS {m.get('rest_err_rms_mrad','—')} mrad"
            html+=f'<p>J{key} 第 {n} 组　{describe(a)}<br>→ {describe(b)}</p>'
    return html
