"""Tick-driven progress projection for the workbench. No timer animation."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict
from copy import deepcopy
import time
import numpy as np

PHASES={'sweep':'双向摆动','settle':'稳定姿态','measure':'采集反馈力矩','fit':'负载、摩擦与滞后辨识',
        'response':'七轴响应补偿对照','preload':'高位保持预载测量',
        'baseline':'原参数对照','gravity':'负载补偿对照','follow':'摩擦与滞后对照',
        'contour':'轮廓修正对照','gravity_contour':'负载与轮廓复验','blend':'平滑切换负载',
        'restore':'恢复历史参数','check_old':'原参数独立复验','check_new':'候选参数独立复验',
        'verify':'六方向验收','line':'直线运动','prepare':'准备标定','save':'保存结果',
        'local':'孔外定姿标定','station':'定位插入工位'}
SLOTS={'baseline':(.54,.60),'gravity':(.60,.67),'follow':(.67,.74),'contour':(.74,.81),'response':(.74,.88),
       'gravity_contour':(.81,.88),'check_old':(.88,.94),'check_new':(.94,1.)}


def public_profile(profile):
    load=np.asarray(profile.load)
    t=profile.tune
    return dict(mass=float(load[0]),com=(load[1:]*1000/load[0]).tolist(),
                translationScale=float(getattr(t,'translation_scale',1.)),
                lag=(1000.*np.asarray(t.lag)).tolist(),friction=np.degrees(t.friction).tolist(),
                contour=float(t.contour),integral=float(t.integral))


def reason(row):
    if row['passed']:return ''
    err=row['uncertainty_mm']
    reasons=[]
    if row.get('settled_miss'):reasons.append('停稳后未收敛')
    if row['progress_mm']<=0:reasons.append('位移方向不符')
    if max(row['anchor_path_mm'],row['segment_error_mm'])+err>.5:reasons.append('全程偏差超限')
    if max(row['anchor_error_mm'],row['end_error_mm'])+err>row['endpoint_limit_mm']:reasons.append('终点误差超限')
    if row['reverse_mm']+err>.5:reasons.append('反向位移超限')
    return '、'.join(reasons) or '该段未通过'


def summary(rows):
    groups={}
    for r in rows:
        key=r['direction']
        g=groups.setdefault(key,dict(axis=key,count=0,passed=0,pathMM=0.,endMM=0.,reason='',microEndMM=0.))
        g['count']+=1
        g['passed']+=int(r['passed'])
        g['pathMM']=max(g['pathMM'],r['segment_error_mm'],r['anchor_path_mm'])
        g['endMM']=max(g['endMM'],r['end_error_mm'],r['anchor_error_mm'])
        if r['length_mm']<=.5:
            g['microEndMM']=max(g['microEndMM'],r['end_error_mm'],r['anchor_error_mm'])
        if not r['passed'] and not g['reason']:
            g['reason']=f"第 {r['iteration']} 轮 {r['length_mm']:g} mm · "+reason(r)
    return list(groups.values())


class Monitor:
    def __init__(self,model,base,notify):
        self.model=model
        self.data=deepcopy(base)
        self.notify=notify
        self.action=self.data['action']
        self.share=.55 if self.action=='calibrateVerify' else 1.
        self.local_start=None
        self.local_end=None
        self.trace=deque(maxlen=240)
        self.last=0.
        self.p0=None
        self.goal=None
        self.peak=0.
        self.data.update(state='running',phase='准备',phaseKey='prepare',progress=0.,
                         pose=0,poseTotal=17,samples=0,axis='',stepMM=0.,completed=0,
                         passed=0,total=120 if self.action in ('verify','calibrateVerify') else 0,
                         tick=0,trace=[],directions=[],message='')
        self.publish(True)

    def publish(self,force=False):
        now=time.monotonic()
        if force or now-self.last>=.10:
            self.last=now
            self.data['trace']=list(self.trace)
            self.notify(deepcopy(self.data))

    def phase(self,key):
        o=self.data
        changed=key!=o['phaseKey']
        o.update(phaseKey=key,phase=PHASES.get(key,key))
        if key.startswith(('prepare ','return ')):
            axis=key.rsplit(' ',1)[-1]
            o.update(phase='孔外验收预定位' if key.startswith('prepare ') else '孔外验收回中',
                     axis=axis,message='回到共同基准，本段不计入通过次数' if key.startswith('return ')
                     else '准备双向定姿平移',stepMM=0.)
        return changed

    def observe(self,kind,phase,**kw):
        o=self.data
        if phase.startswith('test '):phase='verify'
        self.phase(phase)
        if kind=='fit_begin':
            o.update(phase='独立进程拟合',message='已完成双向取样，正在计算负载、摩擦与延时')
            self.publish(True)
        elif kind=='sweep_range':
            o['sweepScale']=kw["scale"]
            o['message']='按实测关节余量调整摆幅，保留双向采样'
        elif kind=='neutral_begin':
            o['message']='正在测量高位保持预载，不计入 XYZ 通过次数'
        elif kind=='preload':
            o['neutralPeakMM']=max(o.get('neutralPeakMM',0.),kw['peak_mm'])
            o['message']=f"高位预载释放实际位移 {kw['peak_mm']:.3f} mm"
        elif kind in ('local_segment','local_result'):
            done=int(kw['idx'])
            total=int(kw['total'])
            start=self.local_start or 0.
            end=self.local_end if self.local_end is not None else self.share
            o.update(localState='probing',localTotal=total,localCompleted=done,
                     axis=kw['axis'],stepMM=kw['length'],progress=start+(end-start)*done/total)
            if kind=='local_segment':
                self.trace.clear()
                self.p0=None
                self.goal=np.asarray(kw['goal'],float)
                self.peak=0.
                o.update(message=('独立复验' if kw.get('stage')=='validation' else '孔外实测')+
                         f" · {done+1}/{total}",delta=np.asarray(kw['delta'],float).tolist())
            else:
                vals=kw['metrics']
                o.update(localPathMM=max(o.get('localPathMM',0.),float(vals['peak_mm'])),
                         localEndMM=max(o.get('localEndMM',0.),float(vals['remaining_mm'])))
                if not vals['passed']:o['settledMisses']=o.get('settledMisses',0)+1
        elif kind=='pose':
            o.update(pose=kw['pose'],poseTotal=kw['poses'],
                     progress=self.share*.53*kw['idx']/kw['total'])
            self.goal=self.model.fk(kw['target'])[0]
            self.p0=None
        elif kind=='samples':
            o.update(samples=o['samples']+kw['valid'],pairs=kw['pairs'],
                     progress=self.share*.53*kw['idx']/kw['total'])
        elif kind=='fit':
            fit=kw['fit']
            info=dict(accepted=False,selected='',reason=fit.get('reason',''))
            if fit.get('drives'):info['drives']=deepcopy(fit['drives'])
            if 'before_Nm' in fit:
                info.update(rmseBefore=fit['before_Nm'],rmseAfter=fit['after_Nm'])
            o.update(fit=info,candidate=public_profile(kw['profile']),progress=self.share*.54,
                     identified=kw['axes'])
        elif kind in ('move','move_result'):
            a,b=SLOTS[phase]
            o['progress']=self.share*(a+(b-a)*kw['idx']/kw['total'])
            if kind=='move':
                self.p0=kw['start'].copy() if 'start' in kw else None
                self.goal=kw['goal'].copy() if 'goal' in kw else None
                self.trace.clear();self.peak=0.
                delta=kw['delta']
                i=int(np.argmax(abs(delta)))
                o.update(axis='XYZ'[i]+('+' if delta[i]>0 else '-') if np.count_nonzero(abs(delta)>1.e-5)==1 else '斜向',
                         delta=delta.tolist(),stepMM=float(np.linalg.norm(delta)),
                         message=f"第 {kw['idx']+1}/{kw['total']} 段")
            else:
                o.update(pathMM=kw['metrics']['peak_mm'],endMM=kw['metrics']['remaining_mm'])
                if kw['metrics'].get('settled_miss') or kw['metrics'].get('within_target') is False:
                    o['settledMisses']=o.get('settledMisses',0)+1
                    o['message']=f"本段已停稳，终点偏差 {o['endMM']:.3f} mm，按超差记录"
        elif kind=='drive_trial':
            o.setdefault('fit',{})['drives']=deepcopy(kw['drives'])
        elif kind=='score':
            fit=o.setdefault('fit',{})
            fit['score'+phase.title()]=kw['score']
            field={'baseline':'before','check_old':'verifiedBefore','check_new':'verifiedAfter'}.get(phase,'after')
            fit[field]=kw['score']
            o['candidate']=public_profile(kw['profile'])
        elif kind=='segment':
            o.update(axis=kw['axis'],stepMM=kw['length'],total=kw['total'],delta=kw['delta'].tolist(),
                     message=f"第 {kw['idx']+1}/{kw['total']} 段")
            self.p0=None
            self.goal=kw['goal'].copy()
            self.trace.clear()
            self.peak=0.
        elif kind=='qualification':
            rows=kw['rows']
            o.update(completed=len(rows),passed=sum(int(r['passed']) for r in rows),
                     directions=summary(rows),total=kw['total'])
            offset=self.share if self.action=='calibrateVerify' else 0.
            o['progress']=offset+(1-offset)*len(rows)/kw['total']
            o['pathMM']=max(rows[-1]['segment_error_mm'],rows[-1]['anchor_path_mm'])
            o['endMM']=max(rows[-1]['end_error_mm'],rows[-1]['anchor_error_mm'])
            o['message']=reason(rows[-1])
        self.publish(True)

    def tick(self,fb,phase,ref):
        o=self.data
        changed=self.phase('verify' if phase.startswith('test ') else phase)
        o['tick']+=1
        for key in ('feedback_waits','feedback_recovered','feedback_missing_axes','feedback_span_ms',
                    'feedback_gap_ms','feedback_longest_gap_ms'):
            if key in fb:o[key]=fb[key]
        pos=self.model.fk(fb['q'])[0]
        command=self.model.fk(ref[0])[0]
        if self.p0 is None:
            self.p0=pos.copy()
            self.peak=0.
            if self.goal is None:
                self.goal=self.p0+o.get('delta',[0.,0.,0.])
        line=self.goal-self.p0
        path=pos-self.p0
        nearest=self.p0+line*np.clip(path@line/max(1.e-12,line@line),0.,1.)
        self.peak=max(self.peak,float(np.linalg.norm(pos-nearest)))
        if not self.trace or o['tick']%3==0:
            self.trace.append(pos.tolist())
        o.update(stamp=float(fb['stamp']),q=np.degrees(fb['q']).tolist(),
                 command=np.degrees(ref[0]).tolist(),dq=fb['dq'].tolist(),
                 tau=fb['tau'].tolist(),tip=pos.tolist(),goal=self.goal.tolist(),
                 commandTip=command.tolist(),delta=(self.goal-pos).tolist(),
                 pathMM=self.peak,endMM=float(np.linalg.norm(pos-self.goal)))
        self.publish(changed)

    def fit(self,result):
        o=self.data
        info=o.setdefault('fit',{})
        info.update(accepted=result['accepted'],selected=result['selected'],
                    before=result['baseline_score'],after=result['trial_score'])
        details=result.get('gravity',{}).get('drives')
        if details:info['drives']=deepcopy(details)
        if result['verify_before'] is not None:
            info.update(verifiedBefore=result['verify_before'],verifiedAfter=result['verify_after'])
        o['progress']=self.share
        from .outcome import decision
        o['message']=decision(info,result.get('scores',{})) or '复验改善，已选中候选参数'
        self.publish(True)

    def qualification(self,result):
        o=self.data
        directions=summary(result['rows'])
        o.update(completed=result['overview']['count'],passed=result['overview']['passed'],
                 directions=directions,within=result['within'],physicalPass=result['physical_pass'],
                 pathMM=max(g['pathMM'] for g in directions),endMM=max(g['endMM'] for g in directions))
        self.publish(True)
