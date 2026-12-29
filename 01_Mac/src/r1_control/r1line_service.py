"""R1Line workbench integration. No connection or movement on construction."""
from __future__ import annotations

import json
import time
import threading
from pathlib import Path
from dataclasses import asdict,replace
from copy import deepcopy
import numpy as np

from .r1line import Model,Line,Sequence,Profile
from .r1line.host import LineCancelled,LiveHost,Payload,SweepClearance
from .r1line.calibrate import atomic,one_click
from .r1line.qualify import qualify
from .r1line.monitor import Monitor,public_profile
from .r1line.history import RunHistory


class LineService:
    def __init__(self,*,simulate=False,directory=None,backend='robotune_rev488',external=None):
        self.directory=Path(directory) if directory is not None else Path.home()/'Library/Application Support/R1-7A/R1Line'
        self.external=external
        self.arm=None
        self.payload=None
        self.lock=threading.RLock()
        self.work=threading.Lock()
        self.want_stop=threading.Event()
        self.cancel=lambda:False
        self.series=None
        self.model=Model()
        self._active=None
        self._virtual=None
        self._select(backend,simulate)

    def _select(self,backend,simulate):
        self._qualification=None
        if backend not in ('legacy','robotune_rev488'):raise ValueError('未知运动后端')
        self.backend=backend
        self.simulate=bool(simulate)
        self.model.native_follow=bool(backend=='legacy' and self.arm is not None)
        self.path=self.directory/('simulation' if self.simulate else 'encoder')/(backend+'.json')
        self.profile=Profile()
        self._previous=None
        self.version='默认'
        self._save={}
        self._virtual=None
        self.series=None
        warning=''
        if self.path.exists():
            try:
                saved=json.loads(self.path.read_text())
                if (saved['backend']!=self.backend or bool(saved['simulation'])!=self.simulate
                        or saved.get('schema')!=1):
                    raise ValueError('标定文件与后端不匹配')
                candidate=self._checked_profile(saved['profile'])
                previous=self._checked_profile(saved['previous']) if saved.get('previous') else None
                self._save=saved
                self.profile=candidate
                self._previous=previous
                self.version=str(saved.get('version','已标定'))
            except (ValueError,TypeError,KeyError,OSError,AttributeError):
                warning='已保存参数无法读取，使用默认参数'
        self._status=dict(state='idle',action='',phase='待开始',phaseKey='idle',progress=0.,message=warning)
        if self._save.get('status') and isinstance(self._save['status'],dict):
            from .r1line.outcome import explain
            self._status.update(explain(self._save['status'],self._save.get('report')))
        self._status.update(self._identity())
        if not self._save.get('status'):
            self._status['source']='simulation' if self.simulate else 'encoder'

    @staticmethod
    def _checked_profile(raw):
        p=Profile(**raw)
        if not (.01<p.load[0]<=2. and np.linalg.norm(p.load[1:])<.4*p.load[0]
                and 0.<p.tune.vmax<=.55 and 0.<p.tune.amax<=1.8
                and 0.<=p.tune.contour<=1. and 0.<=p.tune.integral<=5.5
                and min(p.tune.lag)>=0 and max(p.tune.lag)<=.12
                and min(p.tune.friction)>=0 and max(p.tune.friction)<=.003):
            raise ValueError('不适用的标定参数')
        return p

    def _identity(self):
        result=dict(backend=self.backend,profile=public_profile(self.profile),
                    version=self.version,history=self._previous is not None,
                    tool=self.model.tip.tolist())
        if self._previous:result['previous']=public_profile(self._previous)
        return result

    def snapshot(self):
        with self.lock:return deepcopy(self._status)

    def attach(self,arm,*,cancel=lambda:False,simulate=False):
        if arm is None:raise ValueError('缺少运动控制器')
        if self.arm is not None and self.arm is not arm:self.detach()
        if self.work.locked():raise RuntimeError('运动执行中')
        if bool(getattr(arm,'mock',False)) and not simulate:
            raise ValueError('虚拟总线必须使用独立仿真参数')
        if not getattr(arm,'mock',False) and simulate:
            raise ValueError('不能把仿真参数用于实机')
        with self.lock:
            self._select(arm.config.cartesian_backend,simulate)
            self.cancel=cancel
            self.arm=arm
            self.model.native_follow=self.backend=='legacy'
            self.payload=Payload(arm,self.profile.load)
            with arm._lock:
                arm._line_load=self.payload
                arm._line_service=self
            self.arm_run()
        return self.snapshot()

    def detach(self):
        self._qualification=None
        self.stop()
        if self.work.locked():raise RuntimeError('正在撤销运动参考')
        arm=self.arm
        if arm is not None:
            with arm._lock:
                if arm._line_service is self:
                    arm._line_service=None
                    arm._line_load=None
        self.arm=self.payload=None
        self.cancel=lambda:False
        self.end_series()
        self.reset_tool()

    def set_tool(self,cfg):
        tip=np.asarray([cfg[k] for k in ('tip_mm','tip_side_mm','tip_cross_mm')],float)
        normal=cfg.get('_plane_normal')
        model=Model(tip=tip,normal=[0.,0.,1.] if normal is None else normal)
        if self.work.locked():raise RuntimeError('运动中不能切换工具基准')
        if not np.array_equal(self.model.tip,model.tip) or not np.array_equal(model.normal,self.model.normal):
            self._qualification=None
            self.end_series()
            self.model=model
        self.model.native_follow=bool(self.backend=='legacy' and self.arm is not None)
        with self.lock:self._status['tool']=self.model.tip.tolist()

    def reset_tool(self):
        self.set_tool(dict(tip_mm=150.76,tip_side_mm=.29,tip_cross_mm=3.08))

    def arm_run(self):
        """Clear the previous cancel flag before submission. Never enables hardware."""
        if not self.work.locked():self.want_stop.clear()

    def stop(self):
        self.want_stop.set()
        self.end_series()

    def _cancelled(self):
        return self.want_stop.is_set() or self.cancel()

    def _host(self,watch=None,calibration=False):
        if self._cancelled():raise LineCancelled('已停止')
        if self.arm is not None:
            return LiveHost(self.arm,self.payload,self.model,self._cancelled,watch=watch,calibration=calibration)
        if not self.simulate:raise RuntimeError('请先连接机械臂并在有净空的笛卡尔保持位开始')
        from .r1line.simulation import Plant
        if self._virtual is None:
            self._virtual=Plant(self.backend,self.profile,self._cancelled)
        self._virtual.watch=watch
        return self._virtual

    def _binding(self,profile):
        return (id(self.arm),self.backend,tuple(self.model.tip),tuple(self.model.normal),
                tuple(profile.load),id(profile.tune))

    @staticmethod
    def _passive(profile):
        return replace(profile,tune=replace(profile.tune,response=None)) if profile.tune.response else profile

    def begin_series(self):
        self.series=Sequence(self._host().read()['q'],self.model,self._passive(self.profile).tune)

    def end_series(self):
        self.series=None

    def move(self,delta_mm,speed=8.,turn=(0,0,0),watch=None,preview=None,start=None,
             first_sent=None,velocity_limit=None,clear_normal=None):
        if not self.work.acquire(False):raise RuntimeError('已有运动任务正在执行')
        host=None
        try:
            host=self._host(watch)
            host.first_sent=first_sent
            f=host.read()
            # A hardware response model can serve a deliberate, free, high
            # horizontal jog only after this session's full qualification.
            # Contact, approach, normal, trim and transfer paths stay passive.
            qualified=(isinstance(host,LiveHost) and self._qualification==self._binding(self.profile)
                       and self.series is None and preview is None and first_sent is None
                       and start is None and clear_normal is None and not np.any(turn)
                       and abs(delta_mm[2])<1.e-6 and .49<=np.linalg.norm(delta_mm)<=5.00001
                       and self.model.fk(f['q'])[0][2]>120.)
            if qualified:
                gripper=self.arm.state_dict().get('gripper') or {}
                qualified=bool(gripper.get("detected") and not gripper.get('grasping')
                               and not gripper.get('torque_limited') and gripper.get("opening",0.)>.18)
            if isinstance(host,LiveHost):host.commissioned_free=qualified
            if self.series is not None and not np.any(turn):
                plan=self.series.move(f['q'],delta_mm,speed,f['command'])
            else:
                self.end_series()
                motion=self.profile if qualified else self._passive(self.profile)
                plan=Line(f['q'],delta_mm,speed,model=self.model,command=f['command'],tune=motion.tune,turn=turn)
            if velocity_limit is not None:
                limit=float(velocity_limit)
                if not np.isfinite(limit) or limit<=0.:raise ValueError('直线速度无效')
                plan.tune=replace(plan.tune,vmax=min(plan.tune.vmax,limit))
            nodes=plan.nodes+plan.bias
            fb=host.preview(nodes,'line')
            if preview is not None and not preview(nodes,'line'):
                raise ValueError('主流程未通过本段路径检查')
            if self._cancelled():raise LineCancelled('已停止')
            if start is not None:start()
            from .r1line.orthogonal import error_components,proposal
            from .r1line.measurement import Measurement
            from .r1line.core import rotation_error
            main=plan
            # The absolute acceptance programs have their own sampler; their
            # reported path errors cannot be erased by a terminal adjustment.
            sample=Measurement(plan) if plan.fixed and self.series is None else None
            trim=None
            before=None
            peak=height_peak=peak_advance=reverse=path_error=0.
            ticks=0
            while True:
                if sample is None:
                    state,ref,metrics=plan.step(fb['q'],fb['dq'],.01,stamp=fb['stamp'])
                else:
                    state,ref,metrics=sample.step(fb['q'],fb['dq'],.01)
                if ref is None:
                    if state=='timeout':raise TimeoutError('R1Line 直线运动未到位')
                    raise RuntimeError('直线规划中止 · '+str(metrics.get('reason',state)))
                extra={'drive':plan.drive_nm} if qualified and trim is None and plan.drive_nm is not None else {}
                fb=host.tick(ref,self.profile.load,.01,'line' if trim is None else 'line_trim',**extra)
                ticks+=1
                if ticks==1 and first_sent is not None and not isinstance(host,LiveHost):
                    first_sent()
                if sample is not None:
                    pos,rot,_=self.model.fk(fb['q'])
                    along,cross=error_components(main.delta,pos-main.p0)
                    peak=max(peak,float(np.linalg.norm(cross)))
                    advance=along+main.length
                    peak_advance=max(peak_advance,advance)
                    reverse=max(reverse,peak_advance-advance)
                    height_peak=max(height_peak,abs(float((pos-main.p0)@self.model.normal)))
                    nearest=main.d*np.clip(advance,0.,main.length)
                    path_error=max(path_error,float(np.linalg.norm(pos-main.p0-nearest)))
                    if state=='sampled' and trim is None:
                        before=(pos-main.p0).copy()
                        # Automatic use requires the caller's full swept-path
                        # checks. A manual jog close to the face stays exact.
                        from .usbc.geometry_usb import profile
                        if preview is not None or min(main.p0[2],pos[2])>profile()['face_z_mm']+8.:
                            trim=proposal(main,fb,normal=clear_normal)
                        if trim is not None:
                            if self._cancelled():raise LineCancelled('已停止')
                            plan=Line(fb['q'],trim,min(2.,speed),model=self.model,
                                      command=fb['command'],tune=main.tune,fixed=True)
                            # Validate both legs independently. An interruption
                            # never replays or extends the previous primary move.
                            nodes=plan.nodes+plan.bias
                            fb=host.preview(nodes,'line_trim')
                            if preview is not None and not preview(nodes,'line_trim'):
                                raise ValueError('回正路径不符合当前工位')
                            if self._cancelled():raise LineCancelled('已停止')
                            sample=Measurement(plan)
                            continue
                if state in ('done','sampled'):
                    host.finish()
                    if sample is not None:
                        diff=pos-main.p0
                        error=float(np.linalg.norm(diff-main.delta))
                        angle=float(np.degrees(np.linalg.norm(rotation_error(main.R0,rot))))
                        metrics.update(progress_mm=float(diff@main.d),remaining_mm=error,
                                       cross_mm=float(np.linalg.norm(cross)),peak_mm=peak,
                                       primary_error_mm=along,measured_mm=diff.tolist(),
                                       height_peak_mm=height_peak,dz_mm=float(diff@self.model.normal),
                                       reverse_mm=reverse,segment_error_mm=path_error,
                                       elapsed_s=ticks*.01,angle_deg=angle,
                                       arrived=bool(error<=main.tune.tolerance and angle<=main.tune.angle_deg),
                                       within_target=bool(advance>0. and max(path_error,reverse,error)<.5
                                                          and error<=.5*main.length),
                                       responsive=bool(advance>min(.04,.25*main.length)),
                                       before_trim_mm=None if before is None else before.tolist(),
                                       trim_mm=None if trim is None else trim.tolist())
                    return dict(metrics,ticks=ticks,tip=self.model.fk(fb['q'])[0].tolist(),
                                goal=(main.p0+main.delta).tolist(),version=self.version,
                                **{k:v for k,v in fb.items() if k.startswith('feedback_')})
        except BaseException:
            self.end_series()
            if host is not None:host.abort(self.profile)
            raise
        finally:self.work.release()

    def slide(self,vector,speed=8.,**kw):
        return self.move(self.model.horizontal(vector),speed,**kw)

    def lift(self,dz,speed=5.,**kw):
        return self.move(self.model.vertical(dz),speed,**kw)

    def _save_result(self,status,report,xyz,selected,previous,version):
        if report is None and status.get('action')=='verify':
            report=self._save.get('report')
        record=dict(schema=1,backend=self.backend,simulation=self.simulate,version=version,
                    profile=asdict(selected),previous=asdict(previous) if previous else None,
                    report=report,xyz=xyz,status=status,tip_mm=self.model.tip.tolist())
        atomic(self.path,record)
        self._save=record

    def run(self,action,emit=None,*,source=None,uncertainty=None,calibration=None,
            verification=None,workpoint=None):
        if action not in ('calibrate','verify','calibrateVerify','restore'):
            raise ValueError('未知标定动作')
        if not self.work.acquire(False):raise RuntimeError('已有运动任务正在执行')
        old=self.profile
        host=None
        monitor=None
        journal=None
        self.end_series()
        def publish(value):
            with self.lock:self._status=deepcopy(value)
            if emit is not None:
                emit(value)
        def record_result(data):
            if journal is not None:
                try:
                    data['runLog']=journal.save(data)
                except (OSError,ValueError,TypeError) as exc:
                    data['message']+='。采样记录写入失败 · '+str(exc)
            publish(data)
        try:
            source=source or ('simulation' if self.simulate else 'encoder')
            if ((source=='simulation')!=self.simulate or source not in ('simulation','encoder','external')
                    or (source=='external' and (self.external is None or not uncertainty or uncertainty<=0.))):
                raise ValueError('测量来源与当前连接不符，外测须提供同步的独立位置和误差界限')
            monitor=Monitor(self.model,dict(self._identity(),action=action,source=source),publish)
            journal=RunHistory(self.path,action,source,self.model.tip)
            def observe(kind,phase,**details):
                journal.observe(kind,phase,**details)
                monitor.observe(kind,phase,**details)
            host=self._host(calibration=True)
            self._active=host
            near=False
            at_low=False
            if workpoint is not None and action!='restore':
                at_low=workpoint.low(self.model.fk(host.read()['q'])[0])
                if action=='calibrateVerify' and not at_low:monitor.share=.38
                if at_low:monitor.data.update(pose=0,poseTotal=0)
            def datum():
                if isinstance(host,LiveHost):
                    monitor.data.update(phase='采集静止基准',phaseKey='datum')
                    monitor.publish(True)
                    frame=host.stationary()
                    journal.observe('datum','datum',measured=frame['q'],command=frame['command'],
                                    speed=frame['dq'],stamp=frame['stamp'])
                    monitor.data.update(q=np.degrees(frame['q']).tolist(),
                                        command=np.degrees(frame['command']).tolist(),
                                        tip=self.model.fk(frame['q'])[0].tolist())
                    return frame
                return host.read()
            selected=old
            if action!='verify':self._qualification=None
            previous=self._previous
            version=self.version
            report=xyz=None
            def external(f):
                if source=='external':
                    point,stamp=self.external(f['stamp'])
                    f.update(external_mm=point,external_stamp=stamp)
                return f
            def drive(gen):
                event=next(gen)
                while True:
                    if self._cancelled():raise LineCancelled('已停止')
                    if event['event']=='preview':
                        fb=host.preview(event['nodes'],event['phase'])
                    else:
                        options={}
                        if event.get('drive') is not None and isinstance(host,LiveHost):
                            options['drive']=event['drive']
                        fb=host.tick(event['reference'],event['load'],event['dt'],event['phase'],**options)
                        journal.sample(fb,event['reference'],event['phase'],monitor.data['pose'])
                        if near and workpoint.visual is not None:
                            a,b,gap=workpoint.visual
                            monitor.data.update(visionLongMM=a,visionShortMM=b,visionGapMM=gap)
                        monitor.tick(fb,event['phase'],event['reference'])
                    try:event=gen.send(external(fb))
                    except StopIteration as result:return result.value
            if action=='restore':
                if previous is None:raise RuntimeError('没有可恢复的历史参数')
                selected=previous
                previous=old
                f=host.read()
                cmd=f['command']
                host.preview(np.stack([cmd,cmd]),'restore')
                ref=np.stack([cmd,np.zeros(7),np.zeros(7)])
                for i in range(75):
                    u=(i+1)/75.
                    fraction=u**3*(10.-15.*u+6.*u*u)
                    load=np.asarray(old.load)+fraction*(np.asarray(selected.load)-old.load)
                    f=host.tick(ref,load,.01,'restore')
                    journal.sample(f,ref,'restore',0)
                    monitor.data['progress']=u
                    monitor.tick(f,'restore',ref)
            if action in ('calibrate','calibrateVerify') and not at_low:
                try:
                    settings=dict(calibration or {})
                    if isinstance(host,LiveHost):
                        from .r1line.fit_process import worker
                        settings['fit_worker']=worker(journal,self._cancelled)
                    if isinstance(host,LiveHost) and self.backend=='legacy':
                        settings['drive_gains']=(self.arm.config.arm_kp,self.arm.config.arm_kd)
                    report=drive(one_click(datum(),model=self.model,current=old,observe=observe,**settings))
                except SweepClearance:
                    # No joint sweep may have started. Keep the normal sweep
                    # clearance and switch to the fixed-pose station plan.
                    if workpoint is None or journal.count:raise
                    at_low=True
                    monitor.data.update(pose=0,poseTotal=0,message='当前姿态适合先做孔外定姿测量')
                    journal.observe('station_only','station',before_motion=True)
                if report:
                    monitor.fit(report)
                    if report['accepted']:
                        selected=self._checked_profile(report['profile'])
                        previous=old
            if workpoint is not None and (at_low or action=='calibrateVerify'):
                from .usbc.calibration_view import NoWorkpoint
                from .r1line.local import local_probe
                def show(title,detail):
                    monitor.data.update(phase=title,phaseKey='station',localState='locating',
                                        message=detail,axis='',stepMM=0.)
                    monitor.publish(True)
                # No simultaneous producers. Stop feeding the sweep before
                # the existing collision-checked viewpoint planner takes over.
                host.finish()
                show('定位插入工位','按双摄实测位置准备孔外标定')
                try:
                    measured,window=workpoint.acquire(show,transfer=action=='calibrateVerify',
                        path=journal.folder/(journal.key+'_view.jsonl'))
                except NoWorkpoint as exc:
                    monitor.data.update(localState='unavailable',localReason=str(exc))
                    if at_low or workpoint.started:raise
                    monitor.data.update(message=str(exc)+'。仅完成当前工位验收')
                    monitor.publish(True)
                else:
                    near=True
                    measured.native_follow=bool(self.backend=='legacy' and self.arm is not None)
                    self.model=measured
                    monitor.model=measured
                    monitor.data.update(tool=measured.tip.tolist(),localState='probing',localReason='')
                    host=self._host(calibration=True)
                    self._active=host
                    host.local_window=window
                    journal.observe('station','local',tip=measured.tip,face=window['face'],
                                    basis=workpoint.basis)
                    if action!='verify':
                        monitor.local_start=0. if at_low else monitor.share
                        monitor.local_end=1. if action=='calibrate' else .55
                        monitor.share=monitor.local_end
                        local=drive(local_probe(datum(),model=measured,current=self._passive(selected),
                                               basis=workpoint.basis,observe=observe))
                        if local['accepted']:
                            selected=self._checked_profile(local['profile'])
                            previous=old
                        if report is None:report=local
                        else:
                            report['station']=local
                            report['accepted']=bool(report['accepted'] or local['accepted'])
                            report['profile']=asdict(selected)
                            if local['accepted']:report['selected']=local['selected']
                        monitor.fit(report)
                        monitor.data.update(localState='measured',localReason='孔外长边、短边和升降回程已实测')
                        monitor.publish(True)
                    else:
                        monitor.data.update(localState='measured',localReason='在当前孔外位置验收')
            if action in ('verify','calibrateVerify'):
                validation=dict(verification or {})
                if near:validation['centered']=True
                response_test=(not near and ((action=='calibrateVerify' and report is not None
                                and report['accepted'] and report['selected']=='response') or
                                (action=='verify' and self._qualification==self._binding(selected))))
                tested=selected if response_test else self._passive(selected)
                xyz=drive(qualify(external(datum()),model=self.model,profile=tested,source=source,
                                  uncertainty=uncertainty,observe=observe,**validation))
                monitor.qualification(xyz)
            if near:
                journal.observe('wrist_samples','local',rows=workpoint.vision,
                                fields=['wrist_ns','long_mm','short_mm','gap_mm'])
            if self._cancelled():raise LineCancelled('已停止')
            rolled_back=bool(action=='calibrateVerify' and selected is not old
                             and not (xyz['within'] and xyz['complete']))
            if rolled_back:
                host.abort(old)
                selected=old
                previous=self._previous
                monitor.data['fit']['accepted']=False
                for row in monitor.data['fit'].get('drives',[]):row['adopted']=False
                report['selected_before_qualification']=report['selected']
                report['accepted']=False
                report['profile']=asdict(old)
                report['qualification_rollback']=True
                monitor.data.pop('previous',None)
            if selected is not old:version=time.strftime('%Y-%m-%d %H:%M:%S')
            if not rolled_back:host.finish()
            data=monitor.data
            message='已平滑恢复历史参数' if action=='restore' else data['message']
            if report:
                from .r1line.outcome import decision
                rejection=decision(data.setdefault("fit",{}),report.get('scores',{}),rollback=rolled_back)
                message=rejection or '采用通过独立复验的参数'
                if report.get('settled_misses'):
                    message+=f"。对照超差 {report['settled_misses']} 段，已保留实测值"
            if xyz:
                verdict='通过' if xyz['within'] and xyz['complete'] else '未通过' if not xyz['within'] else '样本不足'
                message=(message+'。' if report else '')+{'encoder':'编码器推算','simulation':'仿真','external':'独立外测'}[source]+f"验收{verdict}"
            if near:message+='。已包含孔外工作点'
            elif monitor.data.get('localState')=='unavailable':
                message+='。未做低位标定 · '+monitor.data['localReason']
            data.update(state='completed',phase='已完成',phaseKey='done',progress=1.,message=message,
                        profile=public_profile(selected),history=previous is not None,version=version)
            if previous is not None:data['previous']=public_profile(previous)
            if self._cancelled():raise LineCancelled('已停止')
            self._save_result(data,report,xyz,selected,previous,version)
            self.profile,self._previous,self.version=selected,previous,version
            if xyz:
                self._qualification=(self._binding(selected) if response_test and xyz['within']
                                     and xyz['complete'] and selected.tune.response else None)
            record_result(data)
            return self.snapshot()
        except BaseException as exc:
            self._qualification=None
            if host is not None:host.abort(old)
            if self.arm is None and self.simulate:
                # A cancelled simulation is a discarded trial. Do not carry
                # the synthetic mid-swing state or SDK integrator into a new one.
                # The physical host always keeps its actual feedback pose.
                self._virtual=None
            data=deepcopy(monitor.data) if monitor is not None else self.snapshot()
            aborted=self._cancelled() or isinstance(exc,LineCancelled)
            data.update(self._identity())
            last=data.get('phase') or '准备'
            data.update(state='cancelled' if aborted else 'failed',phase='已停止' if aborted else '未完成',
                        failedPhase=data.get('phaseKey',''),failedPhaseTitle=last,
                        phaseKey='cancelled' if aborted else 'failed',
                        message=str(exc) if aborted else last+' · '+str(exc),within=False,physicalPass=False)
            record_result(data)
            if isinstance(exc,(KeyboardInterrupt,SystemExit)):raise
            return self.snapshot()
        finally:
            self._active=None
            self.work.release()
