"""Private stdio adapter for the R4 desktop. No network listener or motion loop."""
import os,sys,time,json,threading,traceback
from pathlib import Path
from datetime import datetime
import cv2 as cv
import numpy as np
from . import auto_pick_native as auto,arrival
from .ai_supervisor import DirectAISession, serve_one, DIRECT_POINTER
from . import protection, field
from .line_actions import LineActions, ACTIONS as LINE_ACTIONS
from . import camera_actions
from .operator_native import Operator,ArrivalTimeout
from .controller import ArmController,ControlMode
from .thread_roles import schedule
from .config import load_config

cv.setNumThreads(1)
hw,Motion,Journal,Flow=auto.legacy()
from drive import qdeg
root=auto.ROOT
cfg=load_config(root/'config/profile.yaml').get_arm('arm3')
from .rev123 import BACKEND, VERSION, SHA, make_core
if cfg.cartesian_backend!=BACKEND:
    raise RuntimeError("A1M 未配置 Robotune rev488，禁止静默回退")
logs=Path.home()/'Library/Logs/R1-7A'
lock=threading.Lock()
from .recording_session import RecordingSession
recordings=RecordingSession()
def emit(**record):
    current = recordings.current
    if current is not None and any(k in record for k in ("label", "heartbeat", "done")):
        current.event({k:v for k,v in record.items() if k not in ("frames","scene","wrist","wristDetail")})
    line=display.packet(record)
    if not lock.acquire(blocking="poseTick" not in record):return
    try:print(line,flush=True)
    finally:lock.release()
def phase(code,label,detail="",progress=0.):
    emit(code=code,label=label,detail=detail,progress=progress)
def jpg(image):
    ok,b=cv.imencode('.jpg',image,[cv.IMWRITE_JPEG_QUALITY,93])
    if not ok:raise ValueError('JPEG')
    return b.tobytes()
class TeachingJournal(Journal):
    def note(self,event,**data):
        super().note(event,**data)
        current = recordings.current
        if current is not None:
            current.event(dict(event=event,**data))


from dataclasses import asdict
from .usbc.modules import assembly, preview as display, camera as camera_port, drivers
from .usbc.tracking import Tracker
from .usbc import VERSIONS
from .usbc.tasks import JOBS,TerminalReview
from .usbc.regrip_reference import discard as discard_grip,audit_wait
from .usbc.preferences import PreviewOptions

def _job_recording(tape,task,run,event,fields,shot):
    """Keep image references separate from all JSON logs."""
    if tape is None:return
    record=dict(event="usb_job",task=task,run=run,stage=event,data=fields)
    if event=='withdraw_view_lost':
        tape.wrist_trigger(record,getattr(shot,'wrist',None))
    else:
        tape.event(record)

def panel_state(v):
    panel=protection.read_values(protection.file)
    return dict(mm=v.position_mm,deg=v.rotation_deg,panel=panel,
                panelDefaults=protection.defaults,panelMaximum=protection.maximum)

# These retired commands must never reach the manual dispatcher or clear
# the active USB grip reference. Older clients still receive a completion.
RETIRED_ACTIONS = frozenset({
    "initialize", "pick", "cycle", "check", "retryHere",
    "markerRehearsal", "markerLive", "markerHover", "markerLift",
})


class Desktop:
    def __init__(self):
        self.arm=self.op=self.cam=None
        self.modules=assembly.start()
        self.usb=self.modules.tracker(Tracker)
        self.rig=camera_port.Rig()
        self.camera_calibration=self.rig.calibration
        self.rig.attach(self.usb)
        self.model_epoch=self.usb.model_epoch=0
        self.lines=LineActions()
        from .usbc.neural_preview import Shadow
        self.shadow=Shadow()
        self.usb.wrist_net=self.shadow
        self.usb.neural_enabled=True
        self.preview_event=threading.Event()
        self.preview_pair=None
        self.last_pose_note=''
        self.display_effort=None
        self.selected_controller='native'
        self.last_processing_ms=0.
        self.next_action=""
        self.last_metric=""
        self.owner=hw.LeaseLock()
        self.cancel=threading.Event()
        self.stop=threading.Event()
        self.gate=threading.Lock()
        self.switch=threading.Lock()
        self.pending_ai=False
        self.preview_target="battery"
        self.layout_q=None
        self.active_action=""
        self.revision=0
        self.hold_review=''
        self.calibration_ok=False
        self.reconnect_review=False
        self.kind=''
        self.init=False
        self.ai=False
        self.sim=False
        self.last=None
        self.manual_anchor=None
        self.block=False

    def reset_display_target(self):
        # Display workers consume the epoch on their own threads.
        self.model_epoch+=1
        self.usb.model_epoch=self.model_epoch

    def line_status(self):
        try:
            state=self.lines.snapshot()
        except (OSError,ValueError,RuntimeError) as exc:
            state=dict(state='failed',source='encoder' if self.arm else 'simulation',message=str(exc))
        emit(lineStatus=state)
        self.line_history()

    def line_history(self):
        from .r1line.outcome import last_hardware
        try:
            history=last_hardware()
        except OSError:
            return
        if history is not None:emit(lineHistory=history)

    def line_task(self,d):
        task=d['action']
        try:
            result=self.lines.run(self,d,emit)
        except Exception as exc:
            # Never leave a running indicator or silently switch an offline
            # request over to a connected controller after a session change.
            state='cancelled' if self.cancel.is_set() else 'failed'
            emit(lineStatus=dict(state=state,source='encoder' if self.arm else 'simulation',message=str(exc)))
            if state=='cancelled':
                phase('paused','标定已停止','后续运动已取消')
                return
            raise
        emit(lineStatus=result)
        if result.get('source') in ('encoder','external'):self.line_history()
        source='离线仿真' if result.get('source')=='simulation' else '编码器反馈'
        if result.get('source')=='external':source='独立外测'
        state=result.get('state')
        if state=='cancelled':
            phase('paused','标定已停止',result.get('message','后续运动已取消'))
        elif state=='completed' and result.get('within') is False:
            done=result.get("completed",0)
            passed=result.get("passed",0)
            phase('attention',f'已测 {done} 段，{passed} 段达标',
                  source+' · '+result.get('message','请查看各项结果'),1.)
        elif state=='failed' or result.get('within') is False:
            phase('attention','标定或验收未通过',source+' · '+result.get('message','请查看各项结果'))
        else:
            title={'lineCalibrate':'标定结束','lineVerify':'XYZ 验收结束',
                   'lineCalibrateVerify':'标定与验收结束','lineRestore':'已恢复历史参数'}[task]
            phase('idle' if not self.arm else 'ready',title,source+' · '+result.get('message','结果已保存'),1.)

    def images(self):
        t=time.monotonic_ns()
        while time.monotonic_ns()-t<1800000000 and not self.cancel.is_set():
            a,b=self.cam.pair_now(),self.cam.wrist_now()
            if a and b and min(a.ns,b.ns)>t:return dict(scene=jpg(a.image),wrist=jpg(b.image))
            self.cancel.wait(.02)
        raise RuntimeError('未取得两路新画面')
    def observe(self):
        schedule("vision")
        # Never let JSON/JPEG or an inactive display delay camera observations.
        last_global=0
        while not self.stop.wait(.0015):
            cam=self.cam
            if cam is None:
                self.stop.wait(.08)
                continue
            try:
                before=time.perf_counter()
                shot=self.usb.step(cam)
                if shot is None:continue
                self.last_processing_ms=(time.perf_counter()-before)*1000.
                tape=recordings.current
                if tape is not None:
                    tape.capture(shot.scene,shot.wrist)
                    h=shot.forecast
                    if h is not None and h.stamp_ns!=last_global:
                        last_global=h.stamp_ns
                        tape.event(dict(event='global_track',source=h.source,scene_ns=h.stamp_ns,
                            last_seen_ns=h.measured_ns,xy=h.xy,velocity=h.velocity,
                            confidence=h.confidence,uncertainty_px=h.uncertainty_px,future=h.predict_ahead(.15),
                            observed=h.observed,vision_ms=self.last_processing_ms))
                self.rig.publish_primary(shot)
                self.preview_pair=(cam,shot)
                self.preview_event.set()
            except Exception:
                traceback.print_exc(file=sys.stderr)
                self.stop.wait(.06)

    def stream_model(self):
        from .usbc.pose_feed import PoseFeed
        schedule('display')
        stream=PoseFeed()
        deadline=time.monotonic()
        while not self.stop.wait(max(0.,deadline-time.monotonic())):
            deadline+=1./40.
            try:
                packet=stream.read(self)
                if packet:emit(**packet)
            except BrokenPipeError:return
            except Exception:
                # A malformed display sample cannot interrupt the writer.
                if not getattr(self,'_model_error_logged',False):
                    self._model_error_logged=True
                    traceback.print_exc(file=sys.stderr)
            if deadline<time.monotonic():deadline=time.monotonic()+1./40.

    def render_frames(self):
        schedule("preview")
        with display.pool() as worker:
            Desktop._render_loop(self, worker)

    def _render_loop(self, worker):
        deadline=0.
        previous=None
        wrist_stream=None
        last_stamp=0
        first_stamp=0
        frame_count=0
        wrist_fps=None
        while not self.stop.is_set():
            if not self.preview_event.wait(.12):continue
            self.preview_event.clear()
            if self.stop.wait(max(0.,deadline-time.monotonic())):break
            pair=self.preview_pair
            if not pair:continue
            cam,shot=pair
            if cam is not self.cam:continue
            try:
                # A newer pair can arrive while waiting for the preview slot.
                # Coalesce the pending event without skipping either camera.
                stamps=tuple((getattr(frame,'generation',0),getattr(frame,'ns',None))
                             for frame in (shot.scene,shot.wrist))
                calibrating=getattr(self.usb,'calibrating',False)
                key=(id(cam),stamps,self.usb.preview_options,calibrating,
                     shot.occupied,self.shadow.enabled)
                if key==previous:continue
                deadline=time.monotonic()+1./30.
                info=(camera_actions.preview(shot) if calibrating else
                      self.usb.preview(shot,include_model=False,full_wrist=True))
                if calibrating and hasattr(self,"rig"):self.rig.preview(info)
                if shot.wrist is not None:
                    stamp=shot.wrist.ns
                    stream=(id(cam),getattr(shot.wrist,'generation',0))
                    if stream!=wrist_stream or stamp<last_stamp or stamp-last_stamp>500_000_000:
                        wrist_stream=stream
                        last_stamp=stamp-1
                        first_stamp=stamp
                        frame_count=0
                        wrist_fps=None
                    if stamp>last_stamp:
                        frame_count+=1
                        last_stamp=stamp
                        if stamp-first_stamp>=1_000_000_000:
                            wrist_fps=(frame_count-1)*1.e9/(stamp-first_stamp)
                            first_stamp=stamp
                            frame_count=1
                    if wrist_fps is not None:
                        height=shot.wrist.image.shape[0]
                        info['wristNote']=f'{height}p · 预览 {wrist_fps:.1f} fps · '+info['wristNote']
                if not calibrating:
                    try:self.shadow.paint(shot,info)
                    except Exception:self.shadow.toggle(False)
                    mapping=getattr(self.usb,'camera_map',None)
                    for k,v in getattr(mapping,'status',{}).items():
                        if k in info:info[k+'Note']+=' · '+v
                info['visionMs']=round(self.last_processing_ms,2)
                display.compress(info, worker, jpg)
                if self.cam is cam and calibrating==getattr(self.usb,'calibrating',False):
                    emit(**info)
                    previous=key
            except BrokenPipeError:return
            except Exception:
                traceback.print_exc(file=sys.stderr)
                self.stop.wait(.1)
    def usb_task(self,d):
        if self.next_action=="usbInsert" and d['action']!="usbInsert":
            raise RuntimeError("高位已夹住线头，下一步为重新插入")
        if self.sim or not self.arm or self.block or self.kind!="manual" or not self.cam:
            raise RuntimeError("请先连接机械臂并使能")
        admission=field.admit(self,cfg,d)
        return self._run_usb(d,admission)

    def _run_usb(self,d,admission):
        from .usbc.estimation import options as filter_options
        speed,options=drivers.request(self.control_session,*self.modules.request(d))
        self.reset_display_target()
        self.last_metric=""
        self.last_pose_note=""
        directory=logs/"usbc"
        directory.mkdir(parents=True,exist_ok=True)
        with (directory/(datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".jsonl")).open("w") as file:
            job=JOBS[d['action']](self,phase,speed,file,100)
            job.single_stroke=d['action']=='usbInsert'
            snapshot=options.apply(job.cfg)
            if job.single_stroke:
                job.cfg.update(_servo_entry=True,_single_stroke=True,_outline_datum=True)
            else:
                job.cfg.pop('insert_cap_mm_s',None)
            log=job.log
            def record_job(event,*,_view=None,**fields):
                if event in ('global_transfer','relocated_before_entry','outside_relocated','grip_lock_invalidated'):
                    self.reset_display_target()
                current=recordings.current
                if current is not None:
                    if event=='withdraw_view_lost' and _view is None and fields.get('stamp') is not None:
                        _view=self.usb.latest
                    _job_recording(current,d['action'],Path(file.name).stem,event,fields,_view)
                log(event,**fields)
                if event=='alignment':
                    estimates=[f.last for f in (getattr(job,'edge_estimator',None),getattr(job,'paired_estimator',None))
                               if f is not None and f.last is not None]
                    estimate=max(estimates,key=lambda x:x['stamp'],default=None)
                    if (estimate and estimate['state']=='track' and estimate['count']>=3
                            and not (job.engaged or job.contact_sent or job.hold_for_contact)
                            and 0<=time.monotonic_ns()-estimate['stamp']<150_000_000):
                        a,b,gap=estimate["filtered"]
                        self.last_metric=f"曝光估计  长 {a:+.2f}  短 {b:+.2f}  轴距 {gap:.2f} mm"
                    else:
                        self.last_metric=f"长边 {fields['along']:+.2f}   短边 {fields['across']:+.2f}   轴距 {fields['gap']:.2f} mm"
                elif event=='kalman_rejected' and not job.engaged:
                    self.last_metric="端面位置突变 · 等待独立观测"
                elif event=='grip_locked':
                    self.last_pose_note='已锁定夹持位置' + (' · 检出红标' if fields['red_mark'] else '')
                elif event=='relative_vision' and fields.get('free') and fields.get('gap_mm',99)<15.:
                    self.last_metric=(f"腕视估计  长 {fields['long_mm']:+.2f}  短 {fields['short_mm']:+.2f}"
                                      f"  间距 {fields['gap_mm']:.2f} mm")
                elif event=='immersion' and fields.get('depth_mm') is not None and fields.get('supported'):
                    self.last_metric=f"估计插深 {fields['depth_mm']:.2f} mm  ·  剩余 {fields['remaining_mm']:.2f} mm"
                elif event=='converging':
                    self.last_metric=f"边靠近边对准  ·  平面偏差 {fields['radial_mm']:.2f} mm"
                elif event=='port_source' and fields.get('source')=='housing':
                    self.last_metric='孔口遮挡 · 根据当前外壳与套管跟踪'
                elif event=='axis_priority':
                    self.last_metric=("稳长边，修短边" if fields['hold']=='along' else "稳短边，修长边")+f"  ·  {fields['gap']:.2f} mm"
                elif event=='plug_axis':
                    self.last_pose_note=f"夹持角 {fields['estimate_deg']:+.2f}°"
                elif event in ('slip','grip_shift'):
                    self.last_metric="握持位置已变化，重新观测"
                elif event=='wait_ready':
                    self.last_metric="已脱离 · 高位保持，等待重新插入"
                elif event=='partial_exit':
                    self.last_metric='未插到底 · 已松爪抬起'
                elif event=='lifted':
                    self.last_metric="已松爪抬手，等待下一轮拔出"
            job.log=job.arm.log=record_job
            job.log_view=lambda event,shot,**fields:record_job(event,_view=shot,**fields)
            job.confirm_grip=d['action']=='usbInsert' and d.get('confirmGrip') is True
            job.log("run",build="A1M",hardware=admission,filters=asdict(filter_options()),driver_profile=asdict(self.control_session),component_versions=dict(VERSIONS),modules=asdict(self.modules.settings),version=VERSION,controller=self.arm.config.cartesian_backend,
                    params_sha256=SHA if self.arm._rt is not None else None,action=d['action'],
                    feed=speed,rate_hz=self.arm.config.rate_hz,force_percent=100,options=snapshot,
                    single_stroke=job.single_stroke)
            try:
                # All USB jobs require a live effort trace. No unmonitored path.
                from .usbc.torque import EffortTrace
                with EffortTrace(self.arm,file.name,lambda:recordings.current) as trace:
                    job.effort=trace
                    self.display_effort=trace
                    try:
                        phase("usb","核对实机同步","等待本次任务的双摄、七轴和夹爪反馈",.01)
                        paired=field.paired_start(self,trace)
                        current=field.admit(self,cfg,d)
                        job.log('hardware_ready',**paired,sequence=current["sequence"])
                        if self.cancel.is_set() or self.stop.is_set():raise hw.StopRequest("已取消本轮")
                        if self.lines.live is not None:self.lines.live.arm_run()
                        self.next_action=""
                        job.run()
                    finally:self.display_effort=None
                if d["action"]=="usbInsert":
                    self.last_plug_geometry={k:job.cfg[k] for k in ("tip_mm","tip_side_mm","tip_cross_mm")}
                self.next_action={"usbRemove":"usbInsert","usbInsert":"usbRemove","usbGrasp":"usbRemove"}[d['action']]
                job.log("await_click",next_action=self.next_action)
            except Exception as e:
                discard_grip(self)
                job.log("interrupted",reason=str(e))
                if self.arm._stop_unconfirmed or self.arm.state_dict().get("fault"):self.block=True
                if isinstance(e,TerminalReview) and not self.block:
                    self.last_metric='本轮结束 · 保持夹持'
                    phase('terminalReview','请接管',str(e))
                    return
                if self.cancel.is_set() and not self.block:
                    phase("paused","任务已暂停","保持夹持，可重新选择任务")
                    return
                raise
    def telemetry(self):
        while not self.stop.wait(.2):
            try:
                revision=self.revision
                arm=self.arm
                s=None
                feedback_now=None
                meta=dict(heartbeat=True,revision=revision,cameras=self.cam is not None,sim=self.sim,initialized=self.init,ai=self.ai,owner=self.kind,blocked=self.block,holdReview=self.hold_review,recoverable=bool(self.op and (self.op.retry_manual or self.hold_review) and self.kind=="manual" and arm and not arm._stop_unconfirmed))
                op=self.op
                meta.update(cameraGeometryReady=self.rig.legacy,nextAction=self.next_action,tipFeedback=self.last_metric,axisNote=self.last_pose_note,
                            sessionActive=arm is not None,activeAction=self.active_action)
                # Preserve legacy status fields without modelling a retired loop.
                meta.update(pendingAI=self.pending_ai, retryHere=False, autoRetry=False, canCheck=False,
                            canRetry=bool(meta["recoverable"] and op and op.retry_goal is not None))
                if arm and arm.is_connected:
                    s=arm.state_dict()
                    meta['retryStartup']=bool(s.get('startup_aborted') and self.kind=='standby'
                        and s['mode']=='cartesian' and self.block and not s['fault']
                        and not s['stop_unconfirmed'] and not s['stale_channels'] and not s['stream_blocked'])
                    if self.next_action=='usbInsert' and not self.active_action:
                        with self.switch:
                            if not self.active_action and self.arm is arm:
                                audit_wait(self,s,time.monotonic_ns())
                    j=s['joints'];g=s.get('gripper') or {}
                    if len(j)==7:
                        bus=arm._bus
                        if bus is None:continue
                        feedback_now=bus.feedback_clock_ns()
                        if arm is not self.arm or bus is not arm._bus:continue
                        meta['feedback']=dict(mode=s['mode'],connected=True,fault=s.get('fault') or "",port=s['port'],blocked=s['stream_blocked'],active=s['motion_active'],
                            q=[x['q_deg'] for x in j],errors=[x['q_cmd_deg']-x['q_deg'] for x in j],temps=[x['temp_c'] for x in j],limits=[x['thermal_limit_c'] for x in j],torque=[x['tau_nm'] for x in j],
                            grip=g.get('opening'),gripActive=g.get('active',False),gripTemp=g.get('temp_c'),gripTorque=g.get('tau_nm'),tick=s['tick_ms'],feedback=[x['mode'] for x in j],
                            feedbackFresh=not s['stale_channels'] and not s.get("stop_unconfirmed") and all(0<=feedback_now-x['stamp_ns']<=120000000 for x in j))
                        meta['tcp']=[1000*v for v in s["tcp"]["xyz_m"]]+s["tcp"]["rpy_deg"]
                meta['field']=field.report(self,cfg,s,feedback_now)
                values=meta.get("feedback",{}).get("q")
                if values is not None and meta["feedback"]["mode"]=="idle":
                    from .startup_motion import folded
                    meta["foldedStart"]=folded(np.deg2rad(values))
                self.layout_q=tuple(values) if values is not None else None
                if arm is self.arm and self.revision==revision:
                    emit(**meta)
            except BrokenPipeError:return
            except Exception:traceback.print_exc(file=sys.stderr)
    def close_cameras(self):
        discard_grip(self)
        c,self.cam=self.cam,None
        if c is None:return
        for device in (c,getattr(self,"scene",None),getattr(self,"wrist",None)):
            if not hasattr(device,"close"):continue
            try:device.close()
            except Exception:traceback.print_exc(file=sys.stderr)
        emit(frames=True,sceneNote="未连接",wristNote="未连接")

    def start_cameras(self):
        if self.cam is not None:return
        if not self.rig.sources:return
        self.scene,self.wrist,c=self.rig.start(root,hw)
        try:c.start()
        except BaseException:
            self.cam=c
            self.close_cameras()
            raise
        self.cam=c
    def connect(self,sim=False):
        if sim:raise ValueError("真机工作台")
        if self.arm:
            if not self.arm.is_connected:
                self.release_closed()
                raise RuntimeError("旧连接已失效，已释放本会话的资源。请确认现场后重新点击连接。")
            raise RuntimeError("当前已有控制会话")
        if not sim:
            if os.getenv('R1_SIM_ONLY')=='1' or not auto.is_native_available():raise RuntimeError("原生驱动不可用")
            if not field.port_present(cfg.port):
                raise RuntimeError("未检测到机械臂串口 "+str(cfg.port)+"，请核对连接，未连接其他设备。")
            try:self.owner.acquire()
            except RuntimeError as exc:
                from .bus.native import lock_owner
                raise RuntimeError(str(exc)+lock_owner(hw.LOCK)) from exc
        try:
            active=protection.configured_arm(cfg)
            active,self.control_session=drivers.bind(self.selected_controller,active)
            arm=drivers.construct(self.control_session,active,ArmController,mock=False)
            if arm.mock or arm._bus_factory is not field.NativeBus:
                raise RuntimeError("控制器未绑定本机原生总线")
            arm.fault_log=logs/"serial-faults.jsonl"
            self.start_cameras()
            arm.connect()
            try:
                self.lines.attach(arm,self.cancel.is_set)
                with self.switch:
                    arm.set_gripper_speed(protection.read_jaw_speed(cfg.gripper)[1])
                    op=Operator(arm)
                    self.sim=False;self.arm=arm;self.op=op
            except BaseException:
                try:arm.disconnect(graceful=False)
                finally:self.lines.detach()
                raise
            self.init=False;self.block=False
            self.next_action=self.last_metric=""
            self.last_plug_geometry=None
            self.reset_display_target()
            self.line_status()
            phase("idle","机械臂已连接","等待新鲜反馈，未使能")
        except BaseException:
            self.close_cameras()
            self.owner.close()
            raise
    def release_closed(self):
        # Even a lost USB handle can retain both OS locks. Join the writer
        # before releasing the workstation lease.
        if self.arm:
            try:self.arm.disconnect(graceful=False)
            finally:
                if getattr(self.arm,"_bus",None) is None:
                    self.lines.detach()
                    self.close_cameras()
                    self.owner.close()
                    self.arm=self.op=None
                    self.init=self.ai=self.sim=self.block=False
                    self.kind=""
                    self.hold_review=''
                    self.manual_anchor=None
                    self.reset_display_target()
                    self.line_status()

    def idle_on_exit(self):
        if not self.arm or self.arm.mode!=ControlMode.IDLE:return False
        try:
            s,_=self.op.feedback(grip=True)
            g=s["gripper"]
            return (not s["stop_unconfirmed"] and not s["stale_channels"] and
                    all(j["mode"]==0 and abs(j["dq_rad_s"])<=.04 for j in s["joints"])
                    and not g["active"] and g["mode"]==0)
        except (OSError,RuntimeError,KeyError):return False

    def disconnect(self):
        if not self.arm:return
        op=self.op
        self.reconnect_review=True
        try:
            op.stop()
            r=op.stop_receipt()
        finally:
            self.release_closed()
        confirmed=r.get('outcome')=='FEEDBACK_SHOWS_MODE_0_AND_STILL' and self.arm is None
        self.reconnect_review=not confirmed
        emit(stopConfirmed=confirmed,controlReleased=self.arm is None)
        phase("idle" if confirmed else "attention",
              "已确认停稳并断开" if confirmed else "停稳未确认，请现场核查",
              "机械臂和夹爪反馈已失能，控制会话已结束。" if confirmed else str(r.get('reason',r['outcome'])))
    def guide(self,enter,confirmed=False):
        """Switch the exclusive manual session only. No pose or jaw command."""
        if self.kind!=("manual" if enter else "guide") or self.ai or self.init:
            raise RuntimeError("拖动仅限手动已使能的会话")
        op=self.op
        op.usable()
        with self.arm._lock:
            state,before=op.feedback()
            expected="cartesian" if enter else "guide"
            if (state["mode"]!=expected or state["fault"] or state["stop_unconfirmed"]
                or state["stale_channels"] or state["stream_blocked"] or state["motion_active"]):
                raise RuntimeError("控制模式或反馈异常，未切换")
            if enter:
                if not confirmed or self.cancel.is_set():
                    raise RuntimeError("未确认开始拖动")
                if not state["gravity_comp"] or state["gravity_scale"]!=1.:
                    raise RuntimeError("原重力补偿配置不可用")
                if any(j["mode"]!=1 or abs(j["dq_rad_s"])>.04 for j in state["joints"]):
                    raise RuntimeError("请等七轴出力且停稳再开始拖动")
                self.arm.set_mode(ControlMode.GUIDE)
                self.kind="guide"
                self.manual_anchor=None
                op.trail.clear()
                op.retry_goal=None
            else:
                self.arm.set_mode(ControlMode.CARTESIAN)
                self.kind="manual"
        if enter:
            phase("guide","零重力拖动中","手扶机械臂调整位置。停稳后点结束并保持，或按 Esc。")
            return
        phase("hold","已请求原位保持","请继续扶稳，正在核对反馈。")
        from .operator_native import settling_receipt
        start=time.monotonic()
        def quiet(s):
            return (time.monotonic()-start>=self.arm.config.soft_start_s and
                s["mode"]=="cartesian" and not s["fault"] and not s["stale_channels"]
                and all(j["stamp_ns"]>n and j["mode"]==1 and abs(j["dq_rad_s"])<=.04
                        for j,n in zip(s["joints"],before,strict=True)))
        try:
            settling_receipt(op.feedback,quiet,wait_s=3.)
        except Exception as exc:
            self.block=True
            self.hold_review='guide'
            raise RuntimeError("保持未确认，请持续扶稳，核查七轴反馈后再恢复手动。") from exc
        phase("ready","已结束拖动 · 笛卡尔保持","已收到停稳回执，可以继续手动或拔插。")

    def confirm_still(self):
        from .operator_native import settling_receipt
        def check(s):
            if self.cancel.is_set() or s["fault"] or s["stale_channels"] or s["stream_blocked"] or s["stop_unconfirmed"] or s["mode"]!="cartesian":
                raise RuntimeError("当前状态不允许交接")
            return (not s["motion_active"] and all(j["mode"]==1 and abs(j["dq_rad_s"])<=.04 for j in s["joints"]))
        return settling_receipt(self.op.feedback,check,wait_s=2.)

    def handoff_ai(self):
        from .operator_native import settling_receipt
        from .kinematics import ArmKinematics
        if not self.arm or self.sim or self.ai or not self.cam:
            raise RuntimeError("需要已连接的真机和双摄")
        if self.block and not self.op.retry_manual:
            raise RuntimeError("控制状态未确认，无法接管")
        self.cam.ensure(self.cam.epoch)
        if self.kind=="guide":
            self.guide(False)
        if self.op.retry_manual:self.op.resume_manual()
        self.op.usable()
        phase("handoff","正在交接给 AI","当前流程已退出，核对双摄和实测状态。")
        self.images()
        if self.cancel.is_set():raise RuntimeError("接管已取消")
        if not self.kind:
            self.op.activate()
            self.kind="manual"
        last_grip=[]
        def quiet(s):
            if self.cancel.is_set() or s["fault"] or s["stale_channels"] or s["mode"]!="cartesian" or s["stop_unconfirmed"] or s["stream_blocked"]:
                raise RuntimeError("接管已取消或驱动状态异常")
            g=s["gripper"]
            if not g or g["fault"] or g["error_code"]:raise RuntimeError("夹爪反馈异常")
            last_grip.append(g["opening"])
            if len(last_grip)>4:last_grip.pop(0)
            return (len(last_grip)==4 and np.ptp(last_grip)<.01 and not s["motion_active"] and all(j["mode"]==1 and abs(j["dq_rad_s"])<=.04 for j in s["joints"])
                    and not s["gripper"]["fault"])
        settling_receipt(lambda:self.op.feedback(grip=True),quiet,wait_s=3.)
        if self.kind in ("auto","paused"):
            self.op.planner=ArmKinematics.from_config(self.arm.config)
            self.op.park=np.radians(getattr(self,"park",qdeg(self.arm.state_dict())).copy())
        if self.cancel.is_set():raise RuntimeError("接管已取消")
        self.op.trail.clear()
        self.manual_anchor=None
        self.init=self.block=False
        session=DirectAISession(self.op,self.images,self.cancel.is_set)
        self.kind='ai';self.ai=True
        session.notify=phase
        try:
            logs.mkdir(parents=True,exist_ok=True)
            phase('ready','AI 监督会话已开启','等待本机 MCP 指令。撤销后保持当前位置。')
            serve_one(session,DIRECT_POINTER,self.cancel.is_set,audit=logs/'ai-actions.jsonl')
        finally:
            if not session.sealed:session.revoke()
            session.restore_speed()
            self.ai=False;self.kind='standby'
            if (self.op.sealed and not self.arm._stop_unconfirmed and getattr(self.op,"hold_requested",False)
                and (self.op.retry_manual or self.cancel.is_set())):
                self.op.retry_manual=True
                self.op.retry_goal=None
                self.kind="manual"
            self.block=bool(self.op.sealed or self.arm._stop_unconfirmed)
        if self.block:
            phase("attention","AI 已停止 · 待核查",self.arm._stop_unconfirmed or session.reason or "请核对现场后恢复手动。")
        else:phase("stopped","AI 已断开 · 待命","可转回手动或重新设置自动起点，不续跑旧任务。")

    def recording_action(self, action):
        if action=='recordStop':
            recordings.stop(emit)
            return
        from .teaching_recording import TeachingRecording
        recordings.start(TeachingRecording,Path.home()/'Desktop',emit,
                         ready=self.cam is not None and self.active_action!='disconnect')

    def micro_calibration(self, *, apply=False):
        """Read-only parameter identity. R8.9 online tuning must not add a second feedback loop."""
        try:
            if self.arm is not None and self.arm.config.cartesian_backend=='legacy':
                if self.arm._rt is not None:raise ValueError("原生笛卡尔会话加载了错误的控制器")
                result=dict(applied=True,message="原生笛卡尔控制参数已加载",comparisonText="R8.9 原生控制",
                            report=str(root/"config"/"profile.yaml"))
            else:
                effective=make_core(cfg).params()
                result=dict(applied=True,message="七轴参数已核对 · 100 Hz",
                            comparisonText="J6 ±0.785 rad   ·   工具 670 g",
                            report=str(root/"config"/"best-params-rev488.yaml"))
            if self.arm is not None and self.arm._rt is not None:
                with self.arm._lock:
                    active=self.arm._rt.core.params()
                for key in effective:
                    if key=="ki" and active[key]==0.:continue  # contact inhibition
                    if not np.array_equal(effective[key],active[key]):
                        raise ValueError("运行参数与文件不一致 · "+key)
        except Exception as exc:
            result=dict(applied=False,message="配置核验失败 · "+str(exc)[:84])
        self.calibration_ok=result["applied"]
        emit(microCalibration=result)
        if apply:
            phase("ready" if result["applied"] else "attention","控制参数核验",result["message"])
        return result["applied"]

    def _completed(self, action):
        emit(done=True,owner=self.kind,completedAction=action,sessionActive=self.arm is not None,
             blocked=self.block,holdReview=self.hold_review,revision=self.revision,
             nextAction=self.next_action,ai=self.ai,pendingAI=self.pending_ai)

    def submit(self,d):
        action=d["action"]
        if action=="shadowPreview":
            self.shadow.toggle(d.get("on") is True)
            self.usb.neural_enabled=self.shadow.enabled
            return
        if action=="previewOptions":
            try:self.usb.preview_options=PreviewOptions.parse(d.get('preview'))
            except ValueError as exc:emit(previewError=str(exc))
            return
        if action=="batteryForce":
            try:
                with self.switch:
                    if self.active_action:
                        raise ValueError("请在自动任务开始前设置电池夹持力度")
                    percent=protection.save_battery_force_percent(d.get("percent"))
                emit(batteryForce=percent)
            except (OSError,ValueError) as exc:
                emit(batteryForce=protection.read_battery_force_percent(),batteryForceError=str(exc))
            return
        if action=="jawSpeed":
            try:
                with self.switch:
                    if self.active_action or self.kind=='guide' or self.pending_ai:
                        raise ValueError("请在任务开始前调节夹爪速度")
                    speed=protection.save_jaw_speed(cfg.gripper,d.get("percent"))
                    arm=self.arm
                    if arm is not None:arm.set_gripper_speed(speed)
                emit(jawSpeed=speed)
            except (OSError,ValueError) as exc:
                emit(jawSpeedError=str(exc))
            return
        if action in ("recordStart","recordStop"):
            self.recording_action(action)
            return
        with self.switch:
            if action=="layoutOverlay":
                return  # accepted legacy display hint, no live consumer
            if action in RETIRED_ACTIONS:
                if not self.gate.locked():
                    phase("attention","旧任务入口已停用","请从工作台选择当前支持的任务。")
                    self._completed(action)
                return
            if action=="selectTask":
                view = "paper" if d.get("target") == "marker" else "battery"
                if view!=self.preview_target:self.reset_display_target()
                self.preview_target = view
                return
            if action=="cameraStop":
                if self.active_action=="cameraCalibrate":
                    self.cancel.set()
                    self.camera_calibration.stop()
                return
            if action=="lineStop":
                if self.active_action in LINE_ACTIONS:
                    self.cancel.set()
                    self.lines.stop()
                return
            if action=="stop":
                discard_grip(self)
                self.pending_ai=False
                self.cancel.set()
                if self.active_action in LINE_ACTIONS:self.lines.stop()
                if self.active_action=="cameraCalibrate":self.camera_calibration.stop()
                if self.kind!="guide":return
                d={"action":"endGuide"}
                action="endGuide"
            if action=="ai" and self.ai:return
            if not self.gate.acquire(False):
                if (action=="ai" and d.get("takeover") is True and not self.sim and self.cam
                    and self.active_action in ("move","home","grip","hold","retry")):
                    self.pending_ai=True
                    self.cancel.set()
                    phase("handoff","等待当前操作退出","停止本轮可取消接管，不再推进旧任务。")
                return
            self.cancel.clear()
            self.active_action=action
            threading.Thread(target=self.execute,args=(d,),daemon=True).start()

    def execute(self,d):
        action=d['action']
        try:
            if hasattr(self,"rig"):self.rig.check(action,d)
            elif action in JOBS:raise RuntimeError("缺少相机配置")
            if action in ('cameraOpen','cameraClose'):
                if self.arm is not None or self.ai or self.kind=='guide':
                    raise RuntimeError("请先断开机械臂")
                if action=='cameraOpen':
                    if os.getenv('R1_SIM_ONLY')=='1':raise RuntimeError('离线模式不打开相机')
                    if not self.rig.sources:raise RuntimeError("未选择相机")
                    self.start_cameras()
                    phase('idle','已启动相机采集','等待新画面，机械臂未连接')
                else:
                    self.close_cameras()
                    phase('idle','已关闭相机')
                return
            if action in ('cameraCalibrate','cameraRestore'):
                camera_actions.run(self,d,emit,phase)
                return
            if action in LINE_ACTIONS:
                if self.arm is not None:discard_grip(self)
                self.line_task(d)
                return
            if action!='usbInsert':discard_grip(self)
            if action=="microCalibrate":
                self.micro_calibration(apply=True)
                return
            if action=='connect' and self.reconnect_review and d.get('reviewed') is not True:
                raise RuntimeError("上次停稳未确认，请先核查现场再连接")
            if action in ('stowDisconnect','retryStartup','connect','enable','initialPose','ai','beginGuide','move','grip','home') or action in JOBS:
                panel=protection.inspect_panel()
                if panel['panelRepairRequired']:
                    emit(**panel)
                    raise RuntimeError('请点设置中的保护，核对并修复参数')
            if (action in ('stowDisconnect','retryStartup','enable','initialPose','ai') or action in JOBS) and not self.calibration_ok:
                raise RuntimeError('请先在设置中核对控制参数')
            if action=='initialPose' or (action=='enable' and (d.get('initialPose') is True or d.get('recoverOnly') is True or d.get('stationaryOnly') is True)):
                if d.get('confirmed') is not True:
                    raise RuntimeError('请先确认夹爪空载、已离孔且转场空间充足')
                if ((action!='initialPose' and self.next_action=='usbInsert') or self.ai or self.pending_ai or self.hold_review):
                    raise RuntimeError('请先确认当前夹持或控制会话，保持当前位置')
            if action=="ai" and d.get("takeover") is True:
                if self.hold_review:raise RuntimeError("请先核查保持状态")
                if self.cancel.is_set():raise RuntimeError("已取消交接")
                self.handoff_ai()
                return
            if self.kind=="guide" and action not in ("endGuide","disconnect"):
                raise RuntimeError("请先结束零重力拖动并保持")
            if action in ("beginGuide","endGuide"):
                if not self.arm or self.block:raise RuntimeError("请先确认连接和控制状态")
                self.guide(action=="beginGuide",d.get("confirmed") is True)
            elif action=='connect':
                selected=d.get('controller','robotune')
                if selected not in drivers.selections():raise ValueError('控制器选项无效')
                if self.arm is None:self.selected_controller=selected
                if self.arm is None and 'hd' in d:
                    if type(d['hd']) is not bool:raise ValueError("全局相机模式无效")
                    os.environ['R1_SCENE_COLOR']='detail' if d['hd'] else 'balanced'
                self.connect(False)
                self.reconnect_review=False
                emit(reconnectConfirmed=True,activeController=self.selected_controller)
                self.micro_calibration()
            elif action=='retryStartup':
                if (not self.arm or not self.op or self.kind!='standby' or not self.block
                    or self.hold_review or self.ai or self.pending_ai or d.get('confirmed') is not True):
                    raise RuntimeError('当前会话不在回限保持状态')
                from .rev123_startup import retry_held
                phase('startup','重新回限','按最新关节位置重新规划')
                retry_held(self.op,self.cancel.is_set)
                self.kind='manual';self.block=False
                if d.get('initialPose') is True:
                    from .initial_pose import move
                    move(self.op,self.cancel.is_set,phase)
                    phase('ready','已到初始位','已恢复手动控制')
                else:phase('ready','回限完成','已恢复手动控制')
            elif action in JOBS:self.usb_task(d)
            elif action=='stowDisconnect':
                self.last_metric=self.last_pose_note=''
                if (d.get('confirmed') is not True or self.kind!='manual' or not self.arm
                    or self.block or self.ai or self.pending_ai or self.hold_review):
                    raise RuntimeError('收纳未开始，仍保持连接')
                shot=self.usb.latest
                seat=getattr(shot,'seat',None)
                if (seat and shot.cam is self.cam and 0<=shot.wrist.age<.2
                    and seat.stamp==shot.wrist.ns and (seat.seated or seat.entering)
                    and self.arm.state_dict()['gripper']['active']):
                    raise RuntimeError('疑似仍在孔内，请先脱离插口')
                from .initial_pose import stow
                def stow_phase(code,label,detail,progress):
                    phase(code,label,detail,progress)
                    try:
                        logs.mkdir(parents=True,exist_ok=True)
                        with (logs/'stow.jsonl').open('a') as stream:
                            stream.write(json.dumps(dict(time=datetime.now().astimezone().isoformat(),
                                version=VERSION,label=label,detail=detail),ensure_ascii=False)+'\n')
                    except OSError:pass
                stow(self.op,self.cancel.is_set,stow_phase)
                if self.cancel.is_set():raise RuntimeError('已取消收纳，仍保持连接')
                self.disconnect()
            elif action=='disconnect':self.disconnect()
            elif action in ("resume","retry"):
                if self.kind!="manual" or not self.block:raise RuntimeError("当前无需恢复")
                goal=self.op.retry_goal
                if action=="retry" and goal is None:raise RuntimeError("没有可重试的平移或姿态目标")
                if self.hold_review:
                    if action!='resume' or self.op.sealed:raise RuntimeError("请先核查保持状态")
                    self.confirm_still()
                    if self.hold_review=='jaw':
                        from .manual_session import confirm_grip_hold
                        confirm_grip_hold(self.op)
                    self.hold_review=''
                else:self.op.resume_manual()
                self.block=False
                if action=="retry":
                    r=self.op.move(None,preserve_on_error=True,cancelled=self.cancel.is_set,retry_absolute=goal)
                    phase("ready","目标已到位","当前位置已符合容差，未重复发送。" if r.get("writes")==0 else "已按原绝对目标复核。")
                else:phase("ready","手动已恢复","停稳反馈已确认，未重发上一目标。")
            elif action=='settings':
                if 'values' in d:protection.save_panel(d['values'],repair=d.get('repair') is True)
                else:
                    if protection.inspect_panel()['panelRepairRequired']:raise ValueError("请在保护页修复两组设置")
                    v=arrival.Tolerance(float(d['mm']),float(d['deg']))
                    arrival.save(v)
                emit(**protection.inspect_panel(),panelSaved=True)
            else:
                if not self.arm or self.block or self.cancel.is_set():raise RuntimeError("请核对连接与停机状态")
                if action in ("grip","move","home","hold","manual"):self.next_action=self.last_metric=""
                if action=="manual" and self.kind in ("auto","standby","paused"):
                    from .kinematics import ArmKinematics
                    s=self.confirm_still()
                    if s["mode"]!="cartesian" or s["fault"] or s["stale_channels"] or any(abs(j["dq_rad_s"])>.04 for j in s["joints"]):
                        raise RuntimeError("尚未停稳，未交接")
                    self.op.planner=ArmKinematics.from_config(self.arm.config)
                    if self.kind in ("auto","paused"):self.op.park=np.radians(getattr(self,"park",qdeg(s)).copy())
                    self.op.trail.clear()
                    self.manual_anchor=None
                    self.kind="manual";self.init=False
                    phase("ready","已转手动","当前位置保持不动。完成调整后请重新设定自动起点。")
                elif action=='enable' and not self.kind:
                    if d.get('recoverOnly') is True and any(d.get(k) for k in ('initialPose','unfold','stationaryOnly')):
                        raise RuntimeError("请只选择一种使能方式")
                    if d.get('stationaryOnly') is True and (d.get('initialPose') or d.get('unfold')):
                        raise RuntimeError("请只选择一种使能方式")
                    if self.arm._rt is None and d.get('unfold') is True:
                        raise RuntimeError('原生笛卡尔模式请使用当前位置使能')
                    self.op.activate(recover=self.arm._rt is not None,cancelled=self.cancel.is_set,notice=phase);self.kind='manual'
                    if d.get("initialPose") is True:
                        from .initial_pose import move
                        move(self.op,self.cancel.is_set,phase,startup=True)
                    elif self.arm._rt is not None and d.get('recoverOnly') is True and d.get('workingClearance') is True:
                        from .startup_motion import folded,unfold
                        from .usbc.departure import needs_departure
                        plan=self.arm._rt.start_plan
                        if plan is not None and folded(plan.goal) and needs_departure(np.degrees(plan.goal)):
                            unfold(self.op,self.cancel.is_set,phase)
                    elif d.get("unfold") is True:
                        from .startup_motion import unfold
                        unfold(self.op,self.cancel.is_set,phase)
                    receipt=getattr(self.op,'startup_receipt',{})
                    try:
                        logs.mkdir(parents=True,exist_ok=True)
                        with (logs/"robotune-enable.jsonl").open("a") as f:
                            f.write(json.dumps(dict(version=VERSION,when=datetime.now().astimezone().isoformat(),**receipt))+"\n")
                    except OSError:traceback.print_exc(file=sys.stderr)
                    rise=receipt.get("measured_delta_mm",[0,0,0])[2]
                    peak=receipt.get("z_max_mm",rise);bottom=receipt.get("z_min_mm",rise)
                    if 'initial_pose' in receipt:
                        self.last_metric=self.last_pose_note=''
                        self.manual_anchor=None
                        phase('ready','已使能 · 已到初始位','半折叠工作位')
                    elif self.arm._rt is None:
                        phase('ready','原生笛卡尔已使能','当前位置保持')
                    else:
                        phase('ready','已展开至工作位' if 'unfold' in receipt else ('已使能 · 回限保持' if d.get('recoverOnly') else 'Robotune 已使能'),f'启动 Z 变化 {rise:+.2f} mm · 范围 {bottom:+.2f} 至 {peak:+.2f} mm')
                elif self.kind=='manual':
                    if action=='hold':r=self.op.hold()
                    elif action=='move':r=self.op.move(d['xyz'],d['angles'],preserve_on_error=True,cancelled=self.cancel.is_set)
                    elif action=='grip':
                        from .manual_session import manual_jaw
                        if self.lines.live is not None:self.lines.live.reset_tool()
                        r=manual_jaw(self,d['pct'])
                    elif action=='initialPose':
                        from .initial_pose import move
                        shot=getattr(self.usb,'latest',None)
                        seat=getattr(shot,'seat',None)
                        if (seat and shot.cam is self.cam and 0<=shot.wrist.age<.2
                            and seat.stamp==shot.wrist.ns and (seat.seated or seat.entering)
                            and not seat.obstructed and self.arm.state_dict()['gripper']['active']):
                            raise RuntimeError('疑似仍在孔内，请先脱离插口')
                        r=move(self.op,self.cancel.is_set,phase,retain_grip=True)
                        self.manual_anchor=None
                        self.next_action=self.last_metric=self.last_pose_note=''
                        self.op.last_move=r
                    elif action=='home':
                        for _ in range(2*len(self.op.trail)+2):
                            r=self.op.home_step(preserve_on_error=True,cancelled=self.cancel.is_set)
                            if r['at_park']:break
                        if not r['at_park']:raise RuntimeError("回位未确认")
                    else:raise ValueError("未知操作")
                    phase('ready','操作回执',r['outcome'])
                else:raise RuntimeError('控制入口互斥，请核对当前会话')
        except Exception as exc:
            discard_grip(self)
            # Only a deliberate cooperative cancellation may release the
            # previous owner. Never clear a hardware or unconfirmed-stop latch.
            if (self.cancel.is_set() and self.arm and not self.arm._stop_unconfirmed
                    and (isinstance(exc,hw.StopRequest) or str(exc)=="现场已取消")
                and (not self.op.sealed or getattr(self.op,"hold_requested",False))):
                self.op.sealed=False
                self.block=False
                if self.kind=="auto":
                    self.op.park=np.radians(self.park.copy())
                    from .kinematics import ArmKinematics
                    self.op.planner=ArmKinematics.from_config(self.arm.config)
                    self.kind="standby";self.init=False;self.manual_anchor=None
                elif not self.kind and self.arm.mode==ControlMode.CARTESIAN:
                    self.op.park=np.radians(qdeg(self.arm.state_dict()))
                    from .kinematics import ArmKinematics
                    self.op.planner=ArmKinematics.from_config(self.arm.config)
                    self.kind="standby"
            if self.op and self.op.sealed:self.block=True
            if action=="enable" and self.arm and self.arm._rt is not None and self.arm._rt.startup_aborted:
                self.block=True;self.kind="standby"
            if isinstance(exc,ArrivalTimeout) or action in ('enable','retryStartup','initialPose','connect','stowDisconnect'):
                try:
                    logs.mkdir(parents=True,exist_ok=True)
                    with (logs/'startup-errors.jsonl').open('a') as report:
                        report.write(json.dumps(dict(when=datetime.now().astimezone().isoformat(),
                            action=action,stationary=bool(d.get('stationaryOnly')),owner=self.kind,
                            q_deg=([j['q_deg'] for j in self.arm.state_dict()['joints']] if self.arm else None),
                            reason=str(exc)),ensure_ascii=False)+"\n")
                except OSError:pass
            if action=='connect':
                if isinstance(exc,TimeoutError) and 'timed out waiting for arm feedback' in str(exc):
                    phase('attention','关节反馈超时','串口已打开，但未收齐关节反馈，连接已结束。\n'+str(exc))
                else:
                    phase('attention','启动连接失败',str(exc))
            else:
                phase('attention','操作中断',str(exc))
        finally:
            if action in ("move","home","initialPose","retry") and self.op and self.op.last_move:
                try:
                    logs.mkdir(parents=True,exist_ok=True)
                    with (logs/"desktop-moves.jsonl").open("a") as f:
                        f.write(json.dumps(dict(time=datetime.now().astimezone().isoformat(),action=action,
                            mock=self.sim,blocked=self.block,**self.op.last_move))+"\n")
                except OSError:pass
                self.op.last_move=None
            with self.switch:
                if (action=="beginGuide" and self.cancel.is_set() and self.kind=="guide"
                    and not self.stop.is_set()):
                    # Esc can land between set_mode() and releasing the command
                    # gate. Keep ownership through the return-to-hold receipt.
                    self.pending_ai=False
                    self.active_action="endGuide"
                    threading.Thread(target=self.execute,args=({"action":"endGuide"},),daemon=True).start()
                elif self.pending_ai and not self.stop.is_set():
                    self.pending_ai=False
                    self.cancel.clear()
                    self.active_action="ai"
                    threading.Thread(target=self.execute,args=({"action":"ai","takeover":True},),daemon=True).start()
                else:
                    self.active_action=""
                    self.gate.release()
                    self.revision+=1
                    self._completed(action)
    def run(self):
        # Bound Python handoff latency. Numerical kernels use single-threaded
        # OpenCV/BLAS; independent scene and wrist branches can overlap.
        sys.setswitchinterval(.001)
        vision=threading.Thread(target=self.observe,name="usb-wrist",daemon=True)
        model=threading.Thread(target=self.stream_model,name="model-snapshots",daemon=True)
        model.start()
        shadow=threading.Thread(target=self.shadow.run,args=(self.stop,),name="wrist-ai-preview",daemon=True)
        shadow.start()
        vision.start()
        preview=threading.Thread(target=self.render_frames,name="workbench-preview",daemon=True)
        preview.start()
        threading.Thread(target=self.telemetry,daemon=True).start()
        emit(online=True,**protection.inspect_panel(),jawSpeed=protection.read_jaw_speed(cfg.gripper)[1],
             batteryForce=protection.read_battery_force_percent())
        self.line_status()
        emit(cameraStatus=self.camera_calibration.snapshot())
        self.micro_calibration()
        phase("idle","连接设备后开始", "连接机械臂和双摄，核对空爪与净空后使能并回初始位。")
        for line in sys.stdin:
            try:
                d=json.loads(line)
                if not isinstance(d,dict) or not isinstance(d.get('action'),str):raise ValueError('指令格式无效')
                self.submit(d)
            except (ValueError,KeyError,TypeError) as exc:
                phase('attention','指令未执行',str(exc)[:120])
        if recordings.current is not None:recordings.stop(emit)
        with self.switch:
            self.pending_ai=False
            self.cancel.set()
            if self.active_action in LINE_ACTIONS:self.lines.stop()
            if self.active_action=="cameraCalibrate":self.camera_calibration.stop()
            self.stop.set()
        if self.arm and self.gate.acquire(timeout=3):
            try:
                if not self.arm.is_connected or self.idle_on_exit():self.release_closed()
            finally:self.gate.release()
        if self.arm:
            # Lost GUI does not confirm empty jaws or supported unloading.
            from .cartesian_pacing import hold_measured
            try:
                if self.kind=="guide":
                    self.guide(False)
                else:hold_measured(self.arm)
            except Exception:pass
            while self.arm and self.arm.is_connected:
                if self.idle_on_exit():
                    self.release_closed()
                    break
                time.sleep(1)
        self.close_cameras()
        vision.join(timeout=3.)
        preview.join(timeout=1.)
        model.join(timeout=1.)
        shadow.join(timeout=1.)
        if not vision.is_alive():self.usb.close()
if __name__=='__main__':
    if "--no-device-check" in sys.argv:
        # No Desktop, no serial lease, no camera start, no command dispatch.
        assembly.start()
        camera_port.Rig()
        for name in drivers.selections():drivers.bind(name,cfg)
        params=make_core(cfg).params()
        emit(online=True,hardwareDisabled=True,panel=protection.defaults,panelDefaults=protection.defaults,
             panelMaximum=protection.maximum,mm=1.5,deg=1.5,microCalibration=dict(applied=True,message="七轴参数已核对 · 100 Hz",comparisonText="J6 ±0.785 rad   ·   工具 670 g"))
        phase("idle","连接设备后开始","连接机械臂和双摄，核对空爪与净空后使能并回初始位。")
        for _ in sys.stdin:
            emit(done=True,hardwareDisabled=True)
    else:
        Desktop().run()
