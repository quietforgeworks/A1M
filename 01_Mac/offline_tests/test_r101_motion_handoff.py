"""Actual USB-C Cartesian dispatcher and ArmController tick on a memory-only bus.

The ideal sink can deliberately delay feedback, hold a joint, or expose a bad
timestamp. No camera, serial open, reconnect or physical output is possible.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import threading
import time
from types import SimpleNamespace as NS
import math
import numpy as np
import pytest

from drive import qdeg
from hardware import StopRequest
from r1_control.usbc import line_approach
from r1_control.usbc.alignment import axes
from r1_control.usbc.cartesian import Cartesian,Replan,plan
from r1_control.usbc.geometry_usb import profile,tip_pose,Target
from r1_control.controller import ArmController,ControlMode
from r1_control.config import load_config,repo_root
from r1_control.operator_native import Operator
from r1_control.legacy_local_transport import InProcessArm
from r1_control.r1line_service import LineService
from r1_control.r1line.simulation import VIRTUAL_Q
from test_r834_motion_integration import Sink
from test_rt123_flow import entry_pose

BACKENDS=('legacy','robotune_rev488')

class MemorySink(Sink):
    def __init__(self,cfg,q):
        super().__init__(cfg)
        self.q=q.copy()
        self.threads=set()
        self.reference=[]
        self.samples=[]
        self.tau=[]
        self.fault_mode=None
        self.hook=None
        self.decay=1.
        self.payload=None
    def snapshot(self):
        base=super().snapshot()
        arm=list(base.arm)
        g=base.gripper
        cfg=self.cfg.gripper
        g=replace(g,q=cfg.closed_rad+.03*(cfg.open_rad-cfg.closed_rad))
        if self.fault_mode=='out_of_sync':
            arm[2]=replace(arm[2],stamp_ns=self.time-16_000_000)
        if self.fault_mode=='stale':
            arm[2]=replace(arm[2],stamp_ns=self.time-10_000_000)
        if self.fault_mode=='fault':
            arm[2]=replace(arm[2],error_code=1)
        if self.fault_mode=='gripper':
            g=replace(g,error_code=19)
        return replace(base,arm=tuple(arm),gripper=g)
    def step(self,cmds,grip):
        self.threads.add(threading.get_ident())
        before=self.q.copy()
        super().step(cmds,grip)
        self.q=before+(self.q-before)*self.decay
        self.v=(self.q-before)/.01
        self.samples.append(self.q.copy())
        if self.hook:self.hook(self)

@contextmanager
def actual(tmp_path,backend,*,near=True,watch=None,factory=MemorySink,q0=None):
    params=profile()
    params.update(tip_mm=154.2969,tip_side_mm=-2.4644,tip_cross_mm=4.7861,
                  _single_stroke=True,_servo_entry=True,_fixed_tip=True)
    cfg=load_config(repo_root()/'config/profile.yaml').get_arm('arm3')
    if backend=='legacy':cfg=cfg.model_copy(update={'cartesian_backend':'legacy','cartesian_alignment_friction':True})
    q=np.array(q0,float) if q0 is not None else entry_pose(params,12.) if near else VIRTUAL_Q.copy()
    bus=factory(cfg,q)
    arm=ArmController(cfg,mock=True,bus_factory=lambda _:bus)
    arm._bus=arm._snapshot_bus=bus
    arm._snapshot=bus.snapshot()
    arm._mode=ControlMode.IDLE
    arm._gripper_detected=True
    arm.set_mode(ControlMode.CARTESIAN)
    arm._kp_ramp_elapsed=cfg.soft_start_s
    arm._gripper_active=True
    arm._gripper_q_cmd=arm._gripper_q_goal=arm._snapshot.gripper.q
    bus.time+=10_000_000
    cancel=threading.Event()
    svc=LineService(directory=tmp_path,simulate=True,backend=backend)
    svc.attach(arm,simulate=True,cancel=cancel.is_set)
    op=Operator(arm)
    io=InProcessArm(arm)
    logs=[]
    def log(event,**data):
        logs.append(dict(event=event,writes=len(bus.sent),data=data))
    cart=Cartesian(io,op,cancel,params,1.,log)
    p,r=tip_pose(np.degrees(q),params)
    n=np.array([0.,0.,1.])
    xyz=p-12.*n
    pts=np.array([xyz+[x,y,0.] for x in (-16.5,16.5) for y in (-9.75,9.75)])
    target=Target(np.vstack([pts,xyz]),False)
    job=NS(d=NS(lines=NS(live=svc)),cfg=params,single_stroke=True,occupied=False,
           free_observation=lambda:True,target=target,edge_mode=True,grip_ready=lambda:True,
           fixed_grip=object(),effort=NS(error=None),recheck_before_rim=False,hold_for_contact=False,
           crossed_rim=False,scanning=False,finishing=False)
    line_approach.sync_tool(job)
    cart.line_window=line_approach.choose(job)
    x=NS(cart=cart,op=op,arm=arm,bus=bus,svc=svc,job=job,logs=logs,cancel=cancel,n=n,q=q,p=p,r=r,
         observed=[],ticks=0,writer_exc=None)
    def observe():
        cart.poll()
        state=cart.read()
        x.observed.append((len(bus.sent),state['feedback_sequence'],cart.dispatched))
        if watch:watch(x)
    cart.watch=observe
    halt=threading.Event()
    need_tick=threading.Event()
    original_wait=arm.wait_feedback
    def wake_writer(seq,timeout):
        need_tick.set()
        return original_wait(seq,timeout)
    arm.wait_feedback=wake_writer
    def writer():
        try:
            while not halt.is_set():
                route=arm._cartesian_trajectory
                if need_tick.is_set() or (route is not None and getattr(route,'pending',None) is not None):
                    need_tick.clear()
                    arm._step_once(.01,bus.time*1.e-9)
                    if route is not None:bus.reference.append(route.last.copy())
                    x.ticks+=1
                else:halt.wait(.00016)
        except BaseException as exc:x.writer_exc=exc
    worker=threading.Thread(target=writer,daemon=True)
    worker.start()
    try:
        with io.lease():
            yield x
    finally:
        halt.set();worker.join(2.)
        assert not worker.is_alive()
        assert x.writer_exc is None,x.writer_exc
        assert not arm._cartesian_trajectory
        assert len(bus.threads)<=1 and threading.get_ident() not in bus.threads
        svc.detach()


def go(x,delta,*,rate=1.):
    q=qdeg(x.cart.read())
    start,R=tip_pose(q,x.job.cfg)
    return x.cart.go(None,None,rate,options=[(0.,start+delta,R,False)],free_alignment=True)


@pytest.mark.parametrize('backend',BACKENDS)
@pytest.mark.parametrize('d',[[1.,0.,0.],[0.,0.,-2.7],[.5,0.,0.]])
def test_real_cartesian_go_through_usb_line_and_single_writer(tmp_path,backend,d):
    with actual(tmp_path,backend) as x:
        report=go(x,np.asarray(d))
        assert report['planner']=='R1Line'
        assert report['tip_error_mm']<=.20 and report['within']
        assert x.cart.dispatched and x.cart.last_tip_report is report
        assert not x.arm._cartesian_trajectory and x.svc.series is None
        assert x.ticks==len(x.bus.sent)>0
        assert [r['event'] for r in x.logs].count('dispatch')==1
        assert x.logs[-1]['event']=='receipt'
        assert len(x.observed)>=len(x.bus.sent)
        assert not x.bus.fault

@pytest.mark.parametrize('backend',BACKENDS)
def test_one_stale_channel_waits_in_place_for_complete_feedback(tmp_path,backend):
    with actual(tmp_path,backend) as x:
        stream=[]
        def hook(sink):
            if len(sink.sent)==10:
                sink.fault_mode='stale'
                stream.append(x.arm._cartesian_trajectory)
            if len(sink.sent)==11:sink.fault_mode=None
        x.bus.hook=hook
        report=go(x,[1.,0.,0.])
        assert report['within']
        telemetry=stream[0].timing()
        assert telemetry['feedback_waits']==telemetry['feedback_recovered']==1
        assert telemetry['feedback_missing_axes']==[3]
        assert telemetry['feedback_longest_gap_ms']==20.
        assert len(x.bus.sent)==stream[0].sent_count+1
        np.testing.assert_allclose(x.bus.reference[9][0],x.bus.reference[10][0])
        np.testing.assert_array_equal(x.bus.reference[10][1:],0.)
        assert [r['writes'] for r in x.logs if r['event']=='dispatch']==[1]

@pytest.mark.parametrize('backend',BACKENDS)
def test_no_duplicate_dispatch_after_stop_at_first_tick(tmp_path,backend):
    with actual(tmp_path,backend) as x:
        x.bus.hook=lambda s:x.cancel.set()
        with pytest.raises(StopRequest):
            go(x,[1.,0.,0.])
        assert x.cart.dispatched and len(x.bus.sent)==1
        assert [r['event'] for r in x.logs].count('dispatch')==1
        assert x.logs[-1]['event']=='route_interrupted' and x.logs[-1]['data']['dispatched']
        assert x.arm._cartesian_trajectory is None

@pytest.mark.parametrize('backend',BACKENDS)
def test_cancel_before_first_tick_never_publishes_dispatch(tmp_path,backend):
    with actual(tmp_path,backend) as x:
        # Cancellation between trajectory registration and first tick.
        def visit():
            if x.arm._cartesian_trajectory is not None:x.cancel.set()
            x.cart.poll()
        x.cart.watch=visit
        with pytest.raises(StopRequest):
            go(x,[1.,0.,0.])
        assert not x.cart.dispatched and not x.bus.sent
        assert all(r['event']!='dispatch' for r in x.logs)
        assert x.arm._cartesian_trajectory is None

@pytest.mark.parametrize('backend',BACKENDS)
def test_global_change_in_flight_never_replays_suffix(tmp_path,backend):
    from r1_control.usbc.tasks import Changed
    def relocate(x):
        if len(x.bus.sent)==14:
            raise Changed('全局连续观测到充电器已移位')
    with actual(tmp_path,backend,watch=relocate) as x:
        with pytest.raises(Changed) as raised:go(x,[5.,0.,0.])
        assert raised.value.dispatched and len(x.bus.sent)==14
        assert [r['event'] for r in x.logs].count('dispatch')==1
        assert x.arm._cartesian_trajectory is None and not x.svc.series

@pytest.mark.parametrize('backend',BACKENDS)
def test_bad_tool_alignment_does_not_dispatch(tmp_path,backend):
    with actual(tmp_path,backend) as x:
        x.svc.reset_tool()
        with pytest.raises(Replan,match='基准'):
            go(x,[.5,0.,0.])
        assert not x.cart.dispatched and not x.bus.sent

@pytest.mark.parametrize('backend',BACKENDS)
def test_mode_lease_and_contact_guards(tmp_path,backend):
    with actual(tmp_path,backend) as x:
        x.job.hold_for_contact=True
        assert line_approach.choose(x.job) is None
        x.job.hold_for_contact=False
        x.job.effort.error='fault'
        assert line_approach.choose(x.job) is None
        x.job.effort.error=None
        x.job.crossed_rim=True
        assert line_approach.choose(x.job) is None
        x.job.crossed_rim=False
        x.job.grip_ready=lambda:False
        assert line_approach.choose(x.job) is None
        assert not x.bus.sent

@pytest.mark.parametrize('backend',BACKENDS)
def test_feedback_jump_aborts_without_replaying(tmp_path,backend):
    with actual(tmp_path,backend) as x:
        def jump(sink):
            if len(sink.sent)==5:sink.time+=110_000_000
        x.bus.hook=jump
        with pytest.raises(RuntimeError,match='反馈不同步|反馈时间戳'):go(x,[1.,0.,0.])
        assert x.arm._cartesian_trajectory is None and x.cart.dispatched
        assert len(x.bus.sent)==6
        assert x.logs[-1]['event']=='route_interrupted'

@pytest.mark.parametrize('backend',BACKENDS)
def test_feedback_fault_aborts_without_next_command(tmp_path,backend):
    with actual(tmp_path,backend) as x:
        def fault(sink):
            if len(sink.sent)==7:sink.fault_mode='fault'
        x.bus.hook=fault
        with pytest.raises(RuntimeError):go(x,[1.,0.,0.])
        assert x.arm._cartesian_trajectory is None and x.arm.mode==ControlMode.FAULT
        assert len(x.bus.sent)==7 and x.bus.fault
        assert x.logs[-1]['event']=='route_interrupted'
