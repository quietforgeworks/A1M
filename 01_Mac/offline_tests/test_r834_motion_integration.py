"""No device. Use the actual arm tick with a deterministic in-memory motor sink."""
import os,threading
from pathlib import Path
import numpy as np
import pytest
from r1_control.r1line_service import LineService,LineCancelled
from r1_control.r1line.simulation import VIRTUAL_Q
from r1_control.r1line.identify import gravity
from r1_control.controller import ArmController,ControlMode
from r1_control.bus.base import BusSnapshot,MotorFeedback
from r1_control.config import repo_root,load_config
from r1_control.usbc.geometry_usb import profile,tip_pose
from r1_control.r1line import Model

class Sink:
    def __init__(self,cfg):
        self.cfg=cfg
        self.q=VIRTUAL_Q.copy()
        self.v=np.zeros(7)
        self.time=100000000000
        self.sent=[]
        self.fault=0
    def is_open(self):return True
    def feedback_clock_ns(self):return self.time
    def snapshot(self):
        tau=gravity(self.q)
        def m(i,q,v,t):
            return MotorFeedback(motor_id=i,q=q,dq=v,tau=t,mode=1,temp_driver=28,
                temp_winding=26,voltage=48.,ready=True,stamp_ns=self.time,error_code=0)
        joints=tuple(m(i,self.q[i],self.v[i],tau[i]) for i in range(7))
        cfg=self.cfg.gripper
        return BusSnapshot(arm=joints,gripper=m(7,cfg.closed_rad+.3*(cfg.open_rad-cfg.closed_rad),0.,-.25),
                          all_arm_ready=True,gripper_ready=True)
    def step(self,cmds,grip):
        cmd=np.array([[m.q,m.dq,m.tau,m.kp,m.kd] for m in cmds])
        assert cmd.shape==(7,5) and np.isfinite(cmd).all()
        self.v=(cmd[:,0]-self.q)/.01
        self.q=cmd[:,0].copy()
        self.sent.append(cmd)
        self.time+=10_000_000
    def stop_all(self):
        self.fault+=1

@pytest.mark.parametrize("backend",["legacy","robotune_rev488"])
def test_service_uses_existing_single_writer(tmp_path,backend):
    cfg=load_config(repo_root()/'config/profile.yaml').get_arm('arm3')
    if backend=='legacy':cfg=cfg.model_copy(update={'cartesian_backend':'legacy','cartesian_alignment_friction':True})
    sink=Sink(cfg)
    arm=ArmController(cfg,mock=True,bus_factory=lambda _:sink)
    arm._bus=arm._snapshot_bus=sink
    arm._snapshot=sink.snapshot()
    arm._mode=ControlMode.IDLE
    arm._gripper_detected=True
    arm.set_mode(ControlMode.CARTESIAN)
    arm._kp_ramp_elapsed=cfg.soft_start_s
    arm._gripper_q_cmd=arm._gripper_q_goal=arm._snapshot.gripper.q
    # First control cycle consumes a new motor exposure after the held sample.
    sink.time+=10_000_000
    svc=LineService(directory=tmp_path,simulate=True,backend=backend)
    svc.attach(arm,simulate=True)
    assert not sink.sent
    events=[]
    halt=threading.Event()
    ticks=[]
    def run():
        while not halt.is_set():
            route=arm._cartesian_trajectory
            if route is not None and route.pending is not None:
                arm._step_once(.01,sink.time*1.e-9)
                ticks.append(sink.time)
            else:halt.wait(.0005)
    worker=threading.Thread(target=run,daemon=True)
    worker.start()
    try:
        result=svc.move([.5,0,0],2.,start=lambda:events.append('start'),
            preview=lambda a,p:bool(events.append(p) is None))
        assert result['ticks']==len(sink.sent)==len(ticks)
        assert events==['line','start']
        assert result['remaining_mm']<.16
        assert arm._cartesian_trajectory is None and not sink.fault
        count=len(ticks)
        with pytest.raises(LineCancelled):svc.move([.5,0,0],2.,start=svc.stop)
        assert len(ticks)==count and arm._cartesian_trajectory is None
    finally:
        halt.set();worker.join()
        svc.detach()

def test_model_matches_usb_c_coordinates():
    for q in [VIRTUAL_Q,VIRTUAL_Q+.01,VIRTUAL_Q-.01]:
        cfg=profile();cfg.update(tip_mm=154.2,tip_side_mm=-2.1,tip_cross_mm=4.3)
        p,r=tip_pose(np.degrees(q),cfg)
        u,v,_=Model(tip=[154.2,-2.1,4.3]).fk(q)
        np.testing.assert_allclose(u,p,atol=1.e-9)
        np.testing.assert_allclose(v,r,atol=1.e-9)

def test_cancel_and_persist(tmp_path):
    svc=LineService(directory=tmp_path,simulate=True)
    svc.stop()
    assert svc.run('verify')['state']=='cancelled'
    svc.arm_run()
    def cancel(row):
        if row['tick']>=121:svc.stop()
    assert svc.run('calibrate',emit=cancel)['state']=='cancelled'
    assert svc._virtual is None and not svc.path.exists()
    svc.arm_run()
    result=svc.run('verify',verification=dict(repeat=1))
    assert result['state']=='completed' and not result['physicalPass']
    assert len(result['directions'])==6 and result['completed']==12
    assert LineService(directory=tmp_path,simulate=True).snapshot()['tick']==result['tick']
    assert LineService(directory=tmp_path,simulate=True,backend='legacy').snapshot()['state']=='idle'
    assert LineService(directory=tmp_path).snapshot()['state']=='idle'

@pytest.mark.parametrize("backend",["legacy","robotune_rev488"])
def test_immediate_verify_after_cancel_uses_new_stationary_datum(tmp_path,backend):
    """Cancel while swinging. Immediately qualify without waiting in the test."""
    cfg=load_config(repo_root()/'config/profile.yaml').get_arm('arm3')
    if backend=='legacy':
        cfg=cfg.model_copy(update={'cartesian_backend':'legacy','cartesian_alignment_friction':True})
    sink=Sink(cfg)
    arm=ArmController(cfg,mock=True,bus_factory=lambda _:sink)
    arm._bus=arm._snapshot_bus=sink
    arm._snapshot=sink.snapshot()
    arm._mode=ControlMode.IDLE
    arm._gripper_detected=True
    arm.set_mode(ControlMode.CARTESIAN)
    arm._kp_ramp_elapsed=cfg.soft_start_s
    arm._gripper_q_cmd=arm._gripper_q_goal=arm._snapshot.gripper.q
    sink.time+=10_000_000
    service=LineService(directory=tmp_path,simulate=True,backend=backend)
    service.attach(arm,simulate=True)
    datum=[]
    def fresh(after,timeout):
        # Advance one existing hold tick deterministically. No trajectory
        # or motion request may be installed while acquiring the datum.
        assert arm._cartesian_trajectory is None
        before=arm._q_cmd.copy()
        arm._step_once(.01,sink.time*1.e-9)
        np.testing.assert_allclose(before,arm._q_cmd,atol=1.e-9)
        datum.append(sink.time)
        return arm._feedback_sequence!=after
    arm.wait_feedback=fresh
    halt=threading.Event()
    issued=[]
    def writer():
        while not halt.is_set():
            route=arm._cartesian_trajectory
            if route is not None and route.pending is not None:
                arm._step_once(.01,sink.time*1.e-9)
                issued.append(sink.time)
                if len(issued)==26:service.stop()
            else:halt.wait(.0005)
    worker=threading.Thread(target=writer,daemon=True)
    worker.start()
    try:
        result=service.run('calibrate')
        assert result['state']=='cancelled' and arm._cartesian_trajectory is None
        assert not service.path.exists() and len(issued)==26
        assert len(datum)>=4
        datum.clear();service.arm_run()
        repeat=10 if os.environ.get('R1LINE_FULL_SWEEP')=='1' else 1
        verification=service.run('verify',verification=dict(repeat=repeat))
        print(backend,verification['state'],verification['passed'],verification['pathMM'],verification['endMM'])
        assert len(datum)>=4
        assert verification['state']=='completed',verification['message']
        assert verification['passed']==verification['completed']==12*repeat
        assert verification['endMM']<.25 and verification['pathMM']<=.5
        assert not verification['physicalPass']
        service.arm_run()
        fresh_count=len(datum)
        def cancel_at_datum(row):
            if row['phaseKey']=='datum':service.stop()
        assert service.run('verify',emit=cancel_at_datum)['state']=='cancelled'
        assert len(datum)==fresh_count and arm._cartesian_trajectory is None
    finally:
        halt.set();worker.join()
        service.detach()
