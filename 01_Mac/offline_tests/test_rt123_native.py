"""Device-free tests for the real Robotune cycle, startup and path changes."""
import csv
import threading
import time
import math
from pathlib import Path
from types import SimpleNamespace as NS
from collections import deque
import numpy as np
import pytest
from r1_control.rev123 import make_core,DT,SHA,EMPTY,configuration,BACKEND
from r1_control.rev123_path import RobotunePath,manual_route,peaks
from r1_control.rev123_startup import idle_check
from r1_control.controller import ArmController, ControlMode
from r1_control.config import load_config,repo_root
from r1_control.kinematics import ArmKinematics
from r1_control.bus.base import MotorFeedback,BusSnapshot
from r1_control.usbc.torque import EffortTrace,map_feedback_times
from r1_control.usbc.cartesian import tip_receipt,plan,tool_frame
from r1_control.usbc.geometry_usb import tip_pose,profile
from r1_control.operator_native import Operator
from r1_control import rev123_startup
from transfer import OBS

Q=np.array([5.8,112.,11.87,89.27,-94.66,27.59,-66.09])
NEAR=np.array([21.67193,47.22772,-17.53066,49.25853,-11.97365,-40.91210,-5.09486])
EXT=np.array([-144.26214,-2.36045,-19.75886,65.74929,94.61223,-3.81882,89.67871])
def config():return load_config(repo_root()/'config/profile.yaml').get_arm('arm3')

class Bus:
    def __init__(self,q):
        self.q=np.radians(q);self.v=self.q*0.;self.mode=0;self.t=1_000_000_000_000
        self.log=[];self.revoke=False;self.error=0
    def is_open(self):return True
    def active_tx_inhibited(self):return self.revoke
    def feedback_clock_ns(self):return self.t
    def snapshot(self):
        def fb(i):
            return MotorFeedback(motor_id=i,q=self.q[i] if i<7 else 2.118,dq=self.v[i] if i<7 else 0.,
                 tau=0.,mode=self.mode if i<7 else 0,temp_driver=23,temp_winding=28,voltage=48.,
                 ready=True,stamp_ns=self.t,error_code=self.error if i==2 else 0)
        return BusSnapshot(tuple(fb(i) for i in range(7)),fb(7),True,True)
    def stop_all(self):self.mode=0
    def step(self,cmds,jaw):
        assert len(cmds)==7;assert not jaw.mode
        self.mode=cmds[0].mode
        if self.mode:
            self.q=np.array([s.q for s in cmds]);self.v=np.array([s.dq for s in cmds])
        self.log.append(cmds)

def host(pose=NEAR):
    bus=Bus(pose);arm=ArmController(config(),mock=True,bus_factory=lambda _:bus)
    arm._bus=arm._snapshot_bus=bus;arm._mode=ControlMode.IDLE;arm._snapshot=bus.snapshot()
    arm._gripper_detected=True;arm._fk=arm.kin.fk(bus.q)
    arm._q_cmd=bus.q.copy();arm._gripper_q_goal=arm._gripper_q_cmd=arm._snapshot.gripper.q
    return arm,bus

class Clock:
    def __init__(self,a,b):self.a=a;self.b=b
    def monotonic(self):return self.b.t*1.e-9
    def sleep(self,dt):
        for i in range(math.ceil(dt/DT)):
            self.b.t+=10_000_000
            self.a._step_once(DT,self.monotonic())

@pytest.mark.parametrize('pose,axes',[(NEAR,()),(EXT,(2,3,7)),(Q,())])
def test_enable_to_work_state(pose,axes,monkeypatch):
    arm,bus=host(pose);clock=Clock(arm,bus)
    monkeypatch.setattr(rev123_startup,'time',clock)
    op=Operator(arm)
    op.activate(recover=True)
    state=arm.state_dict()
    assert not state['startup_recovery'] and not state['startup_aborted']
    assert state['mode']=='cartesian' and state['cartesian_backend']==BACKEND
    if axes:
        plan=arm._rt.start_plan
        assert plan.axes==axes
        np.testing.assert_allclose(plan.goal,np.clip(np.radians(pose),arm.kin.lower_limits+.02,
                                  arm.kin.upper_limits-.02),atol=1.e-12)
        np.testing.assert_allclose(bus.q,plan.goal,atol=1e-10)
        for k in range(7):
            seq=np.array([row[k].q for row in bus.log if row[k].mode])
            assert np.ptp(seq[:48])<1.e-10
            if k+1 in axes:assert (np.diff(seq)*np.sign(seq[-1]-seq[0])>=-1.e-9).all()
            else:assert np.ptp(seq)<1.e-10
        speeds=np.array([[m.dq for m in row] for row in bus.log])
        assert np.all(np.max(abs(speeds),axis=0)<=arm._rt.params['joint_vel']*.25+1e-8)
    else:
        np.testing.assert_allclose(bus.q,np.deg2rad(pose),atol=1.e-12)
    np.testing.assert_allclose(op.park,bus.q,atol=1.e-7)

@pytest.mark.parametrize('kind',['paused','hardware','drift','stale','out_of_band','desk','occupied','stopped'])
def test_recovery_refuses_or_holds(kind,monkeypatch):
    pose=EXT.copy()
    if kind=='out_of_band':pose[1]=-13.
    if kind=='desk':pose=np.array([-151.66041,-2.47889,-10.40718,180.08141,94.68596,-2.41875,-4.80578])
    arm,bus=host(pose);clock=Clock(arm,bus)
    monkeypatch.setattr(rev123_startup,'time',clock)
    if kind=='hardware':bus.error=1
    if kind=='stale':bus.t+=250_000_000
    if kind=='occupied':arm._gripper_active=True
    if kind=='stopped':bus.revoke=True
    injected=False
    def check():
        nonlocal injected
        if not injected and kind=='drift' and clock.monotonic()>1000.61:
            bus.q[1]-=.02
            injected=True
        return kind=='paused' and clock.monotonic()>1000.56
    with pytest.raises((ValueError,RuntimeError)):
        Operator(arm).activate(recover=True,cancelled=check)
    if kind in ('paused','drift'):
        assert arm._rt.startup_aborted
        # An asynchronous stop holds the last measured snapshot, which is
        # one cycle earlier than the plant's most recent command.
        last=np.array([f.q for f in arm._snapshot.arm])
        i=len(bus.log)
        clock.sleep(.25)
        for batch in bus.log[i:]:
            np.testing.assert_allclose(last,[c.q for c in batch],atol=1.e-10)
            np.testing.assert_array_equal([c.dq for c in batch],np.zeros(7))
        np.testing.assert_allclose(last,bus.q,atol=1.e-10)
    else:assert not any(c[0].mode for c in bus.log)

def test_manual_target_uses_rev488_and_holds():
    arm,bus=host(Q);clock=Clock(arm,bus)
    arm.set_mode('cartesian');clock.sleep(.7)
    pose=arm.kin.fk(bus.q)
    goal=pose.position+[.002,0.,0.]
    arm.set_cartesian_target(goal,pose.rpy)
    assert isinstance(arm._cartesian_trajectory,RobotunePath)
    clock.sleep(2.)
    assert not arm.state_dict()['motion_active']
    np.testing.assert_allclose(arm.kin.fk(bus.q).position,goal,atol=2.e-5)
    assert max(abs(x[1].dq) for x in bus.log)>0.
    np.testing.assert_allclose([x.kp for x in bus.log[-1]],arm._rt.params['kp'])
    arm.set_mode('guide');clock.sleep(.12)
    assert not np.any([c.kp for c in bus.log[-1]])
    arm.set_mode('cartesian');clock.sleep(.6)
    assert bus.log[-1][1].kp==pytest.approx(400.0)

def test_cpp_native_mit_terms_and_no_duplicate_friction():
    core=make_core();p=core.params()
    q=np.radians(Q);v=np.linspace(-.25,.25,7);a=np.linspace(-.3,.2,7)
    core.reset(q,False,False,False)
    fb=np.zeros((7,10));fb[:,0]=q;fb[:,4]=1;fb[:,9]=48
    out=core.step(fb,np.array([q,v,a]),0.,DT,True,False,EMPTY)
    expected=(p['gravity_ratio']*core.gravity(q)+p['inertia_ff_ratio']*core.dynamics(q,v,a)
              +p['friction_ff_ratio']*p['coulomb']*np.tanh(v/p['v_eps']))
    np.testing.assert_allclose(out[:,2],np.clip(expected,-p['tau_ff_max'],p['tau_ff_max']),atol=1.e-10)
    np.testing.assert_allclose(out[:,1],v)
    np.testing.assert_allclose(out[:,3],p['kp'])
    np.testing.assert_allclose(out[:,4],p['kd'])
    assert np.isclose(p['hi'][5],.785) and np.isclose(p['lo'][5],-.785)

def test_integral_is_reset_in_contact():
    core=make_core();q=np.radians(Q);core.reset(q,False,False,False)
    fb=np.zeros((7,10));fb[:,0]=q-.001;fb[:,4]=1;ref=np.stack([q,q*0,q*0])
    for i in range(100):core.step(fb,ref,i*DT,DT,False,False,EMPTY)
    assert np.min(core.state()[3])>0.
    core.step(fb,ref,1.,DT,False,True,EMPTY)
    assert np.max(abs(core.state()[3]))==0.

def test_gravity_model_and_calibrated_tip_match():
    core=make_core();cfg=profile();kin=ArmKinematics.from_config(config())
    for q in [Q,NEAR,EXT]:
        np.testing.assert_allclose(core.gravity(np.radians(q)),kin.gravity_torque(np.radians(q)),atol=2e-6)
        pose=core.fk(np.radians(q)+OBS,tool_frame(cfg))
        pos,rot=tip_pose(q,cfg)
        np.testing.assert_allclose(pos,pose[:3,3]*1000+[0,0,26],atol=1.e-8)
        np.testing.assert_allclose(rot,pose[:3,:3],atol=1.e-9)

def test_timing_and_tip_receipt():
    t=EffortTrace.__new__(EffortTrace);t.lock=threading.Lock()
    origin=100_000_000_000
    ticks=tuple(origin+i*100_000 for i in range(7))
    host=map_feedback_times(ticks,10_000_000,origin+2_000_000,10_000_400)
    assert host[0]==8_000_200 and host[-1]==8_600_200
    assert map_feedback_times(ticks,10_000_000,origin-1,10_000_500) is None
    t.pose_samples=deque([(host,np.zeros(7)),(tuple(s+10_000_000 for s in host),np.ones(7))])
    np.testing.assert_allclose(np.radians(t.pose_at(13_000_200)),.5-.01*np.arange(7))
    assert t.pose_at(25_000_000) is None
    z=np.array([0.,0.,1.])
    assert not tip_receipt(z,z,-z*2.7,axial=z)['tip_within']
    assert tip_receipt(z,z-z*2.7,-z*2.7,axial=z)['tip_within']

def test_brake_respects_same_branch_and_derivatives():
    core=make_core();q=np.radians(Q);q2=q.copy();q2[0]+=.9
    path=RobotunePath(core.joint(q,q2,.45,.5),q,.45,'MoveJ')
    path.elapsed=.54
    proposal=path.brake_suffix()
    assert proposal is not None
    old=path.duration
    assert path.install_brake(proposal) and path.duration<old
    assert (np.diff(path.samples[:,0,0])>=-1.e-8).all()
    assert np.all(path.peaks<=path.limits+1.e-7)
    assert np.all(path.samples[-1,1:]==0.)

def test_range_easing_keeps_goal_and_lowers_approach_velocity():
    c=make_core();q=np.radians(Q);q2=q.copy();q2[0]+=.15
    nodes=c.joint(q,q2,.4,.6)
    y=np.linspace(46.,6.,len(nodes))
    path=RobotunePath(nodes,q,.4,'MoveL',distances=y)
    assert path.range_easing and path.duration>len(nodes)*DT
    np.testing.assert_array_equal(path.goal,q2)
    assert np.all(path.peaks<=path.limits+1.e-7)
    v=path.samples[:,1,0]
    assert np.max(v[:len(v)//2])>np.max(v[math.ceil(.75*len(v)):])
