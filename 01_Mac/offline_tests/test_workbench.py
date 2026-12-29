import time,os,io
from types import SimpleNamespace as S
from pathlib import Path
import cv2 as cv
import pytest
import numpy as np
from r1_control import arrival,cartesian_pacing as cp
from r1_control.auto_pick_native import execute_cycle,legacy
from r1_control.ai_supervisor import AISession
from r1_control.operator_native import Operator
from r1_control.config import load_config
from r1_control.controller import ArmController
from r1_control.kinematics import ArmKinematics

pytestmark=pytest.mark.skipif(os.getenv("R1_SIM_ONLY")!="1",reason="offline")
hw,Motion,Journal,Flow=legacy()
from workflow import VisionLoss,Returned
from wrist import pixel,roll_center

@pytest.fixture
def cfg():
    return load_config("config/profile.yaml").get_arm("arm3").model_copy(update={
        "home_q_rad":list(np.radians([35,65,22,37,2,-2,9]))})

def test_limits_shared_atomic():
    arrival.save(arrival.Tolerance(.7,.8))
    assert arrival.load().accepts(.7,.8)
    assert not arrival.load().accepts(.701,0)
    assert not arrival.load().accepts(0,.801)
    arrival.FILE.write_text("{}")
    with pytest.raises(ValueError):arrival.load()

@pytest.mark.parametrize("bad",[0,-1,float("inf"),float("nan"),True])
def test_bad_limit(bad):
    with pytest.raises(ValueError):arrival.Tolerance(bad,1.)

def test_feedback_error_blocks_next_leg(cfg,monkeypatch):
    kin=ArmKinematics.from_config(cfg)
    q=np.array(cfg.home_q_rad)
    target=np.degrees(q)
    clock=[0.]
    monkeypatch.setattr(cp.time,"monotonic",lambda:clock[0])
    monkeypatch.setattr(cp.time,"sleep",lambda dt:clock.__setitem__(0,clock[0]+dt))
    def read():
        return dict(mode='cartesian',fault=None,stale_channels=[],
            joints=[dict(q_rad=v,dq_rad_s=0.,stamp_ns=int(clock[0]*1000)+1)
                    for v in q+np.radians([.1,0,0,0,0,0,0])])
    for limits in [arrival.Tolerance(.001,2),arrival.Tolerance(2,.001)]:
        arrival.save(limits)
        with pytest.raises(TimeoutError,match="末次误差"):
            cp.arrived(kin,read,target,since=[0]*7,timeout=.18)
    arrival.save(arrival.Tolerance())
    assert cp.arrived(kin,read,target,since=[0]*7,timeout=.18)
    assert not cp.pose_match(kin,target+2,target,arrival.Tolerance(99,99))

def test_manual_console_rpy_hold_soft_stop(cfg,monkeypatch):
    import r1_control.operator_native as op
    arm=ArmController(cfg,mock=True)
    records=[]
    monkeypatch.setattr(op,"say",records.append)
    monkeypatch.setattr(op.sys,"stdin",io.StringIO("enable\nmove 0 0 0 0 0 2\nhold\ngrip 50\nstop\n"))
    assert op.loop(arm)==0
    outcomes=[x.get("outcome") for x in records]
    assert "TCP_REACHED_BY_FEEDBACK" in outcomes and "HOLD_REQUESTED" in outcomes
    assert "OPENING_REACHED_BY_FEEDBACK" in outcomes and "SOFT_STOP_REQUESTED" in outcomes
    assert records[-1]["disconnected"]

def test_lease_conflict(monkeypatch,tmp_path):
    lock=tmp_path/"control"
    lock.touch()
    monkeypatch.setattr(hw,"LOCK",lock)
    a,b=hw.LeaseLock(),hw.LeaseLock()
    a.acquire()
    try:
        with pytest.raises(RuntimeError):b.acquire()
    finally:a.close()
    b.acquire();b.close()

def test_ai_failed_observation_invalidates_prior_token():
    image=b"\xff\xd8\xffx\xff\xd9"
    frames=[dict(scene=image,wrist=image),{}]
    state=dict(mode="cartesian",connected=True,fault=None)
    ai=AISession(Operator(S(state_dict=lambda:state)),lambda:frames.pop(0))
    old=ai.observe()["observation_token"]
    with pytest.raises(RuntimeError):ai.observe()
    with pytest.raises(RuntimeError,match="旧令牌"):ai.request("move",dict(observation_token=old))

def test_ai_after_move_camera_loss_no_replay():
    calls=[]
    op=Operator(S(state_dict=lambda:dict(mode="cartesian",connected=True,fault=None)))
    def move(*a,**kw):
        calls.append(1)
        return {"outcome":"TCP_REACHED_BY_FEEDBACK"}
    op.move=move
    ai=AISession(op,lambda:{})
    ai.token="once";ai.sampled=time.monotonic()
    msg={"observation_token":"once","dxyz_mm":[1,0,0]}
    assert ai.request("move",msg)["receipt"]["outcome"]=="TCP_REACHED_BY_FEEDBACK"
    with pytest.raises(RuntimeError):ai.request("move",msg)
    assert calls==[1]

@pytest.mark.parametrize("err,contact,allowed",[(VisionLoss,False,True),(VisionLoss,True,False),
                                               (hw.FeedbackError,False,False),(hw.StopRequest,False,False)])
def test_retry_only_parked_visual_failure(err,contact,allowed):
    attempts=[]
    def prepare():
        attempts.append(1)
        if len(attempts)==1:raise err("fixture")
    flow=S(position="park",contact=contact,prepare=prepare,grasp=lambda:True)
    if allowed:assert execute_cycle(flow,lambda e:True)
    else:
        with pytest.raises(err):execute_cycle(flow,lambda e:True)
    assert len(attempts)==1+allowed

@pytest.mark.parametrize("shift",[0.,3.,10.,None])
def test_roll_ellipse_with_fitted_camera(shift):
    q=np.array([22.2433,118.0974,26.3243,107.5506,-30.9782,13.9041,-88.0117])
    o=dict(center=np.array([-167.87,-324.29]),z=133.22,size=(32.34,51.37),angle=-11.8)
    im=np.full((360,640,3),220,'u1')
    t=np.deg2rad(o['angle'])
    if shift is not None:
        R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        ring=np.array([pixel(q,np.r_[o['center']+[shift,0]+R@[25.685*np.cos(x),16.17*np.sin(x)],o['z']])
                       for x in np.linspace(0,6.283,120)])
        cv.fillConvexPoly(im,np.rint(ring).astype('i'),(20,20,20))
    if shift is None or shift>5:
        with pytest.raises(RuntimeError):roll_center(im,q,o)
    else:
        np.testing.assert_allclose(roll_center(im,q,o)['world'],o['center']+[shift,0],atol=1.)

def test_pacing_replans_before_dispatch():
    q=np.zeros(7)
    def forecast(x,y,v):
        if v>.4:raise cp.CannotRoute("speed")
        return y,np.linspace(x,y,100)
    legs,speed=cp.paced_plan(q,lambda t:q+t,forecast,lambda _:None,
                rate=100,peak=1.,thresholds=np.full(7,.4),feed=2.,poll=lambda:None)
    assert len(legs)==1 and speed<.4

def test_manual_go_and_return_measured_enable_pose(cfg):
    arm=ArmController(cfg,mock=True)
    op=Operator(arm)
    try:
        arm.connect()
        op.activate()
        op.move([4,0,0])
        op.move([2,0,0],[0,1,0])
        assert len(op.trail)==2
        for _ in range(4):
            result=op.home_step()
            if result["at_park"]:break
        assert result["at_park"] and not op.trail
        assert cp.pose_match(op.planner,np.degrees([j["q_rad"] for j in arm.state_dict()["joints"]]),np.degrees(op.park))
    finally:arm.disconnect(graceful=False)

def test_ai_return_step_requires_fresh_view_and_stays_revoked(cfg):
    arm=ArmController(cfg,mock=True)
    op=Operator(arm)
    frame=cv.imencode(".jpg",np.full((48,64,3),50,'u1'))[1].tobytes()
    ai=AISession(op,lambda:dict(scene=frame,wrist=frame))
    try:
        arm.connect();op.activate()
        obs=ai.observe()
        moved=ai.request("move",dict(observation_token=obs["observation_token"],dxyz_mm=[4,0,0]))
        msg=dict(observation_token=moved["observation_token"])
        result=ai.request("home_step",msg)
        assert result["receipt"]["at_park"]
        with pytest.raises(RuntimeError):ai.request("home_step",msg)
        ai.revoke()
        with pytest.raises(RuntimeError):ai.request("home_step",dict(observation_token=result["observation_token"]))
    finally:arm.disconnect(graceful=False)

@pytest.mark.parametrize("blocked",[None,"return","back_out","return_empty","transfer"])
def test_preflight_rejects_one_way_without_motor_io(cfg,monkeypatch,blocked):
    import r1_control.legacy_cart_motion as lm
    q=np.degrees(cfg.home_q_rad)
    task=S(kind="battery",park=q,opened=.48,obj={"kind":"battery","center":np.array([900.,900.]),"size":[14.5,14.5],"z":50.5},offset=np.zeros(2),box={"center":np.array([1,2]),"angle":0.},
           env={},loaded_gap=15,grip=np.zeros(3),pose=lambda _: (np.array([0,0,200]),None))
    def phase(a,b):return lambda u:q+np.array([0,0,0,a+(b-a)*u,0,0,0])
    task.approach=phase(0,1)
    task.descend=phase(1,1.8)
    task.lift=phase(1.8,1)
    # Synthetic height must rise along the fixture lift, unlike the old constant pose.
    task.pose=lambda v:(np.array([0,0,200+170*(1.8-(v[3]-q[3]))]),None)
    task.carry=phase(1,2)
    task.retreat=phase(2,0)
    m=Motion.__new__(Motion)
    m.kin=ArmKinematics.from_config(cfg)
    m.arm=S(config=cfg)
    m.kind="battery";m.feed=2.;m.hints={}
    m.state=lambda **kw:dict(buffered_rate_hz=100,stream_cap=1.)
    m.poll=lambda:None
    m.log=S(note=lambda *a,**k:None)
    stages=[]
    def verify(fn,gap,env,label,**kwargs):
        stages.append(label)
        if label==blocked:raise RuntimeError("fixture obstacle")
    monkeypatch.setattr(lm,"verify_segment",verify)
    # This fixture uses synthetic tool heights to test the route's collision
    # checks, and has no physical pickup geometry.
    monkeypatch.setattr(lm,"battery_pick_ready",lambda *args:True)
    if blocked:
        with pytest.raises(cp.CannotRoute):m.preview(task,q,np.empty((0,3)))
        assert blocked in stages
    else:
        assert cp.pose_match(m.kin,m.preview(task,q,np.empty((0,3))),q)
        assert {"return_empty","back_out","test_lift","transfer","return"}<=set(stages)

def test_cancel_during_alternative_search():
    q=np.zeros(7)
    calls=[]
    def poll():
        calls.append(1)
        if len(calls)==3:raise hw.StopRequest("cancel")
    def reject(*a):raise cp.CannotRoute("unreachable")
    with pytest.raises(hw.StopRequest):
        cp.paced_plan(q,lambda t:q+t,reject,lambda _:None,rate=100,peak=1.,
                      thresholds=np.full(7,.4),feed=2.,poll=poll,free=True)
    assert len(calls)==3

def test_repeated_frames_and_new_occupancy():
    from perception import Detection,merge
    obj=dict(center=np.array([100.,0.]),z=50.5,angle=0.)
    box=dict(center=np.array([-100.,0.]),angle=0.)
    ok=Detection(obj,None,box,"empty",{}, {})
    gap=Detection(None,None,box,"empty",{}, {})
    occupied=Detection(obj,None,box,"occupied",{}, {})
    history=[(0.,ok),(.2,ok),(.4,gap),(.6,ok),(.8,ok)]
    assert merge(history,"battery")
    assert merge(history+[(1.,occupied)],"battery")
    assert not merge([(0.,ok)]*6,"battery")

def test_cycle_rate_uses_timestamps_not_poll_count():
    rows=[(n,10+n*.0125) for n in range(100)]
    ring=S(counter=100,read=lambda *_:dict(rows=rows))
    assert cp.observed_rate(S(_cycle_log=ring),100)==80
    assert cp.observed_rate(S(),100)==100
    assert len(rows)==100

def test_fast_tcp_same_as_native_fk(cfg):
    kin=ArmKinematics.from_config(cfg)
    for f in Path("验证记录/本轮/路径").glob("*.npy"):
        for q in np.load(f,allow_pickle=False)[::20]:
            fk=kin.fk(q)
            p,r=cp.tcp_only(kin,q)
            np.testing.assert_allclose(p,fk.position,atol=1.e-12)
            np.testing.assert_allclose(r,fk.rotation,atol=1.e-12)

def test_standby_ctrl_d_recoverable(monkeypatch):
    from r1_control.operator_native import standby
    seq=iter([EOFError(),"STATUS","STOP"])
    def command(_):
        val=next(seq)
        if isinstance(val,Exception):raise val
        return val
    monkeypatch.setattr("builtins.input",command)
    monkeypatch.setattr("sys.stdin",S(isatty=lambda:True))
    events=[]
    standby(Operator(S(is_connected=True,state_dict=lambda:dict(mode="cartesian"))),events.append)
    assert len(events)==1 and events[0]["mode"]=="cartesian"

def test_singular_waypoint_rejected_before_write():
    q=np.zeros(7)
    def reject(*_):raise cp.BranchMismatch(np.ones(7)*5.)
    with pytest.raises(cp.CannotRoute):
        cp.paced_plan(q,lambda u:q+u,reject,lambda _:pytest.fail("no valid prediction"),
            rate=100,peak=1.,thresholds=np.full(7,.4),feed=2.,poll=lambda:None,free=True)

def test_one_cartesian_target_many_internal_cycles(monkeypatch):
    from test_adapter import test_cartesian_motion_segment_consumes_native_feedback as exercise
    from r1_control.legacy_local_transport import InProcessArm
    from r1_control.bus import MockBus
    from collections import Counter
    counts=Counter()
    def wrap(cls,name):
        original=getattr(cls,name)
        def counted(self,*args,**kw):
            counts[name]+=1
            if name=="set_cartesian_target":
                assert np.shape(args[0])==np.shape(args[1])==(3,)
            return original(self,*args,**kw)
        monkeypatch.setattr(cls,name,counted)
    for cls,method in ((ArmController,"set_cartesian_target"),(ArmController,"start_buffered_phase"),
                       (ArmController,"set_speed_scale"),(InProcessArm,"state"),(MockBus,"step")):
        wrap(cls,method)
    exercise()
    print("whole fixture incl. connect, hold and disconnect",dict(counts))
    assert counts["set_cartesian_target"]==1
    assert counts["start_buffered_phase"]==0
    assert counts["step"]>counts["state"]>3
