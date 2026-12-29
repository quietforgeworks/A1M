import os
from pathlib import Path
import time
import numpy as np
import pytest
from r1_control.auto_pick_native import legacy, preflight
from r1_control.config import load_config
from r1_control.controller import ArmController
from r1_control.legacy_local_transport import InProcessArm, CameraBridge

pytestmark=pytest.mark.skipif(os.getenv("R1_SIM_ONLY")!="1",reason="fixture only")
ROOT=Path(__file__).resolve().parents[1]

def test_limit_profiles_match_legacy():
    hw,*_=legacy()
    cfg=load_config(ROOT/"config/profile.yaml").get_arm("arm3")
    a=ArmController(cfg,mock=True).state_dict()
    np.testing.assert_allclose(a["limits"]["lower_deg"],hw.LOW,atol=.015)
    np.testing.assert_allclose(a["limits"]["upper_deg"],hw.HIGH,atol=.015)
    assert a["stream_ab"]=="B3" and a["buffered_rate_hz"]==100
    assert a["stream_cap"]==1.5 and a["velocity_limits"]==(1.5,1.5)

def test_native_phase_writer_lease_real_controller_mock_bus():
    hw,*_=legacy()
    import motion
    cfg=load_config(ROOT/"config/profile.yaml").get_arm("arm3")
    arm=ArmController(cfg.model_copy(update={"home_q_rad": list(np.radians([35,65,22,37,2,-2,9]))}),mock=True)
    i=InProcessArm(arm)
    try:
        s=arm.connect()
        with pytest.raises(RuntimeError):i.mode("joint")
        with i.lease():
            with pytest.raises(RuntimeError):
                with i.lease():pass
            i.mode("joint")
            time.sleep(.15)
            s=i.state()
            q=np.array([j["q_cmd_deg"] for j in s["joints"]])
            goal=q+[1,0,0,0,0,0,0]
            pts=motion.timing_points(lambda k:q+(goal-q)*k,"approach","battery",2,100,s["stream_cap"])
            r=i.start("offline-one","approach",pts)
            assert r["status"]=="running"
            with pytest.raises(RuntimeError):i.start("another","approach",pts)
            assert i.status("offline-one",cancel=True)["status"]!="running"
            assert i.cycles()["version"]==1
            # A second distinct tag must complete through the controller's
            # actual phase sampler and lease renewal, not a fake ACK.
            s=i.state()
            q=np.array([j["q_cmd_deg"] for j in s["joints"]])
            goal=q+[1.,0,0,0,0,0,0]
            pts=motion.timing_points(lambda k:q+(goal-q)*k,"approach","battery",2,100,s["stream_cap"])
            r=i.start("offline-complete","approach",pts)
            end=time.monotonic()+6
            while r["status"]=="running" and time.monotonic()<end:
                time.sleep(.04)
                r=i.status("offline-complete")
            assert r["status"]=="complete",r
            assert abs(i.state()["joints"][0]["q_deg"]-goal[0])<.15
        i.seal()
        with pytest.raises(RuntimeError):
            with i.lease():pass
    finally:
        arm.disconnect(graceful=False)

def test_camera_bridge_only_whitelisted_read_paths(tmp_path):
    class Scene:
        def acquire(self):return tmp_path/"eye"
    class Wrist:
        def get_frame(self,timeout_s):
            assert 0<timeout_s<=3.2
            return b"JPEG-fake"
    bridge=CameraBridge(Scene(),Wrist())
    assert bridge.request("/api/cameras/scene/rgbd/local-session")["eye"].endswith("/eye")
    assert bridge.request("/api/cameras/arm3/snapshot",image=True)==b"JPEG-fake"
    with pytest.raises(ValueError):bridge.request("/api/estop")
    assert preflight()["device_opened"] is False

@pytest.mark.parametrize("kind",["battery","roll"])
@pytest.mark.parametrize("fixture",["confirmed","receipt_missing","empty_grip"])
def test_original_workflow_grasp_through_return_boundaries(monkeypatch,kind,fixture):
    from types import SimpleNamespace as S
    _,_,_,Job=legacy()
    import workflow as wf

    q0=np.array([0.,0,0,0,0,0,0])
    phase=[]
    jaw_calls=[]
    pose=np.array([10.,20.,42.])
    empty=.43 if kind=="battery" else .91
    goal=.1415 if kind=="battery" else .198
    task=S(kind=kind, opened=empty, goal=goal, park=q0, hover=q0,hold=q0,
           obj={},box={"center":[10.,20.],"angle":0.},env={},loaded_gap=28,grip=pose,put=np.array([10.,20.,210.]))
    def point(z):
        return np.array([z,0,0,0,0,0,0])
    task.pose=lambda q:(np.array([10.,20.,42.+q[0]]),np.eye(3))
    task.approach=task.descend=task.retreat=lambda u:q0
    task.lift=lambda u:point(136*u)
    task.carry=lambda u:point(136)
    observation=S(image=None,depth=None)
    class Motion:
        load=None
        contact=False
        def __init__(self):
            self.q=q0
            self.g={}
            self.log=S(note=lambda *a,**k:None)
        def poll(self):pass
        def state(self,**kw):
            return {"joints":[{"q_rad":float(np.radians(q)),"q_cmd_deg":q} for q in self.q],
                    "gripper":dict(self.g)}
        def stable(self,**kw):
            fn=kw.get("check_grip")
            if fn:fn(self.g)
            return self.state()
        def segment(self,name,path,**kw):
            self.q=path(1.)
            if kw.get("check"):kw["check"](self.g)
            return self.state()
        def jaw(self,opening,force,*,purpose,**kw):
            jaw_calls.append(purpose)
            held=purpose=="close" and fixture!="empty_grip"
            self.g=dict(active=True, mode=1, fault=None, error_code=0, force_scale=force,
                goal_opening=opening, opening=(.155 if kind=="battery" else .30) if held else opening,
                tau_nm=-.3 if held else 0., grasping=held, torque_limited=held)
            return self.state()
    plant=Motion()
    flow=Job(plant,lambda code,*a:phase.append(code),park=q0)
    flow.task=task
    flow.before=observation
    monkeypatch.setattr(flow,"check_hover",lambda:None)
    monkeypatch.setattr(flow,"fresh",lambda **kw: observation)
    monkeypatch.setattr(flow,"stable_photos",lambda *a,**kw:[(plant.state(),observation,None,{"uv":(300,90),"stage":"aligned_open"})]*3)
    monkeypatch.setattr(flow,"confirm_load",lambda:[(plant.state(),observation,None,None)]*3)
    monkeypatch.setattr(flow,"check_deposit",lambda:fixture=="confirmed")
    monkeypatch.setattr(wf,"pointcloud",lambda *a:None)
    monkeypatch.setattr(wf,"filtered_cloud",lambda *a,**kw:None)
    monkeypatch.setattr(wf,"verify_segment",lambda *a,**kw:None)
    monkeypatch.setattr(wf,"verify_position",lambda task,state,release=False:task.pose(wf.qdeg(state))[0])
    monkeypatch.setattr(wf,"rim_matches",lambda *a:None)
    monkeypatch.setattr(wf,"source_clear",lambda *a:1.)
    monkeypatch.setattr(wf,"yawbox",lambda *a:None)
    if fixture=="empty_grip":
        with pytest.raises(wf.FeedbackError):flow.grasp()
        assert phase[-1]=="close" and "release" not in phase and "return" not in phase
    else:
        assert flow.grasp() is (fixture=="confirmed")
        assert phase==["prepare","approach","lower","close","test_lift","lift","transfer","confirm","release","return"]
        assert jaw_calls==["prepare","close","release"] and flow.position=="park"

def test_true_cartesian_dispatch_on_original_controller_mock_bus():
    from r1_control.cartesian_pacing import goal_samples, arrived
    cfg=load_config(ROOT/"config/profile.yaml").get_arm("arm3")
    q0=np.array([35,65,22,37,2,-2,9.])
    arm=ArmController(cfg.model_copy(update={"home_q_rad": list(np.radians(q0))}),mock=True)
    io=InProcessArm(arm)
    try:
        arm.connect()
        with io.lease():
            io.mode("cartesian")
            time.sleep(.25)
            s=io.state()
            q=np.degrees([j["q_rad"] for j in s["joints"]])
            end=q+[2.4,0,0,0,0,0,0]
            _,goals=goal_samples(arm.kin,lambda t:q+t*(end-q),floor_m=cfg.workspace_min_z_m)
            assert len(goals)>=2
            for expect,fk in goals:
                stamps=[j["stamp_ns"] for j in io.state()["joints"]]
                assert io.cartesian(fk)["mode"]=="cartesian"
                arrived(arm.kin,io.state,expect,since=stamps)
            assert arm._buffer_phase is None
            assert max(np.abs(np.asarray(io.state()["tcp"]["xyz_m"])-goals[-1][1].position))<.0015
    finally:
        arm.disconnect(graceful=False)

def test_repeated_stamps_do_not_advance_cartesian_stage(monkeypatch):
    import r1_control.cartesian_pacing as pacing
    mock_clock=[0.0]
    monkeypatch.setattr(pacing.time,"monotonic",lambda:mock_clock[0])
    monkeypatch.setattr(pacing.time,"sleep",lambda dt:mock_clock.__setitem__(0,mock_clock[0]+dt))
    monkeypatch.setattr(pacing,"pose_match",lambda *a:True)
    state={"mode":"cartesian","fault":None,"stale_channels":[],
           "joints":[dict(q_rad=0.,dq_rad_s=0.,stamp_ns=50) for i in range(7)]}
    with pytest.raises(TimeoutError):
        pacing.arrived(None,lambda:state,[0]*7,since=[49]*7,timeout=.15)

def test_cartesian_motion_segment_consumes_native_feedback():
    from types import SimpleNamespace as S
    from threading import Event
    _,Motion,_,_=legacy()
    cfg=load_config(ROOT/"config/profile.yaml").get_arm("arm3")
    q0=np.array([35,65,22,37,2,-2,9.])
    from dataclasses import replace
    from r1_control.bus import MockBus
    class FieldVoltageMock(MockBus):
        def snapshot(self):
            b=super().snapshot()
            return replace(b,arm=tuple(replace(m,voltage=48.) for m in b.arm))
    arm=ArmController(cfg,mock=True,bus_factory=lambda c:FieldVoltageMock(c,initial_q=np.radians(q0)))
    io=InProcessArm(arm)
    events=[]
    cam=S(epoch=1,ensure=lambda e:None,pair_now=lambda:S(image=np.zeros((480,640,3),np.uint8)))
    log=S(note=lambda e,**k: events.append(e),snap=lambda *a:None)
    try:
        arm.connect()
        with io.lease():
            io.mode("cartesian")
            time.sleep(.52)
            s=io.state()
            q=np.degrees([j["q_rad"] for j in s["joints"]])
            m=Motion(io,cam,Event(),2.,log,lambda *a:None,lambda s:None,"battery")
            end=q+[1.4,0,0,0,0,0,0]
            last=m.segment("approach",lambda t:q+t*(end-q))
            assert last["mode"]=="cartesian" and events.count("cartesian_dispatch")==1
            assert events.count("cartesian_dispatch")==events.count("cartesian_feedback_arrived")
            assert arm._buffer_phase is None
    finally:
        arm.disconnect(graceful=False)

def test_single_goal_cannot_skip_a_required_detour_even_with_same_endpoint():
    from r1_control.cartesian_pacing import CheckedPath
    from r1_control.kinematics import ArmKinematics
    cfg=load_config(ROOT/"config/profile.yaml").get_arm("arm3")
    kin=ArmKinematics.from_config(cfg)
    q=np.array([35.,65.,22.,37.,2.,-2.,9.])
    def detour(t):return q+[0.,6*np.sin(np.pi*t),0.,0.,0.,0.,0.]
    checked=CheckedPath(kin,detour)
    with pytest.raises(ValueError,match="跳过"):
        checked.predict_single_goal(q,rate=100,peak=1.,floor_m=-.05,timeout=4.,poll=lambda:None)

@pytest.mark.parametrize("maximum, expected",[(1.0,1),(.60,2),(.40,3),(.20,None)])
def test_sparse_policy_prefers_direct_and_never_exceeds_three(maximum,expected):
    from r1_control.cartesian_pacing import sparse_plan,CannotRoute
    q=np.zeros(7)
    def path(u):return q+[u,0,0,0,0,0,0]
    def forecast(a,b):return b,np.array([a,b])
    def check(track):
        if np.max(abs(track[-1]-track[0]))>maximum:raise CannotRoute("not clear")
    if expected is None:
        with pytest.raises(CannotRoute):sparse_plan(q,path,forecast,check)
    else:
        result=sparse_plan(q,path,forecast,check)
        assert len(result)==expected
        assert np.array_equal(result[-1][0],path(1.))
