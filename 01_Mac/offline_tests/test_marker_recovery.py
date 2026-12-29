from types import SimpleNamespace

import numpy as np
import pytest

from r1_control.marker_live import LiveMarker, PickupView, VisualRetry
from r1_control.marker_task import Step
from r1_control.operator_native import ArrivalTimeout


def step(stage="wrist"):
    return Step("观察位",stage,"wrist_pose_confirmed",(0.,0.,190.),tuple(map(tuple,np.eye(3))))


def test_teaching_timeout_resumes_measured_hold_without_replay():
    writes = []
    notices = []
    op = SimpleNamespace(retry_manual=True)
    def move(*_, **kwargs):
        writes.append(kwargs)
        raise ArrivalTimeout("未确认有效位移。位置误差 11.03 mm，姿态误差 2.40°")
    op.move = move
    op.resume_manual = lambda: notices.append("settled hold")
    op.last_move = dict(error=dict(position_mm=11.03,rotation_deg=2.40))
    cycle = LiveMarker.__new__(LiveMarker)
    cycle.op, cycle.writes, cycle.poll = op, 0, lambda: None
    cycle.log = SimpleNamespace(note=lambda *args,**kwargs:notices.append(args[0]))
    cycle.report = lambda *args:notices.append(args[1])
    target = SimpleNamespace(position=np.ones(3),rpy=np.zeros(3))
    assert cycle.dispatch_target(step(),target,True) is None
    assert len(writes)==cycle.writes==1
    assert "retry_absolute" not in writes[0]
    assert notices == ["settled hold","marker_reobserve_at_actual_pose","从本次停稳位置重新复核"]
    op.retry_manual = False
    with pytest.raises(ArrivalTimeout):
        cycle.dispatch_target(step(),target,True)


def test_local_review_uses_fresh_frames_before_moving(monkeypatch):
    import sys
    fake_wrist = SimpleNamespace(grip=lambda _:np.array([0.,0.,190.]))
    monkeypatch.setitem(sys.modules,"wrist",fake_wrist)
    seq = iter(range(6))
    seen, moves = [], []
    cycle = LiveMarker.__new__(LiveMarker)
    cycle.frames = lambda:(next(seq),None,{})
    cycle.angles = lambda _:np.zeros(7)
    cycle.state = lambda: {}
    cycle.report = lambda *_:None
    cycle.loaded = False
    cycle.move = lambda move,**_:moves.append(move)
    def observe(index,*_):
        seen.append(index)
        if index<5:
            raise VisualRetry("第一次未看见")
        return index
    assert cycle.local_review(step(),observe,"重看") == 5
    assert seen == list(range(6))
    assert len(moves) == 1 and moves[0].grip_mm == (3.,0.,190.)


def test_upright_payload_anchors_to_measured_closure_not_nominal_height():
    from r1_control.marker_live import upright_payload_points
    # The teaching log had a lower modeled grip height than the nominal target.
    grip = np.array([-80.61, -343.38, 82.01])
    local_to_table = np.array([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]])
    low, high = upright_payload_points(grip,local_to_table,140.)
    np.testing.assert_allclose(grip+local_to_table@low,[-80.61,-343.38,0.])
    np.testing.assert_allclose(grip+local_to_table@high,[-80.61,-343.38,140.])


@pytest.mark.parametrize("requested,measured", [(100.,89.24),(80.,72.)])
def test_lift_executes_only_one_preverified_goal(monkeypatch,requested,measured):
    import sys
    monkeypatch.setitem(sys.modules,"wrist",SimpleNamespace(grip=lambda position:position))
    start=np.array([-77.55,-335.45,89.57])
    runner=LiveMarker.__new__(LiveMarker)
    runner.state=lambda:None
    runner.choose_lift_goal=lambda *_:(start,start+[0,0,requested])
    runner.frames=lambda:(None,None,{"gripper":{"opening":.2192}})
    runner.angles=lambda _:start+[0,0,measured]
    runner.verify_holding=lambda state,_:state
    runner.report=lambda *_:None
    logs=[]
    runner.log=SimpleNamespace(note=lambda event,**data:logs.append((event,data)))
    goals=[]
    runner.move=lambda step,lift_goal:goals.append(lift_goal.copy())
    runner.lift(step("retrieve"))
    assert len(goals)==1
    np.testing.assert_allclose(goals[0],start+[0,0,requested])
    assert logs[-1][0]=="marker_lift_verified"
    assert logs[-1][1]["rise_mm"]==pytest.approx(measured)


def test_recorded_vertical_lift_clears_payload_floor():
    from pathlib import Path
    from r1_control.auto_pick_native import legacy
    legacy()
    from geometry import _ik
    from wrist import grip,tool
    from r1_control.kinematics import ArmKinematics
    from r1_control.config import load_config
    from r1_control.cartesian_pacing import predict_native_leg
    from r1_control.marker_live import upright_payload_points
    root=Path(__file__).resolve().parents[1]
    kin=ArmKinematics.from_config(load_config(root/"config/profile.yaml").get_arm("arm3"))
    for q in map(np.array,([26.,92.21,13.45,44.37,7.44,10.73,.85],
                           [8.54,91.02,-3.37,43.1,6.27,11.05,1.61])):
        center=grip(q)
        rotation=tool(q)[:3,:3]
        reference=_ik(center+[0.,0.,100.],rotation,q)
        _,trace=predict_native_leg(kin,q,reference,rate=100,peak=.05175,
                                    floor_m=-.05,timeout=45,poll=lambda:None)
        runner=LiveMarker.__new__(LiveMarker)
        runner.tip_local,runner.rear_local=upright_payload_points(center,rotation,140.)
        runner.radius=6.
        runner.env={}
        runner.check_payload(trace,tool,grip)
        np.testing.assert_allclose(grip(trace[-1])[2]-center[2],100,atol=2)


def test_hover_correction_stops_chasing_a_growing_error(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules,"wrist",SimpleNamespace(grip=lambda position:position))
    runner=LiveMarker.__new__(LiveMarker)
    runner.station=dict(pickup_xy_tolerance_mm=7,pickup_corrections=3)
    runner.pickup_fraction=1.
    runner.state=lambda: np.array([0.,0.,200.])
    runner.angles=lambda state:state
    runner.loaded=False
    runner.log=SimpleNamespace(note=lambda *args,**kwargs:None)
    runner.report=lambda *_:None
    movements=[]
    runner.move=lambda movement,**_:movements.append(movement)
    hover=Step("抓笔观察位","wrist","wrist_pose_confirmed",(0.,0.,200.),tuple(map(tuple,np.eye(3))))
    observed=iter([PickupView(np.array([10.,0.,150.]),np.zeros(2),False),
                   PickupView(np.array([11.,0.,150.]),np.zeros(2),False)])
    runner.reacquire=lambda *args,**kwargs:next(observed)
    runner.align_pickup(hover,np.zeros(3))
    assert len(movements)==1
    assert movements[0].grip_mm==(6.,0.,200.)


def test_pickup_descent_miss_reanchors_and_never_replays_initial_pose(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "wrist", SimpleNamespace(
        grip=lambda q:q, tool=lambda q:np.eye(4)))
    runner=LiveMarker.__new__(LiveMarker)
    runner.station=dict(pickup_corrections=3,pickup_xy_tolerance_mm=7,open_fraction=.42)
    runner.marker_visibility=lambda _:None
    runner.angles=lambda state:state["angles"]
    runner.report=lambda *_:None
    runner.log=SimpleNamespace(note=lambda *args,**kwargs:None)
    original=Step("下探", "retrieve", "arrived", (0.,0.,110.), tuple(map(tuple,np.eye(3))))
    calls=[]
    outcomes=iter([False, True, True])

    def move(target,**kwargs):
        calls.append((target,kwargs))
        return next(outcomes)

    runner.move=move
    def view(x,z):
        return PickupView(dict(angles=np.array([x,0.,z]),tcp={"xyz_m":[0.,0.,z/1000.]},
                               gripper=dict(opening=.68,active=True,mode=1)),np.zeros(2),False)
    observations=iter([view(15.14,118.),view(4.,112.)])
    runner.reacquire=lambda *_args,**_kwargs:next(observations)
    runner.pickup_from_actual_pose(original,np.array([0.,0.,140.]),np.zeros(2))
    assert calls[0] == (original,dict(keep_wrist=True,correction_move=False,reobserve_miss=True))
    assert calls[1][0].grip_mm == pytest.approx((11.14,0.,110.))
    assert len(calls)==2  # A fresh visual observation confirmed the second hold.
    assert calls[1][1]["correction_move"]


def test_r526_descent_timeout_reopens_only_a_confirmed_hold():
    runner=LiveMarker.__new__(LiveMarker)
    events=[]
    def move(*_,**__):
        raise ArrivalTimeout("位置误差 15.14 mm，姿态误差 3.57°")
    runner.op=SimpleNamespace(move=move,retry_manual=True,last_move={"error":{}},
                              resume_manual=lambda:events.append("hold"))
    runner.log=SimpleNamespace(note=lambda event,**_:events.append(event))
    runner.report=lambda *args:None
    runner.writes=0
    runner.poll=lambda:None
    goal=SimpleNamespace(position=np.zeros(3),rpy=np.zeros(3))
    descent=Step("下探","retrieve","arrived",(0.,0.,110.),tuple(map(tuple,np.eye(3))))
    assert runner.dispatch_target(descent,goal,False,reobserve_miss=True) is None
    assert runner.writes==1
    assert events==["hold","marker_reobserve_at_actual_pose"]
    runner.op.retry_manual=False
    with pytest.raises(ArrivalTimeout):
        runner.dispatch_target(descent,goal,False,reobserve_miss=True)


def test_r529_lift_keeps_grip_with_stable_opening_and_torque():
    runner=LiveMarker.__new__(LiveMarker)
    runner.station=dict(close_fraction=.09,holding_min=.095,holding_max=.23)
    runner.op=SimpleNamespace(arm=SimpleNamespace(config=SimpleNamespace(
        gripper=SimpleNamespace(max_torque_nm=1.0))))
    recorded=dict(opening=.1025,tau_nm=-.332,goal_opening=.09,active=True,mode=1,
                  fault=None,force_scale=.25,grasping=False,torque_limited=False)
    first=dict(gripper=dict(recorded,stamp_ns=100))
    samples=iter(range(101,104))
    runner.state=lambda:dict(gripper=dict(recorded,stamp_ns=next(samples)))
    notices=[]
    runner.log=SimpleNamespace(note=lambda event,**data:notices.append((event,data)))
    after=runner.verify_holding(first,"夹持未确认")
    assert after["gripper"]["stamp_ns"]==103
    assert notices[0][0]=="marker_grip_reconfirmed"


@pytest.mark.parametrize("changes",[{"tau_nm":0.0},{"goal_opening":.42},{"opening":.09},{"active":False}])
def test_low_torque_release_or_empty_jaw_cannot_continue(monkeypatch, changes):
    import r1_control.marker_live as live
    runner=LiveMarker.__new__(LiveMarker)
    runner.station=dict(close_fraction=.09,holding_min=.095,holding_max=.23)
    runner.op=SimpleNamespace(arm=SimpleNamespace(config=SimpleNamespace(
        gripper=SimpleNamespace(max_torque_nm=1.0))))
    base=dict(opening=.1025,tau_nm=-.332,goal_opening=.09,active=True,mode=1,
              fault=None,force_scale=.25,grasping=False,torque_limited=False)
    runner.state=lambda:dict(gripper=dict(dict(base,stamp_ns=101),**changes))
    def check(read,predicate,wait_s):
        state,_=read()
        assert not predicate(state)
        raise ArrivalTimeout("无连续夹持证据")
    monkeypatch.setattr(live,"settling_receipt",check)
    with pytest.raises(VisualRetry,match="夹持未确认"):
        runner.verify_holding(dict(gripper=dict(base,stamp_ns=100)),"夹持未确认")


def test_early_descent_reobserve_requires_new_stopped_feedback():
    from r1_control.marker_live import DescentStillness
    detector=DescentStillness()
    def state(stamp, velocity=0., offset=0.):
        return dict(joints=[dict(stamp_ns=stamp,dq_rad_s=velocity,q_deg=float(n),
                                 q_cmd_deg=float(n)+offset) for n in range(7)])
    assert not detector.observe(state(1),0.)
    assert not detector.observe(state(1),1.)  # No new feedback.
    assert not detector.observe(state(2,velocity=.08),1.01)
    assert not detector.observe(state(3),1.02)
    assert not detector.observe(state(4,offset=.3),1.30)  # Command advancing.
    assert not detector.observe(state(5,offset=.3),1.80)
    assert detector.observe(state(6,offset=.3),1.92)


def test_gripper_cannot_lift_while_closed_jaw_is_still_moving():
    from r1_control.marker_live import GripClosure
    proof=GripClosure()
    for i,opening in enumerate((.22,.199,.178,.151,.126,.109,.106)):
        assert not proof.observe(dict(stamp_ns=i*100_000_000,opening=opening),True)
    for i in (7,8):
        assert not proof.observe(dict(stamp_ns=i*100_000_000,opening=.105),True)
    assert proof.observe(dict(stamp_ns=900_000_000,opening=.105),True)
    assert not proof.observe(dict(stamp_ns=1_000_000_000,opening=.105),False)
    assert not proof.observe(dict(stamp_ns=1_100_000_000,opening=.105),True)


def test_visual_gate_discards_frames_until_fresh_measured_hold(monkeypatch):
    import r1_control.marker_live as live

    clock = SimpleNamespace(ns=100_000_000)
    monkeypatch.setattr(live.time, "monotonic_ns", lambda: clock.ns)

    def wait(seconds):
        clock.ns += round(seconds * 1e9)

    readings = []
    def state():
        # The first hold looks quiet, then a small motion resets the
        # continuous-stillness window. It must not end the visual phase.
        readings.append(clock.ns)
        moving = clock.ns == 160_000_000
        angle = 0.2 if clock.ns >= 160_000_000 else 0.0
        return {"joints":[dict(stamp_ns=clock.ns, mode=1, q_deg=angle,
                              q_cmd_deg=angle,dq_rad_s=.06 if moving else 0.)
                          for _ in range(7)]}

    runner=LiveMarker.__new__(LiveMarker)
    runner.cancel=SimpleNamespace(wait=wait)
    runner.state=state
    runner.poll=lambda:None
    runner.last_ns=0
    runner.cam=SimpleNamespace(
        pair_now=lambda:SimpleNamespace(ns=clock.ns-1,image=("scene",clock.ns-1)),
        wrist_now=lambda:SimpleNamespace(ns=clock.ns-2,image=("wrist",clock.ns-2)))
    records=[]
    runner.log=SimpleNamespace(note=lambda event,**fields:records.append((event,fields)))
    a,b,feedback=runner.frames()
    assert 160_000_000 in readings
    assert [a[0],b[0]] == ["scene","wrist"]
    assert min(a[1],b[1]) > 300_000_000
    assert feedback["joints"][0]["q_deg"] == .2
    assert records[0][0] == "marker_visual_settled"


def test_visual_wait_never_accepts_old_frame_or_fault(monkeypatch):
    import r1_control.marker_live as live

    clock=SimpleNamespace(ns=100_000_000)
    monkeypatch.setattr(live.time,"monotonic_ns",lambda:clock.ns)

    def wait(seconds):
        clock.ns+=round(seconds*1e9)

    def still_state():
        return {"joints":[dict(stamp_ns=clock.ns,mode=1,q_deg=0.,q_cmd_deg=0.,
                               dq_rad_s=0.) for _ in range(7)]}

    runner=LiveMarker.__new__(LiveMarker)
    runner.cancel=SimpleNamespace(wait=wait)
    runner.state=still_state
    runner.poll=lambda:None
    runner.last_ns=0
    stale=SimpleNamespace(ns=100_000_001,image=None)
    runner.cam=SimpleNamespace(pair_now=lambda:stale,wrist_now=lambda:stale)
    runner.log=SimpleNamespace(note=lambda *_args,**_kw:None)
    with pytest.raises(RuntimeError,match="已停稳，等待停稳后的双摄"):
        runner.frames()

    def fault():
        raise RuntimeError("真机反馈无效")

    runner.state=fault
    with pytest.raises(RuntimeError,match="真机反馈无效"):
        runner.frames()


def test_settled_hover_correction_requests_reobservation_without_full_timeout(monkeypatch):
    import r1_control.marker_live as live

    clock=SimpleNamespace(now=0.)
    monkeypatch.setattr(live.time,"monotonic",lambda:clock.now)
    runner=LiveMarker.__new__(LiveMarker)
    runner.poll=lambda:None
    runner.writes=0
    runner.report=lambda *_:None
    logs=[]
    runner.log=SimpleNamespace(note=lambda event,**_:logs.append(event))
    runner.state=lambda:{"joints":[dict(stamp_ns=round(clock.now*1e9),mode=1,q_deg=2.,q_cmd_deg=2.,
                                        dq_rad_s=0.) for _ in range(7)]}
    op=SimpleNamespace(last_move=None,retry_manual=True,resume_manual=lambda:None)
    def move(*_,cancelled,**__):
        op.last_move={"samples":4,"error":{"position_mm":12.39,"rotation_deg":2.}}
        for i in range(101):
            clock.now=i*.05
            cancelled()
        pytest.fail("纠偏已经停稳，却一直等到原来的动作超时")
    op.move=move
    runner.op=op
    goal=SimpleNamespace(position=np.zeros(3),rpy=np.zeros(3))
    assert runner.dispatch_target(step(),goal,True) is None
    assert .60<=clock.now<1.
    assert runner.writes==1 and logs==["marker_settled_outside_receipt","marker_reobserve_at_actual_pose"]


def test_pickup_branch_rejects_a_reachable_hover_when_descent_fails(monkeypatch):
    import sys
    import r1_control.marker_live as live
    monkeypatch.setitem(sys.modules,"geometry",SimpleNamespace(PICKUP_R=np.eye(3)))
    def scene_steps(scene):
        r=tuple(map(tuple,scene["upright_rotation"]))
        return (Step("观察位","wrist","wrist_pose_confirmed",(0.,0.,210.),r),
                Step("下探","retrieve","arrived",(0.,0.,110.),r))
    monkeypatch.setattr(live,"plan",scene_steps)
    runner=LiveMarker.__new__(LiveMarker)
    runner.scene={}
    runner.station={"open_fraction":.42}
    runner.feed=.5
    runner.poll=lambda:None
    runner.state=lambda:dict(buffered_rate_hz=100,stream_cap=1.5,gripper={"opening":.4})
    runner.solve_grip_reference=lambda xyz,r,seed:np.array([abs(r[0,1]),xyz[2],0.,0.,0.,0.,0.])
    records=[]
    runner.log=SimpleNamespace(note=lambda event,**data:records.append((event,data)))
    def validate(start,ref,*,rate,peak,gap,phase):
        if phase.stage=="retrieve" and abs(ref[0])<.01:
            raise live.CannotRoute("J3 保护")
        return None,np.array([ref])
    runner.validate_leg=validate
    steps=runner.choose_pickup(np.zeros(7))
    assert abs(steps[0].rotation[0][1])>.1
    assert records[0][0]=="marker_pickup_pose_rejected"
    assert records[-1][0]=="marker_pickup_pose_selected"


def test_descent_does_not_send_transition_if_second_leg_fails(monkeypatch):
    import sys
    import r1_control.marker_live as live
    monkeypatch.setitem(sys.modules, "wrist", SimpleNamespace(grip=lambda q:q[:3], tool=lambda q:np.eye(4)))
    runner=LiveMarker.__new__(LiveMarker)
    runner.feed=.5
    runner.state=lambda:dict(buffered_rate_hz=100,stream_cap=1.5,gripper={"opening":.42})
    runner.angles=lambda _:np.array([0.,0.,190.,0.,0.,0.,0.])
    runner.solve_grip_reference=lambda xyz,r,seed:np.r_[xyz,np.zeros(4)]
    movement=[]
    def move(target,**kwargs):
        movement.append(target)
        raise live.CannotRoute("J3 保护")
    runner.move=move
    def validate(start,ref,**kwargs):
        if ref[2]==110:
            raise live.CannotRoute("第二段仍触及 J3")
        return None,np.array([ref])
    runner.validate_leg=validate
    first=Step("下探","retrieve","arrived",(0.,0.,110.),tuple(map(tuple,np.eye(3))))
    with pytest.raises(live.CannotRoute,match="J3"):
        runner.descend_pickup(first)
    assert movement==[first]


def test_logged_grasp_pose_can_reach_110_without_twisting_wrist():
    from pathlib import Path
    from r1_control.auto_pick_native import legacy
    legacy()
    from clearance import ENV
    from wrist import grip,tool
    from r1_control.config import load_config
    from r1_control.kinematics import ArmKinematics
    root=Path(__file__).resolve().parents[1]
    cfg=load_config(root/"config/profile.yaml").get_arm("arm3")
    runner=LiveMarker.__new__(LiveMarker)
    runner.kin=ArmKinematics.from_config(cfg)
    runner.op=SimpleNamespace(arm=SimpleNamespace(config=cfg))
    runner.env={key:ENV[key] for key in ("desk","left")}
    runner.loaded=False
    runner.poll=lambda:None
    runner.log=SimpleNamespace(note=lambda *_args,**_kw:None)
    # Stop-confirmed joint reading from the last corrective move in 173105.
    snapshot=np.array([11.07, 100.22, -3.08, 85.17, -26.44, -23.62, -49.07])
    desired=np.array([-185.6525,-312.9984,110.])
    reference=runner.solve_grip_reference(desired,tool(snapshot)[:3,:3],snapshot)
    _,trace=runner.validate_leg(snapshot,reference,rate=100,peak=.05175,gap=.4256*81+1.6)
    np.testing.assert_allclose(grip(trace[-1]),desired,atol=2)


@pytest.mark.parametrize("largest_safe, expected",[(.68,.68),(.60,.60),(.52,.52),(.42,.42)])
def test_pickup_uses_widest_prechecked_opening(monkeypatch,largest_safe,expected):
    import sys
    import r1_control.marker_live as live
    monkeypatch.setitem(sys.modules,"geometry",SimpleNamespace(PICKUP_R=np.eye(3)))
    monkeypatch.setattr(live,"plan",lambda scene:(
        Step("观察","wrist","wrist_pose_confirmed",(1.,2.,200.),tuple(map(tuple,scene["upright_rotation"]))),
        Step("下抓","retrieve","arrived",(1.,2.,110.),tuple(map(tuple,scene["upright_rotation"])))
    ))
    runner=LiveMarker.__new__(LiveMarker)
    runner.scene={}
    runner.feed=.5
    runner.station=dict(open_fraction=.42,pickup_openings=[.68,.60,.52,.42])
    runner.state=lambda:dict(buffered_rate_hz=100,stream_cap=1.5,gripper={"opening":.3})
    runner.solve_grip_reference=lambda xyz,rotation,seed:np.r_[xyz,np.zeros(4)]
    runner.poll=lambda:None
    runner.log=SimpleNamespace(note=lambda *_args,**_kwargs:None)
    def validate(start,ref,*,rate,peak,gap,phase):
        if gap>largest_safe*81+1.6+1e-6:
            raise live.CannotRoute("测试中夹爪过宽")
        return None,np.array([ref])
    runner.validate_leg=validate
    runner.choose_pickup(np.zeros(7))
    assert runner.pickup_opening==expected


def test_live_opens_before_looking_and_closes_before_lift(monkeypatch):
    import r1_control.marker_live as live
    progress=[]
    class ReachedLift(Exception):
        pass
    class CameraModel:
        def pixel_to_legacy_plane_m(self,pixel,*,z_m=0.):
            return np.r_[np.asarray(pixel)/1000,z_m]
    monkeypatch.setattr(live,"marker_from_global",lambda *_:
                        dict(tip_px=[300.,355.],rear_px=[290.,305.]))
    monkeypatch.setattr(live,"locate",lambda *_a,**_kw:
                        dict(left={"centers_px":[]},right={"centers_px":[]},circle_boxes_px=[]))
    runner=LiveMarker.__new__(LiveMarker)
    runner.scene=dict(fit_marker_axis=False, marker_length_mm=140.,presentation="upright",
                      left={"paper_z_mm":.25},right={"paper_z_mm":.25},dot_selection="largest",
                      grip_z_mm=110.,dot_grip_z_mm=110.)
    runner.station=dict(open_fraction=.42,close_fraction=.09)
    runner.pickup_opening=.68
    runner.cal=CameraModel()
    runner.state=lambda:dict(gripper=dict(grasping=False,torque_limited=False,active=False))
    runner.angles=lambda _:np.zeros(7)
    runner.reacquire=lambda observe,**kw:observe(None,None,{})
    runner.report=lambda *_:None
    runner.poll=lambda:None
    runner.marker_visibility=lambda _:None
    path=(
        Step("观察","wrist","wrist_pose_confirmed",(0.,0.,210.),tuple(map(tuple,np.eye(3)))),
        Step("下探","retrieve","arrived",(0.,0.,110.),tuple(map(tuple,np.eye(3)))),
        Step("夹笔","retrieve","grip_confirmed",(0.,0.,110.),tuple(map(tuple,np.eye(3)))),
        Step("抬笔","retrieve","separation_confirmed",(0.,0.,210.),tuple(map(tuple,np.eye(3)))))
    monkeypatch.setattr(live,"plan",lambda _:path)
    runner.choose_pickup=lambda _:path
    runner.jaw=lambda goal,closing=False:progress.append(("close" if closing else "open",goal))
    runner.move=lambda target:progress.append(target.name)
    def align(*_):
        progress.append("复核")
        return np.zeros(2)
    runner.align_pickup=align
    runner.pickup_from_actual_pose=lambda *_:progress.append("下探")
    runner.record_closure_pose=lambda _:progress.append("确认夹稳")
    def lift(_):
        assert runner.loaded
        progress.append("抬笔")
        raise ReachedLift
    runner.lift=lift
    with pytest.raises(ReachedLift):
        runner.run()
    assert progress==[("open",.68),"观察","复核","下探",("close",.09),"确认夹稳","抬笔"]


@pytest.mark.parametrize("xyz,rpy",[
    ([337.47,-134.22,141.06],[120.93,6.34,-101.71]),
    ([326.65,-118.43,145.23],[124.56,1.42,-99.88]),
    ([321.09,-118.56,164.09],[124.49,.47,-100.96]),
    ([254.14,170.86,165.27],[119.13,2.34,-48.54]),
    ([323.53,-104.64,184.60],[125.88,2.29,-98.44]),
])
def test_demonstrated_native_height_is_solved_in_its_own_coordinates(xyz,rpy):
    from pathlib import Path
    from r1_control.auto_pick_native import legacy
    legacy()
    from wrist import grip,tool
    from geometry import SEED
    from r1_control.config import load_config
    from r1_control.kinematics import ArmKinematics
    config=load_config(Path(__file__).resolve().parents[1]/"config/profile.yaml").get_arm("arm3")
    kin=ArmKinematics.from_config(config)
    observed=kin.solve_ik(np.radians(SEED),np.array(xyz)*.001,
                          kin.rpy_to_matrix(np.radians(rpy)))
    assert observed.converged
    seed=np.degrees(observed.q)
    rotation=tool(seed)[:3,:3]
    point=grip(seed)+[0.,0.,2.]
    z=xyz[2]
    live=LiveMarker.__new__(LiveMarker)
    live.kin=kin
    goal=Step("示教任意当前横向位置","return","seated_confirmed",tuple(point),
              tuple(map(tuple,rotation)),tcp_z_mm=z,height_axis=(0,0,1))
    q=live.height_reference(goal,rotation,seed)
    assert kin.fk(np.radians(q)).position[2]*1000==pytest.approx(z,abs=.6)


def test_closes_ready_with_observed_jaw_corridor_instead_of_chasing_receipt(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules,"wrist",SimpleNamespace(grip=lambda q:q))
    runner=LiveMarker.__new__(LiveMarker)
    runner.station=dict(pickup_corrections=3,pickup_xy_tolerance_mm=7,
                        pickup_native_z_tolerance_mm=12.,open_fraction=.42)
    runner.marker_visibility=lambda _:None
    runner.report=lambda *_:None
    runner.angles=lambda data:data["xyz"]
    events=[]
    runner.log=SimpleNamespace(note=lambda ev,**kw:events.append((ev,kw)))
    calls=[]
    def descend(step,**kwargs):
        calls.append(step)
        return False
    runner.descend_pickup=descend
    state=dict(xyz=np.array([14.3,0.,118.]),tcp={"xyz_m":[0.,0.,.13066]},
               gripper=dict(opening=.685,active=True,mode=1))
    reviews=iter((PickupView(state,None,True),PickupView(state,None,True)))
    runner.reacquire=lambda *_args,**_kw:next(reviews)
    step=Step("下探","retrieve","arrived",(0.,0.,110.),tuple(map(tuple,np.eye(3))),tcp_z_mm=141.06)
    runner.pickup_from_actual_pose(step,np.array([0.,0.,140.]),np.zeros(2))
    assert calls==[step]
    assert events[-1][0]=="marker_capture_window" and events[-1][1]["native_z_mm"]==pytest.approx(130.66)
    assert not runner.in_capture_window(PickupView(state,None,True),12.51)
    assert not runner.in_capture_window(PickupView(state,None,False),0.)
    assert not runner.pickup_improving(np.array([10.,0.]),np.array([-7.,0.]))
    assert not runner.pickup_improving(np.array([10.,0.]),np.array([11.,0.]))
    assert runner.pickup_improving(np.array([10.,0.]),np.array([7.,0.]))


def test_real_close_pose_old_tilted_model_false_trip_and_new_lift():
    from pathlib import Path

    from r1_control.auto_pick_native import legacy
    from r1_control.config import load_config
    from r1_control.kinematics import ArmKinematics
    from r1_control.marker_live import supported_payload_points
    legacy()
    from clearance import ENV
    from wrist import grip,tool

    cfg=load_config(Path(__file__).resolve().parents[1]/"config/profile.yaml").get_arm("arm3")
    kin=ArmKinematics.from_config(cfg)

    # Reconstructed from the stop screenshot's native XYZ/RPY, with a
    # nearby measured branch as seed. Endpoints are from the actual journal.
    pose=kin.solve_ik(np.radians([44.23,96.57,13.11,77.39,12.21,-19.47,29.99]),
                      np.array([322.2,-137.7,134.5])/1000,
                      kin.rpy_to_matrix(np.radians([139.81,11.60,-95.53])))
    assert pose.converged
    q=np.degrees(pose.q)
    current,rotation=grip(q),tool(q)[:3,:3]
    lower=np.array([85.3401952857364,-6.6580133153294225,-61.72189777523738])
    upper=np.array([-27.873790027942448,2.1746383932373723,20.159588491129725])

    runner=LiveMarker.__new__(LiveMarker)
    runner.kin=kin
    runner.op=SimpleNamespace(arm=SimpleNamespace(config=cfg))
    runner.env={key:ENV[key] for key in ("desk","left")}
    runner.loaded=True
    runner.radius=6.
    runner.poll=lambda:None
    runner.log=SimpleNamespace(note=lambda *args,**kwargs:None)
    runner.tip_local,runner.rear_local=lower,upper
    target=runner.solve_grip_reference(current+[0,0,100.],rotation,q)
    with pytest.raises(RuntimeError,match="预测触及桌面"):
        runner.validate_leg(q,target,rate=100,peak=.05175,gap=.1086*81+1.6)
    shaft=rotation@(upper-lower)
    runner.tip_local,runner.rear_local=supported_payload_points(current,rotation,shaft,140.,6.,0.)
    _,trace=runner.validate_leg(q,target,rate=100,peak=.05175,gap=.1086*81+1.6)
    assert grip(trace[-1])[2]-current[2] == pytest.approx(100.,abs=2.)
    # Genuine downward penetration must still be rejected.
    lower_target=runner.solve_grip_reference(current-[0,0,5.],rotation,q)
    with pytest.raises(RuntimeError,match="预测触及桌面"):
        runner.validate_leg(q,lower_target,rate=100,peak=.05175,gap=.1086*81+1.6)


@pytest.mark.parametrize("angle",range(0,76,5))
def test_supported_tilted_rod_is_anchored_by_its_lowest_rim(angle):
    from r1_control.marker_live import supported_payload_points
    theta=np.radians(angle)
    shaft=np.array([np.sin(theta),0,np.cos(theta)])
    center=shaft*103.+[0,0,4.]
    tip,rear=supported_payload_points(center,np.eye(3),shaft,140.,6.,4.)
    assert np.linalg.norm(rear-tip)==pytest.approx(140.)
    assert (center+tip)[2]-6*np.hypot(*shaft[:2])==pytest.approx(4.,abs=1e-10)


@pytest.mark.parametrize("measured_z",[127.45,127.62])
def test_r538_height_attempt_can_close_without_rechasing_teaching_z(measured_z):
    runner=LiveMarker.__new__(LiveMarker)
    runner.station=dict(pickup_corrections=3,pickup_xy_tolerance_mm=7,
                        pickup_native_z_below_mm=15.,pickup_native_z_tolerance_mm=12.,open_fraction=.42)
    runner.marker_visibility=lambda _:None
    runner.report=lambda *_:None
    runner.log=SimpleNamespace(note=lambda *_args,**_kw:None)
    runner.angles=lambda _:np.zeros(7)
    calls=[]
    def descend(step,**kwargs):
        calls.append(step)
        return False
    runner.descend_pickup=descend
    state=dict(tcp={"xyz_m":[0.,0.,measured_z/1000.]},
               gripper=dict(opening=.6737,active=True,mode=1))
    views=iter([PickupView(state,None,True),PickupView(state,None,True)])
    runner.reacquire=lambda *_args,**_kw:next(views)
    target=Step("下探","retrieve","arrived",(0.,0.,110.),tuple(map(tuple,np.eye(3))),tcp_z_mm=141.06)
    runner.pickup_from_actual_pose(target,np.array([0.,0.,140.]),np.zeros(2))
    assert calls==[target]


def test_bad_height_gets_one_small_correction_without_loop(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules,"wrist",SimpleNamespace(grip=lambda _:np.array([0.,0.,114.])))
    runner=LiveMarker.__new__(LiveMarker)
    runner.station=dict(pickup_corrections=3,pickup_xy_tolerance_mm=7,
                        pickup_native_z_below_mm=15.,pickup_native_z_tolerance_mm=12.,open_fraction=.42)
    runner.marker_visibility=lambda _:None
    runner.report=lambda *_:None
    runner.angles=lambda _:np.zeros(7)
    runner.log=SimpleNamespace(note=lambda *_args,**_kw:None)
    calls=[]
    def descend(step,**kwargs):
        calls.append(step)
        return False
    runner.descend_pickup=descend
    def view(z):
        return PickupView(dict(tcp={"xyz_m":[0.,0.,z/1000.]},
                               gripper=dict(opening=.67,active=True,mode=1)),None,True)
    views=iter([view(123.52),view(118.69)])
    runner.reacquire=lambda *_args,**_kw:next(views)
    target=Step("下探","retrieve","arrived",(0.,0.,110.),tuple(map(tuple,np.eye(3))),tcp_z_mm=141.06)
    with pytest.raises(VisualRetry,match="一次高度补正后"):
        runner.pickup_from_actual_pose(target,np.array([0.,0.,140.]),np.zeros(2))
    assert len(calls)==2
    assert calls[1].tcp_z_mm==pytest.approx(129.06)

def test_marker_close_capture_detects_foreground_overlap():
    from pathlib import Path
    import cv2
    from r1_control.marker_vision import near_foreground_overlap

    capture=Path(__file__).resolve().parents[2]/"示教"/"腕部端面贴近夹指.png"
    image=cv2.imread(str(capture))
    assert image is not None
    assert near_foreground_overlap(image)
