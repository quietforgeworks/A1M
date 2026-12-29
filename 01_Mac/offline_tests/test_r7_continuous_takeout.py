from threading import Event
from types import SimpleNamespace as S

import numpy as np
import pytest

import motion
import paper_ring_flow as paper
from r1_control.cartesian_trajectory import CartesianTrajectory
from r1_control.protection import BATTERY_CLOSE_OPENING
from workflow import JobFlow


def make_route():
    start=np.array([20.,80.,25.,40.,0.,20.,0.])
    high=start+np.array([6.,-6.,4.,1.,2.,-2.,0.])
    end=high+np.array([7.,-2.,1.,2.,2.,3.,6.])
    path,seam=paper.join_paper_paths(lambda u:start+u*(high-start),lambda u:high+u*(end-high))
    route=CartesianTrajectory.build(path(np.linspace(0.,1.,111)),start,start,.48,np.full(7,1.5),jerk_continuous=True)
    return route,seam,high,end


def step(route,current):
    next_point,_,_=route.advance(current,current,.01,.006,lambda _,q,*args:(q,None))
    return next_point


def test_verified_takeout_crosses_high_waypoint_without_stopping():
    route,seam,high,end=make_route()
    permit=Event()
    route.guard_transition(seam,permit.is_set)
    permit.set()
    pristine,_,_,_=make_route()
    current=route.start
    baseline=pristine.start
    moves=[]
    for _ in range(600):
        previous=current
        current=step(route,current)
        baseline=step(pristine,baseline)
        np.testing.assert_allclose(current,baseline)
        if abs(route.elapsed-route.transition_time)<.04:
            moves.append(np.linalg.norm(current-previous))
        if route.elapsed>=route.duration:
            break
    assert moves and min(moves)>1e-4
    np.testing.assert_allclose(current,np.radians(end))
    np.testing.assert_allclose(route.position(route.transition_time),np.radians(high),atol=1e-4)


def test_waiting_for_clearance_cannot_enter_lateral_path():
    route,seam,high,end=make_route()
    permit=Event()
    route.guard_transition(seam,permit.is_set)
    current=route.start
    for _ in range(600):
        current=step(route,current)
        assert route.elapsed<=route.transition_time
    assert route.elapsed==pytest.approx(route.transition_time)
    np.testing.assert_allclose(current,np.radians(high),atol=1e-4)
    permit.set()
    next_point=step(route,current)
    assert 0.<np.linalg.norm(next_point-current)<.002
    for _ in range(600):
        current=step(route,current)
        if route.elapsed>=route.duration:
            break
    np.testing.assert_allclose(current,np.radians(end))


def test_disjoint_paths_cannot_be_joined():
    with pytest.raises(paper.CannotRoute,match="交界位"):
        paper.join_paper_paths(lambda u:np.ones(7)*u,lambda u:np.ones(7)*(2+u))


def test_paper_grasp_issues_one_close_even_without_legacy_feature_switch(monkeypatch):
    current=[0.]
    goals=[]
    force=.30
    def read(**_):
        opening=max(.1515,.68-current[0]) if goals else .68
        stamp=round(current[0]*1e9)
        held=opening<.16
        claw=dict(opening=opening,goal_opening=BATTERY_CLOSE_OPENING if goals else .68,
                  mode=1,active=True,fault=None,error_code=0,force_scale=force,
                  effective_force_scale=force,stamp_ns=stamp,grasping=held,
                  torque_limited=False,speed_percent=100,tau_nm=-.2 if held else 0.)
        return dict(gripper=claw,joints=[dict(q_rad=0.,q_cmd_deg=0.,dq_rad_s=0.,stamp_ns=stamp)]*7)
    monkeypatch.setattr(motion,"clock",lambda:current[0])
    m=motion.Motion.__new__(motion.Motion)
    m.paper_cycle=True
    m.kind="battery"
    m.pick_handoff=False
    m.stable=lambda *_a,**_k:read()
    m.gate=lambda *_:None
    m.poll=lambda:None
    m.state=read
    m.ctrl=S(grip=lambda *_:pytest.fail("staged closing used"),
             grip_continuous_paper_battery=lambda goal,gain:goals.append((goal,gain)))
    m.stop=S(wait=lambda dt:current.__setitem__(0,current[0]+dt))
    m.log=S(note=lambda *_a,**_k:None,snap=lambda *_a:None)
    m.jaw(BATTERY_CLOSE_OPENING,force,purpose="close")
    assert goals==[(BATTERY_CLOSE_OPENING,force)]


def test_grasp_lifts_and_enters_carry_on_one_dispatch_after_source_is_clear(monkeypatch):
    flow=JobFlow.__new__(JobFlow)
    events=[]
    permit=Event()
    candidate=S()
    task=S(box={"paper_ring":True},lift=lambda _:None,pose=lambda q:(q[:3],np.eye(3)))
    combined=S(path=lambda _:None,ring={},center=np.zeros(2),permission=permit,task=candidate,
               observe_wrist=lambda _:None,finish_wrist=lambda *args:(np.zeros(2),np.zeros(3)),
               stop_wrist=lambda:events.append("wrist_closed"))
    flow.prepare_takeout=lambda *_:combined
    flow.transfer_observer=lambda *_:(lambda:None,lambda:events.append("observer_closed"))
    flow.battery_source_observation=lambda *args:False
    flow.verify_battery_left_source=lambda *_:None
    frame=S(seq=0,ns=10_000,age=0.)
    flow.m=S(cam=S(pair_now=lambda:frame),prefetch_transfer=lambda *_:None,
             at_frame=lambda f,s:s,log=S(note=lambda *_a,**_k:None))
    monkeypatch.setattr("workflow.stamp",lambda:0)
    def state(z,sequence):
        q=np.r_[0.,0.,z,np.zeros(4)]
        return {"joints":[dict(q_rad=r,q_cmd_deg=d) for r,d in zip(np.radians(q),q)],
                "gripper":{"stamp_ns":sequence}}
    def move(label,fn,title,*,loaded):
        events.append(label)
        assert fn is combined.path and loaded
        for i,z in enumerate((100.,140.,145.,149.,151.),1):
            frame.seq=i
            flow.m.pick_rise_watch(state(z,i))
            if i<5:
                assert not permit.is_set()
        assert permit.is_set()
        return state(180.,5)
    flow.move=move
    _,after,_=flow._lift_pick_continuously(task,state(37.5,0))
    assert np.degrees(after["joints"][2]["q_rad"])==pytest.approx(180.)
    assert flow.completed_takeout is combined
    assert events==["lift","observer_closed","wrist_closed"]


def test_joint_spline_has_matching_left_and_right_jerk_at_polynomial_knots():
    route,_,_,_=make_route()
    assert route.jerk_continuous
    knots=np.unique(route.path.x)
    for order,tol in ((1,1.e-6),(2,1.e-5),(3,1.e-4)):
        derivative=route.path.derivative(order)
        for knot in knots[1:-1]:
            left=np.nextafter(knot,-np.inf)
            right=np.nextafter(knot,np.inf)
            np.testing.assert_allclose(derivative(left),derivative(right),atol=tol,rtol=0.)


def test_endpoints_and_start_correction_go_to_rest_with_zero_third_derivative():
    route,_,_,_=make_route()
    for t in (0.,route.duration):
        steps=np.array([.008,.004,.002])*route.duration
        direction=1. if t==0. else -1.
        errors=np.array([np.linalg.norm(route.position(t+direction*h)-route.position(t)) for h in steps])
        # A fourth-order displacement at rest is the signature of zero
        # endpoint velocity, acceleration and jerk.
        np.testing.assert_array_less(errors[1:],errors[:-1]/12.)

    start=route.start+np.full(7,.03)
    def correction(u):
        return route.corrected(u,np.zeros(7),start)
    changes=[np.linalg.norm(correction(.25-d)) for d in (.008,.004,.002)]
    np.testing.assert_array_less(changes[1:],np.array(changes[:-1])/12.)


def test_wait_deceleration_and_restart_have_c3_time_profiles():
    route,seam,_,_=make_route()
    permit=Event()
    route.guard_transition(seam,permit.is_set)
    d=route.transition_span
    gate=route.transition_time
    start=gate-d
    stop=gate+d
    h=d*.001
    route.transition_mode="brake"
    assert route.transition_position(start)==pytest.approx(start)
    assert route.transition_position(stop)==pytest.approx(gate)
    assert abs(route.transition_position(start+h)-(start+h))<1.e-11
    assert abs(route.transition_position(stop-h)-gate)<1.e-11
    route.transition_mode="restart"
    assert route.transition_position(0.)==pytest.approx(gate)
    assert abs(route.transition_position(h)-gate)<1.e-11
    assert abs(route.transition_position(2*d-h)-(gate+d-h))<1.e-11


@pytest.mark.parametrize("confirmed,offset",[(True,0.),(False,0.),(False,3.)])
def test_carry_downstroke_only_crosses_high_waypoint_with_two_wrist_frames(monkeypatch,confirmed,offset):
    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    flow.index=2
    flow.cycle=S(planned_release_offset=lambda *_:np.zeros(3))
    clock=[2.]
    monkeypatch.setattr(paper,"monotonic",lambda:clock[0])
    monkeypatch.setattr(paper,"verify_segment",lambda *_a,**_k:None)
    ring=dict(center=np.array([0.,0.]),layout_xy=np.zeros((6,2)),radius=14.)
    start=np.array([-12.,0.,180.,0.,0.,0.,0.])
    overhead=np.array([0.,0.,180.,0.,0.,0.,0.])
    finish=np.array([0.,0.,40.,0.,0.,0.,0.])
    candidate=S(carry=lambda u:start+u*(overhead-start),env={},loaded_gap=14.5)
    flow.plan_down_from=lambda *_:(lambda u:overhead+u*(finish-overhead),finish[:3],np.eye(3))
    def snapshot(q,waiting=False):
        return dict(cartesian_transition_waiting=waiting,gripper=dict(opening=.15),
                    joints=[dict(q_rad=r,q_cmd_deg=d) for r,d in zip(np.radians(q),q)])
    stopped=[]
    monkeypatch.setattr(paper,"grip",lambda q:q[:3])
    measured_overhead=overhead+np.array([0.,0.,0.,offset,0.,0.,0.])
    flow.m=S(cam=S(rgb_only=True),log=S(note=lambda *_a,**_k:None),
             wait_paper_checkpoint=lambda **_:snapshot(measured_overhead))
    def fit(_state,_ring,aim,*,probe=False):
        if probe:
            return aim,np.zeros(3),2 if confirmed else 1
        return aim,np.zeros(3)
    flow.start_delivery_wrist=lambda *_:(lambda a:None,fit,lambda:stopped.append(True))
    def dispatch(_candidate,path,_title,_ring,_aim,_held):
        _,allowed=path.paper_transition
        assert not allowed()
        flow.delivery_ring_checkpoint=(91,clock[0],ring)
        flow.m.paper_wrist_capture(snapshot(overhead,waiting=True))
        if confirmed:
            assert allowed()
            return snapshot(finish)
        assert not allowed()
        clock[0]+=.2
        flow.delivery_ring_checkpoint=(92,clock[0],ring)
        flow.m.paper_wrist_capture(snapshot(overhead,waiting=True))
        pytest.fail("unconfirmed descent must hold at its high waypoint")
    flow.dispatch_descent=dispatch
    result=flow.try_continuous_descent(candidate,ring,snapshot(start),np.zeros(2),np.zeros(3),"转运")
    assert result[4] is confirmed
    assert stopped==[True]
    assert flow.m.paper_wrist_capture is None


@pytest.mark.parametrize("scenario",["normal","stall","large_joint_move","missed_frame","shifted_target"])
def test_pick_approach_recovery_keeps_descent_guard(monkeypatch,scenario):
    from concurrent.futures import Future

    class Immediate:
        def __init__(self,**_):
            pass
        def submit(self,fn,*args):
            future=Future()
            future.set_result(fn(*args))
            return future
        def shutdown(self,**_):
            pass

    monkeypatch.setattr(paper,"ThreadPoolExecutor",Immediate)
    monkeypatch.setattr(paper,"verify_segment",lambda *_a,**_k:None)
    def detect(image,*_args,**_kw):
        if scenario=="missed_frame" and image==1:
            raise paper.VisionLoss("暂时遮挡")
        return np.array([54. if scenario=="shifted_target" else 50.,-340.])
    monkeypatch.setattr(paper,"side_battery",detect)
    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    flow.wrist_offsets=[]
    flow.cycle=S()
    flow.empty_check=lambda _:lambda g:None
    flow.retain_wrist_frame=lambda _:None
    flow.near_review=lambda _:None
    start=np.array([12.,90.,40.,0.,0.,0.,0.])
    high=start+np.array([6.,-4.,5.,0.,0.,0.,0.])
    low=high+np.array([3.,10.,-3.,0.,0.,0.,0.])
    flow.task=S(approach=lambda u:start+u*(high-start),descend=lambda u:high+u*(low-high),
                hover=high,opened=.68,obj={"center":np.array([50.,-340.]),"z":50.5},
                offset=np.zeros(2),env={})
    frame=[S(seq=0,age=.0,image=0)]
    flow.m=S(cam=S(rgb_only=True,wrist_now=lambda:frame[0]),ctrl=S(cartesian_trajectory=lambda _:True),
             at_frame=lambda _,a:dict(a),log=S(note=lambda *_a,**_k:None),
             wait_paper_checkpoint=lambda **_:None)
    flow._from_hover=lambda _:"replan"
    def snapshot(q):
        return dict(gripper={"opening":.68},joints=[dict(q_rad=r,q_cmd_deg=d,dq_rad_s=0.)
                    for r,d in zip(np.radians(q),q)])
    moves=[]
    def move(label,path,title,*,check):
        moves.append(label)
        if scenario=="stall":
            raise paper.SettledMiss("未取得有效进展")
        _,allowed=path.paper_transition
        steps=4 if scenario=="missed_frame" else 3
        for i in range(steps):
            frame[0]=S(seq=i,age=.0,image=i)
            state=snapshot(high)
            state["cartesian_transition_waiting"]=scenario=="shifted_target" and i==steps-1
            flow.approach_wrist_capture(state)
            if i<steps-1:
                assert not allowed()
        assert allowed()
        np.testing.assert_allclose(path(1.),low)
    flow.move=move
    recovered=[]
    flow.resume_separate_pick=lambda allow: recovered.append(allow)
    if scenario=="large_joint_move":
        start[0]-=50.
    result=flow.approach_continuously(snapshot(start),True)
    if scenario=="shifted_target":
        assert result==(True,"replan") and flow.position=="hover"
        assert len(flow.hover_battery_track[1])==2
        return
    assert result==(True,None)
    if scenario in ("normal","missed_frame"):
        assert flow.position=="at_pick"
        assert moves==["lower"] and not recovered
    elif scenario=="large_joint_move":
        assert moves==[] and recovered==[True]
    else:
        assert moves==["lower"] and recovered==[True]
        assert flow.approach_continuously(snapshot(start),True)==(True,None)
        assert moves==["lower"] and recovered==[True,True]


@pytest.mark.parametrize("fresh,stationary_xy,accepted",[
    (True,[50.8,-339.5],True),
    (True,[54.,-339.5],False),
    (False,[50.8,-339.5],False),
])
def test_motion_track_requires_an_independent_still_frame(fresh,stationary_xy,accepted):
    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    def pose(angle):
        return dict(joints=[dict(q_rad=np.radians(angle),q_cmd_deg=angle,dq_rad_s=0.) for _ in range(7)])
    actual=pose(0.)
    moving=pose(.5)
    flow.m=S(epoch=3,state=lambda **_:actual,log=S(note=lambda *_a,**_k:None))
    flow.hover_battery_track=(3,(
        (S(age=.25,ns=111),moving,np.array([50.,-340.]),{}),
        (S(age=.15,ns=222),moving,np.array([50.2,-340.]),{}),
    ))
    still=S(ns=333 if fresh else 222,seq=4)
    flow.stable_photos=lambda *a,**k:[(actual,None,still,dict(world=np.array(stationary_xy)))]
    rows=flow.hover_tracking_rows()
    if accepted:
        assert rows[0][2] is still
        np.testing.assert_allclose(rows[0][3]["world"],stationary_xy)
    else:
        assert rows is None
