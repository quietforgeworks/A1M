from threading import Event
from types import SimpleNamespace as S

import numpy as np
from numpy.polynomial import Polynomial
import pytest

import paper_ring_flow as paper
from hardware import CameraFault, StopRequest
from r1_control.cartesian_retiming import STEP,certified_peaks,late_transition
from r1_control.cartesian_trajectory import CartesianTrajectory,integral_step7,smooth_step7


def points_for_retime():
    s=np.linspace(0.,1.,111)
    # A common lift-to-carry shape with its joint-rate peak away from
    # the middle of the route.
    return np.array([20.,81.,26.,40.,0.,20.,0.])+np.outer(
        1.-(1.-s)**4,[14.,-6.,6.,7.,4.,2.,5.])


def make(points,*,retime=False,rolling=False):
    return CartesianTrajectory.build(points,points[0],points[0],.31,np.full(7,.31),
                                     jerk_continuous=True,local_retiming=retime,
                                     rolling_rejoin=rolling)


def test_retime_certifies_same_path_and_lower_sampled_reference_peaks():
    points=points_for_retime()
    base=make(points)
    fast=make(points,retime=True)
    assert fast.time_warp is not None
    assert fast.duration<.98*base.duration
    assert fast.reference_duration==pytest.approx(base.duration)
    for x,y in zip(base.validation_paths(),fast.validation_paths(),strict=True):
        np.testing.assert_array_equal(x,y)
    warp=Polynomial(fast.time_warp)
    times=np.linspace(0.,1.,16001)
    assert np.min(warp.deriv()(times))>0.
    s=STEP(times)
    sv,sa,sj=[STEP.deriv(k)(times)[:,None] for k in (1,2,3)]
    dq,ddq,dddq=[base.path.derivative(k)(s) for k in (1,2,3)]
    reference=np.max(abs(np.array([dq*sv,ddq*sv*sv+dq*sa,
                                  dddq*sv**3+3.*ddq*sv*sa+dq*sj])),axis=1)
    powers=np.array([[1],[2],[3]])
    safe=certified_peaks(warp,fast.path,np.zeros(7),fast.correction_end)/fast.duration**powers
    assert np.all(safe<=reference/base.duration**powers+1e-7)
    np.testing.assert_allclose(fast.position(0.),base.start)
    np.testing.assert_allclose(fast.position(fast.duration),base.goal)


def test_numerical_failure_uses_the_existing_verified_duration(monkeypatch):
    import r1_control.cartesian_retiming as module
    def fail(*_):
        raise ArithmeticError("exhausted")
    monkeypatch.setattr(module,"allocate_time",fail)
    route=make(points_for_retime(),retime=True)
    assert route.time_warp is None
    assert route.duration==route.reference_duration


def test_retime_enclosure_contains_a_dense_prefix_correction():
    points=points_for_retime()
    initial=points[0]+np.array([.14,-.3,.15,0.,0.,.05,.02])
    route=CartesianTrajectory.build(points,initial,points[0],.31,np.full(7,.31),jerk_continuous=True)
    offset=route.start-route.origin
    warp=Polynomial([0.,1.18,-.18])
    limits=certified_peaks(warp,route.path,offset,route.correction_end)
    t=np.linspace(0.,1.,12001)
    u=warp(t)
    s=STEP(u)
    fade=1.-STEP(Polynomial([0.,1./route.correction_end]))
    dq,ddq,dddq=[route.path.derivative(k)(s)+np.where(
        (s<route.correction_end)[:,None],fade.deriv(k)(s)[:,None]*offset,0.)
        for k in (1,2,3)]
    first=warp.deriv(1)(t)
    second=warp.deriv(2)(t)
    sv,sa,sj=[STEP.deriv(k)(u) for k in (1,2,3)]
    ds=(sv*first)[:,None]
    dds=(sa*first**2+sv*second)[:,None]
    ddds=(sj*first**3+3.*sa*first*second)[:,None]
    measured=np.max(abs(np.array([dq*ds,ddq*ds*ds+dq*dds,
                                  dddq*ds**3+3.*ddq*ds*dds+dq*ddds])),axis=1)
    assert np.all(limits>=measured-1e-7)


def test_late_bridge_matches_position_velocity_acceleration_and_jerk():
    fraction,span,gate=.12,.36,2.
    position=gate-span/2.+span*(fraction-integral_step7(fraction))
    velocity=1.-smooth_step7(fraction)
    acceleration=-140.*fraction**3*(1.-fraction)**3/span
    jerk=-420.*fraction**2*(1.-fraction)**2*(1.-2.*fraction)/span**2
    bridge=late_transition(position,velocity,acceleration,jerk,span,gate,
                           span*(1.5-fraction),4.)
    assert bridge is not None
    np.testing.assert_allclose([bridge.derivative(k)(0.) for k in range(4)],
                               [position,velocity,acceleration,jerk],atol=1e-8)
    np.testing.assert_allclose([bridge.derivative(k)(bridge.x[-1]) for k in range(1,4)],
                               [1.,0.,0.],atol=1e-8)


def replay(allow_delay,rolling):
    route=make(points_for_retime(),retime=True,rolling=rolling)
    permit=Event()
    route.guard_transition(.5,permit.is_set)
    brakes=route.transition_time-route.transition_span
    q=route.start
    time=0.
    for _ in range(5000):
        if time>=brakes+allow_delay:
            permit.set()
        q,_,_=route.advance(q,q,.01,.0031,lambda _,candidate,*a:(candidate,None))
        if not permit.is_set():
            assert route.elapsed<=route.transition_time
        time+=.01
        if route.elapsed>=route.duration:
            break
    return route,time


def test_early_late_clearance_saves_the_stop_while_very_late_waits():
    base,elapsed=replay(.04,False)
    advanced,rejoined=replay(.04,True)
    assert advanced.rolling_path is not None
    assert elapsed-rejoined>.2
    stopped,late=replay(.7,True)
    assert stopped.rolling_path is None
    assert late>rejoined
    assert stopped.elapsed==pytest.approx(stopped.duration)


def test_camera_recoverable_delay_reacquires_same_session_without_actuation(monkeypatch):
    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    calls=[]
    flow.m=S(cam=S(epoch=9),epoch=9,load=None,
             wait_paper_checkpoint=lambda **_:calls.append("fresh_feedback"))
    flow.update=lambda *_:None
    attempt=iter((CameraFault("迟到一帧"),"new_frame"))
    def read(*args,**kwargs):
        result=next(attempt)
        if isinstance(result,Exception):
            raise result
        return result
    monkeypatch.setattr(paper.JobFlow,"fresh",read)
    assert flow.fresh()=="new_frame"
    assert calls==["fresh_feedback"]
    flow.m.cam.epoch=10
    with pytest.raises(CameraFault,match="已重连"):
        flow.restore_observation(CameraFault("已重连"))


def test_camera_retry_never_swallows_operator_stop(monkeypatch):
    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    flow.m=S(cam=S(epoch=9),epoch=9,load=None)
    def stop(*_a,**_k):
        raise StopRequest("已停止")
    monkeypatch.setattr(paper.JobFlow,"fresh",stop)
    with pytest.raises(StopRequest,match="已停止"):
        flow.fresh()


def test_empty_wrist_exposure_timeout_reobserves_without_leaving_hover(monkeypatch):
    import workflow

    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    flow.position="hover"
    waits=[]
    flow.m=S(arm=None,cam=S(epoch=4),epoch=4,load=None,
             wait_paper_checkpoint=lambda **_:waits.append(flow.position))
    flow.update=lambda *_:None
    frames=iter((workflow.WristExposurePending("等待腕部新帧"), ["matched wrist frames"]))
    def photos(*_args,**_kwargs):
        result=next(frames)
        if isinstance(result,Exception):
            raise result
        return result
    monkeypatch.setattr(flow,"_stable_paper_photos",photos)
    assert flow.stable_photos(lambda *_:None,global_view=False)==["matched wrist frames"]
    assert waits==["hover"]


def test_fresh_wrist_frame_already_received_can_match_measured_stationary_pose(monkeypatch):
    import workflow

    clock_ns=1_000_000_000
    monkeypatch.setattr(workflow,"stamp",lambda:clock_ns)
    monkeypatch.setattr(workflow,"clock",lambda:1.)
    img=np.zeros((8,8,3),dtype=np.uint8)
    wrist=S(seq=12,ns=clock_ns-50_000_000,age=.05,image=img)
    states=iter(dict(joints=[dict(q_rad=0.,q_cmd_deg=0.,dq_rad_s=0.,stamp_ns=i)
                            for _ in range(7)],gripper=dict(stamp_ns=i)) for i in (1,2))
    checks=[]
    def wait_frames(_epoch,*,after,**_):
        checks.append(after)
        assert after<=wrist.ns
        return None,wrist
    m=S(paper_cycle=True,epoch=3,cam=S(wait_frames=wait_frames),
        state=lambda **_:next(states),poll=lambda:None,stop=Event(),
        at_frame=lambda _frame,current:dict(current))
    flow=workflow.JobFlow(m,lambda *_:None)
    assert flow.stable_photos(lambda *_:"target",count=1,global_view=False)[0][3]=="target"
    assert len(checks)==1
