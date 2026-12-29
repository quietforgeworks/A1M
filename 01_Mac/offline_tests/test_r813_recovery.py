"""Recorded starts and deterministic planning only. No camera, bus or log files."""
from types import SimpleNamespace as NS
from unittest.mock import Mock
from contextlib import nullcontext

import numpy as np
import pytest
from r1_control.usbc import approach_pose as ap
from r1_control.usbc import cartesian as cart
from r1_control.usbc.geometry_usb import tip_pose,profile,Target
from r1_control.usbc.view_recovery import recovery_options,wrist_cost


LIFTS=[
    ([130.1066479,43.3303171,105.3412972,91.3341365,45.8390114,-13.6282389,81.3696009],
     [130.1042437,43.32654,105.3412972,91.3011809,45.7817745,-13.6275525,81.3545061],
     153.09988027261463,-.01391688800609),
    ([130.2989041,43.4923668,105.2025214,92.1850005,46.2163111,-13.7621345,82.2389064],
     [130.3064446,43.4951125,105.1973168,92.1954097,46.2466645,-13.8115731,82.2423351],
     153.0956743993625,-.03386653483399)]
FAILURES=[
    ([55.575,-323.18,89.112],1.49680024,
     [123.507154,108.344797,135.77285,52.522056,-14.626225,-37.331242,-18.472083],
     [123.524372,108.379253,135.880584,52.407987,-14.694925,-37.347754,-18.429501],
     153.72445,.09074,-5.),
    ([48.803,-279.563,83.601],-1.32203852,
     [11.151144,111.341035,39.554923,95.114629,-79.475133,37.845258,-76.876242],
     [11.139928,111.238711,39.562022,95.051807,-79.65341,37.938591,-76.790209],
     153.28115,-.018917,5.),
    ([91.026,-359.503,81.127],-1.28364304,
     [27.849673,120.689748,68.292808,90.405258,-72.388332,42.364301,-59.577359],
     [27.877456,120.460036,68.399404,90.306238,-72.558688,42.327187,-59.574701],
     152.81392,.15618,-30.)]


def controller(q,command):
    return NS(io=NS(arm=NS(_lock=nullcontext(),_q_cmd=np.radians(command))),poll=Mock(),feed=2,
              read=lambda:dict(joints=[dict(q_rad=v) for v in np.radians(q)],stream_cap=1.0))


@pytest.mark.parametrize('item',LIFTS)
def test_real_lift_selects_an_existing_fast_route_without_actuation(item):
    q,cmd,tip,side=item
    cfg=dict(profile(),tip_mm=tip,tip_side_mm=side)
    arm=controller(q,cmd)
    job=NS(arm=arm,cfg=cfg,log=Mock())
    p,r=tip_pose(q,cfg)
    choices=[(2.*i,np.r_[p[:2],z],r,False)
             for i,z in enumerate([116.,p[2]+16.,p[2]+10.,p[2]+24.,p[2]+6.])]
    ranked=recovery_options(job,p,r,choices)
    _,xyz,R,free=ranked[0]
    assert not free and 9.99<=xyz[2]-p[2]<=16.01
    assert all(any(v is old for old in choices) for v in ranked)
    assert choices[0][1][2]==116.
    route=cart.plan(q,cmd,xyz,R,cfg,.476)
    assert route.duration<1.5 and np.all(route.peaks<=route.limits+1.e-8)
    np.testing.assert_allclose(tip_pose(np.degrees(route.goal),cfg)[0],xyz,atol=.04)
    assert abs(np.degrees(route.goal[6]))<85.5
    assert job.log.call_args.args[0]=='recovery_view'


def test_lift_does_not_swallow_cancellation():
    q,cmd,tip,side=LIFTS[0]
    cfg=dict(profile(),tip_mm=tip,tip_side_mm=side)
    arm=controller(q,cmd)
    arm.poll.side_effect=RuntimeError('pause')
    p,r=tip_pose(q,cfg)
    with pytest.raises(RuntimeError,match='pause'):
        recovery_options(NS(arm=arm,cfg=cfg),p,r,[(1,p+[0,0,h],r,False) for h in [6.,10.]])


def test_wrist_cost_is_a_joint_combination_preference_only():
    v=np.zeros((4,7))
    v[:,5:]=np.radians([[-33.,82.6],[-36.,-81.],[40.,-83.],[8.,85.]])
    assert min(wrist_cost(q) for q in v[:3])>.9
    assert wrist_cost(v[-1])==0.


def goal(row,angle_delta=0.):
    center,angle,q,cmd,tip,side,_=row
    cfg=dict(profile(),tip_mm=tip,tip_side_mm=side,_plug_tilt_deg=-.296105)
    spec=ap.ViewGoal(np.array(center),np.array([0.,0.,1.]),angle+np.deg2rad(angle_delta),
                     13.,5.5,'upright_observation')
    return spec,np.array(q),np.array(cmd),cfg


@pytest.mark.parametrize('row',FAILURES)
def test_no_path_to_seat_never_uses_the_isolated_view_ik(row):
    spec,q,cmd,cfg=goal(row)
    with pytest.raises(cart.Unreachable):
        ap.route_to_view(spec,q,cmd,cfg,.756)


@pytest.mark.parametrize('row',FAILURES)
def test_new_observed_port_orientation_uses_a_continuous_solution(row):
    # A changed object angle, never a change of the requested insertion axis.
    spec,q,cmd,cfg=goal(row,row[-1])
    route,hover,R,count=ap.route_to_view(spec,q,cmd,cfg,.756)
    tool=cart.tool_frame(cfg)
    assert count>=1 and route.duration<6.
    assert ap.route_clear(route,spec,cfg,tool)
    assert np.all(route.peaks<=route.limits+1.e-7)
    np.testing.assert_allclose(tip_pose(np.degrees(route.goal),cfg)[0],hover,atol=.04)
    end=spec.center-spec.normal*spec.depth
    path=ap.geometry_core().line(route.goal,ap.OBS,tool,ap.pose_at(end,R),ap.MARGIN,.14,.006,.50,.15)
    ap.verify_paper_trace(np.degrees(path),'preview')
    pts=ap.geometry_core().batch_fk(path,ap.OBS,tool)[:,:3]*1000.+[0.,0.,26.]
    assert np.max(np.linalg.norm(pts[:,:2]-spec.center[:2],axis=1))<.04
    assert abs(pts[-1,2]-end[2])<.04


def test_retry_watches_without_repeated_large_turns_and_resumes(monkeypatch):
    spec,q,cmd,cfg=goal(FAILURES[0])
    arm=controller(q,cmd)
    p,r=tip_pose(q,cfg)
    arm.commanded_tip=lambda:tip_pose(cmd,cfg)[0]
    arm.go=Mock()
    clock=NS(t=0.)
    monkeypatch.setattr(ap,'time',NS(monotonic=lambda:clock.t))
    target=lambda angle: Target(spec.center+np.array([[u*np.cos(angle)-v*np.sin(angle),
                u*np.sin(angle)+v*np.cos(angle),0.] for u,v in
                ((-16.5,-9.75),(-16.5,9.75),(16.5,-9.75),(16.5,9.75),(0.,0.))]),True)
    camera=NS(wrist=NS(age=.05),face=NS(slot=True,measured_marks=4,radius=.03),seat=None)
    job=NS(arm=arm,cfg=cfg,log=Mock(),status=Mock(),edge_mode=False,tr=NS(latest=camera),
           effort=object(),free_observation=lambda:True,grip_ready=lambda:True,confirmed_approach=False)
    arm.go_view=Mock(side_effect=lambda s:ap.route_to_view(s,q,cmd,cfg,.756))
    for i in range(22):
        clock.t=.14*i
        assert ap.try_approach(job,p,r,target(spec.angle+np.pi*(i%2)))
    assert 2<=arm.go_view.call_count<=6
    assert arm.go.call_count<=1
    if arm.go.called:
        options=arm.go.call_args.kwargs['options']
        assert all(not opt[3] and np.linalg.norm(opt[1]-p)<=9.01 for opt in options)
    assert job._blocked_view is not None
    clock.t+=1.
    new=target(spec.angle-np.deg2rad(5.))
    assert ap.try_approach(job,p,r,new)
    assert job._blocked_view is None and job.near

