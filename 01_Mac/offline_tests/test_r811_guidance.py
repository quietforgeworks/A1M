"""R8.11 end-to-end integration of motion, approach and SDK frame guards."""
import math
import numpy as np
from types import SimpleNamespace as NS
from unittest.mock import Mock
import pytest

from test_rt123_native import host,Clock,Operator,rev123_startup,NEAR,EXT,Q
from r1_control.usbc.geometry_usb import profile,tip_pose
from r1_control.usbc.approach_pose import ViewGoal,route_to_view,route_clear
from r1_control.usbc.scene_guidance import SceneHint,guide,guided_views,coarse_world,scene_hint
from r1_control.usbc.cartesian import plan,tool_frame,Cartesian
from r1_control.usbc.global_motion import Forecast
from r1_control.usbc.departure import verify_departure,start_window
from r1_control.rev123 import make_core,GRAVITY_RAMP_S
from r1_control.usbc.geometry_usb import project
from hardware import StopRequest
from transfer import OBS

NS0=32_000_000_000
def observation(age=.15,sigma=4.,confidence=.65,measured=False,source='coast'):
    f=Forecast(np.array([380.,324.]),np.array([18.,0.]),confidence,sigma,
        NS0-int(age*1e9),NS0,measured,source,np.array([0.,1.]),.95,())
    return NS(forecast=f,scene=NS(age=.01,ns=NS0),
              point=f.xy.copy() if measured else None,held=None,seat=None)

def job_at_height():
    return NS(cfg=profile(),occupied=False,engaged=False,finishing=False,contact_sent=False,
        hold_for_contact=False,contact_start=None,baseline=None,arm=NS(go=Mock(),observation_only=False),
        log=Mock(),status=Mock(),pending_view=False,search=0,near=False)

@pytest.mark.parametrize('measured',[False,True])
def test_coarse_move_is_above_the_port(measured):
    j=job_at_height()
    s=observation(measured=measured)
    tip,R=tip_pose(Q,j.cfg)
    p=np.array([0.,-318.,165.])
    assert guide(j,s,p,R,NS0+10_000_000)
    j.arm.go.assert_called_once()
    for cost,pt,r,free in j.arm.go.call_args.kwargs['options']:
        assert free and pt[2]>=j.cfg['face_z_mm']+40
    assert not j.arm.observation_only
    if not measured:
        assert guide(j,s,p,R,NS0+25_000_000)
        assert j.arm.go.call_count==1 and s.point is None
    assert not hasattr(j,'target')

@pytest.mark.parametrize('field',['engaged','contact_sent','finishing','hold_for_contact','baseline','contact_start'])
def test_forecast_never_redirects_in_contact(field):
    j=job_at_height();setattr(j,field,True)
    assert not guide(j,observation(),np.array([0.,-318.,170.]),np.eye(3),NS0+20_000_000)
    j.arm.go.assert_not_called()

@pytest.mark.parametrize('old,bad,low',[(1.4,2,.9),(.1,25,.95),(.1,5,.18)])
def test_stale_or_uncertain_does_not_guide(old,bad,low):
    assert scene_hint(observation(old,bad,low),profile(),NS0+20_000_000) is None

def test_weak_forecast_cannot_turn_wrist():
    s=observation(measured=False)
    assert scene_hint(s,profile(),NS0+20_000_000).angle is None
    assert scene_hint(observation(measured=True),profile(),NS0+20_000_000).angle is not None

def test_drift_registered_for_observation_only():
    cfg=profile()
    residuals=[]
    for uv,xy in [([380.,324.],[42.1,-291.5]),([387.,332.],[55.57,-313.93]),
                  ([378.,312.],[45.98,-260.48]),([348.,315.],[-9.58,-264.88]),([384.,328.],[49.83,-292.34])]:
        expected=np.array(xy)
        raw=np.linalg.norm(coarse_world(uv,dict(cfg,coarse_offset_px=[0.,0.]))[:2]-expected)
        corrected=np.linalg.norm(coarse_world(uv,cfg)[:2]-expected)
        assert corrected<raw
        residuals.append(corrected)
    assert max(residuals)<13.

@pytest.mark.parametrize('pose',[NEAR,EXT])
def test_sdk_activation_does_not_apply_camera_limits_and_first_observation_is_possible(pose,monkeypatch):
    a,b=host(pose);clock=Clock(a,b);monkeypatch.setattr(rev123_startup,'time',clock)
    op=Operator(a);op.activate(recover=True)
    assert op.startup_receipt['samples']>10
    assert op.startup_receipt['gravity_ramp_s']==.02
    assert a._rt.params['sdk_limit_margin']==pytest.approx(.02)
    assert a._rt.params['sdk_recovery_margin']==pytest.approx(.2)
    cfg=profile()
    state=op.feedback(grip=True)[0]
    assert start_window(state,a,cfg)=='observing'
    q=np.degrees(b.q);p,r=tip_pose(q,cfg)
    hint=SceneHint(np.array([380.,324.]),np.array([42.,-290.,74.]),True,0.,.15,None,1,'port',1.)
    found=None
    for _,target,R,_ in guided_views(hint,cfg,p,r,0)[:10]:
        from r1_control.usbc.cartesian import Unreachable
        try:found=plan(q,q,target,R,cfg,.756,True,departure_opening=.4)
        except Unreachable:continue
        if found is not None:break
    assert found is not None and found.departing and found.lowest_tip>107.
    assert a.start_cartesian_trajectory(found)
    clock.sleep(found.duration+.5)
    assert a.mode.value=='cartesian' and not a._rt.allow_departure
    assert start_window(op.feedback(grip=True)[0],a,cfg) is None
    np.testing.assert_allclose(b.q,found.goal,atol=1.e-7)

def test_disallow_motion_further_out():
    q=np.stack([NEAR,NEAR.copy(),Q])
    q[1,5]-=1.
    with pytest.raises(RuntimeError):verify_departure(q,.10)

@pytest.mark.parametrize('name,q,center,yaw',[
 ('105839',[-1.21278,65.6866,17.71984,37.66997,-17.7909,-14.4769,-20.52678],[61.68,-283.20,74.],1.500631),
 ('105903',[-1.94489,80.92076,26.04266,57.72031,-30.98143,-35.19303,-42.65656],[62.96,-286.65,80.63],1.508278)])
def test_vertical_reach_from_recorded_seed(name,q,center,yaw):
    cfg=dict(profile(),tip_mm=144.0992,tip_side_mm=.83818,_live_face=center)
    q=np.asarray(q)
    spec=ViewGoal(np.array(center),np.array([0.,0.,1.]),yaw,18.,5.5,'upright_observation')
    path,h,R,candidates=route_to_view(spec,q,q,cfg,.756)
    assert candidates>0 and path.lowest_tip>cfg['face_z_mm']+6.
    assert route_clear(path,spec,cfg,tool_frame(cfg))
    assert np.all(path.peaks<=path.limits+1.e-7)
    p,rot=tip_pose(np.degrees(path.goal),cfg)
    np.testing.assert_allclose(p,h,atol=.04)
    assert np.dot(p-spec.center,spec.normal)>17.9
    assert path.kind.endswith('/arc') and path.duration<6.

@pytest.mark.parametrize('case',['expired','late','good','revoked','lost_monitor'])
def test_hardware_loop_cannot_consume_unconfirmed_axial_tail(case):
    arm,bus=host(Q);clock=Clock(arm,bus);arm.set_mode('cartesian');clock.sleep(.7)
    q=np.degrees(bus.q)
    cfg=profile();p,r=tip_pose(q,cfg)
    n=-r[:,0]
    gate=NS(gap_mm=5.,command_gap_mm=5.,allow_entry=False,crossed=False,heartbeat_s=clock.monotonic())
    cfg['_rolling_gate']=gate
    route=plan(q,q,p-10.5*n,r,cfg,.14,axial=n)
    assert arm.start_cartesian_trajectory(route)
    dist=[]
    for i in range(400):
        if case not in ('expired','lost_monitor') or (case=='lost_monitor' and i<105):
            gate.heartbeat_s=clock.monotonic()
        if case in ('good','lost_monitor'):gate.allow_entry=i>20
        if case=='revoked':gate.allow_entry=10<i<42
        clock.sleep(.01)
        tip,_=tip_pose(np.degrees(bus.q),cfg)
        dist.append((p-tip)@n)
        if not arm.state_dict()['motion_active']:break
    if case=='good':assert max(dist)==pytest.approx(10.5,abs=.03)
    else:
        assert route.entry_rejected is not None and not bus.revoke
        if case!='lost_monitor':assert max(dist)<3.501
        else:assert max(dist)<10.
        q_stop=bus.q.copy();clock.sleep(.4)
        np.testing.assert_allclose(q_stop,bus.q,atol=1e-9)
