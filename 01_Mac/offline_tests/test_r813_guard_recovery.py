"""Field-sized entry clearance and real load-direction regressions, without I/O."""
from collections import deque
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
import threading,time
import numpy as np
import pytest
import test_rt123_flow as flow
from hardware import StopRequest
from r1_control.usbc import insertion_guard as guard
from r1_control.usbc.geometry_usb import orientation,profile
from r1_control.usbc.seating import Contact


def state():
    return dict(joints=[dict(dq_rad_s=.012) for _ in range(7)],fault=None,j2_blocked=False,
                cartesian_trajectory_active=False,motion_active=False)


def window(cam,span,metal=None):
    now=time.monotonic_ns()
    return [NS(wrist=NS(ns=now-i*30_000_000,image=NS(shape=(1080,1920,3))),
               seat=Contact(now-i*30_000_000,926.,488.,span,.01,.79,.15,False,False,
                            visible_metal_px=metal,sleeve_quality=.93),
               face=NS(edge=np.array([[850.,612.],[850.+span,612.]]),measured_marks=2),
               cam=cam,live=lambda:True,held=None) for i in (2,1,0)]


def job_at(gap,second,lead,metal=None):
    p=np.array([0.,0.,75.+gap]);p2=np.array([0.,0.,75.+second])
    n=np.array([0.,0.,1.])
    cam=object()
    j=NS(arm=Mock(),d=NS(arm=object(),cam=cam),tr=NS(),cfg=profile(),baseline=None,
         contact_start=(p,n),contact_goal=None,contact_sent=False,engaged=False,
         hold_for_contact=False,stroke_stage=0,finishing=False,opened=False,
         contact_retries=0,precontact_retries=0,effort=NS(error=None),
         jaw=Mock(),log=Mock(),status=Mock(),mark=Mock(),progress=Mock(),history=deque(),fit=Mock(),
         check_held=lambda st:{},track_slip=Mock(),grip_ready=lambda:True,
         exposure_pose=lambda stamp,wait:np.zeros(7),reset_models=Mock())
    j.arm.read.return_value=state()
    j.arm.commanded_tip.side_effect=[p+np.array(lead),p2,p2]
    j.fresh=Mock(side_effect=window(cam,156.,metal)+window(cam,156.-(second-gap)*1.65,metal))
    j.pose=Mock(side_effect=[(np.zeros(7),x,orientation(0.)) for x in (p,p2)])
    return j


@pytest.fixture
def visible():
    t=NS(xyz=np.array([0.,0.,75.]))
    with patch('r1_control.usbc.geometry_usb.edge_target',return_value=t),\
         patch('r1_control.usbc.geometry_usb.register_edges',side_effect=lambda p,f,*a,**kw:f),\
         patch('r1_control.cartesian_pacing.hold_measured') as hold,\
         patch.object(guard,'watch_axis') as travel:
        yield t,hold,travel


def test_120347_old_reference_is_not_a_sideways_retreat(visible):
    face,hold,go=visible
    job=job_at(5.14,5.13,[5.051,0.,-1.031])
    guard.retry_after_contact(job,'对中规划连续未进展',precontact=True)
    go.assert_not_called();hold.assert_called_once_with(job.d.arm)
    assert job.target is face and job.near and not job.edge_mode
    assert job.contact_retries==0 and job.precontact_retries==1
    job.reset_models.assert_called_once()
    job.jaw.assert_not_called()
    assert job.contact_start is None and not job.engaged and not job.seats.samples


@pytest.mark.parametrize('failure',['stalled','moving','fault','joint','shifted','unpaired','unknown'])
def test_reanchor_cannot_bypass_fresh_external_checks(visible,failure):
    face,hold,go=visible
    j=job_at(5.14,6.2 if failure=='shifted' else 5.14,[5.1,0.,-1.])
    if failure=='stalled':j.arm.commanded_tip.side_effect=[np.array([5.1,0.,79.14])]*3
    if failure=='moving':j.arm.read.return_value['motion_active']=True
    if failure=='fault':j.arm.read.return_value['fault']='motor fault'
    if failure=='joint':j.arm.read.return_value['j2_blocked']=True
    if failure in ('unpaired','unknown'):
        j.fresh.side_effect=window(j.d.cam,156.)+[StopRequest('暂停')]
        if failure=='unpaired':j.exposure_pose=lambda stamp,wait:None
        else:j.grip_ready=lambda:False
    with pytest.raises((RuntimeError,StopRequest)):
        guard.retry_after_contact(j,'对中规划连续未进展',precontact=True)
    go.assert_not_called();j.jaw.assert_not_called()


def test_120415_already_clear_does_not_repeat_second_lift(visible):
    face,hold,go=visible
    j=job_at(2.917,8.46,[1.527,0.,-.657])
    guard.retry_after_contact(j,'对中规划连续未进展',precontact=True)
    go.assert_called_once()
    assert go.call_args.kwargs==dict(withdraw=True,retain=True)
    assert go.call_args.args[1][2]==pytest.approx(75.+2.917+5.5)
    hold.assert_not_called()
    assert j.target is face and j.contact_retries==0 and not j.engaged


@pytest.mark.parametrize("field",['engaged','contact_sent','hold_for_contact','partial_baseline',
                                  'contact_goal','stroke_stage','completion_sent','recheck_before_rim'])
def test_contact_or_unclear_state_never_uses_precontact_branch(visible,field):
    face,hold,go=visible
    j=job_at(2.,4.8,[0.,0.,0.],34.)
    setattr(j,field,True)
    with pytest.raises(RuntimeError,match='接触状态'):
        guard.retry_after_contact(j,'入口偏心',precontact=True)
    hold.assert_not_called();go.assert_not_called();j.jaw.assert_not_called()


@pytest.mark.parametrize('cause',['metal','wrong_cam','partial','short','obstructed','old','weak','inferred'])
def test_visible_exterior_is_a_current_three_view_measurement(cause):
    cam=object();shots=window(cam,158.,33.)
    assert guard._exterior_samples(shots,cam,time.monotonic_ns())
    s=shots[-1]
    if cause=='metal':s.seat=replace(s.seat,visible_metal_px=None)
    if cause=='wrong_cam':s.cam=object()
    if cause=='partial':s.seat=replace(s.seat,separation=.60)
    if cause=='short':s.seat=replace(s.seat,visible_metal_px=18.)
    if cause=='obstructed':s.seat=replace(s.seat,obstructed=True)
    if cause=='old':s.wrist.ns-=300_000_000
    if cause=='weak':s.seat=replace(s.seat,sleeve_quality=.45)
    if cause=='inferred':s.face.measured_marks=1
    assert not guard._exterior_samples(shots,cam,time.monotonic_ns())


def measured_trace(monkeypatch,load=.33):
    def projection(q,n,cfg):
        return np.array([0.,0.,q[0]]),np.eye(7)[0]*n[2]
    monkeypatch.setattr(guard,'tool_projection',projection)
    tau=np.eye(7)[0]*load
    return NS(lock=threading.Lock(),error=None,kin=NS(gravity_torque=lambda q:q*0.),
              samples=deque((10.-.01*i,np.zeros(7),tau.copy()) for i in range(35,0,-1)))


@pytest.mark.parametrize('failure',['static_positive','static_negative','missing','jump','creep','nonfinite'])
def test_loaded_or_moving_tip_cannot_be_the_new_zero(monkeypatch,failure):
    tr=measured_trace(monkeypatch,dict(static_positive=.91,static_negative=-.92).get(failure,.33))
    m=guard.StrokeMonitor(tr,[0.,0.,-1.],{},10.)
    if failure=='missing':tr.samples=deque(list(tr.samples)[-5:])
    if failure=='jump':tr.samples=deque(r for r in tr.samples if not 9.89<r[0]<9.97)
    if failure=='creep':tr.samples[-1][1][0]=.13
    if failure=='nonfinite':tr.samples[-1][2][1]=np.nan
    with pytest.raises(guard.Blocked):m.stationary_bias()


@pytest.mark.parametrize('direction',[-1.,1.])
def test_original_high_load_threshold_remains_in_both_directions(monkeypatch,direction):
    tr=measured_trace(monkeypatch)
    m=guard.StrokeMonitor(tr,[0.,0.,direction],{},10.)
    m.stationary_bias()
    assert m.bias[0]==pytest.approx(.33)
    for i in range(22):
        q=np.eye(7)[0]*(-direction*i*.03)
        tau=np.eye(7)[0]*(.33-direction*.86)
        tr.samples.append((10.+i*.01,q,tau))
    with pytest.raises(guard.Blocked,match='持续高阻力'):m.check(10.22)


def test_120329_shorter_bias_window_must_not_hide_actual_high_load(monkeypatch):
    tr=measured_trace(monkeypatch,.12)
    for t,_,tau in tr.samples:
        if t>=9.85:tau[0]=.13
    m=guard.StrokeMonitor(tr,[0.,0.,-1.],{},10.)
    m.stationary_bias()
    assert m.bias[0]==pytest.approx(.12)
    for i in range(21):
        tr.samples.append((10.+i*.01,np.eye(7)[0]*i*.04,np.eye(7)[0]*.971))
    with pytest.raises(guard.Blocked,match='持续高阻力'):m.check(10.21)


def test_precontact_lateral_guard_cannot_be_suppressed_by_axial_progress(monkeypatch):
    tr=measured_trace(monkeypatch,.12)
    monkeypatch.setattr(guard,'tool_projection',lambda q,n,cfg:(q[:3],np.eye(7)[2]))
    m=guard.StrokeMonitor(tr,[0.,0.,-1.],{},10.)
    m.stationary_bias()
    for i in range(18):
        tr.samples.append((10.+i*.01,np.array([.86 if i>=12 else 0.,0.,.04*i,0.,0.,0.,0.]),np.zeros(7)))
    with pytest.raises(guard.Blocked,match='退离时横向偏离'):m.check(10.18)


@pytest.mark.parametrize('a,b,gap',[(.717,.493,1.919),(-.485,.567,2.163),(-.174,.541,2.245)])
def test_real_offsets_short_lift_then_full_insertion_once(monkeypatch,a,b,gap):
    pose=flow.entry_pose
    monkeypatch.setattr(flow,'entry_pose',lambda cfg:pose(cfg,gap,-a,-b))
    sim=flow.SimClock(monkeypatch,'entry_repair')
    sim.usb.frames=10
    sim.job.free_bias=np.ones(7)*3. # stale reference from a different attempted stroke
    sim.run()
    log=sim.records;events=[x['event'] for x in log]
    assert events.count('alignment_recheck')==events.count('precontact_lift')==1
    assert events.count('precontact_reobserve')==1 and 'blocked_insert' not in events
    assert sim.job.contact_retries==0
    lift=[x for x in log if x['event']=='dispatch' and x['withdraw']]
    assert len(lift)==1 and lift[0]['axial_reference']
    assert next(x['actual_gap'] for x in log if x['event']=='withdraw_check')==pytest.approx(4.8,abs=.14)
    assert events.index('precontact_reobserve')<events.index('seat_confirmed')<events.index('released')
    assert len(sim.press_starts)==len(sim.grip_calls)==events.count('lifted')==1
    assert abs(sim.grip_calls[0][2]+5.5)<.14
    assert '_precontact_recover' not in sim.job.cfg
    sim.assert_rev123()


@pytest.mark.parametrize('incident',['pause','fault','resistance','lost_effort'])
def test_precontact_safety_in_closed_loop(monkeypatch,incident):
    pose=flow.entry_pose
    monkeypatch.setattr(flow,'entry_pose',lambda cfg:pose(cfg,2.163,.485,-.567))
    sim=flow.SimClock(monkeypatch,'guard_interrupt')
    sim.usb.frames=10
    tick=sim.tick
    def step():
        if sim.trace.stage=='withdraw' and sim.monotonic()-sim.stage_t0>.08:
            if incident=='pause':sim.cancel.set()
            elif incident=='fault':sim.bus.fault=True
            elif incident=='lost_effort':sim.trace.error='gap'
            else:
                _,j=flow.torque.tool_projection(sim.bus.q,np.array([0.,0.,1.]),sim.plug)
                sim.bus.reaction=1.05*j/np.linalg.norm(j)
        tick()
    sim.tick=step
    with pytest.raises((StopRequest,RuntimeError)) as exc:sim.run()
    assert not sim.press_starts
    assert any(x['event']=='precontact_lift' for x in sim.records)
    if incident=='resistance':assert '持续高阻力' in str(exc.value)
    if incident=='pause':assert isinstance(exc.value,StopRequest)
    if incident=='lost_effort':assert '反馈' in str(exc.value)
    assert '_precontact_recover' not in sim.job.cfg
    sim.assert_held()
