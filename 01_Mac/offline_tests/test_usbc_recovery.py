import time
from collections import deque
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
import numpy as np
import pytest
from r1_control.usbc.insertion_guard import (Blocked,resistance,retreat_visible,entry_axes,
    entry_frames,retry_after_contact,relative_motion,watch_axis,StrokeMonitor)
from r1_control.usbc.seating import Contact
from r1_control.usbc.geometry_usb import profile,orientation
from r1_control.usbc.cartesian import Replan

@pytest.mark.parametrize('values,valid',[
    ((-.53,.25,.98,.26,.22),False),((.42,.07,1.04,.42,1.11),False),
    ((-.17,-.17,1.01,.09,.69),True),((0.,0.,-.1,0.,0.),False)])
def test_recorded_entries(values,valid):
    a,b,z,y,t=values
    assert bool(entry_axes(a,b,z,np.deg2rad(y),np.deg2rad(t)))==valid

def test_guard_checks_load_with_travel():
    t=np.arange(18)*.012
    assert resistance(t,np.full(18,.6),t*4) is None
    assert resistance(t,np.full(18,.6),t*.1)
    assert resistance(t,np.full(18,.91),t*4)
    assert resistance(t,np.zeros(18),t*0) is None
    assert resistance(t,np.r_[np.zeros(17),1.5],t*0) is None
    assert resistance(t,np.full(18,np.nan),t*0)

def test_shared_drift():
    base=(np.array([-46.92,-309.27,76.63]),None,np.array([-46.76,-309.09,75.62]),0.,np.array([0.,0.,1.]))
    target=NS(xyz=np.array([-46.07,-312.39,76.14]),angle=0.)
    assert relative_motion(base,np.array([-46.86,-312.4,74.93]),target)[0]
    assert not relative_motion(base,base[0],target)[0]

def make_shots(span,hidden=False):
    now=time.monotonic_ns()
    return [NS(wrist=NS(ns=now-i*30000000,image=NS(shape=(1080,1920,3))),
               seat=Contact(now-i*30000000,928,477,span,.01,.71,.16,hidden,False),
               face=NS(edge=object())) for i in (3,2,1)]

def recovery_job():
    arm=Mock();job=NS(arm=arm,d=NS(arm=object()),baseline=(np.array([0,0,76]),None,
        np.array([0,0,75]),0,np.array([0.,0.,1.])),effort=NS(error=None),cfg=profile(),
        contact_retries=0,log=Mock(),status=Mock(),mark=Mock(),progress=Mock(),tr=NS(),
        history=deque(),fit=Mock(),target=object(),jaw=Mock())
    job.pose=Mock(side_effect=[(np.zeros(7),np.array([0.,0.,z]),orientation(0)) for z in [76.,78.5,87.5]])
    job.fresh=Mock(side_effect=make_shots(164)+make_shots(160))
    return job

def test_withdraw_before_reacquisition():
    j=recovery_job()
    with patch('r1_control.cartesian_pacing.hold_measured'),patch('r1_control.usbc.geometry_usb.edge_target',return_value=NS(xyz=np.array([0.,0.,75.]))),patch('r1_control.usbc.insertion_guard.watch_axis') as go:
        retry_after_contact(j,'受力但轴向无进展')
        assert [x.args[1].tolist() for x in go.call_args_list]==[[0.,0.,78.5],[0.,0.,87.5]]
    assert j.target is None and j.baseline is None and not j.engaged
    assert j.contact_retries==1
    j.jaw.assert_not_called()

@pytest.mark.parametrize('why',['follows','hidden','retry_limit','no_feedback','interrupted'])
def test_no_blind_pull(why):
    j=recovery_job()
    if why=='hidden':j.fresh=Mock(side_effect=make_shots(164,True))
    if why=='retry_limit':j.contact_retries=2
    if why=='no_feedback':j.effort.error='missing'
    with patch('r1_control.cartesian_pacing.hold_measured'),patch('r1_control.usbc.geometry_usb.edge_target',side_effect=[NS(xyz=np.array([0,0,75.])),NS(xyz=np.array([0,0,77.5]))]),patch('r1_control.usbc.insertion_guard.watch_axis') as go:
        if why=='interrupted':go.side_effect=Replan()
        with pytest.raises(RuntimeError):retry_after_contact(j,'受阻')
        assert go.call_count==(1 if why in ('follows','interrupted') else 0)
    j.jaw.assert_not_called()

def test_stale_entry():
    shots=make_shots(163)
    samples=[s.seat for s in shots]
    assert entry_frames(samples,time.monotonic_ns())
    assert not entry_frames(samples,time.monotonic_ns()+10**9)
    assert not entry_frames(samples[:2]+[samples[1]],time.monotonic_ns())

def test_feed_only_after_measured_entry():
    from r1_control.usbc.insertion_guard import finishing_rate
    t=time.monotonic_ns()
    samples=[Contact(t-i*40000000,928,477,168,.01,.59,.13,False,False) for i in (3,2,1)]
    good=dict(status='measured',samples=32,max_gap_ms=16,peak_nm=.34,tail_nm=.15,axial_travel_mm=1.3)
    assert finishing_rate(.25,1.,2.,samples,good,t)==pytest.approx(.28)
    for fault in (dict(peak_nm=.6),dict(tail_nm=.45),dict(load_break=True),dict(max_gap_ms=65),dict(status='unavailable')):
        assert finishing_rate(.25,1.,2.,samples,dict(good,**fault),t)==.25
    assert finishing_rate(.25,.1,2.,samples,good,t)==.25
    assert finishing_rate(.25,1.,2.,samples,good,t+10**9)==.25

def test_shifted_then_stable_and_tiny_retreat():
    j=recovery_job()
    j.pose=Mock(side_effect=[(np.zeros(7),np.array([0.,0.,z]),orientation(0)) for z in [76.,76.2,78.,87.]])
    j.fresh=Mock(side_effect=make_shots(164,True)[:1]+make_shots(164)+make_shots(164)+make_shots(160))
    with patch('r1_control.cartesian_pacing.hold_measured'),patch('r1_control.usbc.geometry_usb.edge_target',return_value=NS(xyz=np.array([3.,0.,75.]))),patch('r1_control.usbc.insertion_guard.watch_axis') as go:
        retry_after_contact(j,'端面移动')
        assert [x.args[1].tolist() for x in go.call_args_list]==[[0.,0.,78.5],[0.,0.,80.],[0.,0.,87.]]
    assert j.target is None
    j.jaw.assert_not_called()

def test_unpressed_offset_lifts_without_releasing_reference():
    j=recovery_job()
    j.baseline=None;j.engaged=j.contact_sent=False;j.stroke_stage=0
    j.contact_start=(np.array([0.,0.,76.]),np.array([0.,0.,1.]))
    j.arm.commanded_tip.return_value=np.array([1.8,-.5,76.3])
    with patch('r1_control.cartesian_pacing.hold_measured') as hold,patch('r1_control.usbc.geometry_usb.edge_target',return_value=NS(xyz=np.array([0.,0.,75.]))),patch('r1_control.usbc.insertion_guard.watch_axis') as go:
        retry_after_contact(j,'入口偏心',precontact=True)
        assert go.call_args_list[0].args[1][2]==81.5
        assert go.call_args_list[0].kwargs['retain']
        hold.assert_not_called()
        assert j.target is None and j.contact_retries==0

def test_unpressed_but_following_still_stops():
    j=recovery_job()
    j.baseline=None;j.engaged=j.contact_sent=False;j.stroke_stage=0
    j.contact_start=(np.array([0.,0.,76.]),np.array([0.,0.,1.]))
    j.arm.commanded_tip.return_value=np.array([0.,0.,76.])
    with patch('r1_control.usbc.geometry_usb.edge_target',side_effect=[NS(xyz=np.array([0,0,75.])),NS(xyz=np.array([0,0,77.5]))]),patch('r1_control.usbc.insertion_guard.watch_axis') as go:
        with pytest.raises(RuntimeError,match='随动'):
            retry_after_contact(j,'入口偏心',precontact=True)
        assert go.call_count==1

def test_total_separation_when_second_lift_undertravels():
    j=recovery_job();j.baseline=None;j.engaged=j.contact_sent=False;j.stroke_stage=0
    j.contact_start=(np.array([0.,0.,78.]),np.array([0.,0.,1.]))
    j.arm.commanded_tip.return_value=np.array([0.,0.,78.])
    j.pose=Mock(side_effect=[(np.zeros(7),np.array([0.,0.,z]),orientation(0)) for z in [78.,80.36,82.96,82.96]])
    j.fresh=Mock(side_effect=make_shots(168)+make_shots(165.4)+make_shots(161.))
    with patch('r1_control.usbc.geometry_usb.edge_target',return_value=NS(xyz=np.array([0.,0.,75.]))),patch('r1_control.usbc.insertion_guard.watch_axis') as go:
        retry_after_contact(j,'近场跟随停滞',precontact=True)
    assert go.call_count==2 and j.target is None
    j.jaw.assert_not_called()

def test_skin_color_veto_local_only():
    from r1_control.usbc.vision import skin_on_target,housing_valid
    frame=np.full((480,640,3),203,np.uint8)
    frame[298:321,340:375]=[73,115,184]
    assert skin_on_target(frame[301:309,350:361])
    assert not housing_valid(frame,[350,305])
    assert housing_valid(frame,[315,305])
