from collections import deque
from types import SimpleNamespace as Ns
from unittest.mock import Mock
import threading,time
import numpy as np
import pytest
from r1_control.usbc.precision import stable_axis,damp_reversal,ApproachProgress
from r1_control.usbc.alignment import tool_rotation
from r1_control.usbc.geometry_usb import Target,profile
from r1_control.usbc.seating import Contact,SeatHistory
from r1_control.usbc.tasks import Insert,Replan
from r1_control.usbc.torque import EffortTrace
from r1_control.usbc.tracking import Tracker

def make(gap=5.,age=0.,side=.006):
    j=Insert.__new__(Insert)
    j.cfg=profile();j.progress=ApproachProgress()
    j.target=Target(np.array([[-10.,-16,74],[10,-16,74],[-10,16,74],[10,16,74],[0,0,74]]),False)
    r=tool_rotation(j.target,np.eye(3),j.cfg)
    j.pose=lambda:(None,np.array([.05,.03,74.+gap]),r)
    j.arm=Mock();j.log=j.status=j.jaw=Mock()
    j.contact_start=None;j.contact_goal=None;j.contact_sent=False;j.stroke_stage=0;j.finishing=False
    j.previous_residual=None;j.visual_goal=None;j.planar_shift=np.zeros(3)
    j.edge_mode=True;j.engaged=False;j.opened=False;j.tr=Ns()
    j.seats=SeatHistory()
    now=time.monotonic_ns()-int(age*1e9)
    for i in (2,1,0):
        j.seats.add(Contact(now-i*45000000,930.,468.,157.,side,.87,.15,False,False))
    return j

def test_stable_corridor_requires_near_recheck():
    j=make()
    assert not j.advance()
    j.arm.go.assert_not_called()
    assert not j.advance()
    j.arm.go.assert_called_once()
    xyz,r,rate=j.arm.go.call_args.args
    np.testing.assert_allclose(xyz,[.05,.03,76.5])
    assert rate==.25 and j.stroke_stage==0 and not j.engaged
    j.advance()
    j.arm.go.assert_called_once()

def test_last_segment_does_not_push_again():
    j=make(2.,age=.12)
    j.advance()
    j.arm.go.assert_not_called()
    # The short-gap path now needs a second independent exposure group.
    now=time.monotonic_ns()
    for i in (3,2,1):
        j.seats.add(Contact(now-i*30000000,930.,468.,157.,.006,.87,.15,False,False))
    j.advance()
    assert j.stroke_stage==2
    j.advance()
    j.arm.go.assert_called_once()

@pytest.mark.parametrize("age,side",[(.45,.01),(0,.15)])
def test_no_shortcut_for_stale_or_offset(age,side):
    j=make(age=age,side=side)
    assert not stable_axis(j.seats.samples,time.monotonic_ns())
    j.advance()
    assert j.stroke_stage==0

def test_jaw_ack_then_one_way_lift():
    j=make()
    j.log=Mock();j.status=Mock();j.jaw=Mock(return_value={'outcome':'OPENING_REACHED','gripper':{'opening':.4}})
    j.begin_finish()
    j.arm.go.side_effect=[Replan(),None]
    with pytest.raises(Replan):j.advance()
    assert not j.advance()
    j.jaw.assert_called_once_with(40)
    np.testing.assert_allclose(j.arm.go.call_args.kwargs['options'][0][1],[.05,.03,124])

def test_no_lift_without_ack():
    j=make();j.jaw=Mock(return_value={'outcome':'GRIPPER_PAUSED'})
    j.begin_finish()
    with pytest.raises(RuntimeError):j.advance()
    j.arm.go.assert_not_called()

def test_pose_pairing():
    t=EffortTrace.__new__(EffortTrace)
    t.lock=threading.Lock()
    t.samples=deque([(1.,np.zeros(7),None),(1.02,np.ones(7),None),(1.2,np.ones(7),None)])
    np.testing.assert_allclose(t.pose_at(1010000000),np.degrees(.5))
    assert t.pose_at(1100000000) is None and t.pose_at(1220000000) is None

def test_no_duplicate_exposure():
    x=Tracker();cam=object()
    x.latest=Ns(cam=cam,wrist=Ns(ns=4),live=lambda:True)
    assert x.next_after(cam,3) is x.latest
    assert x.next_after(cam,4) is None

def test_reversing():
    p=np.array([2.,0,0])
    assert damp_reversal(p,-p)<1 and damp_reversal(p,p)==1

def test_stagnation_only_when_clear():
    j=make()
    p=np.array([0.,0.,79.])
    def check(g):return j.progress.observe(p,j.target.xyz,p+1,g,1.,j.seats.samples)
    assert [check(5) for _ in range(4)]==[False,False,False,True]
    assert all(check(.5) is False for _ in range(10))
    assert [check(5) for _ in range(4)][-1] is None

def test_load_break_requires_motion_and_freshness():
    from r1_control.usbc.torque import synchronized_unload
    t=np.arange(0.,.5,.01)
    z=np.where(t<.24,74.,71.6)
    s=np.where(t<.24,.9,.6)
    assert synchronized_unload(t,z,s) is not None
    assert synchronized_unload(t,z,np.ones_like(s)) is None
    assert synchronized_unload(t,np.ones_like(z),s) is None
    assert synchronized_unload(t[::8],z[::8],s[::8]) is None

@pytest.mark.parametrize('case', ['aligned','slide','stale','no_drop','no_travel','unseated','covered','wrong_angle','no_entry'])
def test_relative_release(case):
    from r1_control.usbc.seating import seated_after_settling
    h=SeatHistory()
    if case!='no_entry':h.add(Contact(1000000000,928,476,167,.01,.68,.17,False,False))
    for stamp in (1600000000,1700000000,1800000000):
        h.add(Contact(stamp,928,476,173,.004,.547 if case=='unseated' else .537,.064,True,case=='covered'))
    baseline=(np.array([0,0,75.3]),np.eye(3),np.array([0,0,75.]),0,np.array([0.,0.,1.]))
    t=Ns(xyz=np.array([.8,-3.5,75.2]),angle=.3 if case=='wrong_angle' else .019)
    tip=np.array([.2,0 if case=='slide' else -3.3,74 if case=='no_travel' else 71.6])
    e=dict(status='measured',load_break=dict(start_s=1.2,end_s=1.4,drop_nm=.01 if case=='no_drop' else .35,travel_mm=2.4))
    assert seated_after_settling(h,baseline,tip,t,e,4000000000 if case=='stale' else 1820000000)==(case=='aligned')

def test_reordered_confirmations_do_not_count():
    from r1_control.usbc.tracking import Consensus
    c=Consensus(2,5)
    p=np.array([200.,300.])
    assert c.add(p,101) is None
    assert c.add(p,100) is None
    np.testing.assert_array_equal(c.add(p,102),p)
    assert c.add(p,102) is None
    assert c.add(p,500000103) is None

def test_loss_resets_prediction_and_caches():
    from r1_control.usbc.tracking import Snapshot
    cam=Ns(pair_now=lambda:None,wrist_now=lambda:None)
    tr=Tracker();tr.prediction=object()
    tr.latest=Snapshot(cam,Ns(ns=101),Ns(ns=102),None,None,None)
    tr.wrist_track.add(np.array([100.,100.]),102)
    tr.housing.seen=101
    result=tr.step(cam)
    assert not result.live() and tr.prediction is None
    assert not tr.wrist_track.window and not tr.housing.seen

def test_outlier_filter_retains_latest():
    from r1_control.usbc.precision import consistent_pair
    a=np.array([[820.,540.],[995.,540.]])
    np.testing.assert_allclose(consistent_pair([a,a+.2,a+.1]),a+.1)
    assert consistent_pair([a,a,a+10]) is None

@pytest.mark.parametrize('gap,flag',[(3.,False),(5.,True),(8.,True),(12.,True)])
def test_alignment_eligibility_with_flip_backup(gap,flag):
    j=make(gap)
    q,p,r=j.pose();p[0]=.7;j.pose=lambda:(q,p,r)
    assert not j.align(2.5)
    assert bool(j.arm.go.call_args.kwargs['free_alignment'])==flag

def test_continuous_reference_before_stroke():
    from unittest.mock import patch
    j=make()
    j.d=Ns(arm=object())
    j.previous_residual=np.array([1.,0.,0.])
    j.arm.commanded_tip.return_value=j.pose()[1]+np.array([3.7,0,0])
    with patch('r1_control.cartesian_pacing.hold_measured') as hold:
        assert not j.advance()
        assert not j.advance()
        hold.assert_not_called()
    j.arm.go.assert_called_once()
    assert not j.engaged and j.arm.go.call_args.kwargs["axial"] is not None

def test_axial_reference_oblique():
    from r1_control.usbc.cartesian import axial_reference
    n=np.array([.052,.055,.997]);n/=np.linalg.norm(n)
    p=np.array([-49.93,-304.04,84.71])
    c=p+np.array([1.,-3.4,.7])
    dest=axial_reference(p,c,p-n*8,n)
    assert abs((dest-p)@n+8)<1e-8
    assert np.linalg.norm(np.cross(dest-c,n))<1e-8

def test_reversal_keeps_command_continuity():
    from r1_control.usbc.precision import planar_increment
    lead=np.array([3.3,-.8,0])
    e=np.array([-.42,.12,0])
    step=planar_increment(lead,e,-e)+e-lead
    assert 0<step@e<e@e and np.linalg.norm(step)<.3

def test_low_gap_sticky_feedback_with_changing_commands():
    j=make(3.3)
    p=j.pose()[1]
    assert [j.progress.observe(p,j.target.xyz,p+i,3.3,.82,j.seats.samples) for i in range(4)]==[False,False,False,True]

def test_camera_and_geometry_near_threshold():
    from r1_control.usbc.precision import observed_across
    j=make(2.45,side=-.006)
    def fuse(b):return observed_across(b,2.45,.005,.002,j.seats.samples,19.5,time.monotonic_ns())
    assert .10<fuse(.29)<.18
    assert fuse(.8)==.8
    j.seats=make(2.45,side=.065).seats
    assert fuse(.29)==.29
    j.seats=make(2.45,age=1.).seats
    assert fuse(.29)==.29

def test_turn_and_branch_choice():
    from r1_control.usbc.cartesian import route_score
    from r1_control.usbc.search import approach_rate
    assert approach_rate(38,True)>approach_rate(22,True)>approach_rate(11,False)
    assert approach_rate(4,True)==.6
    assert route_score(35,np.ones(7)*12,1.,True)<route_score(22,np.array([103,0,0,0,0,0,0]),8.,True)

def test_off_axis_visible_plug_can_leave_stiction():
    j=make(4.4,side=-.25)
    from dataclasses import replace
    a=[replace(s,separation=.625,shadow=.18) for s in j.seats.samples]
    p=j.pose()[1]
    assert [j.progress.observe(p,j.target.xyz,p+i,4.4,7.,a) for i in range(4)][-1]
    assert not j.progress.observe(p,j.target.xyz,p,1.,7.,a)
