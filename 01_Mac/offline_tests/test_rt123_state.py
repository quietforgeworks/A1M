"""R8.10 regression of fresh evidence, progress, recovery and one-way release."""
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
from dataclasses import replace
import time
import numpy as np
import pytest

from r1_control.usbc import insertion_guard as guard
from r1_control.usbc.alignment import tool_rotation
from r1_control.usbc.geometry_usb import profile, Target
from r1_control.usbc.tasks import Insert, Replan
from r1_control.usbc.seating import Contact, SeatHistory, recent_three, relative_seat
from r1_control.usbc.precision import ApproachProgress
from r1_control.usbc.search import approach_options, approach_rate


def make(gap=2.5):
    j=Insert.__new__(Insert)
    j.cfg=profile()
    j.target=Target(np.array([[-10.,-16,74],[10,-16,74],[-10,16,74],[10,16,74],[0,0,74]]),True)
    r=tool_rotation(j.target,np.eye(3),j.cfg)
    j.pose=lambda:(np.zeros(7),np.array([0.,0.,74.+gap]),r)
    j.arm=Mock();j.status=Mock();j.jaw=Mock();j.log=Mock()
    j.d=NS(cancel=Mock(),arm=Mock())
    j.contact_start=j.contact_goal=None
    j.contact_sent=j.finishing=j.engaged=j.opened=j.near=False
    j.pair_misses=j.stroke_stage=0
    j.previous_residual=j.visual_goal=j.baseline=None
    j.planar_shift=np.zeros(3)
    j.tr=NS()
    j.seats=SeatHistory()
    j.progress=ApproachProgress()
    j.edge_mode=True
    refresh(j)
    return j


def refresh(j,*,seated=False,dt=0):
    now=time.monotonic_ns()-dt
    for i in (2,1,0):
        j.seats.add(Contact(now-i*30_000_000,926.,472.,174. if seated else 165.,
                            .01,.53 if seated else .75,.07 if seated else .15,seated,False))


def baseline(gap=2.5):
    return (np.array([0.,0.,74.+gap]),np.eye(3),np.array([0.,0.,74.]),
            np.pi/2,np.array([0.,0.,1.]))


def good_grip(**changes):
    return {"gripper":dict(dict(active=True,mode=1,opening=.035,
                                goal_opening=.035,speed_percent=100),**changes)}


@pytest.mark.parametrize("change",[
    {"active":False},{"mode":0},{"opening":.4},{"goal_opening":.4},
    {"opening":np.nan},{"speed_percent":0},{"fault":"timeout"},{"error_code":1},
])
def test_grip_interlocks(change):
    j=make()
    assert j.check_held(good_grip())["active"]
    with pytest.raises(RuntimeError):j.check_held(good_grip(**change))
    assert not j.jaw.called


def test_exposure_pose_requires_real_bracket():
    j=make()
    j.effort=NS(error=None,pose_at=Mock(return_value=None))
    assert j.exposure_pose(900,np.ones(7)) is None
    j.effort.pose_at.side_effect=[None,None,np.arange(7.)]
    assert np.array_equal(j.exposure_pose(901,np.ones(7),wait=True),np.arange(7.))
    assert j.d.cancel.wait.call_count==2
    j.effort.error="lost"
    with pytest.raises(RuntimeError,match="反馈"):j.exposure_pose(902,np.ones(7))


def test_recent_window_rejects_stale_future_and_duplicates():
    j=make();s=list(j.seats.samples)
    t=s[-1].stamp
    assert recent_three(s,t)
    assert not recent_three(s,t+250_000_000)
    assert not recent_three(s,t-1)
    assert not recent_three([s[1],s[1],s[2]],t)
    assert not recent_three(s[:2]+[replace(s[-1],shadow=np.nan)],t)
    j.seats.add(None)
    j.seats.add(s[-1])
    assert not j.seats.samples


def test_seating_follows_new_motion_and_has_recent_visible_history():
    j=make()
    j.seats=SeatHistory();refresh(j,dt=350_000_000)
    j.baseline=baseline();j.engaged=True;j.stroke_stage=2
    j.stroke_ended()
    refresh(j,seated=True)
    stamp=j.seats.samples[-1].stamp
    tip=np.array([0.,0.,68.5])
    assert not j.verify_seat(tip,j.target,stamp)
    j.after_stroke_ns=stamp-100_000_000
    assert j.verify_seat(tip,j.target,stamp)
    assert not j.verify_seat(tip,j.target,stamp+1)
    assert not j.seats.confirmed(stamp+300_000_000)
    j.effort=NS(error=None)
    j.last_effort=dict(status="unavailable")
    assert not j.verify_seat(tip,j.target,stamp)
    j.last_effort=dict(status="measured",max_gap_ms=46.)
    assert not j.verify_seat(tip,j.target,stamp)
    j.last_effort=dict(status="measured",max_gap_ms=20.)
    assert j.verify_seat(tip,j.target,stamp)
    j.seats.open_stamp=stamp+1
    assert not j.verify_seat(tip,j.target,stamp)


@pytest.mark.parametrize("depth,face_dx,face_dz,ok",[
    (5.5,0.,0.,True),(1.,0.,0.,False),(4.8,0.,0.,False),
    (5.5,1.1,0.,False),(5.5,0.,-.9,False),(6.5,0.,0.,False)
])
def test_partial_seating_is_relative_not_raw_motor_travel(depth,face_dx,face_dz,ok):
    face=NS(xyz=np.array([face_dx,0.,74.+face_dz]),angle=np.pi/2)
    assert relative_seat(baseline(-.2),np.array([0.,0.,74.-depth]),face,5.5,partial=True)[0]==ok


def test_partial_advance_obeys_existing_penetration():
    j=make(-4.8)
    j.seats=SeatHistory()
    j.seats.open_stamp=time.monotonic_ns()-300_000_000
    for i in (3,2,1):
        j.seats.add(Contact(time.monotonic_ns()-i*30_000_000,926.,472.,168.,.006,.60,.13,False,False))
    assert not j.advance()
    assert j.contact_sent and j.partial_baseline is not None
    assert j.arm.go.call_args.args[0][2]==pytest.approx(68.5)
    assert not j.advance()
    assert j.arm.go.call_count==1


def test_no_stale_second_press():
    j=make(-2.0)
    j.engaged=True;j.stroke_stage=1;j.baseline=baseline()
    j.seats=SeatHistory();refresh(j,dt=700_000_000)
    assert not j.advance()
    assert not j.arm.go.called


def test_no_repeat_advance_after_stalled_axis():
    j=make(5.)
    with patch("r1_control.usbc.tasks.retry_after_contact") as retry:
        for _ in range(6):j.align(2.5)
        assert j.axis_no_motion==2 and j.arm.go.call_count==2
        retry.assert_called_once_with(j,"入口前轴向进度停滞",precontact=True)


def test_no_motion_on_unverified_near_target():
    j=make(1.8);j.edge_mode=False
    assert not j.align(2.5)
    j.arm.go.assert_not_called()


def test_release_failure_freezes_jaw_without_second_open_or_lift():
    j=make()
    j.jaw.side_effect=Replan("interrupted")
    j.begin_finish()
    with pytest.raises(Replan):j.finish()
    with pytest.raises(RuntimeError,match="指令已发送"):j.finish()
    j.d.arm.freeze_opening.assert_called_once()
    j.jaw.assert_called_once_with(40)
    j.arm.go.assert_not_called()
    with pytest.raises(RuntimeError,match="禁止"):guard.retry_after_contact(j,"never")


def test_false_opening_receipt_blocks_lift():
    j=make();j.jaw.return_value=dict(outcome="OPENING_REACHED",gripper=dict(opening=.07))
    j.begin_finish()
    with pytest.raises(RuntimeError):j.finish()
    assert not j.opened and not j.arm.go.called


def test_lift_without_motion_cannot_loop_or_report_success():
    j=make()
    j.jaw.return_value=dict(outcome="OPENING_REACHED",gripper=dict(opening=.4))
    j.begin_finish()
    for _ in range(3):assert not j.finish()
    with pytest.raises(RuntimeError,match="未进展"):j.finish()
    j.jaw.assert_called_once_with(40)
    assert j.arm.go.call_count==3
    assert all(event.args[0]!="lifted" for event in j.log.call_args_list)


def test_expired_windows_before_commit_cannot_dispatch():
    j=make()
    j.effort=NS(error=None)
    j.engaged=True
    j.seats=SeatHistory();refresh(j,dt=400_000_000)
    original=j.arm.watch
    j.arm.go.side_effect=lambda *a,**k:j.arm.watch()
    with patch.object(guard,"StrokeMonitor"):
        with pytest.raises(Replan) as exc:
            guard.watch_axis(j,np.zeros(3),np.eye(3),np.array([0.,0.,1.]),.25)
    assert not exc.value.dispatched
    assert j.arm.watch is original


def test_angular_and_short_edge_stall_not_confused_with_progress():
    j=make(3.1);p=j.pose()[1]
    def go(lateral,angle=0.):
        return j.progress.observe(p,j.target.xyz,p,3.,lateral,j.seats.samples,angle=angle)
    assert [go(x) for x in (.9,.75,.6,.45)]==[False]*4
    assert [go(.26) for _ in range(4)]==[False,False,False,True]
    j.progress.clear()
    assert [go(.1,1.4) for _ in range(4)][-1]


@pytest.mark.parametrize("turning",[True,False])
def test_free_approach_has_a_smooth_monotone_distance_envelope(turning):
    gaps=np.linspace(-1.,70.,7101)
    rates=np.array([approach_rate(g,turning) for g in gaps])
    assert np.all(np.diff(rates)>=-1.e-12)
    assert rates[gaps<=10].max()==.6
    assert rates.max()==(1.55 if turning else 1.28)
    for x in (10,18,30,44):
        before,at,after=[approach_rate(x+d,turning) for d in (-1.e-4,0,1.e-4)]
        assert max(abs(at-before),abs(after-at))<1.e-11
    for bad in (np.nan,np.inf):
        with pytest.raises(ValueError):approach_rate(bad,turning)


def test_only_nearly_coaxial_verified_far_port_uses_merged_approach():
    j=make(38.)
    _,p,r=j.pose()
    def h(point,confirmed):
        return approach_options(j.target,point,r,j.cfg,2.5,confirmed=confirmed)[0][1][2]-74.
    assert h(p,False)>6.
    assert h(p,True)==pytest.approx(6.)
    assert h(p+np.array([2.,0.,0.]),True)>6.
    j.target.slot=False
    assert h(p,True)>6.
    assert h(np.array([.26,0.,79.]),True)>=4.2-1.e-8


@pytest.mark.parametrize("flag",["near","engaged","finishing","contact_sent","hold_for_contact"])
def test_no_recenter_when_near_or_committed(flag):
    j=make(40.)
    setattr(j,flag,True)
    with patch("r1_control.usbc.tasks.recenter_if_needed") as recenter:
        assert not j.recenter(None,*j.pose())
        recenter.assert_not_called()


def test_recenter_clears_transient_admission():
    j=make(40.)
    j.approach_sample=object();j.entry_stamp=123;j.axis_no_motion=1
    with patch("r1_control.usbc.tasks.recenter_if_needed",return_value=True):
        assert j.recenter(None,*j.pose())
    assert not j.seats.samples and not j.edge_mode and j.entry_stamp is None
    assert j.approach_sample is None and j.axis_no_motion==0



def make_retreat():
    from collections import deque
    from r1_control.usbc.geometry_usb import orientation
    j=NS(arm=Mock(),d=NS(arm=Mock()),log=Mock(),status=Mock(),mark=Mock(),
         effort=NS(error=None),cfg=profile(),contact_retries=0,tr=NS(),
         progress=Mock(),history=deque(),fit=Mock(),target=object(),jaw=Mock(),
         baseline=(np.array([0.,0.,76.]),None,np.array([0.,0.,75.]),0.,np.array([0.,0.,1.])))
    def shots(span):
        now=time.monotonic_ns()
        return [NS(wrist=NS(ns=now-i*30_000_000,image=NS(shape=(1080,1920,3))),
                   seat=Contact(now-i*30_000_000,928.,477.,span,.01,.71,.16,False,False),
                   face=NS(edge=object())) for i in (3,2,1)]
    j.fresh=Mock(side_effect=shots(164.)+shots(164.)+shots(160.)+shots(160.))
    def pose(z):return np.zeros(7),np.array([0.,0.,z]),orientation(0)
    j.pose=Mock(side_effect=[pose(z) for z in [76.,76.,78.5,87.5]])
    return j


@pytest.mark.parametrize("sent",[None,False,True])
def test_retreat_may_replan_only_before_commit(sent):
    j=make_retreat()
    exc=Replan("上次指令未确认")
    exc.dispatched=sent
    with patch("r1_control.cartesian_pacing.hold_measured"),patch(
            "r1_control.usbc.geometry_usb.edge_target",
            return_value=NS(xyz=np.array([0.,0.,75.]))),patch.object(
                guard,"watch_axis",side_effect=[exc,None,None]) as go:
        if sent is False:
            guard.retry_after_contact(j,"阻力")
            assert go.call_count==3
            np.testing.assert_allclose(go.call_args_list[0].args[1],go.call_args_list[1].args[1])
            assert j.contact_retries==1
        else:
            with pytest.raises(RuntimeError,match="上次指令未确认"):
                guard.retry_after_contact(j,"阻力")
            assert go.call_count==1
            assert j.log.call_args.args[0]=="withdraw_interrupted"
    j.jaw.assert_not_called()


def test_hard_feedback_fault_cannot_be_treated_as_recoverable_view_change():
    j=make_retreat()
    j.effort.error="fault"
    with patch("r1_control.cartesian_pacing.hold_measured"),patch.object(guard,"watch_axis") as go:
        with pytest.raises(RuntimeError,match="接触反馈不可用"):
            guard.retry_after_contact(j,"阻力")
        assert not go.called and not j.jaw.called


def test_no_blind_lift_when_target_lost_close_to_rim():
    for gap,near in ((1.1,True),(3.9,True),(4.1,False)):
        j=make(gap)
        j.near=True
        assert bool(j.wait_near_rim()) is near


def test_incomplete_and_nonfinite_pre_stroke_samples_are_rejected():
    import threading
    trace=NS(lock=threading.Lock(),kin=NS(gravity_torque=lambda q:np.zeros(7)),error=None)
    stamps=[.80,.81,.82,.83,.94,.95,.96,.97]
    trace.samples=[(t,np.zeros(7),np.zeros(8)) for t in stamps]
    with pytest.raises(guard.Blocked,match="反馈"):guard.StrokeMonitor(trace,[0,0,1],{},1.)
    trace.samples.append((.98,np.zeros(7),np.zeros(8)))
    guard.StrokeMonitor(trace,[0,0,1],{},1.)
    trace.samples[-1][1][1]=np.nan
    with pytest.raises(guard.Blocked,match="反馈"):guard.StrokeMonitor(trace,[0,0,1],{},1.)


def test_weak_target_cannot_enter_geometry_or_alignment():
    j=make(45.)
    j.arm.read.return_value=good_grip()
    j.fresh=Mock(return_value=NS(face=NS(recenter_only=True),wrist=NS(
        ns=time.monotonic_ns(),image=NS(shape=(1080,1920,3))),point=None,scene=None))
    j.target=j.anchor=None
    j.pending_view=False;j.observing=False
    with patch("r1_control.usbc.tasks.Target.observe") as solve,patch(
            "r1_control.usbc.tasks.recenter_if_needed",return_value=False) as recenter:
        j.locate()
        recenter.assert_called_once()
        solve.assert_not_called()
        assert j.target is None and not j.arm.go.called


def test_third_frame_gets_recenter_chance_before_precise_fit():
    j=make(50.)
    j.misses=0
    j.fresh=Mock(side_effect=[NS(face=NS(recenter_only=True),
            wrist=NS(ns=time.monotonic_ns()-i*30_000_000)) for i in (3,2,1)])
    with patch("r1_control.usbc.tasks.Target.observe") as solve,patch(
            "r1_control.usbc.tasks.recenter_if_needed",return_value=True) as recenter,patch.object(
            j.target,"predict",return_value=None):
        assert not j.refine()
        recenter.assert_called_once()
        solve.assert_not_called()
        assert not j.arm.go.called and not j.seats.samples


def test_contact_review_timeout_never_results_in_another_press():
    j=make()
    j.contact_review_since=time.monotonic()-3.1
    with patch("r1_control.cartesian_pacing.hold_measured") as hold:
        j.review_wait("端面观测不足")
        j.review_wait("仍看不清")
        hold.assert_called_once()
    assert not j.arm.go.called and not j.jaw.called


def engagement_case(depth=2.2,*,shift=0.,hidden=False,shortened=14.,peak=.12,tail=.04,age=0):
    j=make(-depth)
    n=time.monotonic_ns()
    frames=[Contact(n-age-i*40_000_000,926.,472.,169.,.015,.68,.115,hidden,False,
                    visible_metal_px=33.-shortened) for i in (2,1,0)]
    t=baseline()
    _,p,r=j.pose()
    summary=dict(status="measured",samples=60,max_gap_ms=10.,peak_nm=peak,tail_nm=tail)
    ref=dict(span=160.,ratio=.82,shadow_px=33.,metal_px=33.)
    return guard.engagement(t,p+[shift,0.,0.],r,j.target,j.cfg,frames,ref,summary,n,n-500_000_000)


def test_captured_is_not_interchangeable_with_outside_or_unknown():
    assert engagement_case()[0]=='captured'
    assert engagement_case(depth=-.8,shortened=0.)[0]=='outside'
    for kwargs in (dict(peak=.85),dict(tail=.48),dict(age=350_000_000),dict(hidden=True),
                   dict(shift=.30),dict(depth=.05),dict(shortened=0.),dict(depth=5.2)):
        assert engagement_case(**kwargs)[0]=='unknown'


@pytest.mark.parametrize("gap,ok",[(3.,False),(6.,False),(7.,True),(30.,True)])
def test_matched_motion_frames_never_authorize_entry(monkeypatch,gap,ok):
    from collections import deque
    j=make(gap);j.motion_frames=deque(maxlen=3)
    j.arm.dispatched=True;j.effort=NS()
    j.d.cam=NS();j.misses=0
    p=j.pose()[1]
    monkeypatch.setattr("r1_control.usbc.tasks.tip_pose",lambda q,cfg:(p,None))
    now=time.monotonic_ns()
    for i in (3,2,1):
        s=NS(cam=j.d.cam,wrist=NS(ns=now-i*30_000_000),face=NS(),seat=None)
        j.keep_motion_frame(s,np.zeros(7),j.target)
    j.tr.latest=s
    observations=j.ready_observations(p)
    assert len(observations)==(3 if ok else 0)
    assert j.ready_observations(p)==()


@pytest.mark.parametrize("reason",["contact","stale","newer","camera","weak","entry"])
def test_motion_window_cannot_cross_evidence_boundaries(monkeypatch,reason):
    from collections import deque
    j=make(12.);j.motion_frames=deque(maxlen=3)
    j.arm.dispatched=True;j.effort=NS()
    j.d.cam=NS();j.misses=0
    p=j.pose()[1]
    monkeypatch.setattr("r1_control.usbc.tasks.tip_pose",lambda q,cfg:(p,None))
    now=time.monotonic_ns()-(180_000_000 if reason=="stale" else 0)
    for i in (3,2,1):
        s=NS(cam=j.d.cam,wrist=NS(ns=now-i*30_000_000),
             face=NS(recenter_only=reason=="weak" and i==1),seat=None)
        j.keep_motion_frame(s,np.zeros(7),j.target)
    j.tr.latest=s
    if reason=="contact":j.engaged=True
    if reason=="camera":j.d.cam=NS()
    if reason=="entry":j.entry_stamp=now
    if reason=="newer":j.tr.latest=NS(cam=j.d.cam,wrist=NS(ns=now))
    assert not j.ready_observations(p)


def test_clear_flight_tolerates_only_a_short_camera_outage():
    from collections import deque
    j=make(40.);j.tr.latest=None;j.arm.clear_flight=True;j.arm.dispatched=True
    j.arm.read.return_value=good_grip()
    j.motion_frames=deque();j.camera_outage=None
    with patch("r1_control.usbc.tasks.qdeg",return_value=np.zeros(7)),patch(
            "r1_control.usbc.tasks.tip_pose",return_value=(j.pose()[1],None)):
        j.watch()
        j.camera_outage-=.26
        with pytest.raises(Replan):j.watch()
        j.camera_outage=None
        j.engaged=True
        with pytest.raises(Replan):j.watch()


def test_free_update_is_cumulative_and_contact_geometry_is_frozen():
    from collections import deque
    from r1_control.usbc.slip import SlipTracker,Slip
    j=make()
    j.slip_tracker=SlipTracker()
    j.grip_slip=Slip('shift',.5,.1,.96,stamp_ns=time.monotonic_ns())
    j.motion_frames=deque()
    j.grip_origin=np.array([149.,.8])
    j.slip_mm=np.array([.5,.1])
    for _ in range(4):
        assert j.apply_grip([])
        assert j.cfg['tip_mm']==pytest.approx(149.5)
        assert j.cfg['tip_side_mm']==pytest.approx(.9)
    j.freeze_grip()
    j.engaged=True
    j.slip_mm=np.array([.9,.25])
    assert j.apply_grip([])
    assert j.cfg['tip_mm']==pytest.approx(149.5)
    np.testing.assert_allclose(j.corrected_tip(np.zeros(3),np.eye(3)),[.4,.15,0.])


def test_inflight_shift_never_mutates_pending_geometry():
    from r1_control.usbc.slip import Slip
    from r1_control.usbc.tasks import GripChanged
    j=make();j.slip_tracker=Mock()
    j.grip_slip=Slip('stable',stamp_ns=1)
    j.slip_log_ns=0
    j.slip_tracker.update.return_value=Slip('shift',.5,0.,.95,stamp_ns=2)
    j.frozen_slip=j.motion_slip=np.zeros(2);j.frozen_angle=0.
    j.arm.dispatched=True
    old=j.cfg.copy()
    with pytest.raises(GripChanged):j.track_slip(None,None,moving=True)
    assert j.cfg==old and not j.jaw.called
    j.slip_tracker.update.return_value=Slip('lost',stamp_ns=3)
    with pytest.raises(RuntimeError,match='失去'):j.track_slip(None,None,moving=True)
