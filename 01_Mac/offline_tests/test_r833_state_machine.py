"""Integration boundaries: one fixed tool per grasp, one current view per update."""
from dataclasses import replace
from types import SimpleNamespace as NS
import numpy as np
import pytest
from r1_control.usbc import tasks, mating
from r1_control.usbc.fixed_grip import FixedGrip,projected_lip
from r1_control.usbc.insertion_guard import _retreat_frame,LostRetreatView
from r1_control.usbc.slip import Slip
from r1_control.cartesian_micro import approach_reference,planar

N=np.array([0.,0.,1.])
A=np.array([0.,0.,4.2])
G=dict(active=True,mode=1,opening=.028,tau_nm=-.4,goal_opening=.01)
CFG=dict(tip_mm=154.2,tip_side_mm=-2.4,tip_cross_mm=4.7,_plug_tilt_deg=.38,_fixed_tip=True)
def fixture():
    w=NS(ns=2_000_000_000,generation=1,age=.05)
    s=NS(wrist=w,cam=object(),sleeve=None,seat=None)
    job=tasks.Insert.__new__(tasks.Insert)
    job.cfg=CFG.copy()
    job.single_stroke=True
    job.engaged=job.finishing=job.near=job.contact_sent=job.hold_for_contact=False
    job.contact_start=job.baseline=None
    job.grip_slip=Slip('stable',stamp_ns=w.ns,confidence=.91)
    job.slip_tracker=NS(update=lambda s,g:replace(job.grip_slip,stamp_ns=s.wrist.ns),pending_reason=None)
    job.slip_log_ns=0
    job.arm=NS(dispatched=False)
    job.fixed_grip=FixedGrip.capture(s,G,job.cfg)
    job.log=lambda *a,**kw:None
    job.motion_slip=job.slip_mm=np.zeros(2)
    return job,s

def test_glare_does_not_change_transform_or_create_a_new_seat(monkeypatch):
    j,s=fixture()
    monkeypatch.setattr(tasks,'time',NS(monotonic_ns=lambda:s.wrist.ns+20_000_000))
    original=j.fixed_grip
    j.last_confirmed_grip=(j.grip_slip,(s.cam,1),G['opening'])
    for dt in (80_000_000,150_000_000,500_000_000):
        s.wrist.ns+=dt
        j.slip_tracker.update=lambda s,g:Slip('unknown',stamp_ns=s.wrist.ns)
        j.track_slip(s,G,moving=True)
        assert j.apply_grip([np.array([151.,-1.])]*3)
        assert j.cfg==CFG and j.fixed_grip is original and s.seat is None
    assert not j.grip_ready()
    j.slip_tracker.update=lambda s,g:Slip('stable',stamp_ns=s.wrist.ns,confidence=.85)
    s.wrist.ns+=40_000_000
    j.track_slip(s,G,moving=True)
    assert j.grip_ready() and j.fixed_grip is original
    j.frozen_slip=np.array([.12,-.2])
    np.testing.assert_array_equal(j.corrected_tip(A,np.eye(3)),A)

@pytest.mark.parametrize('cause',['generation','camera','opening','released','fault','torque'])
def test_reference_never_survives_a_changed_grip(cause):
    j,s=fixture()
    g=G.copy()
    if cause=='generation':s.wrist.generation+=1
    if cause=='camera':s.cam=object()
    if cause=='opening':g['opening']+=.02
    if cause=='released':g['goal_opening']=.40
    if cause=='fault':g['fault']=True
    if cause=='torque':g['tau_nm']=0.
    with pytest.raises(tasks.GripChanged):j.track_slip(s,g,moving=True)
    assert j.fixed_grip is None and '_fixed_tip' not in j.cfg and not j.grip_ready()

def test_old_frame_does_not_discard_lock_or_refresh_reading():
    j,s=fixture()
    before=j.grip_slip
    s.wrist.ns-=33_000_000
    j.track_slip(s,G,moving=True)
    assert j.grip_slip is before and j.fixed_grip is not None

def test_slip_invalidates_lock_until_reacquisition():
    j,s=fixture()
    s.wrist.ns+=30_000_000
    j.slip_tracker.update=lambda s,g:Slip('slip',stamp_ns=s.wrist.ns,axial_mm=2.2)
    with pytest.raises(tasks.Replan):j.track_slip(s,G,moving=True)
    assert j.fixed_grip is None and not j.grip_ready() and '_fixed_tip' not in j.cfg
    s.wrist.ns+=30_000_000
    j.slip_tracker.update=lambda s,g:Slip('stable',stamp_ns=s.wrist.ns,confidence=.98)
    j.track_slip(s,G,moving=True)
    assert not j.grip_ready()

@pytest.mark.parametrize('value',[(0.,13.,4.),(18.,13.,30.),(2.,13.,80.),(2.,np.nan,30.)])
def test_short_grip_projection_rejects_unrelated_paint(value):
    h=NS(paired_group='short',blend=.0,jaw=np.array([899.,452.]),sleeve=np.array([6.,35.,0.,-83.]))
    assert projected_lip(h,value) is None
    assert projected_lip(h,[2.,13.,30.]) is not None
    h.paired_group='long'
    assert projected_lip(h,[2.,13.,30.]) is None

@pytest.mark.parametrize('axis',[0.,.3,1.1,-1.1,1.8,3.14])
def test_unexecuted_alignment_is_not_repeated_or_reversed(axis):
    direction=np.array([np.cos(axis),np.sin(axis),0.])
    target=.52*direction
    cmd=A+.5*direction
    for _ in range(12):
        cmd=approach_reference(A,cmd,cmd+.5*direction,target,N)
        assert .0<float((cmd-A)@direction)<.9
        assert cmd[2]==A[2]
    np.testing.assert_allclose(cmd,A+.78*direction,atol=1.e-9)

def test_preexisting_three_mm_lead_is_reduced_without_descent_or_mode_switch():
    p=np.array([47.61,-290.03,79.54])
    goal=p+[.56,.286,-3.34]
    command=p+[1.67,2.35,-.09]
    candidate=command+[.38,.194,-.1]
    result=approach_reference(p,command,candidate,goal,N)
    assert np.linalg.norm(planar(result-p,N))<np.linalg.norm(planar(command-p,N))
    assert np.linalg.norm(command-result)<=.3200001
    assert result[2]>=command[2]-1.e-9
    assert np.all((result-p)[:2]>.0)

def test_correction_is_identity_on_an_ordinary_move_or_close_to_contact():
    target=np.array([.52,.23,.0])
    cmd=A+[0.,.05,0.]
    wanted=A+[.45,.23,-.35]
    assert approach_reference(A,cmd,wanted,target,N) is wanted
    assert approach_reference(A,A+[2.,3.,0.],wanted,target+[0.,0.,3.],N) is wanted

def test_withdrawal_uses_actual_snapshot_but_does_not_require_fresh_tip():
    j,s=fixture()
    log=[]
    j.log_view=lambda e,v,**d:log.append((e,v,d))
    s.live=lambda:True
    s.face=NS(measured_marks=2)
    s.held=None
    s.seat=NS(stamp=s.wrist.ns,hidden=False,obstructed=False,seated=False)
    _retreat_frame(j,s,s.wrist.ns+40_000_000)
    assert not log
    s.seat.obstructed=True
    with pytest.raises(LostRetreatView):_retreat_frame(j,s,s.wrist.ns+40_000_000)
    assert log[0][1] is s and log[0][2]['stamp']==s.wrist.ns
    assert log[0][2]['reason']=='obstruction'

@pytest.mark.parametrize('conflict',['ready','hidden','obstruction','engaged','stale','fit','occupied'])
def test_servo_estimate_has_no_contact_or_entry_authority(conflict):
    j,s=fixture()
    j.relative_reading=NS(stamp_ns=s.wrist.ns,source='rim')
    j.relative_servo=NS(steer=lambda *args:pytest.fail('unexpected correction'))
    j.grip_ready=lambda:True
    j.edge_mode=True
    j.effort=NS(error=None)
    seat=NS(stamp=s.wrist.ns,obstructed=False,hidden=False,seated=False,entering=False)
    j.seats=NS(samples=[seat])
    j.axis_eligible=conflict=='ready'
    j.prepare_tweak=conflict=='fit'
    j.occupied=conflict=='occupied'
    j.engaged=conflict=='engaged'
    if conflict=='stale':seat.stamp+=1
    seat.hidden=conflict=='hidden'
    seat.obstructed=conflict=='obstruction'
    assert mating.optical_steering(j,.4,.2,3.2,s.wrist.ns+40_000_000)==(.4,.2)
