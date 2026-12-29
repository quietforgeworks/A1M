"""Pure geometry and in-memory R10.3 precontact observations."""
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from r1_control.usbc import entry_recovery as recovery
from r1_control.usbc.alignment import axes
from r1_control.usbc.approach_servo import height_request
from r1_control.usbc.cartesian import Replan
from r1_control.usbc.cartesian_guidance import CartesianGuidance
from r1_control.usbc.slip import Slip
from test_r816_model import target


def test_actual_oblique_low_approach_is_not_a_blind_descending_move():
    t=target()
    minimum=recovery.standoff(10.987,-9.577,3.84,np.radians(27.406),np.radians(11.08))
    assert minimum>=10.987
    opt=[(0.,t.xyz+[0.,0.,9.],np.eye(3),False)]
    new=recovery.constrained_options(opt,t,minimum)
    assert (new[0][1]-t.xyz)@axes(t)[:,2]>=minimum
    assert opt[0][1][2]==pytest.approx(t.xyz[2]+9.)


def test_sharp_release_of_old_xy_preload_is_not_an_entry_instruction():
    p=np.array([0.,0.,5.01]);n=np.array([0.,0.,1.])
    cmd=p+[2.32,-.6,-.4]
    mode,goal=height_request(p,cmd,np.zeros(3),n,settle_only=True)
    assert mode=="settle"
    assert np.linalg.norm(goal-cmd)<=.550001 and goal[2]>=cmd[2]
    assert np.linalg.norm(goal-p)<np.linalg.norm(cmd-p)
    assert height_request(p,p,np.zeros(3),n,settle_only=True) is None
    assert height_request(p,np.array([2.,0.,1.]),np.zeros(3),n,settle_only=True) is None


def job():
    t=target();c=object()
    frame=NS(ns=1_000_000_000,age=.04,generation=3,image=None)
    shot=NS(cam=c,wrist=frame,live=lambda:True,occupied=False,held=None,seat=None,contact_occluded=False)
    state=dict(joints=[{"dq_rad_s":0.} for i in range(7)],motion_active=False,cartesian_trajectory_active=False)
    return NS(single_stroke=True,cfg={"_servo_entry":True,"face_z_mm":74.},
              occupied=False,engaged=False,contact_sent=False,finishing=False,effort=NS(error=None),edge_mode=True,
              free_observation=lambda:True,d=NS(cam=c),tr=NS(latest=shot,prediction=None),fixed_grip=NS(generation=3),
              pose=lambda:(None,t.xyz+np.array([0.,0.,2.5]),np.eye(3)),log=Mock(),check_held=Mock(),
              motion_frames=[],seats=NS(samples=[]),fit=NS(clear=Mock()),_entry_views=(shot,),
              clock=NS(monotonic_ns=lambda:frame.ns+50_000_000),grip_ready=lambda:True,status=Mock(),target=t,
              arm=NS(dispatched=True,read=lambda:state,commanded_tip=lambda:t.xyz+[0.,0.,10.9],poll=Mock()))


def test_current_flight_vetoes_unplanned_advance_or_hand():
    h=job()
    with pytest.raises(Replan):recovery.check_flight(h,h.target,3.65)
    h.tr.latest.contact_occluded=True
    with pytest.raises(Replan):recovery.check_flight(h,h.target,1.)
    h.engaged=True
    recovery.check_flight(h,h.target,3.65)  # original contact observer owns a real stroke


def test_confirmed_free_offset_consumes_one_review_then_requires_new_alignment(monkeypatch):
    h=job();g=CartesianGuidance()
    g._rise_for_plane=Mock(return_value=True)
    monkeypatch.setattr(recovery,"clear_windows",lambda *args:True)
    p=h.target.xyz+[8.,-4.,10.98]
    h.arm.commanded_tip=lambda:p.copy()
    args=(g,h,h.target,p,np.eye(3),10.98,8.,-4.,.48,.19,1_050_000_000)
    assert recovery.reobserve_angled(*args)
    g._rise_for_plane.assert_called_once()
    goal=g._rise_for_plane.call_args.args[1]
    np.testing.assert_array_equal(goal[:2],p[:2])
    assert goal[2]>p[2]
    assert recovery.reobserve_angled(*args)
    g._rise_for_plane.assert_called_once()
    assert not recovery.reobserve_angled(*args[:6],.12,.04,.002,.003,args[-1])
    g.reset_target()
    assert g.outside_view is None


@pytest.mark.parametrize("bad",["occluded","unloaded_required","paused","stale","other_camera"])
def test_clear_window_never_comes_from_missing_support(bad):
    h=job();g=CartesianGuidance()
    g._rise_for_plane=Mock()
    if bad=="occluded":h.tr.latest.contact_occluded=True
    if bad=="unloaded_required":h.effort.error="load"
    if bad=="paused":h.free_observation=lambda:False
    if bad=="stale":h.tr.latest.wrist.age=1.
    if bad=="other_camera":h.tr.latest.cam=object()
    recovery.reobserve_angled(g,h,h.target,h.target.xyz+[0.,0.,10.9],np.eye(3),10.9,8.,-4.,.48,.19,1_050_000_000)
    g._rise_for_plane.assert_not_called()


def test_unknown_measurement_does_not_override_true_loss():
    h=job();w=recovery.GripWindow()
    for value in ("lost","slip","shift"):
        s=Slip(value,stamp_ns=h.tr.latest.wrist.ns)
        assert w.observe(h,h.tr.latest,{},s,h.clock.monotonic_ns()) is s
        h.tr.latest.wrist.ns+=35_000_000

