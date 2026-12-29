"""No hardware: locked grip, independent finger offset and exposure-time rendering."""
from dataclasses import replace
from types import SimpleNamespace as NS
from time import monotonic_ns
import numpy as np
import pytest

from r1_control.usbc import model_preview as render, world_model as wm
from r1_control.usbc.display_pose import jaw_side, place_in_jaws, optical_pose
from r1_control.usbc.geometry_usb import profile
from test_r816_model import sample,JOINTS


def sleeve(dx=3.):
    return NS(jaw_center_px=np.array([886.,439.]),jaw_left_px=np.array([836.,439.]),
              jaw_right_px=np.array([936.,439.]),jaw_confidence=.81,
              top=np.array([886.+dx,365.]),shoulder=np.array([886.+dx,475.]),
              shoulder_observed=True,bright_transition=False,confidence=.88,wall_rms_px=.22,
              support=24,width_px=34.)


@pytest.mark.parametrize("dx",[-5.,-1.,0.,2.,6.])
def test_eccentricity_comes_from_measured_two_finger_intersection(dx):
    s,_=sample()
    offset=jaw_side(sleeve(dx),profile())
    assert np.sign(offset)==np.sign(dx)
    assert offset==pytest.approx(.12*dx,abs=.09)
    previous=s.tip.copy(),s.pad.copy(),s.target.center.copy()
    new=place_in_jaws(s,offset)
    assert (new.tip-new.pad)@s.axes[:,1]==pytest.approx(offset)
    np.testing.assert_allclose(new.tip-new.target.center,s.tip-s.target.center,atol=1.e-9)
    np.testing.assert_array_equal(new.pad,s.pad)
    for a,b in zip((s.tip,s.pad,s.target.center),previous):np.testing.assert_array_equal(a,b)


@pytest.mark.parametrize("field,value",[("jaw_left_px",None),("jaw_right_px",None),
    ("jaw_confidence",.5),("bright_transition",True),("shoulder_observed",False),
    ("wall_rms_px",2.),("support",4)])
def test_absent_or_unreliable_side_is_not_fabricated(field,value):
    m=sleeve()
    setattr(m,field,value)
    assert jaw_side(m,profile()) is None


def test_locked_assembly_has_same_optical_stamp_and_world_frame():
    s,shot=sample()
    s=replace(s,display_lock=(s.stamp-1,.03),display_sleeve=sleeve(2.))
    q=JOINTS.copy()
    q[0]+=.8
    arm=render.MeasuredArm(monotonic_ns(),tuple(q),.03,1,False,True,True)
    out=render.Overview().fields(shot,s,arm,follow=True,wrist_q=JOINTS)
    assert out["modelExposureMatched"] and out["modelWristCloseup"]
    assert out["modelGripRegistered"] and out["modelWorldGripRegistered"]
    assert out["modelPadCentered"]
    assert out["modelWristStampNS"]==s.stamp
    a,b=np.asarray(out["modelPose"]),np.asarray(out["modelWorldPose"])
    np.testing.assert_allclose(a[:3],s.target.basis.T@(s.tip-s.target.center),atol=1e-6)
    np.testing.assert_allclose(a[:3],s.target.basis.T@(b[24:27]-b[27:30]),atol=2e-6)
    assert out["modelGripSideMM"]>0.


def test_no_grip_force_no_registration_no_assumed_centring():
    s,shot=sample()
    s=replace(s,display_lock=(s.stamp-1,.03),display_sleeve=sleeve())
    arm=render.MeasuredArm(monotonic_ns(),tuple(JOINTS),.03,1,False,True,False)
    out=render.Overview().fields(shot,s,arm,follow=True,wrist_q=JOINTS)
    assert not out["modelGripRegistered"]
    assert "未配准" in out["modelNote"]
    np.testing.assert_allclose(out["modelPose"][14:17],s.target.basis.T@(s.pad-s.target.center),atol=1e-6)


def test_current_obb_can_locate_socket_without_moving_measured_marks_or_depth():
    s,_=sample(13.)
    raw=(0.,0.,13.)
    observation=NS(stamp_ns=s.stamp,support=24,source="obb+model",raw_mm=raw,
                   long_mm=.78,short_mm=.24,gap_mm=13.)
    reading=replace(s,display_measurement=s.target,display_relative=observation)
    estimate=optical_pose(reading)
    np.testing.assert_allclose(estimate.basis.T@(s.tip-estimate.center),[.78,.24,13.],atol=1e-6)
    preview=render.Overview().display.observe(reading)
    before=s.marker_vectors+s.target.center
    after=preview.marker_vectors+preview.target.center
    np.testing.assert_allclose(before,after)
    observation.stamp_ns-=1
    assert optical_pose(reading) is s.target


def test_lock_change_never_blends_old_sleeve_length_into_new_one():
    s,shot=sample()
    view=render.Overview()
    arm=render.MeasuredArm(monotonic_ns(),tuple(JOINTS),.03,1,False,True,True)
    first=replace(s,display_lock=(s.stamp-10,.03),display_sleeve=sleeve())
    a=view.fields(shot,first,arm,follow=True)
    shot.wrist.ns+=33_000_000
    new=replace(s,stamp=shot.wrist.ns,target=replace(s.target,stamp=shot.wrist.ns),
                tip=s.tip+np.array([0.,0.,-1.9]),display_lock=(s.stamp+10,.03),display_sleeve=sleeve())
    b=view.fields(shot,new,replace(arm,stamp=monotonic_ns()),follow=True)
    assert a["modelPose"][2]-b["modelPose"][2]==pytest.approx(1.9)

