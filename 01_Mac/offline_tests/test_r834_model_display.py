"""Independent display-only model and camera-latch tests. No devices."""

from dataclasses import replace
from types import SimpleNamespace as NS
from time import monotonic_ns

import numpy as np
import pytest

from r1_control.usbc.display_pose import DisplayPose, optical_pose
from r1_control.usbc.model_preview import MeasuredArm, Overview
from r1_control.usbc.pose_feed import PoseFeed
from test_r816_model import JOINTS, sample


def state(gap=8., aligning=True):
    s, shot=sample(gap)
    arm=MeasuredArm(monotonic_ns(),tuple(JOINTS),.04,1,False,aligning)
    return s,shot,arm


def at(s,ns,offset=0.,angle=0.):
    u=np.array([np.cos(angle),np.sin(angle),0.])
    center=s.target.center+np.array([offset,0.,0.])
    pose=replace(s.target,stamp=ns,center=center,long=u)
    return replace(s,target=pose,stamp=ns,distance=np.linalg.norm(s.tip-center))


def test_one_update_per_exposure_and_no_geometry_mutation():
    s,_,_=state()
    saved=s.target.center.copy(),s.tip.copy(),s.plug.copy()
    display=DisplayPose()
    display.observe(s)
    ns=s.stamp+33_000_000
    changed=at(s,ns,.25,.012)
    result=display.observe(changed)
    assert 0. < result.target.center[0] < .25
    assert 0. < result.target.long[1] < .012
    P=display.filter.p.copy()
    repeated=display.observe(at(s,ns,1.,.01))
    np.testing.assert_array_equal(repeated.target.center,result.target.center)
    np.testing.assert_array_equal(display.filter.p,P)
    assert display.observe(s) is None
    for current,old in zip((s.target.center,s.tip,s.plug),saved):
        np.testing.assert_array_equal(current,old)


def test_socket_axis_half_turn_and_real_relocation_reset():
    s,_,_=state()
    display=DisplayPose()
    display.observe(s)
    ns=s.stamp+33_000_000
    result=display.observe(at(s,ns,.02,np.pi-.003))
    assert result.target.long @ s.target.long>.999
    jumped=display.observe(at(s,ns+33_000_000,15.))
    assert display.relocated
    assert jumped.target.center[0]==pytest.approx(15.)


def test_same_frame_optical_input_can_only_update_supported_axes():
    s,_,_=state()
    relative=NS(stamp_ns=s.stamp,source="walls+sleeve",long_mm=.34,short_mm=-.21,
                gap_mm=1.,raw_mm=(0.,0.,8.))
    reading=replace(s,display_measurement=s.target,display_relative=relative)
    target=optical_pose(reading)
    np.testing.assert_allclose(target.center-s.target.center,[0.,.21,0.])
    relative.stamp_ns-=1
    assert optical_pose(reading) is s.target
    np.testing.assert_array_equal(s.tip-s.target.center,[0.,0.,8.])


@pytest.mark.parametrize("lost",["wrist","face","feedback_sample"])
def test_short_dropout_keeps_wrist_with_stale_mark_and_world_alternative(lost):
    s,shot,arm=state()
    display=Overview()
    out=display.fields(shot,s,arm,follow=True)
    assert out["modelWristCloseup"] and not out["modelWristHeld"]
    assert len(out["modelWorldPose"])==55 and len(out["modelPose"])==27
    if lost=="wrist":shot.wrist=None
    else:shot.wrist.ns+=240_000_000
    if lost=="face":shot.face=None
    now=replace(arm,stamp=monotonic_ns())
    view=display.fields(shot,None if lost!="face" else s,now,follow=True)
    assert view["modelWristCloseup"] and view["modelWristHeld"]
    assert not view["modelLive"] and not view["modelWorldLive"]
    assert view["modelWristStampNS"]==s.stamp
    assert "失测" in view["modelNote"]
    assert len(view["modelPose"])==27


def test_lost_target_never_carries_to_new_camera_or_after_expiry():
    s,shot,arm=state()
    display=Overview()
    display.fields(shot,s,arm)
    shot.wrist.ns=s.stamp+520_000_000
    packet=display.fields(shot,None,arm)
    assert not packet["modelWristCloseup"] and len(packet["modelPose"])==55
    shot.wrist.ns=s.stamp+530_000_000
    display.fields(shot,at(s,shot.wrist.ns),arm)
    shot.wrist.generation+=1
    assert not display.fields(shot,None,arm)["modelWristCloseup"]


def test_manual_world_gets_a_wrist_pose_when_available():
    s,shot,arm=state(40.,False)
    display=Overview()
    world=display.fields(shot,s,arm)
    assert not world["modelWristCloseup"]
    assert len(world["modelPose"])==55
    assert len(world["modelClosePose"])==27
    assert len(world["modelCloseMarks"])==8


def test_feedback_tick_updates_fingers_but_not_optical_kalman_covariance():
    s,shot,arm=state()
    view=Overview()
    a=view.fields(shot,s,arm,follow=True)
    P=view.display.filter.p.copy()
    q=JOINTS.copy()
    q[0]+=.15
    b=view.fields(shot,s,replace(arm,stamp=monotonic_ns(),q=tuple(q)),follow=True)
    assert b["modelWristStampNS"]==a["modelWristStampNS"]
    assert np.linalg.norm(np.subtract(a["modelPose"][:3],b["modelPose"][:3]))>.1
    np.testing.assert_array_equal(view.display.filter.p,P)


def test_display_epoch_cannot_reuse_old_world_observation():
    s,shot,_=state()
    shot.wrist.ns=monotonic_ns()
    s=at(s,shot.wrist.ns)
    channels=tuple(NS(q=v,stamp_ns=1000) for v in np.deg2rad(JOINTS))
    snap=NS(arm=channels,all_arm_ready=True,gripper_ready=True,gripper=NS(q=.04))
    controller=NS(_snapshot=snap,_stale_channels=[],_stop_unconfirmed=False,_gripper_wrap_offset=0.,
                  _gripper_active=True,config=NS(gripper=NS(closed_rad=0.,open_rad=1.)))
    holder=NS(arm=controller,cam=shot.cam,active_action="usbInsert",next_action="",kind="task",block=False,
              usb=NS(latest=shot,world_sample=s,pull_locked=False,occupied=False),model_epoch=0)
    feed=PoseFeed()
    assert feed.read(holder)["modelWristCloseup"]
    holder.model_epoch+=1
    for axis in channels:axis.stamp_ns+=1
    released=feed.read(holder)
    assert not released["modelWristCloseup"] and len(released["modelPose"])==55
    holder.cam=None
    assert feed.read(holder) is None and feed.owner is None

