"""Offline pixel geometry, frame ownership and return-to-hold regressions."""
from types import SimpleNamespace as NS
from dataclasses import replace
import threading,time
from unittest.mock import Mock
import numpy as np
import pytest
import cv2 as cv
from r1_control import desktop_bridge as bridge, camera_tour as tour
from r1_control.usbc.camera_map import CameraMap
from r1_control.usbc.tracking import Tracker
from r1_control.usbc import wrist_lens
from hardware import Pair,Frame
from transfer import CAM
import wrist


def _wrist(dx=0.,mount=0):
    k=wrist.K.copy()
    k[:2]*=3
    k[0,2]+=dx
    return dict(K=k.tolist(),D=wrist.D.reshape(-1).tolist(),mount=mount,size=[1920,1080],
                validRadius=.91,space="wrist_pipeline")


def _scene(w,dx=0.):
    k=CAM.K.copy()
    k[:2]*=w/640.
    k[:2,2]+=.5*(w/640.-1.)
    k[0,2]+=dx
    return dict(K=k.tolist(),D=[0.]*5,mount=0,size=[w,3*w//4],
                validRadius=.82,space="scene_native" if w>640 else "scene_pipeline")


def _sensor(w,h):
    return np.broadcast_to(np.arange(w,dtype=np.uint8)[None,:,None],(h,w,3)).copy()


def test_reprojection_checks_every_region_within_measured_rays():
    record=_wrist(dx=4.1)
    record["K"][1][1]+=6.
    record["D"]=[.048,-.053,.0006,-.0007,0.]
    mp=CameraMap({"wrist":record})
    m1,m2=cv.convertMaps(*mp.maps["wrist"],cv.CV_32FC1)
    rng=np.random.default_rng(102)
    pts=rng.integers([410,125],[1440,975],size=(420,2))
    k=np.array(_wrist()["K"])
    xy=wrist_lens.rays(pts,k,wrist.D)
    selected=np.linalg.norm(xy,axis=1)<.81
    x,y=pts[selected].T
    expect=cv.projectPoints(np.c_[xy[selected],np.ones(len(x))],np.zeros(3),np.zeros(3),
                            np.array(record["K"]),np.array(record["D"]))[0].reshape(-1,2)
    assert np.max(np.linalg.norm(np.c_[m1[y,x],m2[y,x]]-expect,axis=1))<.024
    assert (m1[0,0],m2[0,0],m1[-1,-1],m2[-1,-1])==(0,0,1919,1079)


@pytest.mark.parametrize('w',[640,1280])
def test_scene_reference_keeps_color_depth_and_source_separate(w):
    mp=CameraMap({"scene":_scene(w,w//160)})
    orig=_sensor(w,3*w//4)
    small=cv.resize(orig,(640,480),interpolation=cv.INTER_AREA) if w>640 else orig
    p=Pair(1,2,time.monotonic_ns(),small,None,{},orig if w==1280 else None)
    out=mp.apply("scene",p)
    assert out is not p and out.ns==p.ns and out.seq==p.seq
    assert int(out.image[240,320,0])-int(p.image[240,320,0])==w//160
    if w>640:
        assert out.native_color[480,640,0]==orig[480,648,0]
        np.testing.assert_array_equal(out.image,cv.resize(out.native_color,(640,480),interpolation=cv.INTER_AREA))
    depth=replace(p,depth=np.ones((480,640)))
    assert mp.apply("scene",depth) is depth
    other=CameraMap({"scene":_scene(1280 if w==640 else 640)})
    assert other.apply("scene",p) is p


def test_switched_wrist_mount_is_not_mapped_with_another_profile():
    w=Frame(1,time.monotonic_ns(),_sensor(1920,1080))
    mp=CameraMap({"wrist":_wrist(9.,2)})
    assert mp.apply("wrist",w,NS(active=True,profile=1)) is w
    assert mp.apply("wrist",w,NS(active=False,profile=2)) is w
    answer=mp.apply("wrist",w,NS(active=True,profile=2))
    assert answer.image[540,940,0]==w.image[540,949,0]
    assert w.image[540,940,0]==940%256 and answer.ns==w.ns
    assert CameraMap({"wrist":{}}).apply("wrist",w) is w


def test_calibrating_keeps_full_raw_frame_clears_tracking_and_reuses_one_map():
    t=Tracker(parallel=False)
    w=Frame(1,time.monotonic_ns(),_sensor(1920,1080))
    rig=NS(wrist_now=lambda:w,pair_now=lambda:None)
    t.install_camera_profiles({"wrist":_wrist(6.)},calibrating=True)
    s=t.step(rig)
    assert s.wrist is w and not s.face and not s.point
    assert t.step(rig) is None
    t.install_camera_profiles({"wrist":_wrist(6.)})
    assert t.latest is None and not t.calibrating
    maps=t.camera_map.maps["wrist"]
    w=replace(w,ns=time.monotonic_ns())
    a=t.step(rig)
    assert a.wrist.image[542,951,0]==w.image[542,957,0]
    assert t.step(rig) is None and t.camera_map.maps["wrist"] is maps
    t.install_camera_profiles({})
    assert t.camera_map is None and t.latest is None
    t.close()


def test_offline_mount_transform_matches_wrist_fk():
    q=np.deg2rad(tour.transfer.INITIAL_DEG)
    samples=np.stack((q,q+.02,q-.01))
    _,eye,rot=tour.optics(samples)
    for i,v in enumerate(samples):
        ref=wrist.tool(np.degrees(v))@wrist.A
        np.testing.assert_allclose(eye[i],ref[:3,3],atol=1.e-5)
        np.testing.assert_allclose(rot[i],ref[:3,:3],atol=1.e-7)


def test_lost_camera_in_flight_reports_hold_and_cannot_dispatch():
    rig=NS(kind="manual",block=False,arm=object(),op=Mock(),cam=object(),
           cancel=threading.Event(),stop=threading.Event(),usb=NS(latest=None))
    obj=tour.Survey(rig)
    obj.last_frame=time.monotonic_ns()-1_000_000_000
    with pytest.raises(RuntimeError,match="中断"):obj.monitor()
    rig.cancel.set()
    with pytest.raises(InterruptedError):obj.move(None)
    rig.op.feedback.assert_not_called()


def test_impossible_board_pose_never_becomes_a_motion_target():
    pieces=dict(qDeg=tour.transfer.INITIAL_DEG,initialRmsPx=.22,
                initialBoardToCameraMM=np.eye(4))
    with pytest.raises(ValueError,match="桌面高度"):tour.board_world(pieces)
    with pytest.raises(ValueError,match="首帧"):tour.board_world(dict(pieces,initialRmsPx=float('nan')))
