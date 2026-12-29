"""Measured finger motion must not be mistaken for cable slip, nor vice versa."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
import cv2 as cv
import numpy as np
import pytest
import wrist

from r1_control.usbc.grip_pose import observe_grip
from r1_control.usbc.slip import SlipTracker,_metric


@pytest.fixture(scope='module')
def crops():
    f=Path(__file__).resolve().parents[2]/'验证/本轮/示教夹持/grip_examples.npz'
    if not f.exists():pytest.skip('示教局部图随验证目录交付')
    with np.load(f,allow_pickle=False) as data:return dict(zip(data['index'],data['image']))


def observe(tile):
    image=np.zeros((1080,1920,3),np.uint8)
    image[250:590,792:1072]=tile[:,:,None]
    return observe_grip(image)


def advance(tr,s,frame,*,covered=False,opening=.0307):
    stamp=10_000_000_000+40_000_000*frame
    obs=NS(wrist=NS(ns=stamp,age=.055),sleeve=s,seat=NS(obstructed=covered))
    g=dict(stamp_ns=stamp,mode=1,active=True,opening=opening)
    return tr.update(obs,g)


def locked(s):
    tr=SlipTracker()
    for i in range(3):result=advance(tr,s,i)
    assert result.status=='stable'
    tr.allow_reference=False
    return tr


def test_low_grip_keeps_real_top_and_shoulder_while_tip_disappears(crops):
    for idx in (8406,8556,8624,8795):
        held,s=observe(crops[idx])
        assert s is not None and s.shoulder_observed and s.confidence>=.65
        assert 427.<s.top[1]<442.
        assert 524.<s.shoulder[1]<538.
        assert s.jaw_center_px is not None and s.jaw_confidence>.70
        np.testing.assert_allclose(s.jaw_center_px,.5*(s.jaw_left_px+s.jaw_right_px))
        if idx==8795:assert held is None
    assert observe(crops[7872])==(None,None)


def test_central_shoulder_remains_attached_to_sleeve_not_slot(crops):
    _,a=observe(crops[5347]);_,b=observe(crops[5358])
    assert abs(a.top[1]-b.top[1])<.5
    assert abs(a.shoulder[1]-b.shoulder[1])<1.
    assert abs(b.shoulder[1]-485.5)<1.


def test_actual_replay_pair_with_large_common_view_shift(crops):
    _,start=observe(crops[7290]);_,end=observe(crops[7498])
    assert np.linalg.norm(start.jaw_center_px-end.jaw_center_px)>7.
    tr=locked(start)
    for k in range(3,8):r=advance(tr,end,k)
    assert r.status=='stable'
    assert abs(r.axial_mm)<.25 and abs(r.lateral_mm)<.18
    assert tr.registration_stamp_ns==r.stamp_ns
    assert np.linalg.norm(tr.registered_shoulder_px-start.shoulder)<1.
    assert np.linalg.norm(tr.registered_shoulder_px-end.shoulder)>7.


def moved(s,dx,dy,roll_deg=0.):
    # The unknown is the displacement of the sleeve independently of the
    # two fingers. Project their true relative displacement before moving
    # the entire wrist image in pixel coordinates.
    points=_metric([s.top,s.shoulder])
    q=points-points.mean(0)
    theta=np.deg2rad(roll_deg)
    R=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    p=q@R.T+points.mean(0)+[dx,dy]
    K=wrist.K.copy();K[:2]*=3.
    A=wrist.A
    xyz=np.c_[p,np.full(2,3.08+8.25/2)]
    local=(xyz-A[:3,3])@A[:3,:3]
    uv=cv.projectPoints(local,np.zeros(3),np.zeros(3),K,wrist.D)[0].reshape(2,2)
    camera_shift=np.array([13.1,8.6])
    angle=np.deg2rad(.52)
    rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    def camera(v):return (v-s.jaw_center_px)@rot.T+s.jaw_center_px+camera_shift
    return replace(s,top=camera(uv[0]),shoulder=camera(uv[1]),jaw_center_px=camera(s.jaw_center_px),
                jaw_left_px=camera(s.jaw_left_px),jaw_right_px=camera(s.jaw_right_px))


@pytest.mark.parametrize('dx,dy,angle,status',[(0.,0.,0.,'stable'),(.55,0.,0.,'shift'),(2.1,0.,0.,'slip'),
                                             (-2.1,0.,0.,'slip'),(0.,.95,0.,'slip'),(0.,0.,3.,'slip')])
def test_real_slip_survives_motion_of_both_fingers(crops,dx,dy,angle,status):
    _,s=observe(crops[2211]);tr=locked(s)
    anchor=tr.reference
    z=moved(s,dx,dy,angle)
    for k in range(3,10):result=advance(tr,z,k)
    assert result.status==status and tr.reference is anchor
    if angle:assert abs(result.rotation_deg)>2.
    else:np.testing.assert_allclose([result.axial_mm,result.lateral_mm],[dx,dy],atol=.08)


def test_neither_occlusion_nor_ambiguous_jaw_geometry_can_extend_a_correction(crops):
    _,s=observe(crops[2211]);tr=locked(s)
    anchor=tr.reference
    z=moved(s,0.,0.)
    for k in range(3,8):r=advance(tr,z,k)
    assert r.status=='stable'
    for k in range(8,12):
        r=advance(tr,replace(z,jaw_right_px=None),k)
        assert r.status=='unknown' and tr.registration_stamp_ns!=r.stamp_ns
    for k in range(12,15):
        assert advance(tr,z,k,covered=True).status=='unknown'
    for k in range(15,18):
        assert advance(tr,replace(z,jaw_left_px=z.jaw_left_px+[-6.,0.]),k).status=='unknown'
    assert tr.reference is anchor
    for k in range(18,22):r=advance(tr,z,k,opening=.12)
    assert r.status=='lost'
