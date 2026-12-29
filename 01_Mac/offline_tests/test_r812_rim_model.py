"""Independent distorted projections and observation-lifetime checks."""
from dataclasses import replace
import cv2 as cv
import numpy as np
import pytest

from r1_control.usbc import alignment,geometry_usb as geo
from r1_control.usbc.rim_model import measured_corners,RimTracker
from test_r811_axis_vision import rendered,STAMP


def frame(i=0,gap=30.,offset=(.3,.15),*,far=19.5,flip=False,**kw):
    scene=rendered(-.5,.4,gap,offset,flip=flip,seed=1+i,blur=.9,**kw)
    shot,q,t,cfg,_=scene
    if far!=19.5:
        B=alignment.axes(t)
        points=t.points.copy()
        raw=geo.project(q,points[:4],shot.wrist.image.shape)
        j=0 if raw[:2,1].sum()<raw[2:,1].sum() else 2
        for k in (j,j+1):
            v=points[k]-t.xyz
            points[k]+=B[:,1]*(v@B[:,1])*(far/19.5-1.)
        moved=geo.project(q,points[:4],shot.wrist.image.shape)
        for k in (j,j+1):
            xy=tuple(np.rint(16*raw[k]).astype(int))
            cv.circle(shot.wrist.image,xy,131,(168,)*3,-1,cv.LINE_AA,shift=4)
            xy=tuple(np.rint(16*moved[k]).astype(int))
            cv.circle(shot.wrist.image,xy,100,(26,)*3,-1,cv.LINE_AA,shift=4)
        t=geo.Target(points,False)
        cfg['_far_width_mm']=far
    shot.wrist.ns=STAMP+i*55_000_000
    if shot.seat is not None:shot.seat=replace(shot.seat,stamp=shot.wrist.ns)
    return shot,q,t,cfg


def update(tracker,scene,delay=60_000_000):
    return tracker.update(*scene,scene[0].wrist.ns+delay)


def lock(tracker,**kw):
    for i in range(3):
        result=update(tracker,frame(i,**kw))
        if i<2:assert result is None
    assert result is not None
    return result


@pytest.mark.parametrize('far',[19.5,18.5])
@pytest.mark.parametrize('flip',[False,True])
@pytest.mark.parametrize('offset',[(.31,.18),(-.39,.20),(.23,-.33)])
def test_four_marks_offsets_follow_measured_plane_and_axis_sign(far,flip,offset):
    tracker=RimTracker()
    estimate=lock(tracker,far=far,offset=offset,flip=flip,theta=2.4,tilt=1.6)
    assert estimate.valid==(True,True)
    np.testing.assert_allclose(estimate.offset_mm,(-1. if flip else 1.)*np.array(offset),atol=.09)
    np.testing.assert_allclose(estimate.span_mm,(8.32,2.76),atol=.62)
    assert estimate.source=='both_ends_four_marks'
    assert estimate.as_dict()['stamp_ns']==STAMP+110_000_000


def test_partial_view_only_confirms_a_previous_optical_span_and_moves_with_marks():
    tracker=RimTracker()
    assert update(tracker,frame(0,5.)) is None
    tracker.clear()
    model=lock(tracker)
    close=frame(3,5.)
    est=update(tracker,close)
    assert est.source=='verified_partial_pair'
    assert est.offset_mm==model.offset_mm
    assert est.reference_ns==model.reference_ns
    opposite=frame(4,5.,flip=True)
    flipped=tracker.current(opposite[2],est.stamp_ns+60_000_000)
    np.testing.assert_allclose(flipped.offset_mm,-np.array(est.offset_mm))
    updated=update(tracker,opposite)
    np.testing.assert_allclose(updated.offset_mm,flipped.offset_mm)
    assert tracker.current(opposite[2],updated.stamp_ns+250_000_000) is None
    assert update(tracker,opposite) is None


def test_occlusion_in_contact_needs_measured_pair_and_cannot_renew_the_optical_reference():
    tracker=RimTracker()
    basis=lock(tracker)
    for i in range(3,34):
        sc=frame(i,5.) if i==3 else sc
        s=sc[0];s.wrist.ns=STAMP+i*55_000_000
        s.seat=replace(s.seat,hidden=True,stamp=s.wrist.ns)
        result=update(tracker,sc)
        if i==3:
            assert result.source=='occluded_registered'
            assert result.confidence<.65 and result.reference_ns==basis.stamp_ns
    assert result is None


@pytest.mark.parametrize('case',['moved','stale','pose','recenter','skin','dark','another_cam','lost_marks','invalid_edge'])
def test_invalid_observation_never_returns_a_false_new_estimate(case):
    tracker=RimTracker()
    lock(tracker)
    s,q,t,cfg=frame(3,5.)
    if case=='moved':t=geo.Target(t.points+np.array([9.,0.,0.]),False)
    if case=='stale':s.wrist.age=.35
    if case=='pose':q[1]=np.nan
    if case=='recenter':s.face.recenter_only=True
    if case=='skin':s.seat=replace(s.seat,obstructed=True)
    if case=='dark':s.wrist.image.fill(15)
    if case=='another_cam':s.cam=object()
    if case=='lost_marks':s.face=None
    if case=='invalid_edge':s.face.edge=s.face.edge+[5.,1.]
    assert update(tracker,(s,q,t,cfg)) is None
    assert tracker.current(t,s.wrist.ns+70_000_000) is None


@pytest.mark.parametrize('kw',[dict(slot=False),dict(weak=True),dict(occlusion=True)])
def test_no_reference_from_an_absent_or_unreliable_rim(kw):
    tracker=RimTracker()
    for i in range(4):
        assert update(tracker,frame(i,**kw)) is None


def test_prediction_may_miss_the_far_dots_but_never_invent_them_or_reuse_wrong_exposure():
    shot,q,t,cfg=frame()
    im=shot.wrist.image
    expected=geo.project(q,t.points[:4],im.shape)
    far=[0,1] if expected[:2,1].sum()<expected[2:,1].sum() else [2,3]
    pred=expected.copy()
    pred[far,1]+=21.
    found=measured_corners(shot,pred)
    np.testing.assert_allclose(found,expected,atol=.5)
    # A second dark island inside the search radius is ambiguous.
    shot.wrist.ns+=40_000_000
    px=tuple(np.rint(pred[far[0]]).astype(int))
    cv.circle(im,px,6,(28,)*3,-1,cv.LINE_AA)
    assert measured_corners(shot,pred) is None


def test_ambiguous_plane_must_not_become_a_lateral_compensation():
    tracker=RimTracker()
    for i in range(4):
        s,q,t,cfg=frame(i)
        # Keep the near pair but rotate the far plane about that edge.
        uv=geo.project(q,t.points[:4],s.wrist.image.shape)
        j=0 if uv[:2,1].sum()>uv[2:,1].sum() else 2
        near=t.points[j:j+2].mean(0)
        R=cv.Rodrigues(.18*alignment.axes(t)[:,1])[0]
        wrong=geo.Target((t.points-near)@R.T+near,False)
        assert update(tracker,(s,q,wrong,cfg)) is None



def test_partial_at_six_seconds_expires_once_and_requires_three_new_full_exposures():
    tracker=RimTracker()
    initial=lock(tracker)
    scene=frame(3,6.)
    s=scene[0]
    for elapsed_ms in list(range(300,5900,300))+[5900,6000,6100,6200]:
        ns=initial.reference_ns+elapsed_ms*1_000_000
        s.wrist.ns=ns
        s.seat=replace(s.seat,stamp=ns)
        estimate=update(tracker,scene)
        if elapsed_ms==5900:
            assert tracker.current(scene[2],ns+100_000_000) is None
        if elapsed_ms<6000:
            assert estimate.offset_mm==initial.offset_mm
        else:
            assert estimate is None
            assert tracker.current(scene[2],ns+60_000_000) is None
    for i in range(3):
        sc=frame(3+i)
        ns=initial.reference_ns+6_300_000_000+55_000_000*i
        sc[0].wrist.ns=ns
        sc[0].seat=replace(sc[0].seat,stamp=ns)
        result=update(tracker,sc)
        if i<2:assert result is None
    assert result and result.reference_ns==ns


def test_new_mark_width_must_not_reuse_the_previous_model():
    tracker=RimTracker()
    initial=lock(tracker)
    assert initial is not None
    assert update(tracker,frame(3,far=18.5)) is None
    assert update(tracker,frame(4,far=18.5)) is None
    assert update(tracker,frame(5,far=18.5)).valid==(True,True)
