"""Projection fixtures. Actual FK, perspective, distortion and camera detections."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace as NS

import cv2 as cv
import numpy as np
import pytest

from r1_control.usbc import alignment, axis_vision as av, geometry_usb as geo
from r1_control.usbc.grip_pose import observe_grip
from r1_control.usbc.seating import contact
from test_rt123_flow import (entry_pose, wrist_image, SHAPE, MARKS, SOCKET, LONG, SHORT)

STAMP=1_000_000_000
def rendered(along=0.,across=0.,gap=11.,offset=(0.,0.),*,flip=False,theta=0.,tilt=0.,
             seed=0,slot=True,occlusion=False,background=168,weak=False,blur=0.):
    cfg=geo.profile()
    if seed==0:seed=541
    rng=np.random.default_rng(seed)
    # The IK solution defines the pose only. Build the scene around it in
    # world coordinates, independent of the image measurement routines.
    q=np.degrees(entry_pose(cfg,gap,along,across))
    R=cv.Rodrigues(np.array([0.,0.,np.deg2rad(theta)]))[0]@cv.Rodrigues(LONG*np.deg2rad(tilt))[0]
    X,Y=R@LONG,R@SHORT
    marks=(MARKS-SOCKET)@R.T+SOCKET
    points=np.vstack((marks,SOCKET))
    if flip:points=points[[2,3,0,1,4]]
    target=geo.Target(points,False)
    pair=geo.project(q,marks,SHAPE)
    pair=pair[:2] if pair[:2,1].sum()>pair[2:,1].sum() else pair[2:]
    im=np.full(SHAPE,background,np.uint8)
    for u,v in geo.project(q,marks,SHAPE):
        cv.circle(im,(round(16*u),round(16*v)),100,(30,30,30),-1,cv.LINE_AA,shift=4)
    if slot:
        # Two visible dark channel walls with semicircular ends and a
        # pale tongue. Width/length are deliberately independent of markers.
        center=SOCKET+X*offset[0]+Y*offset[1]
        for depth,radius,shade in ((2.78,1.38,28),(2.65,.32,89)):
            phi=np.linspace(-np.pi/2,3*np.pi/2,100,endpoint=False)
            u=radius*np.cos(phi)+depth*np.sign(np.cos(phi))
            v=radius*np.sin(phi)
            uv=geo.project(q,center+X*u[:,None]+Y*v[:,None],SHAPE)
            cv.fillConvexPoly(im,np.rint(uv*16).astype(np.int32),
                              (shade if not weak else background-8,)*3,cv.LINE_AA,shift=4)
    gripper=wrist_image(np.radians(q),gap,shoulder_x=928,marks=False)
    sel=gripper[:,:,0]!=168
    im[sel]=gripper[sel]
    if occlusion:im[468:590,876:975]=(61,82,182)
    if blur>0:
        tile=im[295:665,790:1085]
        tile[:]=np.clip(cv.GaussianBlur(tile,(7,7),blur).astype(float)+
                        rng.normal(0,2.,(tile.shape[0],tile.shape[1],1)),0,255)
    held,sleeve=observe_grip(im)
    seat=contact(im,pair,STAMP,sleeve=sleeve)
    shot=NS(wrist=NS(ns=STAMP,age=.065,image=im),
            face=NS(edge=pair,measured_marks=2),seat=seat,held=held,sleeve=sleeve)
    # Algebraic ground truth uses actual measured FK, not commanded IK,
    # because the solver is permitted a nonzero residual.
    p,r=geo.tip_pose(q,cfg)
    origin=SOCKET+X*offset[0]+Y*offset[1]
    truth=np.array([(p-origin)@X,(p-origin)@Y])*(-1. if flip else 1.)
    return shot,q,target,cfg,truth

def measure(scene):
    return av.measure_axes(*scene[:4],STAMP+65_000_000)

@pytest.mark.parametrize('offset',[(.38,.30),(-.30,-.32)])
@pytest.mark.parametrize('angle,tilt',[(4.,2.),(-3.,-1.5)])
@pytest.mark.parametrize('flip',[False,True])
def test_independent_displaced_rim_with_distortion_and_both_polarities(offset,angle,tilt,flip):
    sc=rendered(-1.,.85,16.,offset,theta=angle,tilt=tilt,flip=flip,blur=1.)
    e=measure(sc)
    assert e.long.source=='lip+slot_ends'
    assert e.short.source=='lip+slot_walls'
    assert e.long.confidence>.65 and e.short.confidence>.65
    assert abs(e.long.error_mm-sc[-1][0])<.14
    assert abs(e.short.error_mm-sc[-1][1])<.16
    for k,o in enumerate((e.long,e.short)):
        assert o.rim_offset_mm==pytest.approx(offset[k]*(-1 if flip else 1),abs=.13)
        assert 0.<o.sigma_mm<.45
    assert e.as_dict()['stamp_ns']==STAMP

@pytest.mark.parametrize('across',[1.4,-1.4])
def test_one_end_cannot_define_an_independent_center(across):
    sc=rendered(.0,across,5.)
    e=measure(sc)
    assert abs(e.short.error_mm-sc[-1][1])<.16
    assert e.short.confidence>.65
    assert e.long.confidence<.65
    assert e.long.source.endswith('registered_pair')

@pytest.mark.parametrize('kwargs',[dict(slot=False),dict(weak=True),dict(occlusion=True)])
def test_absent_hole_or_occlusion_is_not_a_direction(kwargs):
    sc=rendered(.0,1.4,11.,**kwargs)
    e=measure(sc)
    assert e.short.error_mm is None and e.long.error_mm is None

@pytest.mark.parametrize('kind',['missing','repeat','stale','unsorted','future','newest_bad'])
def test_combine_requires_fresh_current_repeated_views(kind):
    e=measure(rendered(.0,1.4,16.))
    prev=replace(e,stamp_ns=STAMP-48_000_000)
    invalid=av.AxisEvidence(stamp_ns=STAMP)
    entries={'missing':[e], 'repeat':[e,e], 'stale':[prev,e], 'unsorted':[e,prev],
             'future':[prev,e], 'newest_bad':[replace(e,stamp_ns=STAMP-97_000_000),prev,invalid]}[kind]
    now=STAMP+{'future':-5_000_000,'stale':260_000_000}.get(kind,65_000_000)
    out=av.combine_axes(entries,now)
    assert out.long.error_mm is None and out.short.error_mm is None

def test_spread_one_axis_does_not_mask_valid_other_axis():
    e=measure(rendered(.0,1.4,16.))
    prev=replace(e,stamp_ns=STAMP-48_000_000,
                 long=replace(e.long,error_mm=e.long.error_mm+.45),
                 short=replace(e.short,error_mm=e.short.error_mm+.1))
    result=av.combine_axes([prev,e],STAMP+70_000_000)
    assert result.long.error_mm is None
    assert result.short.error_mm==pytest.approx(e.short.error_mm+.05)
    assert result.stamp_ns==STAMP and result.frames==2

@pytest.mark.parametrize('kind',['mark_mismatch','unpaired_pose','stale','missing_mark','hidden','occupied','coarse','age','seat_time'])
def test_reject_invalid_inputs(kind):
    sc=list(rendered(-1.,1.4,16.))
    shot=sc[0]
    assert measure(sc).short.confidence>.65
    if kind=='mark_mismatch':shot.face.edge+=np.array([4.,0.])
    if kind=='unpaired_pose':sc[1]=None
    if kind=='stale':shot.wrist.ns=STAMP-300_000_000
    if kind=='age':shot.wrist.age=-.01
    if kind=='missing_mark':shot.face.measured_marks=1
    if kind=='hidden':shot.seat=replace(shot.seat,hidden=True)
    if kind=='occupied':shot.occupied=True
    if kind=='coarse':shot.face.recenter_only=True
    if kind=='seat_time':shot.seat=replace(shot.seat,stamp=STAMP-45_000_000)
    result=measure(sc)
    assert result.reason
    assert result.long.error_mm is None and result.short.error_mm is None

def test_lip_merging_with_slot_may_not_shift_the_measured_entrance():
    sc=rendered(.0,1.4,5.)
    shot=sc[0]
    # A real failure seen when the metal and the dark slot form one object.
    shot.held=replace(shot.held,lip=shot.held.lip+np.array([3.,15.]))
    result=measure(sc)
    assert result.short.source in ('sleeve+slot_walls','unavailable')
    if result.short.error_mm is not None:
        assert result.short.error_mm==pytest.approx(sc[-1][1],abs=.13)

