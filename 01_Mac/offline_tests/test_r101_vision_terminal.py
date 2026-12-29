"""Offline wrist/face regression. No actuator state or completion override."""

from dataclasses import replace
import numpy as np
import pytest

from r1_control.usbc import face_datum
from r1_control.usbc.alignment import axes
from r1_control.usbc.immersion import _measure
from r1_control.usbc.grip_pose import observe_grip
from r1_control.usbc.geometry_usb import Target, project
from test_r812_immersion import Rig
from test_rt123_grip import sample


@pytest.mark.parametrize("long,short",[(.46,.15),(.28,-.42),(-.48,.0)])
def test_port_bias_preserves_real_mark_pixels_and_does_not_duplicate(long,short):
    rig=Rig()
    shot,q,target,tip,rotation=rig.view(5.5)
    original=target.points.copy()
    changed=face_datum.apply_shift(target,short,long)
    np.testing.assert_array_equal(original,target.points)
    np.testing.assert_array_equal(changed.points[:4],original[:4])
    np.testing.assert_allclose(axes(changed).T@(changed.xyz-target.xyz),[long,short,0.],atol=1e-8)
    assert face_datum.apply_shift(changed,short,long) is changed
    raw=project(q,original[:4],shot.wrist.image.shape)
    corrected=project(q,changed.points[:4],shot.wrist.image.shape)
    np.testing.assert_array_equal(corrected,raw)
    assert _measure(shot,q,changed,rig.cfg,tip,rotation,5.5) is not None
    # Real marker displacement still fails the unmodified projection gate.
    wrong=Target(changed.points.copy()+1.2*axes(target)[:,1],False)
    assert _measure(shot,q,wrong,rig.cfg,tip,rotation,5.5) is None


@pytest.mark.parametrize("mask",["one_mark","marks","blank","hand","empty_sleeve"])
def test_absent_real_evidence_is_not_recovered_from_a_corrected_origin(mask):
    rig=Rig()
    shot,q,target,tip,rotation=rig.view(5.5,mask=mask)
    if mask=="empty_sleeve":shot.sleeve=shot.seat=None
    if mask=="hand" and shot.seat is not None:shot.seat=replace(shot.seat,obstructed=True)
    if target is not None:target=face_datum.apply_shift(target,.14,.43)
    assert _measure(shot,q,target,rig.cfg,tip,rotation,5.5) is None


def test_wrong_opening_width_does_not_permanently_lock_the_scale(monkeypatch):
    frame=face_datum.FaceDatum()
    frame.port_span_mm=8.34
    target=Target(np.array([[0.,0.,74.],[0.,20.,74.],[40.,0.,74.],
                            [40.,20.,74.],[20.,10.,74.]]),False)
    def identity(q,pixels,shape,z,*,normal):
        return np.column_stack([np.asarray(pixels)+[20.,10.],np.full(len(pixels),74.)])
    monkeypatch.setattr(face_datum,"intersections",identity)
    frame.long_reference.extend([.72,.725,.73,.77,.771,.772,.773])
    def read(i,width,center):
        return frame.long_datum(None,target,(1080,1920),np.zeros(2),np.zeros(2),np.zeros(2),
            np.array([0.,1.]),np.array([1.,0.]),width,np.array([0.,19.]),None,
            1_000_000_000+50_000_000*i,learn=center is not None,visible_center=center)
    for i in range(8):
        shift,width,ratio,source=read(i,25.,np.zeros(2))
    assert source=="registered_rim"
    assert ratio==pytest.approx(.76)
    assert shift==pytest.approx(0.)
    # Missing rims can use the scale, but cannot change the calibration.
    saved=tuple(frame.long_reference)
    assert read(8,25.2,None)[0]==pytest.approx(.152)
    # A stable window must not follow a later occluding edge even if that
    # edge looks similar to the dark, initially observed aperture.
    for i in range(9,17):
        assert read(i,25.,np.array([.55,0.]))[2]==pytest.approx(.76)
    assert tuple(frame.long_reference)==saved


def test_occluded_hole_prior_cannot_overrule_matching_marks_and_near_edge(monkeypatch):
    frame=face_datum.FaceDatum()
    target=Target(np.array([[0.,0.,74.],[0.,20.,74.],[40.,0.,74.],
                            [40.,20.,74.],[20.,10.,74.]]),False)
    def flatten(q,pixels,shape,z,*,normal):
        return np.column_stack([np.asarray(pixels)+[20.,10.],np.full(len(pixels),74.)])
    monkeypatch.setattr(face_datum,"intersections",flatten)
    frame.long_reference.extend([.781,.779,.780,.781,.78,.782,.781])
    shift,width,ratio,mode=frame.long_datum(None,target,(1080,1920),np.zeros(2),np.zeros(2),
        np.zeros(2),np.array([0.,1.]),np.array([1.,0.]),26.,np.array([0.,19.5]),None,
        1_000_000_000,learn=False)
    assert mode=="housing_cad" and ratio is None and shift==pytest.approx(0.)


def test_unconfirmed_opening_never_calibrates_the_reference(monkeypatch):
    frame=face_datum.FaceDatum()
    frame.port_span_mm=8.34
    target=Target(np.array([[0.,0.,74.],[0.,20.,74.],[40.,0.,74.],
                            [40.,20.,74.],[20.,10.,74.]]),False)
    def flatten(q,pixels,shape,z,*,normal):
        return np.column_stack([np.asarray(pixels)+[20.,10.],np.full(len(pixels),74.)])
    monkeypatch.setattr(face_datum,"intersections",flatten)
    for i in range(6):
        shift,width,ratio,mode=frame.long_datum(None,target,(1080,1920),np.zeros(2),np.zeros(2),
            np.zeros(2),np.array([0.,1.]),np.array([1.,0.]),26.,np.array([0.,19.5]),
            {"point":(-3.28,0.)},1_000_000_000+i*65_000_000,learn=True)
    assert not frame.long_reference and mode=="housing_cad"


@pytest.mark.parametrize("offset",[0.,1.,1.6])
def test_dark_port_beyond_a_broad_shoulder_does_not_move_the_sleeve(offset):
    image,_,truth=sample(dx=offset,depth=5.5)
    _,before=observe_grip(image)
    x,y=round(truth["sx"]),round(truth["sy"])
    image[y+5:y+11,x-7:x+8]=30
    held,after=observe_grip(image)
    assert held is None and after.shoulder_observed
    np.testing.assert_allclose(before.shoulder,after.shoulder,atol=.3)
    np.testing.assert_allclose(before.top,after.top,atol=.1)

