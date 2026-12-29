"""No device access. Exercise the actual sleeve detector and the slip state on pixels."""
from __future__ import annotations
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import sys

import numpy as np
import pytest
from r1_control.usbc.grip_pose import estimate_grip, observe_grip, measure_sleeve
from r1_control.usbc.geometry_usb import grip_sample,profile
from r1_control.usbc.seating import contact
from r1_control.usbc.slip import SlipTracker

def _renderer():
    file=Path(__file__).resolve().parents[2]/'验证/夹持/render_grip.py'
    spec=importlib.util.spec_from_file_location('_rt123_optical_fixture',file)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module

rg=_renderer()


def sample(dx=0.,dy=0.,angle=0.,depth=-3.,occ='none',k=0):
    return rg.render(rg.Case('test',501+k,dx,dy,angle,depth=depth,
                            occlusion=occ,geometry_seed=501,material_seed=501))


@pytest.mark.parametrize('dx,dy,angle',[
    (0.,0.,0.),(5.,0.,0.),(-5.,0.,0.),(0.,5.,0.),(0.,-5.,0.),
    (0.,0.,-5.),(0.,0.,5.),(4.,-4.,4.),(-4.,4.,-4.)])
def test_in_plane_pixel_geometry(dx,dy,angle):
    im,edge,t=sample(dx,dy,angle)
    obs,sleeve=observe_grip(im)
    assert obs and sleeve and sleeve.shoulder_observed
    assert obs.support>=9 and obs.confidence>.65
    assert abs(obs.tilt_deg-angle)<.4
    assert np.linalg.norm(obs.lip-[t['u'],t['v']])<1.5
    xy=grip_sample(obs.lip,im.shape,profile())
    assert np.linalg.norm(xy-[t['x_mm'],t['y_mm']])<.25
    # tuple-style legacy API and the high-level API must not disagree.
    assert len(obs)==2
    a,b=obs
    assert a is obs[0] and b is obs[1]


@pytest.mark.parametrize('occ',['empty','full','sleeve','socket','metal','edge'])
def test_absent_or_hidden_metal_never_yields_a_lip(occ):
    im,edge,_=sample(occ=occ)
    h,s=observe_grip(im)
    assert h is None
    if occ in ('full','empty'):
        assert s is None
    if occ=='sleeve':
        assert s is not None and s.shoulder_observed and s.bright_transition
        assert contact(im,edge,100,sleeve=s) is None


def test_covered_tip_can_still_have_a_stable_sleeve():
    for k in range(4):
        im,edge,_=sample(depth=5.5,k=k)
        h,sleeve=observe_grip(im)
        assert h is None and sleeve is not None
        assert sleeve.shoulder_observed and sleeve.confidence>=.65
        observed=contact(im,edge,100+k,sleeve=sleeve)
        assert observed is not None and observed.visible_metal_px is None
        assert np.allclose(sleeve.shoulder,measure_sleeve(im).shoulder)


def update(t,im,k,opening=.035):
    h,sleeve=observe_grip(im)
    stamp=1_000_000_000+k*40_000_000
    shot=NS(wrist=NS(ns=stamp,age=.01),sleeve=sleeve,seat=None,held=h)
    return t.update(shot,dict(active=True,mode=1,opening=opening,stamp_ns=stamp))


def locked():
    tracker=SlipTracker()
    for k in range(4):
        result=update(tracker,rg.withdrawal_frame(5.5,frame=k),k)
    assert result.status=='stable'
    tracker.allow_reference=False
    return tracker


@pytest.mark.parametrize('dx,dy,tilt,expected',[
    (0.,0.,0.,'stable'),(.5,0.,0.,'shift'),(-.5,0.,0.,'shift'),
    (2.2,0.,0.,'slip'),(0.,1.1,0.,'slip'),(0.,0.,3.,'slip'),(0.,0.,-3.,'slip')])
def test_slip_when_all_metal_is_covered(dx,dy,tilt,expected):
    tracker=locked()
    before=tracker.prev
    for k in range(4,10):
        im=rg.withdrawal_frame(5.5,dx=dx,dy=dy,tilt=tilt,frame=k)
        assert estimate_grip(im) is None
        result=update(tracker,im,k)
    assert result.status==expected
    if tilt:
        assert abs(result.rotation_deg-tilt)<.20
        assert result.source=='sleeve_rotation'
        assert abs(result.axial_mm-before.axial_mm)<.12
    else:
        np.testing.assert_allclose([result.axial_mm,result.lateral_mm],[dx,dy],atol=.16)


def test_lost_reference_cannot_rebaseline_during_a_stroke():
    t=SlipTracker()
    t.allow_reference=False
    for k in range(10):
        result=update(t,rg.withdrawal_frame(5.5,dx=3.,frame=k),k)
        assert result.status=='unknown'
    assert t.reference is None


def test_opening_change_and_occlusion_do_not_prove_separation():
    t=locked()
    for k in range(4,8):
        assert update(t,rg.withdrawal_frame(5.5,frame=k,failure='full'),k).status=='unknown'
    for k in range(8,12):
        result=update(t,rg.withdrawal_frame(5.5,frame=k),k,.12)
    assert result.status=='lost'


def test_no_motion_of_sleeve_as_metal_emerges():
    t=locked()
    for k,d in enumerate([5.5,4.5,3.5,2.5,1.5,.5,0.,-1.,-2.,-3.,-5.],start=4):
        im=rg.withdrawal_frame(d,frame=k)
        state=update(t,im,k)
        assert state.status not in ('lost','slip')
        if d<=0.:assert estimate_grip(im) is not None
    assert state.status=='stable'
