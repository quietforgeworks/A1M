"""Split-background lip observations are for an exposed, stationary grip only."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
import cv2 as cv
import numpy as np
import pytest
from r1_control.usbc.geometry_usb import profile
from r1_control.usbc.grip_pose import observe_grip
from r1_control.usbc.plug_model import measure_lip
from r1_control.usbc.slip import SlipTracker,_metric


@pytest.fixture(scope='module')
def cache():
    path=Path(__file__).resolve().parents[2]/'验证/本轮/新夹持/fixtures.npz'
    if not path.exists():pytest.skip('本轮采样图位于独立验证目录')
    with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in f.files}


def shot(cache,i):
    im=np.zeros((1080,1920,3),np.uint8)
    im[250:590,792:1072]=cache['pixels'][i,:,:,None]
    h,s=observe_grip(im)
    return NS(wrist=NS(ns=int(cache['stamp'][i]),age=.06,image=im),sleeve=s,held=h,seat=None)


def jaw(s):return dict(active=True,mode=1,opening=.0307,stamp_ns=s.wrist.ns)


def test_split_background_grip_is_measurable_in_distinct_frames(cache):
    tracker=SlipTracker();xy=[]
    for i in np.flatnonzero(cache['run']=='120347'):
        s=shot(cache,i)
        assert s.held is not None
        m=measure_lip(s,profile())
        assert m is not None and m.source=='metal_lip_mixed' and m.support>=11
        xy.append(m.center_xy_mm)
        grip=tracker.update(s,jaw(s))
    assert grip.status=='stable'
    assert np.ptp(xy,axis=0).max()<.45


@pytest.mark.parametrize('item',['face','occupied','seat','obstructed','weak','no_metal','dark_slot','clipped'])
def test_mixed_cue_has_no_authority_under_contact_or_ambiguous_end(cache,item):
    s=shot(cache,0)
    if item=='face':s.face=NS(edge=np.zeros((2,2)))
    elif item=='occupied':s.occupied=True
    elif item in ('seat','obstructed'):s.seat=NS(stamp=s.wrist.ns,separation=.92,obstructed=item=='obstructed')
    elif item=='weak':s.sleeve=replace(s.sleeve,confidence=.61)
    elif item=='no_metal':s.wrist.image[490:550,895:958]=135
    elif item=='dark_slot':s.wrist.image[510:550,918:936]=27
    elif item=='clipped':s.wrist.image[507:548,929:941]=35
    assert measure_lip(s,profile()) is None


def test_obstruction_preserves_reference_and_real_slip_is_still_reported(cache):
    import wrist
    tracker=SlipTracker()
    for i in range(3):
        s=shot(cache,i)
        status=tracker.update(s,jaw(s)).status
    assert status=='stable'
    original=tracker.reference
    for i in np.flatnonzero(cache['run']=='120538'):
        covered=shot(cache,i)
        covered.seat=NS(obstructed=True,stamp=covered.wrist.ns)
        assert tracker.update(covered,jaw(covered)).status=='unknown'
        assert measure_lip(covered,profile()) is None
        assert tracker.reference is original
    # Generate a 2 mm actual axial displacement with both measured sleeve
    # endpoints shifted in 3-D. Keep the taught reference and jaw constant.
    t=tracker.last_stamp
    pts=_metric([s.sleeve.top,s.sleeve.shoulder])+[2.,0.]
    A=wrist.A;K=wrist.K.copy();K[:2]*=3.
    local=(np.c_[pts,np.full(2,3.08+8.25/2)]-A[:3,3])@A[:3,:3]
    uv=cv.projectPoints(local,np.zeros(3),np.zeros(3),K,wrist.D)[0].reshape(2,2)
    s.sleeve=replace(s.sleeve,top=uv[0],shoulder=uv[1])
    for k in range(1,4):
        s.wrist.ns=t+k*40_000_000
        result=tracker.update(s,jaw(s))
    assert result.status=='slip' and result.axial_mm>1.6
