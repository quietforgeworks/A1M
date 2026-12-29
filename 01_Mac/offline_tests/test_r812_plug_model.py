"""Current metal, calibrated near edge and projected centre. No robot operations."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import cv2 as cv
import numpy as np
import pytest

from r1_control.usbc.geometry_usb import grip_sample,profile
from r1_control.usbc.grip_pose import observe_grip
from r1_control.usbc.plug_model import _centres,measure_lip
from r1_control.usbc.plug_axis import local_rotation
from r1_control.usbc.seating import contact


def frame(metal=34):
    im=np.full((1080,1920,3),168,np.uint8)
    im[200:467,860:993]=38
    im[359:472,908:945]=230
    im[472:472+metal,919:938]=51
    return im


def shot(image,edge=None):
    h,s=observe_grip(image)
    stamp=110_000_000
    seat=contact(image,edge,stamp,sleeve=s) if edge is not None else None
    return NS(wrist=NS(image=image,ns=stamp,age=.018),held=h,sleeve=s,seat=seat)


def test_measurement_preserves_grip_calibration_and_does_not_recenter_onto_lip():
    im=frame()
    im.flags.writeable=False
    s=shot(im)
    cfg=profile();initial=cfg.copy()
    x=measure_lip(s,cfg)
    assert x and x.source=='metal_lip' and x.stamp_ns==s.wrist.ns
    assert x.confidence>.7 and x.support>=10
    np.testing.assert_allclose(x.lip_px,[928.,505.02],atol=.10)
    np.testing.assert_allclose(x.center_xy_mm,grip_sample(x.lip_px,im.shape,cfg),atol=1.e-10)
    assert 25.<x.lip_px[1]-x.center_px[1]<28.
    assert cfg==initial
    assert json.loads(json.dumps(x.as_dict(),allow_nan=False))['lip_px']==x.lip_px.tolist()


def test_taught_position_and_verified_depth_only():
    cfg=profile();ref=cfg['entrance_reference']
    uv=np.asarray(ref['lip_px'],float)
    shape=(1080,1920,3)
    xy,pixel=_centres(uv,shape,cfg)
    np.testing.assert_allclose(xy,ref['center_mm'][:2],atol=1.e-9)
    np.testing.assert_allclose(pixel-uv,[.607,-26.335],atol=.015)
    unverified=dict(cfg,_plug_tilt_deg=3.,_plug_depth_deg=4.,_depth_axis_verified=False)
    verified=dict(unverified,_depth_axis_verified=True)
    np.testing.assert_allclose(_centres(uv,shape,unverified),[xy,pixel],atol=1.e-9)
    changed=_centres(uv,shape,verified)
    assert .24<np.linalg.norm(changed[0]-xy)<.35
    assert _centres(uv,shape,dict(cfg,_plug_tilt_deg=9.)) is None


@pytest.mark.parametrize('name',['hidden','flush','obstructed','seated','stale','stamp','close','short'])
def test_current_image_cannot_override_occlusion_or_wrong_exposure(name):
    s=shot(frame());s.seat=NS(stamp=s.wrist.ns,separation=.93)
    if name=='stale':s.wrist.age=.5
    elif name=='stamp':s.seat.stamp+=1
    elif name=='short':s.seat.visible_metal_px=13.
    elif name=='close':s.seat.separation=.73
    else:setattr(s.seat,name,True)
    assert measure_lip(s,profile()) is None


@pytest.mark.parametrize('case',['seam','wall','continuation','blank','no_shoulder','streak'])
def test_previous_held_candidate_is_never_evidence_by_itself(case):
    s=shot(frame())
    im=s.wrist.image.copy()
    if case=='seam':im[478:530,910:946]=168
    if case=='wall':im[498:537,925:945]=34
    if case=='continuation':im[505:538,919:938]=30
    if case=='blank':im.fill(168)
    if case=='no_shoulder':s.sleeve=None
    if case=='streak':im[475:518,926:931]=250
    s.wrist.image=im
    assert measure_lip(s,profile()) is None


def test_real_cropped_clearance_and_overlaps():
    cache=Path(__file__).resolve().parents[2]/'验证/本轮/腕部/夹持灰度缓存.npz'
    if not cache.exists():pytest.skip('采样小图位于独立验证目录')
    with np.load(cache,allow_pickle=False) as z:
        tiles=z['pixels']
    im=frame(0)
    counts=[]
    for tile in tiles:
        im[250:590,792:1072]=tile[:,:,None]
        counts.append(int(measure_lip(shot(im),profile()) is not None))
    bins=np.array(counts).reshape(11,5).sum(1)
    assert bins[[4,5,6,10]].sum()==0
    assert np.all(bins[[0,1,2,3,7,8,9]]>=3)


@pytest.mark.parametrize('seed',[501,502,507,508,513])
def test_high_grip_after_withdrawal_then_burial(monkeypatch,seed):
    p=Path(__file__).resolve().parents[2]/'验证/夹持'
    if not (p/'render_grip.py').is_file():pytest.skip('夹持投影脚本位于独立验证目录')
    monkeypatch.syspath_prepend(str(p))
    from render_grip import withdrawal_frame
    cfg=profile()
    for n in range(3):
        im=withdrawal_frame(-55.,seed=seed,frame=n,edge=[])
        m=measure_lip(shot(im),cfg)
        assert m is not None
        assert abs(m.center_xy_mm[0]-cfg['tip_mm'])<.30
        assert abs(m.center_xy_mm[1]-cfg['tip_side_mm'])<.25
    for n,d in enumerate([2.,4.,5.5]):
        im=withdrawal_frame(d,seed=seed,frame=n,edge=[])
        assert measure_lip(shot(im,np.array([[842.,582.],[1014.,582.]])),cfg) is None
