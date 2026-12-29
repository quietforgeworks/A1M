"""Live detector and registration on deterministic inputs. No device access."""
from dataclasses import replace
from types import SimpleNamespace as NS

import cv2 as cv
import numpy as np
import pytest

from r1_control.usbc.geometry_usb import profile
from r1_control.usbc.grasp_reference import landmarks,predict,GraspReference
from r1_control.usbc import grip_pose as gp,plug_model as mp


def sample(k):
    # Synthetic active strip in native wrist coordinates.
    im=np.full((1080,1920,3),183,np.uint8)
    if k=='split':im[:,:923]=21
    im[200:439,844:999]=13
    if k in ('short','cut','seam'):
        im[397:500,905:950]=230
        im[500:523,917:938]=68
        if k=='short':
            for i in range(6):
                im[517+i,917:917+i]=183
                im[517+i,938-i:938]=183
        if k=='seam':im[506:530,917:938]=183
    else:
        im[359:472,908:947]=228
        im[472:506,917:938]=68
        if k in ('glare','streak'): im[474:(504 if k=='glare' else 515),925:930]=240
    h,s=gp.observe_grip(im)
    return NS(held=h,sleeve=s,seat=None,wrist=NS(ns=100,image=im,age=.04))


@pytest.mark.parametrize('kind,source',[
    ('short','metal_lip_short'),('glare','metal_lip_reflected'),
    ('split','metal_lip_mixed'),('ordinary','metal_lip')])
def test_exposed_lip_requires_current_complete_terminal(kind,source):
    shot=sample(kind)
    measured=mp.measure_lip(shot,profile())
    assert measured and measured.source==source
    np.testing.assert_allclose(measured.lip_px,[927.,522. if kind=='short' else 505.],atol=.65)
    assert measured.stamp_ns==shot.wrist.ns
    # Retaining an old cue over a new uniform region must always fail.
    shot.wrist.image[470:550,890:970]=183
    assert mp.measure_lip(shot,profile()) is None


@pytest.mark.parametrize('kind',['seam','streak','cut'])
def test_streak_or_short_occlusion_cannot_be_a_new_lip(kind):
    shot=sample(kind)
    assert shot.sleeve is not None and shot.sleeve.shoulder_observed
    assert mp.measure_lip(shot,profile()) is None


@pytest.mark.parametrize('kind',['short','glare','split'])
@pytest.mark.parametrize('veto',['face','occupied','seat','stale','covered'])
def test_free_view_extensions_do_not_supply_contact_authority(kind,veto):
    shot=sample(kind)
    if veto=='face':shot.face=NS()
    if veto=='occupied':shot.occupied=True
    if veto=='seat':shot.seat=NS(stamp=shot.wrist.ns,separation=.94)
    if veto=='stale':shot.wrist.age=.5
    if veto=='covered':shot.seat=NS(stamp=shot.wrist.ns,separation=.94,obstructed=True)
    assert mp.measure_lip(shot,profile()) is None


def test_shorter_projected_top_and_continuous_height():
    # Typical short projection from the recording, then the full range
    # between both independent manual holds.
    points=[927.22,435.22,1.78,52.62,.4,-48.39,40.32,.85,.88]
    f=predict(points,10)
    assert f is not None and abs(f.xyz[0]-152.50)<.25
    for idx,value in ((5,-41.),(5,-62.),(3,38.),(6,33.1),(7,.65),(8,.67),(0,np.nan)):
        bad=points.copy();bad[idx]=value
        assert predict(bad,10) is None
    a=np.array([923.05,441.,.88,53.35,-.31,-52.58,40.,.89,.88])
    b=np.array([941.50,449.6,.05,78.55,.54,-18.77,42.4,.78,.91])
    solutions=[predict((1.-t)*a+t*b,10) for t in np.linspace(0.,1.,101)]
    assert all(s is not None for s in solutions)
    steps=np.diff([s.xyz for s in solutions],axis=0)
    assert np.all(steps[:,0]>0.) and np.max(abs(steps))<.06


def test_angular_overhang_must_still_cross_the_pad_and_have_both_fingers():
    base=sample('ordinary').sleeve
    jaw=np.array([923.05,441.])
    s=replace(base,jaw_center_px=jaw,jaw_left_px=jaw-[48.,0.],jaw_right_px=jaw+[48.,0.],
              jaw_confidence=.85,shoulder=jaw+[7.9,53.35],top=jaw+[-7.8,-52.58],
              width_px=40.,tilt_deg=4.1)
    points=landmarks(s)
    assert points is not None
    assert predict(points,10).xyz[1]>.8
    for change in (dict(top=s.top+[9.,0.]),dict(tilt_deg=5.1),dict(support=8),
                   dict(jaw_left_px=None),dict(jaw_right_px=None),dict(shoulder_observed=False)):
        assert landmarks(replace(s,**change)) is None


def test_short_profile_does_not_bootstrap_on_duplicate_or_obstructed_frames():
    base=sample('ordinary').sleeve
    jaw=np.array([927.22,435.22])
    s=replace(base,jaw_center_px=jaw,jaw_left_px=jaw-[48.,0.],jaw_right_px=jaw+[48.,0.],
              jaw_confidence=.85,shoulder=jaw+[1.78,52.62],top=jaw+[.4,-48.39],width_px=40.32)
    tracker=GraspReference()
    step=40_000_000
    frame=NS(ns=10*step,age=.01,generation=1)
    obs=NS(cam=object(),sleeve=s,wrist=frame,seat=None)
    for _ in range(5):tracker.observe(obs,frame.ns)
    assert tracker.fit(frame.ns) is None
    for _ in range(2):
        frame.ns+=step
        tracker.observe(obs,frame.ns)
    assert tracker.fit(frame.ns) is not None
    # An unrelated free tip is insufficient to establish hand registration.
    cfg=profile();cfg['tip_mm']=142.
    assert not tracker.establish(cfg,frame.ns,lambda *args,**kw:None)
    assert tracker.initial is None
    frame.ns+=step
    obs.seat=NS(stamp=frame.ns,obstructed=True)
    tracker.observe(obs,frame.ns)
    assert tracker.fit(frame.ns) is None


@pytest.mark.parametrize('rate',[.06,-.06,.10])
def test_short_grasp_extrapolation_needs_both_lower_walls(rate):
    y,x=np.ogrid[:340,:280]
    centre=140.+rate*(y-158.)
    def axis(mask):
        image=np.where(mask,115.,191.).astype(np.float32)
        return gp._lower_axis(cv.GaussianBlur(image,(7,7),1.25),0.,140.,34.,152)
    single=axis(x<centre+17.)
    assert single==(0.,140.)
    both=axis(abs(x-centre)<17.)
    if abs(rate)>.08:
        assert both is None
    else:
        slope,offset=both
        assert abs(slope-rate)<.003
        assert abs(offset+158.*slope-140.)<.01
