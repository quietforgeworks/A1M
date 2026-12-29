"""Global image evidence never grants insertion authority. No hardware imports."""
from types import SimpleNamespace as NS
import numpy as np
import pytest
from r1_control.usbc.global_motion import Forecast,GlobalMotion,Observation,detect_candidates,load_weights
from r1_control.usbc.tracking import Tracker,Snapshot,draw_forecast
from r1_control.usbc.synthetic import render
from r1_control.usbc.vision import global_face

T=42_000_000_000
def seen(x,y=320,score=.99,axis=None):
    return Observation(np.array([x,y],float),score,None if axis is None else np.asarray(axis,float),.94)

def update(tr,t,*cues,im=None):
    return tr.update(T+round(t*1e9),cues,im)

def acquire(tr):
    assert update(tr,0.,seen(319.8))[0] is None
    assert update(tr,.04,seen(320.3))[0] is None
    return update(tr,.08,seen(320.))

def test_first_estimate_requires_three_real_exposures():
    tr=GlobalMotion();p,f=acquire(tr)
    assert f.observed and not f.coasting and f.age_s==0.
    np.testing.assert_allclose(p,[320.,320.])
    assert update(tr,.08,seen(415.))==(None,None)
    assert update(tr,.07,seen(415.))==(None,None)
    p,f=update(tr,.12)
    assert p is None and f.coasting and f.age_s==pytest.approx(.04)
    assert f.measured_ns==T+80_000_000
    np.testing.assert_allclose(f.xy,[320.,320.],atol=.25)

@pytest.mark.parametrize('velocity',[(0.,72.),(87.,0.),(-84.,-45.),(165.,52.)])
def test_tracking_uneven_buffers_and_short_dropout(velocity):
    tr=GlobalMotion()
    v=np.array(velocity)
    for s in (0.,.033,.086,.127,.162,.200,.249):
        pos=np.array([305.,330.])+v*s
        p,f=update(tr,s,seen(*pos))
    np.testing.assert_allclose(f.velocity,v,atol=.1)
    np.testing.assert_allclose(p,pos)
    np.testing.assert_allclose(f.predict_ahead(.065),pos+v*.065,atol=.5)
    p,occluded=update(tr,.315)
    assert p is None and occluded.coasting
    np.testing.assert_allclose(occluded.xy,pos+v*.066,atol=.6)
    assert occluded.confidence<f.confidence
    assert occluded.uncertainty_px>f.uncertainty_px
    assert np.linalg.norm(occluded.predict_ahead(1.)-occluded.xy)<=26.001
    assert occluded.predict_ahead(-.1) is None and occluded.predict_ahead(np.nan) is None

def test_frame_gap_discards_dynamics_and_identity():
    tr=GlobalMotion();acquire(tr)
    assert update(tr,.501,seen(370.))==(None,None)
    assert update(tr,.54,seen(370.))==(None,None)
    p,hint=update(tr,.59,seen(370.))
    np.testing.assert_array_equal(p,[370.,320.])
    np.testing.assert_array_equal(hint.velocity,[0.,0.])

def test_competing_far_feature_cannot_steer_from_one_frame():
    tr=GlobalMotion();acquire(tr)
    p,f=update(tr,.12,seen(217.,370.))
    assert p is None and f.predict_ahead(0.) is None
    p,f=update(tr,.16,seen(217.,370.),seen(320.5,320.,.94))
    assert f.observed
    np.testing.assert_allclose(p,[320.5,320.])
    for s in [.20,.24]:assert update(tr,s,seen(411.,324.))[0] is None
    p,f=update(tr,.28,seen(412.,324.))
    np.testing.assert_allclose(p,[412.,324.])
    assert len(f.history)==3

def test_unobserved_for_long_interval_only_last_hint_can_survive():
    tr=GlobalMotion();acquire(tr)
    dark=np.zeros((480,640,3),np.uint8)
    for i in range(1,40):
        p,f=update(tr,.08+i*.2,im=dark)
        assert p is None and f is not None
    assert f.coasting and f.predict_ahead(0.) is None and f.source=='last'
    assert update(tr,8.08)==(None,None)

def test_no_direction_from_missing_or_stale_measurement():
    tr=GlobalMotion()
    for i in range(8):
        p,f=update(tr,.04*i,seen(300.,axis=(0.,(-1.)**i)))
    assert f.axis_confidence>.6 and abs(abs(f.direction_rad)-np.pi/2)<1e-6
    p,f=update(tr,.53)
    assert p is None and f.axis_confidence<.6
    p,f=update(tr,.79)
    assert f.axis_px is None and f.direction_rad is None

def test_plug_hole_and_markers_are_not_multiple_chargers():
    frame,_=render((480,640),(348,311),.55,-21.,0.,1.,'clear',42)
    prior=frame.copy()
    tr=GlobalMotion()
    for i in range(3):
        cues=detect_candidates(frame,global_face)
        p,f=tr.update(T+i*40_000_000,cues,frame)
    np.testing.assert_allclose(p,[348.,311.],atol=.8)
    assert f.observed and f.axis_confidence>.55
    np.testing.assert_array_equal(frame,prior)
    assert len(load_weights())==6

def test_preview_draws_coast_and_real_differently_on_copy_only():
    tr=GlobalMotion();p,first=acquire(tr)
    _,lost=update(tr,.16)
    image=np.full((480,640,3),202,np.uint8)
    scene=NS(age=.01,image=image,native_color=None,seq=3)
    tracker=Tracker()
    obs=tracker.preview(Snapshot(None,scene,None,p,None,None,forecast=first))
    pred=tracker.preview(Snapshot(None,scene,None,None,None,None,forecast=lost))
    assert '实测' in obs['sceneNote'] and '遮挡' in pred['sceneNote']
    assert (obs['scene']!=pred['scene']).any() and np.all(image==202)
