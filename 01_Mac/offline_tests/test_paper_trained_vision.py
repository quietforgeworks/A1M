import numpy as np
import pytest

import paper_ring_flow as paper
import paper_training_vision as learned
import perception


def test_dark_scene_fallback_requires_existing_hint_and_unique_candidate(monkeypatch):
    frame=np.zeros((480,640,3),dtype=np.uint8)
    expected=np.array([20.,-320.])
    created=[]
    candidate=dict(center=expected.copy(),cap=np.array([320.,340.]),rect=(315,340,10,20),score=3.)
    monkeypatch.setattr(perception,"_small_candidates",lambda _:[])
    monkeypatch.setattr(perception,"small",lambda _:None)
    def detect(*_,**kwargs):
        created.append(kwargs)
        return [candidate]
    monkeypatch.setattr(learned,"classify",detect)
    assert perception.paper_battery(frame) is None
    assert created==[]
    assert perception.paper_battery(frame,expected=expected)["method"]=="trained_projected_cap_body"
    np.testing.assert_array_equal(created[0]["expected"],expected)
    monkeypatch.setattr(learned,"classify",lambda *_,**__: [candidate,dict(candidate,center=expected+[10.,0.])])
    assert perception.paper_battery(frame,expected=expected) is None


def test_wrist_trained_fallback_rejects_outside_handoff_window(monkeypatch):
    frame=np.zeros((360,640,3),dtype=np.uint8)
    expected=np.array([20.,-320.])
    def missing(*_,**__):
        raise paper.VisionLoss("missing geometry")
    monkeypatch.setattr(paper,"_side_battery",missing)
    monkeypatch.setattr(paper,"normalize_light",lambda _:None)
    candidate=dict(center=expected+[9.,0.],bottom=np.array([312.,190.]),rect=(300,155,20,35))
    monkeypatch.setattr(learned,"classify",lambda *_,**__: [candidate])
    with pytest.raises(paper.VisionLoss,match="missing geometry"):
        paper.side_battery(frame,np.zeros(7),expected,50.5,near=True)
    np.testing.assert_allclose(paper.side_battery(frame,np.zeros(7),expected,50.5,near=False),
                              candidate["center"])
    candidate["center"]=expected+[23.,0.]
    with pytest.raises(paper.VisionLoss,match="missing geometry"):
        paper.side_battery(frame,np.zeros(7),expected,50.5,near=False)
    candidate["center"]=expected+[3.,0.]
    overlay={}
    np.testing.assert_allclose(paper.side_battery(frame,np.zeros(7),expected,50.5,near=True,overlay=overlay),
                              candidate["center"])
    assert overlay["battery_method"]=="trained_projected_cap_body"


def test_wrist_lower_shaft_retry_is_hover_only(monkeypatch):
    frame=np.zeros((360,640,3),dtype=np.uint8)
    expected=np.array([20.,-320.])
    def missing(*_,**__):
        raise paper.VisionLoss("missing geometry")
    monkeypatch.setattr(paper,"_side_battery",missing)
    monkeypatch.setattr(paper,"projected_hover_battery",missing)
    monkeypatch.setattr(paper,"normalize_light",lambda _:None)
    monkeypatch.setattr(learned,"classify_lowlight_wrist",lambda *_,**__:[])
    candidate=dict(center=expected+[12.,0.],bottom=np.array([312.,190.]),rect=(300,155,20,35))
    monkeypatch.setattr(learned,"classify",lambda *_,lower_body=False,**__: [candidate] if lower_body else [])
    with pytest.raises(paper.VisionLoss,match="missing geometry"):
        paper.side_battery(frame,np.zeros(7),expected,50.5,near=True)
    overlay={}
    np.testing.assert_allclose(paper.side_battery(frame,np.zeros(7),expected,50.5,near=False,overlay=overlay),
                               candidate["center"])
    assert overlay["battery_method"]=="trained_projected_lower_body"


def test_lowlight_wrist_requires_original_cap_chroma(monkeypatch):
    frame=np.full((160,180,3),120,dtype=np.uint8)
    frame[:,10:70]=30
    expected=np.array([20.,-320.])
    candidate=dict(center=expected,cap=np.array([82.,82.]),rect=(70,71,24,40))
    monkeypatch.setattr(learned,"pixel",lambda *_:np.array([82.,82.]))
    monkeypatch.setattr(learned,"classify",lambda *_,**__:[candidate])
    def classify():
        return learned.classify_lowlight_wrist(frame,q=np.zeros(7),expected=expected,
                                              height=50.5,base_z=0.)
    assert classify()==[]
    frame[75:90,75:90]=[15,67,119]
    assert classify()==[candidate]
