from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import pytest

import paper_ring_flow as paper
import perception
from r1_control.camera_calibration import load


def recorded_ambiguity():
    fixture=Path(__file__).parent/"fixtures"/"paper_r614"/"scene-2399.png"
    patch=cv.imread(str(fixture))
    assert patch is not None
    image=np.full((480,640,3),222,np.uint8)
    image[275:380,255:400]=patch
    return image


def test_scene_2399_is_one_cell_despite_two_threshold_fragments():
    image=recorded_ambiguity()
    with pytest.raises(ValueError,match="有多个电池"):
        perception.small(image)
    candidates=perception._small_candidates(image)
    assert len(candidates)>=2
    assert perception._same_battery_body(candidates[0],candidates[1])
    chosen=perception.paper_battery(image)
    assert chosen["rect"]==(306,319,8,18)
    assert np.linalg.norm(chosen["center"]-[-69.78,-312.38])<1.


def test_live_hover_uses_tracked_cell_in_the_recorded_error_frame(monkeypatch):
    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    flow.position="hover"
    flow.task=SimpleNamespace(obj={"rect":(306,319,8,18),"center":np.array([-69.78,-312.38]),
                                   "cap":np.array([309.2,316.5])})
    flow.source_change=("previous",np.zeros(2))
    monkeypatch.setattr(paper,"projected",lambda _:np.zeros((480,640),dtype=bool))
    frame=SimpleNamespace(image=recorded_ambiguity(),seq=2399,age=.01)
    flow.check_live_pick(frame,state={})
    assert flow.source_change is None


def test_distinct_cells_require_a_unique_tracked_match(monkeypatch):
    def candidate(x, y, score):
        return {"rect":(x,310,8,17),"cap":np.array([x+4,307.]),
                "center":np.array([y,-320.]),"score":score}
    a,b=candidate(300,0.,6.),candidate(328,40.,7.)
    monkeypatch.setattr(perception,"_small_candidates",lambda *_a,**_k:[b,a])
    image=np.zeros((480,640,3),dtype=np.uint8)
    assert perception.paper_battery(image) is None
    assert perception.paper_battery(image,expected=[20.,-320.]) is None
    assert perception.paper_battery(image,expected=[3.,-320.]) is a
    occlusion=np.zeros((480,640),dtype=bool)
    occlusion[310:327,328:336]=True
    assert perception.paper_battery(image,occlusion=occlusion) is a


def test_rectified_ring_center_removes_perspective_from_known_paper_geometry():
    calibration=load()
    center=np.array([15.,-360.])
    angles=np.linspace(0.,2*np.pi,180,endpoint=False)
    points=center+31.*np.column_stack((np.cos(angles),np.sin(angles)))
    pixels=np.array([calibration.project_legacy_world_m(np.r_[p/1000.,0.]) for p in points])
    grey=np.full((480,640),220,np.uint8)
    cv.polylines(grey,[np.rint(pixels*16).astype(np.int32)],True,35,2,cv.LINE_AA,shift=4)
    ordinary,_,_,metric=paper.paper_ring_interiors(grey,calibration,6,with_metric=True)
    assert len(metric)==1
    assert np.linalg.norm(metric[0]-center)<np.linalg.norm(ordinary[0]-center)
    assert np.linalg.norm(metric[0]-center)<.5


def test_occluded_foot_is_fused_only_when_two_fits_agree(monkeypatch):
    def fail_partial(_im,_q,_xy,_z,*,allow_partial=False):
        if not allow_partial:
            raise paper.VisionLoss("夹爪遮挡一侧")
        return np.array([10.6,20.4])
    monkeypatch.setattr(paper,"projected_battery_bottom",fail_partial)
    monkeypatch.setattr(paper,"visible_bottom_arc",lambda *_a,**_k:np.array([10.,20.]))
    result=paper.held_wrist_bottom(None,None,np.array([10.,20.,3.]),{})
    np.testing.assert_allclose(result,[10.3,20.2])
    monkeypatch.setattr(paper,"visible_bottom_arc",lambda *_a,**_k:np.array([7.,25.]))
    assert paper.held_wrist_bottom(None,None,np.array([10.,20.,3.]),{}) is None


def test_top_of_shaft_fragment_does_not_look_like_a_moved_tracked_cell(monkeypatch):
    image=recorded_ambiguity()
    first,fragment=perception._small_candidates(image)[:2]
    monkeypatch.setattr(perception,"_small_candidates",lambda *_a,**_k:[fragment,first])
    assert perception.paper_battery(image,expected=first["center"],tracked=first) is first
    monkeypatch.setattr(perception,"_small_candidates",lambda *_a,**_k:[fragment])
    assert perception.paper_battery(image,expected=first["center"],tracked=first) is None
