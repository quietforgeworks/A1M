from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import pytest

from paper_boundary import observe_paper_boundary
from paper_ring_flow import PaperRingFlow, PaperRings, paper_ring_interiors
from perception import VisionLoss
from r1_control.camera_calibration import load
from r1_control.paper_preview import draw_paper_targets, matching_paper_snapshot, paper_targets


@pytest.mark.parametrize(("sample","minimum"), [("r612-650",3),("r612-2100",4),("r614-650",2)])
def test_real_tape_reflections_outside_the_rotated_sheet_are_excluded(sample,minimum):
    crop=cv.imread(str(Path(__file__).parent/"fixtures"/"paper_r615"/f"{sample}.png"))
    assert crop is not None
    frame=np.full((480,640,3),220,dtype=np.uint8)
    frame[263:447,229:519]=crop
    gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
    cal=load()
    _,_,raw=paper_ring_interiors(gray,cal,6)
    assert np.any(raw[:,0]>450)
    boundary=observe_paper_boundary(frame,cal)
    assert boundary is not None
    _,_,filtered=paper_ring_interiors(gray,cal,6,boundary=boundary)
    assert len(filtered)>=minimum
    assert np.all(filtered[:,0]<440)


def test_preview_rejects_prior_frame_or_camera_generation():
    result=((8,14),[],{})
    assert matching_paper_snapshot(SimpleNamespace(generation=8,seq=14),result) is result
    assert matching_paper_snapshot(SimpleNamespace(generation=8,seq=15),result) is None
    assert matching_paper_snapshot(SimpleNamespace(generation=9,seq=14),result) is None
    assert matching_paper_snapshot(None,result) is None


def test_hidden_ring_has_no_green_outline_and_visible_id_does_not_shift():
    image=np.zeros((60,60,3),dtype=np.uint8)
    hidden=dict(center=[5.,-260.],ring_number=1,contour=None,observed_px=None)
    seen=dict(center=[25.,-285.],ring_number=4,contour=np.array([[24,37],[29,31],[39,38],[30,46]]),
              observed_px=np.array([30,38]))
    canvas=draw_paper_targets(image,[hidden,seen],None)
    assert canvas[0:15,0:15].sum()==0
    assert canvas[37:40,29:32].sum()!=0
    assert image.sum()==0
    payload=paper_targets([seen],None)
    assert payload["markerTargets"]["ringIds"]==[4]


def test_dropped_exposure_resets_consecutive_paper_confirmation():
    f=PaperRingFlow.__new__(PaperRingFlow)
    f.m=SimpleNamespace(poll=lambda:None)
    frames=iter([SimpleNamespace(seq=i,age=.01) for i in range(1,5)])
    f.fresh=lambda **_:next(frames)
    target=dict(center=np.array([1.,-330.]),layout_xy=np.zeros((6,2)))
    def same(frame):
        if frame.seq==2:
            raise VisionLoss("纸面信号失效")
        return target
    f.target_from_frame=same
    assert f.observations()[0].seq==4


def test_registration_copy_keeps_preview_adjustments_out_of_task_tracking():
    task=PaperRings(expected_count=6)
    task.reference=np.arange(12,dtype=float).reshape(6,2)
    task.previous=task.reference.copy()
    task.radii=np.ones(6)
    saved=task.registration()
    preview=PaperRings(expected_count=6)
    preview.use_registration(saved)
    preview.metric_offsets[0,0]=2.
    preview.previous[0,0]=99.
    assert saved["metric_offsets"][0,0]==0.
    assert task.previous[0,0]==0.
