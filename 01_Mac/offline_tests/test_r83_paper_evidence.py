import cv2 as cv
import numpy as np

from paper_ring_flow import PaperRingFlow
from paper_wrist import neighboring_ring_center, registered_ring_center
from test_paper_wrist_closed_loop import EXPECTED, Q, UNIT, project


def test_covered_target_from_visible_neighbor_contours():
    predicted=EXPECTED+np.array([[0.,0.],[-38.,-22.],[38.,-22.],[0.,41.]])
    offset=np.array([4.,-3.])
    radii=[12.,9.,13.,17.]
    image=np.full((360,640,3),196,np.uint8)
    # Leave the target entirely blank. There is no target contour to fit.
    for i in (1,2,3):
        points=np.column_stack((predicted[i]+offset+radii[i]*UNIT,np.zeros(len(UNIT))))
        cv.polylines(image,[np.rint(project(points)*16).astype(np.int32)],True,
                     (33,33,33),2,cv.LINE_AA,4)
    recovered=neighboring_ring_center(image,Q,predicted,radii,0)
    np.testing.assert_allclose(recovered,predicted[0]+offset,atol=1.2)


def test_layout_rejects_mutually_inconsistent_neighbors():
    layout=np.array([[0.,0.],[-38.,-22.],[38.,-22.]])
    assert registered_ring_center(layout,{1:layout[1]+[5.,1.],2:layout[2]+[-7.,0.]},0) is None


def test_replay_large_uncorroborated_updates_cannot_accumulate_a_large_net_shift():
    # Representative first large correction observed at the third ring.
    observed=np.array([-19.604,-18.758])
    total=np.zeros(2)
    budget=30.
    for _ in range(5):
        step=PaperRingFlow.bounded_wrist_trim(observed,budget,total,False)
        if step is None:
            break
        assert np.linalg.norm(step)<=6.+1e-10
        total+=step
        budget-=np.linalg.norm(step)
    np.testing.assert_allclose(np.linalg.norm(total),10.)


def test_corroborated_updates_still_allow_full_configured_budget():
    total=np.zeros(2)
    budget=30.
    for _ in range(3):
        step=PaperRingFlow.bounded_wrist_trim(np.array([25.,0.]),budget,total,True)
        total+=step
        budget-=np.linalg.norm(step)
    np.testing.assert_allclose(total,[30.,0.])
    assert PaperRingFlow.bounded_wrist_trim(np.array([1.,0.]),budget,total,True) is None
