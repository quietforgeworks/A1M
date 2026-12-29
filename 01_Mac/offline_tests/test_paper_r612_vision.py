import numpy as np

from paper_ring_flow import RingCycle, combine_wrist_delivery


def test_high_transfer_fusion_is_bounded_and_rejects_conflicting_wrist_frames():
    aim=np.array([21.,-354.])
    held=np.zeros(3)
    single=[(aim+np.array([2.,0.]),None,True)]
    refined,_,count=combine_wrist_delivery(aim,held,single)
    assert count==1
    assert 0.<np.linalg.norm(refined-aim)<.7

    arc=(aim+np.array([2.,0.]),None,False)
    disagree=(aim+np.array([-2.,0.]),None,True)
    assert combine_wrist_delivery(aim,held,[arc])[2]==0
    assert combine_wrist_delivery(aim,held,[arc,disagree])[2]==0

    a=(aim+np.array([3.,-1.]),np.array([.7,0.,0.]),False)
    b=(aim+np.array([3.5,-.9]),np.array([.8,0.,0.]),True)
    refined,adjusted,count=combine_wrist_delivery(aim,held,[a,b])
    assert count==2
    np.testing.assert_allclose(refined,aim+[3.25,-.95])
    np.testing.assert_allclose(adjusted,[.75,0.,0.])


def test_per_ring_held_out_prior_is_horizontal_local_and_conservative_for_ring_one():
    cycle=RingCycle(6)
    center=np.array([21.,-354.])
    np.testing.assert_allclose(cycle.planned_release_offset(0,center),np.zeros(3))
    for ring in range(1,6):
        correction=cycle.planned_release_offset(ring,center)
        np.testing.assert_allclose(np.linalg.norm(correction),2.)
        assert correction[2]==0.
        np.testing.assert_allclose(
            cycle.planned_release_offset(ring,center+[200.,0.]),np.zeros(3))
    cycle.learn_release_offset(np.array([-.4,-2.4,4.8]),1,center)
    refined=cycle.planned_release_offset(1,center)
    assert 0.<np.linalg.norm(refined[:2])<=2.
    assert 0.<refined[2]<=1.5


def test_wrist_overlay_uses_observed_contour_in_original_image_coordinates():
    import json
    from pathlib import Path

    import cv2 as cv

    from paper_ring_flow import PAPER_WRIST_OVERHEAD_DELTA
    from paper_wrist import full_ring_center

    root=Path(__file__).parent/"fixtures"/"paper_wrist"
    checkpoint=json.loads((root/"checkpoints.json").read_text())[0]
    image=np.full((360,640,3),185,dtype=np.uint8)
    patch=cv.imread(str(root/f'frame-{checkpoint["frame"]}.png'))
    height,width=patch.shape[:2]
    x,y=checkpoint["left"],checkpoint["top"]
    image[y:y+height,x:x+width]=patch
    overlay={}
    aim=np.asarray(checkpoint["aim_mm"])+PAPER_WRIST_OVERHEAD_DELTA
    assert full_ring_center(image,checkpoint["joints_deg"],aim,checkpoint["radius_mm"],
                            overlay=overlay) is not None
    assert overlay["ring_outline_closed"] is True
    assert np.linalg.norm(overlay["ring_center"]-checkpoint["center_px"])<1.
    outline=np.asarray(overlay["ring_outline"])
    assert len(outline)>=12
    assert np.all(outline.min(axis=0)>=[x,y])
    assert np.all(outline.max(axis=0)<[x+width,y+height])


def test_wrist_ink_only_cannot_override_global_anchor_with_unconfirmed_arc_pair():
    aim=np.array([21.,-354.])
    held=np.zeros(3)
    left=(aim+np.array([8.5,0.]),None,False)
    right=(aim+np.array([9.,0.]),None,False)
    refined,adjusted,count=combine_wrist_delivery(aim,held,[left,right])
    np.testing.assert_array_equal(refined,aim)
    np.testing.assert_array_equal(adjusted,held)
    assert count==0

    refined,adjusted,count=combine_wrist_delivery(aim,held,[left,(right[0],None,True)])
    assert count==2
    np.testing.assert_allclose(refined,aim+[2.,0.])
    np.testing.assert_array_equal(adjusted,held)
