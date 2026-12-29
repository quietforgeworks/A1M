import numpy as np

from paper_ring_flow import RingCycle
from r1_control.paper_landing_calibration import replay_bias, sheet_pose


TEMPLATE = np.array([
    [-72., 26.], [-30., 39.], [20., 28.], [65., 3.], [30., -45.], [-43., -52.],
])
TEMPLATE -= TEMPLATE.mean(axis=0)


def at_pose(center, angle):
    heading = sheet_pose(TEMPLATE)[2]
    theta = np.radians(angle-heading)
    cos, sin = np.cos(theta), np.sin(theta)
    return TEMPLATE @ np.array([[cos,sin],[-sin,cos]])+center


def test_replay_uses_measured_paper_pose_and_limits_initial_shift():
    layout=at_pose([-11.,-355.],-10.)
    shift=replay_bias(1,layout)
    assert shift[0]>0. and shift[1]<0.
    assert np.linalg.norm(shift)<=4.
    unknown_pose=at_pose([-11.,-355.],110.)
    np.testing.assert_array_equal(replay_bias(1,unknown_pose),np.zeros(2))
    np.testing.assert_array_equal(replay_bias(1,None),np.zeros(2))
    np.testing.assert_array_equal(replay_bias(1,layout+[150.,0.]),np.zeros(2))


def test_online_bias_stops_applying_after_paper_rotates_about_same_target():
    layout=at_pose([-11.,-355.],-10.)
    ring=0
    center=layout[ring]
    cycle=RingCycle(count=6)
    original=cycle.landing_bias(ring,center,layout)
    cycle.learn_bias(original+[3.,-2.],ring,center,layout)
    assert cycle.landing_bias(ring,center,layout)[0]>original[0]
    moved=at_pose([-11.,-355.],100.)
    moved+=center-moved[ring]
    fresh=RingCycle(count=6)
    np.testing.assert_allclose(cycle.landing_bias(ring,center,moved),
                               fresh.landing_bias(ring,center,moved))


def test_new_session_increment_tapers_by_pose_and_does_not_fill_missing_ring():
    from r1_control.paper_landing_calibration import recent_residual_bias

    layout=at_pose([-86.95,-359.54],-61.98)
    correction=recent_residual_bias(5,layout)
    assert correction[0]>0 and correction[1]<0
    assert np.linalg.norm(correction)<=2.5
    np.testing.assert_array_equal(recent_residual_bias(1,layout),np.zeros(2))
    np.testing.assert_array_equal(recent_residual_bias(5,at_pose([-86.95,-359.54],5.)),np.zeros(2))


def test_latest_residual_is_bounded_and_disappears_outside_surveyed_table():
    from r1_control.paper_landing_calibration import latest_target_bias

    layout=at_pose([-50.,-333.],-16.5)
    delta=latest_target_bias(0,layout)
    assert 0. < np.linalg.norm(delta) <= 3.
    assert delta[0]>0. and delta[1]<0.
    np.testing.assert_array_equal(latest_target_bias(0,layout+[200.,0.]),np.zeros(2))
    np.testing.assert_array_equal(latest_target_bias(0,None),np.zeros(2))


def test_r713_correction_uses_heading_and_same_ring_at_measured_pose():
    from r1_control.paper_landing_calibration import after_r712_bias
    layout=at_pose([-6.5,-336.3],-65.8)
    rows=np.array([[0,1,-6.5,-336.3,-65.8,7.,-6.],
                   [1,1,-6.5,-336.3,-66.2,8.,-5.],
                   [0,0,-6.5,-336.3,-65.8,-5.,6.]])
    second_ring=after_r712_bias(1,layout,samples=rows)
    first_ring=after_r712_bias(0,layout,samples=rows)
    assert second_ring[0]>0 and second_ring[1]<0
    assert first_ring[0]<0 and first_ring[1]>0
    assert np.linalg.norm(second_ring)<=3.4
    np.testing.assert_array_equal(after_r712_bias(2,layout,samples=rows),np.zeros(2))
    np.testing.assert_array_equal(after_r712_bias(1,at_pose([-6.5,-336.3],-100.),samples=rows),np.zeros(2))
    np.testing.assert_array_equal(after_r712_bias(1,layout+[50.,0.],samples=rows),np.zeros(2))



def test_r714_increment_is_specific_to_ring_and_close_sheet_pose():
    from r1_control.paper_landing_calibration import after_r713_bias

    layout=at_pose([-78.4,-326.7],-64.3)
    correction=after_r713_bias(2,layout)
    assert correction[0]>0 and correction[1]<0
    assert np.linalg.norm(correction)<=2.5
    np.testing.assert_array_equal(after_r713_bias(2,at_pose([-78.4,-326.7],-86.)),np.zeros(2))
    np.testing.assert_array_equal(after_r713_bias(2,layout+[34.,0.]),np.zeros(2))


def test_manual_landing_offset_moves_first_aim_once(monkeypatch):
    from types import SimpleNamespace as S
    import paper_ring_flow as paper

    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    flow.m=S(paper_landing_offset_mm=np.array([-.5,0.]))
    flow.calibrated_release_z=lambda *_:39.
    task=S(pose=lambda _:(np.zeros(3),np.eye(3)),orientation=np.eye(3),
           grip=np.array([0.,0.,38.]),loaded_gap=14.5,env={})
    monkeypatch.setattr(paper,"tool",lambda _:np.eye(4))
    monkeypatch.setattr(paper,"_ik",lambda goal,*_:np.r_[goal,np.zeros(4)])
    monkeypatch.setattr(paper,"smooth_descent",paper.segment)
    monkeypatch.setattr(paper,"verify_segment",lambda *a,**k:None)

    aim=np.array([10.,-330.])
    path,goal,_=flow.plan_down_from(task,np.zeros(7),{"z":0.},aim,np.zeros(3),.2)
    np.testing.assert_allclose(goal,[9.5,-330.,39.])
    np.testing.assert_allclose(path(1.)[:3],goal)
    np.testing.assert_allclose(aim,[10.,-330.])


def test_next_ring_uses_full_previous_error_once_without_accumulation():
    cycle=RingCycle(count=6)
    layout=at_pose([-20.,-330.],-14.)
    cycle.advance(0)
    cycle.record_next_ring_error(0,layout,np.array([7.,-3.]))
    np.testing.assert_array_equal(cycle.next_ring_correction(1,layout),[-7.,3.])
    np.testing.assert_array_equal(cycle.next_ring_correction(2,layout),[0.,0.])

    cycle.advance(1)
    np.testing.assert_array_equal(cycle.next_ring_correction(2,layout),[0.,0.])
    cycle.record_next_ring_error(1,layout,np.array([-2.,4.]))
    np.testing.assert_array_equal(cycle.next_ring_correction(2,layout),[2.,-4.])
    cycle.advance(2)
    np.testing.assert_array_equal(cycle.next_ring_correction(3,layout),[0.,0.])


def test_confirmed_paper_move_clears_all_runtime_landing_adjustments():
    cycle=RingCycle(count=6)
    layout=at_pose([-20.,-330.],-14.)
    cycle.advance(0)
    cycle.record_next_ring_error(0,layout,np.array([2.,-3.]))
    center=layout[0]
    cycle.learn_bias(cycle.landing_bias(0,center,layout)+[2.,1.],0,center,layout)
    cycle.learn_release_offset(np.array([1.,2.,.5]),0,center)
    assert cycle.local_bias and cycle.release_offsets and cycle.next_drop_error is not None

    moved=at_pose([-20.,-330.],35.)
    np.testing.assert_array_equal(cycle.next_ring_correction(1,moved),[0.,0.])
    assert cycle.sync_landing_layout(moved)
    assert not cycle.local_bias and not cycle.release_offsets and cycle.next_drop_error is None

    cycle.advance(1)
    cycle.record_next_ring_error(1,moved,np.array([3.,-4.]))
    np.testing.assert_array_equal(cycle.next_ring_correction(2,moved),[-3.,4.])


def test_first_aim_uses_manual_offset_independently_of_previous_ring():
    from types import SimpleNamespace as S
    import paper_ring_flow as paper

    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    flow.m=S(paper_landing_offset_mm=np.array([-.5,0.]))
    flow.cycle=RingCycle(count=6)
    layout=at_pose([-20.,-330.],-14.)
    aim=np.array([10.,-330.])
    flow.cycle.advance(0)
    flow.index=1
    flow.cycle.record_next_ring_error(0,layout,np.array([7.,-3.]))
    np.testing.assert_array_equal(flow.landing_aim(aim,layout),[9.5,-330.])
    np.testing.assert_array_equal(flow.landing_aim(aim,layout),[9.5,-330.])
    flow.cycle.advance(1)
    flow.index=2
    np.testing.assert_array_equal(flow.landing_aim(aim,layout),[9.5,-330.])
    np.testing.assert_array_equal(aim,[10.,-330.])
