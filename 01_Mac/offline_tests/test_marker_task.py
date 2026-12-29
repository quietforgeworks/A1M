from pathlib import Path

import numpy as np
import pytest

from r1_control.camera_calibration import load
from r1_control.marker_task import MarkerCycle, plan, rehearsal, scene_from_file


DEMO = Path(__file__).resolve().parents[2] / "记号笔预演" / "合成场景.json"


def test_synthetic_rgb_to_four_dot_contacts_and_return():
    scene = scene_from_file(DEMO)
    assert [len(scene[key]["centers_px"]) for key in ("left", "right")] == [2, 2]
    steps = plan(scene)
    contacts = [p for p in steps if p.evidence == "dot_confirmed"]
    calibration = load()
    assert len(contacts) == 4
    for contact, side, pixel in zip(contacts, ["left"]*2 + ["right"]*2,
                                   scene["left"]["centers_px"] + scene["right"]["centers_px"]):
        expected = calibration.pixel_to_legacy_plane_m(pixel, z_m=scene[side]["paper_z_mm"]/1000)
        np.testing.assert_allclose(contact.tip_mm, expected*1000)
    np.testing.assert_allclose(steps[4].grip_mm, np.asarray(steps[3].grip_mm) + [0, 0, 100])
    placed = next(s for s in steps if s.evidence == "seated_confirmed")
    np.testing.assert_allclose(placed.grip_mm, steps[1].grip_mm)
    assert rehearsal(DEMO, lambda *_: None, lambda: False) == steps


def test_missing_circle_stale_evidence_and_cancel_stop_progression():
    scene = scene_from_file(DEMO)
    steps = plan(scene)
    scene["right"]["centers_px"].pop()
    with pytest.raises(ValueError, match="四圈"):
        plan(scene)
    cycle = MarkerCycle(steps)
    with pytest.raises(ValueError, match="wrist_pose_confirmed"):
        cycle.confirm(1, "arrived")
    with pytest.raises(ValueError, match="新的观测"):
        cycle.confirm(1, "wrist_pose_confirmed")
    cycle.confirm(2, "wrist_pose_confirmed")
    cycle.stop()
    with pytest.raises(RuntimeError, match="中止"):
        cycle.confirm(3, "arrived")
    assert cycle.index == 1
    with pytest.raises(RuntimeError, match="取消"):
        rehearsal(DEMO, lambda *_: None, lambda: True)


def test_marker_pace_matches_existing_cartesian_targets():
    from r1_control.marker_live import requested_peak

    for contact, nominal in [(True, .207), (False, .36)]:
        assert requested_peak(0., 1.5, contact=contact) == 0.
        assert requested_peak(.5, 1.5, contact=contact) == pytest.approx(nominal / 4)
        assert requested_peak(2., 1.5, contact=contact) == pytest.approx(nominal)
        assert requested_peak(5., 1.5, contact=contact) == pytest.approx(1.5)
        assert requested_peak(5., .3, contact=contact) == pytest.approx(.3)
