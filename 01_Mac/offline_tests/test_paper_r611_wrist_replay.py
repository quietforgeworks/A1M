"""Four high checkpoints from the 20:21 workshop recording."""
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from paper_ring_flow import PAPER_WRIST_OVERHEAD_DELTA, fused_paper_aim
from paper_wrist import full_ring_center
from wrist import pixel


FIXTURES = Path(__file__).parent / "fixtures" / "paper_wrist"
CHECKPOINTS = json.loads((FIXTURES / "checkpoints.json").read_text())


@pytest.mark.parametrize("checkpoint", CHECKPOINTS, ids=lambda row: f'frame-{row["frame"]}')
def test_high_wrist_finds_the_annotated_ring(checkpoint):
    patch = cv.imread(str(FIXTURES / f'frame-{checkpoint["frame"]}.png'))
    assert patch is not None
    height, width = patch.shape[:2]
    left, top = checkpoint["left"], checkpoint["top"]
    image = np.full((360, 640, 3), 185, dtype=np.uint8)
    image[top:top + height, left:left + width] = patch
    joints = np.asarray(checkpoint["joints_deg"])
    aim = np.asarray(checkpoint["aim_mm"])
    radius = checkpoint["radius_mm"]

    center = full_ring_center(image, joints, aim + PAPER_WRIST_OVERHEAD_DELTA, radius)
    assert center is not None
    reprojection = pixel(joints, np.r_[center, 0.])
    assert np.linalg.norm(reprojection - checkpoint["center_px"]) < 1.0

    raw_wrist_displacement = np.linalg.norm(center - aim)
    assert raw_wrist_displacement > 14.
    np.testing.assert_array_equal(fused_paper_aim(aim, center), aim)

    aligned = fused_paper_aim(aim, center - PAPER_WRIST_OVERHEAD_DELTA)
    assert np.linalg.norm(aligned - aim) <= 4.


def test_wrist_refinement_needs_visible_ink():
    sample = CHECKPOINTS[0]
    image = np.full((360, 640, 3), 185, dtype=np.uint8)
    predicted = np.asarray(sample["aim_mm"]) + PAPER_WRIST_OVERHEAD_DELTA
    assert full_ring_center(image, sample["joints_deg"], predicted, sample["radius_mm"]) is None
