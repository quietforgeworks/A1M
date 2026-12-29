"""Paper-axis regressions from the 2026-12-21 teaching video's global stream."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from paper_ring_flow import PaperRings
from perception import VisionLoss


FIXTURES = Path(__file__).with_name("fixtures") / "paper_r611"
# Manually marked ring centers in the original 640 × 480 RGB coordinate grid.
# Each row follows the six ring identities across the paper's actual rotation.
INITIAL = np.array([(329, 330), (366, 336), (376, 359), (352, 370), (326, 363), (302, 350)])
ROTATED_CLOCKWISE = np.array([(348, 324), (374, 347), (363, 369), (336, 366), (322, 348), (313, 326)])
SHIFTED_LEFT = np.array([(310, 329), (348, 329), (363, 349), (343, 364), (316, 361), (288, 353)])
ROTATED_COUNTERCLOCKWISE = np.array([(338, 345), (357, 321), (386, 322), (393, 341), (378, 358), (355, 374)])

CLEAR = [(0, INITIAL), (200, INITIAL), (1300, ROTATED_CLOCKWISE),
         (2100, SHIFTED_LEFT), (2800, ROTATED_COUNTERCLOCKWISE)]


def recorded_image(index):
    # Retain native pixel positions while excluding the room and the operator.
    crop = cv2.imread(str(FIXTURES / f"{index:04d}.png"))
    assert crop is not None
    frame = np.full((480, 640, 3), 225, dtype=np.uint8)
    frame[292:424, 236:448] = crop
    return frame


def detected_pixels(tracker, index):
    rings = tracker.read(recorded_image(index))
    assert len(rings) == 6
    return np.array([tracker.cal.project_legacy_world_m(np.r_[ring["center"] / 1000., 0.])
                     for ring in rings])


@pytest.mark.parametrize("index,labels", CLEAR, ids=[str(i) for i, _ in CLEAR])
def test_cold_start_finds_the_six_drawn_rings_in_clockwise_order(index, labels):
    centers = detected_pixels(PaperRings(expected_count=6), index)
    distances = np.linalg.norm(centers[:, None] - labels[None], axis=2)
    matched = distances.argmin(axis=1)
    assert np.max(distances[np.arange(6), matched]) < 3.
    assert np.all((np.roll(matched, -1) - matched) % 6 == 1)


def test_cold_start_does_not_count_a_gripper_feature_as_the_hidden_ring():
    tracker = PaperRings(expected_count=6)
    with pytest.raises(VisionLoss, match="首次定位"):
        tracker.read(recorded_image(155))
    centers = detected_pixels(tracker, 200)
    assert np.max(np.linalg.norm(centers - INITIAL, axis=1)) < 3.


def test_tracking_keeps_ring_identity_under_gripper_occlusion_and_paper_rotation():
    tracker = PaperRings(expected_count=6)
    sequence = [(0, INITIAL), (155, INITIAL), (200, INITIAL), (305, INITIAL),
                (1300, ROTATED_CLOCKWISE), (1402, ROTATED_CLOCKWISE),
                (2100, SHIFTED_LEFT), (2400, SHIFTED_LEFT), (2800, ROTATED_COUNTERCLOCKWISE)]
    for index, labels in sequence:
        centers = detected_pixels(tracker, index)
        error = np.linalg.norm(centers - labels, axis=1)
        assert np.max(error) < 4., f"frame {index}, ring errors in pixels: {error}"
