"""Image-only R8.16 tests. No device, calibration, or recording is required."""
from types import SimpleNamespace
import cv2 as cv
import numpy as np
import pytest

from r1_control.usbc import global_appearance as appearance
from r1_control.usbc.global_motion import GlobalMotion, detect_candidates
from r1_control.usbc.synthetic import render
from r1_control.usbc.vision import global_face

T = 50_000_000_000

def target(x=348, y=311):
    return render((480, 640), (x, y), .55, -21., 0., 1., 'clear', 42)[0]


@pytest.mark.parametrize('x,y', [(148, 350), (348, 311), (478, 270)])
@pytest.mark.parametrize('light', ['normal', 'warm', 'cool', 'dark'])
def test_global_light_preserves_geometry_and_acquisition(x, y, light):
    frame = target(x, y)
    if light == 'warm':
        frame = cv.add(frame, (-11., 1., 17., 0.))
    elif light == 'cool':
        frame = cv.add(frame, (14., 0., -15., 0.))
    elif light == 'dark':
        frame = cv.convertScaleAbs(frame, alpha=.45)
    frame.flags.writeable = False
    before = frame.copy()
    tr = GlobalMotion()
    for i in range(3):
        obs = detect_candidates(frame, global_face)
        p, f = tr.update(T + i * 40_000_000, obs, frame)
        if i < 2:
            assert p is None and f is None
    np.testing.assert_allclose(p, [x, y], atol=.8)
    np.testing.assert_equal(frame, before)
    assert f.observed and f.axis_confidence > .5
    occluded = np.full_like(frame, (185, 197, 214))
    p, coast = tr.update(T + 140_000_000, detect_candidates(occluded, global_face), occluded)
    assert p is None and (coast is None or not coast.observed)
    p, stale = tr.update(T + 1_800_000_000, [], occluded)
    assert p is None and (stale is None or stale.predict_ahead(0.) is None)


def test_a_local_hand_or_dark_background_cannot_supply_a_new_charger():
    for bgr in [(85, 85, 85), (255, 255, 255), (158, 169, 186)]:
        empty = np.full((480, 640, 3), bgr, np.uint8)
        assert not detect_candidates(empty, global_face)
    hand = np.full((480, 640, 3), 208, np.uint8)
    cv.ellipse(hand, (348, 311), (72, 42), 18, 0, 360, (72, 128, 192), -1)
    assert appearance.normalize_light(hand) is hand
    assert not any(c.confidence >= .945 for c in detect_candidates(hand, global_face))


def test_unsupported_specks_do_not_acquire():
    patch = np.full((40, 40), 200, np.uint8)
    patch[20, 20] = 74
    assert not appearance.consistent(patch, (20, 20), .996, .65)
    assert not appearance.consistent(patch, (20, 20), .99, .001)
    assert not appearance.consistent(patch, (20, 20), .14, .3)


def test_optional_model_missing_or_corrupt_falls_back_to_primary(monkeypatch):
    model = appearance.load_weights()
    assert model is not None and model[0].shape == (345, 32)
    def unavailable():
        raise FileNotFoundError()
    try:
        for read in [unavailable, lambda: b'invalid']:
            monkeypatch.setattr(appearance, '_MODEL', SimpleNamespace(read_bytes=read))
            appearance.load_weights.cache_clear()
            assert appearance.load_weights() is None
            assert any(np.linalg.norm(c.xy - [348, 311]) < .8 and c.confidence >= .945
                       for c in detect_candidates(target(), global_face))
    finally:
        appearance.load_weights.cache_clear()


@pytest.mark.parametrize('offset', [(24, 0), (12, 12), (0, -24), (-12, -8), (18, -7)])
def test_long_cable_requires_a_contrast_edge_on_both_sides(offset):
    roi = np.full((260, 640), 212, np.uint8)
    x, y = 317, 121
    cv.line(roi, (x, y), (x + offset[0], y + offset[1]), 31, 2, cv.LINE_AA)
    assert appearance.cable_line(roi, [x, y + 220])
    roi.fill(212)
    cv.line(roi, (x - 2, y), (x + 2, y), 31, 2, cv.LINE_AA)
    assert not appearance.cable_line(roi, [x, y + 220])
    roi[:, :x] = 20
    assert not appearance.cable_line(roi, [x, y + 220])
    assert not appearance.cable_line(roi, [3, 221])
