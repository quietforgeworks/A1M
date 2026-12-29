"""A curved housing may guide observation, never report a hidden hole."""
import cv2 as cv
import numpy as np
import pytest

from r1_control.usbc import global_housing as housing
from r1_control.usbc.global_motion import GlobalMotion, detect_candidates
from r1_control.usbc.synthetic import render
from r1_control.usbc.vision import global_face

T = 43_000_000_000
STEP = 40_000_000


def image(x, y, yaw=-21., *, blind=False):
    frame = render((480, 640), (x, y), .55, yaw, 0., 1., 'clear', 42)[0]
    if blind:
        cv.ellipse(frame, (x, y), (4, 3), 0, 0, 360, (164, 164, 164), -1)
    frame.flags.writeable = False
    return frame


def anchored(yaw=-21.):
    tracker = GlobalMotion()
    frame = image(348, 311, yaw)
    for i in range(3):
        point, hint = tracker.update(T + STEP*i, detect_candidates(frame, global_face), frame)
        if i < 2:
            assert point is None and hint is None
    np.testing.assert_allclose(point, [348, 311], atol=.8)
    assert hint.observed and hint.housing_ns == hint.measured_ns == T + 2*STEP
    assert .3 <= hint.housing_score <= 1.
    assert hint.housing_outline.ndim == 2 and hint.housing_outline.shape[1] == 2
    assert len(hint.housing_outline) >= 20
    return tracker, hint


@pytest.mark.parametrize('yaw', [-21., 45., 90.])
def test_moving_housing_carries_fresh_pixels_but_never_advances_measurement(yaw):
    tr, first = anchored(yaw)
    for j in range(1, 5):
        x, y = 348 + 3*j, 311 + 2*j
        frame = image(x, y, yaw, blind=True)
        stamp = T + (j+2)*STEP
        p, f = tr.update(stamp, [], frame)
        assert p is None and f.source == 'housing' and not f.observed
        assert f.measured_ns == first.measured_ns and f.housing_ns == f.stamp_ns == stamp
        assert f.housing_score > .5 and f.uncertainty_px > first.uncertainty_px
        np.testing.assert_allclose(f.xy, [x, y], atol=.8)
        np.testing.assert_allclose(f.housing_outline.mean(axis=0), [x, y], atol=1.)
    assert tr.update(stamp, [], frame) == (None, None)
    empty = np.full_like(frame, 211)
    p, gone = tr.update(stamp + STEP, [], empty)
    assert p is None and gone.source == 'last'
    assert gone.housing_outline is None and gone.housing_ns == stamp
    assert gone.housing_score == 0. and gone.predict_ahead(.1) is None
    assert np.linalg.norm(gone.xy - first.xy) > 7.


def test_contour_has_no_bootstrap_or_unbounded_authority():
    tr = GlobalMotion()
    im = image(348, 311, blind=True)
    for i in range(12):
        assert tr.update(T + i*STEP, [], im) == (None, None)
    tr, first = anchored()
    for i in range(3, 40):
        p, f = tr.update(T + i*STEP, [], im)
        assert p is None and not f.observed
        assert f.measured_ns == first.measured_ns
    assert f.housing_outline is None
    assert f.source == 'last' and f.predict_ahead(.1) is None
    assert tr.update(T + 100*STEP, [], im) == (None, None)


def test_frame_change_reacquires_by_visible_port_and_drops_the_old_contour():
    tr, first = anchored()
    frame = image(478, 270)
    for i in range(3):
        p, f = tr.update(T + (3+i)*STEP, detect_candidates(frame, global_face), frame)
        if i < 2:
            assert p is None and f.measured_ns == first.measured_ns
            assert f.predict_ahead(.05) is None
    np.testing.assert_allclose(p, [478, 270], atol=.8)
    assert f.observed and f.stamp_ns == f.measured_ns
    assert len(f.history) == 3


def test_quadrilateral_or_flat_wire_cannot_supply_separated_marks():
    gray = np.full((80, 80), 227, np.uint8)
    offsets = np.array([[-9., -5.], [9., -5.], [9., 5.], [-9., 5.]])
    cv.rectangle(gray, (31, 35), (49, 45), 135, -1)
    assert not housing._dots(gray, [40, 40], offsets).any()
    for x, y in [(31, 35), (49, 45)]:
        gray[y, x] = 55
    assert housing._dots(gray, [40, 40], offsets).sum() == 2


def test_projection_respects_position_and_closed_rounded_face():
    left, _, marks = housing._project_bank(np.array([84., 320.]))
    right, _, _ = housing._project_bank(np.array([532., 320.]))
    assert left.shape == right.shape and marks.shape[1:] == (4, 2)
    assert np.isfinite(left).all() and np.isfinite(right).all()
    assert np.linalg.norm(left[0] - right[0]) > 1.
    assert np.max(np.linalg.norm(np.diff(left[0, :housing._N], axis=0), axis=1)) < 4.


def test_local_false_aperture_cannot_overwrite_a_fresh_stationary_housing():
    from r1_control.usbc.global_motion import Observation

    tr, first = anchored()
    # The real housing moves by one pixel; a new dark spot appears five
    # pixels away. The shell estimate must come from the *new* image.
    candidate = Observation(np.array([353., 311.]), .9999)
    stamp = T + 3*STEP
    p, hint = tr.update(stamp, [candidate], image(349, 311))
    assert p is None and not hint.observed and hint.source == 'housing'
    assert hint.housing_ns == stamp and hint.measured_ns == first.measured_ns
    assert hint.housing_outline is not None and hint.housing_score >= .78
    np.testing.assert_allclose(hint.xy, [349., 311.], atol=.45)
    assert np.linalg.norm(hint.xy - first.xy) > .5
    assert tr.update(stamp, [candidate], image(349, 311)) == (None, None)
    # A real displacement on the following exposure is admitted directly.
    moved = image(353, 311)
    p, found = tr.update(stamp + STEP, detect_candidates(moved, global_face), moved)
    assert found.observed and found.measured_ns == stamp + STEP
    np.testing.assert_allclose(p, [353., 311.], atol=.45)


@pytest.mark.parametrize('dx,dy', [(4, 2), (-3, 3), (0, -4)])
def test_true_shell_and_port_motion_needs_no_extra_confirmation(dx, dy):
    tr, _ = anchored()
    for step in range(1, 4):
        x, y = 348 + dx * step, 311 + dy * step
        frame = image(x, y)
        stamp = T + (2+step)*STEP
        p, hint = tr.update(stamp, detect_candidates(frame, global_face), frame)
        assert p is not None and hint.observed and hint.measured_ns == stamp
        np.testing.assert_allclose(p, [x, y], atol=.5)


def test_no_frame_is_not_fresh_shape_evidence():
    from r1_control.usbc.global_motion import Observation

    tr, _ = anchored()
    point = np.array([352., 311.])
    stamp = T + 3*STEP
    p, hint = tr.update(stamp, [Observation(point, .999)], None)
    np.testing.assert_array_equal(p, point)
    assert hint.observed and hint.measured_ns == stamp
    assert hint.housing_outline is None and hint.housing_ns is None
