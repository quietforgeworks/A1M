"""Synthetic independent socket offsets and state lifetime checks, no devices."""

from dataclasses import replace
from types import SimpleNamespace as NS
import json

import cv2 as cv
import numpy as np
import pytest

from test_r811_axis_vision import rendered, STAMP
from r1_control.usbc.geometry_usb import project, tip_pose
from r1_control.usbc.relative_servo import RelativeServo
from r1_control.usbc.relative_obb import detect_obb
from r1_control.usbc.vision import Face


def frame(gap=11.0, flip=False, offset=(0.23, -0.18), theta=1.0, blur=1.0):
    shot, q, target, cfg, truth = rendered(
        0.9, 1.0, gap, offset=offset, flip=flip, theta=theta, blur=blur
    )
    points = project(q, target.points, shot.wrist.image.shape)
    shot.face = Face(
        points[:4], points[4], True, 0.2, rim=np.ones((4, 2)), edge=shot.face.edge, measured_marks=4
    )
    shot.cam = object()
    shot.contact_occluded = False
    shot.occupied = False
    p, R = tip_pose(q, cfg)
    return shot, q, target, p, R, cfg, truth


def observe(servo, inputs, stamp, free=True):
    shot, q, t, p, r, cfg, _ = inputs
    shot.wrist.ns = stamp
    if shot.seat is not None:
        shot.seat = replace(shot.seat, stamp=stamp)
    return servo.observe(shot, q, t, p, r, cfg, stamp + 40_000_000, free=free)


@pytest.mark.parametrize("flip", [True, False])
@pytest.mark.parametrize("offset", [(0.23, -0.18), (-0.30, 0.22)])
def test_obb_direct_center_orientation_and_separate_planes(flip, offset):
    data = frame(gap=22.0, flip=flip, offset=offset)
    shot = data[0]
    box = detect_obb(shot.wrist.image, shot.face.corners, STAMP)
    assert box is not None and box.support >= 14
    assert box.length_px > box.width_px * 1.35
    assert np.shape(box.corners) == (4, 2)
    r = observe(RelativeServo(), data, STAMP)
    assert r.source == "obb+metal"
    assert r.axis_error_deg == pytest.approx(-1.0, abs=1.0)
    np.testing.assert_allclose([r.long_mm, r.short_mm], data[-1], atol=0.16)
    assert r.metal_px and r.metal_mm and r.sleeve_gap_mm > r.gap_mm
    json.dumps(r.as_dict(), allow_nan=False)


def test_blank_and_degenerate_corners_cannot_create_a_box():
    image = np.full((1080, 1920, 3), 162, np.uint8)
    assert detect_obb(image, frame()[0].face.corners, STAMP) is None
    assert detect_obb(image, np.zeros((4, 2)), STAMP) is None
    assert detect_obb(image, np.full((4, 2), np.nan), STAMP) is None


def test_wall_evidence_only_and_each_exposure_consumed_once():
    data = frame()
    servo = RelativeServo()
    for i in range(3):
        stamp = STAMP + i * 33_000_000
        obs = observe(servo, data, stamp)
        if i < 2:
            assert not any(obs.steerable)
    assert obs.source == "walls+metal" and obs.steerable == (False, True)
    assert obs.short_mm == pytest.approx(data[-1][1], abs=0.1)
    assert servo.steer(0.6, 0.7, stamp - 1, stamp) == (0.6, 0.7)
    a, b = servo.steer(0.6, 0.7, stamp, stamp + 50_000_000)
    assert a == 0.6 and 0.7 < b <= 0.8
    assert servo.steer(a, b, stamp, stamp + 50_000_000) == (a, b)


@pytest.mark.parametrize(
    "condition", ["stale", "reversed", "obstructed", "contact", "new_camera", "hidden"]
)
def test_prediction_never_authorizes_a_stale_or_opposite_step(condition):
    servo = RelativeServo()
    data = frame()
    for i in range(3):
        stamp = STAMP + i * 33_000_000
        obs = observe(servo, data, stamp)
    assert obs.steerable[1]
    now = stamp + 45_000_000
    b = 0.7
    if condition == "stale":
        now = stamp + 155_000_000
    elif condition == "reversed":
        b = -0.7
    else:
        stamp += 33_000_000
        if condition == "obstructed":
            data[0].contact_occluded = True
        if condition == "new_camera":
            data[0].cam = object()
        if condition == "hidden":
            data[0].seat = replace(data[0].seat, hidden=True)
        observe(servo, data, stamp, free=condition != "contact")
    assert servo.steer(0.6, b, stamp, now) == (0.6, b)


def test_descent_drift_is_an_observation_only():
    servo = RelativeServo()
    first = frame(gap=12.0)
    second = frame(gap=11.5)
    second[0].cam = first[0].cam
    a = observe(servo, first, STAMP)
    b = observe(servo, second, STAMP + 50_000_000)
    assert a.drift_mm is None
    assert b.descent_mm == pytest.approx(0.5, abs=0.03)
    assert np.linalg.norm(b.drift_mm) < 0.25
    assert not any(b.steerable)


def test_same_pixel_correction_already_used_by_another_observer_is_not_added_twice():
    data = frame()
    servo = RelativeServo()
    for i in range(3):
        stamp = STAMP + i * 33_000_000
        obs = observe(servo, data, stamp)
    prior = (obs.raw_mm[0], obs.raw_mm[1] + 0.10)
    assert servo.steer(*prior, stamp, stamp + 45_000_000) == prior
