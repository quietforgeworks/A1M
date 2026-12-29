from dataclasses import replace
from types import SimpleNamespace as NS

import cv2 as cv
import numpy as np
import pytest
import wrist

from r1_control.usbc import body_shape as shell
from r1_control.usbc.rail_geometry import RailTrack, measure
from r1_control.usbc.geometry_usb import Target


def render(depth=95.0, tilt=0.45, shift=(0.0, 0.0), missing=None, outlier=False):
    K = wrist.K.copy()
    K[:2] *= 3.0
    C = np.eye(4)
    x = np.array([0.0, -np.cos(tilt), np.sin(tilt)])
    y = np.array([-1.0, 0.0, 0.0])
    B = np.column_stack([x, y, np.cross(x, y)])
    center = np.array([1.0, -2.0, depth])

    def pixels(xy):
        xyz = center + np.array(xy) @ B[:, :2].T
        return cv.projectPoints(xyz, np.zeros(3), np.zeros(3), K, wrist.D)[0].reshape(-1, 2)

    pair = pixels([[-16.5, -9.75], [-16.5, 9.75]])
    uv = pixels(shell._P + shift)
    if outlier:
        uv[44, 0] += 8.0
    w = np.ones(len(uv))
    if missing is not None:
        w[shell._GROUP == missing] = 0.0
    counts = np.bincount(shell._GROUP, weights=w)[:4]
    edges = shell.Edges(np.zeros(len(w)), w, uv, tuple(counts))
    return edges, pair, shell._GROUP, C, K, B


@pytest.mark.parametrize("angle", [0.0, 0.16, 0.48, 0.63])
def test_height_changes_do_not_create_longitudinal_error(angle):
    a = measure(*render(95.0, angle), 10)
    b = measure(*render(115.0, angle), 20)
    assert a is not None and b is not None
    assert b.plane_distance > a.plane_distance + 14.0
    assert min(a.widths) > min(b.widths)
    np.testing.assert_allclose(a.local, b.local, atol=1.0e-6)
    if angle == 0:
        assert abs(a.vanishing[2]) < 1.0e-6


@pytest.mark.parametrize("missing", [0, 2, 3])
def test_missing_bar_or_either_side_cannot_establish_pose(missing):
    assert measure(*render(missing=missing), 10) is None


def test_registered_rail_translation_with_a_bad_pixel_and_height_change():
    base = measure(*render(95.0), 10)
    current = measure(*render(104.0, shift=(0.12, -0.08), outlier=True), 20)
    assert base is not None and current is not None
    np.testing.assert_allclose(current.local - base.local, [0.12, -0.08], atol=0.025)
    edges, pair, *rest = render()
    assert measure(edges, pair * float("nan"), *rest, 10) is None
    assert measure(edges, None, *rest, 10) is None


def test_rails_require_three_consistent_exposures_and_a_current_anchor():
    track = RailTrack()
    a = measure(*render(), 1)
    b = measure(*render(104.0, shift=(0.12, -0.08)), 40_000_000)
    track.update(a, a.stamp)
    for i in range(3):
        track.update(replace(b, stamp=(i + 1) * 40_000_000), a.stamp)
    np.testing.assert_allclose(track.delta, [0.12, -0.08], atol=0.001)
    track.update(None, a.stamp)
    assert track.delta is None
    track.update(replace(b, stamp=150_000_000), 150_000_000)
    assert track.delta is None


def test_steering_keeps_sign_limits_and_contact_authority():
    center = np.array([0.0, 0.0, 74.0])
    points = np.array(
        [[-16.0, -9.0, 74.0], [-16.0, 9.0, 74.0], [16.0, -9.0, 74.0], [16.0, 9.0, 74.0], center]
    )
    target = Target(points, False)
    stamp = 1_000_000_000
    pose = NS(source="marks", sigma=0.05, center=center)
    sample = NS(camera=1, generation=1, stamp=stamp, target=pose)
    cue = NS(stamp=stamp, delta=np.array([0.06, 0.05]), measured=(True, True))
    rails = NS(stamp=stamp, delta=np.array([0.2, 0.12]))
    job = NS(
        _shell_track=NS(rails=rails, last_result=cue),
        tr=NS(world_sample=sample),
        _world_key=(1, 1),
        axis_eligible=False,
        _shell_basis=np.eye(3),
        axis_geometric=(0.45, 0.45),
        free_observation=lambda: True,
    )

    def call():
        return shell.steer(job, target, 0.45, 0.45, stamp, stamp + 1)

    updated = np.array(call())
    assert np.all((0.45 - updated) <= 0.05500001)
    rails.stamp -= 1
    old = call()
    assert np.all(updated < old)
    rails.stamp = stamp
    rails.delta *= -1
    assert call() == old
    rails.delta *= -1
    job.free_observation = lambda: False
    assert call() == old
    job.axis_eligible = True
    assert call() == (0.45, 0.45)
