"""Offline tests for timestamped joint, visual and relative Kalman consumers."""

from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock
import time
import numpy as np
import pytest

from r1_control.usbc.estimation import Signal, EncoderTrack, ImageTracks
from r1_control.usbc.alignment import PairedEstimate
from r1_control.usbc.geometry_usb import Target, tip_pose, profile
from r1_control.usbc.tracking import Tracker, Snapshot
from r1_control.usbc import tasks, scene_transfer
from test_rt123_state import make
from test_rt123_vision import Q, SHAPE

CFG = profile()
TIP, ROT = tip_pose(Q, CFG)
T = 2_000_000_000
DT = 35_000_000


def target(x=0.0, gap=28.0, angle=0.0):
    u, v = np.cos(angle), np.sin(angle)
    offsets = [
        [a * u - b * v, a * v + b * u, 0.0]
        for a, b in ((-16.5, -9.75), (-16.5, 9.75), (16.5, -9.75), (16.5, 9.75), (0.0, 0.0))
    ]
    return Target(TIP + [x, 0, -gap] + np.array(offsets), True)


def shot(cam, ns, x=0.0):
    face = NS(
        slot=True,
        quality=0.21,
        inferred=False,
        measured_marks=4,
        recenter_only=False,
        center=np.array([930.0 + x, 470.0]),
        edge=None,
        rim=None,
    )
    w = NS(
        image=np.broadcast_to(np.uint8(168), SHAPE), ns=ns, original=None, age=0.01, generation=1
    )
    return Snapshot(cam, None, w, None, face, None)


def test_duplicate_reverse_and_invalid_samples_do_not_refresh():
    f = Signal([1.0, 1.0], 200.0, 100.0, 10.0)
    first = f.push(T, [5.0, 6.0])
    for t in (T, T - 2):
        assert f.push(t, [9.0, 9.0]) is None
    assert f.push(T + DT, [np.nan, 0]) is None
    assert f.accepted is first
    assert f.display_only(T + DT).stamp == T
    assert not f.display_only(T + DT).measured
    assert f.display_only(T + 91_000_000) is None


def test_image_impulse_then_real_relocation():
    f = Signal([0.8, 0.8], 1000.0, 700.0, 20.0, radius=8)
    for i in range(8):
        f.push(T + i * DT, [110.0, 300.0])
    assert f.push(T + 8 * DT, [210.0, 300.0]) is None
    assert f.push(T + 9 * DT, [110.0, 300.0]).state == "track"
    assert f.push(T + 10 * DT, [210.0, 300.0]) is None
    assert f.push(T + 11 * DT, [210.0, 300.0]).state == "reacquired"
    assert f.accepted.count == 1


def test_image_hold_only_display_and_epoch_invalidation():
    f = ImageTracks()
    s = shot(object(), T)
    r = f.observe(s, 0)["wrist"]
    bad = shot(s.cam, T + DT, 120)
    assert f.observe(bad, 0)["wrist"].state == "held"
    assert bad.face.center[0] == 1050.0
    gone = shot(s.cam, T + 2 * DT)
    gone.face = None
    assert f.observe(gone, 0)["wrist"].stamp == r.stamp
    assert "wrist" not in f.observe(gone, 1)
    assert gone.face is None


def test_encoder_spike_and_gap():
    k = EncoderTrack()
    z = np.zeros(7)
    assert np.array_equal(k.push([T] * 7, Q, z), Q)
    assert k.push([T + DT] * 7, Q + 3, z) is None
    assert k.push([T + DT] * 7, Q + 3, z) is None
    np.testing.assert_allclose(k.push([T + 2 * DT] * 7, Q, z), Q)
    assert k.push([T + 3 * DT] * 6 + [T], Q, z) is None
    np.testing.assert_array_equal(k.push([T + 400_000_000] * 7, Q + 5, z), Q + 5)


def test_motion_not_smoothed_into_stationarity():
    k = EncoderTrack()
    for i in range(20):
        q = Q + np.arange(7) * 0.12 * i
        np.testing.assert_allclose(
            k.push([T + i * DT] * 7, q, np.arange(7) * 0.12 / (DT * 1e-9)), q, atol=1e-10
        )


def test_angle_wrap_and_axis_rigidity():
    f = PairedEstimate()
    for i, turn in enumerate((0.001, -0.001, np.pi + 0.001, np.pi - 0.001, 0.0)):
        row = f.sample(1, T + i * DT, Q, target(0.1, angle=turn), CFG)
        assert row is not None and abs(row["angle"]) < 0.003
        assert np.linalg.norm(row["filtered"] - row["raw"]) < 0.01


def test_relative_motion_tracks_encoder_not_commands():
    f = PairedEstimate()
    for i in range(11):
        q = Q.copy()
        q[0] += i * 0.35
        row = f.sample(1, T + i * DT, q, target(), CFG)
        assert row is not None
        np.testing.assert_allclose(row["filtered"], row["raw"], atol=1e-7)
    assert f.sample(1, T + 12 * DT, None, target(), CFG) is None and f.last is None


@pytest.mark.parametrize(
    "case", ["spike", "moved", "last", "occluded", "mixed", "close", "repeat", "new-camera"]
)
def test_isolation_needs_two_real_current_endpoints(case):
    f = PairedEstimate()
    cam = object()
    for i in range(4):
        f.sample((id(cam), 1, 0), T + i * DT, Q, target(), CFG)
    s = [shot(cam, T + i * DT) for i in range(4, 7)]
    targets = [target(), target(6), target()]
    if case == "moved":
        targets[2] = target(6)
    if case == "last":
        targets = [target(), target(), target(6)]
    if case == "occluded":
        s[1].contact_occluded = True
    if case == "mixed":
        s[1].face.inferred = True
    if case == "close":
        targets = [target(z, 4.0) for z in (0, 6, 0)]
    if case == "repeat":
        s[1].wrist.ns = s[0].wrist.ns
    if case == "new-camera":
        s[1].cam = object()
    now = T + 6 * DT + 1000
    rows = f.window(s, [Q] * 3, targets, CFG, now, 0)
    assert f.isolated_middle(s, targets, rows, now) == (case == "spike")


def test_lateral_estimate_cannot_reverse_increase_or_renew_evidence():
    f = PairedEstimate()
    f.last = dict(
        stamp=T,
        count=8,
        state="track",
        raw=[0.52, -0.38, 8],
        filtered=[0.39, 0.28, 8],
        sigma=[0.1] * 3,
    )
    v = (0.52, -0.38)
    assert f.steer(T, T + 160_000_000, *v, v, v) == v
    a, b = f.steer(T, T + DT, *v, v, v)
    assert 0.32 < a < 0.52 and b == -0.38
    assert f.steer(T, T + DT, *v, v, v) == v


@pytest.mark.parametrize(
    "enabled,x,expect",
    [
        (False, [0, 6, 0], False),
        (True, [0, 6, 0], True),
        (True, [0, 0, 6], False),
        (True, [0, 6, 7], True),
    ],
)
def test_real_refine_window(monkeypatch, enabled, x, expect):
    # Isolate the actual decision before fitting. Never synthesize a seat vote.
    j = make(28.0)
    cam = j.d.cam = object()
    j.target = target()
    j.near = True
    j.last_vision_log_ns = time.monotonic_ns()
    j.pose = lambda: (Q.copy(), TIP.copy(), ROT.copy())
    j.hold_for_contact = j.crossed_rim = j.recheck_before_rim = False
    j.motion_frames = []
    j.global_lock = None
    j.ready_observations = lambda p: ()
    j.grip_ready = lambda: True
    j.recenter = lambda *args: False
    j.exposure_pose = lambda stamp, q, wait: q
    j.fit = NS(solve=lambda q, frames, b, **kw: b, rms=0.1, views=[])
    j.paired_estimator = f = PairedEstimate() if enabled else None
    now = time.monotonic_ns() - 1_000_000
    samples = [shot(cam, now - i * DT) for i in [2, 1, 0]]
    j.fresh = Mock(side_effect=samples)
    j.tr.latest = samples[-1]
    j.tr.model_epoch = 0
    j.stop_window = False
    if enabled:
        scope = (0, False, False, False, False, False, False, 0, False, None)
        for i in [6, 5, 4, 3]:
            f.sample((id(cam), 1, scope), now - i * DT, Q, j.target, CFG)
    monkeypatch.setattr(tasks, "exposure_angles", lambda j, s, q: q)
    monkeypatch.setattr(tasks.mating, "observe", lambda *a, **kw: None)
    monkeypatch.setattr(tasks, "wrist_owns", lambda *a: True)
    monkeypatch.setattr(scene_transfer, "relocated", lambda *a: False)
    monkeypatch.setattr(tasks.Target, "observe", Mock(side_effect=[target(k) for k in x]))
    assert j.refine() is expect
    assert bool(any(c.args[0] == "kalman_isolated" for c in j.log.call_args_list)) == (
        enabled and x == [0, 6, 0]
    )
    assert not j.jaw.called and not j.arm.go.called
    assert not j.confirmed_approach or x == [0, 6, 0]


@pytest.mark.parametrize("fps", [25, 30, 60])
@pytest.mark.parametrize("speed", [30, 120, 300, 600])
def test_sweep_stop_and_reversal(fps, speed):
    f = ImageTracks().wrist
    rng = np.random.default_rng(903)
    errors = []
    missed = 0
    for i in range(4 * fps):
        t = i / fps
        goal = 500 + max(0, min(t - 1, 3 - t)) * speed
        result = f.push(round((t + 1) * 1e9), [goal + rng.normal(0, 1.4), 150.0])
        if result is None:
            missed += 1
        else:
            errors.append(result.value[0] - goal)
    assert missed <= 3 and max(abs(np.array(errors))) < 5.0


def test_no_false_overlay_after_hold_duration():
    s = shot(object(), T)
    t = ImageTracks()
    t.observe(s, 0)
    shifted = shot(s.cam, T + 110_000_000, 200)
    out = t.observe(shifted, 0)
    assert out.get("wrist_rejected") and "wrist" not in out


def test_preview_does_not_mutate_detector():
    s = shot(object(), T)
    old = s.face.center.copy()
    s.face.corners = old + np.array([[-8, -4], [-8, 4], [8, -4], [8, 4]])
    tracker = Tracker(parallel=False)
    try:
        s.estimates = ImageTracks().observe(s, 0)
        s.estimates["wrist"] = replace(s.estimates["wrist"], value=old + 1.0)
        result = tracker.preview(s, include_model=False, full_wrist=True)
        np.testing.assert_array_equal(old, s.face.center)
        assert not np.shares_memory(result["wrist"], s.wrist.image)
    finally:
        tracker.close()


def test_edge_pair_updates_overlay_without_synthetic_far_mark():
    picture = shot(object(), T)
    picture.face.measured_marks = 2
    picture.face.inferred = True
    picture.face.edge = np.array([[810.0, 450.0], [989.0, 452.0]])
    before = picture.face.edge.copy()
    tracks = ImageTracks()
    assert tracks.observe(picture, 0)["wrist"].measured
    picture.wrist.ns += DT
    picture.face.edge = None
    assert not tracks.observe(picture, 0)["wrist"].measured
    picture.face.edge = before
    picture.wrist.ns += DT
    picture.face.measured_marks = 0
    assert not tracks.observe(picture, 0)["wrist"].measured


def test_near_pair_connected_in_full_single_stroke(monkeypatch):
    from test_rt123_flow import SimClock

    s = SimClock(monkeypatch, "normal")
    s.job.single_stroke = True
    s.job.cfg.update(_servo_entry=True, _single_stroke=True, _outline_datum=True)
    try:
        s.run()
        s.assert_completed()
        rows = [
            r for r in s.records if r["event"] == "kalman_relative" and r["source"] == "near_pair"
        ]
        assert len(rows) >= 3
        assert any(r["state"] == "track" and not r["contact"] for r in rows)
        assert all(x["stamp"] < y["stamp"] for x, y in zip(rows, rows[1:]))
        assert len(s.press_starts) == 1
    finally:
        s.usb.close()
