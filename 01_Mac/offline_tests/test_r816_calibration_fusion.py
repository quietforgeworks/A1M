"""Synthetic traces only. No device initialization or I/O."""
from types import SimpleNamespace as NS
from collections import deque
from threading import Lock
import json
import numpy as np
import pytest
from r1_control.usbc.calibration_fusion import paired_pose, row_offset_ns, wrist_source
from r1_control.usbc.torque import EffortTrace
from r1_control.usb_web_camera import UsbWebCamera


def test_source_requires_the_actual_timed_wrist_profile():
    wrist = object.__new__(UsbWebCamera)
    wrist.role, wrist.device, wrist.helper = 'wrist', '0c45:636b', '/unused/R1WristCamera'
    cam = NS(controller=NS(http=NS(wrist=wrist)))
    f = NS(image=NS(shape=(1080, 1920, 3)), ns=1_000_000_000, received_ns=1_065_000_000)
    assert not wrist_source(cam, f)
    f.wrist_pts = True
    assert wrist_source(cam, f)
    for obj, name, value in [(f, 'wrist_pts', False), (f, 'received_ns', None),
                              (f, 'received_ns', f.ns - 1), (f, 'received_ns', f.ns + 400_000_000),
                              (f, 'image', NS(shape=(360, 640, 3))),
                              (wrist, 'device', 'different'), (wrist, 'helper', '/legacy'),
                              (wrist, 'mock', True), (wrist, 'role', 'scene')]:
        old = getattr(obj, name)
        setattr(obj, name, value)
        assert not wrist_source(cam, f)
        setattr(obj, name, old)
    assert not wrist_source(None, f)


def test_line_fit_is_bounded_and_native():
    assert row_offset_ns(540.) == 14_000_000
    assert row_offset_ns(640.) == 16_700_000
    assert row_offset_ns(245.) == 6_035_000
    assert row_offset_ns(970.) == 25_610_000
    for row in (-1, 244, 971, np.nan, np.inf, None, [525.]):
        assert row_offset_ns(row) is None


def test_per_axis_feedback_no_extra_wait_or_extrapolation():
    start = 1_000_000_000
    trace = object.__new__(EffortTrace)
    trace.lock, trace.error, trace.pose_samples = Lock(), None, deque()
    for j in (0, 10, 20, 30):
        stamps = start + np.arange(7)*100_000 + j*1_000_000
        q = np.radians((stamps - start)*1.e-8 + np.arange(7))
        trace.pose_samples.append((stamps, q))
    log = {}
    t = start + 5_000_000
    raw = trace.pose_at(t)
    result = paired_pose(trace, t, row_px=640., nominal=raw, audit=log)
    np.testing.assert_allclose(result, np.arange(7) + .217)
    np.testing.assert_allclose(log['delta_deg'], [.167]*7)
    assert log['used'] == 1 and log['applied'] and log['offset_ms'] == 16.7
    last = start + 25_000_000
    np.testing.assert_array_equal(paired_pose(trace, last, audit=log), trace.pose_at(last))
    assert log['attempts'] == 2 and not log['applied'] and log['used'] == 1
    assert log['reason'] == 'missing_bracket' and log['offset_ms'] == 0.
    assert paired_pose(trace, start - 1, audit=log) is None
    assert not log['applied'] and log['reason'] == 'missing_original'
    json.dumps(log, allow_nan=False)


@pytest.mark.parametrize('bad',[None, np.zeros(6), [np.nan]*7, [np.inf]*7])
def test_invalid_pair_cannot_promote_later_sample(bad):
    calls = []
    def pose_at(stamp):
        calls.append(stamp)
        return bad if len(calls) == 1 else np.ones(7)
    trace = NS(pose_at=pose_at)
    assert paired_pose(trace, 555) is None and calls == [555]
    for opts in ({'camera':'scene'}, {'row_px':100.}):
        np.testing.assert_array_equal(paired_pose(trace, 555, nominal=np.zeros(7), **opts), np.zeros(7))
    assert calls == [555]
    calls.clear()
    np.testing.assert_array_equal(paired_pose(trace, 555, nominal=np.zeros(7)), np.zeros(7))
    assert calls == [555 + 14_000_000]


def exposure_case():
    from r1_control.usbc.geometry_usb import Target, profile, tip_pose
    device = object.__new__(UsbWebCamera)
    device.role = 'wrist'
    device.helper = '/unused/R1WristCamera'
    device.device = '0c45:636b'
    cam = NS(controller=NS(http=NS(wrist=device)))
    stamp = 1_000_000_000
    wrist = NS(ns=stamp, received_ns=stamp + 65_000_000, age=.065, generation=2,
               wrist_pts=True, image=NS(shape=(1080, 1920, 3)))
    points = np.array([[865.,620.], [985.,620.], [875.,460.], [975.,460.]])
    face = NS(corners=points, slot=True, edge=None, inferred=False, radius=.20, measured_marks=4)
    shot = NS(cam=cam, wrist=wrist, face=face)
    nominal = np.array([100.594, 46.816, 96.337, 84.676, 54.652, 13.396, 78.301])
    cfg = profile()
    p = tip_pose(nominal, cfg)[0]
    reference = np.array([[-16.5, -9.75, 0.], [-16.5, 9.75, 0.], [16.5, -9.75, 0.],
                          [16.5, 9.75, 0.], [0., 0., 0.]])
    target = Target(reference + p - [0., 0., 30.], True)
    calls = []
    def lookup(t):
        calls.append(t)
        return nominal + .001
    job = NS(near=False, effort=NS(error=None, pose_at=lookup), rolling_entry=False,
             entry_stamp=None, free_observation=lambda: True, d=NS(cam=cam), cfg=cfg,
             target=target)
    return job, shot, nominal, calls


@pytest.mark.parametrize('case', [
    'ok', 'near', 'contact', 'rolling', 'entry', 'missing_target', 'legacy', 'stale',
    'wrong_cam', 'two', 'edge', 'three', 'inferred', 'no_slot', 'recenter', 'large_radius',
    'too_low', 'too_high', 'occluded', 'no_nominal',
])
def test_production_scope_keeps_original_pose_outside_supported_condition(case):
    from r1_control.usbc.world_model import exposure_angles
    job, shot, nominal, calls = exposure_case()
    if case == 'near': job.near = True
    if case == 'contact': job.free_observation = lambda: False
    if case == 'rolling': job.rolling_entry = True
    if case == 'entry': job.entry_stamp = shot.wrist.ns
    if case == 'missing_target': job.target = None
    if case == 'legacy': shot.wrist.wrist_pts = False
    if case == 'stale': shot.wrist.age = .23
    if case == 'wrong_cam': shot.cam = object()
    if case == 'two': shot.face.measured_marks = 2
    if case == 'edge': shot.face.edge = shot.face.corners[:2]
    if case == 'three': shot.face.measured_marks = 3
    if case == 'inferred': shot.face.inferred = True
    if case == 'no_slot': shot.face.slot = False
    if case == 'recenter': shot.face.recenter_only = True
    if case == 'large_radius': shot.face.radius = .70
    if case == 'too_low': job.target.points[:, 2] += 12.1
    if case == 'too_high': job.target.points[:, 2] -= 15.1
    if case == 'occluded': shot.contact_occluded = True
    if case == 'no_nominal': nominal = None
    before = shot.wrist.ns
    result = exposure_angles(job, shot, nominal)
    if case == 'ok':
        assert len(calls) == 1 and before < calls[0] <= before + 14_000_000
        np.testing.assert_allclose(result, nominal + .001)
        assert job._exposure_audit['used'] == 1
    else:
        assert result is nominal and not calls
    assert shot.wrist.ns == before


def _advance(shot, millis=33):
    shot.wrist.ns += millis * 1_000_000
    shot.wrist.received_ns += millis * 1_000_000


def test_weighted_lookup_repeated_frames_and_boundaries():
    from r1_control.usbc.calibration_fusion import transition_pose, transition_reset
    job, shot, q, calls = exposure_case()
    def observe(gap=30.):
        return transition_pose(job, shot, q, 540., gap)
    first = observe()
    assert calls == [shot.wrist.ns + 7_000_000]
    assert job._exposure_audit['weight'] == .5
    first[0] += 5.
    np.testing.assert_allclose(observe(), q + .001)
    assert len(calls) == 1 and job._exposure_audit['used'] == 1
    _advance(shot)
    observe()
    assert calls[-1] == shot.wrist.ns + 14_000_000
    _advance(shot)
    observe(44.)
    assert calls[-1] == shot.wrist.ns + 2_800_000
    _advance(shot)
    observe(30.)
    assert calls[-1] == shot.wrist.ns + 9_800_000
    _advance(shot)
    assert transition_reset(job, shot, q) is q
    assert observe() is q
    _advance(shot)
    observe()
    assert calls[-1] == shot.wrist.ns + 7_000_000
    _advance(shot)
    observe(18.5)
    assert calls[-1] == shot.wrist.ns + 1_400_000
    assert job._exposure_audit['max_offset_ms'] == 14.
    assert job._exposure_audit['max_delta_deg'] == pytest.approx(.001)
    json.dumps(job._exposure_audit, allow_nan=False)


@pytest.mark.parametrize('gap',[18., 0., 45., 57., np.nan, np.inf, None, 'text'])
def test_boundary_and_invalid_gaps_never_lookup(gap):
    from r1_control.usbc.calibration_fusion import transition_pose
    job, shot, q, calls = exposure_case()
    assert transition_pose(job, shot, q, 540., gap) is q
    assert not calls


@pytest.mark.parametrize('case', ['out_of_order', 'generation', 'camera', 'trace', 'delay',
                                  'different_source', 'missing_pair', 'missing_nominal', 'legacy'])
def test_transition_uses_only_current_same_source_prior(case):
    from r1_control.usbc.calibration_fusion import transition_pose
    job, shot, q, calls = exposure_case()
    def observe(arm=q):
        return transition_pose(job, shot, arm, 540., 30.)
    observe()
    _advance(shot)
    observe()
    assert job._exposure_audit['weight'] == 1.
    _advance(shot, 250 if case == 'delay' else 33)
    if case == 'generation': shot.wrist.generation += 1
    if case == 'trace': job.effort = NS(pose_at=job.effort.pose_at)
    if case == 'camera': job.d.cam = shot.cam = exposure_case()[1].cam
    if case == 'out_of_order': _advance(shot, -60)
    if case == 'different_source': shot.cam = exposure_case()[1].cam
    if case == 'legacy': shot.wrist.wrist_pts = False
    if case == 'missing_nominal':
        assert observe(None) is None and len(calls) == 2
        return
    if case == 'missing_pair':
        original = job.effort.pose_at
        job.effort.pose_at = lambda t: None
        np.testing.assert_equal(observe(), q)
        job.effort.pose_at = original
        assert observe() is q
        _advance(shot)
    if case in ('out_of_order', 'different_source', 'legacy'):
        assert observe() is q and len(calls) == 2
        return
    observe()
    assert calls[-1] == shot.wrist.ns + 7_000_000
    assert job._exposure_audit['weight'] == .5
