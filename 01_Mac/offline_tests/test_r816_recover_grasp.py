"""No transport. Test delayed jaw registration against a rounded free-view fixture."""
from types import SimpleNamespace as NS
from dataclasses import replace
from collections import deque
from copy import deepcopy

import numpy as np
import pytest
from r1_control.usbc import recover_grasp as recovery
from r1_control.usbc.geometry_usb import profile
from r1_control.usbc.grip_pose import SleeveObservation
from r1_control.usbc.grasp_reference import GraspReference
from r1_control.usbc.seating import Contact
from r1_control.usbc.slip import SlipTracker, Slip


def fixture(monkeypatch):
    now = 2_000_000_000
    q = np.array([100.594, 46.816, 96.337, 84.676, 54.652, 13.396, 78.301])
    names = ('tip_mm', 'tip_side_mm', 'tip_cross_mm')
    cfg = profile()
    cfg.update(dict(zip(names, (153.89, .32, 3.08))))
    trace = NS(error=None, pose_at=lambda t: q.copy())
    cam = object()
    fit = GraspReference()
    tracker = SlipTracker()
    tracker.reference = object()
    tracker.opening = .0306
    tracker.allow_reference = False
    shots = []
    for dt in (135, 100, 65):
        stamp = now - dt*1_000_000
        sleeve = SleeveObservation(np.array([927.49, 392.55]), np.array([927.97, 493.58]),
                                  40.24, .28, -.45, .26, 17, .87, True, False,
                                  np.array([927.24, 435.18]), np.array([878.77, 435.33]),
                                  np.array([975.72, 435.02]), .92)
        face = NS(edge=np.array([[893.08, 679.86], [1024.02, 678.61]]), measured_marks=2)
        contact = Contact(stamp, 927.97, 493.58, 130.94, .22, 1.42, .18, False,
                          False, visible_metal_px=27., sleeve_quality=.87)
        wrist = NS(ns=stamp, wrist_pts=True, generation=3, age=dt*.001, image=NS(shape=(1080, 1920, 3)))
        metal = NS(stamp_ns=stamp, confidence=.81, support=13, source='metal_lip',
                   center_xy_mm=np.array([153.85, .41]))
        shot = NS(wrist=wrist, cam=cam, sleeve=sleeve, held=object(), face=face,
                  seat=contact, metal=metal, live=lambda: True)
        fit.observe(shot, now)
        shots.append(shot)
    monkeypatch.setattr(recovery, 'measure_lip', lambda shot, cfg: shot.metal)
    tracker.prev = Slip('stable', -.10, .017, .88, .11, .0001, stamp, 'sleeve')
    tracker.registration_stamp_ns = stamp
    logs = []
    job = NS(hand_fit=fit, d=NS(cam=cam), cfg=cfg, effort=trace, slip_tracker=tracker,
             tr=NS(latest=shot), grip_ready=lambda: True, free_observation=lambda: True,
             grip_slip=tracker.prev, slip_mm=np.array([-.10, .017]), grip_origin=np.array([153.89, .32]),
             engaged=False, baseline=None, contact_sent=False, near=False, stroke_stage=0, target=None,
             seats=NS(samples=deque(s.seat for s in shots)), log=lambda event, **kw: logs.append((event, kw)))
    state = dict(joints=[dict(q_rad=u, dq_rad_s=.002) for u in np.radians(q)],
                 motion_active=False, cartesian_trajectory_active=False,
                 gripper=dict(active=True, mode=1, opening=.0306, goal_opening=0.))
    return job, shots, state, now, logs


def test_apply_once_keeps_telemetry_and_does_not_double_count_slip(monkeypatch):
    job, shots, state, now, logs = fixture(monkeypatch)
    previous = job.slip_tracker.reference
    slip = job.slip_mm.copy()
    assert recovery.try_recover(job, shots, state, now)
    assert job.cfg['_grasp_model'] and job.hand_fit.initial.stamp == shots[-1].wrist.ns
    assert job.slip_tracker.jaw_anchor is not None
    assert job.slip_tracker.reference is previous
    np.testing.assert_equal(job.slip_mm, slip)
    np.testing.assert_equal(job.applied_slip, slip)
    assert job.applied_slip is not job.slip_mm
    np.testing.assert_allclose(job.grip_origin + slip, job.hand_fit.initial.xyz[:2])
    assert not recovery.try_recover(job, shots, state, now)
    assert [e for e, z in logs] == ['grasp_recovered']
    assert logs[0][1]['min_gap_mm'] > 18.
    assert len(job.seats.samples) == 3 and job.seats.samples[-1] is shots[-1].seat
    assert not job.engaged and not job.contact_sent and job.baseline is None


@pytest.mark.parametrize('failure', [
    'active', 'trajectory', 'velocity', 'joint_fault', 'jaw_off', 'jaw_open', 'lost_gripper',
    'duplicate', 'different_cam', 'different_generation', 'late', 'stale_latest', 'no_pose',
    'trace_error', 'pose_jump', 'moving_exposure', 'weak_mark', 'weak_metal', 'missing_metal',
    'wrong_metal', 'partial_metal', 'missing_finger', 'stale_fingers', 'dark', 'hidden',
    'request_time', 'safety_conflict', 'first_registration', 'frozen', 'slip', 'rotation', 'not_free', 'near', 'touched', 'loading',
    'too_close', 'high_opening', 'cached', 'missing_z', 'other_origin', 'no_evidence',
])
def test_reject_does_not_change_reference_or_safety(monkeypatch, failure):
    job, shots, state, now, logs = fixture(monkeypatch)
    old = job.hand_fit
    if failure == 'active': state['motion_active'] = True
    if failure == 'trajectory': state['cartesian_trajectory_active'] = True
    if failure == 'velocity': state['joints'][2]['dq_rad_s'] = -.041
    if failure == 'joint_fault': state['fault'] = True
    if failure == 'jaw_off': state['gripper']['active'] = False
    if failure == 'jaw_open': state['gripper']['opening'] = .066
    if failure == 'lost_gripper': del state['gripper']
    if failure == 'duplicate': shots[0] = shots[1]
    if failure == 'different_cam': shots[0].cam = object()
    if failure == 'different_generation': shots[1].wrist.generation = 99
    if failure == 'late': now += 180_000_000
    if failure == 'stale_latest': job.tr.latest = shots[1]
    if failure == 'no_pose': job.effort.pose_at = lambda t: None
    if failure == 'trace_error': job.effort.error = 'stale'
    if failure == 'pose_jump': state['joints'][1]['q_rad'] += .05
    if failure == 'moving_exposure':
        base = job.effort.pose_at(0)
        job.effort.pose_at = lambda t: base + (.08 if t == shots[1].wrist.ns + 10_000_000 else 0.)
    if failure == 'weak_mark': shots[1].face.measured_marks = 1
    if failure == 'weak_metal': shots[2].metal.confidence = .2
    if failure == 'missing_metal': shots[1].metal = None
    if failure == 'wrong_metal': shots[1].metal.stamp_ns += 1
    if failure == 'partial_metal': shots[2].metal.center_xy_mm[0] -= 2.
    if failure == 'missing_finger': shots[1].sleeve = replace(shots[1].sleeve, jaw_left_px=None)
    if failure == 'stale_fingers': job.hand_fit.last -= 1
    if failure == 'dark': shots[0].seat = replace(shots[0].seat, visible_metal_px=None)
    if failure == 'hidden': shots[-1].seat = replace(shots[-1].seat, hidden=True)
    if failure == 'request_time': shots[2].wrist.wrist_pts = False
    if failure == 'safety_conflict': job.seats.samples[-1] = replace(shots[-1].seat, hidden=True)
    if failure == 'first_registration': job.cfg['_grasp_model'] = True
    if failure == 'frozen': job.frozen_slip = np.zeros(2)
    if failure == 'slip': job.grip_slip = replace(job.grip_slip, status='shift')
    if failure == 'rotation': job.grip_slip = replace(job.grip_slip, rotation_deg=.7)
    if failure == 'not_free': job.free_observation = lambda: False
    if failure == 'near': job.near = True
    if failure == 'touched': job.contact_sent = True
    if failure == 'loading': job.baseline = ()
    if failure == 'too_close':
        from r1_control.usbc.geometry_usb import edge_target
        job.target = edge_target(job.effort.pose_at(0), [shots[-1].face], (1080,1920,3), job.cfg, raw=True)
        job.target.xyz[2] += 10.
    if failure == 'high_opening': state['gripper']['goal_opening'] = .4
    if failure == 'cached': job.hand_fit.rows.popleft()
    if failure == 'missing_z': job.cfg['tip_cross_mm'] = float('nan')
    if failure == 'other_origin': job.grip_origin[0] += 3.
    if failure == 'no_evidence': shots.clear()
    reference = job.slip_tracker.reference
    before = deepcopy(job.cfg)
    safety = tuple(job.seats.samples)
    assert not recovery.try_recover(job, shots, state, now)
    assert job.hand_fit is old and old.initial is None and not logs
    assert job.cfg == before and job.slip_tracker.reference is reference
    assert job.slip_tracker.jaw_anchor is None and tuple(job.seats.samples) == safety


def test_apply_grip_keeps_new_reference_on_subsequent_call(monkeypatch):
    """Exercise the production caller with a fake read-only state."""
    from r1_control.usbc import tasks
    job, shots, state, now, logs = fixture(monkeypatch)
    job.arm = NS(read=lambda: state)
    job.motion_frames = deque(shots)
    job.progress = deque([1])
    job.seats_before = tuple(job.seats.samples)
    job.previous_residual = np.array([.23, .46])
    monkeypatch.setattr(tasks, 'time', NS(monotonic_ns=lambda: now))
    assert tasks.Insert.apply_grip(job, [], shots)
    assert job.cfg['_grasp_model']
    tip = job.hand_fit.initial.xyz
    assert tasks.Insert.apply_grip(job, [], shots)
    np.testing.assert_allclose([job.cfg[k] for k in ('tip_mm', 'tip_side_mm', 'tip_cross_mm')], tip)
    assert tuple(job.seats.samples) == job.seats_before and not job.motion_frames
    assert [e for e, z in logs].count('grasp_recovered') == 1
