"""A cold-start two-mark view cannot authorize a change of insertion axis."""
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from r1_control.usbc import alignment, geometry_usb as geom
from r1_control.usbc.seating import Contact
from r1_control.usbc.slip import Slip
from r1_control.usbc.tilted_observation import candidate

MS = 1_000_000
LAST = 1000 * MS
NOW = LAST + 90 * MS


def fixture():
    # Pose and first two measured pixels from the synthetic 123322 cold start.
    q = np.array([99.90898824, 48.86708361, 96.75548990, 77.73161672,
                  41.08424356, -32.99576279, 71.14133794])
    cfg = geom.profile()
    cfg.update(tip_mm=152.8293154, tip_side_mm=-.04207966, tip_cross_mm=3.08)
    p, r = geom.tip_pose(q, cfg)
    edge = np.array([[849.35625, 620.54554], [1001.18469, 618.70093]])
    face = NS(edge=edge, measured_marks=2, recenter_only=False)
    shape = (1080, 1920, 3)
    target = geom.edge_target(q, [face], shape, cfg)
    rows = [Contact(LAST - i * 40 * MS, 925., 482., 151.84, -.014, .904,
                    .224, False, False, False, 33., .99) for i in (2, 1, 0)]
    cam = object()
    shot = NS(cam=cam, wrist=NS(ns=LAST, image=NS(shape=shape)),
              face=face, seat=rows[-1], contact_occluded=False, held=object(),
              live=lambda: True, sleeve=NS(shoulder_observed=True, bright_transition=False, confidence=.99))
    state = dict(joints=[dict(dq_rad_s=0.) for _ in range(7)], motion_active=False,
                 cartesian_trajectory_active=False,
                 gripper=dict(active=True, mode=1, fault=None, tau_nm=-.78, opening=.0308, goal_opening=0.))
    job = NS(edge_mode=True, occupied=False, free_observation=lambda: True,
             stroke_stage=0, after_stroke_ns=None, effort=NS(error=None),
             face_fit=NS(plane=None), cfg=cfg, seats=NS(samples=rows), tr=NS(latest=shot),
             d=NS(cam=cam), grip_slip=Slip('stable', stamp_ns=LAST, confidence=.99),
             grip_ready=lambda: True, exposure_pose=lambda t: q.copy() if t == LAST else None,
             arm=NS(read=lambda: state, commanded_tip=lambda: p.copy()))
    return job, target, p, r, alignment.errors(target, p, r, cfg), NOW


def test_axis_is_a_view_direction_only():
    job, target, p, r, errors, now = fixture()
    original = p.copy(), r.copy(), target.xyz.copy(), dict(job.cfg)
    result = candidate(job, target, p, r, errors, now)
    assert np.allclose(result, p - 15. * r[:, 0])
    assert result[2] > p[2] + 14.9
    assert np.allclose(p, original[0]) and np.allclose(r, original[1])
    assert np.allclose(target.xyz, original[2]) and job.cfg == original[3]
    assert '_plane_normal' not in job.cfg


def test_known_plane_does_not_consume_any_feedback_or_command():
    job, target, p, r, errors, now = fixture()
    job.cfg['_plane_normal'] = [0., 0., 1.]
    job.arm = None
    job.tr = None
    assert candidate(job, target, p, r, errors, now) is None


@pytest.mark.parametrize('case', (
    'occupied', 'axis_active', 'contact', 'past_stroke', 'held', 'shutdown', 'load_error',
    'known_plane', 'normal', 'rim', 'recovering', 'confirmed', 'retrying', 'slot', 'recenter',
    'wrong_camera', 'not_live', 'stale', 'delivery', 'missing_lip', 'lost_shoulder',
    'glare', 'bad_sleeve', 'real_four', 'inferred', 'plugged', 'obstruction', 'missing',
    'reversed', 'hidden', 'metal_short', 'metal_volatile', 'entered', 'covered', 'old',
    'misaligned', 'turn', 'no_tilt', 'tilt', 'distant', 'touching', 'invalid_rotation',
    'wrong_axis', 'bad_pose', 'no_pose', 'missing_timestamp', 'grip_moved', 'shift',
    'jaw_opening', 'grip_lost', 'motion', 'arm_stale', 'reference', 'torque_absent',
    'changed_face', 'replaced_latest', 'matching_height'))
def test_preflight_is_one_way_and_requires_all_observations(case):
    job, t, p, r, e, now = fixture()
    s = job.tr.latest
    sample = job.seats.samples
    state = job.arm.read()
    if case == 'occupied': job.occupied = True
    elif case == 'axis_active': job.stroke_stage = 1
    elif case == 'contact': job.free_observation = lambda: False
    elif case == 'past_stroke': job.after_stroke_ns = 42
    elif case == 'held': job.axial_latched = True
    elif case == 'shutdown': job.effort = None
    elif case == 'load_error': job.effort.error = 'trace gap'
    elif case == 'known_plane': job.face_fit.plane = object()
    elif case == 'normal': job.cfg['_plane_normal'] = [0., 0., 1.]
    elif case == 'rim': job.cfg['_rim_anchor'] = {}
    elif case == 'recovering': job.recovering = True
    elif case == 'confirmed': job.crossed_rim = True
    elif case == 'retrying': job.recheck_before_rim = True
    elif case == 'slot': t.slot = True
    elif case == 'recenter': t.recenter_only = True
    elif case == 'wrong_camera': s.cam = object()
    elif case == 'not_live': s.live = lambda: False
    elif case == 'stale': now = LAST + 160*MS
    elif case == 'delivery': s.wrist.ns = LAST - MS
    elif case == 'missing_lip': s.held = None
    elif case == 'lost_shoulder': s.sleeve.shoulder_observed = False
    elif case == 'glare': s.sleeve.bright_transition = True
    elif case == 'bad_sleeve': s.sleeve.confidence = .32
    elif case == 'real_four': s.face.measured_marks = 4
    elif case == 'inferred': s.face.housing = object()
    elif case == 'plugged': s.face.plugged = True
    elif case == 'obstruction': s.contact_occluded = True
    elif case == 'missing': sample.pop(0)
    elif case == 'reversed': sample.reverse()
    elif case == 'hidden': sample[1] = replace(sample[1], hidden=True)
    elif case == 'metal_short': sample[1] = replace(sample[1], visible_metal_px=15.)
    elif case == 'metal_volatile': sample[1] = replace(sample[1], visible_metal_px=28.)
    elif case == 'entered': sample[1] = replace(sample[1], separation=.55, shadow=.03)
    elif case == 'covered': sample[1] = replace(sample[1], obstructed=True)
    elif case == 'old': sample[0] = replace(sample[0], stamp=LAST-500*MS)
    elif case == 'misaligned': e[1] = 1.5
    elif case == 'turn': e[3] = .1
    elif case == 'no_tilt': e[4] = .01
    elif case == 'tilt': e[4] = .15
    elif case == 'distant': e[2] = 11.
    elif case == 'touching': e[2] = .5
    elif case == 'invalid_rotation': r[2, 0] = np.nan
    elif case == 'wrong_axis': r[:, 0] *= -1.
    elif case == 'bad_pose': job.exposure_pose = lambda _: np.zeros(7)
    elif case == 'no_pose': job.exposure_pose = lambda _: None
    elif case == 'missing_timestamp': job.grip_slip = replace(job.grip_slip, stamp_ns=LAST-1)
    elif case == 'grip_moved': job.grip_slip = replace(job.grip_slip, rotation_deg=.7)
    elif case == 'shift': job.grip_slip = replace(job.grip_slip, status='shift')
    elif case == 'jaw_opening': job.grip_slip = replace(job.grip_slip, opening_delta=.01)
    elif case == 'grip_lost': state['gripper']['opening'] = .001
    elif case == 'motion': state['motion_active'] = True
    elif case == 'arm_stale': state['joints'][4]['dq_rad_s'] = .07
    elif case == 'reference': job.arm.commanded_tip = lambda: p+[0., 0., .3]
    elif case == 'torque_absent': state['gripper']['tau_nm'] = 0.
    elif case == 'changed_face': t.xyz[2] = np.nan
    elif case == 'replaced_latest':
        def read():
            job.tr.latest = None
            return state
        job.arm.read = read
    elif case == 'matching_height':
        n = -r[:, 0]; q = job.exposure_pose(LAST)
        t = geom.edge_target(q, [s.face], s.wrist.image.shape, dict(job.cfg, _plane_normal=n))
    else: raise AssertionError(case)
    assert candidate(job, t, p, r, e, now) is None
