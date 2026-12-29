"""Terminal-only shoulder-shadow metrology. No motor, GUI or camera."""
from collections import deque
from dataclasses import replace, FrozenInstanceError
from types import SimpleNamespace as NS

import numpy as np
import pytest

from r1_control.usbc.demonstrated_seat import SeatEstimate
from r1_control.usbc.geometry_usb import profile, tip_pose
from r1_control.usbc.immersion import Immersion
from r1_control.usbc.seam_reference import terminal_view, _shift
from r1_control.usbc.seat_proof import height_conflict
from r1_control.usbc.seating import SeatHistory, Contact
from r1_control.usbc.slip import Slip, SlipTracker

MS = 1_000_000
STAMPS = (3960*MS, 4030*MS, 4070*MS)
NOW = 4130*MS


def tracker(upper=.004, lower=-.148):
    tr = SlipTracker()
    tr.allow_reference = False
    tr.reference = (np.array([[2., .2], [19., .2]]), 34., 0., .0308)
    for t, delta in zip(STAMPS, (-.003, .003, 0.)):
        xy = tr.reference[0] + [[upper, .002], [lower + delta, .002]]
        tr.window.append((t, xy, 34.1, .01, .0308, .99))
    tr.prev = Slip('stable', .35*upper+.65*lower, .002, .99, .01, 0., STAMPS[-1], 'sleeve')
    return tr


def contact(t, **kwargs):
    r = Contact(t, 925., 480., 170., -.038, .588, .041, True, False, True,
                None, .99, 'marks', 6, .04, .998)
    return replace(r, **kwargs)


def example(depth=5.09):
    tr = tracker()
    history = SeatHistory()
    shaft = []
    for i, z in enumerate(np.linspace(.55, 3.59, 22)):
        t = (2250 + 45*i)*MS
        length = 34. * (1. - (z-.046)/5.5)
        history.add(contact(t, span=161., separation=.738, shadow=.18, hidden=False,
                            flush=False, visible_metal_px=length))
        shaft.append((t, z, length, 34.))
    for t in STAMPS:
        history.add(contact(t))
    cam = object()
    shot = NS(cam=cam, live=lambda: True, wrist=NS(ns=STAMPS[-1], generation=1), held=None,
              seat=history.samples[-1], contact_occluded=False,
              face=NS(edge=np.array([[0., 0.], [170., 0.]]), measured_marks=2, recenter_only=False),
              sleeve=NS(shoulder_observed=True, bright_transition=False, support=27, wall_rms_px=.03))
    q = np.array([99.08, 64.28, 107.67, 72.66, 80.36, 35.40, 63.98])
    cfg = profile()
    cfg.update(tip_mm=152.623, tip_side_mm=-.06)
    raw, rot = tip_pose(q, cfg)
    slip_mm = np.array([tr.prev.axial_mm, tr.prev.lateral_mm])
    def corrected(p, r):
        return p + r[:, :2] @ slip_mm
    tip = corrected(raw, rot)
    n = -rot[:, 0]
    rim = tip + n*depth
    current = NS(stamp=STAMPS[-1], rim=rim.copy(), tip=tip.copy())
    reference = NS(normal=n.copy(), rim=rim.copy())
    live = NS(xyz=rim.copy())
    a = Immersion('near_seat', depth_mm=depth, confidence=.94, stamp_ns=STAMPS[-1],
                  remaining_mm=5.5-depth, optical_mm=depth+.025, lateral_mm=.02,
                  shortened=True, supported=True)
    b = SeatEstimate('seated', confidence=.99, shortened=True, complete=True,
                     depth_mm=depth, stamp_ns=STAMPS[-1])
    state = dict(joints=[dict(dq_rad_s=.0036) for _ in range(7)],
                 motion_active=False, cartesian_trajectory_active=False,
                 gripper=dict(active=True, mode=1, tau_nm=-.78, opening=.0308, goal_opening=0.))
    events = []
    job = NS(engaged=True, after_stroke_ns=3940*MS, stroke_stage=2, crossed_rim=True,
             axial_latched=True, last_captured=STAMPS[-1], completion_sent=False,
             completion_held=False, coupled_shift=None, edge_mode=True,
             grip_ready=lambda: True, slip_tracker=tr, grip_slip=tr.prev, slip_mm=slip_mm,
             frozen_slip=np.zeros(2), seats=history, effort=NS(error=None, onset=2.),
             last_effort=dict(status='measured', samples=295, max_gap_ms=10., peak_nm=.763,
                              tail_nm=-.00001), tr=NS(latest=shot), d=NS(cam=cam),
             immersion=NS(_base=reference, shaft=shaft, _camera=cam, _generation=1),
             immersion_state=a, seat_estimate=b,
             seat_track=NS(_motion=deque([current]), _reference=[reference], _camera=cam, _generation=1),
             arm=NS(read=lambda: state), exposure_pose=lambda s: q if s == STAMPS[-1] else None,
             corrected_tip=corrected, cfg=cfg, events=events,
             log=lambda event, **data: events.append((event, data)))
    return job, tip, live, STAMPS[-1], NOW


def test_independent_upper_edge_does_not_modify_raw_evidence():
    job, tip, face, stamp, now = example()
    original_tip, original_slip = tip.copy(), job.slip_mm.copy()
    a, b, tr = job.immersion_state, job.seat_estimate, job.grip_slip
    assert height_conflict(job)
    view = terminal_view(job, tip, face, stamp, now)
    assert view is not job and not height_conflict(view)
    assert view.immersion_state.depth_mm == pytest.approx(5.09 + .51*.152)
    assert view.seat_estimate.depth_mm == pytest.approx(view.immersion_state.depth_mm)
    assert job.immersion_state is a and job.seat_estimate is b
    assert job.grip_slip is tr and job.slip_tracker.prev is tr
    assert np.array_equal(tip, original_tip) and np.array_equal(job.slip_mm, original_slip)
    assert height_conflict(job) and not job.completion_sent
    assert job.events[0][0] == 'terminal_sleeve_measurement'
    with pytest.raises(FrozenInstanceError):
        view.immersion_state = a


@pytest.mark.parametrize('top,lower', [
    (-.13, -.15), (0., 0.), (.09, -.06), (.02, .16), (.03, -.18),
    (-.02, -.08), (-.04, -.32), (.4, .4), (-.4, -.4), (.0, np.nan)])
def test_real_motion_and_unresolved_edges_are_not_corrected(top, lower):
    tr = tracker(top, lower)
    assert _shift(tr, tr.prev, STAMPS) is None


@pytest.mark.parametrize('depth', (4.800, 4.811, 4.823, 4.835, 4.999, 5.022, 5.33, 5.50))
def test_old_short_releases_and_unrelated_observations_bypass_estimator(depth):
    case = example(depth)
    assert terminal_view(*case) is case[0]


@pytest.mark.parametrize('case', (
    'in_motion', 'wrong_axis', 'prestroke', 'no_capture', 'not_crossed', 'too_old',
    'no_grip', 'slipped', 'stopped', 'completion', 'clearance', 'carrier', 'recovery',
    'recorded_bias', 'missing_shaft', 'slip_lateral', 'rigid_motion', 'width',
    'tilt', 'opening', 'lower_scatter', 'camera_generation', 'jaw_offset', 'wrong_camera',
    'stale_frame', 'replay', 'dark', 'bright', 'weak', 'lost_marker', 'hidden_object',
    'obstructed', 'not_flush', 'not_seated', 'unknown_depth', 'incompatible_planes',
    'shaft_missing', 'wrong_tip', 'missing_pose', 'release_error', 'bad_tail',
    'positive_tail', 'bad_peak', 'stale_load', 'stale_feedback', 'motor_fault',
    'plate_displaced', 'not_engaged', 'reordered', 'slip_rotation', 'motor_trajectory',
    'encoder_wrong_time', 'apparent_conflict', 'old_sequence', 'not_live',
    'missing_exposures', 'too_few_links', 'offstroke'))
def test_no_repair_without_all_independent_evidence(case):
    x, tip, face, stamp, now = example()
    r = x.slip_tracker
    shot = x.tr.latest
    state = x.arm.read()
    if case == 'in_motion': state['motion_active'] = True
    elif case == 'wrong_axis': x.edge_mode = False
    elif case == 'prestroke': x.after_stroke_ns = STAMPS[0]
    elif case == 'no_capture': x.axial_latched = False
    elif case == 'not_crossed': x.crossed_rim = False
    elif case == 'too_old': now += 160*MS
    elif case == 'no_grip': state['gripper']['opening'] = 0.
    elif case == 'slipped': x.grip_slip = replace(r.prev, status='slip')
    elif case == 'stopped': x.completion_held = True
    elif case == 'completion': x.completion_sent = True
    elif case == 'clearance': x.stroke_stage = 1
    elif case == 'carrier': x.coupled_shift = np.array([.1, 0., 0.])
    elif case == 'recovery': x.recovering = True
    elif case == 'recorded_bias': x.cfg['_depth_recovery'] = {'source': 'verified_extraction'}
    elif case == 'missing_shaft': x.immersion.shaft = x.immersion.shaft[:4]
    elif case == 'slip_lateral': r.window[0][1][0, 1] += .1
    elif case == 'rigid_motion': r.window[1][1][0, 0] -= .11
    elif case == 'width': r.window[1] = (*r.window[1][:2], 35., *r.window[1][3:])
    elif case == 'tilt': r.window[1] = (*r.window[1][:3], .3, *r.window[1][4:])
    elif case == 'opening': r.window[1] = (*r.window[1][:4], .04, r.window[1][-1])
    elif case == 'lower_scatter': r.window[1][1][1, 0] -= .08
    elif case == 'camera_generation': shot.wrist.generation = 2
    elif case == 'old_sequence': x.seat_track._generation = 2
    elif case == 'not_live': shot.live = lambda: False
    elif case == 'missing_exposures': x.seats.exposures.clear()
    elif case == 'too_few_links': x.seats.exposures = deque(list(x.seats.exposures)[:2])
    elif case == 'offstroke': x.effort.onset = 3.6
    elif case == 'jaw_offset': r.jaw_offset_px = 1.
    elif case == 'wrong_camera': shot.cam = object()
    elif case == 'stale_frame': shot.wrist.ns -= MS
    elif case == 'replay': r.window[1] = r.window[0]
    elif case == 'dark': shot.contact_occluded = True
    elif case == 'bright': shot.sleeve.bright_transition = True
    elif case == 'weak': shot.sleeve.wall_rms_px = .5
    elif case == 'lost_marker': shot.face.measured_marks = 1
    elif case == 'hidden_object': shot.held = object()
    elif case == 'obstructed': x.seats.samples[1] = replace(x.seats.samples[1], obstructed=True)
    elif case == 'not_flush': x.seats.samples[0] = replace(x.seats.samples[0], flush=False)
    elif case == 'not_seated': x.seat_estimate = replace(x.seat_estimate, phase='captured')
    elif case == 'unknown_depth': x.immersion_state = replace(x.immersion_state, depth_mm=None)
    elif case == 'incompatible_planes': x.seat_estimate = replace(x.seat_estimate, depth_mm=5.29)
    elif case == 'shaft_missing': x.seats.shaft_history.clear()
    elif case == 'wrong_tip': tip[2] += .2
    elif case == 'missing_pose': x.exposure_pose = lambda s: None
    elif case == 'release_error': x.effort.error = 'bad'
    elif case == 'bad_tail': x.last_effort['tail_nm'] = -.13
    elif case == 'positive_tail': x.last_effort['tail_nm'] = .14
    elif case == 'bad_peak': x.last_effort['peak_nm'] = .95
    elif case == 'stale_load': x.last_effort['max_gap_ms'] = 50.
    elif case == 'stale_feedback': state['joints'][2]['dq_rad_s'] = .05
    elif case == 'motor_fault': state['fault'] = 'motor'
    elif case == 'plate_displaced': face.xyz[2] += .18
    elif case == 'not_engaged': x.engaged = False
    elif case == 'reordered': r.window.reverse()
    elif case == 'slip_rotation': x.grip_ready = lambda: False
    elif case == 'motor_trajectory': state['cartesian_trajectory_active'] = True
    elif case == 'encoder_wrong_time': x.exposure_pose = lambda s: np.zeros(7)
    elif case == 'apparent_conflict': x.immersion_state = replace(x.immersion_state, conflict=True)
    else: raise AssertionError(case)
    assert terminal_view(x, tip, face, stamp, now) is x and not x.events
