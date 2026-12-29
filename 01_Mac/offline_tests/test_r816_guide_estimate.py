"""Synthetic inputs for a read-only guide observation. No recording or hardware."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace as NS
import numpy as np
import pytest

from r1_control.usbc.guide_estimate import GuideCalibration, estimate
from r1_control.usbc.geometry_usb import profile, edge_target
from r1_control.usbc.grip_pose import SleeveObservation
from r1_control.usbc.seating import Contact


def example(shift=0.):
    q = np.array([39.57, 126., 81.86, 74.281, -43.60, -15.039, -74.671])
    cfg = dict(profile(), tip_mm=152.49, tip_side_mm=-.16, tip_cross_mm=4.25)
    edge = np.array([[836.97, 584.61], [1011.44, 578.03]])
    edge[:, 0] += shift
    face = NS(edge=edge, measured_marks=2)
    stamp = 1_993_217_000
    wrist = NS(wrist_pts=True, ns=stamp, age=.074, image=NS(shape=(1080, 1920, 3)))
    sleeve = SleeveObservation(np.array([922.59, 386.79]), np.array([924.01, 492.46]),
                              39.53, .77, -.45, .11, 19, .87, True, False,
                              np.array([922.69, 441.39]), np.array([873.71, 441.23]),
                              np.array([971.68, 441.55]), .89)
    seat = Contact(stamp, 924.01, 492.46, np.linalg.norm(edge[1]-edge[0]), -.018,
                   .509, .023, True, False, flush=True, sleeve_quality=.87,
                   dark_run_px=0, tail_darkness=.52, tail_recovery=.975)
    s = NS(wrist=wrist, face=face, sleeve=sleeve, seat=seat, held=None)
    c = GuideCalibration((-.33, .64), (52., -53., 40.), .0307)
    target = edge_target(q, [face], wrist.image.shape, cfg, raw=True)
    return s, q, cfg, target, c, .0307


def test_estimate_is_reproducible_local_and_read_only():
    s, q, cfg, target, cal, op = example()
    points = target.points.copy()
    cfg_before = deepcopy(cfg)
    geometry = estimate(s, q, cfg, target, cal, op)
    assert geometry and geometry.stamp_ns == s.wrist.ns and geometry.weight == 1.
    assert geometry.local_mm == (*geometry.lateral_mm, -geometry.depth_mm)
    assert .01 < np.linalg.norm(geometry.lateral_mm) < .5
    assert 5.8 < geometry.depth_mm < 6.5
    # A shifted marker changes the prediction. No success flag forces zero.
    displaced = estimate(*example(1.2))
    assert displaced and abs(displaced.lateral_mm[1] - geometry.lateral_mm[1]) > .08
    np.testing.assert_equal(target.points, points)
    assert cfg == cfg_before
    assert estimate(s, q, cfg, target, cal, op) == geometry
    s.seat = replace(s.seat, shadow=.075)
    partial = estimate(s, q, cfg, target, cal, op)
    assert partial.weight == pytest.approx(.5)
    assert np.linalg.norm(partial.lateral_mm) > np.linalg.norm(geometry.lateral_mm)


def test_depth_is_measured_with_the_current_span():
    s,q,cfg,target,cal,op = example()
    z = estimate(s,q,cfg,target,cal,op)
    s.face.edge[1,0] -= .75
    s.seat = replace(s.seat,span=float(np.linalg.norm(s.face.edge[1]-s.face.edge[0])))
    target = edge_target(q, [s.face], s.wrist.image.shape, cfg, raw=True)
    moved = estimate(s,q,cfg,target,cal,op)
    assert moved is not None and z.depth_mm - moved.depth_mm > .20


@pytest.mark.parametrize('bad', ['missing', 'wrong_grip', 'jaw_open', 'missing_jaw', 'tilt', 'occlusion',
                                  'metal', 'reflection', 'shadow', 'tail', 'age', 'stale', 'wrong_mark',
                                  'wrong_type', 'prior_shift', 'stale_pose', 'invalid_angle', 'missing_marker',
                                  'proof', 'nonfinite', 'unmatched', 'legacy', 'held', 'bad_size'])
def test_no_estimate_from_missing_or_incompatible_inputs(bad):
    s,q,cfg,target,cal,op = example()
    if bad == 'missing': cal = None
    if bad == 'wrong_grip': cal = replace(cal,sleeve_px=(75.,-22.,42.))
    if bad == 'jaw_open': op += .006
    if bad == 'missing_jaw': s.sleeve = replace(s.sleeve,jaw_left_px=None)
    if bad == 'tilt': s.sleeve = replace(s.sleeve,tilt_deg=5.1)
    if bad == 'occlusion': s.seat = replace(s.seat,obstructed=True)
    if bad == 'metal': s.seat = replace(s.seat,visible_metal_px=19.)
    if bad == 'reflection': s.sleeve = replace(s.sleeve,bright_transition=True)
    if bad == 'shadow': s.seat = replace(s.seat,shadow=.18)
    if bad == 'tail': s.seat = replace(s.seat,tail_recovery=.5)
    if bad == 'age': s.wrist.age = .35
    if bad == 'stale': s.seat = replace(s.seat,stamp=5)
    if bad == 'wrong_mark': s.face.edge[0,0] += .8
    if bad == 'wrong_type': s.seat = replace(s.seat,source='housing')
    if bad == 'prior_shift': target.registration_mm = [.15,.16]
    if bad == 'stale_pose': q[2] += 1.
    if bad == 'invalid_angle': q[5] = np.nan
    if bad == 'missing_marker': s.face.measured_marks = 1
    if bad == 'proof': s.occupied = True
    if bad == 'nonfinite': cal = replace(cal,offset_mm=(np.nan,.1))
    if bad == 'unmatched': s.wrist.ns -= 1
    if bad == 'legacy': s.wrist.wrist_pts = False
    if bad == 'held': s.held = object()
    if bad == 'bad_size': s.wrist.image.shape = (360,640,3)
    assert estimate(s,q,cfg,target,cal,op) is None
