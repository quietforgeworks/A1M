"""Pure numerical checks of the optional rev488 posture branch. No device access."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from transfer import OBS
from r1_control.rev123 import geometry_core
from r1_control.rev123_path import RobotunePath
from r1_control.usbc import axial_posture as posture
from r1_control.usbc.cartesian import plan, tool_frame
from r1_control.usbc.geometry_usb import profile


def sample():
    # A rounded local branch with a stored downward reference; SI joint angles.
    actual = np.array([1.65931, .89893, 1.66148, 1.29627, .75198, -.59255, 1.24141])
    start = np.array([1.65873, .89496, 1.66304, 1.29552, .75210, -.59458, 1.24156])
    cfg = profile()
    tool = tool_frame(cfg)
    engine = geometry_core()
    normal = np.array([0., 0., 1.])
    command = engine.fk(start + OBS, tool)
    measured = engine.fk(actual + OBS, tool)
    lead = (measured[:3, 3] - command[:3, 3]) @ normal * 1000.
    gate = NS(gap_mm=4.90, command_gap_mm=4.90-lead, crossed=False, allow_entry=False,
              heartbeat_s=20.)
    cfg.update(_grasp_model=True, _rolling_gate=gate)
    goal = command.copy()
    goal[:3, 3] -= normal * .001 * (gate.command_gap_mm + cfg['seat_depth_mm'])
    nodes = engine.line(start, OBS, tool, goal, np.radians(2.65), .14, .006, .50, .10)
    source = RobotunePath(nodes, actual, .14, 'MoveL', protect=True, axis=normal, minimum=.10)
    source.lowest_tip = 26. + 1000. * goal[2, 3]
    return NS(route=source, cfg=cfg, gate=gate, nodes=nodes, tool=tool, goal=goal,
              velocity=.14, withdraw=False)


def choose(s):
    return posture.prefer_axial(s.route, s.nodes, s.tool, s.goal, s.cfg, s.velocity,
                                withdraw=s.withdraw)


@pytest.mark.parametrize('slow,scale', [(False, .66), (True, .54)])
def test_pure_axis_full_path_retimed_without_relaxing_the_entry_gate(slow, scale):
    s = sample()
    s.cfg['_slow_entry'] = slow
    raw = s.nodes.copy()
    original = s.route.samples.copy()
    path = choose(s)
    assert path is not s.route
    assert path.capture_clock[0] == scale
    assert path.set_capture_clock(scale)
    assert path.protect and path.axial_posture['spring_ratio'] <= .99
    np.testing.assert_array_equal(raw, s.nodes)
    np.testing.assert_array_equal(s.route.samples, original)
    assert s.route.capture_clock is None
    np.testing.assert_array_equal(path.start, s.route.start)
    np.testing.assert_array_equal(path.measured_start, s.route.measured_start)
    np.testing.assert_array_equal(path.limits, s.route.limits)
    assert not path.samples.flags.writeable
    assert np.all(path.peaks <= path.limits + 1.e-7)
    assert path.duration >= s.route.duration
    engine = geometry_core()
    kp = engine.params()['kp']
    assert (np.linalg.norm(kp * (path.goal - path.start)) <=
            .99 * np.linalg.norm(kp * (s.route.goal - s.route.start)))
    for trace in path.validation_paths():
        assert engine.path_check(np.radians(trace), OBS) == 0
    frames = engine.batch_fk(path.samples[:, 0], OBS, s.tool)
    xy = frames[:, :2] * 1000.
    assert np.max(np.linalg.norm(xy - xy[0], axis=1)) < .04
    assert np.max(np.diff(frames[:, 2])) <= .000005
    assert np.max(np.linalg.norm(frames[:, 3:] - s.goal[:3, :3].T.ravel(), axis=1)) < .00042
    np.testing.assert_allclose(frames[-1, :3], s.goal[:3, 3], rtol=0., atol=1.e-6)
    path.protect_entry(s.gate, s.tool, OBS)
    assert path.check_entry(path.start, path.measured_start, 20.)
    assert not path.check_entry(path.goal, path.measured_start, 20.01)
    assert path.entry_rejected is not None


@pytest.mark.parametrize('case', [
    'withdraw', 'ungated', 'unmeasured_grip', 'past_rim', 'approved', 'close',
    'small_lead', 'no_actual_lead', 'sideways', 'unprotected', 'transit',
    'moving', 'micro', 'reversed', 'wrong_goal', 'wrong_start', 'invalid',
    'weaker_limits', 'started_clock', 'recovery',
])
def test_outside_scope_leaves_the_original_route_untouched(case):
    s = sample()
    if case == 'withdraw': s.withdraw = True
    elif case == 'ungated': s.cfg.pop('_rolling_gate')
    elif case == 'unmeasured_grip': s.cfg['_grasp_model'] = False
    elif case == 'past_rim': s.gate.crossed = True
    elif case == 'approved': s.gate.allow_entry = True
    elif case == 'close': s.gate.gap_mm = 3.4
    elif case == 'small_lead': s.gate.command_gap_mm = 4.8
    elif case == 'no_actual_lead': s.route.measured_start = s.route.start.copy()
    elif case == 'sideways': s.route.axis = np.array([1., 0., 0.])
    elif case == 'unprotected': s.route.protect = False
    elif case == 'transit': s.route.kind = 'MoveJ'
    elif case == 'moving': s.route.elapsed = .015
    elif case == 'micro': s.route.micro_step = np.array([.15, 0., 0.])
    elif case == 'reversed': s.route.axis = -s.route.axis
    elif case == 'wrong_goal': s.goal[0, 3] += .0015
    elif case == 'wrong_start': s.nodes[0, 0] += .001
    elif case == 'invalid': s.nodes[1, 1] = np.nan
    elif case == 'weaker_limits': s.velocity = .3
    elif case == 'started_clock': s.route.set_capture_clock(.54)
    elif case == 'recovery': s.route.departing = True
    before = s.route.samples.copy()
    assert choose(s) is s.route
    np.testing.assert_array_equal(s.route.samples, before)


def test_invalid_alternative_does_not_replace_preflighted_route(monkeypatch):
    s = sample()
    calls = []
    def reject(trace, tag):
        calls.append((len(trace), tag))
        raise RuntimeError('invalid candidate')
    monkeypatch.setattr(posture, 'verify_usb_trace', reject)
    assert choose(s) is s.route and len(calls) == 1
    assert s.route.capture_clock is None and s.route.entry_gate is None


def test_a_singular_nullspace_is_not_a_motion_solution(monkeypatch):
    s = sample()
    def unavailable(*args):
        raise np.linalg.LinAlgError('no reliable null vector')
    monkeypatch.setattr(posture, '_null_direction', unavailable)
    assert choose(s) is s.route


def test_cartesian_planner_uses_the_live_gate_and_preserves_rejection():
    s = sample()
    arm = geometry_core()
    pose = arm.fk(s.route.measured_start + OBS, s.tool)
    xyz = pose[:3, 3] * 1000. + [0., 0., 26.]
    xyz -= s.route.axis * (s.gate.gap_mm + s.cfg['seat_depth_mm'])
    args = (np.degrees(s.route.measured_start), np.degrees(s.route.start),
            xyz, pose[:3, :3], s.cfg, s.velocity)
    path = plan(*args, axial=s.route.axis)
    assert path.entry_gate is s.gate and path.axial_posture['spring_ratio'] < .99
    assert not path.check_entry(path.start, path.measured_start, 20.2)
    assert path.entry_rejected is not None
    s.cfg.pop('_rolling_gate')
    plain = plan(*args, axial=s.route.axis)
    assert plain.entry_gate is None and not hasattr(plain, 'axial_posture')
    np.testing.assert_allclose(arm.fk(plain.goal + OBS, s.tool),
                               arm.fk(path.goal + OBS, s.tool), rtol=0., atol=1.e-6)

