"""Free-space compensation tests. No hardware handles or background threads."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from r1_control.cartesian_friction import CURVES, apply_alignment_friction
from r1_control.config import load_config
from r1_control.controller import ArmController, ControlMode

KP = np.array([60., 60., 60., 60., 40., 40., 30.])
LIMITS = np.array([60., 60., 33., 33., 33., 10., 10.])


def friction(lag, speed, initial=0., angle=0.):
    command = np.zeros(7)
    command[5] = angle
    effort = np.broadcast_to(initial, (7,)).astype(float).copy()
    apply_alignment_friction(effort, command, command+.01*speed, command-lag, LIMITS, .01, KP)
    return effort


@pytest.mark.parametrize("speed", [-.02, .02])
def test_alignment_only_when_tracking_behind(speed):
    sign = np.sign(speed)
    value = friction(sign*.003, speed)
    for i in range(7):
        if i in CURVES:
            assert 0 < sign*value[i] <= .25 * KP[i] * .003
        else:
            assert value[i] == 0
    np.testing.assert_array_equal(friction(-sign*.003, speed), 0.)
    np.testing.assert_array_equal(friction(0., speed), 0.)
    np.testing.assert_array_equal(friction(sign*.003, 0.), 0.)
    np.testing.assert_array_equal(friction(sign*.003, speed*10), 0.)
    assert friction(sign*.003, speed, angle=-.55)[5] == 0
    assert np.max(np.abs(friction(sign*.05, speed))) <= .12
    assert np.all(np.abs(friction(sign*.05, speed, sign*(LIMITS-.01))) <= LIMITS)


def cycle(allow=True, enabled=True, complete=False, limited=False, ready=True):
    cfg = load_config('config/profile.yaml').get_arm('arm3')
    assert cfg.cartesian_alignment_friction
    arm = ArmController(cfg.model_copy(update={'cartesian_alignment_friction':enabled}), mock=True)
    arm._mode = ControlMode.CARTESIAN
    q = np.radians([35, 65, 22, 37, 2, -24, 9])
    arm._q_cmd = q.copy()
    route = SimpleNamespace(free_alignment=allow, duration=1., elapsed=1. if complete else .5,
                            advance=Mock(return_value=(q+.0002, 1 if limited else None, 1.)))
    arm._cartesian_trajectory = route
    effort = np.zeros(7)
    arm._step_cartesian(q-.003, SimpleNamespace(all_arm_ready=ready), .01, 0., .015, effort)
    np.testing.assert_array_equal(arm._q_cmd, q+.0002)
    return effort


def test_automatic_alignment_opt_in_only():
    assert np.count_nonzero(cycle()) == len(CURVES)
    for options in [dict(allow=False), dict(enabled=False), dict(complete=True),
                    dict(limited=True), dict(ready=False)]:
        np.testing.assert_array_equal(cycle(**options), 0.)
