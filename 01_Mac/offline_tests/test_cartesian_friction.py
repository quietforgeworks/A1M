import math
import time

import numpy as np

from r1_control.bus import MockBus
from r1_control.cartesian_friction import CURVES, apply_cartesian_friction
from r1_control.config import load_config
from r1_control.controller import ArmController, ControlMode


def test_cartesian_cycle_emits_compensation_on_only_the_selected_axes(monkeypatch):
    cfg = load_config("config/profile.yaml").get_arm("arm3")
    start = np.radians([35, 65, 22, 37, 2, -24, 9])
    dt = 0.01
    velocity = np.array([.02, -.02, .02, .02, -.02, .02, .02])

    def send_cycle(enabled, automatic=False):
        arm = ArmController(cfg.model_copy(update={"cartesian_friction_trial": enabled}), mock=True)
        bus = MockBus(arm.config, initial_q=start)
        bus.open()
        arm._bus = bus
        arm._mode = ControlMode.CARTESIAN
        arm._q_cmd = start.copy()
        pose = arm.kin.fk(start)
        arm.set_cartesian_target(pose.position + [0, 0, .002], automatic=automatic)
        arm._cart_rot = pose.rotation
        monkeypatch.setattr(arm.kin, "solve_ik_step", lambda q, *a, **kw: q + dt * velocity)
        try:
            arm._step_once(dt, time.monotonic())
            return np.asarray(arm._cycle_log.data[-1][7])
        finally:
            bus.close()

    before = send_cycle(False)
    after = send_cycle(True)
    expected = np.zeros(7)
    for axis, (positive, negative, _) in CURVES.items():
        expected[axis] = (positive if velocity[axis] > 0 else negative) * math.tanh(velocity[axis] / .02)
    np.testing.assert_allclose(after[:, 2] - before[:, 2], expected, atol=1e-12)
    np.testing.assert_array_equal(after[:, [0, 1, 3, 4, 5]], before[:, [0, 1, 3, 4, 5]])
    np.testing.assert_array_equal(send_cycle(True, automatic=True), send_cycle(False, automatic=True))


def test_compensation_at_rest_and_outside_wrist_band():
    dt = .01
    limits = np.array([60, 60, 33, 33, 33, 10, 10])
    previous = np.zeros(7)
    original = np.array([1., 0., 0., 0., 0., 1., 0.])
    torque = original.copy()
    apply_cartesian_friction(torque, previous, previous, previous, limits, dt)
    np.testing.assert_array_equal(torque, original)

    for angle, fraction in ((-27., 1.), (-29., .5), (-30., 0.), (-31.65, 0.)):
        measured = np.zeros(7)
        measured[5] = math.radians(angle)
        previous = measured.copy()
        command = measured.copy()
        command[5] += .02 * dt
        torque = original.copy()
        apply_cartesian_friction(torque, previous, command, measured, limits, dt)
        np.testing.assert_allclose(torque[5], 1. + fraction * CURVES[5][0] * math.tanh(1.))

    torque = limits.astype(float) - .01
    command = previous.copy()
    command[0] += .02 * dt
    apply_cartesian_friction(torque, previous, command, previous, limits, dt)
    assert torque[0] == limits[0]
