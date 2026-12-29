import time

import numpy as np
import pinocchio as pin

from r1_control.bus import MockBus
from r1_control.config import load_config
from r1_control.controller import ArmController, ControlMode


def test_shared_payload_is_used_by_guide_hold_and_legacy_planner():
    from model import model as planner_model

    cfg = load_config().get_arm("arm3")
    assert cfg == load_config("config/profile.yaml").get_arm("arm3")
    assert cfg.payload.mass_kg == .67
    assert cfg.payload.com_link7_m == (0., -.09, 0.)
    q = np.radians([35, 65, 22, 37, 2, -24, 9])
    arm = ArmController(cfg, mock=True)
    bus = MockBus(cfg, initial_q=q)
    bus.open()
    arm._bus = bus
    arm._mode = ControlMode.GUIDE
    baseline = arm.kin.gravity_torque(q)
    planned = pin.computeGeneralizedGravity(planner_model, planner_model.createData(), q)
    np.testing.assert_allclose(planned, baseline, atol=1e-12)

    def cycle(dt=.05):
        arm._step_once(dt, time.monotonic())
        return np.asarray(arm._cycle_log.data[-1][7])

    try:
        commands = cycle()
        np.testing.assert_allclose(commands[:, 2], baseline)
        assert all(commands[:, 3] == 0)

        for mode in (ControlMode.CARTESIAN, ControlMode.JOINT, ControlMode.HOLD):
            arm.set_mode(mode)
            np.testing.assert_allclose(cycle()[:, 2], baseline)
    finally:
        bus.close()
