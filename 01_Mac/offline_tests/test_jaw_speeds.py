import time

import numpy as np
import pytest

from r1_control import protection
from r1_control.bus import MockBus
from r1_control.config import load_config
from r1_control.controller import ArmController, ControlMode
from r1_control.operator_native import jaw_clock_rate, settling_receipt


def test_shared_speed_preserves_default_and_migrates_equal_old_settings(monkeypatch,tmp_path):
    values=tmp_path/"jaw-speeds.json"
    monkeypatch.setattr(protection,"jaw_speed_file",values)
    cfg=load_config().get_arm("arm3")
    assert protection.read_jaw_speed(cfg.gripper)==(15.,100.)
    values.write_text('{"open":40,"close":40}')
    assert protection.read_jaw_speed(cfg.gripper)==(40.,100.)
    protection.save_jaw_speed(cfg.gripper,250)
    for rejected in (-1,501,float("nan"),True):
        with pytest.raises(ValueError):
            protection.save_jaw_speed(cfg.gripper,rejected)
    active=protection.configured_arm(cfg).gripper
    assert (active.max_speed_rad_s,active.speed_percent)==(40.,250.)


def test_shared_speed_pauses_slows_or_assists_without_boosting_final_closure():
    cfg=load_config().get_arm("arm3")

    class Capture(MockBus):
        def step(self,arm_cmds,gripper_cmd=None):
            self.gripper_cmd=gripper_cmd

    q=np.radians([35,65,22,37,2,-24,9])
    arm=ArmController(cfg,mock=True)
    bus=Capture(cfg,initial_q=q,initial_gripper_q=3.)
    bus.open()
    arm._bus=bus
    arm._q_cmd=q.copy()
    arm._mode=ControlMode.HOLD
    arm._snapshot=bus.snapshot()
    arm._gripper_active=True
    arm.set_gripper_force(.25)

    try:
        def step(percent, position, *, far=False):
            arm.set_gripper_speed(percent)
            arm._gripper_q_cmd=3.
            arm.set_gripper_opening(position,free_closing=far)
            arm._step_once(.005,time.monotonic())
            return bus.gripper_cmd

        assert step(0,.9).q==pytest.approx(3.)
        assert step(50,.9).q < step(100,.9).q
        assert step(100,.9).tau==0.
        assert 0. < step(500,.9).tau <= .10
        assert -.10 <= step(500,.30,far=True).tau < 0.
        assert step(500,.1415,far=True).tau==0.
        assert step(500,.30).tau==0.
    finally:
        bus.close()


def test_zero_speed_does_not_consume_the_jaw_receipt_timeout():
    tick=[0.]
    def read():
        return {"gripper":{"speed_percent":0 if tick[0]<2. else 100}},(round(tick[0]*1000),)

    result=settling_receipt(read,lambda _:True,wait_s=.5,clock_rate=jaw_clock_rate,
                            tick=lambda:tick[0],sleep=lambda dt:tick.__setitem__(0,tick[0]+dt))
    assert result["gripper"]["speed_percent"]==100 and tick[0]>=2.
