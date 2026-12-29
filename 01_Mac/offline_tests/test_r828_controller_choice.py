import pytest

import test_rt123_flow as flow
from r1_control.usbc.tasks import Insert


def test_same_insert_task_runs_with_native_cartesian_controller(monkeypatch):
    original=flow.ArmController

    def native(config,**kwargs):
        settings=config.model_copy(update={'cartesian_backend':'legacy',
            'cartesian_alignment_friction':True,'cartesian_friction_trial':False})
        return original(settings,**kwargs)

    monkeypatch.setattr(flow,'ArmController',native)
    sim=flow.SimClock(monkeypatch,'normal')
    sim.job.single_stroke=True
    sim.job.cfg.update(_servo_entry=True,_single_stroke=True,_outline_datum=True)
    assert type(sim.job) is Insert
    assert sim.arm._rt is None
    sim.run()
    assert sim.job.opened
    assert sim.phases[-1][1]=='插入完成'
    assert len(sim.press_starts)==1
    assert sim.grip_calls[0][2]==pytest.approx(-5.5,abs=.18)
