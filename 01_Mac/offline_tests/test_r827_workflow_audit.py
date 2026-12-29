from types import SimpleNamespace

import numpy as np
import pytest

from r1_control.usbc import pickup_start
from r1_control.usbc.insertion_guard import RollingEntry
from r1_control.usbc.tasks import Insert
from test_r824_single_stroke import normal_insertion
from test_rt123_flow import SimClock


def test_one_unclassified_pickup_frame_does_not_restart_the_grip(monkeypatch):
    sim = SimClock(monkeypatch, 'normal')
    stance = sim.job
    sim.running = True
    state = dict(gripper={'opening': .037})
    calls = []
    closes = []

    def evidence(shot, cfg, **kwargs):
        calls.append(shot.wrist.ns)
        if len(calls)==2:
            return None,'等待线头'
        return SimpleNamespace(stamp_ns=shot.wrist.ns,center_xy_mm=np.zeros(2)),'线头在指间'

    monkeypatch.setattr(pickup_start,'ready',lambda state: True)
    monkeypatch.setattr(pickup_start,'evidence',evidence)
    monkeypatch.setattr(pickup_start,'loaded',lambda grip: bool(closes))
    monkeypatch.setattr(pickup_start.GraspMixin,'close_cable',lambda job: closes.append(job))
    monkeypatch.setattr(stance.arm,'read',lambda: state)
    for _ in range(4):
        sim.tick()
    pickup_start.secure(stance,state)
    assert len(calls)==3
    assert closes==[stance]


def test_terminal_proof_is_reacquired_before_single_release(monkeypatch):
    sim = normal_insertion(monkeypatch,'normal')
    begin_finish=Insert.begin_finish
    expired=False

    def invalidate_once(job):
        nonlocal expired
        begin_finish(job)
        if not expired:
            expired=True
            original=job.seats.seated_frames
            def expiry(now):
                job.seats.seated_frames=original
                return False
            job.seats.seated_frames=expiry

    monkeypatch.setattr(Insert,'begin_finish',invalidate_once)
    sim.run()
    sim.assert_completed()
    assert expired
    assert len(sim.press_starts)==1
    assert len(sim.grip_calls)==1


def test_optical_window_dropout_slows_descent_before_the_rim():
    tip=np.array([0.,0.,2.25])
    job=SimpleNamespace(
        baseline=(tip,np.eye(3),np.zeros(3),0.,np.array([0.,0.,1.])),
        arm=SimpleNamespace(commanded_tip=lambda: tip),
        tr=SimpleNamespace(latest=None),
        seats=SimpleNamespace(samples=[SimpleNamespace(stamp=1_000_000_000)]),
        pose=lambda: (None,tip,np.eye(3)),corrected_tip=lambda point,rotation: point,
        single_stroke=True)
    entry=RollingEntry(job)
    entry.check(job,1_100_000_000)
    assert 0.<entry.pace_scale<.25
    assert not entry.allow_entry and not entry.wait_expired
    entry.check(job,1_950_000_000)
    assert not entry.allow_entry and entry.wait_expired


def test_verified_capture_completes_only_the_remaining_axial_travel(monkeypatch):
    sim = normal_insertion(monkeypatch,'partial')
    sim.run()
    sim.assert_rev123()
    assert sim.job.opened and sim.phases[-1][1]=='插入完成'
    assert len(sim.grip_calls)==1
    assert len(sim.press_starts)==2
    assert sim.press_starts[1][1]==pytest.approx(-2.2,abs=.15)
    assert sum(r['event']=='capture_finish' for r in sim.records)==1
    assert sim.grip_calls[0][2]==pytest.approx(-5.5,abs=.12)
