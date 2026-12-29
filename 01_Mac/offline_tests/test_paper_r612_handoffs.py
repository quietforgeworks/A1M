from concurrent.futures import ThreadPoolExecutor
from threading import Condition, Event
from types import SimpleNamespace
from time import monotonic

import numpy as np
import pytest

import motion
from r1_control import cartesian_pacing as pacing
from r1_control.controller import ArmController
from r1_control.diagnostic_ring import CycleRing


def snapshot(sequence, *, position=0., command=0., opening=.68, goal=.68, active=False):
    return dict(mode="cartesian",motion_active=active,feedback_sequence=sequence,
                gripper=dict(active=True,opening=opening,goal_opening=goal,stamp_ns=sequence),
                joints=[dict(q_rad=np.radians(position),q_cmd_deg=command,
                             dq_rad_s=0.,stamp_ns=sequence) for _ in range(7)])


def motion_with(checkpoint, current):
    m=motion.Motion.__new__(motion.Motion)
    m.paper_cycle=True
    m.paper_checkpoint=(monotonic(),checkpoint)
    m.state=lambda **_:current
    m.log=SimpleNamespace(note=lambda *a,**kw:None)
    return m


def test_verified_stationary_anchor_handoff_has_no_new_dwell():
    before=snapshot(12)
    current=snapshot(13,position=.024)
    m=motion_with(before,current)
    m.stable=lambda *_a,**_k:pytest.fail("repeated dwell after unchanged checkpoint")
    grip_checks=[]
    assert m.paper_handoff("transfer",check_grip=grip_checks.append) is current
    assert grip_checks==[current["gripper"]]
    np.testing.assert_array_equal(m.anchor,np.zeros(7))


@pytest.mark.parametrize("current",[
    snapshot(11),
    snapshot(13,position=.10),
    snapshot(13,command=.10),
    snapshot(13,opening=.58),
    snapshot(13,goal=.48),
    snapshot(13,active=True),
])
def test_changed_stale_or_active_checkpoint_needs_new_confirmation(current):
    m=motion_with(snapshot(12),current)
    m.stable=lambda *_a,**_k:"checked anew"
    assert m.paper_handoff("transfer")=="checked anew"


def test_native_control_snapshot_notification_does_not_lose_an_early_publish():
    arm=ArmController.__new__(ArmController)
    arm._feedback_updated=Condition()
    arm._feedback_sequence=2
    assert arm.wait_feedback(1,0.)
    assert not arm.wait_feedback(2,0.)
    entered=Event()
    def wait():
        entered.set()
        return arm.wait_feedback(2,.4)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(wait)
        assert entered.wait(.2)
        with arm._feedback_updated:
            arm._feedback_sequence=3
            arm._feedback_updated.notify_all()
        assert future.result(timeout=.3)


def test_paper_uses_producer_wait_while_old_transport_uses_bounded_polling():
    recorded=[]
    m=SimpleNamespace(paper_cycle=True,ctrl=SimpleNamespace(
        wait_feedback=lambda sequence,timeout:recorded.append(("published",sequence,timeout))),
        stop=SimpleNamespace(is_set=lambda:False,wait=lambda n:recorded.append(("fallback",n))))
    motion.wait_motion_feedback(m,snapshot(4),.018)
    motion.wait_motion_feedback(m,{},.018)
    assert recorded==[("published",4,.022),("fallback",.018)]


def test_arrival_reads_each_notified_sample_and_reuses_target_forward_kinematics(monkeypatch):
    current=[0]
    counter=[]
    def read():
        state=snapshot(current[0],command=0.)
        return dict(state,fault=None,stale_channels=[],cartesian_trajectory_active=False)
    def notify(_):
        current[0]+=1
    def fk(angle):
        counter.append(np.asarray(angle).copy())
        return SimpleNamespace(position=np.zeros(3),rotation=np.eye(3))
    kinematics=SimpleNamespace(fk=fk,orientation_error_rad=lambda *a:0.)
    monkeypatch.setattr(pacing.time,"sleep",lambda *_:pytest.fail("timer poll used"))
    goal=np.full(7,1.)
    arrived=pacing.arrived(kinematics,read,goal,since=np.zeros(7),wait_feedback=notify,
                           tolerance=pacing.arrival.Tolerance(1.5,1.5))
    assert arrived["feedback_sequence"]==4
    assert sum(np.array_equal(q,np.radians(goal)) for q in counter)==1


def test_pose_history_gets_only_the_recent_suffix():
    ring=CycleRing()
    ring.data.extend((n,) for n in range(1,2401))
    assert ring.recent(3)==((2400,),(2399,),(2398,))
    assert ring.recent(0)==()


def test_camera_pose_uses_snapshot_time_and_interpolates_the_bracket():
    ring=CycleRing()
    def row(start, q):
        return (0,start,start*1e9+4_000_000,"cartesian",None,None,
                [(0,q)]*7,[],(None,1.),start)
    ring.data.extend([row(1.,.100),row(1.010,.110)])
    assert ring.arm_pose_at(1_005_000_000)==pytest.approx((.105,)*7)
    assert ring.arm_pose_at(1_011_000_000)==pytest.approx((.110,)*7)
    assert ring.arm_pose_at(1_090_000_000) is None
