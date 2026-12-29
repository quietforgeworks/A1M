from pathlib import Path
import runpy
import time
from types import SimpleNamespace as S

import numpy as np
import pytest

from r1_control.auto_pick_native import legacy
from r1_control.bus import MockBus
from r1_control.config import load_config
from r1_control.controller import ArmController, ControlMode
from r1_control.protection import BATTERY_CLOSE_OPENING, BATTERY_HOLD_FORCE
from r1_control import pick_handoff

legacy()
import motion
import workflow


def state(tick, opening, goal=BATTERY_CLOSE_OPENING, tau=-.25):
    return dict(joints=[dict(q_rad=0., q_cmd_deg=0., dq_rad_s=0., stamp_ns=tick)]*7,
                gripper=dict(stamp_ns=tick, opening=opening, goal_opening=goal, active=True,
                             mode=1, force_scale=BATTERY_HOLD_FORCE, effective_force_scale=BATTERY_HOLD_FORCE,
                             tau_nm=tau, fault=None, error_code=0, grasping=tau<-.16, torque_limited=False))


@pytest.mark.parametrize("obstruction", [False, True])
def test_battery_close_is_one_goal_and_requires_contact(monkeypatch, obstruction):
    tick = [0]
    goals = []
    notes = []
    monkeypatch.setattr(motion, "clock", lambda: .05*tick[0])

    def read(**kwargs):
        if not goals:
            return state(tick[0], .80, .80, 0.)
        width = .29 if obstruction else max(.158, .80-.035*tick[0])
        return state(tick[0], width, tau=-.41 if obstruction else -.25 if width<.17 else 0.)

    def wait(_):
        tick[0] += 1

    m = S(kind="battery", pick_handoff=True, pick_still_window=None, stable=lambda *a, **k: read(),
          gate=lambda *a: None, poll=lambda: None, state=read, stop=S(wait=wait),
          ctrl=S(grip=lambda *_: pytest.fail("legacy jaw goals"),
                 grip_continuous_battery=lambda goal, force: goals.append((goal,force))),
          log=S(note=lambda event, **kw: notes.append(event), snap=lambda *a: None))
    if obstruction:
        with pytest.raises(RuntimeError, match="连续三次"):
            motion.Motion.jaw(m, BATTERY_CLOSE_OPENING, BATTERY_HOLD_FORCE, purpose="close")
        assert "battery_continuous_close_verified" not in notes
    else:
        end = motion.Motion.jaw(m, BATTERY_CLOSE_OPENING, BATTERY_HOLD_FORCE, purpose="close")
        workflow.load_evidence("battery", end["gripper"], first=True)
        assert "battery_continuous_close_verified" in notes
    assert goals == [(BATTERY_CLOSE_OPENING, BATTERY_HOLD_FORCE)]


def test_native_close_keeps_one_goal_with_travel_and_contact_force():
    cfg = load_config("config/profile.yaml").get_arm("arm3")
    start = np.radians([35., 65., 22., 37., 2., -2., 9.])
    arm = ArmController(cfg, mock=True)
    begin = cfg.gripper.closed_rad
    span = cfg.gripper.open_rad-begin
    bus = MockBus(cfg, initial_q=start, initial_gripper_q=begin+.8*span)
    bus.open()
    arm._bus = bus
    arm._mode = ControlMode.CARTESIAN
    arm._q_cmd = start.copy()
    target = arm.kin.fk(start)
    arm.set_cartesian_target(target.position,target.rpy)
    try:
        arm._step_once(.01,time.monotonic())
        arm.set_gripper_force(BATTERY_HOLD_FORCE)
        arm.set_gripper_opening(BATTERY_CLOSE_OPENING,battery_close=True)
        for opening, expected in ((.50,.25),(.158,BATTERY_HOLD_FORCE)):
            with bus._lock:
                bus._grip_q = begin+opening*span
            arm._step_once(.01,time.monotonic())
            grip = arm.state_dict()["gripper"]
            assert grip["goal_opening"] == BATTERY_CLOSE_OPENING
            assert grip["effective_force_scale"] == expected
        arm.cancel_battery_close()
        assert arm._gripper_q_goal == arm._gripper_q_cmd
        assert arm.state_dict()["gripper"]["active"]
    finally:
        bus.close()


def test_wrist_handoff_requires_three_exposures_bracketed_by_the_same_pose(monkeypatch):
    def sampled(s):
        return s["time"], np.radians([s.get("shift",0.)]*7), np.zeros(7), np.full(7,s["time"]), 0.

    monkeypatch.setattr(pick_handoff, "sample", sampled)
    lookahead = pick_handoff.WristLookahead("near", lambda img: {"stage":"aligned_open"}, .055)
    try:
        for i in range(4):
            timestamp = (i+1)*50_000_000
            current = {**state(i+1,.8), "time": timestamp}
            frame = (S(seq=i,ns=timestamp-40_000_000,received_ns=timestamp-10_000_000,age=.1,image=None)
                     if i else None)
            lookahead.offer(frame,current)
            if lookahead.pending:
                lookahead.pending[0].result(timeout=1.)

        assert len(lookahead.evidence(current,lambda a,w,d:d)) == 3
        assert lookahead.evidence(dict(current,shift=1.),lambda a,w,d:d) == []
        lookahead.reset()
        assert lookahead.evidence(current,lambda a,w,d:d) == []
    finally:
        lookahead.close()


def test_continuous_lift_collects_feedback_and_reuses_frames_during_the_rise():
    closed = state(1,.158)
    current = [closed]
    notes = []
    m = S(log=S(note=lambda *a, **k: notes.append(a)), prefetch_transfer=lambda _: None,
          cam=S(pair_now=lambda: S(seq=current[0]["q"],ns=time.monotonic_ns(),age=.01,image=None)),
          at_frame=lambda _,s:s)
    flow = workflow.JobFlow(m,lambda *_:None)
    flow.battery_source_observation = lambda state,frame: False
    task = S(pose=lambda q:(np.array([0.,0.,float(q[0])]),None),lift=lambda u: u)

    def move(label,path,title,*,loaded):
        assert loaded and label=="lift"
        for i,z in enumerate((20.,60.,100.,110.,127.,140.),2):
            current[0] = sample = state(i,.158)
            sample["q"] = z
            sample["joints"] = [dict(q_rad=np.radians(z))]*7
            m.pick_rise_watch(sample)
        return current[0]

    flow.move = move
    flow.confirm_load = lambda:pytest.fail("fresh ascent evidence was available")
    initial, final, rows = flow._lift_pick_continuously(task,closed)
    assert initial==0. and final["q"]==140. and len(rows)==3
    assert flow.position=="raised" and m.pick_rise_watch is None
    assert ("continuous_lift_verified",) in notes


def test_full_lift_curve_passes_recorded_battery_geometry():
    from r1_control.cartesian_pacing import CheckedPath
    from r1_control.kinematics import ArmKinematics
    from r1_control.legacy_cart_motion import CartesianMotion

    root=Path(__file__).resolve().parents[2]
    fixture=runpy.run_path(str(root/"性能核验/R6_Mac计时.py"))["fixture"]
    task=fixture()
    cfg=load_config("config/profile.yaml").get_arm("arm3")
    mover=CartesianMotion.__new__(CartesianMotion)
    mover.kin=ArmKinematics.from_config(cfg)
    mover.arm=S(config=cfg,mock=False)
    mover.feed=2.
    mover.poll=lambda:None
    path=CheckedPath(mover.kin,task.lift)
    origin=path.q[0]
    quality=motion.Progress("battery","lift",np.zeros((2,7)))
    route,_=mover._continuous_plan("lift","lift",path,path.q,task,task,.158,None,
                                  origin,origin,1.5,quality.thresholds)
    np.testing.assert_allclose(np.degrees(route.goal),path.q[-1],atol=1e-9)
    assert task.pose(path.q[-1])[0][2]-task.pose(origin)[0][2]>108.


def test_paper_close_receipt_waits_for_contact_on_returned_frame(monkeypatch):
    tick=[0]
    goals=[]
    snapshots=[]
    monkeypatch.setattr(motion,"clock",lambda:.05*tick[0])

    def read(**_):
        if not goals:
            return state(tick[0],.80,.80,0.)
        opening=max(.1576,.80-.22*tick[0])
        tau=-.25 if tick[0] in (5,6,7,10,11,12) else -.1465
        return state(tick[0],opening,tau=tau)

    m=S(kind="battery",paper_cycle=True,stable=lambda *a,**k:read(),
        gate=lambda *a:None,poll=lambda:None,state=read,
        stop=S(wait=lambda _:tick.__setitem__(0,tick[0]+1)),
        ctrl=S(grip=lambda *_:pytest.fail("fallback jaw command"),
               grip_continuous_paper_battery=lambda goal,force:goals.append((goal,force))),
        log=S(note=lambda *a,**k:None,snap=lambda _,s:snapshots.append(s)),
        remember_paper_checkpoint=lambda _:None)
    end=motion.Motion.jaw(m,BATTERY_CLOSE_OPENING,BATTERY_HOLD_FORCE,purpose="close")
    assert end["gripper"]["stamp_ns"]==11
    workflow.load_evidence("battery",end["gripper"],first=True)
    assert goals==[(BATTERY_CLOSE_OPENING,BATTERY_HOLD_FORCE)]
    assert snapshots==[end]


def test_paper_prepare_does_not_accept_limit_flag_at_open_goal(monkeypatch):
    tick=[0]
    goals=[]
    monkeypatch.setattr(motion,"clock",lambda:.05*tick[0])

    def read(**_):
        result=state(tick[0],.6625 if goals else .20,.68 if goals else .20,tau=.1172)
        g=result["gripper"]
        g["force_scale"]=.25
        g["torque_limited"]=bool(goals and tick[0]<=6)
        return result

    m=S(kind="battery",paper_cycle=True,stable=lambda *a,**k:read(),
        gate=lambda *a:None,poll=lambda:None,state=read,
        stop=S(wait=lambda _:tick.__setitem__(0,tick[0]+1)),
        ctrl=S(grip=lambda *_:pytest.fail("fallback jaw command"),
               grip_paper_open=lambda goal,force:goals.append((goal,force))),
        log=S(note=lambda *a,**k:None,snap=lambda *a:None),
        remember_paper_checkpoint=lambda _:None)
    end=motion.Motion.jaw(m,.68,.25,purpose="prepare")
    assert end["gripper"]["stamp_ns"]==9
    workflow.empty_evidence(end["gripper"],.68)
    assert goals==[(.68,.25)]
