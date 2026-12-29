import math
import json
from pathlib import Path
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from r1_control.bus import MockBus
from r1_control.cartesian_trajectory import CartesianTrajectory
from r1_control.config import load_config
from r1_control.controller import ArmController, ControlMode, pace_cartesian_axes


def test_path_clock_stays_on_curve_and_preserves_endpoint():
    fractions = np.linspace(0., 1., 111)
    points = np.zeros((len(fractions), 7))
    points[:, 0] = 12. * fractions
    points[:, 1] = 10. * np.sin(np.pi * fractions)
    route = CartesianTrajectory.build(points, points[0], points[0], .4, np.full(7, 1.))
    previous = route.start
    blocked = 0
    for i in range(1500):
        # Simulate a lead on J2 for part of the move.
        measured = previous.copy()
        if 45 <= i < 60:
            measured[1] -= math.radians(10.)
        now, axis, _ = route.advance(previous, measured, .01, .004, pace_cartesian_axes)
        blocked += axis == 1
        np.testing.assert_allclose(now, route.position(route.elapsed), atol=1e-12)
        assert np.max(np.abs(now - previous)) <= .004 + 1e-12
        previous = now
        if route.elapsed == route.duration:
            break
    assert blocked > 0
    np.testing.assert_allclose(previous, np.radians(points[-1]), atol=1e-12)


def test_prefetch_prefix_matches_live_route_and_keeps_exact_start():
    points = np.linspace(np.zeros(7), np.ones(7), 111)
    route = CartesianTrajectory.build(points, np.full(7, .5), np.full(7, .3), .4, np.ones(7))
    commanded, measured = route.validation_paths(prefix_only=True)
    np.testing.assert_allclose(commanded[0], .5)
    np.testing.assert_allclose(measured[0], .3)
    np.testing.assert_allclose(commanded[-1], .25)
    np.testing.assert_allclose(measured[-1], .25)


def test_mock_cartesian_executor_completes_and_jog_cancels_the_path():
    cfg = load_config("config/profile.yaml").get_arm("arm3")
    start_deg = np.array([35., 65., 22., 37., 2., -2., 9.])
    start = np.radians(start_deg)
    arm = ArmController(cfg, mock=True)
    bus = MockBus(cfg, initial_q=start)
    bus.open()
    arm._bus = bus
    arm._mode = ControlMode.CARTESIAN
    arm._q_cmd = start.copy()
    pose = arm.kin.fk(start)
    arm.set_cartesian_target(pose.position, pose.rpy)
    arm._step_once(.01, time.monotonic())
    goal = start_deg + [.5, .25, 0., .1, .2, .2, .1]

    def route_from(command, measured):
        return CartesianTrajectory.build(np.linspace(command, goal, 111), command, measured, .25, np.ones(7))

    try:
        route = route_from(start_deg, start_deg)
        assert arm.start_cartesian_trajectory(route)
        for _ in range(100):
            arm._step_once(.01, time.monotonic())
            if arm._cartesian_trajectory is None:
                break
        assert arm.mode == ControlMode.CARTESIAN
        assert arm._cartesian_trajectory is None
        np.testing.assert_allclose(arm._q_cmd, np.radians(goal), atol=1e-12)

        measured = np.degrees([joint.q for joint in arm._snapshot.arm])
        new_route = route_from(goal, measured)
        assert arm.start_cartesian_trajectory(new_route)
        arm.jog_cartesian_delta((0., 0., .001))
        assert arm._cartesian_trajectory is None
    finally:
        bus.close()


def test_blocked_battery_transfer_has_a_checked_detour():
    from geometry import SEED, _battery_candidate, yawbox
    from wrist import grip
    from r1_control.cartesian_pacing import CannotRoute, CheckedPath
    from r1_control.kinematics import ArmKinematics
    from r1_control.legacy_cart_motion import CartesianMotion

    root = Path(__file__).resolve().parents[2]
    row = json.loads((root / "电池摆放核验/R5.41实测参考.json").read_text())[0]
    battery = dict(row["battery"], center=np.array(row["battery"]["center"]))
    box = dict(row["box"], center=np.array(row["box"]["center"]))
    scene = SimpleNamespace(box=box, roll=None)
    angles = row["angle"]
    task = _battery_candidate(scene, battery, box, row["park"], np.asarray(row["observed_cap"]),
                              SEED, angles["yaw"], angles["tilt"], angles["exit_yaw"])
    obstacle = grip(task.carry(.4))
    barrier = yawbox(obstacle[:2], 8., 8., 0., 0., obstacle[2] + 2.)
    task = replace(task, env=dict(task.env, other=barrier))
    motion = CartesianMotion.__new__(CartesianMotion)
    cfg = load_config("config/profile.yaml").get_arm("arm3")
    motion.kin = ArmKinematics.from_config(cfg)
    motion.feed = 2.
    motion.arm = SimpleNamespace(config=cfg, mock=False)
    motion.log = SimpleNamespace(note=lambda *args, **kwargs: None)
    motion.poll = lambda: None
    checked = CheckedPath(motion.kin, task.carry)
    start = checked.q[0]

    def build(points):
        return motion._continuous_plan("transfer", "transfer", checked, points, task, task,
                                       task.opened, None, start, start, .36, np.ones(7))

    with pytest.raises(CannotRoute, match="另一目标"):
        build(checked.q)
    route, _ = motion._detour_plan(checked, build)
    np.testing.assert_allclose(np.degrees(route.goal), checked.q[-1], atol=1e-9)


def test_paper_descent_trim_preserves_running_prefix_and_reaches_updated_goal():
    cfg = load_config("config/profile.yaml").get_arm("arm3")
    start_deg = np.array([35., 65., 22., 37., 2., -2., 9.])
    start = np.radians(start_deg)
    arm = ArmController(cfg, mock=True)
    bus = MockBus(cfg, initial_q=start)
    bus.open()
    arm._bus = bus
    arm._mode = ControlMode.CARTESIAN
    arm._q_cmd = start.copy()
    pose = arm.kin.fk(start)
    arm.set_cartesian_target(pose.position, pose.rpy)
    arm._step_once(.01, time.monotonic())
    points = np.linspace(start_deg, start_deg+[8., 0., 0., 0., 0., 0., 0.], 111)
    route = CartesianTrajectory.build(points, start_deg, start_deg, .21, np.ones(7),
                                      jerk_continuous=True)
    try:
        assert arm.start_cartesian_trajectory(route)
        for _ in range(10):
            arm._step_once(.01, time.monotonic())
        previous = arm._q_cmd.copy()
        begin = route.elapsed+.15
        prefix = route.position(begin)
        delta = np.radians([0., 0., .35, 0., 0., 0., 0.])
        goal = route.goal+delta
        target = arm.kin.fk(goal)
        assert not arm.trim_paper_descent(route, (0., begin, delta), goal, target)
        assert arm.trim_paper_descent(route, (begin, .85*route.duration, delta), goal, target)
        np.testing.assert_array_equal(arm._q_cmd, previous)
        np.testing.assert_array_equal(route.position(begin), prefix)
        for i in range(2,6):
            goal=goal+delta
            target=arm.kin.fk(goal)
            assert arm.trim_paper_descent(route, (begin+.02*i, .85*route.duration, delta), goal, target)
        assert not arm.trim_paper_descent(route, (begin+.12, .85*route.duration, delta), goal+delta, target)
        for _ in range(600):
            arm._step_once(.01, time.monotonic())
            assert np.max(np.abs(arm._q_cmd-previous)) <= cfg.max_joint_speed_rad_s*.01+1e-10
            previous = arm._q_cmd.copy()
            if arm._cartesian_trajectory is None:
                break
        assert arm._cartesian_trajectory is None
        np.testing.assert_allclose(arm._q_cmd, goal, atol=1e-12)
        np.testing.assert_allclose(arm._cart_pos, target.position)
    finally:
        bus.close()


def test_paper_descent_accepts_early_vision_on_a_one_second_route():
    from r1_control.legacy_cart_motion import CartesianMotion

    points=np.linspace(np.zeros(7), np.full(7,5.),111)
    route=CartesianTrajectory.build(points,points[0],points[0],.4,np.ones(7))
    route.duration=1.
    route.elapsed=.36
    validated=[]
    committed=[]

    def commit(active,trim,goal,target):
        active.landing_trims+=(trim,)
        committed.append(goal)
        return True

    motion=SimpleNamespace(
        paper_descent_trim_budget=30., paper_descent_trim_xy=None,
        paper_descent_trim_status={},
        _validate_trajectory=lambda trace,validate: validated.append(trace),
        kin=SimpleNamespace(fk=lambda goal: goal),
        arm=SimpleNamespace(trim_paper_descent=commit),
        log=SimpleNamespace(note=lambda *args,**kwargs:None),
    )
    offset=np.array([8.,0.])
    request=lambda state,goal,budget:(goal+[1.,0.,0.,0.,0.,0.,0.],offset)
    assert CartesianMotion._trim_paper_descent(motion,route,{},request,None)
    assert len(validated)==len(committed)==1
    np.testing.assert_allclose(validated[0][-1],np.degrees(committed[0]))
    assert motion.paper_descent_trim_budget==22.
