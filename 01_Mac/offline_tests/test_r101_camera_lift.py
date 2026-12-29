"""Reproduce the two blocked 2026-12-28 camera surveys, without a device."""
from unittest.mock import Mock

import numpy as np
import pytest

from r1_control import camera_lift as lift
from r1_control.usbc.departure import needs_departure
from r1_control.usbc.geometry_usb import profile


OPENING = .03270026421067121
# Last q_rad, cmd_rad and first frame qDeg from 195625_361862 / 195642_983348.
CASES = [
    ([-.016046524047851562, 1.0406544208526611, -.057084351778030396,
      .6784917116165161, .3555455207824707, -.6947681903839111, .14876115322113037],
     [-.0160524845123291, 1.0406603813171387, -.057084351778030396,
      .6784917116165161, .3555455207824707, -.6947562098503113, .14876115322113037],
     [-.9187740025841347, 59.625506679826906, -3.2712009886215734,
      38.874202951170076, 20.371856094550353, -39.80753819159835, 8.523386235069742]),
    ([-.1118004322052002, 1.3741273880004883, -.11851420998573303,
      .8104493618011475, .35300230979919434, -.3912317454814911, .19180846214294434],
     [-.11183047294616699, 1.3741453886032104, -.11852934956550598,
      .8104645013809204, .35301756858825684, -.39124372601509094, .19179654121398926],
     [-6.406303389394805, 78.7315257654466, -6.790364044509699,
      46.43532794027683, 20.22641677407718, -22.415927827625854, 10.989613665037085]),
]


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("exposure", [False, True])
def test_replay_survey_checks_entire_command_and_measured_path(index, exposure, monkeypatch):
    q, command, image = CASES[index]
    a = np.radians(image) if exposure else np.asarray(q)
    c = np.asarray(command)
    transfer = lift.transfer
    clear = Mock(wraps=transfer._clear)
    full_arm = Mock(wraps=transfer.startup_motion._check)
    monkeypatch.setattr(transfer, "_clear", clear)
    monkeypatch.setattr(transfer.startup_motion, "_check", full_arm)
    depart = index == 0
    route = lift.lift(a, c, OPENING, .28, departure=depart)
    assert route.protect and route.home_transfer
    assert route.departing == depart and bool(getattr(route, "wrist_exit", False)) == depart
    assert not needs_departure(np.degrees(route.goal))
    assert clear.call_count == 2 and full_arm.call_count == 4
    assert route.limits[0].max() <= (.10 if depart else .24)
    for j, start in enumerate((c, a)):
        call = clear.call_args_list[j]
        assert call.kwargs == dict(departure=depart, vertical=True)
        path = call.args[0]
        assert len(path) == len(route.samples)
        np.testing.assert_allclose(path[0], start, atol=1e-12)
        np.testing.assert_allclose(path[-1], route.goal, atol=1e-12)
        if depart:
            assert np.min(np.diff(path[:, 5])) >= 0.
        for k, offset in enumerate((np.zeros(7), lift.OBS)):
            checked = full_arm.call_args_list[2*j+k].args[0]
            np.testing.assert_allclose(checked, path+offset, atol=1e-12)
            fk = transfer.geometry_core().batch_fk(path, offset, transfer.tool_frame(profile()))
            tip = fk[:, :3]*1000. + [0., 0., 26.]
            assert np.min(np.diff(tip[:, 2])) >= -.018
            assert np.max(np.linalg.norm(tip[:, :2]-tip[0, :2], axis=1)) < (.5 if k else 6.)
            if k:
                assert abs(tip[-1, 2]-(125. if depart else 132.)) < .01
    assert lift.lift(route.goal, route.goal, OPENING, .28) is None


def test_close_wrist_without_explicit_permission_does_not_plan(monkeypatch):
    q, command, _ = CASES[0]
    plan = Mock(side_effect=AssertionError("forbidden planning"))
    monkeypatch.setattr(lift, "_wrist", plan)
    for permission in (False, None, "yes", 1):
        with pytest.raises(RuntimeError, match="许可"):
            lift.lift(q, command, OPENING, .28, departure=permission)
    plan.assert_not_called()


def test_physical_limit_and_observation_overrun_are_never_departures():
    for j, angle in ((0, lift.LOW[0]+1.), (5, lift.LOW[5]+1.),
                     (5, lift.LOW[5]-np.degrees(lift.OBS[5])-.01)):
        q = np.array(CASES[0][0])
        q[j] = np.radians(angle)
        with pytest.raises(RuntimeError):
            lift.lift(q, q, OPENING, .28, departure=True)


@pytest.mark.parametrize("cancel_at", [1, 6])
def test_cancellation_interrupts_before_or_during_planning(cancel_at):
    q, cmd, _ = CASES[0]
    count = iter(range(1, 100))
    with pytest.raises(InterruptedError):
        lift.lift(q, cmd, OPENING, .28, departure=True, cancelled=lambda: next(count)>=cancel_at)


def test_measured_path_collision_is_not_hidden_by_good_command(monkeypatch):
    q, cmd, _ = CASES[1]
    check = lift.transfer._clear
    def reject_measured(path, *args, **kwargs):
        if np.max(np.abs(path[0]-q)) < 1.e-10:
            raise ValueError("measured collision")
        return check(path, *args, **kwargs)
    monkeypatch.setattr(lift.transfer, "_clear", reject_measured)
    with pytest.raises(RuntimeError, match="measured collision"):
        lift.lift(q, cmd, OPENING, .28)


def test_ordinary_rise_replans_only_another_checked_height(monkeypatch):
    q, cmd, _ = CASES[1]
    plan = lift.plan
    def reject_first(*args, **kwargs):
        if args[2][2] == 132.:
            raise lift.Unreachable("blocked at 132")
        return plan(*args, **kwargs)
    monkeypatch.setattr(lift, "plan", reject_first)
    route = lift.lift(q, cmd, OPENING, .28)
    p = lift.transfer.geometry_core().batch_fk(
        route.samples[:, 0], lift.OBS, lift.transfer.tool_frame(profile()))
    assert abs(p[-1, 2]*1000.+26.-129.) < .01
