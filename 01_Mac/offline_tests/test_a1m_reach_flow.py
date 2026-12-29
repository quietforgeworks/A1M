"""Flow and candidate tests. Real geometry below, memory-only references and synthetic receipts."""

import json
from pathlib import Path
from threading import Lock, Event
from types import SimpleNamespace as NS
from unittest.mock import Mock
import numpy as np
import pytest
from r1_control.usbc import cartesian as cart, approach_pose, pull_resume
from r1_control.usbc.geometry_usb import profile, tip_pose
from r1_control.usbc.modules import workflow as flow, settings
from r1_control.usbc.tasks import Job
from test_a1m_branches import rehearsal, check_exit

Q = np.array([35.0, 65.0, 22.0, 37.0, 2.0, -2.0, 9.0])


def rig(monkeypatch):
    poses = []
    arm = NS(
        _lock=Lock(),
        _q_cmd=np.radians(Q),
        _stop_unconfirmed=False,
        config=NS(cartesian_backend="legacy"),
        mode=NS(value="idle"),
        cancel_cartesian_trajectory=Mock(),
    )
    events = []

    def submit(route):
        poses.append(route.goal.copy())
        arm._q_cmd = route.goal.copy()
        return True

    c = cart.Cartesian(
        NS(arm=arm, cartesian_trajectory=submit),
        NS(planner=None),
        Event(),
        profile(),
        1.0,
        lambda e, **k: events.append((e, k)),
    )
    c.departing = False
    target = np.array([300.0, 240.0])
    c.view_context = lambda spec: ((1, 1, 1, spec is not None), target.copy())
    c.read = lambda: dict(
        joints=[dict(q_rad=v, q_cmd_deg=np.degrees(v), stamp_ns=1) for v in arm._q_cmd],
        stream_cap=0.25,
    )

    def arrive(planner, read, goal, **kw):
        kw["report"].update(within=True, rotation_deg=0.0)
        return c.read()

    monkeypatch.setattr(cart, "arrived", arrive)
    p, r = tip_pose(Q, c.cfg)
    return c, p, r, target, poses, events


def test_skip_duplicate_choose_next_then_allow_relocated_target(monkeypatch):
    c, p, r, anchor, sent, events = rig(monkeypatch)
    c.go(p + [0, 0, 6], r, transit=True)
    assert len(sent) == 1
    with pytest.raises(cart.ViewsExhausted):
        c.go(p, r, transit=False)
    assert len(sent) == 1
    c.go(None, None, options=[(0, p, r, True), (0, p, r, True), (2, p + [0, 0, 11], r, True)])
    assert len(sent) == 2
    assert any(e == "view_candidates" and row["skipped"] == 2 for e, row in events)
    anchor[0] += 12
    c.go(p, r, transit=False)
    assert len(sent) == 3
    np.testing.assert_allclose(tip_pose(np.degrees(sent[-1]), c.cfg)[0], p, atol=0.04)


def test_failed_request_is_not_replanned_until_input_changes(monkeypatch):
    c, p, r, anchor, sent, _ = rig(monkeypatch)
    bad = Mock(side_effect=cart.Unreachable("no branch"))
    monkeypatch.setattr(cart, "plan", bad)
    x = p + [0, 0, 7]
    with pytest.raises(cart.Unreachable):
        c.go(None, None, options=[(0, x, r, True)] * 8)
    for _ in range(40):
        with pytest.raises(cart.ViewsExhausted):
            c.go(x, r, transit=True)
    assert bad.call_count == 1 and not sent
    with pytest.raises(cart.Unreachable):
        c.go(x, r, transit=False)
    c.io.arm._q_cmd[1] += 0.001
    with pytest.raises(cart.Unreachable):
        c.go(x, r, transit=True)
    assert bad.call_count == 3 and not sent


def test_preinsert_unchanged_failure_and_changed_orientation(monkeypatch):
    c, p, r, anchor, sent, _ = rig(monkeypatch)
    solver = Mock(side_effect=cart.Unreachable("invalid posture"))
    monkeypatch.setattr(approach_pose, "route_to_view", solver)
    spec = approach_pose.ViewGoal(p, np.array([0.0, 0.0, 1.0]), 0.2, 13.0, 5.5, "multiview")
    with pytest.raises(cart.Unreachable):
        c.go_view(spec)
    with pytest.raises(cart.ViewsExhausted):
        c.go_view(spec)
    from dataclasses import replace

    with pytest.raises(cart.Unreachable):
        c.go_view(replace(spec, angle=0.3))
    assert solver.call_count == 2 and not sent


def test_cancel_wins_before_ik(monkeypatch):
    c, p, r, anchor, sent, _ = rig(monkeypatch)
    c.cancel.set()
    with pytest.raises(cart.StopRequest):
        c.go(p + [0, 0, 7], r, transit=True)
    assert not sent


def test_cancel_in_candidates_does_not_turn_into_unreachable():
    cfg = profile()
    p, r = tip_pose(Q, cfg)
    with pytest.raises(cart.StopRequest):
        cart.plan(
            Q, Q, p + [0, 0, 7], r, cfg, 0.25, True, poll=Mock(side_effect=cart.StopRequest("stop"))
        )


def test_invalid_paths_stop_before_submit(monkeypatch):
    c, p, r, anchor, sent, _ = rig(monkeypatch)
    monkeypatch.setattr(cart, "verify_paper_trace", Mock(side_effect=RuntimeError("refused")))
    with pytest.raises(cart.Unreachable):
        c.go(p + [0, 0, 7], r, transit=True)
    assert not sent


@pytest.mark.parametrize(
    "name",
    [
        "engaged",
        "contact_sent",
        "finishing",
        "opened",
        "hold_for_contact",
        "recheck_before_rim",
        "recovering",
    ],
)
def test_no_search_filter_in_protected_phase(name):
    j = Job.__new__(Job)
    j.arm = NS(return_wrist=False, observation_only=True)
    for k in (
        "engaged",
        "contact_sent",
        "finishing",
        "opened",
        "hold_for_contact",
        "recheck_before_rim",
        "recovering",
    ):
        setattr(j, k, k == name)
    j.contact_start = j.baseline = None
    assert j.view_context(None) is None


def test_only_new_minimum_renews_budget():
    g = flow.ProgressWatch(0.0)
    g.alignment(10.0, 0.0, 0.0, 5.0)
    for i in range(85):
        g.alignment(10.0 + i % 2, 0.0, 0.0, 6.0 + i)
    assert g.since == 5.0
    g.alignment(9.0, 0.0, 0.0, 91.0)
    assert g.since == 91.0
    g.alignment(float("nan"), 0.0, 0.0, 98.0)
    assert g.since == 91.0


def test_dead_loop_ends_even_with_alternating_state_names():
    j = rehearsal()
    j.opened = False
    clock = NS(now=0.0)
    clock.monotonic = lambda: clock.now
    j.clock = clock
    j.arm.poll = lambda: None

    def cycle():
        clock.now += 1.0
        j.target = None if int(clock.now) % 2 else object()
        j.flow_watch.check(j)

    j.check_approach_time = cycle
    j.refine.return_value = False
    with pytest.raises(flow.FlowStalled):
        flow.run(j, settings.Workflow())
    assert clock.now == 92 and j.advance.call_count == 0
    check_exit(j)


def test_pull_dropout_relinquishes_control_after_timeout(monkeypatch):
    from r1_control.usbc import removal

    monkeypatch.setattr(removal, "loaded", lambda g: True)
    j = rehearsal()
    j.clock = NS(monotonic=lambda: 91.0)
    j.flow_watch = flow.ProgressWatch(0.0)
    j.arm.poll = lambda: None
    j.pose = lambda: (Q, np.zeros(3), np.eye(3))
    j.start = NS(tool=np.zeros(3))
    j.n = np.array([0.0, 0.0, 1.0])
    j.effort = NS(error=None)
    j.monitor = None
    j.arm.read = lambda: {"gripper": {}}
    with pytest.raises(flow.FlowStalled):
        pull_resume.reacquire(j, np.array([0.0, 0.0, 4.0]), True)


def test_new_ik_seeds_preserve_requested_endpoint():
    path = Path(__file__).resolve().parents[2] / "验证/离线优化/refusals.json"
    cases = json.loads(path.read_text())
    for i in (9, 11, 37, 44):
        case = cases[i]
        q, cmd, xyz, R = [np.array(case[k]) for k in ["q", "command", "xyz", "R"]]
        cfg = profile()
        route = cart.plan(q, cmd, xyz, R, cfg, 0.25, True)
        assert route.extra_ik
        tip, rot = tip_pose(np.degrees(route.goal), cfg)
        assert np.linalg.norm(tip - xyz) <= 0.04
        assert cart.Rotation.from_matrix(rot @ R.T).magnitude() <= 0.0003


def test_closed_alignment_loop_but_not_productive_corrections():
    h = cart.AlignmentHistory()
    cfg = profile()
    c = (("camera", 1), np.array([1.0, 2.0, 3.0]), 0.2)
    q2 = Q + np.array([2.0, 0, 0, 0, 0, 0, 0])
    s1 = h.sample(Q, q2, cfg, c)
    h.rows.append(s1)
    assert h.repeated(s1) == 1
    h.rows.append(h.sample(q2, Q, cfg, c))
    assert h.repeated(s1) == 2
    assert not h.repeated(h.sample(Q + 0.1, q2, cfg, c))
    assert not h.repeated(h.sample(Q, q2, cfg, (c[0], c[1] + 0.1, c[2])))
    assert not h.repeated(h.sample(Q, q2, cfg, (c[0], c[1], c[2] + 0.1)))
    assert not h.repeated(h.sample(Q, q2, cfg, (("camera", 2), c[1], c[2])))


def test_closed_loop_blocked_before_writer_and_after_new_measurement_allowed(monkeypatch):
    c, p, r, anchor, sent, events = rig(monkeypatch)
    c.view_context = None
    c.alignment_context = ((1, 1), p.copy(), 0.5)
    c.go(p + [0, 0, 6], r, transit=True)
    c.go(p, r, transit=True)
    # Replay the same measured start and the same intended goal.
    c.io.arm._q_cmd = np.radians(Q)
    with pytest.raises(cart.AlignmentRepeated) as exc:
        c.go(p + [0, 0, 6], r, transit=True)
    assert exc.value.dispatched is False and len(sent) == 2
    c.alignment_context = ((1, 1), p + [0, 2, 0], 0.5)
    c.go(p + [0, 0, 6], r, transit=True)
    assert len(sent) == 3 and any(e == "alignment_repeat" for e, _ in events)


def test_camera_dropout_timeout_with_freshness_checks(monkeypatch):
    from r1_control.usbc import tasks

    j = Job.__new__(Job)
    j.tr = NS(next_after=Mock(return_value=None))
    j.d = NS(cam=object())
    j.arm = NS(poll=Mock(), read=Mock())
    j.occupied = True
    j.opened = j.engaged = j.finishing = j.contact_sent = False
    j.target = None
    j.status = Mock()
    j.log = Mock()
    j.flow_watch = flow.ProgressWatch(0)
    seconds = iter(range(150))
    clock = NS(monotonic=lambda: next(seconds), monotonic_ns=lambda: 1_000_000_000)
    monkeypatch.setattr(tasks, "time", clock)
    with pytest.raises(flow.FlowStalled):
        j.fresh()
    assert j.arm.poll.called and j.tr.next_after.call_count <= 90
