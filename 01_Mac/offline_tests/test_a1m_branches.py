"""Exercise dispatch priority, cancellation, same-leg updates and release guards without hardware."""

import itertools
import time
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock
import cv2 as cv
import pytest
import numpy as np
from r1_control import desktop_bridge as bridge
from r1_control.legacy_cart_motion import _LegTarget
from r1_control.usbc.modules import settings, workflow as flow
from r1_control.usbc.tasks import Insert
from r1_control.usbc.contracts import Replan
from r1_control.usbc.insertion_guard import Blocked, EntryRecheck


@pytest.mark.parametrize(
    "finish,engaged,occupied,has_target", list(itertools.product([False, True], repeat=4))
)
def test_complete_priority_table(finish, engaged, occupied, has_target):
    job = NS(
        finishing=finish,
        engaged=engaged,
        occupied=occupied,
        target=object() if has_target else None,
    )
    assert flow.stage(job).name == (
        "FINISH"
        if finish
        else "EXTRACT"
        if occupied and engaged
        else "REFINE"
        if has_target
        else "LOCATE"
    )


@pytest.mark.parametrize("name", sorted(bridge.RETIRED_ACTIONS))
@pytest.mark.parametrize("busy", [False, True])
def test_retired_command_does_not_change_grip_or_gate(monkeypatch, name, busy):
    host = bridge.Desktop()
    saved = host.next_action = "usbInsert"
    host.cancel.set()
    host.active_action = "usbInsert" if busy else ""
    if busy:
        host.gate.acquire()
    packets = []
    monkeypatch.setattr(bridge, "emit", lambda **data: packets.append(data))
    discard = Mock()
    monkeypatch.setattr(bridge, "discard_grip", discard)
    host.execute = Mock()
    try:
        host.submit({"action": name})
        assert host.gate.locked() is busy and host.next_action == saved and host.cancel.is_set()
        assert host.active_action == ("usbInsert" if busy else "")
        assert not host.pending_ai
        assert not discard.called and not host.execute.called
        assert len([p for p in packets if p.get("done")]) == int(not busy)
    finally:
        if host.gate.locked():
            host.gate.release()
        host.usb.close()


def test_current_leg_trim_is_live_without_leaking_to_next_leg():
    first = _LegTarget(np.zeros(7))
    later = first.current
    second = _LegTarget(np.ones(7))
    first.value = np.full(7, 2.0)
    np.testing.assert_array_equal(later(), np.full(7, 2.0))
    np.testing.assert_array_equal(second.current(), np.ones(7))


class EndCycle(Exception):
    pass


def rehearsal():
    # Run the production dispatcher. Abort at the second poll of the loop.
    calls = []

    def poll():
        calls.append(True)
        if len(calls) > 2:
            raise EndCycle

    return NS(
        clock=time,
        tr=NS(prediction=object(), section_preview=1, symmetry_preview=2, world_sample=3),
        arm=NS(poll=poll),
        io=NS(lease=nullcontext),
        watch=Mock(),
        occupied=True,
        status=Mock(),
        force_percent=100,
        force_scale=1,
        d=NS(arm=NS(set_gripper_force=lambda f: dict(gripper={})), cancel=NS(wait=Mock())),
        log=Mock(),
        single_stroke=False,
        prepare=Mock(),
        check_approach_time=Mock(),
        finishing=False,
        engaged=False,
        target=None,
        locate=Mock(),
        refine=Mock(return_value=True),
        finish=Mock(return_value=True),
        advance=Mock(return_value=True),
        motion=Mock(),
        motion_frames=[],
        cfg={},
        fails=0,
        opened=False,
        wait_near_rim=Mock(return_value=True),
        contact_sent=False,
        hold_for_contact=False,
        after_stroke_ns=None,
    )


def check_exit(job):
    assert not job.tr.occupied and job.tr.prediction is None
    assert job.tr.section_preview is job.tr.symmetry_preview is job.tr.world_sample is None


@pytest.mark.parametrize("error", [flow.Changed, flow.GripChanged, EntryRecheck, Blocked, Replan])
def test_specific_exception_precedes_general_recovery(monkeypatch, error):
    j = rehearsal()
    j.single_stroke = True
    j.locate.side_effect = error("sentinel")
    retry = Mock()
    monkeypatch.setattr(flow, "retry_after_contact", retry)
    monkeypatch.setattr(flow.free_entry, "observe_interrupted_approach", lambda *a: False)
    expected = flow.TerminalReview if error in (Replan, flow.GripChanged) else EndCycle
    with pytest.raises(expected):
        flow.run(j, settings.Workflow(stop_on_replan=True))
    assert j.motion.interrupted.call_count == int(error is EntryRecheck)
    assert retry.call_count == int(error is Blocked)
    assert j.wait_near_rim.call_count == int(error is flow.Changed)
    assert not j.advance.called
    check_exit(j)


@pytest.mark.parametrize(
    "occupied,engaged,finishing,located,expected",
    [
        (True, True, True, True, ["finish"]),
        (True, True, False, False, ["advance"]),
        (True, False, False, False, ["locate"]),
        (True, False, False, True, ["refine", "advance"]),
    ],
)
def test_only_the_selected_handler_runs(occupied, engaged, finishing, located, expected):
    j = rehearsal()
    j.occupied = occupied
    j.engaged = engaged
    j.finishing = finishing
    j.target = 1 if located else None
    history = []
    for key in ("finish", "advance", "locate", "refine"):
        getattr(j, key).side_effect = lambda *a, key=key: history.append(key) or True
    if expected == ["locate"]:
        with pytest.raises(EndCycle):
            flow.run(j, settings.Workflow())
    else:
        flow.run(j, settings.Workflow())
    assert history == expected
    check_exit(j)


@pytest.mark.parametrize("error", [Blocked, Replan])
def test_no_approach_after_release_fault(error):
    j = rehearsal()
    j.finishing = True
    j.finish.side_effect = error("interrupted")
    with pytest.raises(RuntimeError):
        flow.run(j, settings.Workflow())
    j.advance.assert_not_called()
    j.locate.assert_not_called()
    check_exit(j)


def test_unacknowledged_release_is_never_reissued():
    j = Insert.__new__(Insert)
    j.opened = False
    j.release_started = True
    j.arm = NS(poll=Mock())
    j.jaw = Mock()
    with pytest.raises(RuntimeError, match="开度未确认"):
        j.finish()
    j.jaw.assert_not_called()


def test_replan_pause_does_not_resubmit_when_cancelled(monkeypatch):
    j = rehearsal()
    j.locate.side_effect = Replan("waiting")
    monkeypatch.setattr(flow.continuation, "recover_lift_planning", lambda *a: False)
    with pytest.raises(EndCycle):
        flow.run(j, settings.Workflow(replan_wait_ms=220))
    j.d.cancel.wait.assert_called_once_with(0.22)
    j.locate.assert_called_once()
    check_exit(j)


@pytest.mark.parametrize("timed", [False, True])
def test_wrist_timestamp_full_size_and_reject_obsolete_size(timed):
    for w, h in [(1920, 1080), (640, 360)]:
        _, im = cv.imencode(".jpg", np.zeros((h, w, 3), np.uint8))
        source = NS()
        cam = bridge.hw.Cameras(NS(http=source))
        now = bridge.hw.stamp()

        def acquire(cam=cam, now=now, im=im):
            cam.shutdown.set()
            return im.tobytes(), now if timed else None

        source.request_wrist_frame = acquire
        cam._wrist()
        if w == 640:
            assert cam.wrist is None
        else:
            assert cam.wrist.image.shape == (1080, 1920, 3)
            assert cam.wrist.ns == now if timed else cam.wrist.ns >= now
            assert cam.wrist.ns <= cam.wrist.received_ns


def test_parameter_check_cannot_enter_a_motion_sweep(monkeypatch):
    host = bridge.Desktop()
    packets = []
    monkeypatch.setattr(bridge, "emit", lambda **r: packets.append(r))
    run = Mock()
    monkeypatch.setattr("r1_control.cartesian_sweep.Sweep.run", run)
    try:
        assert host.micro_calibration(apply=True)
        assert any(p.get("microCalibration", {}).get("applied") for p in packets)
        assert not run.called and host.arm is None
    finally:
        host.usb.close()


@pytest.mark.parametrize(
    "prior_count,opened,expected",
    [(1, True, EndCycle), (2, True, RuntimeError), (0, False, RuntimeError)],
)
def test_lift_replan_never_reenters_servo(monkeypatch, prior_count, opened, expected):
    job = rehearsal()
    job.finishing = True
    job.opened = opened
    job.fails = prior_count
    job.finish.side_effect = Replan("lift")
    monkeypatch.setattr(flow.continuation, "recover_lift_planning", lambda *a: False)
    with pytest.raises(expected):
        flow.run(job, settings.Workflow())
    assert job.fails == prior_count + 1
    for handler in (job.advance, job.refine, job.locate):
        handler.assert_not_called()
    check_exit(job)


@pytest.mark.parametrize("contact,near", list(itertools.product([False, True], repeat=2)))
def test_third_replan_keeps_contact_state_or_reobserves(monkeypatch, contact, near):
    from threading import Lock
    from r1_control.usbc import departure

    job = rehearsal()
    job.occupied = False
    job.contact_sent = contact
    job.fails = 2
    job.target = object()
    job.near = near
    job.edge_mode = False
    job.fit = Mock()
    job.d.arm._lock = Lock()
    job.arm.op = NS(feedback=lambda **kw: (None, None))
    job.arm.read = Mock(return_value={})
    job.check_held = Mock()
    job.refine.side_effect = Replan("stalled")
    monkeypatch.setattr(departure, "wrist_window", lambda *a: None)
    monkeypatch.setattr(flow.continuation, "recover_lift_planning", lambda *a: False)
    monkeypatch.setattr(flow.continuation, "pause_for_view", lambda *a: False)
    with pytest.raises(RuntimeError if contact else EndCycle):
        flow.run(job, settings.Workflow())
    job.advance.assert_not_called()
    if contact:
        assert job.target is not None and not job.motion.reset.called
    else:
        assert job.fails == 0 and (job.target is not None) == near
        job.motion.reset.assert_called_once()
    check_exit(job)


@pytest.mark.parametrize("age", [0.29999, 0.30])
def test_overlay_and_caption_use_one_freshness_decision(monkeypatch, age):
    from r1_control.usbc import tracking

    scene = NS(image=np.zeros((480, 640, 3), np.uint8), seq=1)
    reads = []

    class CameraFrame:
        seq = scene.seq
        image = scene.image

        @property
        def age(self):
            reads.append(True)
            return age if len(reads) == 1 else 0.31

    draw = Mock()
    monkeypatch.setattr(tracking, "draw_forecast", draw)
    tracker = tracking.Tracker(parallel=False)
    try:
        snap = tracking.Snapshot(
            object(),
            CameraFrame(),
            None,
            None,
            None,
            None,
            forecast=NS(observed=True, velocity=(0.0, 0.0)),
        )
        info = tracker.preview(snap, include_model=False)
        assert draw.called == ("实测" in info["sceneNote"]) == (age < 0.30)
        assert len(reads) == 1
    finally:
        tracker.close()
