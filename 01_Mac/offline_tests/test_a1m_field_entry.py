"""A1M field adapter tests. No serial, motor hardware, camera or real lock."""

from contextlib import nullcontext
import json
from types import SimpleNamespace as NS
from threading import Event
from unittest.mock import Mock
import pytest
import numpy as np
from r1_control import desktop_bridge as db, field
from r1_control.usbc import torque
from r1_control.usbc.preferences import RunOptions
from dataclasses import asdict


def pair():
    scene = NS(age=0.03, generation=3, image=NS(shape=(480, 640, 3)), ns=2345)
    wrist = NS(age=0.01, wrist_pts=True, image=NS(shape=(1080, 1920, 3)), ns=2400)
    cam = NS(epoch=3)
    return NS(
        cam=cam,
        rig=NS(legacy=True),
        usb=NS(calibrating=False, latest=NS(cam=cam, scene=scene, wrist=wrist)),
        cancel=Event(),
        stop=Event(),
    )


def state():
    return dict(
        connected=True,
        mock=False,
        mode="cartesian",
        motion_active=False,
        joints=[dict(mode=1, stamp_ns=10**9, error_code=0) for _ in range(7)],
        gripper=dict(detected=True, stamp_ns=10**9, speed_percent=100),
    )


def test_field_good_and_stale():
    assert not field.feedback_check(state(), 10**9)
    assert field.feedback_check(state(), 10**9 + 120_000_001)
    assert field.feedback_check(state(), 10**9 - 1)
    assert not field.camera_check(pair())


@pytest.mark.parametrize(
    "key,value",
    [
        ("connected", False),
        ("mock", True),
        ("mode", "idle"),
        ("stream_blocked", True),
        ("motion_active", True),
        ("fault", "bad"),
        ("stop_unconfirmed", True),
        ("stale_channels", [1]),
        ("joints", []),
        ("gripper", None),
    ],
)
def test_field_interlocks(key, value):
    s = state()
    s[key] = value
    assert field.feedback_check(s, 10**9)


@pytest.mark.parametrize(
    "which", ["age", "generation", "owner", "stamp", "format", "calibrating", "geometry"]
)
def test_camera_rejections(which):
    host = pair()
    shot = host.usb.latest
    if which == "age":
        shot.wrist.age = 0.38
    if which == "generation":
        shot.scene.generation += 1
    if which == "owner":
        shot.cam = object()
    if which == "stamp":
        shot.wrist.wrist_pts = False
    if which == "format":
        shot.wrist.image.shape = (360, 640, 3)
    if which == "calibrating":
        host.usb.calibrating = True
    if which == "geometry":
        host.rig.legacy = False
    assert field.camera_check(host)


def test_only_new_bracketed_exposure(monkeypatch):
    host = pair()
    trace = NS(error=None, pose_at=Mock(return_value=np.arange(7)))
    host.usb.latest.wrist.ns = 2010
    clock = iter([2000, 2030, 2040])
    monkeypatch.setattr(field, "time", NS(monotonic_ns=lambda: next(clock)))
    row = field.paired_start(host, trace)
    assert row["wrist_ns"] == 2010 and row["joint_degrees"] == list(range(7))


def test_missing_pair_stops_before_job():
    host = pair()
    trace = NS(error=None, pose_at=Mock(return_value=None))
    with pytest.raises(RuntimeError, match="未取得"):
        field.paired_start(host, trace, timeout=0.012)
    host.cancel.set()
    with pytest.raises(InterruptedError):
        field.paired_start(host, trace)
    host.cancel.clear()
    trace.error = "offline"
    with pytest.raises(RuntimeError, match="力矩"):
        field.paired_start(host, trace)


def test_no_device_when_sim_only(monkeypatch):
    monkeypatch.setenv("R1_SIM_ONLY", "1")
    host = db.Desktop()
    host.owner = Mock()
    host.start_cameras = Mock()
    try:
        with pytest.raises(ValueError):
            host.connect(True)
        with pytest.raises(RuntimeError):
            host.connect(False)
        assert not host.owner.acquire.called and not host.start_cameras.called
        assert not field.is_native_available()
    finally:
        host.usb.close()


def test_no_port_never_connect_or_switch_device(monkeypatch):
    host = db.Desktop()
    host.owner = Mock()
    host.start_cameras = Mock()
    monkeypatch.setattr(db, "os", NS(getenv=lambda name: None))
    monkeypatch.setattr(db.auto, "is_native_available", lambda: True)
    monkeypatch.setattr(field, "port_present", lambda path: False)
    try:
        with pytest.raises(RuntimeError, match="串口"):
            host.connect(False)
        assert not host.owner.acquire.called and not host.start_cameras.called
    finally:
        host.usb.close()


@pytest.mark.parametrize("backend", ["native", "robotune"])
def test_live_entry_to_receipt_in_memory(monkeypatch, tmp_path, backend):
    """Substitute only device I/O and the field verifier in this test process.
    The UI packet, session mapping, job, filters and controller run as shipped.
    """
    import test_rt123_flow as fixture

    if backend == "native":
        factory = fixture.ArmController

        def original(config, **kwargs):
            configured, _ = db.drivers.bind("native", config)
            return factory(configured, **kwargs)

        monkeypatch.setattr(fixture, "ArmController", original)
    sim = fixture.SimClock(monkeypatch, "normal")
    assert sim.arm.mock
    host = db.Desktop()
    host.usb.close()
    host.arm = sim.arm
    host.op = sim.op
    host.cam = sim.cam
    host.usb = sim.usb
    host.cancel = sim.cancel
    host.kind = "manual"
    host.calibration_ok = True
    host.selected_controller = backend
    _, host.control_session = db.drivers.bind(backend, db.cfg)
    out = []
    monkeypatch.setattr(db, "logs", tmp_path)
    monkeypatch.setattr(db, "emit", lambda **packet: out.append(packet))
    monkeypatch.setattr(db, "time", sim)
    monkeypatch.setattr(db.protection, "inspect_panel", lambda: dict(panelRepairRequired=False))
    check = Mock(return_value=dict(test_fixture=True, sequence=3))
    monkeypatch.setattr(field, "admit", check)
    monkeypatch.setattr(field, "paired_start", lambda *a: dict(wrist_ns=sim.monotonic_ns()))
    monkeypatch.setattr(torque, "EffortTrace", lambda *a: nullcontext(sim.trace))
    insert = db.JOBS["usbInsert"]

    def capture(*args):
        sim.job = insert(*args)
        return sim.job

    monkeypatch.setitem(db.JOBS, "usbInsert", capture)
    cmd = dict(
        action="usbInsert",
        confirmGrip=True,
        fieldConfirmed=True,
        feed=1.0,
        usbOptions=asdict(RunOptions()),
        usbForcePercent=100,
    )
    host.active_action = "usbInsert"
    assert host.gate.acquire(False)
    try:
        host.execute(cmd)
        assert check.call_count == 2
        assert not host.gate.locked() and host.display_effort is None
        events = [
            json.loads(s)
            for s in next((tmp_path / "usbc").glob("*.jsonl")).read_text().splitlines()
        ]
        names = [e["event"] for e in events]
        assert "interrupted" not in names, (out[-3:], events[-1])
        assert events[0]["driver_profile"]["name"] == backend
        assert events[0]["hardware"]["test_fixture"]
        assert names.index("hardware_ready") < names.index("dispatch")
        assert names.count("single_stroke") == 1 and "kalman_relative" in names
        assert (
            names.index("seat_confirmed")
            < names.index("released")
            < names.index("lifted")
            < names.index("await_click")
        )
        assert host.next_action == "usbRemove" and out[-1]["done"]
    finally:
        sim.usb.close()
