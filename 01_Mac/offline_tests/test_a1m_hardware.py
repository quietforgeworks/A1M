"""Offline contract tests. No device construction may open a transport."""

from dataclasses import replace
import json, shutil
import numpy as np
import pytest
from r1_control.usbc import camera_input as ci, controller_bank as bank
from r1_control.usbc.modules import camera, drivers, settings
from r1_control.usbc.preferences import RunOptions
from r1_control.usbc.camera_profiles import DeviceCalibration
from r1_control import desktop_bridge as db
from test_r101_camera_bridge import profile


def test_bound_calibration(tmp_path):
    scene = ci.Source("scene", "av:scene", "desk", (640, 480))
    wrist = ci.Source("wrist", "av:one", "right", (1920, 1080))
    cfg = {"scene": scene, "wrist": wrist}
    rig = camera.Rig(cfg, tmp_path)
    assert not rig.legacy
    c = rig.calibration
    assert not c.active()
    c._commit(
        {"wrist": profile("wrist_pipeline"), "scene": profile("scene_pipeline")},
        c.snapshot(),
        lambda: None,
    )
    other = DeviceCalibration(dict(cfg, wrist=replace(wrist, uid="av:two")), tmp_path)
    assert set(other.active()) == {"scene"}
    assert other.snapshot()["wrist"]["sourceLabel"] == "未标定"
    assert not DeviceCalibration({"wrist": replace(wrist, mount="left")}, tmp_path).active()
    recovered = DeviceCalibration(cfg, tmp_path)
    assert recovered.active() == c.active()
    image = np.zeros((1080, 1920, 3), np.uint8)
    assert recovered.corrected("wrist", image)[0] is not image
    assert recovered.corrected("wrist", image[::2])[0].shape[0] == 540
    recovered.restore()
    assert not DeviceCalibration(cfg, tmp_path).active()


def test_nondefault_sources_not_authorized_for_insertion(tmp_path):
    role = ci.Source("wrist", "av:two", "left", (1920, 1080))
    rig = camera.Rig({"wrist": role}, tmp_path)
    for action in ["usbInsert", "usbGrasp", "usbRemove", "ai", "cameraCalibrate"]:
        with pytest.raises(RuntimeError):
            rig.check(action, {"tour": True})
    rig.check("cameraCalibrate", {"mode": "wrist"})
    with pytest.raises(RuntimeError):
        rig.check("cameraCalibrate", {"mode": "both"})
    a, b, c = rig.start(tmp_path, db.hw)
    assert a is None and not c.active and b.proc is None
    assert b.capture_command()[1:] == ["--timed-stream", "--device=two"]
    assert not rig.calibration.active()


def test_no_duplicate_device(tmp_path):
    path = tmp_path / "camera.json"
    path.write_text(json.dumps(dict(wrist="av:1", scene="av:1", wristMount="a", sceneMount="b")))
    with pytest.raises(ValueError):
        ci.selection(path)


def test_two_wrists_and_depth():
    left = ci.Source("wrist.left", "av:cam1", "left", (2, 2))
    right = replace(left, uid="av:cam2", role="wrist.right", mount="right")
    depth = replace(left, role="depth", kind="depth")
    group = ci.Streams([left, right, depth])
    im = np.zeros((2, 2, 3), np.uint8)
    z = np.ones((2, 2), np.uint16)
    for dev in (left, right):
        assert group.publish(ci.Sample(dev, 100, 3, im))
        assert not group.publish(ci.Sample(dev, 101, 2, im))
    with pytest.raises(ValueError):
        group.publish(ci.Sample(depth, 100, 1, z))
    assert group.publish(ci.Sample(depth, 103, 1, z, 0.001))
    assert group.synchronized(group.sources, now_ns=105, max_age_ns=10, max_skew_ns=3)
    assert not group.synchronized(group.sources, now_ns=105, max_age_ns=10, max_skew_ns=2)
    assert not group.synchronized(group.sources, now_ns=121, max_age_ns=10, max_skew_ns=4)


@pytest.mark.parametrize("name", ["native", "robotune"])
def test_default_and_replacement(name, tmp_path):
    root = tmp_path / "params"
    shutil.copytree(settings.ROOT, root)
    path = root / "drivers.json"
    active, session = drivers.bind(name, db.cfg, path)
    assert active.cartesian_backend == ("legacy" if name == "native" else "robotune_rev488")
    assert drivers.construct(session, active, lambda config, mock: (config, mock), mock=True) == (
        active,
        True,
    )
    assert drivers.request(replace(session, feed_limit=0.8, insert_limit=4.0), 2, RunOptions()) == (
        0.8,
        RunOptions(insert_cap_mm_s=4.0),
    )
    p = root / "控制器" / name / "A1.json"
    candidate = json.loads(p.read_text())
    candidate["parameters"]["kp"][1] *= 0.98
    p.write_text(json.dumps(candidate))
    with pytest.raises(ValueError):
        drivers.bind(name, db.cfg, path)
    result = bank.ADAPTERS[name].offline(db.cfg, candidate["parameters"])
    assert result["kp"][1] == candidate["parameters"]["kp"][1]
    wrong = root / "控制器" / name / "wrong.json"
    candidate["parameters"]["kp"].pop()
    wrong.write_text(json.dumps(candidate))
    with pytest.raises(ValueError):
        bank.read_profile(name, "wrong", root / "控制器")


def test_catalog_and_adapter_coverage():
    obj = json.loads((settings.ROOT.parent / "controller_assembly.json").read_text())
    assert set(obj["controllers"]) == set(drivers.selections())
    assert obj["defaultController"] in obj["controllers"]


def test_aux_streams_accept_primary_exposures(tmp_path):
    from types import SimpleNamespace

    main = ci.Source("wrist", "av:a", "a", (2, 2))
    other = ci.Source("wrist.left", "av:b", "b", (2, 2))
    rig = camera.Rig({"wrist": main}, tmp_path)
    rig.register_auxiliary([other])
    image = np.zeros((2, 2, 3), np.uint8)
    rig.publish_primary(SimpleNamespace(wrist=SimpleNamespace(ns=100, image=image)))
    rig.streams.publish(ci.Sample(other, 101, 0, image))
    assert rig.streams.synchronized(
        ["wrist", "wrist.left"], now_ns=102, max_age_ns=5, max_skew_ns=1
    )
