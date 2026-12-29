import asyncio
import base64
import json
import os
from pathlib import Path
import sys
import threading
import time

import cv2
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import numpy as np
import pytest

from r1_control.ai_supervisor import DirectAISession, DirectSpeedRange, serve_one
from r1_control.config import load_config
from r1_control.controller import ArmController
from r1_control.operator_native import Operator


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(os.getenv("R1_SIM_ONLY") != "1", reason="no devices")
def test_headless_mcp_observes_raw_images_and_sends_absolute_targets(tmp_path):
    cfg = load_config(ROOT / "config/profile.yaml").get_arm("arm3")
    cfg = cfg.model_copy(update={"home_q_rad": np.radians([35, 65, 22, 37, 2, -2, 9]).tolist()})
    arm = ArmController(cfg, mock=True)
    op = Operator(arm)
    frames = {
        "scene": cv2.imencode(".jpg", np.full((480, 640, 3), 20, np.uint8))[1].tobytes(),
        "wrist": cv2.imencode(".jpg", np.full((360, 640, 3), 180, np.uint8))[1].tobytes(),
    }
    capture_count = 0

    def capture():
        nonlocal capture_count
        capture_count += 1
        return frames

    cancel = threading.Event()
    # macOS limits Unix socket paths. The session's listener uses /tmp.
    pointer = tmp_path / "direct.json"
    pointer.parent.chmod(0o700)
    direct = DirectAISession(op, capture, cancel.is_set)
    worker = threading.Thread(target=serve_one, args=(direct, pointer, cancel.is_set), daemon=True)

    async def exercise():
        params = StdioServerParameters(
            command="/bin/bash",
            args=[str(ROOT / "启动手动控制.command"), "ai-direct-mcp", "--pointer", str(pointer)],
            env=dict(os.environ, R1_PREVIEW_PYTHON=sys.executable),
        )
        async with stdio_client(params) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                tools = await session.list_tools()
                assert {tool.name for tool in tools.tools} == {
                    "read_arm_state", "observe_both", "read_calibration", "move_tcp_target", "set_gripper",
                    "set_tcp_speed", "set_gripper_force", "hold_position", "disconnect_ai",
                }

                async def call(name, arguments=None):
                    result = await session.call_tool(name, arguments or {})
                    assert not result.is_error
                    return json.loads(result.content[0].text), result.content[1:]

                obs, images = await call("observe_both")
                assert obs["image_order"] == ["scene", "wrist"]
                assert [base64.b64decode(item.data) for item in images] == list(frames.values())
                assert "observation_token" not in obs and "native_tcp_candidate" not in obs
                cal, _ = await call("read_calibration")
                assert cal == obs["camera_metadata"]
                assert cal["integrity"] == "OK" and "可直接" in cal["use"]
                assert np.shape(cal["scene"]["projection_P"]) == (3, 4)
                assert np.shape(cal["wrist"]["legacy_tool_from_camera_mm"]) == (4, 4)
                assert cal["scene"]["world_frame"] == "legacy_table"
                assert cal["coordinates"]["tcp_command_xyz_unit"] == "mm"
                from r1_control.mcp_calibration import observation_context
                reference = observation_context(obs["state"])["current_geometry"]["legacy_world_from_wrist_mm"]
                frames_at_pose = obs["camera_frames_at_measured_pose"]
                np.testing.assert_allclose(frames_at_pose["legacy_table_from_wrist_mm"], reference, atol=1e-8)
                transform = np.asarray(cal["native_base_from_legacy_table_m"])
                transform[:3, 3] *= 1000.
                np.testing.assert_allclose(frames_at_pose["native_base_from_wrist_mm"], transform @ reference, atol=1e-8)
                assert obs["state"]["mcp_speed_range_percent"] == [50, 300]
                assert obs["state"]["mcp_speed_percent"] == 100
                x, y, z = [1000 * v for v in obs["state"]["tcp"]["xyz_m"]]
                destination = dict(x_mm=x, y_mm=y, z_mm=z+25.)
                for extra in (dict(speed_percent=301), dict(speed_percent=49), dict(speed_scale=1.)):
                    denied = await session.call_tool("move_tcp_target", {**destination, **extra})
                    assert denied.is_error
                    assert op.last_move is None
                from r1_control.ai_mcp_local import request
                denied = await asyncio.to_thread(request, pointer, "target",
                    dict(xyz_mm=[x, y, z+25.], speed_percent=999))
                assert "50%–300%" in denied["error"] and op.last_move is None
                for height, percent in ((z+25., 50.), (z, 300.)):
                    move, images = await call("move_tcp_target", dict(x_mm=x, y_mm=y, z_mm=height,
                                                                       speed_percent=percent))
                    assert move["receipt"] == {"outcome": "TCP_REACHED_BY_FEEDBACK", "writes": 1}, move
                    feedback = move["motion_feedback"]
                    assert feedback["frame"] == "native_base"
                    assert feedback["progress_confirmed"]
                    np.testing.assert_allclose(
                        np.subtract(feedback["measured_delta_mm"], feedback["requested_delta_mm"]),
                        feedback["measured_minus_target_mm"],
                        atol=1e-9,
                    )
                    assert images == []
                    assert move["state"]["mcp_speed_percent"] == percent
                    assert move["state"]["mcp_joint_command_cap_rad_s"] == pytest.approx(.18*percent/100.)
                same, _ = await call("move_tcp_target", dict(x_mm=x, y_mm=y, z_mm=z))
                assert same["state"]["mcp_speed_percent"] == 300
                queued, _ = await call("move_tcp_target", dict(x_mm=x, y_mm=y, z_mm=z+25.,
                                                               speed_percent=50., wait_until_arrived=False))
                assert queued["outcome"] == "TARGET_QUEUED"
                motion_id = queued["state"]["mcp_motion"]["id"]
                deadline=asyncio.get_running_loop().time()+5.
                while True:
                    running, _ = await call("read_arm_state")
                    phase=running["state"]["mcp_motion"]["phase"]
                    if phase=="moving":
                        break
                    assert phase=="planning" and asyncio.get_running_loop().time()<deadline, running
                    await asyncio.sleep(.015)
                changed, _ = await call("set_tcp_speed",dict(speed_percent=200.))
                active=changed["state"]["mcp_motion"]
                assert changed["outcome"]=="TCP_SPEED_CHANGED"
                assert active["id"]==motion_id and active["phase"]=="moving"
                assert active["target_xyz_mm"]==[x,y,z+25.]
                assert changed["state"]["mcp_joint_command_cap_rad_s"]==pytest.approx(.36)
                while True:
                    motion, _=await call("read_arm_state")
                    active=motion["state"]["mcp_motion"]
                    if active["phase"]=="complete":
                        break
                    assert active["phase"]=="moving" and asyncio.get_running_loop().time()<deadline, motion
                    await asyncio.sleep(.03)
                assert active["result"]["receipt"]["writes"]==1
                blocking_move=asyncio.create_task(call("move_tcp_target",
                    dict(x_mm=x,y_mm=y,z_mm=z,speed_percent=50.)))
                deadline=asyncio.get_running_loop().time()+5.
                while True:
                    running, _=await call("read_arm_state")
                    active=running["state"]["mcp_motion"]
                    if active["id"]!=motion_id and active["phase"]=="moving":
                        break
                    assert not blocking_move.done() and asyncio.get_running_loop().time()<deadline, running
                    await asyncio.sleep(.015)
                slower,_=await call("set_tcp_speed",dict(speed_percent=80.))
                assert slower["state"]["mcp_motion"]["phase"]=="moving"
                finished,_=await blocking_move
                assert finished["receipt"]["writes"]==1 and finished["state"]["mcp_speed_percent"]==80
                initial_grip=motion["state"]["gripper"]["goal_opening"]
                force, _=await call("set_gripper_force",dict(force_percent=25.))
                assert force["state"]["gripper"]["force_scale"]==.25
                assert force["state"]["gripper"]["goal_opening"]==initial_grip
                grip, images = await call("set_gripper", dict(opening_pct=50., force_percent=30.))
                assert grip["receipt"]["outcome"] == "OPENING_REACHED" and images == []
                assert grip["state"]["gripper"]["force_scale"]==.30
                held, _ = await call("hold_position")
                assert held["outcome"] == "HOLD_REQUESTED"
                assert capture_count == 1
                frames.pop("wrist")
                obs, images = await call("observe_both")
                assert obs["unavailable"] == ["wrist"]
                assert [base64.b64decode(item.data) for item in images] == [frames["scene"]]
                closed, _ = await call("disconnect_ai")
                assert closed["outcome"] == "AI_REVOKED_HOLD_REQUESTED"

    try:
        arm.connect()
        op.activate()
        worker.start()
        deadline = time.monotonic() + 3.
        while not pointer.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        assert pointer.exists()
        asyncio.run(exercise())
        assert arm._buffer_phase is None
    finally:
        cancel.set()
        if worker.ident is not None:
            worker.join(3.)
        arm.disconnect(graceful=False)


def test_speed_range_uses_local_configuration(monkeypatch, tmp_path):
    from r1_control import ai_supervisor

    path = tmp_path / "config"
    path.mkdir()
    (path / "mcp_direct.toml").write_text(
        "minimum_percent=40\nmaximum_percent=310\ndefault_percent=75\njoint_speed_at_100_rad_s=0.16\n"
    )
    monkeypatch.setattr(ai_supervisor, "ROOT", tmp_path)
    settings = DirectSpeedRange.load()
    assert settings.select(None) == 75
    assert settings.select(232.5) == 232.5
    with pytest.raises(ValueError, match="40%–310%"):
        settings.select(311)


@pytest.mark.skipif(os.getenv("R1_SIM_ONLY") != "1", reason="no devices")
def test_workbench_handoff_uses_live_mcp_and_restores_arm_speed(monkeypatch,tmp_path):
    from r1_control import desktop_bridge
    from r1_control.ai_supervisor import DIRECT_POINTER
    from types import SimpleNamespace

    cfg=load_config(ROOT/"config/profile.yaml").get_arm("arm3")
    arm=ArmController(cfg,mock=True)
    op=Operator(arm)
    workbench=desktop_bridge.Desktop.__new__(desktop_bridge.Desktop)
    workbench.arm,workbench.op=arm,op
    workbench.ai=False
    workbench.sim=False
    workbench.block=False
    workbench.kind="manual"
    workbench.cancel=threading.Event()
    workbench.images=lambda:{}
    workbench.cam=SimpleNamespace(epoch=1,ensure=lambda _:None)

    def run(session,pointer,cancel,*,audit):
        assert isinstance(session,DirectAISession) and pointer==DIRECT_POINTER
        speed=session.request("speed",{"speed_percent":75})
        assert speed["state"]["mcp_joint_command_cap_rad_s"]==pytest.approx(.135)
        jaw=session.request("gripper",{"opening_pct":50.,"force_percent":25.})
        assert jaw["state"]["gripper"]["force_scale"]==.25
        assert jaw["receipt"]["outcome"]=="OPENING_REACHED"

    monkeypatch.setattr(desktop_bridge,"phase",lambda *a,**k: None)
    monkeypatch.setattr(desktop_bridge,"logs",tmp_path)
    monkeypatch.setattr(desktop_bridge,"serve_one",run)
    try:
        arm.connect()
        op.activate()
        arm.set_speed_scale(.4)
        original=arm.state_dict()["stream_cap"]
        workbench.handoff_ai()
        assert arm.state_dict()["stream_cap"]==pytest.approx(original)
        assert arm.state_dict()["gripper"]["force_scale"]==.25
        assert not workbench.ai and workbench.kind=="standby"
    finally:
        arm.disconnect(graceful=False)
