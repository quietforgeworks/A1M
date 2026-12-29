import asyncio,json,os,sys,tempfile,threading,time
from pathlib import Path
import cv2
import numpy as np
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from r1_control.ai_supervisor import AISession,serve_one
from r1_control.config import load_config
from r1_control.controller import ArmController
from r1_control.operator_native import Operator

pytestmark=pytest.mark.skipif(os.getenv("R1_SIM_ONLY")!="1",reason="no devices")
ROOT=Path(__file__).resolve().parents[1]

def test_ai_stdio_round_trip_uses_real_controller_implementation_mock_devices():
    with tempfile.TemporaryDirectory() as d:
        pointer=Path(d)/"local.json"
        cfg=load_config(ROOT/"config/profile.yaml").get_arm("arm3")
        cfg=cfg.model_copy(update={"home_q_rad":list(np.radians([35,65,22,37,2,-2,9]))})
        arm=ArmController(cfg,mock=True)
        caller=Operator(arm)
        frame=cv2.imencode(".jpg",np.full((48,64,3),20,np.uint8))[1].tobytes()
        wrist=cv2.imencode(".jpg",np.full((48,64,3),180,np.uint8))[1].tobytes()
        stop=threading.Event()
        ai=AISession(caller,lambda:{"scene":frame,"wrist":wrist},stop.is_set)
        worker=None
        try:
            arm.connect()
            caller.activate()
            worker=threading.Thread(target=serve_one,args=(ai,pointer,stop.is_set),daemon=True)
            worker.start()
            deadline=time.monotonic()+3
            while not pointer.exists() and time.monotonic()<deadline:time.sleep(.01)
            assert pointer.exists()
            async def exercise():
                params=StdioServerParameters(command="/bin/bash",
                  args=[str(ROOT/"启动手动控制.command"),"ai-mcp","--pointer",str(pointer)],
                  env=dict(os.environ,R1_PREVIEW_PYTHON=sys.executable))
                async with stdio_client(params) as (rd,wr):
                    async with ClientSession(rd,wr) as cli:
                        init=await cli.initialize()
                        assert init.instructions == "全局相机和腕部相机均已标定。AI 可以向笛卡尔控制器下发指令。"
                        tools=await cli.list_tools()
                        assert {t.name for t in tools.tools}=={"resolve_pixel_pose","resolve_battery_pose","read_calibration","read_arm_state","observe_both","move_tcp_delta","move_tcp_target",
                            "set_gripper","disconnect_ai"}
                        async def do(name,args=None):
                            r=await cli.call_tool(name,args or {})
                            assert not r.is_error
                            return json.loads(r.content[0].text),r.content
                        s,c=await do("observe_both")
                        import base64
                        assert [base64.b64decode(i.data) for i in c[1:]]==[frame,wrist]
                        assert s["image_order"]==["scene","wrist"]
                        assert s["calibration_status"]=="全局相机和腕部相机均已标定。"
                        args=dict(observation_token=s["observation_token"],source="scene",u=254.5,v=313.5)
                        direct,_=await do("resolve_pixel_pose",args)
                        compat,_=await do("resolve_battery_pose",args)
                        assert direct==compat and direct["motion_writes"]==0 and not direct["image_detection"]
                        assert len(direct["native_tcp_candidate"])==6
                        cal,_=await do("read_calibration")
                        assert cal==s["calibration"] and len(cal["arm"]["joint_calibration"])==7
                        assert cal["hardware_observation"]["completed_stages"]==["抓取","搬运","投放","回位"]
                        assert cal["hardware_observation"]["deposit_visual_result"]=="通过"
                        assert cal["scene"]["calibration_status"]==cal["wrist"]["calibration_status"]=="calibrated"
                        assert np.shape(cal["scene"]["projection_P"])==(3,4)
                        assert np.shape(cal["scene"]["intrinsics_K"])==(3,3)
                        wrist_data=json.loads((ROOT/"legacy_engine/assets/wrist.json").read_text())
                        assert cal["wrist"]["intrinsics_K"]==wrist_data["K"]
                        assert cal["wrist"]["distortion_D"]==wrist_data["D"]
                        assert cal["wrist"]["legacy_tool_from_camera_mm"]==wrist_data["A"]
                        public=json.dumps(cal)
                        assert all(key not in public for key in (
                            "motion_ready","native_cartesian_frame_validated","validation_scope"))
                        assert np.shape(s["current_geometry"]["legacy_world_from_wrist_mm"])==(4,4)
                        assert s["state"]["mock"] and len(c)==3
                        x,y,z=[1000*k for k in s["state"]["tcp"]["xyz_m"]]
                        target=dict(observation_token=s["observation_token"],x_mm=x,y_mm=y,z_mm=z+25.)
                        s,c=await do("move_tcp_target",target)
                        assert s["calibration"]==cal
                        assert s["receipt"]["writes"]==1 and len(c)==3, s.get("error")
                        stale,_=await do("move_tcp_target",target)
                        assert "error" in stale
                        a=dict(observation_token=s["observation_token"],dx_mm=0.,dy_mm=0.,dz_mm=-25.)
                        r,c=await do("move_tcp_delta",a)
                        assert r["receipt"]["outcome"]=="TCP_REACHED_BY_FEEDBACK" and len(c)==3
                        stale,_=await do("move_tcp_delta",a)
                        assert "error" in stale
                        g,c=await do("set_gripper",dict(observation_token=r["observation_token"],opening_pct=50))
                        assert g["receipt"]["outcome"]=="OPENING_REACHED" and g["receipt"]["grasp_verified"] is False and len(c)==3
                        revoke,_=await do("disconnect_ai")
                        assert revoke["outcome"]=="AI_REVOKED_HOLD_REQUESTED"
                        r,_=await do("move_tcp_delta",dict(a,observation_token=g["observation_token"]))
                        assert "error" in r
            asyncio.run(exercise())
            assert arm._buffer_phase is None
        finally:
            stop.set()
            if worker:worker.join(3)
            arm.disconnect(graceful=False)
