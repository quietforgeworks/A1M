"""Standalone local MCP client for raw cameras and native Cartesian control."""

import argparse
import asyncio
import base64
import json
from pathlib import Path

from mcp.server.mcpserver import Image, MCPServer
from mcp.types import CallToolResult, TextContent

from .ai_mcp_local import request
from .ai_supervisor import DIRECT_POINTER, DirectSpeedRange
from .mcp_calibration import calibration, direct_wrist_frames, native_base_from_legacy_table


def direct_calibration():
    data = calibration()
    return {
        "bundle": data["bundle_id"],
        "integrity": data["integrity"],
        "use": "已核验的随包标定参数，可直接在下列标注的坐标系和单位下使用。",
        "pixel_origin": "top_left",
        "scene": data["scene"],
        "wrist": {**data["wrist"], "transform_frame": "legacy_tool", "translation_unit": "mm"},
        "coordinates": data["coordinates"],
        "arm": data["arm"],
        "legacy_observation_joint_offsets_deg": data["legacy_offsets_deg"],
        "native_base_from_legacy_table_m": native_base_from_legacy_table(data["arm"]["base_yaw_deg"]).tolist(),
        "matrix_convention": "4×4 target_from_source, left-multiply a column [x,y,z,1].",
    }


class DirectMCPServer(MCPServer):
    def __init__(self, *args, speed_range, **kwargs):
        self.speed_range = speed_range
        super().__init__(*args, **kwargs)

    async def list_tools(self):
        entries = await super().list_tools()
        for tool in entries:
            tool.input_schema["additionalProperties"] = False
            if tool.name in ("move_tcp_target", "set_tcp_speed"):
                speed = tool.input_schema["properties"]["speed_percent"]
                speed.update(minimum=self.speed_range.minimum_percent,
                             maximum=self.speed_range.maximum_percent)
            if tool.name in ("set_gripper", "set_gripper_force"):
                tool.input_schema["properties"]["force_percent"].update(minimum=25, maximum=100)
        return entries

    async def call_tool(self, name, arguments, context=None):
        for tool in await self.list_tools():
            if tool.name == name and arguments.keys() - tool.input_schema.get("properties", {}).keys():
                return CallToolResult(isError=True, content=[
                    TextContent(type="text", text="参数不在工具定义中。")
                ])
        return await super().call_tool(name, arguments, context)


def create(pointer=DIRECT_POINTER):
    speed_range = DirectSpeedRange.load()
    app = DirectMCPServer(
        "R1 Direct Cartesian",
        speed_range=speed_range,
        instructions=("根据机械臂实测状态和两路原始图像自行判断目标与动作。"
                      "随包坐标标定已经核验，可直接在各字段标注的坐标系中使用。"
                      f"TCP 速度范围 {speed_range.minimum_percent:g}%–{speed_range.maximum_percent:g}%，"
                      f"会话起步为 {speed_range.default_percent:g}%。需要途中调速时，"
                      "用 wait_until_arrived=false 发目标，移动中调用 set_tcp_speed。接近目标时可选低速，"
                      "空程由 AI 根据画面选择。下发动作后按需重新观察并自行复核。"),
    )

    async def result(action, args=None):
        payload = await asyncio.to_thread(request, pointer, action, args)
        raw = payload.pop("images", {})
        order = [camera for camera in ("scene", "wrist") if camera in raw]
        if action == "observe" and "state" in payload:
            payload["image_order"] = order
            payload["camera_metadata"] = direct_calibration()
            payload["camera_frames_at_measured_pose"] = direct_wrist_frames(payload["state"])
        message = TextContent(type="text", text=json.dumps(payload, ensure_ascii=False, allow_nan=False))
        return [message, *[Image(data=base64.b64decode(raw[key], validate=True),
                                 format="jpeg").to_image_content() for key in order]]

    @app.tool()
    async def read_arm_state():
        """读取当下实测 TCP、关节、夹爪与驱动状态，不触发相机采集。"""
        return await result("state")

    @app.tool()
    async def observe_both():
        """读取实测姿态及原始全局和腕部 JPEG。画面缺失时标注对应通道。"""
        return await result("observe")

    @app.tool()
    def read_calibration():
        """读取已核验、可直接用于标注坐标系的双摄、七轴和 TCP 标定。"""
        return direct_calibration()

    @app.tool()
    async def move_tcp_target(x_mm: float, y_mm: float, z_mm: float, roll_deg: float | None = None,
                        pitch_deg: float | None = None, yaw_deg: float | None = None,
                        speed_percent: float | None = None, wait_until_arrived: bool = True):
        """执行绝对 TCP。省略速度时沿用当前档。wait_until_arrived=false 可在移动中观察和调速。"""
        angles = [roll_deg, pitch_deg, yaw_deg]
        if any(v is None for v in angles) and not all(v is None for v in angles):
            raise ValueError("请提供完整 RPY，或全部省略")
        speed_range.select(speed_percent)
        return await result("target", {"xyz_mm": [x_mm, y_mm, z_mm],
                                      "rpy_deg": None if roll_deg is None else angles,
                                      "speed_percent": speed_percent, "wait_until_arrived": wait_until_arrived})

    @app.tool()
    async def set_tcp_speed(speed_percent: float):
        """立即调整当前及后续 TCP 运动的速度百分比，当前目标保持。"""
        speed_range.select(speed_percent)
        return await result("speed", {"speed_percent": speed_percent})

    @app.tool()
    async def set_gripper(opening_pct: float, force_percent: float | None = None):
        """设定夹爪开度（0–100%），可同时设定抓握力度（25–100%）。"""
        return await result("gripper", {"opening_pct": opening_pct, "force_percent": force_percent})

    @app.tool()
    async def set_gripper_force(force_percent: float):
        """单独设定夹持力度（25–100%），沿用当前目标开度。"""
        return await result("gripper_force", {"force_percent": force_percent})

    @app.tool()
    async def hold_position():
        """请求保持当前位置及当前夹爪命令。"""
        return await result("hold")

    @app.tool()
    async def disconnect_ai():
        """撤销当前 AI 会话，机械臂保持待命。"""
        return await result("disconnect_ai")

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pointer", default=DIRECT_POINTER, type=Path)
    create(parser.parse_args().pointer).run(transport="stdio")


if __name__ == "__main__":
    main()
