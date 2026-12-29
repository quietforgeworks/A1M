"""Local stdio MCP tools; only a privately granted Mac session can actuate."""
import argparse,base64,json,os,socket,stat,sys
from pathlib import Path
from mcp.server.mcpserver import Image,MCPServer
from mcp.types import TextContent
from .camera_calibration import DUAL_CALIBRATION_STATUS

DEFAULT=Path.home()/".r1-ai-local"/"session.json"

def request(pointer,name,args=None):
    try:
        path=Path(pointer)
        s=path.stat(follow_symlinks=False)
        if not stat.S_ISREG(s.st_mode) or s.st_uid!=os.getuid() or s.st_mode&0o077:
            raise ValueError("本机授权文件不安全")
        cfg=json.loads(path.read_text())
        endpoint=Path(cfg["socket"])
        ss=endpoint.lstat()
        if not stat.S_ISSOCK(ss.st_mode) or ss.st_uid!=os.getuid() or ss.st_mode&0o077:
            raise ValueError("本机端点不安全")
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:
            sock.settimeout(105.)
            sock.connect(str(endpoint))
            sock.sendall(json.dumps({"name":name,"secret":cfg["secret"],"args":args or {}},
                                     allow_nan=False).encode()+b"\n")
            with sock.makefile("rb") as r:b=r.readline(3_000_001)
            if not b or not b.endswith(b"\n") or len(b)>3_000_000:
                raise ValueError("回执无效")
            return json.loads(b)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        return {"error":f"本机执行回执未确认：{exc}。"}

def create(pointer):
    app=MCPServer(
        "R1 local Cartesian",
        instructions=DUAL_CALIBRATION_STATUS+"AI 可以向笛卡尔控制器下发指令。",
    )
    from .mcp_calibration import calibration,observation_context
    camera_calibration=calibration()
    latest={}
    def _resolve(token,source,u,v,height,goal,legacy_mode=False):
        import time
        from .mcp_pose import resolve,resolve_pixel
        snapshot=latest.copy()
        if not token or snapshot.get("token")!=token or time.monotonic()>=snapshot.get("expires",0):
            raise ValueError("请先 observe_both 获取当前双摄与状态")
        if legacy_mode and u is None and v is None:
            out=resolve(snapshot["state"],snapshot["images"],source)
        else:
            if u is None or v is None:raise ValueError("u、v 必须同时提供")
            out=resolve_pixel(snapshot["state"],source,u,v,height,goal)
        if latest.get("token")!=token or time.monotonic()>=snapshot["expires"]:
            raise ValueError("观测已更新，请刷新")
        return json.dumps(out,ensure_ascii=False,allow_nan=False)

    @app.tool()
    def resolve_pixel_pose(observation_token:str,source:str,u:float,v:float,plane_z_mm:float=50.5,goal:str="auto"):
        """按相机像素计算笛卡尔位姿候选。scene 和 wrist 的像素原点均在左上角。point 返回指定平面的交点。"""
        return _resolve(observation_token,source,u,v,plane_z_mm,goal)

    @app.tool()
    def resolve_battery_pose(observation_token:str,source:str="scene",u:float|None=None,v:float|None=None):
        """传入 u、v 直接按像素求电池位姿。省略两者则走旧的自动检测入口。"""
        return _resolve(observation_token,source,u,v,50.5,"auto",True)

    @app.tool()
    def read_calibration():
        """读取全局和腕部完整标定、投影矩阵、机械臂关节与 TCP 参数、夹爪标定及坐标约定。"""
        return json.dumps(camera_calibration,ensure_ascii=False,allow_nan=False)

    def result(name,args=None):
        import time
        if name!="state":latest.clear()
        start=time.monotonic()
        q=request(pointer,name,args)
        images=q.pop("images",{})
        if "state" in q:
            q["calibration_status"]=DUAL_CALIBRATION_STATUS
        if images:
            q.update(calibration=camera_calibration,image_order=["scene","wrist"])
            try:
                q.update(observation_context(q["state"]))
                if q.get("observation_token"):
                    latest.update(token=q["observation_token"],images=images,state=q["state"],
                                  expires=start+q.get("valid_seconds",0))
            except Exception as exc:
                q["current_geometry_error"]=str(exc)
                q["observation_token"]=None
        return [TextContent(type="text",text=json.dumps(q,ensure_ascii=False)),*
            [Image(data=base64.b64decode(images[k],validate=True),format="jpeg").to_image_content()
             for k in ("scene","wrist") if k in images]]

    @app.tool()
    def read_arm_state():
        """Return actual current XYZ/RPY pose, grip and native controller status."""
        return result("state")

    @app.tool()
    def observe_both():
        """读取全局和腕部原图、实测位姿、标定和观测令牌。"""
        return result("observe")

    @app.tool()
    def move_tcp_target(observation_token:str,x_mm:float,y_mm:float,z_mm:float,
                        roll_deg:float|None=None,pitch_deg:float|None=None,yaw_deg:float|None=None):
        """将一个绝对 TCP 目标交给原生笛卡尔控制器。XYZ 用基座系毫米，RPY 用度。省略姿态时保持当前实测朝向。"""
        angles=[roll_deg,pitch_deg,yaw_deg]
        if any(v is None for v in angles) and not all(v is None for v in angles):
            raise ValueError("绝对姿态请同时填写三个角或全部省略")
        return result("target",dict(observation_token=observation_token,
                      xyz_mm=[x_mm,y_mm,z_mm],rpy_deg=None if roll_deg is None else angles))

    @app.tool()
    def move_tcp_delta(observation_token:str,dx_mm:float=0.,dy_mm:float=0.,dz_mm:float=0.,
                       roll_deg:float=0.,pitch_deg:float=0.,yaw_deg:float=0.,return_home:bool=False):
        """下发基座坐标系下的 TCP 增量，单位为毫米和度。return_home=True 执行一步回位。"""
        if return_home:
            if any((dx_mm,dy_mm,dz_mm,roll_deg,pitch_deg,yaw_deg)):
                raise ValueError("单步回位和增量不能同时使用")
            return result("home_step",dict(observation_token=observation_token))
        return result("move",dict(observation_token=observation_token,
                     dxyz_mm=[dx_mm,dy_mm,dz_mm],drpy_deg=[roll_deg,pitch_deg,yaw_deg]))

    @app.tool()
    def set_gripper(observation_token:str,opening_pct:float):
        """设置 Dex1 夹爪的目标开度，单位为百分比。"""
        return result("gripper",dict(observation_token=observation_token,opening_pct=opening_pct))

    @app.tool()
    def disconnect_ai():
        """Revoke AI control and request current pose hold; do not release payload."""
        return result("disconnect_ai")

    return app

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pointer",type=Path,default=DEFAULT)
    options=p.parse_args()
    create(options.pointer).run(transport="stdio")

if __name__=="__main__":main()
