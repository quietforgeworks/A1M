"""Attended local AI lease, one bounded goal per fresh observation."""
from __future__ import annotations

import argparse,base64, contextlib,json,math,os,secrets,signal,socketserver,sys,tempfile,time
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock, RLock, Thread
import tomllib

from .bus import is_native_available
from .camera_calibration import diagnostics
from .cartesian_pacing import hold_measured
from .config import load_config, repo_root
from .controller import ArmController, ControlMode
from .control_lease import CONTROL_LOCK, ControlLease
from .operator_native import ArrivalTimeout, Operator, jaw_clock_rate, settling_receipt, say, standby
from .shared_astra import ASTRA, PY, SharedAstra
from .usb_web_camera import UsbWebCamera

ROOT=repo_root()
POINTER=Path.home()/".r1-ai-local"/"session.json"
DIRECT_POINTER=POINTER.with_name("direct-session.json")
OBS_AGE_S=15.
MAX_MSG=16384


class AISession:
    def __init__(self,op,view,cancelled=lambda:False):
        self.op=op
        self.view=view
        self.cancelled=cancelled
        self.token=None
        self.sampled=0.
        self.sealed=False
        self.last=None
        self.notify=lambda *args:None
        self.reason=None

    def state(self):
        s=self.op.brief(self.op.arm.state_dict())
        s["return_steps"]=len(self.op.trail)
        s["ai_accepts_motion"]=not self.op.sealed and not self.sealed and not self.cancelled() and s["connected"] and not s["stale_channels"] and s["mode"]=="cartesian" and not s["fault"]
        result={"state":s}
        if self.last is not None:result["last_failed_motion"]=self.last
        return result

    def observe(self):
        self.token=None
        if self.op.retry_manual and not self.sealed and not self.cancelled():
            try:self.op.resume_manual()
            except ArrivalTimeout:
                self.notify("attention","等待停稳 · AI 保持接入","可继续读取画面和反馈，暂不接受动作。")
            except (RuntimeError,OSError):
                self.reason="反馈异常，未确认保持"
                self.revoke()
                raise
        images=self.view()
        if set(images)!={"scene","wrist"}:
            raise RuntimeError("两路相机本轮未取到有效新帧")
        for name,b in images.items():
            if not isinstance(b,bytes) or not b.startswith(b"\xff\xd8\xff") or not b.endswith(b"\xff\xd9") or not 3<len(b)<1000000:
                raise RuntimeError(f"{name} 没有完整新 JPEG")
        self.token=secrets.token_urlsafe(18) if self.state()["state"]["ai_accepts_motion"] else None
        self.sampled=time.monotonic()
        return {**self.state(),"observation_token":self.token,"valid_seconds":OBS_AGE_S,
                "images":{k:base64.b64encode(v).decode("ascii") for k,v in images.items()}}

    def revoke(self):
        if self.sealed:return {**self.state(),"outcome":"AI_ALREADY_REVOKED"}
        self.sealed=True
        self.token=None
        try:
            if self.op.sealed and not getattr(self.op,"hold_requested",False):
                return {**self.state(),"outcome":"AI_REVOKED_HOLD_UNCONFIRMED"}
            if not self.op.sealed:hold_measured(self.op.arm)
        except (RuntimeError,OSError,ValueError):
            return {**self.state(),"outcome":"AI_REVOKED_HOLD_UNCONFIRMED"}
        return {**self.state(),"outcome":"AI_REVOKED_HOLD_REQUESTED"}

    def request(self,name,args):
        if name=="state":return self.state()
        if name=="observe":return self.observe()
        if name=="disconnect_ai":return self.revoke()
        if name not in ("move","target","gripper","home_step"):raise ValueError("未知动作")
        if self.sealed or self.cancelled() or not self.state()["state"]["ai_accepts_motion"]:
            raise RuntimeError("AI 会话已退出或未处于笛卡尔控制")
        token=args.get("observation_token")
        if not token or token!=self.token or time.monotonic()-self.sampled>OBS_AGE_S:
            raise RuntimeError("先观察两个相机，旧令牌或重复指令不会再次执行")
        # Consume BEFORE dispatch, independent of motion or response outcome.
        self.token=None
        try:
            if name=="home_step":
                result=self.op.home_step(preserve_on_error=True,cancelled=self.cancelled)
            elif name=="target":
                result=self.op.move(None,mcp=True,absolute_mm=args["xyz_mm"],absolute_rpy=args.get("rpy_deg"),
                                    preserve_on_error=True,cancelled=self.cancelled)
            elif name=="move":
                result=self.op.move(args["dxyz_mm"],args.get("drpy_deg",[0,0,0]),mcp=True,preserve_on_error=True,cancelled=self.cancelled)
            else:
                result=self.jaw(args["opening_pct"])
        except ArrivalTimeout as exc:
            if (name not in ("move","target","home_step") or self.cancelled() or not self.op.retry_manual
                    or not self.op.hold_requested or self.op.arm._stop_unconfirmed):
                self.reason=str(exc)
                self.revoke()
                raise
            self.last={"outcome":"TARGET_NOT_REACHED","completed":False,
                       "message":str(exc),"motion":self.op.last_move,
                       "next":"核对新双摄和实测余量，重新决定是否调整方向、减小步长或停止；不要重复旧增量。"}
            self.notify("attention","未到位 · AI 保持接入",str(exc)+" 等待 AI 判断。")
            try:
                fresh=self.observe()
            except (OSError,RuntimeError,ValueError):
                self.token=None
                fresh={**self.state(),"observation_token":None,"observation":"重新观察，勿重发上一动作"}
            return {"receipt":self.last,**fresh}
        except (OSError,RuntimeError,KeyboardInterrupt) as exc:
            self.reason=str(exc)
            self.revoke()
            raise
        if self.last is not None:
            self.last=None
            self.notify("ready","AI 监督会话已开启","新动作已回执，等待下一次判断。")
        try:
            return {"receipt":result,**self.observe()}
        except (RuntimeError,OSError,ValueError):
            return {"receipt":result,**self.state(),"observation_token":None,
                    "observation":"本次动作已完成，下一步前需重新取双摄新画面"}

    @staticmethod
    def grip_force_fraction(percentage):
        if type(percentage) not in (int, float) or not math.isfinite(percentage) or not 25 <= percentage <= 100:
            raise ValueError("夹持力度必须是 25%–100%")
        return percentage / 100.

    def jaw(self,pct,force_percent=None):
        if isinstance(pct,bool) or not isinstance(pct,(int,float)) or not math.isfinite(pct) or not 0<=pct<=100:
            raise ValueError("开度必须是 0–100")
        s,begin=self.op.feedback(grip=True)
        if s["gripper"].get("speed_percent",100)==0:
            return {"outcome":"GRIPPER_PAUSED","grasp_verified":False,"gripper":s["gripper"]}
        position=pct/100
        if self.cancelled():raise RuntimeError("现场已取消")
        arm = self.op.arm
        if force_percent is None:
            arm.set_gripper_opening(position)
        else:
            force = self.grip_force_fraction(force_percent)
            with arm._lock:
                previous_force = arm._gripper_force_scale
                try:
                    arm.set_gripper_force(force)
                    arm.set_gripper_opening(position)
                except BaseException:
                    arm._gripper_force_scale = previous_force
                    raise
        def read():
            if self.cancelled():raise RuntimeError("现场已取消")
            b,ts=self.op.feedback(grip=True)
            if b["mode"]!="cartesian" or b["gripper"]["fault"] or b["fault"]:
                raise RuntimeError("夹爪或机械臂反馈异常")
            return b,ts
        def enough(b):
            g=b["gripper"]
            return (g["stamp_ns"]>begin[-1] and g["active"] and g["mode"]==1 and
                    (abs(g["opening"]-position)<=.025 or (position<s["gripper"]["opening"]
                      and (g["grasping"] or g["torque_limited"]))))
        f=settling_receipt(read,enough,wait_s=5.,clock_rate=jaw_clock_rate)
        g=f["gripper"]
        return {"outcome":"OPENING_REACHED" if abs(g["opening"]-position)<=.025 else "CONTACT_REPORTED",
                "grasp_verified":False,"gripper":g}


@dataclass(frozen=True)
class DirectSpeedRange:
    minimum_percent: float
    maximum_percent: float
    default_percent: float
    joint_speed_at_100_rad_s: float

    @classmethod
    def load(cls):
        with (ROOT / "config/mcp_direct.toml").open("rb") as file:
            settings = cls(**tomllib.load(file))
        fields = (settings.minimum_percent, settings.maximum_percent,
                  settings.default_percent, settings.joint_speed_at_100_rad_s)
        if (any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in fields)
                or not settings.minimum_percent <= settings.default_percent <= settings.maximum_percent):
            raise ValueError("MCP 速度配置须为有限正数，且默认速度处于配置范围内")
        return settings

    def select(self, percent):
        if percent is None:
            return self.default_percent
        if (type(percent) not in (int, float) or not math.isfinite(percent)
                or not self.minimum_percent <= percent <= self.maximum_percent):
            raise ValueError(f"MCP 速度须在 {self.minimum_percent:g}%–{self.maximum_percent:g}% 之间")
        return percent


class DirectAISession(AISession):
    """Raw observations and absolute commands on the native controller."""

    COMMAND_ARGUMENTS = {
        "target": {"xyz_mm", "rpy_deg", "speed_percent", "wait_until_arrived"},
        "speed": {"speed_percent"},
        "gripper": {"opening_pct", "force_percent"},
        "gripper_force": {"force_percent"},
    }

    def __init__(self, op, view, cancelled=lambda:False, *, speed_range=None):
        self._revoked = Event()
        super().__init__(op, view, lambda: cancelled() or self._revoked.is_set())
        self.speed_range = speed_range if speed_range is not None else DirectSpeedRange.load()
        self._command = Lock()
        self._status = RLock()
        self._motion_id = 0
        self._motion = None
        self.original_speed_scale = op.arm.state_dict()["stream_cap"] / op.arm.config.max_joint_speed_rad_s
        self._apply_speed(self.speed_range.default_percent)

    def _joint_speed(self, percent):
        arm = self.op.arm
        return min(arm.config.max_joint_speed_rad_s, self.speed_range.joint_speed_at_100_rad_s * percent / 100.)

    def _apply_speed(self, percent):
        arm = self.op.arm
        arm.set_speed_scale(self._joint_speed(percent) / arm.config.max_joint_speed_rad_s, automatic=True)
        self.speed_percent = percent

    def restore_speed(self):
        self.op.arm.set_speed_scale(self.original_speed_scale, automatic=True)

    def state(self):
        with self._status:
            raw = self.op.arm.state_dict()
            state = self.op.brief(raw)
            state["sampled_monotonic_ns"] = time.monotonic_ns()
            state["motion_active"] = raw.get("motion_active", False)
            state["base_yaw_deg"] = raw.get("base_yaw_deg")
            state["stream_blocked"] = raw.get("stream_blocked", False)
            state["mcp_speed_percent"] = self.speed_percent
            state["mcp_speed_range_percent"] = [self.speed_range.minimum_percent, self.speed_range.maximum_percent]
            state["mcp_default_speed_percent"] = self.speed_range.default_percent
            state["mcp_joint_command_cap_rad_s"] = raw.get("stream_cap")
            state["mcp_motion"] = dict(self._motion) if self._motion is not None else None
            if self._motion and self._motion["phase"] in ("planning", "moving"):
                state["motion_active"] = True
            state["ai_accepts_motion"] = (not self.sealed and not self.cancelled() and state["connected"]
                                          and state["mode"] == "cartesian" and not state["fault"]
                                          and not state["stale_channels"] and not state["stop_unconfirmed"]
                                          and not state["stream_blocked"]
                                          and (not self.op.sealed or self.op.retry_manual))
            return {"state": state}

    def observe(self):
        started = time.monotonic_ns()
        frames = self.view()
        images = {}
        for name in ("scene", "wrist"):
            jpeg = frames.get(name)
            if (isinstance(jpeg, bytes) and 3 < len(jpeg) < 1_000_000
                    and jpeg.startswith(b"\xff\xd8\xff") and jpeg.endswith(b"\xff\xd9")):
                images[name] = base64.b64encode(jpeg).decode("ascii")
        return {**self.state(), "capture_requested_monotonic_ns": started, "images": images,
                "unavailable": [name for name in ("scene", "wrist") if name not in images]}

    def _require_motion(self):
        if not self.state()["state"]["ai_accepts_motion"]:
            raise RuntimeError("当前没有可用的笛卡尔会话")

    def revoke(self):
        self._revoked.set()
        with self._command:
            return super().revoke()

    def _fault(self, exc):
        self.reason = str(exc)
        self._revoked.set()
        super().revoke()

    def _target_dispatched(self):
        with self._status:
            self._motion["phase"] = "moving"

    def _execute_target(self, args):
        reply = {"error": "动作执行未确认"}
        previous_move = getattr(self.op, "last_move", None)
        try:
            result = self.op.move(None, mcp=True, absolute_mm=args["xyz_mm"],
                absolute_rpy=args.get("rpy_deg"), preserve_on_error=True, cancelled=self.cancelled,
                mcp_min_speed_rad_s=self._joint_speed(self.speed_range.minimum_percent),
                dispatched=self._target_dispatched)
            reply = {"receipt": {"outcome": result["outcome"], "writes": result["writes"]}}
        except ArrivalTimeout as exc:
            self.notify("attention", "动作到位未确认", str(exc))
            reply = {"outcome": "TARGET_NOT_CONFIRMED", "detail": str(exc)}
        except (KeyError, TypeError, ValueError) as exc:
            reply = {"error": str(exc)}
        except Exception as exc:
            self._fault(exc)
            reply = {"error": str(exc)}
        finally:
            move = getattr(self.op, "last_move", None)
            if move is not None and move is not previous_move and "residual_mm" in move:
                start = move["start_mm"]
                measured = move["measured_mm"]
                reply["motion_feedback"] = {
                    "frame": "native_base",
                    "requested_delta_mm": move["delta_mm"],
                    "measured_delta_mm": [end - begin for begin, end in zip(start, measured, strict=True)],
                    "measured_minus_target_mm": move["residual_mm"],
                    "arrival_tolerance": move["error"],
                    "progress_confirmed": move["progress_confirmed"],
                }
            with self._status:
                self._motion.update(phase="complete" if "receipt" in reply else "failed", result=reply)
            self._command.release()
        return {**reply, **self.state()}

    def _begin_target(self, args):
        goal = args["xyz_mm"]
        wait = args.get("wait_until_arrived", True)
        if type(wait) is not bool:
            raise ValueError("wait_until_arrived 必须是布尔值")
        requested = args.get("speed_percent")
        if requested is not None:
            self.speed_range.select(requested)
        if not self._command.acquire(blocking=False):
            raise RuntimeError("已有动作在执行")
        try:
            self._require_motion()
            if self.op.sealed and self.op.retry_manual:
                self.op.resume_manual()
            with self._status:
                if requested is not None:
                    self._apply_speed(requested)
                self._motion_id += 1
                self._motion = {"id": self._motion_id, "phase": "planning", "target_xyz_mm": goal}
            if not wait:
                Thread(target=self._execute_target, args=(args,), daemon=True, name="r1-mcp-target").start()
        except BaseException as exc:
            with self._status:
                if self._motion and self._motion["phase"] == "planning":
                    self._motion.update(phase="failed", result={"error": str(exc)})
            self._command.release()
            raise
        if wait:
            return self._execute_target(args)
        return {"outcome": "TARGET_QUEUED", **self.state()}

    def request(self, name, args):
        if args.keys() - self.COMMAND_ARGUMENTS.get(name, set()):
            raise ValueError("参数不在直控接口定义中")
        if name == "state":
            return self.state()
        if name == "observe":
            return self.observe()
        if name == "disconnect_ai":
            return self.revoke()
        if name == "speed":
            percent = self.speed_range.select(args["speed_percent"])
            with self._status:
                self._require_motion()
                self._apply_speed(percent)
                return {"outcome": "TCP_SPEED_CHANGED", **self.state()}
        if name == "target":
            return self._begin_target(args)
        if name not in ("gripper", "gripper_force", "hold"):
            raise ValueError("未知直控动作")
        if not self._command.acquire(blocking=False):
            raise RuntimeError("已有动作在执行")
        try:
            self._require_motion()
            if self.op.sealed and self.op.retry_manual:
                self.op.resume_manual()
            if name == "hold":
                self.op.hold()
                return {"outcome": "HOLD_REQUESTED", **self.state()}
            if name == "gripper_force":
                self.op.arm.set_gripper_force(self.grip_force_fraction(args["force_percent"]))
                return {"outcome": "GRIPPER_FORCE_CHANGED", **self.state()}
            receipt = self.jaw(args["opening_pct"], args.get("force_percent"))
        except ArrivalTimeout as exc:
            self.notify("attention", "夹爪到位未确认", str(exc))
            return {"outcome": "TARGET_NOT_CONFIRMED", "detail": str(exc), **self.state()}
        except (RuntimeError, OSError) as exc:
            self._fault(exc)
            raise
        finally:
            self._command.release()
        return {"receipt": receipt, **self.state()}


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(5)
        try:
            b=self.rfile.readline(MAX_MSG+1)
            if not b.endswith(b"\n") or len(b)>MAX_MSG:raise ValueError("invalid request length")
            data=json.loads(b)
            if not isinstance(data,dict) or not isinstance(data.get("args",{}),dict):raise ValueError("invalid request")
            if not isinstance(data.get("secret"),str) or not secrets.compare_digest(data["secret"],self.server.secret):
                raise ValueError("not authorized")
            result=self.server.session.request(data["name"],data.get("args",{}))
        except (ValueError,KeyError,TypeError,RuntimeError,OSError,TimeoutError) as e:
            result={"error":str(e)}
        if self.server.audit is not None:
            record=dict(time_ns=time.time_ns(), action=(data.get("name") if isinstance(locals().get("data"),dict) else None),
                        arrival=result.get("receipt",{}).get("arrival"),
                        motion=result.get("receipt",{}).get("motion"),
                        outcome=result.get("receipt",{}).get("outcome",result.get("outcome")), error=result.get("error"))
            try:
                with self.server.audit.open("a",encoding="utf-8") as f:f.write(json.dumps(record,ensure_ascii=False)+"\n")
            except OSError:pass
        try:self.wfile.write(json.dumps(result,ensure_ascii=False,allow_nan=False).encode()+b"\n")
        except OSError:pass # Lost acknowledgement is never reissued.


class DirectUnixStreamServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True


def serve_one(session, pointer, cancel, *, audit=None):
    pointer=Path(pointer)
    pointer.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    resolved=pointer.parent
    if resolved.is_symlink() or resolved.stat().st_uid!=os.getuid() or resolved.stat().st_mode&0o077:
        raise RuntimeError("本机会话目录须仅当前用户可访问")
    with tempfile.TemporaryDirectory(prefix="r1-ai-",dir="/tmp") as directory:
        endpoint=str(Path(directory)/"control.sock")
        server_type = DirectUnixStreamServer if isinstance(session, DirectAISession) else socketserver.UnixStreamServer
        with server_type(endpoint,Handler) as server:
            server.secret=secrets.token_urlsafe(32)
            server.session=session
            server.audit=audit
            server.timeout=.2
            os.chmod(endpoint,0o600)
            tmp=pointer.with_name(pointer.name+"."+str(os.getpid()))
            fd=os.open(tmp,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            with os.fdopen(fd,"w") as f:
                json.dump({"socket":endpoint,"secret":server.secret},f)
            os.replace(tmp,pointer)
            try:
                while not cancel() and not session.sealed:
                    if getattr(session.op.arm,"_stop_unconfirmed",None):
                        session.revoke()
                        break
                    server.handle_request()
            finally:
                pointer.unlink(missing_ok=True)
                if isinstance(session, DirectAISession):
                    session.revoke()


from .protection import configured_arm

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=("check","real","direct-check","direct-real"))
    args=ap.parse_args()
    direct = args.mode.startswith("direct-")
    if direct:
        speed_range = DirectSpeedRange.load()
        config = dict(native_importable=is_native_available(),
                      ast_worker_installed=(ASTRA/"astra_camera.py").is_file() and Path(PY).is_file(),
                      wrist_helper_executable=os.access(ROOT/"R1WristCamera", os.X_OK),
                      lease_file_present=CONTROL_LOCK.is_file(), calibration=diagnostics(),
                      mcp_speed_range_percent=[speed_range.minimum_percent, speed_range.maximum_percent],
                      mcp_default_speed_percent=speed_range.default_percent,
                      device_opened=False)
    else:
        from .auto_pick_native import preflight, legacy
        config = preflight()
    if args.mode.endswith("check"):
        say({**config,"mcp_path":"stdio -> private Unix socket -> original native Cartesian",
             "direct_raw_inputs":direct,
             "ai_real_session_opened":False})
        return 0
    if (sys.platform!="darwin" or os.getenv("R1_SIM_ONLY")=="1" or not sys.stdin.isatty() or
        not is_native_available() or not config["ast_worker_installed"] or not config["wrist_helper_executable"]):
        ap.error("真人现场启动需要 Mac 原生驱动及双摄；不回退模拟")
    if direct:
        prompt = "确认旧控制台已断开、现场清空且空爪。输入 ENABLE 启动独立 MCP 并授权原位使能："
        if input(prompt) != "ENABLE":
            return 2
    elif input("退出其他控制台，确认现场、空爪和硬件急停；输入 AI 确认本机受监督会话：")!="AI":
        return 2
    import threading
    cancelled=threading.Event()
    signal.signal(signal.SIGINT,lambda *_:cancelled.set())
    signal.signal(signal.SIGTERM,lambda *_:cancelled.set())
    scene=SharedAstra()
    wrist=UsbWebCamera("arm3","wrist",ROOT/"R1WristCamera","HJ","0c45:636b")
    from concurrent.futures import ThreadPoolExecutor
    def images():
        with ThreadPoolExecutor(max_workers=2) as pool:
            frames={k:pool.submit(camera.get_frame,timeout_s=1.8)
                    for k,camera in (("scene",scene),("wrist",wrist))}
            return {k:v.result() for k,v in frames.items()}
    if direct:
        lock = ControlLease()
    else:
        hw,*_=legacy()
        lock=hw.LeaseLock()
    arm=ArmController(configured_arm(load_config(ROOT/"config"/"profile.yaml").get_arm("arm3")),mock=False)
    op=Operator(arm)
    lock.acquire()
    try:
        arm.connect()
        ai=(DirectAISession(op, images, cancelled.is_set, speed_range=speed_range) if direct
            else AISession(op, images, cancelled.is_set))
        attempts = 0
        while not cancelled.is_set():
            try:
                observation=ai.observe()
                if direct and observation["unavailable"]:
                    raise RuntimeError("缺少相机原始画面："+"、".join(observation["unavailable"]))
                break
            except (RuntimeError,OSError,ValueError) as exc:
                say({"camera":str(exc)})
                if direct:
                    attempts += 1
                    if attempts >= 3:
                        return 2
                elif input("输入 RETRY 重新观察，其他输入退出：")!="RETRY":return 2
        if cancelled.is_set():return 2
        if not direct and input("原位使能后由同一控制器执行。确认现场安全，输入 ENABLE：")!="ENABLE":
            return 2
        if cancelled.is_set():return 2
        say(op.activate())
        audit=Path.home()/"Library/Logs/R1-7A"/("ai-direct-actions.jsonl" if direct else "ai-actions.jsonl")
        audit.parent.mkdir(parents=True,exist_ok=True)
        say({"state":"可用。MCP 客户端现在可接入；Ctrl-C 撤销 AI。" })
        try:
            serve_one(ai,DIRECT_POINTER if direct else POINTER,cancelled.is_set,audit=audit)
        finally:
            if not ai.sealed:say(ai.revoke())
    finally:
        for close in (wrist.close,scene.close):
            try:close()
            except Exception as exc:say({"cleanup_error":str(exc)})
        if arm.is_connected and direct and arm.mode == ControlMode.IDLE:
            arm.disconnect(graceful=False)
        elif arm.is_connected:
            standby(op)
            try:
                say(op.stop())
                say(op.stop_receipt())
            finally:arm.disconnect(graceful=False)
        lock.close()
    return 0


if __name__=="__main__":sys.exit(main())
