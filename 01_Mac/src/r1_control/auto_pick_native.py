"""One attended job, using the existing 1.0.5 workflow and native phase writer."""
from argparse import ArgumentParser
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import sys
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace

from .bus import is_native_available
from .camera_calibration import diagnostics, PINNED
from .config import load_config, repo_root
from .controller import ArmController
from .legacy_local_transport import InProcessArm,CameraBridge
from .operator_native import Operator,standby
from .shared_astra import SharedAstra, ASTRA, PY
from .usb_web_camera import UsbWebCamera

ROOT=repo_root()


def legacy():
    # Pin the very files consumed by the legacy planner, not only the
    # duplicate human-readable copies in the package.
    diagnostics(root=ROOT/"legacy_engine"/"assets")
    diagnostics()
    sys.path.insert(0,str(ROOT/"legacy_engine"))
    import hardware
    from motion import Journal
    from .legacy_cart_motion import CartesianMotion
    from workflow import JobFlow
    return hardware,CartesianMotion,Journal,JobFlow


def preflight():
    camera_helper=ROOT/"R1WristCamera"
    hw,*_=legacy()
    cfg=configured_arm(load_config(ROOT/"config"/"profile.yaml").get_arm("arm3"))
    cal=diagnostics()
    cal["auto_pick_uses_bundle"]=True
    return {"mode":"preflight_no_device","execution":"native_cartesian_direct_or_up_to_3_targets",
            "joint_limits_config":{"max_speed_rad_s":cfg.max_joint_speed_rad_s,"max_temperature_c":cfg.max_temperature_c},
            "uses_legacy_calibration_for_vision":True,"native_importable":is_native_available(),
            "ast_worker_installed":(ASTRA/"astra_camera.py").is_file() and Path(PY).is_file(),
            "wrist_helper_executable":os.access(camera_helper,os.X_OK),
            "lease_file_present":hw.LOCK.is_file(),
            "legacy_assets":all((ROOT/"legacy_engine"/"assets"/s).is_file()
                                for s in [*PINNED,"model3d.json","meshes.bin"]),
            "calibration":cal,
            "device_opened":False}


def logline(o):
    print(json.dumps(o,ensure_ascii=False),flush=True)


def execute_cycle(flow, retry):
    from workflow import BatteryReturned,Returned,VisionLoss
    # Only a confirmed empty return, or an observation failure at the
    # original pose before any motion, may offer a new acquisition.
    while True:
        try:
            flow.prepare()
        except VisionLoss as exc:
            if flow.position=="park" and not flow.contact and retry(str(exc)):continue
            raise
        try:
            return flow.grasp()
        except BatteryReturned:
            raise
        except Returned as exc:
            if flow.position=="park" and not flow.contact and retry(str(exc)):continue
            raise


def run_one(arm, fake=False, target="battery", feed=2., camera_sources=None, logdir=None):
    hardware,Motion,Journal,JobFlow=legacy()
    if fake:
        if camera_sources is None or not arm.mock:raise RuntimeError("离线入口只允许独立模拟总线和相机")
    elif arm.mock or camera_sources is not None:raise RuntimeError("REAL 不回退模拟")
    if not fake and target!="battery":raise ValueError("纯彩色版只支持电池自动抓放")
    scene,wrist=camera_sources or (SharedAstra(),UsbWebCamera("arm3","wrist",ROOT/"R1WristCamera","HJ","0c45:636b"))
    cameras=hardware.Cameras(SimpleNamespace(http=CameraBridge(scene,wrist)),rgb_only=not fake)
    arm_io=InProcessArm(arm)
    cancel=Event()
    previous=signal.getsignal(signal.SIGINT)
    if not fake:
        # First Ctrl-C cancels the job through the existing tag cancellation;
        # it never commands the gripper open or disables a held object.
        signal.signal(signal.SIGINT,lambda *unused:cancel.set())
    folder=(Path.home()/"Library/Logs/R1-7A/auto_pick" if logdir is None else Path(logdir))/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    journal=Journal(folder)
    journal.note("request",action="pick",target=target,feed=feed,mock=fake,
                 execution="native_cartesian_direct_or_up_to_3_targets")
    worker=None
    flow=None
    status=1
    prior="begin"
    def phase(code,title,detail="",progress=0.):
        nonlocal prior
        if prior!=code:
            prior=code
            logline({"phase":code,"label":title,"detail":detail})
    try:
        if not fake:
            zs=arm.state_dict()
            if (zs["name"]!="arm3" or zs["side"]!="right" or zs["mock"] or
                zs["port"]!=hardware.PORT or not zs["enabled"] or zs["base_yaw_deg"]!=90
                or zs["stream_ab"]!="B3" or zs["stream_cap"]>1.5000001
                or zs["velocity_limits"]!=(arm.config.max_joint_speed_rad_s,)*2
                or hardware.diff(zs["limits"]["lower_deg"],hardware.LOW)>=.015
                or hardware.diff(zs["limits"]["upper_deg"],hardware.HIGH)>=.015):
                raise RuntimeError("原控制台的右臂、串口、坐标或限位配置不匹配")
        cameras.start()
        deadline=monotonic()+12
        while not cameras.wrist_now() or not cameras.pair_now():
            if cancel.is_set() or monotonic()>=deadline:raise RuntimeError("没有拿到双摄新鲜帧；机械臂未连接")
            sleep(.05)
        if cancel.is_set():raise hardware.StopRequest("已取消连接")
        arm.connect()
        phase("connected","已连接；检查初始反馈")
        with arm_io.lease():
            motion=Motion(arm_io,cameras,cancel,feed,journal,phase,lambda _a:None,target)
            if not fake:
                from .preview_worker import Planner
                worker=Planner()
                motion.planner_worker=worker
            flow=JobFlow(motion,phase)
            flow.initialize()
            def retry(reason):
                journal.note("relocalization_offered",reason=reason)
                if fake or cancel.is_set():return False
                print(reason,flush=True)
                answer=input("原位空爪。输入 RETRY 重新定位并重新规划，其他输入退出本轮：")
                if cancel.is_set() or answer.strip().upper()!="RETRY":return False
                motion.poll()
                flow.task=flow.before=flow.last_pair=None
                motion.set_task_geometry(None)
                journal.note("relocalization_requested")
                return True
            done=execute_cycle(flow,retry)
            while not fake and not done and not cancel.is_set():
                choice=input("已松爪回位，入桶证据不足。输入 CHECK 仅重新观察，其他输入退出：")
                if choice.strip().upper()!="CHECK" or cancel.is_set():break
                done=flow.check_deposit()
            journal.note("result",visual_candidate=bool(done),physical_acceptance=False)
        logline({"outcome":"PARKED_THREE_VISUAL_CANDIDATES" if done else "RELEASED_PARKED_DEPOSIT_UNCONFIRMED",
                 "physical_acceptance":False if fake else "operator_review",
                 "stop_or_release_not_replayed":True})
        status=0 if done else 2
    except Exception as e:
        journal.note("interruption",reason=str(e),location=getattr(flow,"position","unstarted"))
        logline({"outcome":"INCOMPLETE","phase":getattr(flow,"position","unstarted"),"message":str(e)})
    finally:
        try:
            if worker:worker.close()
            arm_io.seal()
        finally:
            for close in (cameras.close,scene.close,wrist.close,journal.close):
                try:close()
                except Exception as exc:logline({"cleanup_error":str(exc)})
        if arm.is_connected:
            op=Operator(arm)
            if not fake:
                standby(op,logline)
            try:
                logline(op.stop())
                logline(op.stop_receipt())
            finally:
                arm.disconnect(graceful=False)
    if not fake:signal.signal(signal.SIGINT,previous)
    return status


from .protection import configured_arm

def main():
    ap=ArgumentParser()
    ap.add_argument("mode",choices=("preflight","real"))
    ap.add_argument("--target",choices=("battery","roll"),default="battery")
    ap.add_argument("--speed",type=float,default=2.0)
    args=ap.parse_args()
    if not 0.2<=args.speed<=5:ap.error("流程倍率须在 0.2–5")
    check=preflight()
    if args.mode=="preflight": logline(check);return 0
    if (os.getenv("R1_SIM_ONLY")=="1" or sys.platform!="darwin" or
        not (sys.stdin.isatty() and sys.stdout.isatty()) or not all(check[k] for k in
        ("native_importable","ast_worker_installed","wrist_helper_executable","legacy_assets"))):
        ap.error("需要 Mac 本机终端、原生驱动和双摄助手，不能回退到仿真")
    if input("真实自动抓放现场验收：旧控制台已退出，双摄和台面与标定一致，起姿可观察且空爪。输入 PICK 开始：")!="PICK":
        return 2
    # Coordinates are sent via native Cartesian targets only. No buffered
    # joint opt-in and no workarounds for a failed branch check.
    os.environ.pop("R1_VERIFIED_BUFFERED_ARM3",None)
    os.environ["R1_STREAM_AB"]="B"
    hw,*_=legacy()
    original=hw.LeaseLock()
    original.acquire()
    try:
        cfg=configured_arm(load_config(ROOT/"config"/"profile.yaml").get_arm("arm3"))
        return run_one(ArmController(cfg,mock=False),target=args.target,feed=args.speed)
    finally:
        original.close()


if __name__=="__main__":
    sys.exit(main())
