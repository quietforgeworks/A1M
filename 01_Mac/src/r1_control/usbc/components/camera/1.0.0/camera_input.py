"""Hardware ports. The A1 projection pipeline consumes only two primary RGB roles."""

from dataclasses import dataclass
from threading import Lock
import json
import time
import cv2 as cv
import numpy as np
from ..usb_web_camera import UsbWebCamera
from ..shared_astra import SharedAstra
from ..legacy_local_transport import CameraBridge
from .registry import PINS


@dataclass(frozen=True)
class Source:
    role: str
    uid: str
    mount: str
    size: tuple
    kind: str = "rgb"

    @property
    def key(self):
        return json.dumps(
            [self.role, self.uid, self.mount, self.kind, *self.size], separators=(",", ":")
        )


@dataclass(frozen=True)
class Sample:
    source: Source
    ns: int
    generation: int
    image: np.ndarray
    depth_unit_m: float | None = None


class Streams:
    """Latest-only auxiliary inputs. No synchronization inferred from arrival order."""

    def __init__(self, sources):
        self.lock = Lock()
        self.sources = {s.role: s for s in sources}
        if len(self.sources) != len(sources):
            raise ValueError("重复相机角色")
        self.latest = {}

    def publish(self, sample):
        s = sample.source
        if s != self.sources.get(s.role) or sample.ns <= 0 or sample.generation < 0:
            raise ValueError("设备或时间戳不匹配")
        if s.kind == "depth":
            if (
                sample.image.dtype not in (np.uint16, np.float32)
                or sample.image.ndim != 2
                or not sample.depth_unit_m
                or not 0 < sample.depth_unit_m <= 1
            ):
                raise ValueError("深度帧须带有效米制比例")
        elif s.kind != "rgb" or sample.image.dtype != np.uint8 or sample.image.shape[2:] != (3,):
            raise ValueError("彩色通道要求 BGR8")
        if sample.image.shape[:2] != tuple(reversed(s.size)):
            raise ValueError("相机画幅改变")
        with self.lock:
            prev = self.latest.get(s.role)
            if prev and (sample.generation < prev.generation or sample.ns <= prev.ns):
                return False
            self.latest[s.role] = sample
            return True

    def synchronized(self, roles, *, now_ns, max_age_ns, max_skew_ns):
        with self.lock:
            group = [self.latest.get(k) for k in roles]
        if not group or any(x is None or not 0 <= now_ns - x.ns <= max_age_ns for x in group):
            return None
        stamps = [x.ns for x in group]
        return tuple(group) if max(stamps) - min(stamps) <= max_skew_ns else None


def selection(path=PINS.parent / "camera.json"):
    data = json.loads(path.read_text())
    if type(data) != dict or set(data) != {"scene", "wrist", "sceneMount", "wristMount"}:
        raise ValueError("相机配置字段不完整")
    result = {}
    for role, default, size in [("scene", "astra", (640, 480)), ("wrist", "hj", (1920, 1080))]:
        uid, mount = data[role], data[role + "Mount"]
        if not isinstance(mount, str) or not mount.strip() or len(mount) > 80:
            raise ValueError("安装位无效")
        if not isinstance(uid, str) or not (
            uid in ("off", default)
            or (uid.startswith("av:") and uid[3:].strip() and len(uid) < 512 and "\0" not in uid)
        ):
            raise ValueError("相机设备标识无效")
        if uid != "off":
            result[role] = Source(role, uid, mount, size)
    if len({s.uid for s in result.values()}) != len(result):
        raise ValueError("不能让同一台相机占用两个位置")
    return result


class SelectedCamera(UsbWebCamera):
    def capture_command(self):
        return [str(self.helper), "--timed-stream", "--device=" + self.device[3:]] + (
            ["--scene"] if self.role == "scene" else []
        )


def open_pair(sources, root, hw):
    from types import SimpleNamespace

    def device(role):
        s = sources.get(role)
        if s is None:
            return None
        if s.uid == "astra":
            return SharedAstra(rgb_only=True)
        if s.uid == "hj":
            return UsbWebCamera("arm3", "wrist", root / "R1WristCamera", "HJ", "0c45:636b")
        return SelectedCamera(role, role, root / "R1SelectedCamera", role, s.uid)

    scene, wrist = device("scene"), device("wrist")

    class Cameras(hw.Cameras):
        def _scene(self):
            if scene is None:
                return
            if not isinstance(scene, SelectedCamera):
                return super()._scene()
            seq = 0
            while not self.shutdown.is_set():
                try:
                    packet = scene.get_timed_frame(timeout_s=1.0)
                    if packet is None:
                        raise ValueError("等待全局相机")
                    data, ns = packet
                    image = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
                    if (
                        image is None
                        or image.shape != (480, 640, 3)
                        or ns is None
                        or not 0 <= time.monotonic_ns() - ns < 220_000_000
                    ):
                        raise ValueError("全局画幅或时间戳不符")
                    with self.changed:
                        seq += 1
                        self.pair = hw.Pair(
                            self.epoch, seq, ns, image, None, {"source": scene.device}
                        )
                        self.global_note = ""
                        self.changed.notify_all()
                except (ValueError, cv.error, OSError) as e:
                    with self.changed:
                        self.pair = None
                        self.global_note = str(e)
                        self.changed.notify_all()
                    self.shutdown.wait(0.08)

        def _wrist(self):
            if wrist is not None:
                super()._wrist()

    return scene, wrist, Cameras(SimpleNamespace(http=CameraBridge(scene, wrist)), rgb_only=True)
