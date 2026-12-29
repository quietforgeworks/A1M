"""Camera composition, never controls the robot or opens a source on import."""

from ..camera_input import selection, open_pair, Streams, Sample
from ..camera_profiles import DeviceCalibration
from ...camera_calibration import CameraCalibration


class RawMount:
    active = False
    profile = 0

    def frame(self, cam, frame):
        return frame


class Rig:
    def __init__(self, sources=None, storage=None):
        self.sources = selection() if sources is None else sources
        self.legacy = (
            set(self.sources) == {"scene", "wrist"}
            and self.sources["scene"].uid == "astra"
            and self.sources["wrist"].uid == "hj"
            and all(s.mount == "A1" for s in self.sources.values())
        )
        self.calibration = (
            CameraCalibration() if self.legacy else DeviceCalibration(self.sources, storage)
        )
        self.streams = Streams(list(self.sources.values()))

    def attach(self, tracker):
        if self.legacy:
            optics = self.calibration.active()
            if optics:
                tracker.install_camera_profiles(optics)
        else:
            # Raw colour buffers only, with no A1 wrist registration or target inference.
            tracker.mount = RawMount()
            tracker.install_camera_profiles({}, calibrating=True)

    def register_auxiliary(self, sources):
        """Compose extra wrist/depth roles before starting acquisition."""
        self.streams = Streams([*self.sources.values(), *sources])

    def publish_primary(self, shot):
        # Only materialize packet descriptors when a synchronized consumer exists.
        if len(self.streams.sources) == len(self.sources):
            return
        for role, source in self.sources.items():
            frame = getattr(shot, role, None)
            if frame is not None:
                self.streams.publish(
                    Sample(source, frame.ns, getattr(frame, "generation", 0), frame.image)
                )

    def start(self, root, hw):
        return open_pair(self.sources, root, hw)

    def check(self, action, command):
        if self.legacy:
            return
        if action == "cameraCalibrate":
            if command.get("tour"):
                raise RuntimeError("更换相机后需重新验收外参，暂不支持自动巡拍")
            mode = command.get("mode", "both")
            required = {"scene", "wrist"} if mode == "both" else {mode}
            if not required.issubset(self.sources):
                raise RuntimeError("所选通道未启用，请选择已接入的相机")
        if action in (
            "usbInsert",
            "usbRemove",
            "usbGrasp",
            "ai",
            "initialize",
            "pick",
            "cycle",
            "check",
            "retry",
            "retryHere",
        ):
            raise RuntimeError("该相机组合未验证安装外参和视觉定位，自动任务未启用")

    def preview(self, info):
        if self.legacy or self.calibration.snapshot()["running"]:
            return
        for role in ("scene", "wrist"):
            if role in info:
                info[role], info[role + "Note"] = self.calibration.corrected(role, info[role])
