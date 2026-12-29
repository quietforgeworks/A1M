"""Intrinsics are keyed by one physical source, never by its enumeration order."""

import json
from pathlib import Path
from copy import deepcopy
import cv2 as cv
import numpy as np
from ..camera_calibration import CameraCalibration, _atomic_json, _check_bundle


class DeviceCalibration(CameraCalibration):
    def __init__(self, sources, directory=None):
        self.sources = sources
        base = (
            Path(directory)
            if directory
            else Path.home() / "Library/Application Support/R1-7A/CameraInputs"
        )
        super().__init__(base / "sessions")
        self.path = base / "devices.json"
        self.maps = {}
        self._index = self._read_index()
        self._bundle.update(active={}, previous=None, tablePose=None, previousTable=None)
        last = self._index.get("last", {})
        for role, source in sources.items():
            entry = self._index["devices"].get(source.key)
            if not entry:
                continue
            if entry["binding"] != json.loads(source.key):
                raise ValueError("相机标定身份不符")
            p = entry["profile"]
            if tuple(p["size"]) != source.size or p["mount"] != 0:
                raise ValueError("相机画幅或安装位不符")
            self._bundle["active"][role] = p
        if last.get("keys") == self.keys() and "previous" in last:
            self._bundle["previous"] = last["previous"]
        self._bundle["savedAt"] = max(
            (p.get("savedAt", "") for p in self.active().values()), default=""
        )
        _check_bundle(self._bundle)
        self._status = self._idle("idle", "按设备和安装位匹配，仅用于相机预览和内参标定")

    def keys(self):
        return {role: s.key for role, s in self.sources.items()}

    def _read_index(self):
        if not self.path.exists():
            return {"schema": 1, "devices": {}}
        index = json.loads(self.path.read_text())
        if index.get("schema") != 1 or type(index.get("devices")) is not dict:
            raise ValueError("设备标定索引无效")
        return index

    def _idle(self, state, message):
        status = super()._idle(state, message)
        for role in ("scene", "wrist"):
            if role not in self.sources or role not in self._bundle["active"]:
                status[role].update(
                    source="none",
                    sourceLabel="未标定" if role in self.sources else "未启用",
                    calibrated=False,
                )
        return status

    def _save_current(self, bundle):
        _check_bundle(bundle)
        if self._read_index() != self._index:
            raise ValueError("设备标定已变化，请重启后重试")
        data = deepcopy(self._index)
        for role, src in self.sources.items():
            p = bundle["active"].get(role)
            if p is None:
                data["devices"].pop(src.key, None)
            else:
                if tuple(p["size"]) != src.size or p["mount"] != 0:
                    raise ValueError("采集画幅与设备绑定不符")
                data["devices"][src.key] = dict(binding=json.loads(src.key), profile=p)
        data["last"] = dict(keys=self.keys(), previous=bundle.get("previous"))
        _atomic_json(self.path, data)
        self._index = data
        self.maps = {}

    def corrected(self, role, image):
        with self._guard:
            p = self._bundle["active"].get(role)
            if not p:
                return image, "未标定 · 原始画面"
            if tuple(p["size"]) != image.shape[1::-1]:
                return image, "画幅不符 · 未加载标定"
            if role not in self.maps:
                k = np.array(p["K"], float)
                self.maps[role] = cv.initUndistortRectifyMap(
                    k, np.array(p["D"], float), None, k, tuple(p["size"]), cv.CV_16SC2
                )
            maps = self.maps[role]
        return cv.remap(image, *maps, cv.INTER_LINEAR), "已匹配本机内参 · 仅预览"

    def _commit(self, models, status, check, *, table=None):
        # A moving board estimates optics only. No existing transform can
        # be promoted to a hand-eye calibration for a replacement device.
        for name, p in models.items():
            if name not in self.sources or tuple(p["size"]) != self.sources[name].size:
                raise ValueError("设备与采集画幅不匹配，未写入")
            p["binding"] = self.sources[name].key
        super()._commit(models, status, check, table=table)
        status.update(message="内参和畸变已按设备保存，尚未验证安装外参")

    def _prior(self, *args):
        raise ValueError("更换设备后不能沿用 A1 外参")

    def restore(self):
        super().restore()
        self._status = self._idle("restored", "已恢复本组设备的上一份标定")
        return self.snapshot()
