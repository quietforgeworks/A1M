"""Motion backend adapters. Offline parameter experiments never obtain a transport."""

from dataclasses import dataclass
from hashlib import sha256
import json, math, re
import numpy as np
import yaml
from .. import rev123
from .registry import PINS
from .modules.settings import unique

PROFILES = PINS.parent / "控制器"


class Backend:
    @staticmethod
    def construct(config, factory, *, mock):
        return factory(config, mock=mock)


class Native(Backend):
    keys = ("kp", "kd", "gravity_ratio")

    @staticmethod
    def configure(arm):
        return arm.model_copy(
            update={
                "cartesian_backend": "legacy",
                "cartesian_alignment_friction": True,
                "cartesian_friction_trial": False,
            }
        )

    @staticmethod
    def reference(arm):
        return dict(kp=arm.arm_kp, kd=arm.arm_kd, gravity_ratio=arm.gravity_comp_scale)

    @staticmethod
    def offline(arm, p):
        configured = Native.configure(arm).model_copy(
            update=dict(arm_kp=p["kp"], arm_kd=p["kd"], gravity_comp_scale=p["gravity_ratio"])
        )
        # Only the PD terms, not the drive's gravity/friction or physical response.
        return dict(
            kp=configured.arm_kp,
            kd=configured.arm_kd,
            gravity_ratio=configured.gravity_comp_scale,
            pd_nm=(
                np.asarray(configured.arm_kp) * 0.001 - np.asarray(configured.arm_kd) * 0.01
            ).tolist(),
        )


class Robotune(Backend):
    keys = ("kp", "kd", "ki", "gravity_ratio", "inertia_ff_ratio", "friction_ff_ratio")

    @staticmethod
    def configure(arm):
        if arm.cartesian_backend != rev123.BACKEND:
            raise ValueError("Robotune 后端不匹配")
        return arm

    @classmethod
    def reference(cls, arm):
        _, best = rev123.configuration(arm)
        return {k: best["control"][k] for k in cls.keys}

    @staticmethod
    def offline(arm, p):
        (doc, model, root), _ = rev123.configuration(arm)
        cfg = yaml.safe_load(doc)
        cfg["control"].update(p)
        core = rev123._robotune_rt.Core(yaml.safe_dump(cfg), model, root)
        effective = core.params()
        for key, value in p.items():
            if not np.array_equal(value, effective[key]):
                raise ValueError("控制器未采用 " + key)
        q = np.radians([5.8, 112.0, 11.87, 89.27, -94.66, 27.59, -66.09])
        fb = np.zeros((7, 10))
        fb[:, 0] = q
        fb[:, 4] = 1
        fb[:, 9] = 48
        core.reset(q, False, False, False)
        cmd = core.step(
            fb,
            np.stack([q, np.full(7, 0.01), np.zeros(7)]),
            0.0,
            rev123.DT,
            True,
            False,
            rev123.EMPTY,
        )
        if not np.isfinite(cmd).all():
            raise ValueError("非有限控制输出")
        return dict(**p, feedforward_nm=cmd[:, 2].tolist())


# Install new adapters here with an explicit hardware configuration and offline evaluator.
ADAPTERS = {"native": Native, "robotune": Robotune}


def read_profile(name, version, root=PROFILES):
    if name not in ADAPTERS or not re.fullmatch("[A-Za-z0-9_-]{1,48}", version):
        raise ValueError("控制器或参数集名称无效")
    path = root / name / (version + ".json")
    raw = path.read_bytes()
    doc = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(doc, dict) or set(doc) != {"driver", "parameters"} or doc["driver"] != name:
        raise ValueError("控制器与参数集不匹配")
    p = doc["parameters"]
    if type(p) != dict or set(p) != set(ADAPTERS[name].keys):
        raise ValueError("参数字段不匹配")
    for key, value in p.items():
        if key in ("kp", "kd"):
            if type(value) != list or len(value) != 7:
                raise ValueError("需要七轴增益")
            numbers = value
        else:
            numbers = [value]
        if not all(
            type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1000 for x in numbers
        ):
            raise ValueError("离线参数无效 " + key)
    return p, sha256(raw).hexdigest()


@dataclass(frozen=True)
class Session:
    name: str
    profile: str
    digest: str
    feed_limit: float
    insert_limit: float


def bind(name, arm, path=PINS.parent / "drivers.json"):
    profiles = json.loads(path.read_text(), object_pairs_hook=unique)
    if type(profiles) != dict or set(profiles) != set(ADAPTERS) or name not in ADAPTERS:
        raise ValueError("控制器清单不匹配")
    row = profiles[name]
    if type(row) != dict or set(row) != {"profile", "feed_limit", "insert_limit"}:
        raise ValueError("控制器配置不完整")
    for key, lo, hi in [("feed_limit", 0.2, 5.0), ("insert_limit", 3.0, 6.0)]:
        v = row[key]
        if type(v) not in (float, int) or not lo <= v <= hi:
            raise ValueError("控制器限速超出 A1 范围")
    driver = ADAPTERS[name]
    p, digest = read_profile(name, row["profile"], path.parent / "控制器")
    if row["profile"] != "A1" or p != driver.reference(arm):
        raise ValueError("实机只加载已核对的 A1 原值，候选请先做离线对照")
    return driver.configure(arm), Session(
        name, row["profile"], digest, row["feed_limit"], row["insert_limit"]
    )
