"""Resolve pinned source directories once per process, never during a task."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PINS = ROOT.parents[3] / "模块配置" / "versions.json"
OWNERS = {
    "camera": {"camera_input","camera_profiles"},
    "drivers": {"controller_bank"},
    "motion": {"cartesian"},
    "vision": {"vision", "tracking", "grip_pose"},
    "position": {"alignment", "relative_servo"},
    "workflow": {"tasks", "removal", "cartesian_guidance"},
}


def location(name, version):
    if (
        name not in OWNERS
        or not isinstance(version, str)
        or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version)
    ):
        raise ValueError(f"模块或版本号错误 {name}/{version}")
    directory = ROOT / "components" / name / version
    if directory.resolve() != directory:
        raise ValueError("不接受外部模块路径")
    return directory


def validate(pins):
    if type(pins) is not dict or pins.keys() != OWNERS.keys():
        raise ValueError("模块清单不完整")
    paths = []
    for key, expected in OWNERS.items():
        path = location(key, pins[key])
        meta = json.loads((path / "module.json").read_text())
        if meta != dict(name=key, version=pins[key], api=1):
            raise ValueError(f"{key} 版本或接口不匹配")
        for d, names in [(path, expected), (path / "api", {key})]:
            if {p.stem for p in d.glob("*.py")} != names or any(
                p.is_symlink() or (p.is_dir() and p.name not in {"api", "__pycache__"})
                for p in d.iterdir()
            ):
                raise ValueError(f"{d} 模块文件与清单不符")
        for name in expected:
            if (ROOT / (name + ".py")).exists():
                raise ValueError(f"重复实现 {name}")
        paths.append(path)
    return tuple(paths)


def read():
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("重复模块")
        return dict(pairs)

    return json.loads(PINS.read_text(), object_pairs_hook=unique)
