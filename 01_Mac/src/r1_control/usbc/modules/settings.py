"""One immutable application snapshot. JSON files can only tighten A1 limits."""

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[5] / "模块配置"


def knob(value, title, low, high, step, unit=""):
    return field(
        default=value, metadata=dict(title=title, low=low, high=high, step=step, unit=unit)
    )


@dataclass(frozen=True)
class Motion:
    feed_limit: float = knob(5.0, "动作倍率上限", 0.2, 5.0, 0.1, "×")
    insert_limit: float = knob(6.0, "入孔限速", 3.0, 6.0, 0.5, "mm/s")


@dataclass(frozen=True)
class Vision:
    parallel: bool = knob(True, "双摄并行识别", 0, 1, 1)
    wrist_radius_px: float = knob(40.0, "腕部连续帧允许偏移", 10.0, 40.0, 1, "px")


@dataclass(frozen=True)
class Position:
    views: int = knob(9, "拟合视角上限", 3, 9, 1)
    max_rms_px: float = knob(4.0, "重投影误差上限", 1.0, 4.0, 0.25, "px")
    fresh_ms: int = knob(150, "光学校正有效期", 50, 150, 5, "ms")


@dataclass(frozen=True)
class Workflow:
    replan_wait_ms: int = knob(120, "重规划等待", 120, 500, 10, "ms")
    view_wait_ms: int = knob(80, "高位重新取景等待", 80, 500, 10, "ms")
    stop_on_replan: bool = knob(False, "遇到普通重规划请求时停下复核", 0, 1, 1)


@dataclass(frozen=True)
class Settings:
    motion: Motion = Motion()
    vision: Vision = Vision()
    position: Position = Position()
    workflow: Workflow = Workflow()


def schema():
    return {
        group.name: [
            dict(f.metadata, key=f.name, value=f.default, kind=f.type.__name__)
            for f in fields(group.type)
        ]
        for group in fields(Settings)
    }


def unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("字段重复")
    return result


def load(root=ROOT):
    result = {}
    for group in fields(Settings):
        path = root / (group.name + ".json")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
            if type(raw) is not dict or raw.keys() != asdict(group.default).keys():
                raise ValueError("字段缺失或多余")
            for f in fields(group.type):
                v, spec = raw[f.name], f.metadata
                if type(v) is not f.type and not (f.type is float and type(v) is int):
                    raise ValueError(f"{f.name} 类型错误")
                if not spec["low"] <= v <= spec["high"]:
                    raise ValueError(f"{f.name} 超出允许范围")
            result[group.name] = group.type(**raw)
        except (ValueError, OSError) as exc:
            raise ValueError(f"请检查模块配置 {path.name} · {exc}") from exc
    return Settings(**result)


if __name__ == "__main__":
    import sys

    if "--schema" in sys.argv:
        print(json.dumps(schema(), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(asdict(load()), ensure_ascii=False, indent=2))
