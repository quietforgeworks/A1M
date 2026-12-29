"""Protection panel file I/O. A preview never writes, migrates or enables defaults."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
from threading import RLock

# Serialize saves and panel observations in this application. Other workbenches
# also edit these files, so compare the input bytes again before each replace.
lock = RLock()


@dataclass(frozen=True)
class Source:
    path: Path
    raw: bytes | None
    values: dict
    error: str = ""


def _bytes(path):
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def inspect(path, defaults, valid, *, ignored=(), exact=False):
    """Return a draft and its independent health flag, retaining valid fields."""
    draft = dict(defaults)
    try:
        raw = _bytes(path)
    except OSError as exc:
        return Source(path, None, draft, f"{path.name} 无法读取（{exc.strerror or type(exc).__name__}）")
    if raw is None:
        return Source(path, None, draft)
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        obj = None
    if not isinstance(obj, dict):
        return Source(path, raw, draft, f"{path.name} 格式损坏")
    for key in ignored:
        obj.pop(key, None)
    invalid = exact and obj.keys() != defaults.keys()
    for key, value in obj.items():
        if key in defaults and valid(key, value):
            draft[key] = value
        else:
            invalid = True
    return Source(path, raw, draft, f"{path.name} 参数缺失、未知或超出范围" if invalid else "")


def _stage(path, payload, suffix):
    # Same-directory writes allow atomic per-file replacement. A permanent
    # corruption backup gets an exclusive name and never overwrites a prior one.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+".",
                                     suffix=suffix, delete=False) as handle:
        result = Path(handle.name)
        try:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            result.unlink(missing_ok=True)
            raise
    return result


def commit(changes, *, repair):
    """Stage both files, verify a matching snapshot, and undo failed installs.

    changes is a sequence of (source, current destination, validated values).
    A legacy source is never replaced, even on explicit repair.
    """
    for source, dest, _ in changes:
        if source.error:
            if source.raw is None:
                raise OSError(source.error+"，无法备份，未写入任何设置")
            if repair is not True:
                raise ValueError(source.error+"，请核对后主动应用保护参数")
    pending = {}
    previous = {}
    installed = []
    payloads = {}
    try:
        for source, dest, values in changes:
            dest.parent.mkdir(parents=True, exist_ok=True)
            payloads[dest] = json.dumps(values, allow_nan=False).encode("utf-8")
            pending[dest] = _stage(dest, payloads[dest], ".tmp")
            if source.path == dest and source.raw is not None:
                previous[dest] = _stage(dest, source.raw, ".rollback")
        for source, dest, _ in changes:
            if _bytes(source.path) != source.raw:
                raise OSError(f"{source.path.name} 已被其他程序修改，请重新读取")
            if source.error:
                _stage(source.path, source.raw, ".damaged.bak")
        for source, dest, _ in changes:
            expected = source.raw if source.path == dest else None
            if _bytes(dest) != expected:
                raise OSError(f"{dest.name} 已被其他程序修改，请重新读取")
            os.replace(pending[dest], dest)
            installed.append(dest)
        for dest in installed:
            if _bytes(dest) != payloads[dest]:
                raise OSError(f"{dest.name} 保存后核验失败")
    except BaseException as exc:
        failed = []
        for dest in reversed(installed):
            try:
                if _bytes(dest) != payloads[dest]:
                    raise OSError("文件已被其他程序修改")
                if dest in previous:
                    os.replace(previous[dest], dest)
                else:
                    dest.unlink(missing_ok=True)
            except OSError:
                # Retain the original bytes for manual recovery instead of
                # deleting them in the cleanup below.
                backup = previous.pop(dest, None)
                failed.append(backup.name if backup else dest.name)
        if failed:
            raise OSError("保护参数回滚未完成，请核查 "+ "、".join(failed)) from exc
        raise
    finally:
        for path in (*pending.values(), *previous.values()):
            path.unlink(missing_ok=True)
