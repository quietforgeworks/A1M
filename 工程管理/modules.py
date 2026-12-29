"""Versioned module changes for the development copy. No hardware commands."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "01_Mac/src/r1_control/usbc"))
import registry as reg


def atomic(path, obj):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def digests(pins):
    result = {}
    for name, v in pins.items():
        h = hashlib.sha256()
        folder = reg.location(name, v)
        for file in sorted(folder.rglob("*")):
            if file.is_file() and file.suffix in (".py", ".json", ".cpp", ".dylib", ".sh"):
                h.update(str(file.relative_to(folder)).encode())
                h.update(file.read_bytes())
        h.update((reg.PINS.parent / (name + ".json")).read_bytes())
        if name == "drivers":
            for p in sorted((reg.PINS.parent / "控制器").glob("*/A1.json")):
                h.update(p.read_bytes())
            h.update((BASE / "controller_assembly.json").read_bytes())
        result[name] = h.hexdigest()
    return result


def startup(directory):
    env = dict(os.environ, R1_SIM_ONLY="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("R1_PREVIEW_PYTHON", None)
    r = subprocess.run(
        ["./图形后台.sh"],
        cwd=directory / "01_Mac",
        env=env,
        input="",
        capture_output=True,
        timeout=40,
        text=True,
        check=True,
    )
    packets = [json.loads(line) for line in r.stdout.splitlines()]
    if (
        not any(p.get("online") for p in packets)
        or not any(p.get("code") == "idle" for p in packets)
        or not any(p.get("microCalibration", {}).get("applied") for p in packets)
        or "Traceback" in r.stderr
    ):
        raise RuntimeError("常规后端未正常到达未连接待机状态")


def check(pins):
    reg.validate(pins)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        mac = root / "01_Mac"
        mac.mkdir()
        # Isolate the package, configuration and import resolution. Link only
        # the existing local runtime and read-only inputs used by idle startup.
        for src in (BASE / "01_Mac").iterdir():
            if src.name == "src":
                shutil.copytree(
                    src,
                    mac / "src",
                    symlinks=True,
                    ignore=shutil.ignore_patterns("__pycache__"),
                )
            elif src.name in ("config", "相机标定"):
                shutil.copytree(src, mac / src.name, symlinks=True)
            else:
                if src.name == "图形后台.sh" or src.name == "开发环境.sh":
                    shutil.copy2(src, mac / src.name)
                else:
                    (mac / src.name).symlink_to(src)
        for name in ("controller_assembly.json", "神经视觉", "标定板"):
            (root / name).symlink_to(BASE / name)
        shutil.copytree(reg.PINS.parent, root / "模块配置")
        atomic(root / "模块配置/versions.json", pins)
        startup(root)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("op", choices=["status", "fork", "check", "switch"])
    parser.add_argument("name", nargs="?", choices=reg.OWNERS)
    parser.add_argument("version", nargs="?")
    args = parser.parse_args()
    if args.op != "status" and not (args.name and args.version):
        parser.error("需要模块和版本号")
    with Path(__file__).open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pins = reg.read()
        if args.op == "status":
            reg.validate(pins)
            print(json.dumps(dict(versions=pins, sha256=digests(pins)), indent=2))
            return
        name = args.name
        target = reg.location(name, args.version)
        candidate = {**pins, name: args.version}
        if args.op == "fork":
            reg.validate(pins)
            shutil.copytree(
                reg.location(name, pins[name]),
                target,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            atomic(target / "module.json", dict(name=name, version=args.version, api=1))
            print("仅创建源码副本，未激活", target)
            return
        check(candidate)
        print("独立临时目录启动通过", candidate)
        if args.op == "switch" and candidate != pins:
            if pins != reg.read():
                raise RuntimeError("清单已变化，取消切换")
            previous = reg.PINS.with_name("previous.json")
            atomic(previous, pins)
            atomic(reg.PINS, candidate)
            try:
                startup(BASE)
            except BaseException:
                atomic(reg.PINS, pins)
                raise
            print("仅切换开发版，下次启动生效", name, pins[name], "→", args.version)


if __name__ == "__main__":
    main()
