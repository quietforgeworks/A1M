"""Check the actual A1M idle backend and resources. No device commands, lease or stream."""

import json
import os
import subprocess
import threading
from pathlib import Path
from r1_control import desktop_bridge as d
from r1_control.bus import NativeBus
from r1_control.usbc import VERSIONS
from r1_control.usbc.estimation import options
from r1_control.usbc.registry import ROOT

base = ROOT.parents[3]
assert __debug__ and not os.environ.get("R1_SIM_ONLY") == "1", (
    "请在正常环境执行只读入口检查"
)
ready = d.auto.preflight()
assert not ready["device_opened"]
for k in (
    "native_importable",
    "ast_worker_installed",
    "wrist_helper_executable",
    "legacy_assets",
    "lease_file_present",
):
    assert ready[k], k
assert ready["calibration"]["integrity"] == "OK"
assert (d.root / "R1SelectedCamera").is_file()
assert Path(d.cfg.calibration).is_file()
assert set(d.JOBS) == {"usbInsert", "usbRemove", "usbGrasp"}
assert d.camera_port.Rig().legacy
assert (base / "离线诊断.html").is_file()
print("A1M", dict(VERSIONS), "filters", options())
for name in d.drivers.selections():
    cfg, sess = d.drivers.bind(name, d.protection.configured_arm(d.cfg))
    arm = d.drivers.construct(sess, cfg, d.ArmController, mock=False)
    assert (
        not arm.mock
        and arm._bus_factory is NativeBus
        and arm._bus is None
        and not arm.is_connected
    )
    assert (arm._rt is None) == (name == "native")
    print(
        "controller",
        name,
        cfg.cartesian_backend,
        "NativeBus",
        "connected=False",
        "profile",
        sess.profile,
    )
print("configured port", d.cfg.port, "present", d.field.port_present(d.cfg.port))
print("native import, joint calibration, camera bundle, lock file and USB jobs OK")
# Start the same script as the GUI without verification switches, read messages
# and close stdin. Do not even send an empty command.
p = subprocess.Popen(
    ["./图形后台.sh"],
    cwd=d.root,
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    text=True,
)
timer = threading.Timer(25, p.terminate)
timer.start()
seen = set()
try:
    for line in p.stdout:
        row = json.loads(line)
        assert not row.get("hardwareDisabled") and not row.get("sim")
        assert (
            not row.get("sessionActive")
            and not row.get("cameras")
            and not row.get("activeAction")
        )
        if row.get("online"):
            seen.add("online")
        if row.get("code") == "idle":
            seen.add("idle")
        if row.get("microCalibration", {}).get("applied"):
            seen.add("parameters")
        if row.get("heartbeat") and row.get("field", {}).get("native"):
            print("heartbeat", row["field"])
            seen.add("native")
        if len(seen) == 4:
            break
finally:
    p.stdin.close()
    p.wait(timeout=10)
    timer.cancel()
assert len(seen) == 4 and p.returncode == 0, seen
print("常规待机通过。未申请设备锁、打开相机或发送设备指令。未验证真实反馈。")
