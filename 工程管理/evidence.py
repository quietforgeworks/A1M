"""A1 guardrails. Read genuine records, never create a hardware interface."""

from pathlib import Path
import csv, hashlib, os, sys, runpy, json

if os.environ.get("R1_SIM_ONLY") != "1" or not __debug__:
    raise RuntimeError("需要离线模式和完整断言")
root = Path(__file__).resolve().parents[1]
ref = root / "冻结记录"
sys.path.insert(0, str(ref / "脚本"))
import history

history.E = root.parent / "R1-7A_20261228_实机恢复复核" / "证据"
history.D = root / "验证" / "A1M" / "现场复现"
history.D.mkdir(parents=True, exist_ok=True)
from r1_control.rev123 import VERSION


def compare(name):
    result = history.D / (VERSION + "_" + name + ".csv")
    assert result.read_bytes() == (ref / (name + ".csv")).read_bytes(), (
        name + " 与冻结版不一致"
    )
    print(name, "逐字节一致", sum(1 for _ in result.open()) - 1, flush=True)


def table(name):
    with (ref / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return {r["run"]: r for r in csv.DictReader(f)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


runpy.run_path(str(ref / "脚本/motion.py"), run_name="__main__")
compare("运动分段")
compare("实机标定汇总")
expected = table("运行事件简表")
torque = table("现场启动与夹持")
for r, counts, events in history.data():
    key = r["run"]
    old = expected.pop(key)
    prefix = history.E / "usbc" / key
    assert digest(prefix.with_suffix(".jsonl")) == old["source_sha256"]
    assert r["last"] == old["terminal"] and (r["last_phase"] or "") == old["last_phase"]
    for col, source in [
        ("held", "held"),
        ("dispatched", "dispatch"),
        ("receipt", "receipt"),
        ("locked", "grip_locked"),
        ("seat_confirmed", "seat_confirmed"),
        ("released", "released"),
        ("lifted", "lifted"),
    ]:
        assert int(old[col]) == counts[source], (key, col)
    if key in torque:
        row = torque.pop(key)
        assert digest(prefix.with_suffix(".torque.csv")) == row["feedback_sha"]
        assert sum(
            bool(x.get("axial_reference")) for x in events if x["event"] == "dispatch"
        ) == int(row["axial_commands"])
        if row["version"] == "R10.6":
            assert counts["grip_confirmed"] == counts["dispatch"] == 0
missing = {"tasks": sorted(expected), "torque": sorted(torque)}
(history.D / "missing.json").write_text(json.dumps(missing, indent=2))
if expected or torque:
    print(
        "现场记录缺失，继续独立核对录像。缺少任务及反馈",
        len(expected),
        len(torque),
        flush=True,
    )
print(
    "历史任务和夹爪反馈核对完成",
    len(table("运行事件简表")) - len(expected),
    len(table("现场启动与夹持")) - len(torque),
    flush=True,
)
runpy.run_path(str(ref / "脚本/replay.py"), run_name="__main__")
compare("实录逐帧")
compare("实录窗口")
if expected or torque:
    raise SystemExit(
        "历史证据不全，未通过完整性检查。缺项见 验证/A1M/现场复现/missing.json"
    )
print("与冻结 A1 一致。历史未通过项仍然未通过。")
