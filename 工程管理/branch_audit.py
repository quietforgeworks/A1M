"""Scan only the versions selected for this workbench, plus shared Python sources."""

import json, subprocess, collections
from pathlib import Path

src = Path("01_Mac/src/r1_control")
pins = json.loads(Path("模块配置/versions.json").read_text())
com = src / "usbc/components"
active = [f for m, v in pins.items() for f in (com / m / v).rglob("*.py")]
common = [p for p in src.rglob("*.py") if com not in p.parents]
files = active + common
rules = "F401,F811,F821,F823,F841,B012,B015,B016,B018,B023,B025,B031,PLE,PLR1714,PLR1716,SIM101,SIM102,SIM103,SIM107,SIM110,SIM114,SIM116,SIM220,SIM221,SIM222,SIM223,RET505,RET506,RET507,RET508"
r = subprocess.run(
    [
        "01_Mac/.venv/bin/ruff",
        "check",
        "--no-cache",
        "--select",
        rules,
        "--output-format",
        "json",
        *files,
    ],
    capture_output=True,
    text=True,
)
errors = json.loads(r.stdout)


def brief(e):
    p = Path(e["filename"])
    n = e["location"]["row"]
    return f"{p.relative_to(src.resolve())}:{n} {e['code']} {p.read_text().splitlines()[n - 1].strip()[:115]}"


print(
    "启用模块及共享文件",
    len(files),
    "告警",
    len(errors),
    dict(collections.Counter(e["code"] for e in errors)),
)
if __name__ == "__main__":
    for e in errors:
        print(brief(e), e["message"])
    if r.returncode:
        raise SystemExit(r.returncode)
