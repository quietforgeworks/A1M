"""Run the A1 test list in isolated processes. No global device access."""

import os, sys, subprocess, concurrent.futures, time
from pathlib import Path
import re

root = Path(__file__).resolve().parents[1]
assert os.environ.get("R1_SIM_ONLY") == "1"
assert Path.cwd() == root / "01_Mac"
out = root / "验证" / "A1M" / "分组"
out.mkdir(parents=True, exist_ok=True)
tests = sorted(set(sys.argv[1:]))
assert all(
    Path(test).is_file() and test.startswith("offline_tests/test_") for test in tests
)
heavy = [
    "test_rt123_flow",
    "test_rt123_removal_cycle",
    "test_r816_scenarios_journey",
    "test_r811_state_entry",
    "test_r811_axis_state",
    "test_r813_guard_recovery",
    "test_r827_workflow_audit",
    "test_r824_single_stroke",
]
groups = [[t for t in tests if Path(t).stem == k] for k in heavy]
rest = [t for t in tests if Path(t).stem not in heavy]
groups.extend(rest[i::5] for i in range(5))
assert sorted(sum(groups, [])) == tests


def run(item):
    i, group = item
    path = out / f"{i:02d}.log"
    with path.open("w") as f:
        print(*group, file=f, flush=True)
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "pytest",
                "-q",
                "--tb=short",
                "-p",
                "no:cacheprovider",
                *group,
            ],
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    text = path.read_text()
    last = text.splitlines()[-1]
    print(i, last, flush=True)
    match = re.search(r"(\d+) passed", last)
    return (
        int(match[1]) if not proc.returncode and match and "skipped" not in last else 0
    )


start = time.perf_counter()
with concurrent.futures.ThreadPoolExecutor(
    max_workers=min(6, os.cpu_count() or 2)
) as workers:
    results = list(workers.map(run, enumerate(groups)))
print(
    "checked",
    len(tests),
    "files, passed",
    sum(results),
    "elapsed",
    round(time.perf_counter() - start, 2),
    "s",
)
if not all(results):
    sys.exit(1)
