#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/01_Mac"
source ./开发环境.sh
"$py" -B - <<'PY'
from r1_control.control_lease import CONTROL_LOCK
p=CONTROL_LOCK
p.parent.mkdir(parents=True,exist_ok=True)
if p.is_symlink():raise SystemExit('共享锁路径为链接，请核对路径。')
try:
    with p.open('xb'):pass
    print('已创建控制锁',p)
except FileExistsError:
    if not p.is_file():raise SystemExit('控制锁路径不是普通文件。')
    print('控制锁已存在，保持原样',p)
PY
