#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/01_Mac"
unset R1_CONFIG R1_SDK_DIR R1_PREVIEW_PYTHON
export R1_SIM_ONLY=1 PYTHONDONTWRITEBYTECODE=1
source ./开发环境.sh
export PYTHONPATH="$PYTHONPATH:$PWD/offline_tests"
"$py" -B ../工程管理/离线优化/compare.py
"$py" -B ../工程管理/离线优化/reach.py
"$py" -B ../工程管理/离线优化/recovery.py
work="../验证/离线优化"
bash ../工程管理/离线优化/cycle.sh > "$work/cycles.next"
mv "$work/cycles.next" "$work/cycles.jsonl"
"$py" -B ../工程管理/离线优化/dashboard.py
