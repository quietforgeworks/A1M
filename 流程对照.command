#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/01_Mac"
unset R1_CONFIG R1_PREVIEW_PYTHON R1_SDK_DIR
export R1_SIM_ONLY=1 PYTHONDONTWRITEBYTECODE=1
source ./开发环境.sh
export PYTHONPATH="$PYTHONPATH:$PWD/offline_tests"
"$py" -B ../工程管理/流程优化/compare.py
"$py" -B ../工程管理/流程优化/log_check.py
"$py" -B -m pytest -q -p no:cacheprovider --tb=short offline_tests/test_a1m_reach_flow.py offline_tests/test_a1m_branches.py
