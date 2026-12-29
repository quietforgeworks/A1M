#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/01_Mac"
unset R1_CONFIG R1_SDK_DIR R1_PREVIEW_PYTHON
export R1_SIM_ONLY=1 PYTHONDONTWRITEBYTECODE=1
source ./开发环境.sh
export PYTHONPATH="$PYTHONPATH:$PWD/offline_tests"
"$py" -B ../工程管理/融合滤波/evaluate.py
"$py" -B -m pytest -q --tb=short -p no:cacheprovider offline_tests/test_a1m_fusion.py
"$py" -B ../工程管理/融合滤波/sim.py
"$py" -B ../工程管理/离线优化/dashboard.py
