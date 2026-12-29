#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
unset R1_CONFIG R1_SDK_DIR R1_PREVIEW_PYTHON
export PYTHONDONTWRITEBYTECODE=1 R1_SIM_ONLY=1
source 01_Mac/开发环境.sh
"$py" -B 工程管理/branch_audit.py
"$py" -B 工程管理/branch_paths.py
"$py" -B 工程管理/modules.py status
"$py" -B -c 'import sys; from pathlib import Path; sys.path.insert(0,"工程管理"); import modules; modules.startup(Path.cwd()); print("常规后端离线启动通过")'
cd 01_Mac
"$py" -B -m pytest -q -p no:cacheprovider --tb=short offline_tests/test_a1m_branches.py offline_tests/test_a1m_legacy_ports.py
