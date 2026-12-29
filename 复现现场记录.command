#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/01_Mac"
unset R1_CONFIG R1_SDK_DIR R1_PREVIEW_PYTHON
export PYTHONDONTWRITEBYTECODE=1 R1_SIM_ONLY=1
source ./开发环境.sh
exec "$py" -B ../工程管理/evidence.py
