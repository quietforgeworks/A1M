#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/01_Mac"
unset R1_CONFIG R1_PREVIEW_PYTHON R1_SDK_DIR
export R1_SIM_ONLY=1 PYTHONDONTWRITEBYTECODE=1
source ./开发环境.sh
if [[ $# == 0 ]]; then
    "$py" -B ../工程管理/compare_controller.py native
    "$py" -B ../工程管理/compare_controller.py robotune
else
    "$py" -B ../工程管理/compare_controller.py "$@"
fi
