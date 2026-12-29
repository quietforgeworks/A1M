#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
base="$PWD"
mode="${1:?baseline or candidate}"
case "$mode" in
baseline) source_root="$base/../A1_模块版";;
candidate) source_root="$base";;
*) exit 2;;
esac
archive="$base/../2026-12-21_交付构建/2026-12-21/R8.6"
kinematics="$base/../R17A_R4/下探修订/R5.51/01_Mac/src/r1_control/kinematics.py"
if [[ ! -d "$archive/示教" || ! -f "$kinematics" ]]; then
    # Same read-only test inputs isolated for the first comparison.
    archive="$base/.build/old-9y9KsZAg/baseline"
    kinematics="$archive/../R5.51/01_Mac/src/r1_control/kinematics.py"
fi
[[ -f "$kinematics" && -d "$archive/示教" ]] || { echo "缺少旧任务测试输入"; exit 2; }
mkdir -p "$base/.build"
isolated="$(mktemp -d "$base/.build/old-XXXXXXXX")"
dest="$isolated/$mode"
mkdir -p "$dest" "$isolated/R5.51/01_Mac/src/r1_control"
rsync -a --exclude='/.git/' --exclude='/.build/' --exclude='/01_Mac/.venv/' --exclude='__pycache__/' "$source_root/" "$dest/"
ln -s "$base/01_Mac/.venv" "$dest/01_Mac/.venv"
cp "$kinematics" "$isolated/R5.51/01_Mac/src/r1_control/"
for dataset in 电池摆放核验 真机配置 示教 记号笔预演 性能核验 记号笔摆放核验; do
  cp -R "$archive/$dataset" "$dest/"
done
cd "$dest/01_Mac"
unset R1_CONFIG R1_SDK_DIR R1_PREVIEW_PYTHON
export R1_SIM_ONLY=1 PYTHONDONTWRITEBYTECODE=1
source ./开发环境.sh
export PYTHONPATH="$PYTHONPATH:$PWD/offline_tests"
"$py" -B -m pytest -q -p no:cacheprovider --tb=short offline_tests/test_axes59.py offline_tests/test_cartesian_{sweep,calibration,alignment_friction,friction,robotune}.py offline_tests/test_r6_cartesian_trajectory.py offline_tests/test_battery_*.py offline_tests/test_paper_*.py offline_tests/test_marker_*.py offline_tests/test_pick_handoff.py offline_tests/test_r612_camera_events.py > "$base/验证/分支复核/旧任务-$mode.log" 2>&1
