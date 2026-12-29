#!/bin/bash
# Assemble a single no-overwrite runtime tree for the current Mac.
set -euo pipefail
cd "$(dirname "$0")/.."
destination="$HOME/Applications/A1M"
if [[ -e "$destination" || -L "$destination" ]]; then
    echo "目标已存在，保留原目录"; exit 1
fi
stage="$(mktemp -d "$HOME/Applications/.A1M-stage-XXXXXXXX")"
mkdir -p "$stage/01_Mac" "$stage/工程管理" "$stage/验证"
for file in 01_操作台 模块配置 神经视觉 标定板 许可 离线诊断.html controller_assembly.json 先读我.md 检查实机入口.command 控制器离线对照.command; do
    ditto --noextattr --norsrc "$file" "$stage/$file"
done
for file in 01_Mac/{.venv,assets,config,legacy_engine,src,third_party,相机标定,相机运行时,R1SelectedCamera,R1WristCamera,scene_capture.py,wrist_focus.py,开发环境.sh,图形后台.sh} 工程管理/{compare_controller.py,field_check.py}; do
    ditto --noextattr --norsrc "$file" "$stage/$file"
done
codesign --verify --strict "$stage/01_操作台/R1-7A 工作台 A1M.app"
codesign --verify --strict "$stage/01_Mac/R1WristCamera"
codesign --verify --strict "$stage/01_Mac/R1SelectedCamera"
"$stage/检查实机入口.command"
mv -n "$stage" "$destination"
echo "$destination"
