#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=验证/分支复核/回退演练
mkdir -p "$out"
manage() { python3 -B 工程管理/modules.py "$@"; }
manage status > "$out/版本初始.json"
python3 -c 'import json; assert json.load(open("模块配置/versions.json"))["vision"]=="1.0.3"'
manage switch vision 1.0.0
trap 'manage switch vision 1.0.3' EXIT
manage status > "$out/视觉回退.json"
./复现现场记录.command > "$out/视觉回退实录.log"
manage switch vision 1.0.3
trap - EXIT
manage status > "$out/视觉恢复.json"
cmp "$out/版本初始.json" "$out/视觉恢复.json"
python3 - <<'PY'
import json
from pathlib import Path
d=Path("验证/分支复核/回退演练")
a,b=(json.loads((d/k).read_text()) for k in ("版本初始.json","视觉回退.json"))
for key in a:
    assert [m for m,value in a[key].items() if b[key][m]!=value]==['vision']
print("仅视觉版本发生变化，其他模块的源码与配置摘要未变，恢复后所有模块均一致。")
PY
