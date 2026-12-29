#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
app="$HOME/Applications/A1M/01_操作台/R1-7A 工作台 A1M.app"
if [[ "${1:-}" == "--verify" || "${1:-}" == "--ui-review" || "${R1_SIM_ONLY:-}" == "1" || "${R1_SCENE_COLOR:-}" == "detail" ]]; then
    exec "$app/Contents/MacOS/R1Workbench" "$@"
fi
exec /usr/bin/open "$app"
