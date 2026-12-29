#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export R1_SCENE_COLOR=detail
exec ./打开A1M.command "$@"
