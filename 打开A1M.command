#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec "./01_操作台/R1-7A 工作台 A1M 离线.app/Contents/MacOS/R1Workbench" "$@"
