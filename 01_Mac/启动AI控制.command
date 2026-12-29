#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ "${1:-}" == check ]]; then exec ./启动手动控制.command ai-check; fi
printf '%s\n' 'R1 AI 本机控制｜1 无设备预检　2 开启现场 AI 会话'
read -r -p '> ' ch
case "$ch" in
 1) exec ./启动手动控制.command ai-check ;;
 2) exec ./启动手动控制.command ai-real ;;
 *) exit 2 ;;
esac
