#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  check) exec ./启动手动控制.command auto-check;;
  "") ;;
  *) exit 2;;
esac
echo '纯彩色自动抓放｜1 无设备预检　2 真机电池形假件'
read -r -p '> ' choice
case "$choice" in
 1) exec ./启动手动控制.command auto-check;;
 2) exec ./启动手动控制.command auto-battery;;
 *) exit 2;;
esac
