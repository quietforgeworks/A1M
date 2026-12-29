#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/开发环境.sh"
mode="${1:-}"
if [[ -z "$mode" ]]; then
  printf '%s\n' 'R1-7A 手动控制｜1 离线演练　2 Mac 真机（现场）　3 驱动和标定预检　4 查看完整标定'
  read -r -p '> ' ch
  case "$ch" in 1) mode=sim;; 2) mode=real;; 3) mode=preflight;; 4) mode=calibration;; *) exit 2;; esac
fi
case "$mode" in
 sim|real|preflight|calibration|auto-check|auto-battery|auto-roll|ai-check|ai-real|ai-mcp|ai-direct-check|ai-direct-real|ai-direct-mcp) ;;
 *) exit 2 ;;
esac
cd "$root"
unset R1_SDK_DIR R1_CONFIG R1_VERIFIED_BUFFERED_ARM3
if [[ "$mode" == sim ]]; then export R1_SIM_ONLY=1; fi
case "$mode" in
 ai-check) exec "$py" -B -m r1_control.ai_supervisor check;;
 ai-real) exec "$py" -B -m r1_control.ai_supervisor real;;
 ai-mcp) shift; exec "$py" -B -m r1_control.ai_mcp_local "$@";;
 ai-direct-check) exec "$py" -B -m r1_control.ai_supervisor direct-check;;
 ai-direct-real) exec "$py" -B -m r1_control.ai_supervisor direct-real;;
 ai-direct-mcp) shift; exec "$py" -B -m r1_control.ai_direct_mcp "$@";;
 auto-check) exec "$py" -B -m r1_control.auto_pick_native preflight;;
 auto-battery) exec "$py" -B -m r1_control.auto_pick_native real --target battery;;
 auto-roll) exec "$py" -B -m r1_control.auto_pick_native real --target roll;;
 *) exec "$py" -B -m r1_control.operator_native "$mode";;
esac
