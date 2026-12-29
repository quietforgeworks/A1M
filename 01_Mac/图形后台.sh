#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/开发环境.sh"
cd "$root"
unset R1_SDK_DIR R1_CONFIG R1_VERIFIED_BUFFERED_ARM3
# Normal launch starts idle. Explicit diagnostics and inherited restrictions
# always stay device-disabled, including direct launches of this script.
if [[ "${R1_SIM_ONLY:-}" == "1" || "${1:-}" == "--no-device-check" ]]; then
    export R1_SIM_ONLY=1
    set -- --no-device-check
fi
exec "$py" -B -u -m r1_control.desktop_bridge "$@"
