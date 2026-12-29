#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/开发环境.sh"
cd "$root"
export R1_SIM_ONLY=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
exec "$py" -B "$@"
