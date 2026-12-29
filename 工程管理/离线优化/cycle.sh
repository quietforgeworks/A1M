#!/bin/bash
set -euo pipefail
base="$(cd "$(dirname "$0")/../.." && pwd)"
export R1_SIM_ONLY=1 PYTHONDONTWRITEBYTECODE=1
unset R1_CONFIG R1_SDK_DIR R1_PREVIEW_PYTHON
for version in baseline candidate candidate baseline baseline candidate; do
  (
    if [[ $version == baseline ]]; then cd "$base/../A1M_分支复核/01_Mac"; else cd "$base/01_Mac"; fi
    source ./开发环境.sh
    export PYTHONPATH="$PYTHONPATH:$PWD/offline_tests"
    "$py" -B "$base/验证/A1M/benchmark.py" A1M | "$py" -B -c 'import sys,json; print(json.dumps(dict(json.load(sys.stdin),build=sys.argv[1])))' "$version"
  )
done
