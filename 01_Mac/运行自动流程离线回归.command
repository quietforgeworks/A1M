#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ "$#" -eq 0 ]]; then set -- offline_tests; fi
exec bash ./离线核验.sh -m pytest -q -p no:cacheprovider "$@"
