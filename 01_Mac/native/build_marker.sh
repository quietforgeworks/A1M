#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
clang++ -std=c++17 -O3 -dynamiclib marker_forecast.cpp -o "$stage/marker_forecast.dylib"
codesign --force --sign - "$stage/marker_forecast.dylib"
mv "$stage/marker_forecast.dylib" ../src/r1_control/marker_forecast.dylib
