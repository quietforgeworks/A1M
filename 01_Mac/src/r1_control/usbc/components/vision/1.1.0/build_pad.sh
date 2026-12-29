#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
clang++ -std=c++17 -O3 -ffp-contract=off -dynamiclib pad_columns.cpp -o pad_columns.dylib
codesign --force --sign - pad_columns.dylib
codesign --verify --strict pad_columns.dylib
