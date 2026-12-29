#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/../开发环境.sh"
cd "$root"
export MACOSX_DEPLOYMENT_TARGET=15.0
temporary="$(mktemp -d)"
trap 'rm -rf "$temporary"' EXIT
suffix="$("$py" -I -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
include="$("$py" -I -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"
pybind="$("$py" -I -c 'import pybind11; print(pybind11.get_include())')"
clang++ -O2 -std=c++17 -ffp-contract=off -fPIC -shared -undefined dynamic_lookup \
    -I"$include" -I"$pybind" -Icpp/macos/include -Icpp \
    cpp/bindings.cpp cpp/macos/src/MotorProtocol.cpp cpp/macos/src/SerialPort.cpp \
    -framework IOKit -Wl,-install_name,"src/r1_control/_native$suffix" -o "$temporary/_native$suffix"
codesign --force --sign - "$temporary/_native$suffix"
mv "$temporary/_native$suffix" "src/r1_control/_native$suffix"
swiftc -target arm64-apple-macosx15.0 -module-cache-path "$temporary/swift-cache" -swift-version 5 -O native/WristCamera.swift -o "$temporary/R1WristCamera"
codesign --force --sign - "$temporary/R1WristCamera"
mv "$temporary/R1WristCamera" ./R1WristCamera
bash native/build_marker.sh
R1_SIM_ONLY=1 "$py" -B -c 'from r1_control import _native; assert hasattr(_native.NativeArmBus, "capture_tx_ticket") and hasattr(_native.NativeArmBus, "request_stop"); print("Verified:", _native.__file__)'
