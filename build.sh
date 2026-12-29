#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
app="01_操作台/R1-7A 工作台 A1M.app"
temporary="$(mktemp -d)"
trap 'rm -rf "$temporary"' EXIT
stage="$temporary/R1-7A 工作台 A1M.app"
mkdir -p "$stage/Contents/MacOS" "$stage/Contents/Resources/Geometry" .build/swift-cache-a1
cp -X 01_Mac/legacy_engine/assets/model3d.json 01_Mac/legacy_engine/assets/meshes.bin "$stage/Contents/Resources/Geometry/"
plutil -lint 01_Mac/native/Workbench.Info.plist
cp -X 01_Mac/native/Workbench.Info.plist "$stage/Contents/Info.plist"
swiftc -O -target arm64-apple-macosx15.0 -module-cache-path "$PWD/.build/swift-cache-a1" 01_Mac/native/SelectedCamera.swift -o "$temporary/R1SelectedCamera"
codesign --force --sign - "$temporary/R1SelectedCamera"
cp -X "$temporary/R1SelectedCamera" 01_Mac/R1SelectedCamera
clang++ -std=c++17 -O3 -target arm64-apple-macosx15.0 -c ui/ModelRenderer.cpp -o "$temporary/model.o"
swiftc -O -whole-module-optimization -target arm64-apple-macosx15.0 -swift-version 5 -module-cache-path "$PWD/.build/swift-cache-a1" -parse-as-library \
  "$temporary/model.o" -Xlinker -lc++ ui/ModelRenderer.swift ui/Main.swift ui/Station.swift ui/CameraFeed.swift ui/Preferences.swift ui/ExitFlow.swift \
  ui/WindowCommands.swift ui/Desktop.swift ui/Inspector.swift ui/Monitor.swift ui/Surfaces.swift \
  ui/FieldCheck.swift ui/CameraSources.swift ui/ModuleEditor.swift ui/SettingsView.swift ui/SelfCheck.swift ui/ControllerSwitcher.swift ui/ModelViewpoint.swift \
  ui/LineState.swift ui/LineWorkspace.swift ui/LineCheck.swift ui/CameraCalibration.swift \
  ui/CameraCalibrationCheck.swift -o "$stage/Contents/MacOS/R1Workbench"
codesign --force --sign - "$stage"
codesign --verify --strict "$stage"
mkdir -p "$(dirname "$app")"
ditto --noextattr --norsrc "$stage" "$app"
# Finder can attach a folder marker while ditto is still finalizing a bundle.
# Only remove this marker on this generated bundle. Never disable verification.
for attempt in 1 2; do
    if xattr -p com.apple.FinderInfo "$app" >/dev/null 2>&1; then xattr -d com.apple.FinderInfo "$app"; fi
    if codesign --verify --strict "$PWD/$app"; then exit 0; fi
done
exit 1
