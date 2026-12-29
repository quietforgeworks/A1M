#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/01_Mac"
unset R1_CONFIG R1_SDK_DIR R1_CARTESIAN_FRICTION_TRIAL
export PYTHONDONTWRITEBYTECODE=1 R1_SIM_ONLY=1
source ./开发环境.sh
"$py" -B - <<'PY'
import platform,sys,os
from pathlib import Path
import numpy as np
from r1_control import desktop_bridge as d
from r1_control.usbc import VERSIONS
print("已加载组件",dict(VERSIONS))
d.assembly.start()
d.camera_port.Rig()
for key in d.drivers.selections(): d.drivers.bind(key,d.cfg)
assert (Path.cwd()/"R1SelectedCamera").is_file()
from r1_control import _native
from r1_control.rev123 import make_core, BACKEND, SHA
from r1_control.usbc.occupied_global import _load
from r1_control.usbc.geometry_usb import profile
from r1_control.usbc.cartesian import tool_frame
from r1_control.control_lease import CONTROL_LOCK
from r1_control.usbc.removal import RemoveMixin
assert platform.machine()=='arm64' and sys.version_info[:2]==(3,12)
core=make_core(d.cfg)
assert d.cfg.cartesian_backend==BACKEND and issubclass(d.JOBS['usbRemove'],RemoveMixin)
assert {'usbInsert','usbRemove','usbGrasp'}==set(d.JOBS)
from r1_control.initial_pose import INITIAL_DEG
from r1_control.usbc.symmetry import weights
from r1_control.usbc.marker_pitch import PITCHES
from r1_control.usbc.depth_recovery import DepthRecovery
from r1_control.usbc.high_recovery import MeasuredArc
from r1_control.usbc.stroke_posture import _coefficients
from r1_control.usbc.registered_terminal import fit as register_seat
from r1_control.usbc.approach_tracking import grasp_offset
assert [a.shape for a in _coefficients()]==[(35,7),(15,7)]
assert callable(register_seat) and callable(grasp_offset)
assert weights() is not None and len(PITCHES)==4 and len(INITIAL_DEG)==7
assert hasattr(_native.NativeArmBus,'capture_tx_ticket') and hasattr(_native.NativeArmBus,'request_stop')
assert len(_load())==6
from r1_control.usbc.global_motion import load_weights
assert load_weights() is not None and hasattr(core,'enable_native')
info=d.auto.preflight()
for k in ('ast_worker_installed','wrist_helper_executable','legacy_assets'):
    assert info[k],k
assert info['calibration']['integrity']=='OK'
p=core.params()
print('A1M / Robotune rev488',SHA[:12],p['rate_hz'],'Hz  ·  J6',p['lo'][5],p['hi'][5])
print('Kp',p['kp'],'Kd',p['kd'])
print('入口与资源通过 · 双摄、夹取、拔出、高位等待、重插与回限')
print('半折叠工作位 · 编码器角度',INITIAL_DEG)
print('控制锁文件',CONTROL_LOCK,'存在' if CONTROL_LOCK.is_file() else '缺失，请核对原机环境')
print('运行环境',sys.prefix)
print('离线检查通过，未连接相机或机械臂。')
PY
if [[ "${1:-}" == "--tests" ]]; then
    export R1_SIM_ONLY=1
    "$py" -B ../工程管理/regression.py offline_tests/test_a1m_*.py offline_tests/test_usb*.py offline_tests/test_cartesian_micro.py offline_tests/test_rt123_*.py offline_tests/test_r811_*.py offline_tests/test_r812_*.py offline_tests/test_r813_*.py offline_tests/test_r814_*.py offline_tests/test_r815_*.py offline_tests/test_r816_*.py offline_tests/test_dec28_*.py offline_tests/test_r817_*.py offline_tests/test_r818_*.py offline_tests/test_r819_*.py offline_tests/test_r82*.py offline_tests/test_r830_recording_regressions.py offline_tests/test_r832*.py offline_tests/test_r833*.py offline_tests/test_r834*.py offline_tests/test_r101*.py
fi
