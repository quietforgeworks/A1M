"""Build the in-process Robotune controller for the Mac workbench, without any I/O transport."""
import concurrent.futures as futures
import hashlib
import os
from pathlib import Path
import subprocess
import sysconfig
import sys
import pybind11

root = Path(__file__).resolve().parents[1]
src = root / 'third_party/robotune'
out = root.parent / '.build/robotune'
deps = Path(os.getenv("R1_RT_DEPS", root.parent / '开发/编译依赖/windows/vendor/deps'))
out.mkdir(exist_ok=True,parents=True)
(out/'robotune').mkdir(exist_ok=True)
if not (deps/'lib/libyaml-cpp.a').is_file() and not (deps.parent/'yaml-cpp-0.8.0/src').is_dir():
    sys.exit("未找到 yaml-cpp 和 Eigen，设置 R1_RT_DEPS 指向本机 Robotune 构建依赖。")

def write(path,text):
    if not path.exists() or path.read_text()!=text:path.write_text(text)

def change(text,old,new):
    if text.count(old)!=1:raise ValueError("Robotune 源码版本已变动，请重新审核适配。")
    return text.replace(old,new)

# No changes to upstream tick(), update_integral(), model, IK or trajectory algorithms.
write(out/'robotune/sim.h',change((src/'include/robotune/sim.h').read_text(),
    'class SimArmTransport : public ArmTransport {','class SimArmTransport : public ArmTransport {\n    friend class WorkbenchBridge;'))
controller=(src/'src/controller.cpp').read_text()
if hashlib.sha256(controller.encode()).hexdigest()!='b46e7af7f0e593ca78a457d5f61a47191bf32ab8e6ae6d3262899545eecc27b6':
    sys.exit('controller.cpp 版本不符')
write(out/'robotune/controller.h',change((src/'include/robotune/controller.h').read_text(),
    'class ArmController {','class ArmController {\n    friend class WorkbenchBridge;'))
wait='''        while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
        }'''
# Host calls tick synchronously. Keep the original enable planner, but let
# the external owner perform wait_ready so the clock is never blocked.
controller=change(controller,'    return wait_ready(err, "enable");',
    '    if (!running_) return true;  // external tick owner checks readiness\n    return wait_ready(err, "enable");')
write(out/'controller.cpp',change(controller,wait,
    '        std::this_thread::sleep_until(Clock::time_point(std::chrono::seconds(ts.tv_sec) + std::chrono::nanoseconds(ts.tv_nsec)));'))
# Link the transport base class only. In particular, do not link serial, CAN or DDS driver factories.
write(out/'transport.cpp',(src/'src/transport.cpp').read_text().split('// ----')[0]+'\n} // namespace robotune\n')
grip=(src/'src/gripper.cpp').read_text()
write(out/'gripper.cpp',grip[:grip.index('#include "robotune/mit_can.h"')] +
    '#include <algorithm>\n#include <cmath>\nnamespace robotune {\n'+grip[grip.index('GripperController::GripperController'):])
sources=[out/(f+'.cpp') for f in ['controller','transport','gripper']]+[
    src/'src'/(f+'.cpp') for f in ['config','model','trajectory','ik','protocol','sim']]
if '--core-only' not in sys.argv:sources.append(root/'native/robotune_bridge.cpp')
flags=['-std=c++17','-O3','-DNDEBUG','-fPIC','-fvisibility=hidden','-arch','arm64',
       '-mmacosx-version-min=15.0','-I'+str(out),'-I'+str(src/'include'),'-I'+str(deps/'include/eigen3'),
       '-I'+str(deps/'include'),'-I'+pybind11.get_include(),'-I'+sysconfig.get_paths()['include']]
headers=max(p.stat().st_mtime for p in [*src.glob('include/robotune/*.h'),out/'robotune/controller.h',Path(__file__)])
def compile_unit(file):
    obj=out/(file.stem+'.o')
    if not obj.exists() or obj.stat().st_mtime < max(headers,file.stat().st_mtime):
        print('compile',file.name,flush=True)
        subprocess.run(['clang++',*flags,'-c',str(file),'-o',str(obj)],check=True)
    return str(obj)
with futures.ThreadPoolExecutor(max_workers=4) as pool:
    objects=list(pool.map(compile_unit,sources))
if '--core-only' in sys.argv:sys.exit(0)
# Prefer the local source build at the workbench deployment target.
yaml_source=deps.parent/'yaml-cpp-0.8.0/src'
yaml_lib=deps/'lib/libyaml-cpp.a'
if yaml_source.is_dir():
    yaml_objects=sorted(yaml_source.glob('*.cpp'))+sorted((yaml_source/'contrib').glob('*.cpp'))
    flags+=['-I'+str(yaml_source),'-DYAML_CPP_STATIC_DEFINE']
    with futures.ThreadPoolExecutor(max_workers=4) as pool:
        objs=list(pool.map(compile_unit,yaml_objects))
    yaml_lib=out/'libyaml-cpp.a'
    subprocess.run(['libtool','-static','-o',str(yaml_lib),*objs],check=True)
target=root/'src/r1_control'/('_robotune_rt'+sysconfig.get_config_var('EXT_SUFFIX'))
staged=out/target.name
subprocess.run(['clang++','-arch','arm64','-mmacosx-version-min=15.0','-bundle','-undefined','dynamic_lookup',
                *objects,str(yaml_lib),'-o',str(staged)],check=True)
subprocess.run(['codesign','-s','-','--force',str(staged)],check=True)
staged.replace(target)
print(target.name,hashlib.sha256(target.read_bytes()).hexdigest())
