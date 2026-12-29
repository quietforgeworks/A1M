#!/bin/bash
# Source from a launcher. All paths default to this extracted package.
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
py="${R1_PREVIEW_PYTHON:-$root/.venv/bin/python}"
if [[ ! -x "$py" ]]; then
    printf '%s\n' '未找到随包的 Python 3.12，请完整解压 Mac 包并保留 01_Mac/.venv。' >&2
    exit 2
fi
site="$("$py" -I -c 'import site, sys; assert sys.version_info[:2] == (3,12), "Python 3.12 required"; print(site.getsitepackages()[0])')"
export PYTHONPATH="$root/src:$root/legacy_engine:$site/cmeel.prefix/lib/python3.12/site-packages"
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export DYLD_LIBRARY_PATH="$site/cmeel.prefix/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
