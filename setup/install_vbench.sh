#!/usr/bin/env bash
# VBench-Long in its own venv (it pins packages that would break the model env).
# Usage: bash setup/install_vbench.sh <root dir>     (e.g. /workspace or /scratch/$USER)
set -euo pipefail
ROOT=${1:?root dir}
cd "$ROOT"
[ -d VBench ] || git clone --depth 1 https://github.com/Vchitect/VBench.git
[ -d vbench-env ] || python -m venv --system-site-packages vbench-env   # reuses torch
source vbench-env/bin/activate
pip install vbench "scenedetect[opencv]" ffmpeg-python
pip install -r VBench/requirements.txt || true
echo "activate with: source $ROOT/vbench-env/bin/activate ; export VBENCH_CACHE_DIR=$ROOT/vbench_cache"
