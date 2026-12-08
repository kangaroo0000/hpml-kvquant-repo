#!/usr/bin/env bash
# RunPod H100 PCIe, template "PyTorch 2.8.0" (or any CUDA 12.x image; torch 2.8 is installed below).
#
# RunPod's global volume (/workspace) refuses chmod/utime, which breaks venvs, git and pip.
# So everything is installed on the container disk ($W, default /root/work, ~45 GB incl. weights;
# set container disk >= 70 GB) and only result archives go to /workspace. The container disk
# is erased when the pod stops: re-run this script on a new pod (~20 min, mostly downloads).
#
#   bash setup/setup_runpod.sh
#   then, in every new shell:  source setup/env_runpod.sh
set -euo pipefail
W=${W:-/root/work}
PROJ=$(cd "$(dirname "$0")/.." && pwd)
export HF_HOME=$W/hf
mkdir -p $W
[ -d $W/venv ] || python -m venv --system-site-packages $W/venv
source $W/venv/bin/activate
if ! python -c "import torch,sys; sys.exit(0 if torch.__version__.startswith('2.8') else 1)"; then
  pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
fi
bash "$PROJ/setup/install_longlive.sh" $W
# optional, ~30-60 min build: FlashAttention-3 (Hopper) for the fa3_bf16 / fa3_fp8 kernel baselines
#   bash "$PROJ/setup/install_fa3.sh"
python "$PROJ/setup/check_env.py"
