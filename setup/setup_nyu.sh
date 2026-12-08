#!/usr/bin/env bash
# NYU HPC Cloud Bursting (A100), inside a Code Server / Singularity session WITH --nv.
# Run once:   bash setup/setup_nyu.sh
# Every session:  source /scratch/$USER/miniforge3/bin/activate hpml-kv && export HF_HOME=/scratch/$USER/hf
set -euo pipefail
S=/scratch/$USER
PROJ=$(cd "$(dirname "$0")/.." && pwd)
export HF_HOME=$S/hf
nvidia-smi >/dev/null || { echo "No GPU visible: add --nv to the session's script.sh (see README)"; exit 1; }
if [ ! -d $S/miniforge3 ]; then
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/mf.sh
  bash /tmp/mf.sh -b -p $S/miniforge3
fi
source $S/miniforge3/bin/activate
conda env list | grep -q hpml-kv || conda create -y -n hpml-kv python=3.10
conda activate hpml-kv
python -c "import torch; assert torch.__version__.startswith('2.8')" 2>/dev/null || \
  pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
bash "$PROJ/setup/install_longlive.sh" $S
bash "$PROJ/setup/install_vbench.sh" $S          # VBench-Long in its own venv (A100 runs the quality eval)
conda activate hpml-kv
python "$PROJ/setup/check_env.py"
