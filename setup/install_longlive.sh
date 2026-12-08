#!/usr/bin/env bash
# Shared installer: LongLive 1.0 + Self Forcing code, deps, Wan2.1-1.3B / LongLive / Self Forcing weights.
# Usage: bash setup/install_longlive.sh <root dir for LongLive and weights>
set -euo pipefail
ROOT=${1:?root dir}
PROJ=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$ROOT" && cd "$ROOT"

if [ ! -d LongLive/LongLive1.0 ]; then
  git clone --filter=blob:none --sparse --single-branch --branch main --depth 1 https://github.com/NVlabs/LongLive.git
  (cd LongLive && git sparse-checkout set LongLive1.0)
fi
cd LongLive/LongLive1.0

# requirements (nvidia-pyindex is obsolete and breaks on new pip)
# torchao is unused by the code, and its latest release needs a newer torch (breaks transformers imports)
grep -v -e nvidia-pyindex -e '^torchao' requirements.txt > /tmp/ll_req.txt
pip install -r /tmp/ll_req.txt
# cross-attention needs flash-attn; this normally fetches a prebuilt wheel (minutes), not a source build
MAX_JOBS=${MAX_JOBS:-8} pip install flash-attn==2.8.3 --no-build-isolation
pip install -r "$PROJ/requirements.txt"

# weights (~20 GB). HF_HOME should point at persistent storage.
command -v hf >/dev/null || pip install "huggingface_hub[cli]"
[ -f wan_models/Wan2.1-T2V-1.3B/config.json ] || \
  hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir wan_models/Wan2.1-T2V-1.3B
[ -f longlive_models/models/longlive_base.pt ] || \
  hf download Efficient-Large-Model/LongLive-1.3B --local-dir longlive_models || \
  hf download Efficient-Large-Model/LongLive --local-dir longlive_models
ls longlive_models/models wan_models/Wan2.1-T2V-1.3B
echo "LongLive ready at $(pwd)"

# Self Forcing (second model; TempoKV and Forcing-KV both report on it). Shares the Wan weights.
# Its requirements are a subset of LongLive's (its numpy==1.24.4 pin is skipped on purpose).
cd "$ROOT"
[ -d Self-Forcing ] || git clone --depth 1 https://github.com/guandeh17/Self-Forcing.git
cd Self-Forcing
mkdir -p wan_models
[ -e wan_models/Wan2.1-T2V-1.3B ] || ln -s "$ROOT/LongLive/LongLive1.0/wan_models/Wan2.1-T2V-1.3B" wan_models/Wan2.1-T2V-1.3B
[ -f checkpoints/self_forcing_dmd.pt ] || \
  hf download gdhe17/Self-Forcing checkpoints/self_forcing_dmd.pt --local-dir .
echo "Self Forcing ready at $(pwd)"
