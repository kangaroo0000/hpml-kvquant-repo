#!/usr/bin/env bash
# Optional: FlashAttention-3 (Hopper only) for the fa3_bf16 / fa3_fp8 baselines in bench/fused_attn_bench.py.
# Source build, roughly 30-60 min on 16 vCPUs. Skip it if the pod hours are tight; the report can
# then compare against FlashAttention-2 (flash_bf16) and say FA3 was not measured.
set -euo pipefail
cd ${W:-/root/work}
[ -d flash-attention ] || git clone --depth 1 https://github.com/Dao-AILab/flash-attention.git
cd flash-attention/hopper
MAX_JOBS=${MAX_JOBS:-12} pip install . --no-build-isolation
python -c "import flash_attn_interface; print('FA3 ok')"
