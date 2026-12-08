#!/usr/bin/env bash
# RunPod H100 PCIe: every speed number in the report, everything that needs Hopper FP8
# tensor cores or 80 GB, and the TempoKV-protocol quality runs (need ~70 GB).
# Usage: bash scripts/run_h100.sh [step ...]       default: all steps in order
#   env test m2 m34 m5 fps e2e oom fp8q tempokv compare
# Knobs: N=<prompts for tempokv, default 8>  RESERVE_GB=<model memory for oom>
set -euo pipefail
cd "$(dirname "$0")/.."
LL=${LL:-/root/work/LongLive/LongLive1.0}
SF=${SF:-/root/work/Self-Forcing}
G=h100pcie
N=${N:-8}
STEPS=${@:-env test m2 m34 m5 fps e2e oom fp8q tempokv compare}
mkdir -p results logs prompts/tmp
run() { local tag=$1; shift; python profile/run_model.py --tag $tag "$@" 2>&1 | tee logs/$tag.log; }

for s in $STEPS; do case $s in
  env)  python setup/check_env.py ;;
  test) python tests/test_kernels.py 2>&1 | tee logs/test_$G.log
        python tests/test_baselines.py 2>&1 | tee -a logs/test_$G.log ;;
  # midpoint benchmark re-run on this env (torch 2.8): new BF16 baseline
  m2)   python bench/kv_quant_bench.py --backend cudnn --out results/m2_unfused_cudnn_$G.csv 2>&1 | tee logs/m2_cudnn_$G.log
        python bench/kv_quant_bench.py --backend default --out results/m2_unfused_$G.csv 2>&1 | tee logs/m2_$G.log ;;
  # fused kernels vs SDPA / FlashAttention / unfused / FlexAttention(+bias corr) / FA3 if installed
  m34)  python bench/fused_attn_bench.py --tune 2>&1 | tee logs/tune_$G.log
        python bench/fused_attn_bench.py --no-flex --out results/m34_fused_$G.csv 2>&1 | tee logs/m34_$G.log
        # FlexAttention (Tuncer et al.'s implementation) separately: one compile per shape
        python bench/fused_attn_bench.py --only flex_int4 flex_int4_bc fused_int4 fused_int4_bc \
            --out results/m34_flex_$G.csv 2>&1 | tee logs/m34_flex_$G.log ;;
  # LongLive schedule over a real quantized ring cache: unfused (TempoKV-style) vs fused
  m5)   python bench/streaming_sim.py --policy window --seconds 60 --out results/m5_stream_window_$G.csv 2>&1 | tee logs/m5w_$G.log
        python bench/streaming_sim.py --policy global --seconds 30 --out results/m5_stream_global_$G.csv 2>&1 | tee logs/m5g_$G.log ;;
  # Forcing-KV protocol frames/s (BF16, full KV): LongLive 5/30/60 s, Self Forcing 5 s. 2 prompts, last one timed.
  fps)  head -2 prompts/vbench_subset_extended.txt > prompts/tmp/fps5.txt
        head -2 prompts/moviegen_128_extended.txt > prompts/tmp/fps_long.txt
        run ${G}_ll_bf16_5s  --model longlive --model-dir $LL --seconds 5  --prompt-file prompts/tmp/fps5.txt
        run ${G}_ll_bf16_30s --model longlive --model-dir $LL --seconds 30 --prompt-file prompts/tmp/fps_long.txt
        run ${G}_ll_bf16_60s --model longlive --model-dir $LL --seconds 60 --prompt-file prompts/tmp/fps_long.txt
        run ${G}_sf_bf16_5s  --model selfforcing --model-dir $SF --seconds 5 --prompt-file prompts/tmp/fps5.txt ;;
  # global attention memory + fused kernel inside the real model (correctness, not speed)
  e2e)  run ${G}_ll_bf16_global_30s --model longlive --model-dir $LL --seconds 30 --local-attn -1
        run ${G}_ll_fp8_fused_10s --model longlive --model-dir $LL --seconds 10 --kv-mode fp8 --kv-impl fused
        run ${G}_ll_fp8blk_fused_10s --model longlive --model-dir $LL --seconds 10 --kv-mode fp8blk
        run ${G}_ll_int4_rtn_bc_fused_10s --model longlive --model-dir $LL --seconds 10 --kv-mode int4 --bias-corr --kv-impl fused ;;
  # longest global-attention video before OOM; RESERVE_GB = peak_alloc_gb of the BF16 window run
  oom)  python bench/streaming_sim.py --oom --reserve-gb ${RESERVE_GB:-20} --out results/m6_oom_$G.csv 2>&1 | tee logs/oom_$G.log ;;
  # quality of the FP8 tensor-core kernel (fp8blk) on LongLive 30 s; it only runs on Hopper,
  # so pair it with the A100's BF16 reference by copying a100_ll_bf16_30s here (same prompts/seeds)
  fp8q) head -${NQ:-16} prompts/moviegen_128_extended.txt > prompts/tmp/mg.txt
        # own tag for the reference so the timed fps run (${G}_ll_bf16_30s) is not overwritten
        run ${G}_ll_bf16_30s_qref --model longlive --model-dir $LL --seconds 30 --prompt-file prompts/tmp/mg.txt --no-timing
        run ${G}_ll_fp8blk_30s --model longlive --model-dir $LL --seconds 30 --prompt-file prompts/tmp/mg.txt --kv-mode fp8blk --no-timing
        python eval/video_quality.py --ref-dir results/${G}_ll_bf16_30s_qref --test-dirs results/${G}_ll_fp8blk_30s \
            --out results/quality_ll_30s_fp8blk_$G.csv 2>&1 | tee logs/quality_fp8blk_$G.log ;;
  # TempoKV protocol: Self Forcing, 717 video frames (180 latent), full 180-frame attention window,
  # MovieGen extended prompts (first N; the paper uses 128), RTN/KIVI/QuaRot at INT4/INT2, + bias corr, + FP8
  tempokv)
        head -$N prompts/moviegen_128_extended.txt > prompts/tmp/tempokv.txt
        A="--model selfforcing --model-dir $SF --seconds 45 --local-attn 180 --prompt-file prompts/tmp/tempokv.txt --no-timing"
        run ${G}_tempokv_sf_bf16_45s $A
        run ${G}_tempokv_sf_fp8_45s $A --kv-mode fp8
        run ${G}_tempokv_sf_fp8blk_45s $A --kv-mode fp8blk
        for B in int4 int2; do for M in rtn kivi quarot; do
          run ${G}_tempokv_sf_${B}_${M}_45s $A --kv-mode $B --kv-method $M
        done
          run ${G}_tempokv_sf_${B}_rtn_bc_45s $A --kv-mode $B --kv-method rtn --bias-corr
        done
        T=$(ls -d results/${G}_tempokv_sf_*_45s | grep -v bf16)
        python eval/video_quality.py --ref-dir results/${G}_tempokv_sf_bf16_45s --test-dirs $T \
            --out results/quality_tempokv_$G.csv 2>&1 | tee logs/quality_tempokv_$G.log ;;
  compare) python scripts/compare_to_literature.py ;;
  *) echo "unknown step $s"; exit 1 ;;
esac; done
python scripts/make_plots.py || true
