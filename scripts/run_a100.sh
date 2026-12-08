#!/usr/bin/env bash
# NYU A100: pipeline bring-up, BF16 reference videos, the quality sweep against the
# literature quantizers (RTN / KIVI / QuaRot, INT8/4/2, bias correction), VBench-Long,
# INT4 kernel work and the A100 roofline. No FP8 tensor cores here.
# Usage: bash scripts/run_a100.sh [step ...]       default: all steps in order
#   env test m2 m34 profile quality final sf5 vbench compare
# Knobs: N=<MovieGen prompts for LongLive sweeps, default 16>
set -euo pipefail
cd "$(dirname "$0")/.."
LL=${LL:-/scratch/$USER/LongLive/LongLive1.0}
SF=${SF:-/scratch/$USER/Self-Forcing}
G=a100
N=${N:-16}
STEPS=${@:-env test m2 m34 profile quality final sf5 vbench compare}
mkdir -p results logs prompts/tmp
run() { local tag=$1; shift; python profile/run_model.py --tag $tag "$@" 2>&1 | tee logs/$tag.log; }
quality() { local ref=$1 out=$2; shift 2
  python eval/video_quality.py --ref-dir results/$ref --test-dirs "$@" --out results/$out.csv 2>&1 | tee logs/$out.log; }

for s in $STEPS; do case $s in
  env)  python setup/check_env.py ;;
  test) python tests/test_kernels.py 2>&1 | tee logs/test_$G.log
        python tests/test_baselines.py 2>&1 | tee -a logs/test_$G.log ;;
  m2)   python bench/kv_quant_bench.py --out results/m2_unfused_$G.csv 2>&1 | tee logs/m2_$G.log ;;
  m34)  python bench/fused_attn_bench.py --out results/m34_fused_$G.csv 2>&1 | tee logs/m34_$G.log ;;
  # M1: short traced run (kernel table + chrome trace)
  profile) run ${G}_ll_bf16_trace_5s --model longlive --model-dir $LL --seconds 5 --trace ;;
  # LongLive 30 s sweep on N MovieGen prompts: BF16 reference + every quantizer
  quality)
        head -$N prompts/moviegen_128_extended.txt > prompts/tmp/mg.txt
        A="--model longlive --model-dir $LL --seconds 30 --prompt-file prompts/tmp/mg.txt"
        run ${G}_ll_bf16_30s $A
        run ${G}_ll_fp8_30s $A --kv-mode fp8 --no-timing
        run ${G}_ll_int8_rtn_30s $A --kv-mode int8 --no-timing
        for B in int4 int2; do for M in rtn kivi quarot; do
          run ${G}_ll_${B}_${M}_30s $A --kv-mode $B --kv-method $M --no-timing
        done
          run ${G}_ll_${B}_rtn_bc_30s $A --kv-mode $B --kv-method rtn --bias-corr --no-timing
        done
        run ${G}_ll_int4_rtn_sink_30s $A --kv-mode int4 --sink-bf16 --no-timing
        quality ${G}_ll_bf16_30s quality_ll_30s_$G $(ls -d results/${G}_ll_*_30s | grep -v -e bf16 -e trace) ;;
  # 60 s only for the final configurations (proposal: evaluation cost)
  final)
        head -$N prompts/moviegen_128_extended.txt > prompts/tmp/mg.txt
        A="--model longlive --model-dir $LL --seconds 60 --prompt-file prompts/tmp/mg.txt"
        run ${G}_ll_bf16_60s $A
        run ${G}_ll_fp8_60s $A --kv-mode fp8 --no-timing
        run ${G}_ll_int4_rtn_60s $A --kv-mode int4 --no-timing
        run ${G}_ll_int4_rtn_bc_60s $A --kv-mode int4 --bias-corr --no-timing
        quality ${G}_ll_bf16_60s quality_ll_60s_$G $(ls -d results/${G}_ll_*_60s | grep -v bf16) ;;
  # Self Forcing 5 s clips on the VBench prompt subset (Forcing-KV's short-clip protocol)
  sf5)  A="--model selfforcing --model-dir $SF --seconds 5 --prompt-file prompts/vbench_subset_extended.txt"
        run ${G}_sf_bf16_5s $A
        run ${G}_sf_int4_rtn_5s $A --kv-mode int4 --no-timing
        run ${G}_sf_int2_rtn_5s $A --kv-mode int2 --no-timing
        run ${G}_sf_int2_rtn_bc_5s $A --kv-mode int2 --bias-corr --no-timing
        quality ${G}_sf_bf16_5s quality_sf_5s_$G $(ls -d results/${G}_sf_*_5s | grep -v bf16) ;;
  # VBench-Long (6 dims, TempoKV's Visual Quality) in the separate vbench venv
  vbench) ( source /scratch/$USER/vbench-env/bin/activate
            export VBENCH_CACHE_DIR=/scratch/$USER/vbench_cache VBENCH_DIR=/scratch/$USER/VBench
            for d in results/${G}_ll_*_30s results/${G}_ll_*_60s; do
              [ -d $d/videos ] && bash eval/run_vbench_long.sh $d
            done ) 2>&1 | tee logs/vbench_$G.log ;;
  compare) python scripts/compare_to_literature.py ;;
  *) echo "unknown step $s"; exit 1 ;;
esac; done
python scripts/make_plots.py || true
