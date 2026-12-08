# Reproducing the experiments

## RunPod (H100 PCIe, as used for every result in `results/`)

Pod: H100 PCIe, any PyTorch template, **container disk ≥ 70 GB**. A global volume at `/workspace` is optional
(it only keeps result archives, see docs/NOTES.md).

```bash
git clone <this repo> /root/work/hpml-kvquant && cd /root/work/hpml-kvquant
tmux new -s run                       # keeps jobs alive if the connection drops (Ctrl+b d to detach)
bash setup/setup_runpod.sh            # torch 2.8, LongLive + Self Forcing + weights (~20 min)
source setup/env_runpod.sh            # in every new shell
```

Run the experiments step by step (`bash scripts/run_h100.sh <steps>`):

| step | what | time (H100 PCIe) | output |
|---|---|---|---|
| `env` | environment record | seconds | `results/env_*.json` |
| `test` | kernel and baseline correctness on the GPU | 2 min | `logs/test_*.log` |
| `m2` | unfused baseline (midpoint benchmark), cuDNN and default backends | 3 min | `m2_unfused*_h100pcie.csv` |
| `m34` | tile tuning + kernel sweep + FlexAttention comparison | 45 min | `m34_*_h100pcie.csv` |
| `m5` | streaming schedule, window 60 s and global 30 s | 30 min | `m5_stream_*_h100pcie.csv` |
| `fps` | BF16 frames/s, LongLive 5/30/60 s, Self Forcing 5 s | 15 min | `results/h100pcie_*/timing.json` |
| `e2e` | global-attention memory; fused kernels inside the model | 10 min | timing.json |
| `oom` | longest video before out-of-memory (`RESERVE_GB=21`) | 5 min | `m6_oom_h100pcie.csv` |
| `fp8q` | fp8blk vs BF16 video quality, LongLive 30 s (`NQ=16`) | 40 min | `quality_ll_30s_fp8blk_h100pcie.csv` |
| `tempokv` | TempoKV protocol, 11 configs (`N` prompts) | ~45 min per config at N=2 | `quality_tempokv_h100pcie.csv` |
| `compare` | our numbers next to the papers' | seconds | `literature_comparison.md` |

To tune a single mode: `python bench/fused_attn_bench.py --tune --tune-modes fp8blk int4bc`.

The LongLive FP8 and INT4 quality comparison in RESULTS §6 used 8 prompts and was run by hand:
```bash
head -8 prompts/moviegen_128_extended.txt > prompts/tmp/mg8.txt
A="--model longlive --model-dir $LL --seconds 30 --prompt-file prompts/tmp/mg8.txt --no-timing"
python profile/run_model.py --tag h100pcie_ll_fp8_30s $A --kv-mode fp8
python profile/run_model.py --tag h100pcie_ll_int4_rtn_30s $A --kv-mode int4
python eval/video_quality.py --ref-dir results/h100pcie_ll_bf16_30s_qref \
  --test-dirs results/h100pcie_ll_fp8_30s results/h100pcie_ll_int4_rtn_30s results/h100pcie_ll_fp8blk_30s \
  --out results/quality_ll_30s_h100pcie.csv
```
(In the recorded run the reference directory was `h100pcie_ll_bf16_30s`; see NOTES, "Bugs".)

To save results: `tar czf /workspace/hpml-results.tgz results logs`. `cp` to the volume fails on permissions.

Costs at about $2.9/h: kernels and streaming about 1.5 h, full-model runs about 1.5 h, TempoKV at N=2 about 8 h.

## NYU HPC (A100), not run yet

Open OnDemand → Code Server on an A100 partition. If `nvidia-smi` fails inside the session, add `--nv` to the
`singularity exec` line in the session's `script.sh` while it is queued.

```bash
bash setup/setup_nyu.sh               # miniforge env hpml-kv, models in /scratch, VBench venv
source setup/env_nyu.sh
bash scripts/run_a100.sh env test m2 m34       # A100 roofline; FP8 uses the software e4m3 decode
N=16 bash scripts/run_a100.sh quality final    # LongLive: FP8, INT8, RTN/KIVI/QuaRot × INT4/INT2, ± bias corr.
bash scripts/run_a100.sh sf5 vbench compare    # Self Forcing 5 s; VBench-Long 6 dimensions
```
`fp8blk` and `fp8dot` need FP8 tensor cores (sm_89+), so they don't run on the A100. The A100 BF16 references
are separate from the H100 ones, so compare quality only within one machine.

## Tests without a GPU

```bash
TRITON_INTERPRET=1 python tests/test_kernels.py   # ~10 min, fp16 (the interpreter's bf16 dot is broken)
python tests/test_cache.py
python tests/test_baselines.py
```
