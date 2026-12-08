# Smaller and Faster: Fused Low-Bit KV-Cache Attention for Streaming Video Generation

NYU ECE-GY 9143 High Performance Machine Learning (Fall 2026) final project.

Autoregressive video diffusion models (Self Forcing, LongLive; both on Wan2.1-T2V-1.3B) generate a
video chunk by chunk and attend to a KV cache of all previous frames. At 480p that cache grows by about
1.07 GB per second of video, so memory caps the video length. Quantizing the cache saves memory, but the
usual approach (dequantize to BF16, then run attention) makes every step slower. This project builds
**Triton kernels that attend directly over an FP8 / INT4 cache**, evaluates them inside LongLive and
Self Forcing, and compares them with the methods in the literature (RTN, KIVI, QuaRot, the Jensen-bias
correction of Tuncer et al., TempoKV, Forcing-KV).

## Headline results (H100 PCIe, torch 2.8)

| | result |
|---|---|
| **Kernel speed** | `fp8blk` (FP8 tensor cores, one scale per 128-token block) runs at **1.00–1.08× the speed of cuDNN BF16 attention** from 94k cached tokens up, and **1.60–1.68× faster than dequantize-then-attend FP8**, while the cache is half the size. At short caches (33k tokens) it is slower than cuDNN (0.60×). |
| **Memory** | Longest video before running out of memory, global attention, 80 GB: **BF16 51 s, FP8 105 s (2.06×), INT4 171 s (3.35×)**. The BF16 limit (816 frames) matches TempoKV's reported ~815. |
| **Quality** | On LongLive 30 s, `fp8blk` is within 0.3 dB PSNR of plain FP8 (20.0 vs 20.3 dB vs the BF16 video). Under TempoKV's protocol our RTN/KIVI INT4 baselines land within 0.4–0.7 dB of their reported numbers. |
| **Bias correction** | At INT2 it lifts PSNR 13.1 → 14.1 dB and LPIPS 0.495 → 0.375, and **removes the drift**: PSNR stays at 13.4–13.6 dB over 45 s instead of falling from 13.7 to 11.4. Fused into our kernel it costs +28% at kernel level (FlexAttention: +37%). |
| **Negative result** | Fused kernels that unpack the cache in registers (per-token FP8, INT4) are **no faster than the unfused path**: each 128-row query tile unpacks the whole cache again, and attention here is compute-bound. That motivated `fp8blk`. |

<p align="center"><img src="results/figs/summary_kernel.png" width="80%" alt="ms per attention call vs cached tokens: fp8blk tracks cuDNN BF16 and beats it at long caches; unfused and unpack-based fused kernels are slower"></p>

*Kernel time per attention call (one layer, 4,680-token query, H100 PCIe). fp8blk (orange) matches or beats cuDNN BF16 from
94k cached tokens up; the fused INT4 kernel that unpacks in registers (gray dashed) sits on top of unfused INT4.*

<p align="center"><img src="results/figs/summary_stream.png" width="90%" alt="Median self-attention ms per chunk in LongLive's schedule, window and global attention"></p>

*LongLive's real attention schedule (30 layers × 5 passes per 3-frame chunk) over a persistent quantized ring cache, median ms per chunk.*

<p align="center"><img src="results/figs/summary_oom.png" width="40%" alt="Longest video before out of memory: BF16 51 s, FP8 105 s, INT4 171 s">
<img src="results/figs/summary_drift.png" width="55%" alt="PSNR vs BF16 over time: INT2 drifts down, INT2 with bias correction stays flat"></p>

*Left: longest video before running out of memory (global attention, 80 GB). Right: Self Forcing, 717 frames. Without
correction INT2 keeps drifting away from the BF16 video; with the Jensen-bias correction it holds flat.*

All numbers, figures and caveats: **[docs/RESULTS.md](docs/RESULTS.md)**. Engineering notes and the decisions
behind them (why cuDNN is the baseline, why `fp8blk`, what went wrong): **[docs/NOTES.md](docs/NOTES.md)**.
Paper numbers and what we re-implemented: **[baselines/LITERATURE.md](baselines/LITERATURE.md)**.

## Repository layout

```
kvq/                      the library
  quant.py                FP8 (per token / per block) and INT4 quantization, QuantKV container (BSHD layout)
  triton_attn.py          fused kernel: one online softmax over [quantized cache ; fresh BF16 chunk]
                          modes: bf16 | fp8 | fp8 + FP8 dot | fp8blk | int4 (+ fused bias correction);
                          software FP8 decode for A100
  cache.py                streaming ring-buffer cache (attention sink + window, eviction without copies)
  baselines.py            literature quantizers (RTN, KIVI, QuaRot; INT8/4/2), Jensen-bias correction,
                          FlexAttention baseline
  sdpa.py                 BF16 baselines with an explicit SDPA backend (cuDNN / FlashAttention)
bench/
  kv_quant_bench.py       M2: unfused baseline (the midpoint checkpoint benchmark)
  fused_attn_bench.py     M3/M4: all kernels vs cuDNN / FA2 / FA3 / FlexAttention; --tune for tile sizes
  streaming_sim.py        M5/M6: LongLive's attention schedule over a real quantized cache; OOM length
profile/run_model.py      runs LongLive / Self Forcing (their own inference.py) with GPU timing hooks and
                          a swappable KV quantizer (fake-quant for quality, fused kernel for checks)
eval/                     PSNR/SSIM/LPIPS vs BF16 per 5 s bin; VBench-Long (6 dimensions)
scripts/                  run_h100.sh, run_a100.sh (every experiment, step by step), make_plots.py,
                          compare_to_literature.py
setup/                    RunPod and NYU HPC setup, environment check, optional FlashAttention-3 build
tests/                    kernel, cache and baseline correctness (GPU, or CPU with TRITON_INTERPRET=1)
tools/diag_stream.py      diagnostic used to explain the cuDNN streaming slowdown
baselines/                numbers reported in the referenced papers (CSV) + LITERATURE.md
prompts/                  MovieGen-128 and VBench-946 (extended versions used by the papers), subsets
results/                  every CSV / timing.json / figure from the H100 runs, plus their logs
docs/                     RESULTS.md, NOTES.md, REPRODUCE.md
```

## Quick start

```bash
# correctness on any machine (CPU, slow): kernels run in Triton's interpreter
TRITON_INTERPRET=1 python tests/test_kernels.py
python tests/test_cache.py && python tests/test_baselines.py

# on an H100 (RunPod): install models + deps, then run experiments step by step
bash setup/setup_runpod.sh && source setup/env_runpod.sh
bash scripts/run_h100.sh env test m2 m34 m5      # kernels + streaming (~1 h)
bash scripts/run_h100.sh fps e2e oom fp8q        # full models (~1.5 h)
N=2 bash scripts/run_h100.sh tempokv compare     # TempoKV protocol (~9 h at N=2)
```

Full instructions for RunPod and NYU HPC, timings and costs: **[docs/REPRODUCE.md](docs/REPRODUCE.md)**.

## Milestones

| # | Milestone (from the proposal / midpoint checkpoint) | Status |
|---|---|---|
| M1 | Profile Self Forcing / LongLive in BF16: time split, cache growth, rooflines | Done (H100): `fps`, per-module GPU timing, kernel table |
| M2 | Unfused quantized baseline (FP8 / INT4, dequantize then attend) | Done: midpoint, then rerun on torch 2.8 with cuDNN |
| M3 | Fused Triton kernel, FP8 path | Done: `fp8`, `fp8dot`, and `fp8blk` (per-block scales, FP8 tensor cores), tuned |
| M4 | Fused INT4 path with the Jensen-bias correction fused in | Done: `int4`, `int4` + bias correction (3 variants, tuned); INT4 not yet faster than unfused |
| M5 | Streaming cache manager (sink + sliding window, no repacking) | Done as `kvq/cache.py` + streaming simulation; not yet wired into LongLive's own cache |
| M6 | Evaluation: kernel speed, frames/s, max length before OOM, quality, rooflines | Done on the H100. Pending: VBench-Long, A100 sweep, more prompts |

## Status

- Done on the H100 PCIe: correctness, kernel sweep and tuning, streaming simulation, frames/s,
  out-of-memory length, LongLive 30 s quality for FP8 / `fp8blk` / INT4, and the TempoKV protocol
  (2 prompts; INT4 RTN + bias correction was cut for time).
- Not yet run: the A100 sweep (`scripts/run_a100.sh`: INT8, INT2 and KIVI/QuaRot on LongLive, 60 s runs,
  Self Forcing 5 s clips), VBench-Long scoring, FlashAttention-3 baselines.
- The fused kernels are measured as kernels and in the streaming simulation. Inside the full models the
  cache is quantized per call (quality is exact, but memory is not saved there); see
  [docs/RESULTS.md#limitations](docs/RESULTS.md#limitations).

## References

TempoKV (arXiv 2610.15324), Forcing-KV (arXiv 2605.09681), Quantized Keys Steal Attention (Tuncer et al.,
arXiv 2605.26266), QVG, KIVI (ICML 2024), QuaRot, LongLive (NVlabs), Self Forcing, FlashAttention-2/3,
FlexAttention. Details in [baselines/LITERATURE.md](baselines/LITERATURE.md).
