# Results

**Hardware and software.** RunPod NVIDIA H100 PCIe 80 GB, power-capped at 310 W (the usual limit is
350 W), driver 595.112, torch 2.8.0+cu128, Triton 3.4.0, flash-attn 2.8.3. Python 3.12.
Source data: `results/` (CSV, `*/timing.json`), logs in `results/logs_h100pcie/`, figures in `results/figs/`.
Shapes are Wan2.1-1.3B: 30 layers, 12 heads × 128, 1560 tokens per 480p latent frame,
3-frame chunks (4680 tokens), 4 latent frames ≈ 1 s of video.

**Methods compared**

| name | what it is |
|---|---|
| `sdpa_cudnn` | BF16, torch SDPA with the cuDNN backend: the fastest BF16 attention on this GPU, and the baseline |
| `sdpa_flash` / `flash_bf16` | BF16, torch's FlashAttention backend (its default) / the flash-attn 2 package (what LongLive calls) |
| `triton_bf16` | our kernel with a BF16 cache |
| `unfused_fp8` / `unfused_int4` | dequantize the cache to BF16 in memory, then cuDNN (the RTN/KIVI-style path) |
| `fused_fp8` | FP8 cache, cast to BF16 in registers, BF16 tensor cores |
| `fused_fp8dot` | FP8 cache with per-token scales, FP8 tensor cores (Q and P also rounded to FP8) |
| `fused_fp8blk` | FP8 cache with one scale per 128-token block, Q with one scale per tile; FP8 tensor cores with scalar scales only |
| `fused_int4` / `fused_int4_bc` | INT4 RTN (group 32) unpacked in registers / plus the fused Jensen-bias correction |
| `flex_int4` / `flex_int4_bc` | dequantized INT4 into FlexAttention / with the correction as a `score_mod` (Tuncer et al.'s implementation) |

## 1. Unfused baseline (M2), cuDNN backend

`results/m2_unfused_cudnn_h100pcie.csv`. Slowdown of dequantize-then-attend relative to BF16:

| Nq | FP8 | INT4 |
|---|---|---|
| 1560 | 1.55–1.65× | 2.19–2.29× |
| 4680 | 1.26–1.34× | 1.51–1.60× |

This reproduces the midpoint checkpoint (FP8 1.27–1.36×, INT4 1.53–1.58× at Nq=4680). On torch 2.8 SDPA
defaults to FlashAttention, which is about 1.5× slower than cuDNN here; the midpoint's NGC torch 2.5 build
was evidently using cuDNN. With the default backend the slowdowns look smaller
(`m2_unfused_h100pcie.csv`), because the baseline itself is slow.

## 2. Kernels (M3/M4)

`results/m34_fused_h100pcie.csv`, one layer, ms per call. The query is one chunk (4680 tokens) and attends
to the cache plus the chunk itself.

| cached tokens (s of video) | 32,760 (8 s) | 93,600 (23 s) | 187,200 (47 s) | 374,400 (94 s) |
|---|---|---|---|---|
| sdpa_cudnn | **3.21** | 7.81 | 15.35 | 31.53 |
| flash_bf16 (FA2) | 4.37 | 12.06 | 23.47 | 46.37 |
| triton_bf16 | 4.18 | 10.34 | 20.62 | 40.12 |
| unfused_fp8 | 4.98 | 12.59 | 24.36 | 48.90 |
| unfused_int4 | 5.43 | 14.93 | 29.36 | 58.24 |
| fused_fp8 | 6.53 | 16.55 | 32.20 | 64.35 |
| fused_fp8dot | 9.99 | 12.61 | 24.10 | 46.90 |
| **fused_fp8blk** | 5.32 | **7.85** | **14.90** | **29.07** |
| fused_int4 | 5.74 | 15.08 | 29.75 | 58.86 |
| fused_int4_bc | 7.39 | 19.23 | 38.38 | 77.44 |

- **fp8blk vs cuDNN BF16:** 0.60× / 1.00× / 1.03× / 1.08× across the four cache sizes. It reaches 370–375
  TFLOP/s at the largest two, against 359 / 346 for cuDNN.
- **fp8blk vs unfused FP8:** 0.94× / 1.60× / 1.64× / 1.68×.
- **Per-token fused kernels ≈ unfused.** `fused_int4` is 0.99× unfused INT4 and `fused_fp8dot` 1.01–1.04×
  unfused FP8. Casting FP8 to BF16 in registers (`fused_fp8`) is slower than unfused (0.76×).
- **Short caches:** fp8blk loses to cuDNN. Fixed per-call work (quantizing Q, the BF16 pass over the
  current chunk) dominates when the cache is short.
- **Relative error vs exact BF16** (random inputs): FP8 storage 3.5%, fp8blk 5.1%, fp8dot 5.1%, INT4 10.7%.
  The FP8 tensor-core paths also round Q and P, which costs about 1.6 points. Section 6 shows this extra error
  doesn't appear in video quality on LongLive.
- At Nq=1560 the picture is the same (fp8blk 0.93–1.01× cuDNN from 94k cached tokens up). Full table in the CSV;
  figures: `results/figs/m34_fused_h100pcie_nq{1560,4680}.png`.

Tile sizes come from `--tune` (`results/logs_h100pcie/tune_*.log`): fp8blk BM 128, BN 128, 8 warps,
3 stages; bias correction tuned to variant 1 (FP16 tensor-core matmul) with BM 128, BN 128, 8 warps, 3 stages.

**Steady-state check** (`tools/diag_stream.py`, `results/logs_h100pcie/diag_stream.log`): over 30 distinct layer
caches at 140,400 tokens, cuDNN takes 12.07 ms per call and fp8blk 11.82 (1.02×). Fifteen repeats of the fp8blk
loop stayed at 11.66–11.88 ms, so there was no thermal or power throttling.

## 3. Streaming schedule (M5)

`results/m5_stream_{window,global}_h100pcie.csv`. This simulates LongLive's attention exactly: every 3-frame chunk runs
30 layers × 5 attention passes (4 denoising steps + 1 clean pass), over a real ring-buffer cache that stays
quantized. Self-attention only. Median ms per chunk, chunks ≥ 2:

| method | window (sink 3 + 12 frames), 60 s | global attention, 30 s | cache, 30 layers (window / global) |
|---|---|---|---|
| bf16 cuDNN (ring cache, no copies) | **301** | 1698* | 3.2 / 32.1 GB |
| **fp8blk** | 327 (+8%) | **1589** | 1.6 / 16.1 GB |
| LongLive's released code (clones the cache every call) | 351 | 1939 | 3.2 / 32.1 GB |
| triton_bf16 | 376 | 1613 | 3.2 / 32.1 GB |
| unfused FP8 | 443 | 1932 | 1.6 / 16.3 GB |
| fp8dot | 450 | 2299 | 1.6 / 16.3 GB |
| unfused INT4 | 529 | 2312 | 1.0 / 10.0 GB |
| int4 (fused) | 549 | 2351 | 1.0 / 10.0 GB |
| fp8 (fused, cast) | 592 | 2582 | 1.6 / 16.3 GB |
| int4 + bias correction (fused) | 704 | 3145 | 1.0 / 10.0 GB |

\*With global attention the cache grows every chunk, so each chunk presents cuDNN with a new key length.
This costs it about 3 ms per call. (Our best guess is that cuDNN rebuilds its plan for each new length.)
In steady state the two are at parity (section 2). The bf16 cuDNN row reports 4.0 GB for the window cache
in the CSV, because it includes one spare chunk slot.

fp8blk is 1.36× (window) and 1.22× (global) faster than unfused FP8 at half the memory, and faster than
LongLive's released path in both settings. With the default window the cache is short (≤ 18.7k tokens),
which is where fp8blk is weakest, so it trails cuDNN by 8%.

## 4. Frames/s, full models (M1)

`results/*/timing.json`, BF16, timing from the last of 2 videos (the first one warms up). "DiT fps" counts only
transformer-block time (Forcing-KV's definition).

| model, length | ours: DiT fps | ours: video fps | Forcing-KV (H200): DiT fps | peak memory |
|---|---|---|---|---|
| LongLive 5 s | 14.81 | 9.88 | 21.85 | 23.1 GB |
| LongLive 30 s | 13.66† | 9.27† | 21.10 | 23.9 GB |
| LongLive 60 s | 13.53 | 9.18 | 20.48 | 30.4 GB |
| LongLive 30 s, global attention | 9.51 | 7.10 | – | 52.8 GB |
| Self Forcing 5 s | 16.18 | 10.59 | 19.56 | 23.3 GB |

† From the first timed run. The `fp8q` step later reused the tag and overwrote that `timing.json` with an
untimed run; the script now uses a separate tag.

We run at 0.65–0.83× Forcing-KV's H200 speed, which is in line with the hardware gap. LongLive reports
20.7 video fps on an H100 (variant not stated) against our 9.3. The PCIe part explains about 1.3–1.5×. Likely
contributors to the rest, not verified: LongLive's script forces its low-memory mode, the paper may have used
FlashAttention-3, and the VAE takes about 31% of our time. All speedups we report compare methods on the same pod.

**Where the time goes** (LongLive 60 s, BF16): self-attention kernel 25.6%, the rest of self-attention
(QKV projections, RoPE, LongLive's cache clone/roll) 21.4%, cross-attention 5.7%, FFN/norm/modulation 16.1%,
VAE decode 31.2%, text encoder 0.1%. With global attention the self-attention kernel's share rises to 31.6%.
Figure: `results/figs/m1_breakdown.png`.

## 5. Memory: longest video before out-of-memory (M6)

`results/m6_oom_h100pcie.csv`. Global attention, all 30 layers, 21 GB reserved for the model (measured peak
minus window cache):

| cache | latent frames | video | vs BF16 |
|---|---|---|---|
| BF16 | 204 | 816 frames, 51 s | 1× |
| FP8 / fp8blk | 420 | 1680 frames, 105 s | 2.06× |
| INT4 | 684 | 2736 frames, 171 s | 3.35× |

This meets the proposal's targets (≥ 2× FP8, ≥ 3× INT4). TempoKV reports BF16 running out at about 815 frames.

## 6. Video quality (M6)

PSNR / SSIM / LPIPS against the BF16 video with the same prompt and seed. Because generation is chunk by
chunk, any perturbation compounds, and all methods drift away from the BF16 video over time. PSNR against BF16
measures that divergence, not absolute quality; VBench-Long (not run yet) covers absolute quality.

**LongLive, 30 s, MovieGen extended prompts** (`results/quality_ll_30s_h100pcie.csv`; FP8 and INT4 over 8 prompts,
fp8blk over 16, of which those 8 are the first):

| cache | PSNR | SSIM | LPIPS | PSNR 0–5 s | 10–15 s | 25–30 s |
|---|---|---|---|---|---|---|
| FP8 (per-token) | 20.33 | 0.677 | 0.196 | 31.7 | 18.3 | 16.5 |
| **fp8blk** | 19.99 | 0.674 | 0.203 | 28.3 | 18.5 | 17.6 |
| INT4 RTN | 19.52 | 0.657 | 0.206 | 29.1 | 17.9 | 16.1 |

**TempoKV protocol** (Self Forcing, 717 frames, 180-latent-frame window, first 2 MovieGen extended prompts;
`results/quality_tempokv_h100pcie.csv`), next to TempoKV's reported numbers (128 prompts):

| cache | ours: PSNR / SSIM / LPIPS | TempoKV: PSNR / LPIPS |
|---|---|---|
| QuaRot INT4 | 19.31 / 0.690 / 0.160 | 16.81 / 0.24 |
| FP8 | 19.09 / 0.670 / 0.185 | – |
| fp8blk | 18.36 / 0.618 / 0.231 | – |
| RTN INT4 | 17.48 / 0.635 / 0.208 | 16.80 / 0.24 |
| KIVI INT4 | 17.10 / 0.577 / 0.295 | 16.67 / 0.26 |
| RTN INT2 + bias correction | 14.06 / 0.485 / 0.375 | – |
| RTN INT2 | 13.15 / 0.453 / 0.495 | 12.03 / 0.57 |

PSNR per 5 s bin (dB):

| cache | 0 | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 s |
|---|---|---|---|---|---|---|---|---|---|
| RTN INT2 | 17.7 | 13.7 | 13.7 | 13.0 | 12.7 | 12.3 | 11.9 | 11.7 | 11.4 |
| RTN INT2 + bias corr. | 18.2 | 13.9 | 13.5 | 13.6 | 13.4 | 13.4 | 13.6 | 13.5 | 13.4 |

- **The baselines match TempoKV.** Our RTN and KIVI INT4 land 0.4–0.7 dB above their numbers, and INT2 RTN 1.1 dB
  above. Our QuaRot does clearly better than theirs (+2.5 dB). With 2 prompts these are indications, not estimates.
- **The bias correction stops the drift at INT2.** Without it PSNR falls steadily (13.7 → 11.4 dB). With it, it
  holds flat at about 13.5 dB. This fits the paper's mechanism: a biased softmax compounds over steps. The gain
  (+0.9 dB overall) is smaller than Tuncer et al.'s MAGI-1 result (17.1 → 23.0 dB).
- **fp8blk vs FP8:** even on LongLive (within 0.3 dB), 0.7 dB lower on Self Forcing over 2 prompts.
  A small cost from rounding Q and P to FP8 is possible; more prompts are needed to tell.

## 7. Bias-correction overhead

`results/m34_flex_h100pcie.csv`, `results/m34_flexbc_h100pcie.csv`, Nq 4680, 187,200 cached tokens:

| implementation | without | with | overhead |
|---|---|---|---|
| FlexAttention (Tuncer et al.'s implementation), unfused | 31.98 ms | 43.79 ms | +37% |
| fused Triton (ours, tuned) | 29.41 ms | 37.55 ms | +28% |

At equal precision the fused version is 1.17× faster than FlexAttention. The paper's 5% is end to end, where
attention is only part of the time. Our end-to-end estimate (attention-only overhead × self-attention share) is
about +11 points over plain INT4 (see `results/literature_comparison.md`).

## Limitations

- **Quantization inside the models is applied per call.** In `profile/run_model.py`, cached K/V are quantized
  (`fakequant`), or passed to the fused kernel, on every call. The model's own cache stays BF16. Quality is
  measured exactly, but memory is not saved inside the model, and those timings are not speed results.
  Memory and streaming speed come from `bench/streaming_sim.py`, which uses the real schedule and shapes with a
  persistent quantized cache. Wiring `kvq/cache.py` into `CausalWanSelfAttention` is the remaining integration step.
- **Small prompt counts:** 2 (TempoKV protocol), 8–16 (LongLive). Treat these as indicative.
- **One GPU** (H100 PCIe at 310 W). The A100 sweep and VBench-Long are not run yet (`scripts/run_a100.sh`).
- **The end-to-end overheads in `literature_comparison.md` are estimates** (attention-only × attention share), not
  measured end to end.
- **cuDNN's slowdown when the key length changes every chunk** (section 3) favours fp8blk in the global-attention
  streaming table. Section 2's steady-state numbers are the fair kernel comparison.
