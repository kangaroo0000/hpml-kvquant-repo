# Our results vs. the referenced papers

Paper numbers are from other GPUs/models where noted; compare ratios and trends, not absolute values.

## KV-cache compression (INT4, group 32)

| | paper | ours |
|---|---|---|
| RTN/KIVI INT4 compression (TempoKV) | 3.20x | 3.20x |
| FP8 compression | - | 1.97x |

## Latency overhead vs BF16

Baseline: BF16 with cuDNN attention (fastest BF16 on this GPU). `bf16` = our Triton kernel at BF16. Attention-only numbers are from the streaming simulation (LongLive schedule, real quantized cache). The end-to-end estimate scales them by the self-attention share of GPU time measured in the BF16 run (`e2e ~= share x (t_method / t_bf16 - 1)`).

| method | paper e2e overhead | ours: attention-only | ours: e2e estimate |
|---|---|---|---|
| bf16 (global) | - | -6.6% | -1.5% |
| unfused_fp8 (global) | - | +10.7% | +2.4% |
| unfused_int4 (global) | 23.5-25.2% | +32.5% | +7.3% |
| fp8 (global) | goal: < 0 | +48.5% | +10.8% |
| fp8dot (global) | goal: < 0 | +39.0% | +8.7% |
| fp8blk (global) | goal: < 0 | +3.6% | +0.8% |
| int4 (global) | goal: <= 0 | +35.3% | +7.9% |
| int4bc (global) | - | +80.2% | +17.9% |
| bf16 (window) | - | +20.0% | +4.5% |
| unfused_fp8 (window) | - | +38.1% | +8.5% |
| unfused_int4 (window) | 23.5-25.2% | +64.9% | +14.5% |
| fp8 (window) | goal: < 0 | +84.8% | +18.9% |
| fp8dot (window) | goal: < 0 | +48.4% | +10.8% |
| fp8blk (window) | goal: < 0 | +9.5% | +2.1% |
| int4 (window) | goal: <= 0 | +71.5% | +16.0% |
| int4bc (window) | - | +119.8% | +26.7% |

## Jensen-bias correction overhead (Tuncer et al.)

| implementation | overhead vs same path without correction |
|---|---|
| paper: FlexAttention, MAGI-1, e2e | 5% |
| ours, fused Triton, kernel (Nq=1560) | +40.9% |
| ours, fused Triton, kernel (Nq=4680) | +27.7% |

## Frames/s (BF16, full KV)

Forcing-KV: H200, DiT-only FPS. LongLive paper: H100 (variant not stated), video FPS. Ours: H100 PCIe.

| model, length | paper | ours DiT fps | ours video fps | run |
|---|---|---|---|---|
| longlive 5s | 21.85 | 14.81 | 9.88 | h100pcie_ll_bf16_5s |
| longlive 30s | 21.10 | - | 9.28 | h100pcie_ll_bf16_30s |
| longlive 60s | 20.48 | 13.53 | 9.18 | h100pcie_ll_bf16_60s |
| selfforcing 5s | 19.56 | 16.18 | 10.59 | h100pcie_sf_bf16_5s |
| LongLive (paper, video fps) | 20.7 | | | |

## Longest video before OOM (global attention)

| format | paper (TempoKV, Self Forcing) | ours (H100 80 GB, LongLive shapes) |
|---|---|---|
| bf16 | ~815 video frames | 816 video frames (51 s) |
| fp8 | - | 1680 video frames (105 s) |
| fp8blk | - | 1680 video frames (105 s) |
| int4 | - | 2736 video frames (171 s) |

## Quality vs BF16 video (PSNR / LPIPS)

TempoKV: Self Forcing, 717 frames, MovieGen-128. Ours: see run tag (tempokv_* runs follow TempoKV's setting; LongLive runs use LongLive's sink+window).

| ours (tag) | PSNR | LPIPS | paper method | paper PSNR | paper LPIPS |
|---|---|---|---|---|---|
| h100pcie_ll_fp8_30s | 20.34 | 0.196 | - | - | - |
| h100pcie_ll_fp8blk_30s | 19.99 | 0.203 | - | - | - |
| h100pcie_ll_int4_rtn_30s | 19.52 | 0.206 | RTN INT4 | 16.80 | 0.24 |
| h100pcie_tempokv_sf_fp8_45s | 19.09 | 0.185 | - | - | - |
| h100pcie_tempokv_sf_fp8blk_45s | 18.36 | 0.231 | - | - | - |
| h100pcie_tempokv_sf_int2_rtn_45s | 13.15 | 0.495 | RTN INT2 | 12.03 | 0.57 |
| h100pcie_tempokv_sf_int2_rtn_bc_45s | 14.06 | 0.375 | RTN INT2 (paper has no bias corr.) | 12.03 | 0.57 |
| h100pcie_tempokv_sf_int4_kivi_45s | 17.10 | 0.295 | KIVI INT4 | 16.67 | 0.26 |
| h100pcie_tempokv_sf_int4_quarot_45s | 19.31 | 0.160 | QuaRot INT4 | 16.81 | 0.24 |
| h100pcie_tempokv_sf_int4_rtn_45s | 17.48 | 0.208 | RTN INT4 | 16.80 | 0.24 |
