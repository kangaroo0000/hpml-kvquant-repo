# Baselines from the referenced papers

Two kinds of baseline:

1. **Re-run on our setup** (same GPU, model, prompts, seeds). These are the comparisons that count.
2. **Numbers reported in the papers** (`literature_baselines.csv`), for context. They come from other GPUs
   (H200, or one that isn't named) and sometimes other models, so compare ratios and trends with them,
   never absolute milliseconds.

## 1. What we re-implement and run ourselves

| Paper | What we reproduce | Code | Run (step) |
|---|---|---|---|
| KIVI (ICML'24) | keys quantized per channel over 32-token groups, values per token; the current chunk is the BF16 residual | `kvq/baselines.py` `kivi` | A100 `quality`, H100 `tempokv` |
| RTN (as used by TempoKV and Tuncer et al.) | asymmetric round-to-nearest, per-token groups of 32 channels, INT8/4/2 | `kvq/baselines.py` `rtn`; stored format in `kvq/quant.py` | all |
| QuaRot + RTN (Tuncer et al.'s main scheme) | randomized Hadamard rotation of the head dim, then RTN | `kvq/baselines.py` `quarot` | A100 `quality`, H100 `tempokv` |
| Quantized Keys Steal Attention (Tuncer et al.) | Jensen-bias correction `b_i ~= 1/(24d) * sum_j Delta_ij^2 * ‖q_j‖^2` on cached scores. (1) their implementation: FlexAttention `score_mod`, unfused; (2) ours: fused into the Triton kernel as a [BM,16]x[16,BN] matmul | `kvq/baselines.py` (`flex_attention_with_cache`, `attention_with_cache`), `kvq/triton_attn.py` (`bias_corr=True`) | H100 `m34`; quality `*_bc_*` |
| TempoKV, unfused overhead | quantized cache dequantized to BF16 in HBM every call, then SDPA (the RTN/KIVI path that TempoKV measures at +23.5–25.2%) | `bench/streaming_sim.py` `unfused_int4/fp8`, `bench/fused_attn_bench.py` `unfused_*` | H100 `m5`, `m34` |
| TempoKV, evaluation protocol | Self Forcing, 717 video frames (180 latent), 180-frame attention window, first N of the 128 extended MovieGen prompts, PSNR/SSIM/LPIPS against BF16 + the six VBench-Long dimensions | `scripts/run_h100.sh tempokv` | H100 `tempokv` |
| Forcing-KV, speed protocol | BF16 full-KV frames/s, DiT-only, LongLive 5/30/60 s, Self Forcing 5 s | `profile/run_model.py` (`dit_fps`) | H100 `fps` |
| LongLive | the released inference path (it clones the whole cache every call), BF16 frames/s | `streaming_sim.py` `longlive_ref`, `run_model.py` | H100 `m5`, `fps` |
| FlashAttention-2/3 | dense BF16 (FA2, which LongLive uses) and FA3 BF16/FP8 kernel speed (FA3 is optional, built from source) | `bench/fused_attn_bench.py` | H100 `m34` |

**Not re-implemented:** TempoKV's predictive quantizer, QVG and Forcing-KV's pruning. For these we cite the
reported numbers only. Our quantizers need no calibration (scales are computed online per token or per group),
so the 8 calibration prompts from the proposal aren't needed.

## 2. Reported numbers (see `literature_baselines.csv` for the full list)

**TempoKV** (Self-Forcing-Wan-1.3B, 480p, 717 frames, first 128 MovieGen prompts; GPU not named)
- Latency over BF16 (337.9 s): TempoKV +11.9%, QVG +15.5%, RTN/KIVI +23.5–25.2%, QuaRot +103.9%.
- Compression: RTN/KIVI/QuaRot 3.20x at INT4 and 5.33x at INT2; TempoKV up to 6.71x.
- INT4 PSNR / LPIPS: RTN 16.80 / 0.24, KIVI 16.67 / 0.26, QuaRot 16.81 / 0.24, QVG 18.86 / 0.15, TempoKV 24.17 / 0.06.
- Visual Quality (mean of 6 VBench-Long dims): BF16 74.23, RTN INT4 71.14.
- BF16 runs out of memory at about 815 frames.

**Forcing-KV** (one H200, DiT-only FPS, full KV): LongLive 21.85 / 21.10 / 20.48 (5 / 30 / 60 s),
Self Forcing 19.56 / 17.76 (5 / 30 s). Forcing-KV itself reaches 1.27–1.50x, with about 30% less cache memory.

**Quantized Keys Steal Attention** (MAGI-1, INT2 g=32 QuaRot+RTN): PSNR 17.10 → 22.97 and
VBench 70.24 → 78.02 (BF16 78.27) with the correction; about 5% end-to-end overhead in FlexAttention.

**QVG** (self-reported): up to 7x memory reduction with under 4% latency overhead. TempoKV measured QVG at +15.5%.
Report both and say they disagree.

**LongLive** (as cited in our proposal): 20.7 FPS on an H100, 24.8 FPS with FP8 weights.

## Caveats to state in the report

- Our H100 is the **PCIe** card (about 756 BF16 TFLOP/s, 2 TB/s). Forcing-KV used an H200 and TempoKV didn't name
  its GPU, so expect lower absolute FPS; compare speedups.
- Our quality sweeps use N prompts (8–16), not all 128. Say so, and run all 128 only for the final configs if time allows.
- In our model runs the quantization is fake-quant: exact quality effect, but no persistent quantized storage.
  Memory and speed come from `streaming_sim.py`; see the main README.
- Our end-to-end overhead for the unfused path is an estimate: the attention-only overhead times the
  self-attention share of GPU time. TempoKV measures end to end directly.
