# Engineering notes

These are the decisions and surprises behind the results, roughly in the order they happened. Several of them
belong in the report's discussion section.

## Environment

- **torch 2.8 instead of the midpoint's NGC torch 2.5.** LongLive needs torch 2.8 and flash-attn. The midpoint
  numbers were re-measured on the new environment (`m2`); see RESULTS §1.
- **RunPod's global volume (`/workspace`) refuses `chmod`/`utime`.** That breaks venvs, `git clone` and `pip`, so
  everything is installed on the container disk (`/root/work`). Only `tar` archives of the results go to the volume.
  `setup/setup_runpod.sh` and `setup/env_runpod.sh` do this.
- **`huggingface-cli` was renamed to `hf`** in recent `huggingface_hub`, so the setup uses `hf download`.
- **The latest `torchao` (0.18) needs torch ≥ 2.11, and `transformers` imports it whenever it is installed.**
  Nothing in LongLive or Self Forcing uses it, so the installer drops it from their requirements.
- **The H100 PCIe host was capped at 310 W.** Clocks stayed at the 1755 MHz maximum, and fifteen back-to-back runs
  of the FP8 kernel varied by less than 2%, so the cap did not throttle anything measurable.

## The BF16 baseline is cuDNN

With torch 2.8 on the H100, SDPA picks FlashAttention by default, which reaches about 238 TFLOP/s. The flash-attn
package reaches about 251. cuDNN attention, selected explicitly, reaches about 353. All speedups use the fastest
BF16 kernel measured (`speedup_vs_best_bf16`), and the unfused baselines use cuDNN too
(`kvq/sdpa.py`, backend `"best"` = cuDNN, then FlashAttention). Comparing against the default backend would have
inflated every speedup by about 1.5×.

## Why fused-with-unpack loses, and why `fp8blk` exists

First tuning at Nq=4680, 187,200 cached tokens: Triton BF16 18.6 ms, FP8-dot with per-token scales 23.5,
INT4 28.7, FP8 cast to BF16 32.1, cuDNN about 15 ms. The kernel tiles queries in blocks of 128, and every tile
unpacks the entire cache again, 37 times at Nq=4680. The unfused path unpacks once and writes BF16. Cached
attention here is compute-bound (arithmetic intensity about Nq FLOP/byte, far above the H100 ridge point), so the
repeated unpacking ALU work costs more than the memory bandwidth it saves. Per-token scales lie on the reduction
axis, so they also add a multiply per score.

`fp8blk` removes both costs. K and V share one scale per 128-token block, and Q one scale per query tile. Every
scale is then a scalar per tile, folded into the softmax scale (for QKᵀ) and into a single multiply on the P·V
result, and both matmuls run on FP8 tensor cores with no per-element work. V is stored transposed, because Hopper
FP8 wgmma wants the P·V operand K-major. Block scales do raise the storage error slightly. Because of the ring
buffer, a chunk write can cover a block only partially, so the cache re-quantizes the (at most two) partially
covered blocks on write (`kvq/cache.py::_write_blocks`).

An INT4 analogue is the natural next step: KIVI-style per-channel key scales can be folded into Q, leaving keys
only an integer-to-float conversion. It is not implemented.

## Jensen-bias correction

`b_i ≈ 1/(24d) Σ_j Δ_ij² ‖q_j‖²` per cached score (Tuncer et al., grouped form). In the kernel it is a
[BM,16]×[16,BN] matmul: squared query-group norms (precomputed, padded to 16) times squared key step sizes
(loaded from the INT4 scales). Three variants exist (`bc_impl` 0: FP32/TF32 dot, 1: FP16 tensor-core dot,
2: G=4 outer products). Tuning picked 1. Before tuning it cost +80% in the global streaming run; after, +28% at
kernel level. A Monte-Carlo test (`tests/test_baselines.py`) checks that the correction removes the
`E[exp(s + noise)] > exp(s)` bias: the ratio goes from 1.006–1.008 to 1.000.

## FlexAttention baseline pitfalls

- **Silent eager fallback.** torch.compile stops compiling after 8 distinct graphs (dynamo's recompile limit) and
  silently runs `flex_attention` eagerly. Eager mode materializes the full score matrix: slow, and out of memory at
  long caches. `kvq/baselines.py` raises the limit and sets `fail_on_recompile_limit_hit`, so this fails loudly
  instead.
- **Indexing in `score_mod`.** A literal index into a captured 4-D tensor (`qn2[b, h, qi, 0]`) failed to lower on
  GPU, although it worked on CPU. The fix uses one 3-D tensor per group, indexed `[b, h, idx]`.

## Streaming measurements

- **cuDNN slows down when the key length changes every chunk.** With global attention, cuDNN averaged about
  15.2 ms per call in the streaming loop against 11.5 expected. `tools/diag_stream.py` shows parity in steady
  state (12.07 vs 11.82 ms). Our best guess is that cuDNN builds a new plan for each new key length. Report both
  numbers, and use the steady-state one for kernel claims.
- **Use medians.** Individual chunks for the FP8 tensor-core paths occasionally took about 2× as long (e.g.
  chunk 35). The spikes did not reproduce in isolation, so the tables use medians.

## Bugs found during the runs (fixed in this repo)

- **Relative `--prompt-file` broke after `chdir`.** `run_model.py` moved into the model repo before turning the
  path absolute.
- **The `fp8q` step overwrote the timed `h100pcie_ll_bf16_30s` run** with an untimed one. It now uses
  `_qref`. The lost DiT fps value (13.66) is recorded in RESULTS §4.
- **The kernel sweep crashed on out-of-memory** in FlexAttention's eager fallback, and wrote its CSV only at the
  end. It now saves after every shape and records failures as FAILED rows.
- **The CPU interpreter's bf16 `tl.dot` returns garbage** (Triton 3.9). CPU tests run in fp16, and the kernel's
  compute dtype follows Q.

## Integration status

`profile/run_model.py` patches `wan.modules.causal_model.attention`. For every self-attention call it splits K/V
into cached tokens and the current chunk (always the tail), quantizes the cached part, and either dequantizes it
back (`fakequant`) or calls the fused kernel. Quality is therefore exact, but the model's cache stays BF16. Keeping
it quantized would mean replacing LongLive's `kv_cache` dict with `kvq.cache.StreamingKVCache` inside
`CausalWanSelfAttention.forward` (its clone/roll eviction becomes the ring buffer). That is not done.
