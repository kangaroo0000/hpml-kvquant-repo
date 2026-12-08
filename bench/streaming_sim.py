"""
M5/M6 streaming simulation: LongLive's attention schedule with a real
quantized ring-buffer cache, without the rest of the model.

Per 3-frame chunk (4680 tokens), every one of the 30 layers runs attention
5 times: 4 denoising steps + 1 clean re-encode pass, the last of which commits
the chunk to the cache. Only the self-attention over the cache is timed here,
so the numbers isolate what the project changes. End-to-end frames/s comes
from profile/run_model.py.

Methods
  longlive_ref  BF16 cache, LongLive's reference path: clone the whole cache
                every call, then SDPA (what the released code does)
  bf16_cudnn    BF16 ring cache with a spare chunk slot: the chunk is written next to the
                cache (no concat) and cuDNN attention runs over one contiguous buffer
                -> the fast BF16 baseline
  bf16          BF16 ring cache + our Triton kernel (no clone)
  fp8 / int4    quantized ring cache + our fused kernel
  fp8dot        FP8 cache, FP8 tensor cores (H100 only)
  int4bc        INT4 + fused Jensen-bias correction
  fp8blk        FP8 with one scale per 128-token block (FP8 tensor cores, scalar scales per tile)
  unfused_fp8 / unfused_int4   same quantized ring cache, but dequantized to BF16 in HBM
                every call, then SDPA: the RTN/KIVI-style unfused path whose
                +12-25% latency TempoKV reports

Usage
  # time per chunk as the video grows (LongLive default: sink 3 + window 12 frames)
  python bench/streaming_sim.py --policy window --seconds 60 --out results/m5_stream_window_<gpu>.csv
  # global attention (cache grows with the video)
  python bench/streaming_sim.py --policy global --seconds 30 --out results/m5_stream_global_<gpu>.csv
  # longest video that fits before OOM, global attention, all 30 layers
  python bench/streaming_sim.py --oom --reserve-gb 20 --out results/m6_oom_<gpu>.csv
"""
import argparse, csv, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from kvq.cache import StreamingKVCache
from kvq.triton_attn import fused_kv_attention
from kvq.sdpa import sdpa_bshd

H, D, TOK, LAYERS = 12, 128, 1560, 30
CHUNK_FRAMES, PASSES = 3, 5          # LongLive: 3 latent frames per block, 4 steps + clean pass
LATENT_FPS = 4                       # Wan VAE: 1 latent frame ~ 4 video frames at 16 fps


def sdpa(q, k, v):   # cuDNN first (fastest BF16 on H100 + torch 2.8), FlashAttention fallback
    return sdpa_bshd(q, k, v, "best")


def run_stream(a, method):
    mode = {"longlive_ref": "bf16", "bf16": "bf16", "bf16_cudnn": "bf16", "fp8": "fp8", "int4": "int4", "fp8dot": "fp8",
            "int4bc": "int4", "unfused_fp8": "fp8", "unfused_int4": "int4", "fp8blk": "fp8blk"}[method]
    n_chunks = a.seconds * LATENT_FPS // CHUNK_FRAMES
    if a.policy == "window":
        cap = (a.sink + a.window - CHUNK_FRAMES) * TOK   # window counts the current chunk
        sink = a.sink * TOK
    else:
        cap = n_chunks * CHUNK_FRAMES * TOK
        sink = 0
    L = a.layers
    torch.cuda.reset_peak_memory_stats()
    cache = StreamingKVCache(L, cap, sink, H, D, mode=mode, v_transposed=method in ("fp8dot", "fp8blk"),
                             spare_tokens=CHUNK_FRAMES * TOK if method == "bf16_cudnn" else 0)
    nq = CHUNK_FRAMES * TOK
    q = torch.randn(1, nq, H, D, device="cuda", dtype=torch.bfloat16)
    fk, fv = torch.randn_like(q), torch.randn_like(q)
    rows = []
    for c in range(n_chunks):
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for p in range(PASSES):
            for l in range(L):
                kv = cache.get(l)
                if kv.num_tokens == 0:
                    sdpa(q, fk, fv)
                elif method == "bf16_cudnn":
                    kk, vv = cache.get_with_fresh(l, fk, fv)
                    sdpa(q, kk, vv)
                elif method == "longlive_ref":
                    tk, tv = kv.k.clone(), kv.v.clone()           # LongLive clones the cache every call
                    sdpa(q, torch.cat([tk, fk], 1), torch.cat([tv, fv], 1))
                elif method.startswith("unfused"):
                    kd, vd = kv.dequant()
                    sdpa(q, torch.cat([kd, fk], 1), torch.cat([vd, fv], 1))
                else:
                    fused_kv_attention(q, kv, fk, fv, fp8_dot=(method == "fp8dot"), bias_corr=(method == "int4bc"),
                                       bc_impl=a.bc_impl if method == "int4bc" else None)
        cache.append([(fk, fv)] * L)                                 # commit the chunk
        e.record(); torch.cuda.synchronize()
        ms = s.elapsed_time(e)
        rows.append(dict(gpu=torch.cuda.get_device_name(), policy=a.policy, method=method, chunk=c,
                         video_s=round((c + 1) * CHUNK_FRAMES / LATENT_FPS, 2),
                         cached_tokens=cache.valid, attn_ms_per_chunk=round(ms, 2),
                         cache_gb_all_layers=round(cache.nbytes() / 2**30 * LAYERS / L, 3),
                         peak_alloc_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2)))
    del cache
    torch.cuda.empty_cache()
    return rows


def run_oom(a):
    """Largest global-attention cache (all 30 layers) that fits next to `reserve_gb` of model memory."""
    rows = []
    dev_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    for mode in ("bf16", "fp8", "fp8blk", "int4"):
        reserve = torch.empty(int(a.reserve_gb * 2**30), dtype=torch.uint8, device="cuda")
        frames, best = 12, 0
        while True:
            try:
                c = StreamingKVCache(LAYERS, frames * TOK, 0, H, D, mode=mode)
                # attention workspace for one chunk at this size
                ws = torch.empty(CHUNK_FRAMES * TOK * H * D * 2 * 4, dtype=torch.uint8, device="cuda")
                del c, ws
                best = frames
                frames += 12
            except torch.cuda.OutOfMemoryError:
                break
            finally:
                torch.cuda.empty_cache()
        del reserve
        torch.cuda.empty_cache()
        r = dict(gpu=torch.cuda.get_device_name(), device_gb=round(dev_gb, 1), reserve_gb=a.reserve_gb,
                 mode=mode, max_latent_frames=best, max_video_s=best / LATENT_FPS)
        print(r); rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["window", "global"], default="window")
    ap.add_argument("--sink", type=int, default=3, help="sink frames (LongLive default 3)")
    ap.add_argument("--window", type=int, default=12, help="local window frames incl. current chunk (LongLive 12)")
    ap.add_argument("--seconds", type=int, default=60)
    ap.add_argument("--layers", type=int, default=LAYERS, help="simulate fewer layers to save time; ms scale ~linearly")
    ap.add_argument("--methods", nargs="+", default=["longlive_ref", "bf16_cudnn", "bf16", "unfused_fp8", "unfused_int4",
                                                     "fp8", "fp8dot", "fp8blk", "int4", "int4bc"])
    ap.add_argument("--bc-impl", type=int, default=None, help="bias-correction kernel variant for int4bc")
    ap.add_argument("--oom", action="store_true")
    ap.add_argument("--reserve-gb", type=float, default=20.0,
                    help="memory the model itself needs (weights+activations); measure with profile/run_model.py")
    ap.add_argument("--out", default="results/m5_stream.csv")
    a = ap.parse_args()
    torch.manual_seed(0)
    if a.oom:
        rows = run_oom(a)
    else:
        rows = []
        fp8_tc = torch.cuda.get_device_capability() >= (8, 9)
        for m in a.methods:
            if m in ("fp8dot", "fp8blk") and not fp8_tc:
                print("skip fp8dot: no FP8 tensor cores on this GPU"); continue
            try:
                r = run_stream(a, m)
            except torch.cuda.OutOfMemoryError:
                print(f"{m}: OOM at policy={a.policy} seconds={a.seconds}"); torch.cuda.empty_cache(); continue
            rows += r
            last = r[-1]
            mean = sum(x["attn_ms_per_chunk"] for x in r[1:]) / max(1, len(r) - 1)
            print(f"{m:>12}: mean {mean:8.1f} ms/chunk  last {last['attn_ms_per_chunk']:8.1f} ms  "
                  f"cache {last['cache_gb_all_layers']:.2f} GB (30 layers)  peak {last['peak_alloc_gb']} GB")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
