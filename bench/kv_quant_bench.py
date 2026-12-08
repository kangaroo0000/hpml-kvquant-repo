"""
M2 (midpoint) microbenchmark: UNFUSED low-bit KV-cache attention.
Unchanged from the midpoint checkpoint except the ridge-point note, so the
numbers stay comparable. Rerun it on every new machine/env as the baseline.

Measures cached attention for a streaming video DiT (Wan2.1-1.3B shapes:
12 heads x 128 dim, 1560 tokens per 480p latent frame) with:
  bf16  : BF16 cache -> SDPA (FlashAttention backend on GPU)          [baseline]
  fp8   : FP8-e4m3 cache, per-token-per-head scale -> dequant -> SDPA  [unfused]
  int4  : INT4 cache, group-wise scale/zero, 2 per byte -> unpack -> SDPA [unfused]

Usage:
    python bench/kv_quant_bench.py --out results/m2_unfused_<gpu>.csv
    python bench/kv_quant_bench.py --quick            # small sizes, CPU smoke test
"""
import argparse, csv, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
import torch.nn.functional as F
from kvq.sdpa import sdpa_bhsd

H, D = 12, 128                 # Wan2.1-1.3B attention heads / head dim
TOK_PER_LATENT_FRAME = 1560    # 480p: (480/16) * (832/16)
LAYERS = 30


# ---------------- quantization ----------------
def quant_fp8(x):
    amax = x.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-6)
    scale = amax / 448.0                                  # e4m3 max
    q = (x.float() / scale).to(torch.float8_e4m3fn)
    return q, scale.to(torch.bfloat16)

def dequant_fp8(q, scale):
    return q.to(torch.bfloat16) * scale

def quant_int4(x, group=32):
    B, Hh, N, Dd = x.shape
    g = x.float().reshape(B, Hh, N, Dd // group, group)
    mn, mx = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    scale = ((mx - mn) / 15.0).clamp(min=1e-6)
    q = ((g - mn) / scale).round().clamp(0, 15).to(torch.uint8).reshape(B, Hh, N, Dd)
    packed = q[..., 0::2] | (q[..., 1::2] << 4)
    return packed, scale.to(torch.bfloat16), mn.to(torch.bfloat16)

def dequant_int4(packed, scale, zero, group=32):
    lo, hi = packed & 0xF, packed >> 4
    q = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    B, Hh, N, Dd = q.shape
    g = q.reshape(B, Hh, N, Dd // group, group).to(torch.bfloat16)
    return (g * scale + zero).reshape(B, Hh, N, Dd)

def nbytes(*ts):
    return sum(t.numel() * t.element_size() for t in ts)


# ---------------- timing ----------------
def bench(fn, device, warmup, iters):
    for _ in range(warmup):
        fn()
    times = []
    if device == "cuda":
        torch.cuda.synchronize()
        for _ in range(iters):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); fn(); e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
    else:
        for _ in range(iters):
            t0 = time.perf_counter(); fn(); times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    return times[len(times) // 2]                       # median, ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny sizes for a smoke test")
    ap.add_argument("--nq", type=int, nargs="+", default=[1560, 4680])
    ap.add_argument("--cache-frames", type=int, nargs="+", default=[21, 60, 120, 240])
    ap.add_argument("--group", type=int, default=32)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--out", default="kv_quant_results.csv")
    ap.add_argument("--backend", default="default", choices=["default", "best", "cudnn", "flash"],
                    help="SDPA backend; the midpoint ran 'default' on NGC torch 2.5 (cuDNN-class speed). "
                         "On torch 2.8 use cudnn to match it.")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.quick:
        a.nq, a.cache_frames, a.iters = [64], [2, 4], 3
        tok = 128
    else:
        tok = TOK_PER_LATENT_FRAME
    warmup = 2 if a.quick else 10
    torch.manual_seed(0)

    gpu = torch.cuda.get_device_name() if device == "cuda" else "cpu"
    print(f"device: {gpu} | torch {torch.__version__} | sdpa backend: {a.backend}\n")

    per_tok_bytes = 2 * H * D * 2 * LAYERS
    print(f"[analytical] BF16 KV cache: {per_tok_bytes/1024:.0f} KB/token, "
          f"{per_tok_bytes*TOK_PER_LATENT_FRAME/2**20:.0f} MB/latent frame, "
          f"~{per_tok_bytes*TOK_PER_LATENT_FRAME*4/2**30:.2f} GB per second of video (all {LAYERS} layers)\n")

    rows = []
    hdr = f"{'Nq':>5} {'Nk':>7} {'mode':>5} {'ms':>8} {'slowdown':>8} {'cacheMB':>8} {'compr':>6} {'relerr':>8} {'TFLOP/s':>8} {'AI':>7}"
    print(hdr); print("-" * len(hdr))
    for nq in a.nq:
        for cf in a.cache_frames:
            nk = cf * tok
            try:
                q = torch.randn(1, H, nq, D, device=device, dtype=torch.bfloat16)
                k = torch.randn(1, H, nk, D, device=device, dtype=torch.bfloat16)
                v = torch.randn(1, H, nk, D, device=device, dtype=torch.bfloat16)
                k8, ks8 = quant_fp8(k); v8, vs8 = quant_fp8(v)
                k4, ks4, kz4 = quant_int4(k, a.group); v4, vs4, vz4 = quant_int4(v, a.group)
            except torch.cuda.OutOfMemoryError:
                print(f"{nq:>5} {nk:>7}  OOM, skipping"); torch.cuda.empty_cache(); continue

            att = lambda q_, k_, v_: sdpa_bhsd(q_, k_, v_, a.backend)
            fns = {
                "bf16": lambda: att(q, k, v),
                "fp8":  lambda: att(q, dequant_fp8(k8, ks8), dequant_fp8(v8, vs8)),
                "int4": lambda: att(q, dequant_int4(k4, ks4, kz4, a.group), dequant_int4(v4, vs4, vz4, a.group)),
            }
            sizes = {"bf16": nbytes(k, v),
                     "fp8": nbytes(k8, ks8, v8, vs8),
                     "int4": nbytes(k4, ks4, kz4, v4, vs4, vz4)}
            ref = fns["bf16"]().float()
            flops = 4 * nq * nk * D * H
            base_ms = None
            for mode, fn in fns.items():
                err = ((fn().float() - ref).norm() / ref.norm()).item()
                ms = bench(fn, device, warmup, a.iters)
                base_ms = base_ms or ms
                ai = flops / (sizes[mode] + nbytes(q) * 2)
                r = dict(gpu=gpu, backend=a.backend, nq=nq, nk=nk, mode=mode, ms=round(ms, 4),
                         slowdown=round(ms / base_ms, 3),
                         cache_mb=round(sizes[mode] / 2**20, 2),
                         compression=round(sizes["bf16"] / sizes[mode], 2),
                         rel_err=f"{err:.2e}", tflops=round(flops / ms / 1e9, 1),
                         arith_intensity=round(ai, 1))
                rows.append(r)
                print(f"{nq:>5} {nk:>7} {mode:>5} {ms:>8.3f} {r['slowdown']:>7.2f}x {r['cache_mb']:>8.1f} "
                      f"{r['compression']:>5.2f}x {r['rel_err']:>8} {r['tflops']:>8.1f} {r['arith_intensity']:>7.0f}")
            del q, k, v, k8, v8, k4, v4
            if device == "cuda":
                torch.cuda.empty_cache()
        print()

    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(f"saved {a.out}")
    if device == "cuda":
        print("note: per-layer cache only (1 layer). Ridge points (BF16 dense): "
              "H100 PCIe ~378, H100 SXM ~295, A100 ~153 FLOP/byte.")


if __name__ == "__main__":
    main()
