"""
M3/M4 kernel benchmark: fused low-bit KV-cache attention vs baselines.

Each query chunk attends to [quantized cache ; fresh BF16 chunk], as in
LongLive (the chunk being denoised is not in the cache yet).

Methods (BF16 baselines first; speedups are vs the FASTEST of them, "best_bf16")
  sdpa_cudnn      torch SDPA, cuDNN backend, BF16 buffer holding cache+chunk
                  (fastest on H100 + torch 2.8: ~353 vs ~238 TFLOP/s for the default)
  sdpa_flash      torch SDPA, FlashAttention backend (torch 2.8's default)
  flash_bf16      flash_attn_func (FA2 package, what LongLive calls), if installed
  triton_bf16     our kernel, BF16 cache (shows how far our Triton is from FlashAttention)
  unfused_fp8     dequant FP8 cache -> concat chunk -> SDPA  (midpoint M2 method)
  unfused_int4    same for INT4
  fused_fp8       our kernel, FP8 cache cast to BF16 in registers
  fused_fp8dot    our kernel, FP8 tensor cores, per-token K/V scales, per-row Q scale (sm_89+)
  fused_fp8blk    our kernel, FP8 tensor cores, one scale per 128-token K/V block and per Q tile:
                  no per-element unpack, no per-score scaling (sm_89+)
  fused_int4      our kernel, INT4 unpacked in registers
  fused_int4_bc   + Jensen-bias correction fused (Tuncer et al.)
Literature baselines (unfused, as implemented in the papers)
  flex_int4       dequant INT4 -> FlexAttention (PyTorch), no correction
  flex_int4_bc    dequant INT4 -> FlexAttention with the bias correction as score_mod
                  (Tuncer et al.'s implementation, reported ~5% e2e overhead)
  fa3_bf16 / fa3_fp8   FlashAttention-3 (Hopper) if flash_attn_interface is installed:
                  the hand-written CUDA reference our Triton kernel is compared against

Usage:
  python bench/fused_attn_bench.py --out results/m34_fused_<gpu>.csv
  python bench/fused_attn_bench.py --tune          # sweep tile sizes first, then use --bm/--bn/...
"""
import argparse, csv, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from kvq import QuantKV
from kvq.triton_attn import fused_kv_attention
from kvq.baselines import flex_attention_with_cache
from kvq.sdpa import sdpa_bshd

H, D, TOK = 12, 128, 1560

try:
    from flash_attn import flash_attn_func
except Exception:
    flash_attn_func = None
try:
    import flash_attn_interface as fa3
except Exception:
    fa3 = None


def fa3_call(*args, **kw):
    out = fa3.flash_attn_func(*args, **kw)
    return out[0] if isinstance(out, tuple) else out


def per_head_fp8(x):  # FA3 FP8 wants per-(batch, head) descale factors
    amax = x.abs().amax(dim=(1, 3)).float().clamp(min=1e-6)          # [B, H]
    s = amax / 448.0
    return (x.float() / s[:, None, :, None]).to(torch.float8_e4m3fn), s


def bench(fn, iters, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    return ts[len(ts) // 2]


def sdpa(q, k, v, backend="best"):  # BSHD in/out; "best" = cuDNN, else FlashAttention
    return sdpa_bshd(q, k, v, backend)


BF16_BASELINES = ("sdpa_cudnn", "sdpa_flash", "flash_bf16", "fa3_bf16")


def save(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def tune(args):
    q = torch.randn(1, 4680, H, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 120 * TOK, H, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    fk, fv = q.clone(), q.clone()
    fp8_tc = torch.cuda.get_device_capability() >= (8, 9)
    modes = [("bf16", False), ("fp8", False), ("int4", False), ("int4bc", False)] + \
            ([("fp8", True), ("fp8blk", False)] if fp8_tc else [])
    if args.tune_modes:
        modes = [m for m in modes if (m[0] + ("dot" if m[1] else "")) in args.tune_modes]
    for mode, dot in modes:
        base = "int4" if mode == "int4bc" else mode
        cache = QuantKV.from_bf16(k, v, base, v_transposed=dot or mode == "fp8blk", block_tokens=128)
        best = None
        for impl in ((0, 1, 2) if mode == "int4bc" else (None,)):
            for bm in (64, 128):
                for bn in ((128,) if mode == "fp8blk" else (32, 64, 128)):
                    for w in (4, 8):
                        for st in (2, 3, 4):
                            try:
                                ms = bench(lambda: fused_kv_attention(
                                    q, cache, fk, fv, fp8_dot=dot, bias_corr=(mode == "int4bc"), bc_impl=impl,
                                    block_m=bm, block_n=bn, num_warps=w, num_stages=st), 10, 3)
                            except Exception as ex:  # out of shared memory etc.
                                continue
                            if best is None or ms < best[0]:
                                best = (ms, bm, bn, w, st, impl)
        extra = f" --bc-impl {best[5]}" if mode == "int4bc" else ""
        print(f"{mode}{'+fp8dot' if dot else ''}: best {best[0]:.3f} ms  --bm {best[1]} --bn {best[2]} "
              f"--warps {best[3]} --stages {best[4]}{extra}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nq", type=int, nargs="+", default=[1560, 4680])
    ap.add_argument("--cache-frames", type=int, nargs="+", default=[21, 60, 120, 240])
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--bm", type=int); ap.add_argument("--bn", type=int)
    ap.add_argument("--warps", type=int); ap.add_argument("--stages", type=int)
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--tune-modes", nargs="+", help="subset of: bf16 fp8 int4 int4bc fp8dot fp8blk")
    ap.add_argument("--bc-impl", type=int, default=None, help="bias-correction variant 0/1/2 (see --tune)")
    ap.add_argument("--bc-tiles", type=int, nargs=4, metavar=("BM", "BN", "WARPS", "STAGES"),
                    help="tile config for fused_int4_bc only (from --tune --tune-modes int4bc)")
    ap.add_argument("--only", nargs="+", help="run only these methods (BF16 baselines always run), e.g. "
                                              "--only flex_int4 flex_int4_bc fused_int4 fused_int4_bc")
    ap.add_argument("--no-flex", action="store_true", help="skip FlexAttention baselines (compile is slow)")
    ap.add_argument("--out", default="results/m34_fused.csv")
    a = ap.parse_args()
    assert torch.cuda.is_available(), "GPU benchmark"
    if a.tune:
        return tune(a)

    gpu = torch.cuda.get_device_name()
    fp8_tc = torch.cuda.get_device_capability() >= (8, 9)
    print(f"device: {gpu} | torch {torch.__version__} | fp8 tensor cores: {fp8_tc} | "
          f"flash_attn: {flash_attn_func is not None} | FA3: {fa3 is not None}\n")
    kw = dict(block_m=a.bm, block_n=a.bn, num_warps=a.warps, num_stages=a.stages)
    torch.manual_seed(0)
    rows = []
    hdr = f"{'Nq':>5} {'Ncache':>7} {'method':>13} {'ms':>8} {'vs_bf16*':>8} {'vs_unfused':>10} {'cacheMB':>8} {'relerr':>8} {'TFLOP/s':>8}"
    print(hdr); print("-" * len(hdr))
    for nq in a.nq:
        for cf in a.cache_frames:
            nc = cf * TOK
            try:
                buf_k = torch.randn(1, nc + nq, H, D, device="cuda", dtype=torch.bfloat16)
                buf_v = torch.randn_like(buf_k)
                q = torch.randn(1, nq, H, D, device="cuda", dtype=torch.bfloat16)
                k, v = buf_k[:, :nc], buf_v[:, :nc]
                fk, fv = buf_k[:, nc:], buf_v[:, nc:]
                caches = {m: QuantKV.from_bf16(k, v, m) for m in ("bf16", "fp8", "int4")}
                if fp8_tc:
                    caches["fp8t"] = QuantKV.from_bf16(k, v, "fp8", v_transposed=True)
                    caches["fp8blk"] = QuantKV.from_bf16(k, v, "fp8blk", v_transposed=True, block_tokens=128)
            except torch.cuda.OutOfMemoryError:
                print(f"{nq:>5} {nc:>7} OOM, skipping"); torch.cuda.empty_cache(); continue

            def unfused(c):
                kd, vd = c.dequant()
                return sdpa(q, torch.cat([kd, fk], 1), torch.cat([vd, fv], 1))

            methods = {"sdpa_cudnn": lambda: sdpa(q, buf_k, buf_v, "cudnn"),
                       "sdpa_flash": lambda: sdpa(q, buf_k, buf_v, "flash")}
            if flash_attn_func is not None:
                methods["flash_bf16"] = lambda: flash_attn_func(q, buf_k, buf_v)
            if fa3 is not None and fp8_tc:
                methods["fa3_bf16"] = lambda: fa3_call(q, buf_k, buf_v)
            methods.update({
                "triton_bf16": lambda: fused_kv_attention(q, caches["bf16"], fk, fv, **kw),
                "unfused_fp8": lambda: unfused(caches["fp8"]),
                "unfused_int4": lambda: unfused(caches["int4"]),
                "fused_fp8": lambda: fused_kv_attention(q, caches["fp8"], fk, fv, **kw),
            })
            if fp8_tc:
                methods["fused_fp8dot"] = lambda: fused_kv_attention(q, caches["fp8t"], fk, fv, fp8_dot=True, **kw)
                methods["fused_fp8blk"] = lambda: fused_kv_attention(q, caches["fp8blk"], fk, fv, **kw)
            methods["fused_int4"] = lambda: fused_kv_attention(q, caches["int4"], fk, fv, **kw)
            kw_bc = dict(zip(("block_m", "block_n", "num_warps", "num_stages"), a.bc_tiles)) if a.bc_tiles else kw
            methods["fused_int4_bc"] = lambda: fused_kv_attention(q, caches["int4"], fk, fv, bias_corr=True,
                                                                   bc_impl=a.bc_impl, **kw_bc)
            if not a.no_flex:
                def flex(bc):
                    kd, vd = caches["int4"].dequant()
                    return flex_attention_with_cache(q, kd, vd, fk, fv, caches["int4"].k_scale if bc else None)
                methods["flex_int4"] = lambda: flex(False)
                methods["flex_int4_bc"] = lambda: flex(True)
            if fa3 is not None and fp8_tc:
                q8, qs = per_head_fp8(q); k8, ks_ = per_head_fp8(buf_k); v8, vs_ = per_head_fp8(buf_v)
                methods["fa3_fp8"] = lambda: fa3_call(q8, k8, v8, q_descale=qs, k_descale=ks_, v_descale=vs_)

            if a.only:
                methods = {m: f for m, f in methods.items() if m in BF16_BASELINES or m in a.only}
            cache_bytes = {"fp8blk": caches["fp8blk"].nbytes() if "fp8blk" in caches else 0,
                           "fp8": caches["fp8"].nbytes(), "int4": caches["int4"].nbytes(),
                           "bf16": caches["bf16"].nbytes()}
            ref = sdpa(q, buf_k, buf_v).float()
            flops = 4 * nq * (nc + nq) * D * H
            res = {}
            for name, fn in methods.items():
                try:
                    out = fn()
                    err = rel(out, ref)
                    del out
                    ms = bench(fn, a.iters)
                except Exception as ex:   # incl. OOM: record and keep going
                    print(f"{nq:>5} {nc:>7} {name:>13} FAILED: {type(ex).__name__}: {str(ex)[:80]}")
                    torch.cuda.empty_cache()
                    continue
                res[name] = ms
                fmt = ("int4" if "int4" in name else "fp8blk" if "fp8blk" in name
                       else "fp8" if ("fp8" in name and not name.startswith("fa3")) else "bf16")
                unf = res.get(f"unfused_{'fp8' if fmt == 'fp8blk' else fmt}")
                base = {m: t for m, t in res.items() if m in BF16_BASELINES}
                best_name = min(base, key=base.get)
                r = dict(gpu=gpu, torch=torch.__version__, nq=nq, ncache=nc, method=name, ms=round(ms, 4),
                         best_bf16=best_name, speedup_vs_best_bf16=round(base[best_name] / ms, 3),
                         speedup_vs_unfused=round(unf / ms, 3) if unf and name.startswith("fused") else "",
                         cache_mb=round(cache_bytes[fmt] / 2**20, 1),
                         rel_err_vs_bf16=f"{err:.2e}", tflops=round(flops / ms / 1e9, 1))
                rows.append(r)
                print(f"{nq:>5} {nc:>7} {name:>13} {ms:>8.3f} {r['speedup_vs_best_bf16']:>7.2f}x "
                      f"{(str(r['speedup_vs_unfused']) + 'x') if r['speedup_vs_unfused'] else '':>10} "
                      f"{r['cache_mb']:>8.1f} {r['rel_err_vs_bf16']:>8} {r['tflops']:>8.1f}")
            del buf_k, buf_v, caches
            torch.cuda.empty_cache()
            save(a.out, rows)          # after every shape, so a crash keeps what was measured
        print()

    save(a.out, rows)
    print(f"saved {a.out}   (vs_bf16* = speedup over the fastest BF16 baseline measured for that shape)")


if __name__ == "__main__":
    main()
