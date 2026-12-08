"""Correctness of the fused kernels against the unfused reference.

GPU:  python tests/test_kernels.py
CPU:  TRITON_INTERPRET=1 python tests/test_kernels.py      (small shapes, slow)
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from kvq import QuantKV
from kvq.triton_attn import fused_kv_attention, reference_attention
from kvq.baselines import attention_with_cache

interp = os.environ.get("TRITON_INTERPRET") == "1"
dev = "cpu" if interp else "cuda"
# the CPU interpreter mis-computes bf16 tl.dot, so test fp16 there; GPU tests use bf16
DT = torch.float16 if interp else torch.bfloat16
torch.manual_seed(0)
B, H, D = 1, (2 if interp else 12), 128
cases = [(16, 40, 0), (33, 70, 20)] if interp else [(1560, 32760, 4680), (4680, 93600, 4680), (100, 1000, 37)]
has_fp8_tc = (not interp) and torch.cuda.get_device_capability() >= (8, 9)

def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()

ok = True
for nq, nc, nf in cases:
    q = torch.randn(B, nq, H, D, device=dev, dtype=DT)
    k = torch.randn(B, nc, H, D, device=dev, dtype=DT)
    v = torch.randn(B, nc, H, D, device=dev, dtype=DT)
    fk = torch.randn(B, nf, H, D, device=dev, dtype=DT) if nf else None
    fv = torch.randn(B, nf, H, D, device=dev, dtype=DT) if nf else None
    configs = [("bf16", False, False), ("fp8", False, False), ("fp8sw", False, False), ("int4", False, False),
               ("int4bc", False, False), ("int4bc1", False, False), ("int4bc2", False, False)]
    if has_fp8_tc or interp:
        configs += [("fp8", True, True), ("fp8blk", False, True)]
    for mode, fp8_dot, vt in configs:
        os.environ["KVQ_FP8_SW"] = "1" if mode == "fp8sw" else "0"    # software e4m3 decode (A100 path)
        base_mode = "int4" if mode.startswith("int4bc") else mode.replace("fp8sw", "fp8")
        cache = QuantKV.from_bf16(k, v, base_mode, v_transposed=vt,
                                  block_tokens=16 if interp else 128)
        if mode.startswith("int4bc"):   # Jensen-bias correction vs the explicit-score reference
            kd, vd = cache.dequant()
            step = cache.k_scale.float().repeat_interleave(cache.group, -1)
            ref = attention_with_cache(q, kd, vd, fk, fv, k_step=step, bias_corr=True)
            out = fused_kv_attention(q, cache, fk, fv, bias_corr=True,
                                     bc_impl={"int4bc": 0, "int4bc1": 1, "int4bc2": 2}[mode])
        else:
            ref = reference_attention(q, cache, fk, fv)           # same quantized values, unfused
            out = fused_kv_attention(q, cache, fk, fv, fp8_dot=fp8_dot)
        err = rel(out, ref)
        tol = 1.2e-1 if fp8_dot else 2e-1 if mode == "fp8blk" else 1e-2  # fp8 paths also round Q and P   # fp8_dot also quantizes Q and P (~8% on random data)
        flag = "OK " if err < tol else "BAD"
        ok &= err < tol
        print(f"{flag} nq={nq:5d} nc={nc:6d} nf={nf:5d} {mode:5s} fp8_dot={fp8_dot!s:5s} rel_err_vs_unfused={err:.2e}")
print("ALL PASS" if ok else "FAILURES")
sys.exit(0 if ok else 1)
