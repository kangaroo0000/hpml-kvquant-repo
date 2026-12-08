"""
Diagnose two things seen in m5 (global attention, H100 PCIe):
 1. cuDNN BF16 costs ~15 ms/call in the streaming loop at 140k cached tokens but should
    be ~11.5 ms from the isolated sweep. Is it the cache view, the backend falling back, or
    the 30-layer loop?
 2. FP8 tensor-core paths (fp8blk, fp8dot) show isolated slow chunks (e.g. 3944 vs ~2000 ms).
    Power/clock throttling at the 310 W cap?
   python bench/diag_stream.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch

from kvq.cache import StreamingKVCache
from kvq.sdpa import sdpa_bshd
from kvq.triton_attn import fused_kv_attention

H, D, NQ = 12, 128, 4680
NC = 30 * NQ                 # cache after 30 chunks (~22 s of video)
LAYERS = int(os.environ.get("DIAG_LAYERS", 30))
dev = "cuda"


def timed(fn, n=20, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(n):
        fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / n


def nvml():
    try:
        return f"{torch.cuda.clock_rate()} MHz, {torch.cuda.power_draw() / 1000:.0f} W"
    except Exception:
        return "n/a"


torch.manual_seed(0)
q = torch.randn(1, NQ, H, D, device=dev, dtype=torch.bfloat16)
fk, fv = torch.randn_like(q), torch.randn_like(q)
k = torch.randn(1, NC, H, D, device=dev, dtype=torch.bfloat16)
v = torch.randn_like(k)

print(f"--- 1 layer, {NC} cached + {NQ} fresh tokens ---")
kk, vv = torch.cat([k, fk], 1), torch.cat([v, fv], 1)
print(f"cudnn, fresh contiguous tensor : {timed(lambda: sdpa_bshd(q, kk, vv, 'cudnn')):.2f} ms")
c = StreamingKVCache(1, NC, 0, H, D, mode="bf16", spare_tokens=NQ, device=dev)
c.append([(k, v)])
ck, cv = c.get_with_fresh(0, fk, fv)
print(f"cache view contiguous?         : k {ck.is_contiguous()}  strides {ck.stride()}")
print(f"cudnn, cache view              : {timed(lambda: sdpa_bshd(q, ck, cv, 'cudnn')):.2f} ms")
print(f"best (cudnn->flash), cache view: {timed(lambda: sdpa_bshd(q, ck, cv, 'best')):.2f} ms")
print(f"get_with_fresh + cudnn         : {timed(lambda: sdpa_bshd(q, *c.get_with_fresh(0, fk, fv), 'cudnn')):.2f} ms")
cb = StreamingKVCache(1, NC, 0, H, D, mode="fp8blk", v_transposed=True, device=dev)
cb.append([(k, v)])
print(f"fp8blk fused, ring cache       : {timed(lambda: fused_kv_attention(q, cb.get(0), fk, fv)):.2f} ms")
del c, cb, kk, vv
torch.cuda.empty_cache()

print(f"\n--- {LAYERS} layers, distinct caches, like the streaming loop (ms per call) ---")
cs = StreamingKVCache(LAYERS, NC, 0, H, D, mode="bf16", spare_tokens=NQ, device=dev)
cs.append([(k, v)] * LAYERS)
def loop_cudnn():
    for l in range(LAYERS):
        sdpa_bshd(q, *cs.get_with_fresh(l, fk, fv), "cudnn")
print(f"cudnn over {LAYERS} layers : {timed(loop_cudnn, 3, 1) / LAYERS:.2f} ms/call   [{nvml()}]")
del cs
torch.cuda.empty_cache()
cb = StreamingKVCache(LAYERS, NC, 0, H, D, mode="fp8blk", v_transposed=True, device=dev)
cb.append([(k, v)] * LAYERS)
def loop_blk():
    for l in range(LAYERS):
        fused_kv_attention(q, cb.get(l), fk, fv)
print(f"fp8blk over {LAYERS} layers: {timed(loop_blk, 3, 1) / LAYERS:.2f} ms/call   [{nvml()}]")

print("\n--- throttling: 15 repeats of the fp8blk 30-layer loop ---")
for i in range(15):
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record(); loop_blk(); e.record(); torch.cuda.synchronize()
    print(f"  rep {i:2d}: {s.elapsed_time(e) / LAYERS:6.2f} ms/call   [{nvml()}]")
