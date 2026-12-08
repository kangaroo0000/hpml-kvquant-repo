"""Ring-buffer cache keeps exactly {sink tokens} + {most recent window tokens}.
Runs on CPU:  python tests/test_cache.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from kvq.cache import StreamingKVCache
from kvq.triton_attn import reference_attention

torch.manual_seed(0)
H, D, sink, cap, chunk = 2, 128, 6, 30, 9
dev = "cuda" if torch.cuda.is_available() else "cpu"
ok = True
for mode in ["bf16", "fp8", "int4", "fp8blk"]:
    c = StreamingKVCache(2, cap, sink, H, D, mode=mode, device=dev, v_transposed=(mode in ("fp8", "fp8blk")),
                         block_tokens=8)
    hist_k, hist_v = [], []
    for step in range(7):
        kv = [(torch.randn(1, chunk, H, D, device=dev), torch.randn(1, chunk, H, D, device=dev)) for _ in range(2)]
        kv = [(k.bfloat16(), v.bfloat16()) for k, v in kv]
        c.append(kv)
        hist_k.append(kv[1][0]); hist_v.append(kv[1][1])
        K, V = torch.cat(hist_k, 1), torch.cat(hist_v, 1)
        n = K.shape[1]
        keep = list(range(min(sink, n))) + list(range(max(sink, n - (cap - sink)), n)) if n > cap else list(range(n))
        q = torch.randn(1, 5, H, D, device=dev, dtype=torch.bfloat16)
        if mode == "fp8blk":   # block scales depend on slot layout: compare to BF16 truth instead
            ref_cache = c.get(1).__class__.from_bf16(K[:, keep], V[:, keep], "bf16")
            tol = 8e-2
        else:
            ref_cache = c.get(1).__class__.from_bf16(K[:, keep], V[:, keep], mode, v_transposed=(mode == "fp8"))
            tol = 1e-2
        a = reference_attention(q, c.get(1)).float()
        b = reference_attention(q, ref_cache).float()
        err = ((a - b).norm() / b.norm()).item()
        good = err < tol and c.valid == len(keep)
        ok &= good
    print(f"{mode}: valid={c.valid} seen={c.total_seen} last_err={err:.1e} {'OK' if good else 'BAD'}  bytes={c.nbytes()}")
print("ALL PASS" if ok else "FAILURES"); sys.exit(0 if ok else 1)
