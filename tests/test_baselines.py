"""Literature baselines: quantizer sanity + bias correction math. CPU: python tests/test_baselines.py"""
import os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from kvq.baselines import fake_quant_kv, attention_with_cache, jensen_bias

torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
B, L, H, D = 1, 1560 + 7, 2, 128          # L not a multiple of 32 on purpose (KIVI token groups)
k = torch.randn(B, L, H, D, device=dev) * torch.linspace(0.2, 3, D, device=dev)  # channel outliers
v = torch.randn(B, L, H, D, device=dev)
ok = True
print(f"{'method':>8} {'bits':>4} {'K rel err':>10} {'V rel err':>10}")
for method in ["fp8", "rtn", "kivi", "quarot"]:
    for bits in ([8] if method == "fp8" else [2, 4, 8]):
        fq = fake_quant_kv(k, v, method, bits)
        ek = ((fq.k - k).norm() / k.norm()).item(); ev = ((fq.v - v).norm() / v.norm()).item()
        print(f"{method:>8} {bits:>4} {ek:>10.4f} {ev:>10.4f}")
        ok &= fq.k.shape == k.shape and ek < (0.05 if method == "fp8" else {2: 0.6, 4: 0.12, 8: 0.01}[bits])

# Jensen bias: Monte-Carlo check that E[exp(s + delta - b)] ~= exp(s) under uniform noise
q = torch.randn(1, 4, 1, D, dtype=torch.float64)
kk = torch.randn(1, 1, 1, D, dtype=torch.float64)
step = torch.full((1, 1, 1, D), 0.4, dtype=torch.float64)
s = (q[0, :, 0] @ kk[0, 0, 0]) / math.sqrt(D)
noise = (torch.rand(200000, D, dtype=torch.float64) - 0.5) * 0.4
sn = (q[0, :, 0] @ (kk[0, 0, 0] + noise).T).T / math.sqrt(D)          # [N, 4]
b = jensen_bias(q, step)[0, 0, :, 0]
raw = (torch.exp(sn).mean(0) / torch.exp(s)).tolist()
cor = (torch.exp(sn - b).mean(0) / torch.exp(s)).tolist()
print("E[exp]/exp without correction:", [round(x, 4) for x in raw])
print("E[exp]/exp with correction:   ", [round(x, 4) for x in cor])
ok &= all(abs(c - 1) < 0.01 for c in cor) and all(r > 1.0 for r in raw)
print("ALL PASS" if ok else "FAILURES"); sys.exit(0 if ok else 1)
