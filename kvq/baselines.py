"""
Literature baselines, implemented so they run on OUR model, prompts and GPU
(the papers use other GPUs and models, so their numbers are context only).

Quantizers (all applied to the cached tokens only; the current chunk stays BF16):
  fp8     e4m3, per (token, head) scale
  rtn     round-to-nearest, asymmetric, per-token groups of `group` channels
          (TempoKV's "RTN"; Tuncer et al.'s default with g=32)
  kivi    KIVI (Liu et al., ICML'24): keys per-CHANNEL over groups of `token_group`
          tokens, values per-token groups. The BF16 residual window of KIVI is the
          current chunk here.
  quarot  QuaRot+RTN: randomized Hadamard rotation of the head dim, then RTN
          (Tuncer et al.'s main scheme)
Bits: 2, 4, 8 for the integer methods.

Bias correction ("Quantized Keys Steal Attention", Tuncer et al. 2026):
  every cached score s_i gets  s_i - b_i,
  b_i ~= 1/(24 d) * sum_j Delta_{i,j}^2 * ||q_j||^2
  (second-order Taylor of the exact term, uniform rounding noise, Delta = step size
  of key group j, q_j = query channels of group j; with QuaRot use the rotated q).

The unfused attention paths here are the baselines; the fused kernel is in triton_attn.py.
"""
import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from .quant import quant_fp8, dequant_fp8


# ---------------- generic integer quantizer ----------------
def _quant_asym(x, bits, dim_group, axis):
    """Asymmetric RTN with groups of `dim_group` along `axis`. Returns dequantized x and step sizes
    broadcast back to x's shape (so Delta for every element)."""
    x = x.float()
    n = x.shape[axis]
    pad = (-n) % dim_group
    if pad:  # pad with the last value (does not change min/max of the group)
        idx = [slice(None)] * x.dim(); idx[axis] = slice(n - 1, n)
        x = torch.cat([x, x[tuple(idx)].expand(*[pad if i == axis % x.dim() else s for i, s in enumerate(x.shape)])], axis)
    shp = list(x.shape)
    ax = axis % x.dim()
    g = x.reshape(*shp[:ax], shp[ax] // dim_group, dim_group, *shp[ax + 1:])
    red = ax + 1
    mn, mx = g.amin(red, keepdim=True), g.amax(red, keepdim=True)
    levels = 2 ** bits - 1
    step = ((mx - mn) / levels).clamp(min=1e-8)
    deq = ((g - mn) / step).round().clamp(0, levels) * step + mn
    deq = deq.reshape(shp)
    step = step.expand_as(g).reshape(shp)
    if pad:
        idx = [slice(None)] * x.dim(); idx[ax] = slice(0, n)
        deq, step = deq[tuple(idx)], step[tuple(idx)]
    return deq, step


_HAD = {}


def random_hadamard(d, device, seed=0):
    """Orthonormal randomized Hadamard R = H diag(s) / sqrt(d) (d a power of 2)."""
    key = (d, str(device), seed)
    if key not in _HAD:
        H = torch.ones(1, 1)
        while H.shape[0] < d:
            H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
        g = torch.Generator().manual_seed(seed)
        s = torch.randint(0, 2, (d,), generator=g).float() * 2 - 1
        _HAD[key] = (H * s[None, :] / math.sqrt(d)).to(device)
    return _HAD[key]


@dataclass
class FakeQuantKV:
    k: torch.Tensor                     # dequantized keys   [B, L, H, D]
    v: torch.Tensor                     # dequantized values [B, L, H, D]
    k_step: Optional[torch.Tensor]      # per-element key step size [B, L, H, D] (None for fp8)
    rot: Optional[torch.Tensor] = None  # QuaRot rotation (keys/queries live in rotated basis for b_i)


def fake_quant_kv(k, v, method="rtn", bits=4, group=32, token_group=32, seed=0) -> FakeQuantKV:
    """Quantize+dequantize cached K/V (BSHD) with a literature method."""
    dt = k.dtype
    if method == "fp8":
        k8, ks = quant_fp8(k); v8, vs = quant_fp8(v)
        return FakeQuantKV(dequant_fp8(k8, ks, dt), dequant_fp8(v8, vs, dt), None)
    if method == "rtn":
        kd, kst = _quant_asym(k, bits, group, -1)
        vd, _ = _quant_asym(v, bits, group, -1)
        return FakeQuantKV(kd.to(dt), vd.to(dt), kst)
    if method == "kivi":
        kd, kst = _quant_asym(k, bits, token_group, 1)      # per channel, groups along tokens
        vd, _ = _quant_asym(v, bits, group, -1)              # per token
        return FakeQuantKV(kd.to(dt), vd.to(dt), kst)
    if method == "quarot":
        R = random_hadamard(k.shape[-1], k.device, seed)
        kr, vr = k.float() @ R, v.float() @ R
        kd, kst = _quant_asym(kr, bits, group, -1)
        vd, _ = _quant_asym(vr, bits, group, -1)
        # keys are returned un-rotated so the model's own attention can use them; the step
        # sizes stay in the rotated basis, together with R, for the bias correction
        return FakeQuantKV((kd @ R.T).to(dt), (vd @ R.T).to(dt), kst, rot=R)
    raise ValueError(method)


# ---------------- attention baselines ----------------
def jensen_bias(q, k_step, rot=None):
    """b[b,h,m,i] = 1/(24 d) sum_c q_c^2 Delta_{i,c}^2  (equivalent to the grouped form)."""
    d = q.shape[-1]
    qq = q.float() @ rot if rot is not None else q.float()
    return torch.einsum("bmhc,bihc->bhmi", qq * qq, k_step.float() ** 2) / (24 * d)


def attention_with_cache(q, ck, cv, fk=None, fv=None, k_step=None, rot=None, bias_corr=False, q_chunk=None):
    """Unfused reference: softmax over [cached ; fresh] with optional Jensen-bias correction
    on cached scores. Explicit scores, chunked over queries. BSHD in/out."""
    if fk is not None and fk.shape[1] > 0:
        K, V = torch.cat([ck, fk], 1), torch.cat([cv, fv], 1)
    else:
        K, V = ck, cv
    if not bias_corr:
        return F.scaled_dot_product_attention(q.transpose(1, 2), K.transpose(1, 2), V.transpose(1, 2)).transpose(1, 2)
    d = q.shape[-1]
    nc = ck.shape[1]
    if q_chunk is None:   # keep the fp32 score block around 1 GB
        q_chunk = max(16, int(2.5e8 // (q.shape[0] * q.shape[2] * K.shape[1])))
    Kt, Vt = K.transpose(1, 2).float(), V.transpose(1, 2).float()      # [B, H, N, D]
    out = torch.empty_like(q)
    for m0 in range(0, q.shape[1], q_chunk):
        qc = q[:, m0:m0 + q_chunk]
        s = (qc.transpose(1, 2).float() @ Kt.transpose(-1, -2)) / math.sqrt(d)   # [B, H, m, N]
        s[..., :nc] -= jensen_bias(qc, k_step, rot)
        out[:, m0:m0 + q_chunk] = (torch.softmax(s, -1) @ Vt).transpose(1, 2).to(q.dtype)
    return out


_flex = None


def flex_attention_with_cache(q, ck, cv, fk, fv, k_step_groups=None, group=32):
    """FlexAttention baseline (what Tuncer et al. use): dequantized cache + fresh chunk,
    optional bias correction as a score_mod. k_step_groups: [B, Nc, H, G] (RTN group steps)."""
    global _flex
    from torch.nn.attention.flex_attention import flex_attention
    if _flex is None:
        # Each (shape, score_mod) is a separate graph. Past dynamo's default recompile limit (8)
        # torch.compile silently runs flex_attention EAGERLY, which materializes the full score
        # matrix (slow and out of memory at long caches). Raise the limit and fail loudly instead.
        import torch._dynamo as _dynamo
        cfg = _dynamo.config
        for name, val in (("recompile_limit", 256), ("cache_size_limit", 256),
                          ("accumulated_recompile_limit", 4096), ("accumulated_cache_size_limit", 4096),
                          ("fail_on_recompile_limit_hit", True), ("suppress_errors", False)):
            if hasattr(cfg, name):
                setattr(cfg, name, val)
        _flex = torch.compile(flex_attention, dynamic=False)
    K, V = torch.cat([ck, fk], 1), torch.cat([cv, fv], 1)
    qT, kT, vT = q.transpose(1, 2), K.transpose(1, 2), V.transpose(1, 2)
    if k_step_groups is None:
        return _flex(qT, kT, vT).transpose(1, 2)
    d = q.shape[-1]
    G = k_step_groups.shape[-1]
    nc = ck.shape[1]
    inv = 1.0 / (24 * d)
    # one 3-D tensor per group, indexed [b, h, idx] (the documented score_mod pattern);
    # a literal index into a 4-D tensor fails to lower on GPU
    qn2 = (q.float() ** 2).reshape(*q.shape[:-1], G, d // G).sum(-1).transpose(1, 2) * inv      # [B,H,Nq,G]
    st2 = torch.zeros(q.shape[0], q.shape[2], K.shape[1], G, device=q.device)
    st2[:, :, :nc] = (k_step_groups.float() ** 2).transpose(1, 2)
    qg = [qn2[..., g].contiguous() for g in range(G)]
    sg = [st2[..., g].contiguous() for g in range(G)]

    if G == 4:
        q0, q1, q2, q3 = qg
        s0, s1, s2, s3 = sg

        def score_mod(score, b, h, qi, ki):
            return score - (q0[b, h, qi] * s0[b, h, ki] + q1[b, h, qi] * s1[b, h, ki]
                            + q2[b, h, qi] * s2[b, h, ki] + q3[b, h, qi] * s3[b, h, ki])
    else:
        def score_mod(score, b, h, qi, ki):
            corr = qg[0][b, h, qi] * sg[0][b, h, ki]
            for g in range(1, G):
                corr = corr + qg[g][b, h, qi] * sg[g][b, h, ki]
            return score - corr

    return _flex(qT, kT, vT, score_mod=score_mod).transpose(1, 2)
