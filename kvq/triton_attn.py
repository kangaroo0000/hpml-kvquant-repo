"""
Fused low-bit KV-cache attention (M3 FP8, M4 INT4) in Triton.

One kernel computes softmax(Q K^T) V over TWO key sets in a single online
softmax:
  1. the cached keys/values, stored BF16, FP8 or INT4, dequantized in registers
  2. the fresh keys/values of the current chunk, kept in BF16
so the cache is never expanded back to BF16 in HBM (that is the unfused
overhead measured at the midpoint).

Modes
  bf16           : cache BF16 (same kernel, the fair Triton baseline)
  fp8            : FP8 cache -> cast to BF16 in registers -> BF16 tensor cores
                   (on A100 the e4m3 -> fp32 conversion is done with bit ops)
  fp8 + fp8_dot  : Q and P quantized on the fly, FP8 tensor cores (Hopper only, sm_89+)
  int4           : packed INT4 -> unpack + scale/zero in registers -> BF16 tensor cores
  fp8blk         : FP8 cache with ONE scale per (128-token block, head), Q with one scale per
                   query tile: every scale is a scalar per tile, so Q K^T and P V run on FP8
                   tensor cores with no per-element unpacking or per-score scaling (sm_89+)

All tensors are BSHD ([B, L, H, D]); any strides are accepted.
"""
import math
import os

import torch
import triton
import triton.language as tl

from .quant import QuantKV

MODE_BF16, MODE_FP8, MODE_INT4, MODE_FP8BLK = 0, 1, 2, 3
_MODES = {"bf16": MODE_BF16, "fp8": MODE_FP8, "int4": MODE_INT4, "fp8blk": MODE_FP8BLK}


@triton.jit
def _e4m3_bits_to_f32(u):
    """FP8 e4m3 bit pattern (uint8) -> fp32 without hardware FP8 support (A100).
    Put exp/mantissa into an fp16 bit pattern and fix the bias (7 vs 15) with *2^8;
    this also handles subnormals. NaN (0x7f/0xff) is not special-cased."""
    u = u.to(tl.uint16)
    h = ((u & 0x7F) << 7) | ((u & 0x80) << 8)
    return h.to(tl.float16, bitcast=True).to(tl.float32) * 256.0


@triton.jit
def _load_kv_tile(K, V, Ks, Vs, Kz, Vz, b, h, n0, N,
                  skb, skn, skh, skd, svb, svn, svh, svd,
                  ssb, ssn, ssh, ssg,
                  MODE: tl.constexpr, D: tl.constexpr, GROUP: tl.constexpr,
                  BLOCK_N: tl.constexpr, CDT: tl.constexpr, FP8_SW: tl.constexpr):
    """Returns K tile [BLOCK_N, D], V tile [BLOCK_N, D] (BF16, or raw FP8 for fp8)
    plus per-token scales for fp8 (ones otherwise)."""
    offs_n = n0 + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    if MODE == 2:  # INT4 packed: D/2 bytes per token
        offs_p = tl.arange(0, D // 2)
        kp = tl.load(K + b * skb + h * skh + offs_n[:, None] * skn + offs_p[None, :] * skd,
                     mask=mask_n[:, None], other=0)
        vp = tl.load(V + b * svb + h * svh + offs_n[:, None] * svn + offs_p[None, :] * svd,
                     mask=mask_n[:, None], other=0)
        offs_g = tl.arange(0, D // GROUP)
        sp = b * ssb + h * ssh + offs_n[:, None] * ssn + offs_g[None, :] * ssg
        ks = tl.load(Ks + sp, mask=mask_n[:, None], other=0.0).to(tl.float32)
        kz = tl.load(Kz + sp, mask=mask_n[:, None], other=0.0).to(tl.float32)
        vs = tl.load(Vs + sp, mask=mask_n[:, None], other=0.0).to(tl.float32)
        vz = tl.load(Vz + sp, mask=mask_n[:, None], other=0.0).to(tl.float32)
        # unpack: byte j -> (q[2j], q[2j+1]); join+reshape interleaves back to D
        k = tl.reshape(tl.join(kp & 0xF, kp >> 4), (BLOCK_N, D)).to(tl.float32)
        v = tl.reshape(tl.join(vp & 0xF, vp >> 4), (BLOCK_N, D)).to(tl.float32)
        k = tl.reshape(tl.reshape(k, (BLOCK_N, D // GROUP, GROUP)) * ks[:, :, None] + kz[:, :, None], (BLOCK_N, D))
        v = tl.reshape(tl.reshape(v, (BLOCK_N, D // GROUP, GROUP)) * vs[:, :, None] + vz[:, :, None], (BLOCK_N, D))
        one = tl.full((BLOCK_N,), 1.0, tl.float32)
        return k.to(CDT), v.to(CDT), one, one
    else:
        offs_d = tl.arange(0, D)
        k = tl.load(K + b * skb + h * skh + offs_n[:, None] * skn + offs_d[None, :] * skd,
                    mask=mask_n[:, None], other=0.0)
        v = tl.load(V + b * svb + h * svh + offs_n[:, None] * svn + offs_d[None, :] * svd,
                    mask=mask_n[:, None], other=0.0)
        if MODE == 1:
            if FP8_SW:   # cache passed as uint8 bits
                k = _e4m3_bits_to_f32(k)
                v = _e4m3_bits_to_f32(v)
            sp = b * ssb + h * ssh + offs_n * ssn
            ks = tl.load(Ks + sp, mask=mask_n, other=0.0).to(tl.float32)
            vs = tl.load(Vs + sp, mask=mask_n, other=0.0).to(tl.float32)
        elif MODE == 3:   # one scale per tile (BLOCK_N == block_tokens)
            sp = b * ssb + h * ssh + (n0 // BLOCK_N) * ssn
            ks = tl.load(Ks + sp).to(tl.float32)
            vs = tl.load(Vs + sp).to(tl.float32)
        else:
            ks = tl.full((BLOCK_N,), 1.0, tl.float32)
            vs = tl.full((BLOCK_N,), 1.0, tl.float32)
        return k, v, ks, vs


@triton.jit
def _attn_block(acc, m_i, l_i, q, q_scale, k, v, ks, vs, n0, N, qk_scale, corr,
                MODE: tl.constexpr, FP8_DOT: tl.constexpr, BLOCK_N: tl.constexpr, CDT: tl.constexpr):
    offs_n = n0 + tl.arange(0, BLOCK_N)
    if MODE == 3:
        # all scales are scalars for this tile: one multiply folded with the softmax scale
        s = tl.dot(q, tl.trans(k)) * (q_scale * ks * qk_scale)
    elif FP8_DOT:
        s = tl.dot(q, tl.trans(k)) * (q_scale[:, None] * ks[None, :]) * qk_scale
    else:
        if MODE == 1:
            k = k.to(CDT)
        s = tl.dot(q, tl.trans(k)) * ks[None, :] * qk_scale
    s = s - corr                     # corr: Jensen-bias term (log2 units), 0 for fresh keys
    s = tl.where(offs_n[None, :] < N, s, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    alpha = tl.math.exp2(m_i - m_new)
    p = tl.math.exp2(s - m_new[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None]
    if MODE == 3:
        # P in [0, 1] goes straight to e4m3; the V block scale is a scalar
        acc += tl.dot(p.to(tl.float8e4nv), v) * vs
    elif MODE == 1:
        # per-token V scale lies on the reduction axis: fold it into P
        p = p * vs[None, :]
        if FP8_DOT:
            vmax = tl.max(vs, 0) + 1e-20           # keep P*vs in [0, 1] for e4m3
            acc += tl.dot((p / vmax).to(tl.float8e4nv), v) * vmax
        else:
            acc += tl.dot(p.to(CDT), v.to(CDT))
    else:
        acc += tl.dot(p.to(CDT), v)
    return acc, m_new, l_i


@triton.jit
def _fused_kv_attn_kernel(
    Q, O,
    Kc, Vc, Ksc, Vsc, Kzc, Vzc,            # cache (quantized)
    Kf, Vf,                                 # fresh chunk (BF16), may be empty
    QN2,                                    # [B, Nq, H, 16] squared query-group norms (bias correction)
    sm_scale, Nq, Nc, Nf, H,
    sqb, sqn, sqh, sqd,
    sob, son, soh, sod,
    skb, skn, skh, skd,
    svb, svn, svh, svd,
    ssb, ssn, ssh, ssg,
    sfkb, sfkn, sfkh, sfkd,
    sfvb, sfvn, sfvh, sfvd,
    sqnb, sqnn, sqnh,
    MODE: tl.constexpr, FP8_DOT: tl.constexpr, GROUP: tl.constexpr, FP8_SW: tl.constexpr,
    BIAS_CORR: tl.constexpr, BC_IMPL: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    CDT: tl.constexpr = Q.dtype.element_ty
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    mask_m = offs_m < Nq

    q = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * sqn + offs_d[None, :] * sqd,
                mask=mask_m[:, None], other=0.0)
    qk_scale = sm_scale * 1.44269504089  # log2(e)

    q_scale = tl.full((BLOCK_M,), 1.0, tl.float32)
    q_lp = q
    if FP8_DOT:
        q_scale = tl.maximum(tl.max(tl.abs(q.to(tl.float32)), 1), 1e-6) / 448.0
        q_lp = (q.to(tl.float32) / q_scale[:, None]).to(tl.float8e4nv)
    q_scale_t = 1.0
    if MODE == 3:   # one scale for the whole query tile
        q_scale_t = tl.maximum(tl.max(tl.abs(q.to(tl.float32))), 1e-6) / 448.0
        q_lp = (q.to(tl.float32) / q_scale_t).to(tl.float8e4nv)

    m_i = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, D), tl.float32)

    if BIAS_CORR:
        # b[m, i] = 1/(24 d) * sum_j Delta[i, j]^2 * ||q_m,j||^2   (log2 units: * log2 e)
        # BC_IMPL 0: [BM,16]x[16,BN] fp32 (tf32) dot   1: same in fp16 (one tensor-core k-step)
        #         2: G=4 outer products on CUDA cores (no dot, no padded loads)
        offs_g16 = tl.arange(0, 16)
        corr_scale = 1.44269504089 / (24.0 * D)
        qn2 = tl.load(QN2 + b * sqnb + h * sqnh + offs_m[:, None] * sqnn + offs_g16[None, :],
                      mask=mask_m[:, None], other=0.0) * corr_scale
        if BC_IMPL == 1:
            qn2 = qn2.to(tl.float16)
        if BC_IMPL == 2:
            gsel = offs_g16[None, :]
            qg0 = tl.sum(tl.where(gsel == 0, qn2, 0.0), 1)
            qg1 = tl.sum(tl.where(gsel == 1, qn2, 0.0), 1)
            qg2 = tl.sum(tl.where(gsel == 2, qn2, 0.0), 1)
            qg3 = tl.sum(tl.where(gsel == 3, qn2, 0.0), 1)

    # 1) quantized cache
    for n0 in range(0, Nc, BLOCK_N):
        corr = 0.0
        if BIAS_CORR:
            offs_nb = n0 + tl.arange(0, BLOCK_N)
            if BC_IMPL == 2:
                sb = Ksc + b * ssb + h * ssh + offs_nb * ssn
                mn = offs_nb < Nc
                s0 = tl.load(sb, mask=mn, other=0.0).to(tl.float32)
                s1 = tl.load(sb + ssg, mask=mn, other=0.0).to(tl.float32)
                s2 = tl.load(sb + 2 * ssg, mask=mn, other=0.0).to(tl.float32)
                s3 = tl.load(sb + 3 * ssg, mask=mn, other=0.0).to(tl.float32)
                corr = (qg0[:, None] * (s0 * s0)[None, :] + qg1[:, None] * (s1 * s1)[None, :]
                        + qg2[:, None] * (s2 * s2)[None, :] + qg3[:, None] * (s3 * s3)[None, :])
            else:
                st = tl.load(Ksc + b * ssb + h * ssh + offs_nb[:, None] * ssn + offs_g16[None, :] * ssg,
                             mask=(offs_nb[:, None] < Nc) & (offs_g16[None, :] < D // GROUP),
                             other=0.0).to(tl.float32)
                if BC_IMPL == 1:
                    corr = tl.dot(qn2, tl.trans((st * st).to(tl.float16)))
                else:
                    corr = tl.dot(qn2, tl.trans(st * st))
        k, v, ks, vs = _load_kv_tile(Kc, Vc, Ksc, Vsc, Kzc, Vzc, b, h, n0, Nc,
                                     skb, skn, skh, skd, svb, svn, svh, svd,
                                     ssb, ssn, ssh, ssg, MODE, D, GROUP, BLOCK_N, CDT, FP8_SW)
        if MODE == 3:
            acc, m_i, l_i = _attn_block(acc, m_i, l_i, q_lp, q_scale_t, k, v, ks, vs, n0, Nc, qk_scale, corr,
                                        MODE, False, BLOCK_N, CDT)
        else:
            acc, m_i, l_i = _attn_block(acc, m_i, l_i, q_lp, q_scale, k, v, ks, vs, n0, Nc, qk_scale, corr,
                                        MODE, FP8_DOT and MODE == 1, BLOCK_N, CDT)
    # 2) fresh BF16 chunk (same online softmax)
    for n0 in range(0, Nf, BLOCK_N):
        k, v, ks, vs = _load_kv_tile(Kf, Vf, Kf, Vf, Kf, Vf, b, h, n0, Nf,
                                     sfkb, sfkn, sfkh, sfkd, sfvb, sfvn, sfvh, sfvd,
                                     0, 0, 0, 0, 0, D, GROUP, BLOCK_N, CDT, False)
        acc, m_i, l_i = _attn_block(acc, m_i, l_i, q, q_scale, k, v, ks, vs, n0, Nf, qk_scale, 0.0,
                                    0, False, BLOCK_N, CDT)

    acc = acc / l_i[:, None]
    tl.store(O + b * sob + h * soh + offs_m[:, None] * son + offs_d[None, :] * sod,
             acc.to(O.dtype.element_ty), mask=mask_m[:, None])


def _default_blocks(mode, fp8_dot=False):
    if os.environ.get("TRITON_INTERPRET") == "1":
        return 16, 16, 4, 1
    # tuned on H100 PCIe, Nq=4680, Ncache=187200 (logs/tune_h100pcie.log)
    if fp8_dot or mode == "fp8blk":
        return 128, 128, 8, 3
    return {"bf16": (128, 64, 8, 4), "fp8": (128, 32, 4, 4), "int4": (128, 32, 4, 3)}[mode]


def fused_kv_attention(q, cache: QuantKV, fresh_k=None, fresh_v=None, sm_scale=None,
                       fp8_dot=False, bias_corr=False, bc_impl=None, block_m=None, block_n=None, num_warps=None, num_stages=None):
    """q: [B, Nq, H, D] BF16 (or FP16; compute dtype follows q). cache: QuantKV over Nc tokens. fresh_k/v: [B, Nf, H, D] BF16 or None.
    Returns [B, Nq, H, D] BF16 = softmax(q [cache; fresh]^T) [cache; fresh].
    bias_corr: subtract the Jensen-bias term of Tuncer et al. from cached scores (INT4 only)."""
    B, Nq, H, D = q.shape
    mode = cache.mode
    if fp8_dot and mode != "fp8":
        raise ValueError("fp8_dot only applies to the fp8 cache")
    sm_scale = sm_scale if sm_scale is not None else 1.0 / math.sqrt(D)
    o = torch.empty_like(q)

    Nc = cache.num_tokens
    if fresh_k is None:
        fresh_k = q.new_empty((B, 0, H, D))
        fresh_v = q.new_empty((B, 0, H, D))
    Nf = fresh_k.shape[1]

    if mode == "int4":
        ksc, vsc, kzc, vzc = cache.k_scale, cache.v_scale, cache.k_zero, cache.v_zero
        ss = ksc.stride()
        assert cache.v_scale.stride() == ss and cache.k_zero.stride() == ss
    elif mode in ("fp8", "fp8blk"):
        ksc, vsc = cache.k_scale, cache.v_scale
        kzc, vzc = ksc, vsc
        ss = (*ksc.stride(), 0)
        assert vsc.stride() == ksc.stride()
    else:
        ksc = vsc = kzc = vzc = cache.k
        ss = (0, 0, 0, 0)

    # GPUs without FP8 support (A100, sm_80) get the cache as raw bits and convert in software
    if mode == "fp8blk" and q.is_cuda and torch.cuda.get_device_capability(q.device) < (8, 9):
        raise ValueError("fp8blk needs FP8 tensor cores (sm_89+)")
    fp8_sw = mode == "fp8" and (os.environ.get("KVQ_FP8_SW") == "1" or
                                (q.is_cuda and torch.cuda.get_device_capability(q.device) < (8, 9)))
    if fp8_sw and fp8_dot:
        raise ValueError("fp8_dot needs FP8 tensor cores (sm_89+)")
    kc, vc = (cache.k.view(torch.uint8), cache.v.view(torch.uint8)) if fp8_sw else (cache.k, cache.v)

    if bias_corr:
        if mode != "int4":
            raise ValueError("bias_corr implemented for the INT4 (RTN group) cache")
        G = D // cache.group
        assert G <= 16
        bc_impl = int(os.environ.get("KVQ_BC_IMPL", 1)) if bc_impl is None else bc_impl
        if bc_impl == 2 and G != 4:
            bc_impl = 1
        qn2 = torch.zeros(B, Nq, H, 16, device=q.device, dtype=torch.float32)
        qn2[..., :G] = (q.float() ** 2).reshape(B, Nq, H, G, cache.group).sum(-1)
        qn2_strides = qn2.stride()[:3]
    else:
        qn2, qn2_strides = q, (0, 0, 0)
        bc_impl = 0

    dbm, dbn, dw, dst = _default_blocks(mode, fp8_dot)
    BM, BN = block_m or dbm, block_n or dbn
    if mode == "fp8blk":
        BN = cache.block_tokens          # one K/V scale per tile
    grid = (triton.cdiv(Nq, BM), B * H)
    _fused_kv_attn_kernel[grid](
        q, o, kc, vc, ksc, vsc, kzc, vzc, fresh_k, fresh_v, qn2,
        sm_scale, Nq, Nc, Nf, H,
        *q.stride(), *o.stride(), *kc.stride(), *vc.stride(), *ss,
        *fresh_k.stride(), *fresh_v.stride(), *qn2_strides,
        MODE=_MODES[mode], FP8_DOT=bool(fp8_dot), GROUP=cache.group, FP8_SW=fp8_sw, BIAS_CORR=bool(bias_corr), BC_IMPL=bc_impl, D=D,
        BLOCK_M=BM, BLOCK_N=BN,
        num_warps=num_warps or dw, num_stages=num_stages or dst,
    )
    return o


def reference_attention(q, cache: QuantKV, fresh_k=None, fresh_v=None, sm_scale=None):
    """Unfused reference: dequantize the cache to BF16 in HBM, concat, SDPA."""
    k, v = cache.dequant()
    if fresh_k is not None and fresh_k.shape[1] > 0:
        k, v = torch.cat([k, fresh_k], 1), torch.cat([v, fresh_v], 1)
    out = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=sm_scale)
    return out.transpose(1, 2)
