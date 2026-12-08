"""
KV-cache quantization (PyTorch reference).

Layout everywhere is BSHD = [batch, tokens, heads, head_dim], which is how
Self Forcing / LongLive store their cache (kv_cache["k"]: [B, L, 12, 128]).

FP8  : e4m3, one scale per (token, head)            -> scale [B, L, H]
INT4 : asymmetric, `group` channels share scale/zero -> scale, zero [B, L, H, D/group]
       two 4-bit values per uint8: byte j = q[2j] | q[2j+1] << 4

For the FP8 tensor-core path (FP8_DOT in the kernel) V is stored transposed
(physical [B, H, D, L]) because Hopper FP8 wgmma wants the P@V operand K-major.
`QuantKV.v` is then a strided view with the logical BSHD shape.
"""
from dataclasses import dataclass
from typing import Optional

import torch

FP8_MAX = 448.0  # e4m3fn


def quant_fp8(x: torch.Tensor):
    amax = x.abs().amax(dim=-1).float().clamp(min=1e-6)            # [B, L, H]
    scale = amax / FP8_MAX
    q = (x.float() / scale[..., None]).to(torch.float8_e4m3fn)
    return q, scale.to(torch.bfloat16)


def dequant_fp8(q, scale, dtype=torch.bfloat16):
    return (q.float() * scale[..., None].float()).to(dtype)


def quant_fp8_block(x: torch.Tensor, block_tokens: int = 128):
    """FP8 e4m3 with ONE scale per (block of `block_tokens` tokens, head): scale [B, ceil(L/bt), H].
    Lets the kernel fold K/V scales into scalars per tile (no per-score multiply)."""
    B, L, H, D = x.shape
    nb = -(-L // block_tokens)
    pad = nb * block_tokens - L
    xp = torch.nn.functional.pad(x.float(), (0, 0, 0, 0, 0, pad)) if pad else x.float()
    xb = xp.reshape(B, nb, block_tokens, H, D)
    scale = xb.abs().amax(dim=(2, 4)).clamp(min=1e-6) / FP8_MAX            # [B, nb, H]
    q = (xb / scale[:, :, None, :, None]).to(torch.float8_e4m3fn).reshape(B, nb * block_tokens, H, D)[:, :L]
    return q, scale.to(torch.float32)


def dequant_fp8_block(q, scale, block_tokens, dtype=torch.bfloat16):
    L = q.shape[1]
    s = scale.repeat_interleave(block_tokens, dim=1)[:, :L]
    return (q.float() * s[..., None]).to(dtype)


def quant_int4(x: torch.Tensor, group: int = 32):
    B, L, H, D = x.shape
    g = x.float().reshape(B, L, H, D // group, group)
    mn, mx = g.amin(-1), g.amax(-1)
    scale = ((mx - mn) / 15.0).clamp(min=1e-6)
    q = ((g - mn[..., None]) / scale[..., None]).round().clamp(0, 15).to(torch.uint8).reshape(B, L, H, D)
    packed = q[..., 0::2] | (q[..., 1::2] << 4)
    return packed, scale.to(torch.bfloat16), mn.to(torch.bfloat16)


def dequant_int4(packed, scale, zero, group: int = 32, dtype=torch.bfloat16):
    lo, hi = packed & 0xF, packed >> 4
    q = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    B, L, H, D = q.shape
    g = q.reshape(B, L, H, D // group, group).float()
    return (g * scale[..., None].float() + zero[..., None].float()).reshape(B, L, H, D).to(dtype)


def nbytes(*ts):
    return sum(t.numel() * t.element_size() for t in ts if t is not None)


@dataclass
class QuantKV:
    """A quantized K/V block. `mode` in {"bf16", "fp8", "int4"}."""
    mode: str
    k: torch.Tensor
    v: torch.Tensor
    k_scale: Optional[torch.Tensor] = None
    v_scale: Optional[torch.Tensor] = None
    k_zero: Optional[torch.Tensor] = None
    v_zero: Optional[torch.Tensor] = None
    group: int = 32
    v_transposed: bool = False
    dtype: torch.dtype = torch.bfloat16   # dtype the cache dequantizes to
    block_tokens: int = 128               # fp8blk: tokens per scale block

    @staticmethod
    def from_bf16(k, v, mode="fp8", group=32, v_transposed=False, block_tokens=128):
        if mode == "fp8blk":
            k8, ks = quant_fp8_block(k, block_tokens)
            v8, vs = quant_fp8_block(v, block_tokens)
            if v_transposed:
                v8 = v8.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
            return QuantKV("fp8blk", k8, v8, ks, vs, v_transposed=v_transposed, dtype=k.dtype,
                           block_tokens=block_tokens)
        if mode == "bf16":
            return QuantKV("bf16", k, v, dtype=k.dtype)
        if mode == "fp8":
            k8, ks = quant_fp8(k)
            v8, vs = quant_fp8(v)
            if v_transposed:  # physical [B, H, D, L], logical view [B, L, H, D]
                v8 = v8.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
            return QuantKV("fp8", k8, v8, ks, vs, v_transposed=v_transposed, dtype=k.dtype)
        if mode == "int4":
            k4, ks, kz = quant_int4(k, group)
            v4, vs, vz = quant_int4(v, group)
            return QuantKV("int4", k4, v4, ks, vs, kz, vz, group=group, dtype=k.dtype)
        raise ValueError(mode)

    def dequant(self):
        if self.mode == "bf16":
            return self.k, self.v
        if self.mode == "fp8":
            return dequant_fp8(self.k, self.k_scale, self.dtype), dequant_fp8(self.v, self.v_scale, self.dtype)
        if self.mode == "fp8blk":
            bt = self.block_tokens
            return (dequant_fp8_block(self.k, self.k_scale, bt, self.dtype),
                    dequant_fp8_block(self.v, self.v_scale, bt, self.dtype))
        return (dequant_int4(self.k, self.k_scale, self.k_zero, self.group, self.dtype),
                dequant_int4(self.v, self.v_scale, self.v_zero, self.group, self.dtype))

    @property
    def num_tokens(self):
        return self.k.shape[1]

    def nbytes(self):
        return nbytes(self.k, self.v, self.k_scale, self.v_scale, self.k_zero, self.v_zero)

    def slice(self, start, end):
        """Token range [start, end) as views (no copy)."""
        if self.mode == "fp8blk":
            bt = self.block_tokens
            assert start % bt == 0, "fp8blk slices must start on a block boundary"
            sb = lambda t: t[:, start // bt: -(-end // bt)]
            return QuantKV(self.mode, self.k[:, start:end], self.v[:, start:end], sb(self.k_scale),
                           sb(self.v_scale), None, None, self.group, self.v_transposed, self.dtype, bt)
        s = lambda t: None if t is None else t[:, start:end]
        return QuantKV(self.mode, s(self.k), s(self.v), s(self.k_scale), s(self.v_scale),
                       s(self.k_zero), s(self.v_zero), self.group, self.v_transposed, self.dtype,
                       self.block_tokens)
