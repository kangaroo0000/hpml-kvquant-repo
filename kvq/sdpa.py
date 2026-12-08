"""
BF16 attention baselines through torch SDPA with an explicit backend.

On the H100 PCIe with torch 2.8, SDPA's default picks FlashAttention (~235 TFLOP/s
at Nq=4680, Nk=93600), while cuDNN attention reaches ~353 TFLOP/s. The midpoint
numbers (NGC torch 2.5) were in cuDNN territory. The fair BF16 baseline is the
fastest kernel available, so benchmarks use backend="best" (cuDNN first, then
FlashAttention), and the unfused quantized paths use the same backend.
"""
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

_ORDER = {
    "best": [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
    "cudnn": [SDPBackend.CUDNN_ATTENTION],
    "flash": [SDPBackend.FLASH_ATTENTION],
    "efficient": [SDPBackend.EFFICIENT_ATTENTION],
    "default": None,
}


def sdpa_bhsd(q, k, v, backend="best", **kw):
    order = _ORDER[backend]
    if order is None or not q.is_cuda:
        return F.scaled_dot_product_attention(q, k, v, **kw)
    try:
        ctx = sdpa_kernel(order, set_priority=True)   # torch >= 2.6: try in this order
    except TypeError:
        ctx = sdpa_kernel(order)
    with ctx:
        return F.scaled_dot_product_attention(q, k, v, **kw)


def sdpa_bshd(q, k, v, backend="best", **kw):
    return sdpa_bhsd(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), backend, **kw).transpose(1, 2)
