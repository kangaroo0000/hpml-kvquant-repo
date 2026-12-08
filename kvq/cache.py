"""
Streaming quantized KV cache (M5): attention sink + sliding window, no repacking.

LongLive keeps `sink` frames forever and a sliding window of recent frames.
Its reference code evicts by cloning the whole cache and shifting the window
left every call. Here eviction is a ring buffer: softmax attention is
order-invariant over keys and keys are cached *after* RoPE, so a new chunk
can overwrite the oldest window slots in place. Nothing is copied or
re-quantized.

Per layer:  slots [0, sink_tokens)          sink, written once, never evicted
            slots [sink_tokens, capacity)   ring of window tokens

The current chunk is not in the cache while it is being denoised. It is
passed to the kernel as BF16 `fresh_k/fresh_v` and committed with `append()`
once it is final (LongLive's clean re-encode pass).
"""
import torch

from .quant import QuantKV, quant_fp8, quant_int4, quant_fp8_block, dequant_fp8_block


class StreamingKVCache:
    def __init__(self, num_layers, capacity_tokens, sink_tokens=0, heads=12, head_dim=128,
                 mode="fp8", group=32, v_transposed=False, batch=1, device="cuda",
                 dtype=torch.bfloat16, spare_tokens=0, block_tokens=128):
        assert 0 <= sink_tokens < capacity_tokens
        self.L, self.cap, self.sink = num_layers, capacity_tokens, sink_tokens
        self.H, self.D, self.mode, self.group = heads, head_dim, mode, group
        self.v_transposed = v_transposed and mode in ("fp8", "fp8blk")
        self.bt = block_tokens
        self.dtype = dtype
        self.spare = spare_tokens   # BF16 only: room after the cache to place the fresh chunk
        self.valid = 0          # tokens currently held (same for every layer)
        self.ring_pos = 0       # next ring write offset within the window region
        self.total_seen = 0
        self.layers = [self._alloc(batch, device) for _ in range(num_layers)]

    # ---------------- storage ----------------
    def _alloc(self, B, dev):
        N, H, D, G = self.cap + getattr(self, "spare", 0), self.H, self.D, self.group
        z = lambda *s, dt: torch.zeros(*s, dtype=dt, device=dev)
        if self.mode == "bf16":
            return QuantKV("bf16", z(B, N, H, D, dt=self.dtype), z(B, N, H, D, dt=self.dtype), dtype=self.dtype)
        if self.mode == "fp8":
            k = z(B, N, H, D, dt=torch.float8_e4m3fn)
            v = (z(B, H, D, N, dt=torch.float8_e4m3fn).permute(0, 3, 1, 2) if self.v_transposed
                 else z(B, N, H, D, dt=torch.float8_e4m3fn))
            return QuantKV("fp8", k, v, z(B, N, H, dt=torch.bfloat16), z(B, N, H, dt=torch.bfloat16),
                           v_transposed=self.v_transposed, dtype=self.dtype)
        if self.mode == "fp8blk":
            k = z(B, N, H, D, dt=torch.float8_e4m3fn)
            v = (z(B, H, D, N, dt=torch.float8_e4m3fn).permute(0, 3, 1, 2) if self.v_transposed
                 else z(B, N, H, D, dt=torch.float8_e4m3fn))
            nb = -(-N // self.bt)
            return QuantKV("fp8blk", k, v, z(B, nb, H, dt=torch.float32), z(B, nb, H, dt=torch.float32),
                           v_transposed=self.v_transposed, dtype=self.dtype, block_tokens=self.bt)
        if self.mode == "int4":
            sc = lambda: z(B, N, H, D // G, dt=torch.bfloat16)
            return QuantKV("int4", z(B, N, H, D // 2, dt=torch.uint8), z(B, N, H, D // 2, dt=torch.uint8),
                           sc(), sc(), sc(), sc(), group=G, dtype=self.dtype)
        raise ValueError(self.mode)

    def nbytes(self):
        return sum(l.nbytes() for l in self.layers)

    # ---------------- write ----------------
    def _quant(self, k, v):
        if self.mode == "bf16":
            return dict(k=k, v=v)
        if self.mode == "fp8":
            k8, ks = quant_fp8(k); v8, vs = quant_fp8(v)
            return dict(k=k8, v=v8, k_scale=ks, v_scale=vs)
        k4, ks, kz = quant_int4(k, self.group); v4, vs, vz = quant_int4(v, self.group)
        return dict(k=k4, v=v4, k_scale=ks, v_scale=vs, k_zero=kz, v_zero=vz)

    def _slot_ranges(self, n):
        """Where the next n tokens go, as (src_start, dst_start, length) pieces."""
        out, src = [], 0
        while src < n and self.valid < self.cap:               # fill phase (sink, then window)
            take = min(n - src, self.cap - self.valid)
            out.append((src, self.valid, take))
            src += take
            self.valid += take
        win = self.cap - self.sink
        while src < n:                                         # ring phase: overwrite oldest window slots
            take = min(n - src, win - self.ring_pos)
            out.append((src, self.sink + self.ring_pos, take))
            src += take
            self.ring_pos = (self.ring_pos + take) % win
        return out

    def append(self, layer_kv):
        """layer_kv: list over layers of (k, v), each [B, n, H, D] in BF16 (post-RoPE keys)."""
        n = layer_kv[0][0].shape[1]
        if n > self.cap - self.sink and self.valid >= self.sink:
            # only the last (cap - sink) tokens can survive anyway
            drop = n - (self.cap - self.sink)
            layer_kv = [(k[:, drop:], v[:, drop:]) for k, v in layer_kv]
            n -= drop
        pieces = self._slot_ranges(n)
        if self.mode == "fp8blk":
            for store, (k, v) in zip(self.layers, layer_kv):
                for src, dst, ln in pieces:
                    self._write_blocks(store, k[:, src:src + ln], v[:, src:src + ln], dst)
            self.total_seen += n
            return
        for store, (k, v) in zip(self.layers, layer_kv):
            qd = self._quant(k, v)
            for src, dst, ln in pieces:
                for name, t in qd.items():
                    getattr(store, name)[:, dst:dst + ln] = t[:, src:src + ln]
        self.total_seen += n

    def _write_blocks(self, store, k, v, dst):
        """fp8blk: tokens share a scale per block, so re-quantize every block the write touches
        (the new tokens plus the old tokens of at most two partially covered blocks)."""
        bt, n = self.bt, k.shape[1]
        cap_all = store.k.shape[1]
        b0, b1 = dst // bt, (dst + n - 1) // bt
        r0, r1 = b0 * bt, min((b1 + 1) * bt, cap_all)
        ok = dequant_fp8_block(store.k[:, r0:r1], store.k_scale[:, b0:b1 + 1], bt, self.dtype)
        ov = dequant_fp8_block(store.v[:, r0:r1], store.v_scale[:, b0:b1 + 1], bt, self.dtype)
        ok[:, dst - r0:dst - r0 + n] = k
        ov[:, dst - r0:dst - r0 + n] = v
        k8, ks = quant_fp8_block(ok, bt)
        v8, vs = quant_fp8_block(ov, bt)
        store.k[:, r0:r1] = k8
        store.v[:, r0:r1] = v8
        store.k_scale[:, b0:b1 + 1] = ks
        store.v_scale[:, b0:b1 + 1] = vs

    # ---------------- read ----------------
    def get_with_fresh(self, layer, fk, fv):
        """BF16 only: write the fresh chunk right after the valid tokens and return one contiguous
        [cache ; chunk] view, so a BF16 kernel needs no concat. Slots used are free or overwritten
        by the next append anyway (when the cache is full they are the spare slots)."""
        assert self.mode == "bf16" and self.spare >= fk.shape[1]
        st = self.layers[layer]
        n = fk.shape[1]
        st.k[:, self.valid:self.valid + n] = fk
        st.v[:, self.valid:self.valid + n] = fv
        return st.k[:, :self.valid + n], st.v[:, :self.valid + n]

    def get(self, layer):
        """QuantKV view over the valid tokens of `layer` (no copy)."""
        return self.layers[layer].slice(0, self.valid)
