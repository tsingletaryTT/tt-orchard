# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Unlimited-SVG decoder on one Blackhole chip with ttnn (NOT YET RUN ON A CHIP).

Model: baidu/Unlimited-SVG, a DeepSeek-OCR derivative. The decoder is 12 layers, hidden 1280, 10 plain
multi-head attention heads of width 128 (no MLA, no GQA), plain RoPE (rotate-half form, base 10000, no scaling),
RMSNorm eps 1e-6. Layer 0 has a dense gated-SiLU MLP of width 6848. Layers 1 to 11 are mixture-of-experts:
64 routed experts of width 896, top-6 chosen by a softmax router whose probabilities are NOT renormalised
(routed_scaling_factor 1.0), plus the two shared experts fused as one MLP of width 1792.

The op decomposition is the one `mirror.py` checks on the CPU against the HF captures (bf16 mirror with the
captured routing reproduces every layer to 6e-6 relative error). The encoder (SAM, CLIP, projector) stays on the
host: `prefill` takes the merged input embeddings [S, 1280] that the HF code builds.

Design choices, each of which can be the first thing to break on a chip (see HANDOFF.md):
  * Hidden stream [1, 1, S_pad, 1280] bf16 TILE, S_pad = S rounded up to a multiple of 32. Rows past S are padding.
    Causal attention keeps them out of the real rows; the MoE routes only the first S rows.
  * rms_norm, every linear and the rotate-half matmul use HiFi4 with fp32 accumulation. The default rms_norm
    config accumulates in 16 bits, which cost 3.7 percent on MiniCPM3 (docs/run-logs/2026-10-29-overnight-minicpm3-4b.md).
  * RoPE: x * cos + (x @ R) * sin with R the 128 x 128 rotate-half permutation (entries 0, +1, -1, so the matmul
    is exact). cos and sin tables are built on the host in float32 and stored as bf16, as HF does.
  * Prefill attention: ttnn.transformer.scaled_dot_product_attention(is_causal=True) on [1, 10, S_pad, 128].
    K and V are written to a per-layer cache [1, 10, max_len, 128] with ttnn.fill_cache.
  * Decode attention: q, k, v are kept as [1, 1, 10, 128] (heads in the row dimension, which is what
    scaled_dot_product_attention_decode wants for q); k and v go to the cache with ttnn.update_cache at a
    Python position (not trace-safe). `decode_attn="matmul"` replaces the decode SDPA with matmul, a host
    mask and softmax, as a fallback if the decode op refuses these shapes.
  * Router: `router="host"` (default) reads the post-attention-norm hidden state back, computes the router in
    float32 exactly as HF does (softmax, top-6, no renormalisation) and uploads nothing but index lists.
    `router="device"` runs ttnn.linear, softmax and ttnn.topk(stable=True) on the chip and reads back only ids and
    scores (the form that ran in the Qwen4 sparse MoE block; bf16 logits flip near-ties more often).
  * Routed experts: gathered form. For each expert that some token selected, its tokens are gathered with
    ttnn.embedding, its MLP runs on rows padded to a multiple of 32, the rows are scaled by the routing weight, and
    a one-hot matmul adds them back to the token rows. Partial sums accumulate in float32 and become bf16 once.
    Decode touches 6 experts per layer (about 41 MB of weights per layer), prefill touches nearly all 64.
    Experts are separate 2-D tensors (`experts.<e>.gate_proj.weight` ...), bf16 by default, bfp8 optional.
"""
from __future__ import annotations

import math

import torch

# ttnn is imported lazily inside `_ttnn()` so that this module can be imported (and the pure host parts tested)
# without opening a device. Importing ttnn is harmless to the device but slow; the hardware script is the only
# caller that needs it.

H, NH, HD, NL, NE, TOPK = 1280, 10, 128, 12, 64, 6
EPS, THETA, VOCAB = 1e-6, 10000.0, 129280
DENSE_I, MOE_I, SHARED_I = 6848, 896, 1792
TILE = 32


def _ttnn():
    import ttnn  # noqa: PLC0415
    return ttnn


# ---------------------------------------------------------------- host helpers (no device needed) ----------
def rope_tables(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin rows [n, 128] in float32 (rotate-half layout: the half-width table repeated twice)."""
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2).float() / HD))
    fr = torch.outer(torch.arange(n).float(), inv)
    emb = torch.cat((fr, fr), -1)
    return emb.cos(), emb.sin()


def rotate_half_matrix() -> torch.Tensor:
    """R [128, 128] with x @ R == rotate_half(x) = cat(-x[64:], x[:64])."""
    R = torch.zeros(HD, HD)
    for j in range(HD // 2):
        R[j + HD // 2, j] = -1.0      # output column j takes -x[j + 64]
        R[j, j + HD // 2] = 1.0       # output column j + 64 takes x[j]
    return R


def route_host(x: torch.Tensor, gate_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """HF's router: float32 logits, softmax over all 64 experts, top-6, weights are the raw probabilities.
    x [S, 1280] (any float dtype), gate_w [64, 1280]. Returns (ids [S, 6] int64, weights [S, 6] float32)."""
    probs = torch.nn.functional.linear(x.float(), gate_w.float()).softmax(-1)
    w, ids = torch.topk(probs, TOPK, dim=-1, sorted=False)
    return ids, w


def pad_to(n: int, m: int) -> int:
    return -(-n // m) * m


# ---------------------------------------------------------------- the port ----------------------------------
class UnlimitedSVGPort:
    def __init__(self, dev, weights_path: str, *, max_len: int = 4096, expert_dtype: str = "bf16", router: str = "host",
                 decode_attn: str = "sdpa", n_layers: int = NL, log=print):
        if type(n_layers) is not int or not 1 <= n_layers <= NL:       # 0 or a negative value would build an empty decoder
            raise ValueError(f"n_layers must be a whole number from 1 to {NL}, got {n_layers!r}")
        ttnn = _ttnn()
        if router not in ("host", "device"):
            raise ValueError(f"router must be 'host' or 'device', got {router!r}")
        if decode_attn not in ("sdpa", "matmul"):
            raise ValueError(f"decode_attn must be 'sdpa' or 'matmul', got {decode_attn!r}")
        if max_len % 128:
            raise ValueError("max_len must be a multiple of 128 (the SDPA key chunk)")
        self.dev, self.log, self.router, self.decode_attn = dev, log, router, decode_attn
        self.max_len, self.L = max_len, n_layers
        self.expert_dtype = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b}[expert_dtype]
        self.hifi4 = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
        from safetensors import safe_open
        self.f = safe_open(weights_path, "pt")
        cos, sin = rope_tables(max_len)
        self.cos_h, self.sin_h = cos.bfloat16(), sin.bfloat16()          # host tables, bf16 like HF
        self._load()
        self.reset()

    # ---- weights ----------------------------------------------------------------------------------------
    def _w(self, name, dtype=None):
        """A [out, in] checkpoint weight as a [in, out] TILE tensor in DRAM (ttnn.linear computes x @ W)."""
        ttnn = _ttnn()
        t = self.f.get_tensor(name).t().contiguous().bfloat16()
        return ttnn.from_torch(t, device=self.dev, dtype=dtype or ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _norm_w(self, name):
        ttnn = _ttnn()
        t = self.f.get_tensor(name).bfloat16().reshape(1, 1, -1, TILE)
        return ttnn.from_torch(t, device=self.dev, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _load(self):
        ttnn = _ttnn()
        self.embed_host = self.f.get_tensor("model.embed_tokens.weight").bfloat16()     # decode token lookup on the host
        self.lm_head = self._w("lm_head.weight")
        self.final_norm = self._norm_w("model.norm.weight")
        self.R = ttnn.from_torch(rotate_half_matrix().bfloat16(), device=self.dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        self.layers = []
        for i in range(self.L):
            p, a = f"model.layers.{i}.", f"model.layers.{i}.self_attn."
            d = {"in_norm": self._norm_w(p + "input_layernorm.weight"), "post_norm": self._norm_w(p + "post_attention_layernorm.weight"),
                 "q": self._w(a + "q_proj.weight"), "k": self._w(a + "k_proj.weight"), "v": self._w(a + "v_proj.weight"),
                 "o": self._w(a + "o_proj.weight")}
            if i == 0:
                d["mlp"] = {n: self._w(p + f"mlp.{n}_proj.weight") for n in ("gate", "up", "down")}
            else:
                d["gate_w_host"] = self.f.get_tensor(p + "mlp.gate.weight").bfloat16()      # [64, 1280], for the host router
                if self.router == "device":
                    d["gate_w"] = self._w(p + "mlp.gate.weight")
                d["shared"] = {n: self._w(p + f"mlp.shared_experts.{n}_proj.weight") for n in ("gate", "up", "down")}
                d["experts"] = [{n: self._w(p + f"mlp.experts.{e}.{n}_proj.weight", self.expert_dtype) for n in ("gate", "up", "down")}
                                for e in range(NE)]
            self.layers.append(d)
            self.log(f"loaded layer {i}")

    # ---- state ------------------------------------------------------------------------------------------
    def reset(self):
        ttnn = _ttnn()
        z = torch.zeros(1, NH, self.max_len, HD).bfloat16()
        mk = lambda: ttnn.from_torch(z, device=self.dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # noqa: E731
        self.kc = [mk() for _ in range(self.L)]
        self.vc = [mk() for _ in range(self.L)]
        self.pos = 0

    # ---- small ops --------------------------------------------------------------------------------------
    def _up(self, t, dtype=None, layout=None):
        ttnn = _ttnn()
        return ttnn.from_torch(t, device=self.dev, dtype=dtype or ttnn.bfloat16, layout=layout or ttnn.TILE_LAYOUT,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _host(self, t):
        return _ttnn().to_torch(t).float()

    def _rms(self, x, w):
        return _ttnn().rms_norm(x, epsilon=EPS, weight=w, compute_kernel_config=self.hifi4)

    def _lin(self, x, w, **kw):
        return _ttnn().linear(x, w, compute_kernel_config=self.hifi4, **kw)

    def _rope(self, x, cos, sin):
        ttnn = _ttnn()
        rot = ttnn.matmul(x, self.R, compute_kernel_config=self.hifi4)
        return ttnn.add(ttnn.multiply(x, cos), ttnn.multiply(rot, sin))

    def _mlp(self, x, w):
        ttnn = _ttnn()
        return self._lin(ttnn.multiply(ttnn.silu(self._lin(x, w["gate"])), self._lin(x, w["up"])), w["down"])

    # ---- attention --------------------------------------------------------------------------------------
    def _attn_prefill(self, i, d, h, S_pad, cos, sin):
        ttnn = _ttnn()
        heads = lambda t: ttnn.transpose(ttnn.reshape(t, (1, S_pad, NH, HD)), 1, 2)          # [1,1,S,1280] -> [1,10,S,128]  # noqa: E731
        q, k, v = heads(self._lin(h, d["q"])), heads(self._lin(h, d["k"])), heads(self._lin(h, d["v"]))
        q, k = self._rope(q, cos, sin), self._rope(k, cos, sin)
        ttnn.fill_cache(self.kc[i], k, 0)
        ttnn.fill_cache(self.vc[i], v, 0)
        o = ttnn.transformer.scaled_dot_product_attention(q, k, v, is_causal=True, scale=HD ** -0.5)
        o = ttnn.reshape(ttnn.transpose(o, 1, 2), (1, 1, S_pad, H))
        return self._lin(o, d["o"])

    def _attn_decode(self, i, d, h, pos, cos, sin):
        ttnn = _ttnn()
        heads = lambda t: ttnn.reshape(t, (1, 1, NH, HD))                                    # heads in the row dim  # noqa: E731
        q, k, v = heads(self._lin(h, d["q"])), heads(self._lin(h, d["k"])), heads(self._lin(h, d["v"]))
        q, k = self._rope(q, cos, sin), self._rope(k, cos, sin)
        ttnn.update_cache(self.kc[i], ttnn.transpose(k, 1, 2), pos)                          # [1,10,1,128] into [1,10,max_len,128]
        ttnn.update_cache(self.vc[i], ttnn.transpose(v, 1, 2), pos)
        if self.decode_attn == "sdpa":
            o = ttnn.transformer.scaled_dot_product_attention_decode(q, self.kc[i], self.vc[i], cur_pos=[pos], scale=HD ** -0.5)
        else:
            T = pad_to(pos + 1, 128)
            kk = ttnn.slice(self.kc[i], (0, 0, 0, 0), (1, NH, T, HD))
            vv = ttnn.slice(self.vc[i], (0, 0, 0, 0), (1, NH, T, HD))
            qh = ttnn.transpose(q, 1, 2)                                                     # [1,10,1,128]
            sc = ttnn.multiply(ttnn.matmul(qh, kk, transpose_b=True, compute_kernel_config=self.hifi4), HD ** -0.5)
            mask = torch.zeros(1, 1, 1, T)
            mask[..., pos + 1:] = -1e4
            sc = ttnn.add(sc, self._up(mask.bfloat16()))
            o = ttnn.transpose(ttnn.matmul(ttnn.softmax(sc, dim=-1), vv, compute_kernel_config=self.hifi4), 1, 2)
        return self._lin(ttnn.reshape(o, (1, 1, 1, H)), d["o"])

    # ---- MoE --------------------------------------------------------------------------------------------
    def _route(self, d, x, n_real):
        """(ids [n_real, 6] long, weights [n_real, 6] float) on the host for the first n_real rows of x [1,1,S_pad,1280]."""
        ttnn = _ttnn()
        if self.router == "host":
            xs = self._host(x)[0, 0, :n_real]
            return route_host(xs, d["gate_w_host"])
        logits = self._lin(x, d["gate_w"])
        w, ids = ttnn.topk(ttnn.softmax(logits, dim=-1), TOPK, dim=-1, largest=True, sorted=True, stable=True)
        S = x.shape[2]
        ids = ttnn.to_torch(ids).reshape(S, -1)[:n_real, :TOPK].long()
        w = self._host(w).reshape(S, -1)[:n_real, :TOPK]
        return ids, w

    def _moe(self, i, d, x, n_real):
        """Routed experts plus shared MLP on x [1,1,S_pad,1280]; returns [1,1,S_pad,1280] bf16 (no residual)."""
        ttnn = _ttnn()
        S_pad = x.shape[2]
        ids, w = self._route(d, x, n_real)
        self.last_route = (ids, w)
        flat = ttnn.reshape(x, (S_pad, H))
        acc = None
        for e in range(NE):
            tok, slot = torch.where(ids == e)
            n = int(tok.numel())
            if n == 0:
                continue
            rows = max(TILE, pad_to(n, TILE))
            picked = torch.cat([tok, torch.zeros(rows - n, dtype=tok.dtype)])
            pid = ttnn.from_torch(picked.to(torch.int32).reshape(1, rows), device=self.dev, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
            xe = ttnn.reshape(ttnn.embedding(pid, flat, layout=ttnn.TILE_LAYOUT), (1, 1, rows, H))
            ye = self._mlp(xe, d["experts"][e])
            wt = torch.zeros(rows)
            wt[:n] = w[tok, slot]
            ye = ttnn.multiply(ye, self._up(wt.reshape(1, 1, rows, 1).bfloat16()))         # padding rows get weight 0
            back = torch.zeros(S_pad, rows)
            back[tok, torch.arange(n)] = 1.0
            part = ttnn.matmul(self._up(back.reshape(1, 1, S_pad, rows).bfloat16()), ye, dtype=ttnn.float32,
                               compute_kernel_config=self.hifi4)
            acc = part if acc is None else ttnn.add(acc, part)
        routed = ttnn.typecast(acc, ttnn.bfloat16)
        return ttnn.add(routed, self._mlp(x, d["shared"]))

    # ---- layers and model -------------------------------------------------------------------------------
    def _layer(self, i, x, *, mode, n_real, S_pad=None, pos=None, cos=None, sin=None):
        ttnn = _ttnn()
        d = self.layers[i]
        h = self._rms(x, d["in_norm"])
        a = self._attn_prefill(i, d, h, S_pad, cos, sin) if mode == "prefill" else self._attn_decode(i, d, h, pos, cos, sin)
        x = ttnn.add(x, a)
        h = self._rms(x, d["post_norm"])
        m = self._mlp(h, d["mlp"]) if i == 0 else self._moe(i, d, h, n_real)
        return ttnn.add(x, m)

    def _logits(self, x, row):
        ttnn = _ttnn()
        last = ttnn.slice(x, (0, 0, row, 0), (1, 1, row + 1, H))
        lg = self._lin(self._rms(last, self.final_norm), self.lm_head)
        return self._host(lg).reshape(-1)[:VOCAB]

    def prefill(self, embeds: torch.Tensor, tap=None) -> torch.Tensor:
        """embeds [S, 1280] (the merged text and image embeddings, as HF builds them). Returns last-row logits [129280] float32.
        `tap(layer, hidden [S,1280] float32)` is called after each layer when given (a read back per layer)."""
        ttnn = _ttnn()
        S = embeds.shape[0]
        if S > self.max_len:
            raise ValueError(f"prompt of {S} tokens does not fit max_len {self.max_len}")
        S_pad = pad_to(S, TILE)
        x = self._up(torch.nn.functional.pad(embeds.bfloat16(), (0, 0, 0, S_pad - S)).reshape(1, 1, S_pad, H))
        cos = self._up(self.cos_h[:S_pad].reshape(1, 1, S_pad, HD))
        sin = self._up(self.sin_h[:S_pad].reshape(1, 1, S_pad, HD))
        for i in range(self.L):
            x = self._layer(i, x, mode="prefill", n_real=S, S_pad=S_pad, cos=cos, sin=sin)
            if tap:
                tap(i, self._host(x)[0, 0, :S])
        self.pos = S
        return self._logits(x, S - 1)

    def decode(self, token: int, tap=None) -> torch.Tensor:
        """One token at the next position. Returns logits [129280] float32."""
        pos = self.pos
        if pos >= self.max_len:
            raise ValueError("KV cache is full")
        x = self._up(self.embed_host[token].reshape(1, 1, 1, H))
        cos = self._up(self.cos_h[pos].reshape(1, 1, 1, HD))
        sin = self._up(self.sin_h[pos].reshape(1, 1, 1, HD))
        for i in range(self.L):
            x = self._layer(i, x, mode="decode", n_real=1, pos=pos, cos=cos, sin=sin)
            if tap:
                tap(i, self._host(x)[0, 0, :1])
        self.pos = pos + 1
        return self._logits(x, 0)
