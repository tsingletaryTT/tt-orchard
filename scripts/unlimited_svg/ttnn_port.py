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

Static decode (`moe_decode="dense"` or `"dense_loop"`, plus `decode_static` and `enable_trace`; not yet run on a chip). The default decode reads the hidden
state back for the host router at every MoE layer and writes the cache at a Python position, so it cannot be replayed as a ttnn trace. The static decode
has no host traffic inside the step:
  * the token id, the position (for the RoPE table row) and the cache index live in three small persistent device tensors; a step copies new values into
    them and replays. The embedding row and the RoPE rows are looked up on the device (`ttnn.embedding`);
  * the cache is written with `paged_update_cache(update_idxs_tensor=cur)` from a height-sharded one-core input, and `scaled_dot_product_attention_decode`
    takes `cur_pos_tensor=cur` over the whole fixed-size cache (positions past `cur` are masked by the op);
  * the router runs on the device: float32 logits and softmax, `ttnn.topk` of the bf16 probabilities for the sixth-largest value, a mask of probabilities at or
    above it, and the float32 probabilities times that mask. Weights are not renormalised. A bf16 tie at the sixth value keeps one expert more than six;
  * every expert runs on the token and the mask weights the sum (dense-masked, so the shapes are fixed). `dense` stacks the 64 experts as [1, 64, K, N]
    tensors (three batched matmuls per layer, about 440 MB of weights read per layer per token, plus a second copy of the experts on the device);
    `dense_loop` reuses the per-expert tensors (3 matmuls per expert, many small ops). Selecting only the six chosen experts needs a dispatch the first
    version does not have, so the weight traffic per token is about 4.8 GB, not the 1.1 GB a sparse step would read.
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


def sparse_grid(n: int) -> tuple[int, int]:
    """Core grid (x, y) for a sparse_matmul with output width n: one tile column per core, as the op's own indexed-mode tests lay it out
    (tests/ttnn/unit_tests/operations/matmul/test_sparse_matmul_indexed.py in tt-metal). n=896 gives 4 x 7, n=1280 gives 4 x 10."""
    nt = -(-n // TILE)
    for d in range(min(10, nt), 0, -1):
        if nt % d == 0 and nt // d <= 10:
            return nt // d, d
    return 1, 1


def pad_to(n: int, m: int) -> int:
    return -(-n // m) * m


# ---------------------------------------------------------------- the port ----------------------------------
class UnlimitedSVGPort:
    def __init__(self, dev, weights_path: str, *, max_len: int = 4096, expert_dtype: str = "bf16", router: str = "host",
                 decode_attn: str = "sdpa", n_layers: int = NL, moe_decode: str = "host", log=print):
        if type(n_layers) is not int or not 1 <= n_layers <= NL:       # 0 or a negative value would build an empty decoder
            raise ValueError(f"n_layers must be a whole number from 1 to {NL}, got {n_layers!r}")
        ttnn = _ttnn()
        if router not in ("host", "device"):
            raise ValueError(f"router must be 'host' or 'device', got {router!r}")
        if decode_attn not in ("sdpa", "matmul"):
            raise ValueError(f"decode_attn must be 'sdpa' or 'matmul', got {decode_attn!r}")
        if moe_decode not in ("host", "dense", "dense_loop", "sparse"):
            raise ValueError(f"moe_decode must be 'host', 'dense', 'dense_loop' or 'sparse', got {moe_decode!r}")
        if max_len % 128:
            raise ValueError("max_len must be a multiple of 128 (the SDPA key chunk)")
        self.dev, self.log, self.router, self.decode_attn = dev, log, router, decode_attn
        self.moe_decode, self.static = moe_decode, moe_decode != "host"
        self.trace_id = None
        self.unusable = None                   # a reason string once a trace failure could not be recovered from: see _mark_unusable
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
        if self.static:
            self._init_static()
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
                if self.static:
                    d["gate_w32"] = ttnn.from_torch(d["gate_w_host"].float().t().contiguous(), device=self.dev, dtype=ttnn.float32,
                                                    layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                if self.moe_decode in ("dense", "sparse"):
                    d["stack"] = {n: self._stack(p, n) for n in ("gate", "up", "down")}
            self.layers.append(d)
            self.log(f"loaded layer {i}")

    # ---- state ------------------------------------------------------------------------------------------
    def _mark_unusable(self, reason: str):
        """Record that recovery from a trace failure did not work: the chip may still be capturing, or may hold a trace this object cannot name.
        Anything that put work on the device after that could be recorded into the capture or land on the trace's memory. The first reason is kept."""
        if self.unusable is None:
            self.unusable = reason

    def _check_usable(self):
        """Refuse device work once `_mark_unusable` has been called. Only a new process (a restarted server, with the chip reset) clears it."""
        if self.unusable is not None:
            raise RuntimeError(f"the chip is unusable until the server is restarted: {self.unusable}")

    def reset(self):
        """Empty the KV cache and go back to position 0. Once the cache buffers exist they are refilled with zeros in place and never replaced: a
        captured trace holds the addresses of the buffers it was captured on, so a new set of buffers would leave the trace replaying against the
        previous prompt's cache (and, on a device, against freed memory). `reset` allocates nothing on the device, so it is safe with a trace live. A `prefill` after it drops the trace (see `_release_trace`), so
        the trace is captured again with `enable_trace` before the next traced decode."""
        self._check_usable()
        ttnn = _ttnn()
        z = torch.zeros(1, NH, self.max_len, HD).bfloat16()
        if getattr(self, "kc", None) is None:
            mk = lambda: ttnn.from_torch(z, device=self.dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # noqa: E731
            self.kc = [mk() for _ in range(self.L)]
            self.vc = [mk() for _ in range(self.L)]
        else:
            zeros = ttnn.from_torch(z, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)            # one host tensor, copied into every buffer
            for t in self.kc + self.vc:
                ttnn.copy_host_to_device_tensor(zeros, t)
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
        self._check_usable()
        ttnn = _ttnn()
        S = embeds.shape[0]
        if S > self.max_len:
            raise ValueError(f"prompt of {S} tokens does not fit max_len {self.max_len}")
        self._release_trace()                                  # this allocates: see _release_trace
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
        self._check_usable()
        pos = self.pos
        if pos >= self.max_len:
            raise ValueError("KV cache is full")
        self._release_trace()                                  # this allocates: see _release_trace
        x = self._up(self.embed_host[token].reshape(1, 1, 1, H))
        cos = self._up(self.cos_h[pos].reshape(1, 1, 1, HD))
        sin = self._up(self.sin_h[pos].reshape(1, 1, 1, HD))
        for i in range(self.L):
            x = self._layer(i, x, mode="decode", n_real=1, pos=pos, cos=cos, sin=sin)
            if tap:
                tap(i, self._host(x)[0, 0, :1])
        self.pos = pos + 1
        return self._logits(x, 0)

    # ---- static (traceable) decode ----------------------------------------------------------------------
    def _stack(self, prefix, n):
        """The 64 experts' `n` projection as one [1, 64, K, N] tensor (each [out, in] weight transposed), for the batched matmuls of `dense`."""
        ttnn = _ttnn()
        t = torch.stack([self.f.get_tensor(f"{prefix}mlp.experts.{e}.{n}_proj.weight").t().contiguous().bfloat16() for e in range(NE)]).unsqueeze(0)
        return ttnn.from_torch(t, device=self.dev, dtype=self.expert_dtype, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _init_static(self):
        """Device tables and layouts the static step needs: the embedding table, the RoPE tables (one row per position) and the one-core sharded
        layout `paged_update_cache` wants for its input."""
        ttnn = _ttnn()
        rm = lambda t: ttnn.from_torch(t, device=self.dev, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # noqa: E731
        self.embed_dev, self.cos_dev, self.sin_dev = rm(self.embed_host), rm(self.cos_h), rm(self.sin_h)
        self.kv_mc = ttnn.create_sharded_memory_config(shape=(TILE, HD), core_grid=ttnn.CoreGrid(y=1, x=1), strategy=ttnn.ShardStrategy.HEIGHT,
                                                       orientation=ttnn.ShardOrientation.ROW_MAJOR, use_height_and_width_as_shard_shape=True)
        self.in_dev = None
        if self.moe_decode == "sparse":
            pc = lambda n: ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(  # noqa: E731
                compute_with_storage_grid_size=ttnn.CoreCoord(*sparse_grid(n)), in0_block_w=1, out_subblock_h=1, out_subblock_w=1, out_block_h=1,
                out_block_w=1, per_core_M=1, per_core_N=1, fuse_batch=False, fused_activation=None, mcast_in0=True)
            self.sparse_pc_gu, self.sparse_pc_down = pc(MOE_I), pc(H)
            # `sparsity` is a required operand of the op but the indexed mode does not read it
            self.sparsity_dummy = ttnn.from_torch(torch.ones(1, 1, 1, NE).bfloat16(), device=self.dev, dtype=ttnn.bfloat16,
                                                  layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _need_static(self):
        if not self.static:
            raise ValueError("the static decode needs moe_decode='dense', 'dense_loop' or 'sparse'")

    def _host_inputs(self, token, pos):
        """Host tensors (not on the device) for the three per-step inputs: token id, position as uint32 (table row) and as int32 (cache index)."""
        ttnn = _ttnn()
        i32 = lambda v, shape, dt: ttnn.from_torch(torch.tensor(v, dtype=torch.int32).reshape(shape), dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT)  # noqa: E731
        return {"tok": i32(token, (1, 1), ttnn.uint32), "pos_u": i32(pos, (1, 1), ttnn.uint32), "cur": i32(pos, (1,), ttnn.int32)}

    def _set_inputs(self, token, pos):
        """Write the step's inputs into the persistent device tensors (created on the first call). A trace replays on these same buffers."""
        ttnn = _ttnn()
        h = self._host_inputs(token, pos)
        if self.in_dev is None:
            self.in_dev = {k: ttnn.to_device(v, self.dev) for k, v in h.items()}
        else:
            for k, v in h.items():
                ttnn.copy_host_to_device_tensor(v, self.in_dev[k])

    def _router_probs(self, d, x):
        """Float32 softmax of the float32 router logits [1,1,1,64], and the same probabilities as bf16 (what ttnn.topk takes)."""
        ttnn = _ttnn()
        probs = ttnn.softmax(ttnn.linear(ttnn.typecast(x, ttnn.float32), d["gate_w32"], compute_kernel_config=self.hifi4), dim=-1)
        return probs, ttnn.typecast(probs, ttnn.bfloat16)

    def _router_topk(self, d, x):
        """The six chosen experts for one token: (values [1,1,1,6] bf16, the top-6 probabilities in descending order, and ids [1,1,1,6] uint16 ROW_MAJOR,
        the layout the indexed sparse_matmul wants). Exactly six ids, ties broken by topk's stable order, so a bf16 tie never keeps a seventh expert."""
        ttnn = _ttnn()
        _, pb = self._router_probs(d, x)
        vals, idx = ttnn.topk(pb, TOPK, dim=-1, largest=True, sorted=True, stable=True)
        if idx.dtype != ttnn.uint16:
            idx = ttnn.typecast(idx, ttnn.uint16)
        return vals, ttnn.to_layout(idx, ttnn.ROW_MAJOR_LAYOUT)

    def _router_dense(self, d, x):
        """The router for one token on the device. x [1,1,1,1280] bf16. Returns the dense weight row [1,1,1,64] float32: the softmax probability of each of the
        six chosen experts, 0 for the others, not renormalised. Float32 logits and softmax as Hugging Face does; the top-6 threshold comes from the bf16
        probabilities (ttnn.topk takes bf16) and the mask compares bf16 with bf16, so the sixth expert is always kept and a bf16 tie keeps one more."""
        ttnn = _ttnn()
        probs, pb = self._router_probs(d, x)
        vals, _ = ttnn.topk(pb, TOPK, dim=-1, largest=True, sorted=True, stable=True)
        kth = ttnn.slice(vals, (0, 0, 0, TOPK - 1), (1, 1, 1, TOPK))
        mask = ttnn.typecast(ttnn.ge(pb, kth), ttnn.float32)
        return ttnn.multiply(probs, mask)

    def _moe_static(self, i, d, x):
        """Routed experts plus shared MLP for one token, with no host traffic: every expert runs and the router's dense weight row scales the sum."""
        ttnn = _ttnn()
        if self.moe_decode == "sparse":
            return ttnn.add(ttnn.typecast(self._routed_sparse(d, x), ttnn.bfloat16), self._mlp(x, d["shared"]))
        dw = self._router_dense(d, x)
        if self.moe_decode == "dense":
            xr = ttnn.concat([x] * NE, dim=1)                                              # [1,64,1,1280]
            st = d["stack"]
            h = ttnn.multiply(ttnn.silu(ttnn.matmul(xr, st["gate"], compute_kernel_config=self.hifi4)), ttnn.matmul(xr, st["up"], compute_kernel_config=self.hifi4))
            y = ttnn.typecast(ttnn.matmul(h, st["down"], compute_kernel_config=self.hifi4), ttnn.float32)   # [1,64,1,1280]
            wb = ttnn.permute(ttnn.transpose(dw, 2, 3), (0, 2, 1, 3))                       # [1,1,1,64] -> [1,64,1,1]
            routed = ttnn.sum(ttnn.multiply(y, wb), dim=1, keepdim=True)                    # [1,1,1,1280] float32
        else:
            routed = None
            for e in range(NE):
                ye = ttnn.typecast(self._mlp(x, d["experts"][e]), ttnn.float32)
                part = ttnn.multiply(ye, ttnn.slice(dw, (0, 0, 0, e), (1, 1, 1, e + 1)))
                routed = part if routed is None else ttnn.add(routed, part)
        return ttnn.add(ttnn.typecast(routed, ttnn.bfloat16), self._mlp(x, d["shared"]))

    def _routed_sparse(self, d, x):
        """The routed experts for one token reading only the six chosen experts: indexed (gather) mode of ttnn.sparse_matmul over the stacked
        [1,64,K,N] weights, with the router's ids as the `indices` operand. The gate and up outputs are compact ([.., 6, M, 896], slot i is expert
        ids[i]); the down projection takes that compact input with is_input_a_sparse. The rows are weighted by the bf16 top-6 probabilities (not
        renormalised) and summed in float32. Returns [1,1,1,1280] float32."""
        ttnn = _ttnn()
        vals, idx = self._router_topk(d, x)
        st = d["stack"]
        common = dict(sparsity=self.sparsity_dummy, indices=idx, is_input_b_sparse=True, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                      compute_kernel_config=self.hifi4)
        view = lambda t, n: ttnn.reshape(t, (1, TOPK, 1, n))                                   # noqa: E731
        g = ttnn.sparse_matmul(x, st["gate"], is_input_a_sparse=False, program_config=self.sparse_pc_gu, **common)
        u = ttnn.sparse_matmul(x, st["up"], is_input_a_sparse=False, program_config=self.sparse_pc_gu, **common)
        h = ttnn.multiply(ttnn.silu(view(g, MOE_I)), view(u, MOE_I))
        y = ttnn.sparse_matmul(h, st["down"], is_input_a_sparse=True, program_config=self.sparse_pc_down, **common)
        wb = ttnn.typecast(ttnn.permute(ttnn.transpose(vals, 2, 3), (0, 2, 1, 3)), ttnn.float32)   # [1,1,1,6] -> [1,6,1,1]
        return ttnn.sum(ttnn.multiply(ttnn.typecast(view(y, H), ttnn.float32), wb), dim=1, keepdim=True)

    def _attn_static(self, i, d, h, cos, sin, cur):
        ttnn = _ttnn()
        heads = lambda t: ttnn.reshape(t, (1, 1, NH, HD))                                  # noqa: E731
        q, k, v = heads(self._lin(h, d["q"])), heads(self._lin(h, d["k"])), heads(self._lin(h, d["v"]))
        q, k = self._rope(q, cos, sin), self._rope(k, cos, sin)
        ttnn.experimental.paged_update_cache(self.kc[i], ttnn.to_memory_config(k, self.kv_mc), update_idxs_tensor=cur)
        ttnn.experimental.paged_update_cache(self.vc[i], ttnn.to_memory_config(v, self.kv_mc), update_idxs_tensor=cur)
        o = ttnn.transformer.scaled_dot_product_attention_decode(q, self.kc[i], self.vc[i], cur_pos_tensor=cur, scale=HD ** -0.5)
        return self._lin(ttnn.reshape(o, (1, 1, 1, H)), d["o"])

    def _graph(self, tap=None):
        """One decode step on device tensors only; returns the logits tensor [1,1,1,129280]. Everything it reads is in `self.in_dev` or a weight."""
        ttnn = _ttnn()
        inp = self.in_dev
        x = ttnn.reshape(ttnn.embedding(inp["tok"], self.embed_dev, layout=ttnn.TILE_LAYOUT), (1, 1, 1, H))
        row = lambda tab: ttnn.reshape(ttnn.embedding(inp["pos_u"], tab, layout=ttnn.TILE_LAYOUT), (1, 1, 1, HD))  # noqa: E731
        cos, sin = row(self.cos_dev), row(self.sin_dev)
        for i, d in enumerate(self.layers):
            x = ttnn.add(x, self._attn_static(i, d, self._rms(x, d["in_norm"]), cos, sin, inp["cur"]))
            h = self._rms(x, d["post_norm"])
            x = ttnn.add(x, self._mlp(h, d["mlp"]) if i == 0 else self._moe_static(i, d, h))
            if tap:
                tap(i, self._host(x)[0, 0, :1])
        return self._lin(self._rms(x, self.final_norm), self.lm_head)

    def decode_static(self, token: int, traced: bool = False, tap=None) -> torch.Tensor:
        """One token at the next position through the static graph, eager or replayed from the trace. Returns logits [129280] float32.
        `tap` (eager only) reads back every layer."""
        self._check_usable()
        ttnn = _ttnn()
        self._need_static()
        pos = self.pos
        if pos >= self.max_len:
            raise ValueError("KV cache is full")
        if traced and tap:
            raise ValueError("a traced step cannot be tapped")
        if traced and self.trace_id is None:
            raise ValueError("no complete trace: call enable_trace() (a prefill, a legacy decode, an eager step or a failed capture drops it)")
        if not traced:
            self._release_trace()                              # the eager step allocates: see _release_trace
        self._set_inputs(token, pos)
        if traced:
            ttnn.execute_trace(self.dev, self.trace_id, cq_id=0, blocking=True)
            out = self.t_out
        else:
            out = self._graph(tap)
        self.pos = pos + 1
        return self._host(out).reshape(-1)[:VOCAB]

    def _release_trace(self):
        """Release the live trace, if any. Every call that puts new buffers on the device (a prefill, a legacy decode, an eager static step) does this
        first: a buffer allocated while a trace is live can land on memory the trace's captured buffers need, and the next replay then reads or
        writes the wrong data. The cost is a new capture (`enable_trace`) after each such call."""
        if self.trace_id is not None:
            tid, self.trace_id, self.t_out = self.trace_id, None, None
            try:
                _ttnn().release_trace(self.dev, tid)
            except BaseException as e:
                self._mark_unusable(f"releasing trace {tid} failed ({e!r}); its memory may still be in use")
                raise

    def enable_trace(self):
        """Compile the step once, then capture it as a trace on the persistent input tensors. Call after `prefill` (the compile run writes one stale cache row
        at the current position, which the real step at that position overwrites before reading). Refused when the cache is full. Calling it again
        releases the previous trace first. The trace id is recorded only when the capture has ended successfully; on any failure the half-captured
        trace is closed and released and the port has no trace. If closing or releasing fails too (or `begin_trace_capture` itself raises), the port is marked
        unusable and every later call raises RuntimeError until the server is restarted. `prefill`, `decode` and eager `decode_static` release the trace, so a server that
        resets for every request calls `enable_trace` again after each prefill (one eager step plus one capture on warm kernels). The device needs
        a trace region (open_device(trace_region_size=...))."""
        self._check_usable()
        ttnn = _ttnn()
        self._need_static()
        if self.pos >= self.max_len:                       # the compile run writes one cache row at `pos`, which would be out of range
            raise ValueError("KV cache is full")
        self._release_trace()                              # a second capture must not leave the first one allocated in the trace region
        self._set_inputs(0, self.pos)
        self._graph()
        ttnn.synchronize_device(self.dev)
        try:
            tid = ttnn.begin_trace_capture(self.dev, cq_id=0)
        except BaseException as e:
            # Whether capture mode started is unknown and there is no id to close it with.
            self._mark_unusable(f"begin_trace_capture failed ({e!r}); the chip may be in capture mode")
            raise
        ended = False
        try:
            t_out = self._graph()
            ttnn.end_trace_capture(self.dev, tid, cq_id=0)
            ended = True
            ttnn.synchronize_device(self.dev)
        except BaseException as err:
            # Close the capture and release the trace. If either step fails, the chip is in a state this object cannot repair: refuse further work.
            try:
                if not ended:
                    ttnn.end_trace_capture(self.dev, tid, cq_id=0)     # close the open capture so later ops are not recorded into it
            except BaseException as e:
                self._mark_unusable(f"capture of trace {tid} failed ({err!r}) and closing it failed too ({e!r}); the chip may still be in capture mode")
            try:
                ttnn.release_trace(self.dev, tid)
            except BaseException as e:
                self._mark_unusable(f"capture of trace {tid} failed ({err!r}) and releasing it failed too ({e!r}); its memory may still be in use")
            raise
        self.trace_id, self.t_out = tid, t_out
