"""Pure-torch mirror of the Unlimited-SVG decoder, in the op decomposition the ttnn port uses.

Purpose: prove the structure on CPU before chip time. Nothing here imports ttnn.
Ops (each maps to one ttnn op in ttnn_port.py):
  rmsnorm          -> ttnn.rms_norm (fp32 variance, eps 1e-6)
  q/k/v/o linear   -> ttnn.linear, four separate [1280,1280] weights (no bias)
  rope             -> HF Llama "rotate_half" form: x*cos + rotate_half(x)*sin, base 10000,
                      head_dim 128, NOT the interleaved form. cos/sin tables are built on host.
  attention        -> causal softmax(q k^T / sqrt(128)) v, plain MHA with 10 heads (no GQA)
  dense MLP        -> silu(gate x) * (up x) -> down (layer 0, width 6848)
  router           -> fp32 logits = x @ Wg^T, softmax over 64, top-6, weights NOT renormalised
  routed experts   -> each of the 64 experts is silu(gate x)*up x -> down (width 896)
                      "loop" mode: per-expert gather of the tokens routed to it (HF structure)
                      "dense" mode: every expert on every token, masked by a [tokens,64] weight
                      matrix (the shape the chip port uses at decode, where 6 of 64 are live)
  shared experts   -> one MLP of width 1792 (2 x 896), added to the routed sum
  KV cache         -> per layer K,V [1,10,T,128] appended after RoPE
"""
import math
import torch
import torch.nn.functional as F
from safetensors import safe_open

H, NH, HD, NL, NE, TOPK = 1280, 10, 128, 12, 64, 6
EPS, THETA, VOCAB = 1e-6, 10000.0, 129280


def load_weights(path, dtype):
    """Decoder tensors only (the encoder stays on the host and is not needed here)."""
    W = {}
    with safe_open(path, "pt") as f:
        for k in f.keys():
            if k.startswith("model.layers.") or k in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"):
                W[k] = f.get_tensor(k).to(dtype)
    return W


def rope_tables(n, dtype, start=0):
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2).float() / HD))
    t = torch.arange(start, start + n).float()
    fr = torch.outer(t, inv)
    emb = torch.cat((fr, fr), -1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x):
    a, b = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-b, a), -1)


def rmsnorm(x, w):
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)
    return w * xf.to(x.dtype)


def mlp(x, g, u, d):
    return F.linear(F.silu(F.linear(x, g)) * F.linear(x, u), d)


class Mirror:
    def __init__(self, W, dtype, moe_mode="loop"):
        self.W, self.dtype, self.moe_mode = W, dtype, moe_mode
        self.kv = [None] * NL

    def p(self, i, n):
        return self.W[f"model.layers.{i}.{n}"]

    def attn(self, i, x, pos0):
        T = x.shape[0]
        q = F.linear(x, self.p(i, "self_attn.q_proj.weight")).view(T, NH, HD).transpose(0, 1)
        k = F.linear(x, self.p(i, "self_attn.k_proj.weight")).view(T, NH, HD).transpose(0, 1)
        v = F.linear(x, self.p(i, "self_attn.v_proj.weight")).view(T, NH, HD).transpose(0, 1)
        cos, sin = rope_tables(T, x.dtype, pos0)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        if self.kv[i] is not None:
            k = torch.cat([self.kv[i][0], k], 1); v = torch.cat([self.kv[i][1], v], 1)
        self.kv[i] = (k, v)
        S = k.shape[1]
        sc = (q @ k.transpose(1, 2)) / math.sqrt(HD)
        if T > 1:                      # prefill: causal over the whole prompt (image tokens included)
            mask = torch.ones(T, S, dtype=torch.bool).tril(S - T)
            sc = sc.masked_fill(~mask, float("-inf"))
        pr = torch.softmax(sc.float(), -1).to(x.dtype)
        o = (pr @ v).transpose(0, 1).reshape(T, H)
        return F.linear(o, self.p(i, "self_attn.o_proj.weight"))

    def route(self, i, x):
        logits = F.linear(x.float(), self.p(i, "mlp.gate.weight").float())
        probs = logits.softmax(-1)
        w, ids = torch.topk(probs, TOPK, -1, sorted=False)
        return ids, w                   # raw softmax probabilities, no renormalisation

    def moe(self, i, x, ids=None, w=None):
        if ids is None:
            ids, w = self.route(i, x)
        self.last_route = (ids, w)
        T = x.shape[0]
        ex = lambda e, n: self.p(i, f"mlp.experts.{e}.{n}.weight")
        if self.moe_mode == "loop":
            y = torch.zeros(T, H, dtype=torch.float32)
            for e in range(NE):
                tok, slot = (ids == e).nonzero(as_tuple=True)
                if tok.numel() == 0:
                    continue
                out = mlp(x[tok], ex(e, "gate_proj"), ex(e, "up_proj"), ex(e, "down_proj"))
                y.index_add_(0, tok, out.float() * w[tok, slot].unsqueeze(-1))
            routed = y.to(x.dtype)
        else:                            # "dense": [T,64] weight matrix, every expert on every token
            dense_w = torch.zeros(T, NE).scatter_(1, ids, w)
            y = torch.zeros(T, H, dtype=torch.float32)
            for e in range(NE):
                out = mlp(x, ex(e, "gate_proj"), ex(e, "up_proj"), ex(e, "down_proj"))
                y += out.float() * dense_w[:, e:e + 1]
            routed = y.to(x.dtype)
        sh = mlp(x, self.p(i, "mlp.shared_experts.gate_proj.weight"), self.p(i, "mlp.shared_experts.up_proj.weight"),
                 self.p(i, "mlp.shared_experts.down_proj.weight"))
        return routed + sh

    def layer(self, i, h, pos0):
        a = self.attn(i, rmsnorm(h, self.p(i, "input_layernorm.weight")), pos0)
        h = h + a
        x = rmsnorm(h, self.p(i, "post_attention_layernorm.weight"))
        if i == 0:
            m = mlp(x, self.p(0, "mlp.gate_proj.weight"), self.p(0, "mlp.up_proj.weight"), self.p(0, "mlp.down_proj.weight"))
        else:
            m = self.moe(i, x)
        return h + m

    def forward(self, h, pos0=0, collect=None):
        for i in range(NL):
            h = self.layer(i, h, pos0)
            if collect is not None:
                collect[i] = h.clone()
                if i > 0: collect[("route", i)] = self.last_route
        return h

    def logits(self, h):
        return F.linear(rmsnorm(h[-1:], self.W["model.norm.weight"]), self.W["lm_head.weight"]).float()[0]
