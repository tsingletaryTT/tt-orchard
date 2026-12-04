# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""A torch stand-in for the handful of ttnn calls `ttnn_port.py` makes, so the port's own logic (shapes, indices, cache
positions, routing, padding) runs on the CPU. It checks the port's wiring and nothing about ttnn itself: it ignores tile padding, program
configs, memory configs and fidelity, and it computes in float32 then rounds to bf16 after each op. A pass here says
nothing about whether the real ttnn op accepts the call; that is what the hardware test is for.

    from fake_ttnn import install; install()      # puts the fake in sys.modules["ttnn"]
"""
import sys
import types

import torch


class FakeTensor:
    def __init__(self, t, dtype="bf16"):
        self.t, self.dtype = t, dtype

    @property
    def shape(self):
        return tuple(self.t.shape)


def _r(t, dtype):
    """Round a float32 result to the dtype a real ttnn tensor would hold."""
    if dtype == "bf16":
        return FakeTensor(t.float().bfloat16().float(), "bf16")
    return FakeTensor(t.float(), dtype)


def _v(x):
    return x.t if isinstance(x, FakeTensor) else x


def _dt(*xs):
    return "fp32" if any(isinstance(x, FakeTensor) and x.dtype == "fp32" for x in xs) else "bf16"


def install():
    m = types.ModuleType("ttnn")
    m.bfloat16, m.bfloat8_b, m.float32, m.uint32, m.int32 = "bf16", "bf16", "fp32", "u32", "i32"
    m.TILE_LAYOUT = m.ROW_MAJOR_LAYOUT = m.DRAM_MEMORY_CONFIG = "x"
    m.MathFidelity = types.SimpleNamespace(HiFi4=4, HiFi2=2, LoFi=0)
    m.init_device_compute_kernel_config = lambda *a, **k: None
    m.from_torch = lambda t, device=None, dtype="bf16", layout=None, memory_config=None: (
        FakeTensor(t.clone().long(), "u32") if dtype in ("u32", "i32") else _r(t, dtype))
    m.to_torch = lambda t: t.t.clone()
    m.linear = lambda x, w, compute_kernel_config=None: _r(_v(x) @ _v(w), _dt(x, w))
    m.matmul = lambda a, b, transpose_b=False, dtype=None, compute_kernel_config=None: _r(
        _v(a) @ (_v(b).transpose(-1, -2) if transpose_b else _v(b)), dtype or _dt(a, b))
    m.add = lambda a, b: _r(_v(a) + _v(b), _dt(a, b))
    m.multiply = lambda a, b: _r(_v(a) * _v(b), _dt(a, b))
    m.silu = lambda a: _r(torch.nn.functional.silu(_v(a)), _dt(a))
    m.softmax = lambda a, dim=-1: _r(_v(a).softmax(dim), _dt(a))
    m.typecast = lambda a, dtype: _r(_v(a), dtype)

    def rms_norm(x, epsilon, weight, compute_kernel_config=None):
        xf = _v(x)
        n = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + epsilon)
        return _r(weight.t.reshape(-1) * n.bfloat16().float(), _dt(x))
    m.rms_norm = rms_norm
    m.reshape = lambda a, shape: FakeTensor(_v(a).reshape(shape), a.dtype)
    m.transpose = lambda a, d0, d1: FakeTensor(_v(a).transpose(d0, d1).contiguous(), a.dtype)
    m.slice = lambda a, s, e, **k: FakeTensor(_v(a)[tuple(slice(i, j) for i, j in zip(s, e))].clone(), a.dtype)
    m.embedding = lambda ids, table, layout=None: FakeTensor(_v(table)[_v(ids).long()], table.dtype)

    def fill_cache(cache, x, batch):
        cache.t[:, :, : x.shape[2]] = _v(x)
    m.fill_cache = fill_cache

    def update_cache(cache, x, pos):
        cache.t[:, :, pos:pos + 1] = _v(x)
    m.update_cache = update_cache

    def topk(a, k, dim=-1, largest=True, sorted=True, stable=False):
        v, i = torch.topk(_v(a), k, dim=dim, largest=largest, sorted=sorted)
        return _r(v, _dt(a)), FakeTensor(i, "u32")
    m.topk = topk

    def sdpa(q, k, v, is_causal=True, scale=None, **kw):
        qq, kk, vv = _v(q), _v(k), _v(v)
        sc = (qq @ kk.transpose(-1, -2)) * scale
        T = qq.shape[2]
        if is_causal:
            sc = sc.masked_fill(~torch.ones(T, T, dtype=torch.bool).tril(), float("-inf"))
        return _r(sc.softmax(-1) @ vv, "bf16")

    def sdpa_decode(q, kc, vc, cur_pos, scale=None, **kw):
        p = cur_pos[0]
        qq = _v(q).transpose(1, 2)                         # [1,1,nh,hd] -> [1,nh,1,hd]
        sc = (qq @ _v(kc)[:, :, : p + 1].transpose(-1, -2)) * scale
        return _r((sc.softmax(-1) @ _v(vc)[:, :, : p + 1]).transpose(1, 2), "bf16")
    m.transformer = types.SimpleNamespace(scaled_dot_product_attention=sdpa, scaled_dot_product_attention_decode=sdpa_decode)
    m.open_device = lambda device_id=0: FakeDevice()
    m.close_device = lambda dev: None
    sys.modules["ttnn"] = m
    return m


class FakeDevice:
    def arch(self):
        return "fake"
