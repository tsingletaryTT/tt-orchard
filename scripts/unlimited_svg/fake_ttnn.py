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
    def __init__(self, t, dtype="bf16", layout="tile"):
        self.t, self.dtype, self.layout = t, dtype, layout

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
    m.TILE_LAYOUT, m.ROW_MAJOR_LAYOUT, m.DRAM_MEMORY_CONFIG = "tile", "rm", "x"
    m.uint16 = "u16"
    m.MathFidelity = types.SimpleNamespace(HiFi4=4, HiFi2=2, LoFi=0)
    m.init_device_compute_kernel_config = lambda *a, **k: None
    def from_torch(t, device=None, dtype="bf16", layout=None, memory_config=None):
        out = FakeTensor(t.clone().long(), dtype) if dtype in ("u16", "u32", "i32") else _r(t, dtype)
        out.layout = layout or "tile"
        return out
    m.from_torch = from_torch
    m.to_torch = lambda t: t.t.clone()
    m.linear = lambda x, w, compute_kernel_config=None: _r(_v(x) @ _v(w), _dt(x, w))
    m.matmul = lambda a, b, transpose_b=False, dtype=None, compute_kernel_config=None: _r(
        _v(a) @ (_v(b).transpose(-1, -2) if transpose_b else _v(b)), dtype or _dt(a, b))
    m.add = lambda a, b: _r(_v(a) + _v(b), _dt(a, b))
    m.multiply = lambda a, b: _r(_v(a) * _v(b), _dt(a, b))
    m.silu = lambda a: _r(torch.nn.functional.silu(_v(a)), _dt(a))
    m.softmax = lambda a, dim=-1: _r(_v(a).softmax(dim), _dt(a))
    m.typecast = lambda a, dtype: FakeTensor(_v(a).long(), dtype) if dtype in ("u16", "u32", "i32") else _r(_v(a), dtype)

    def to_layout(a, layout, **k):
        return FakeTensor(_v(a).clone(), a.dtype, layout)
    m.to_layout = to_layout

    def rms_norm(x, epsilon, weight, compute_kernel_config=None):
        xf = _v(x)
        n = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + epsilon)
        return _r(weight.t.reshape(-1) * n.bfloat16().float(), _dt(x))
    m.rms_norm = rms_norm
    m.reshape = lambda a, shape: FakeTensor(_v(a).reshape(shape), a.dtype)
    m.transpose = lambda a, d0, d1: FakeTensor(_v(a).transpose(d0, d1).contiguous(), a.dtype)
    m.slice = lambda a, s, e, **k: FakeTensor(_v(a)[tuple(slice(i, j) for i, j in zip(s, e))].clone(), a.dtype)
    m.embedding = lambda ids, table, layout=None: FakeTensor(_v(table)[_v(ids).long()], table.dtype)

    m.CoreCoord = lambda x, y: (x, y)
    m.MatmulMultiCoreReuseMultiCast1DProgramConfig = lambda **k: types.SimpleNamespace(**k)
    m.sparse_reads = []                                  # the expert ids each indexed sparse_matmul call read, for tests

    def sparse_matmul(a, b, sparsity=None, indices=None, is_input_a_sparse=False, is_input_b_sparse=True, program_config=None, **k):
        """Only the indexed (gather) mode the port uses, with the checks the real op's contract makes: an on-device uint16 row-major id
        stick, a bf16 row-major sparsity operand (required and not read), a 1-D multicast program config, and b sparse."""
        if indices is None or indices.dtype != "u16" or indices.layout != "rm":
            raise ValueError("indexed sparse_matmul needs a ROW_MAJOR uint16 indices tensor")
        if sparsity is None or sparsity.dtype != "bf16" or sparsity.layout != "rm":
            raise ValueError("sparse_matmul needs a bf16 ROW_MAJOR sparsity operand")
        if program_config is None or not getattr(program_config, "mcast_in0", False) or not is_input_b_sparse:
            raise ValueError("sparse_matmul needs mcast_in0 and is_input_b_sparse")
        ids = _v(indices).reshape(-1).tolist()
        m.sparse_reads.append(list(ids))
        av, bv = _v(a), _v(b)
        if is_input_a_sparse:                            # a [1, n_active, M, K]: row i goes with expert ids[i]
            out = torch.stack([av[0, i] @ bv[0, e] for i, e in enumerate(ids)]).unsqueeze(0)            # [1, n_active, M, N]
        else:                                            # a [1, 1, M, K] shared
            out = torch.stack([av[0, 0] @ bv[0, e] for e in ids]).reshape(1, 1, 1, len(ids), av.shape[2], bv.shape[3])
        return _r(out, "bf16")
    m.sparse_matmul = sparse_matmul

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
    # ---- ops added for the static decode ----
    m.float32 = "fp32"
    m.CoreGrid = lambda y, x: (y, x)
    m.ShardStrategy = types.SimpleNamespace(HEIGHT="h")
    m.ShardOrientation = types.SimpleNamespace(ROW_MAJOR="r")
    m.create_sharded_memory_config = lambda **k: "sharded"
    m.to_memory_config = lambda a, mc: a
    m.synchronize_device = lambda dev: None
    m.concat = lambda ts, dim=0: _r(torch.cat([_v(t) for t in ts], dim), _dt(*ts))
    m.ge = lambda a, b: _r((_v(a) >= _v(b)).float(), _dt(a))
    m.permute = lambda a, dims: FakeTensor(_v(a).permute(*dims).contiguous(), a.dtype)
    m.sum = lambda a, dim, keepdim=False: _r(_v(a).sum(dim, keepdim=keepdim), _dt(a))
    def to_device(a, dev=None, memory_config=None):
        if state["tapes"] and not state["cap"]:
            raise RuntimeError("ttnn.to_device allocates device memory while a trace is live")
        return FakeTensor(a.t.clone(), a.dtype)
    m.to_device = to_device

    def copy_host_to_device_tensor(host, dev, cq_id=0):
        dev.t = host.t.clone()
    m.copy_host_to_device_tensor = copy_host_to_device_tensor

    def paged_update_cache(cache, x, update_idxs_tensor=None, page_table=None):
        pos = int(_v(update_idxs_tensor).reshape(-1)[0])
        cache.t[0, :, pos] = _v(x)[0, 0, : cache.t.shape[1]]                # x [1,1,heads,hd] -> cache [1,heads,S,hd] at pos
    m.experimental = types.SimpleNamespace(paged_update_cache=paged_update_cache)

    sdpa_list = m.transformer.scaled_dot_product_attention_decode

    def sdpa_decode2(q, kc, vc, cur_pos=None, cur_pos_tensor=None, scale=None, **kw):
        if cur_pos_tensor is not None:
            cur_pos = [int(_v(cur_pos_tensor).reshape(-1)[0])]
        return sdpa_list(q, kc, vc, cur_pos=cur_pos, scale=scale)
    m.transformer.scaled_dot_product_attention_decode = sdpa_decode2

    # ---- a recorded "trace": ops run as usual while recording and are put on a tape; replay runs the tape again on the current contents of the
    # input tensors. While recording, a read back or an upload raises, as a real capture would not allow it.
    state = {"cap": False, "tape": [], "tapes": {}, "next_id": 1, "log": []}      # tapes: live trace id -> its tape; log: ("capture"|"release", id)
    forbidden_on_device = {"to_torch"}

    # Ops that put new buffers on the device. While a trace is live (captured and still allocated) and nothing is being captured or replayed, a new buffer
    # can land on memory the trace's buffers need, so the stand-in refuses it, as it refuses host traffic during capture. In-place writes, host
    # tensors and read backs do not allocate.
    allocation_free = {"to_torch", "fill_cache", "update_cache", "paged_update_cache"}

    def allocates(name, k):
        return name not in allocation_free and not (name == "from_torch" and k.get("device") is None)

    def recorded(name, fn):
        def w(*a, **k):
            if state["cap"]:
                if name in forbidden_on_device or (name == "from_torch" and k.get("device") is not None):
                    raise RuntimeError(f"ttnn.{name} during trace capture")
            elif state["tapes"] and allocates(name, k):
                raise RuntimeError(f"ttnn.{name} allocates device memory while a trace is live")
            out = fn(*a, **k)
            if state["cap"]:
                state["tape"].append((fn, a, k, out))
            return out
        return w
    for name in ("linear", "matmul", "add", "multiply", "silu", "softmax", "typecast", "rms_norm", "reshape", "transpose", "slice", "embedding",
                 "fill_cache", "update_cache", "topk", "concat", "ge", "permute", "sum", "to_memory_config", "to_torch", "from_torch", "sparse_matmul", "to_layout"):
        setattr(m, name, recorded(name, getattr(m, name)))
    for holder, name in ((m.experimental, "paged_update_cache"), (m.transformer, "scaled_dot_product_attention"),
                         (m.transformer, "scaled_dot_product_attention_decode")):
        setattr(holder, name, recorded(name, getattr(holder, name)))

    def begin_trace_capture(dev, cq_id=0):
        state["cap"], state["tape"] = True, []
        tid = state["next_id"]
        state["next_id"] += 1
        state["log"].append(("capture", tid))
        return tid
    m.begin_trace_capture = begin_trace_capture

    def end_trace_capture(dev, tid, cq_id=0):
        state["cap"] = False
        state["tapes"][tid] = state["tape"]                 # the trace stays allocated until it is released
    m.end_trace_capture = end_trace_capture

    def release_trace(dev, tid):
        if tid not in state["tapes"]:
            raise RuntimeError(f"trace {tid} is not live")
        del state["tapes"][tid]
        state["log"].append(("release", tid))
    m.release_trace = release_trace
    m.capturing = lambda: state["cap"]                       # true between begin_trace_capture and end_trace_capture
    m.live_traces = lambda: sorted(state["tapes"])           # the stand-in's own view of allocated traces, for tests

    def execute_trace(dev, tid, cq_id=0, blocking=True):
        assert not state["cap"]
        if tid not in state["tapes"]:
            raise RuntimeError(f"trace {tid} is not live")
        for fn, a, k, out in state["tapes"][tid]:
            r = fn(*a, **k)
            for o, n in zip(out if isinstance(out, tuple) else (out,), r if isinstance(r, tuple) else (r,)):
                if isinstance(o, FakeTensor):
                    o.t, o.dtype = n.t, n.dtype
    m.execute_trace = execute_trace

    m.open_device = lambda device_id=0, **kw: FakeDevice()
    m.close_device = lambda dev: None
    sys.modules["ttnn"] = m
    return m


class FakeDevice:
    def arch(self):
        return "fake"
