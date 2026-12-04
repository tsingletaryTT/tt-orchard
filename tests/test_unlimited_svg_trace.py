# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""CPU checks for the static (traceable) decode of the Unlimited-SVG port, through the torch stand-in for ttnn.

The static decode takes the token and position from device tensors, routes on the device and has no host read back, so a ttnn trace can replay
it. The stand-in (`fake_ttnn.py`) can record a "trace" (it re-runs the recorded ops against the current contents of the input tensors) and refuses
a host read or write while recording, which is the property a real trace needs. A pass shows the wiring; it says nothing about the real ops.
"""
import sys

import pytest

torch = pytest.importorskip("torch")
from test_unlimited_svg_port import TINY, _cos, tiny  # noqa: E402,F401  (tiny is a fixture)

import fake_ttnn  # noqa: E402
import mirror  # noqa: E402
import ttnn_port  # noqa: E402

PROMPT = 37


def build(path, **kw):
    kw = {"max_len": 128, "n_layers": TINY["NL"], "log": lambda *a: None, **kw}
    return ttnn_port.UnlimitedSVGPort(fake_ttnn.FakeDevice(), str(path), **kw)


def prefilled(path, **kw):
    p = build(path, **kw)
    g = torch.Generator().manual_seed(2)
    p.prefill((torch.randn(PROMPT, TINY["H"], generator=g) * 0.5).bfloat16())
    return p


TOKENS = [5, 17, 200, 9, 33, 1]


@pytest.mark.parametrize("mode", ["dense", "dense_loop", "sparse"])
def test_static_decode_matches_the_host_router_decode(tiny, mode):
    W, path = tiny
    ref, new = prefilled(path), prefilled(path, moe_decode=mode)
    for t in TOKENS:
        a, b = ref.decode(t), new.decode_static(t)
        assert _cos(a, b) > 0.9999, f"token {t}"
    assert new.pos == ref.pos == PROMPT + len(TOKENS)


@pytest.mark.parametrize("mode", ["dense", "dense_loop"])
def test_device_router_selects_what_the_host_router_selects(tiny, mode):
    W, path = tiny
    p = build(path, moe_decode=mode)
    g = torch.Generator().manual_seed(4)
    x = (torch.randn(1, 1, 1, TINY["H"], generator=g) * 3).bfloat16()
    d = p.layers[1]
    got = p._router_dense(d, p._up(x)).t.reshape(-1)                     # [64 -> NE] dense weights, float32
    ids, w = ttnn_port.route_host(x.reshape(1, -1), d["gate_w_host"])
    want = torch.zeros(TINY["NE"]).scatter_(0, ids[0], w[0])
    assert torch.allclose(got[: TINY["NE"]], want, atol=1e-6), (got, want)
    assert int((got > 0).sum()) == TINY["TOPK"]


@pytest.mark.parametrize("mode", ["dense", "dense_loop", "sparse"])
def test_moe_static_equals_the_mirror_with_the_same_routing(tiny, mode):
    W, path = tiny
    p = build(path, moe_decode=mode)
    g = torch.Generator().manual_seed(5)
    x = (torch.randn(1, 1, 1, TINY["H"], generator=g) * 1.0).bfloat16()
    m = mirror.Mirror(W, torch.bfloat16)
    got = p._moe_static(1, p.layers[1], p._up(x)).t.reshape(-1)
    want = m.moe(1, x.reshape(1, -1)).reshape(-1)
    assert _cos(got, want) > 0.9999


@pytest.mark.parametrize("mode", ["dense", "sparse"])
def test_trace_replay_equals_eager_static_decode_and_follows_the_position(tiny, mode):
    W, path = tiny
    ref = prefilled(path)                                                # the host-router decode, an independent path
    eager, traced = prefilled(path, moe_decode=mode), prefilled(path, moe_decode=mode)
    traced.enable_trace()
    for t in TOKENS:                                                     # six steps: the position changes every step
        a, b = eager.decode_static(t), traced.decode_static(t, traced=True)
        assert torch.equal(a, b), f"token {t}"
        # Eager and traced share the input code, so they can be wrong together (a position that never advances); the independent path cannot.
        assert _cos(ref.decode(t), b) > 0.9999, f"token {t} against the host-router decode"


HOST_TRAFFIC = {
    "host router": lambda p: (lambda i, d, x: p._moe(i, d, x, 1)),
    "read back": lambda p: (lambda i, d, x: (p._host(x), x)[1]),
    "upload": lambda p: (lambda i, d, x: (p._up(torch.zeros(1, 1, 1, TINY["H"]).bfloat16()), x)[1]),
}


@pytest.mark.parametrize("mode", ["dense", "sparse"])
def test_capture_passes_without_host_traffic(tiny, mode):
    W, path = tiny
    prefilled(path, moe_decode=mode).enable_trace()


@pytest.mark.parametrize("kind", sorted(HOST_TRAFFIC))
def test_capture_refuses_host_traffic(tiny, kind):
    """The stand-in raises on a read back or an upload while it records, as a real capture would not allow them."""
    W, path = tiny
    p = prefilled(path, moe_decode="dense")
    p._moe_static = HOST_TRAFFIC[kind](p)
    with pytest.raises(RuntimeError, match="during trace capture"):
        p.enable_trace()


def test_static_decode_needs_a_static_moe_mode(tiny):
    W, path = tiny
    with pytest.raises(ValueError):
        prefilled(path).decode_static(1)
    with pytest.raises(ValueError):
        build(path, moe_decode="sparsest")
    with pytest.raises(ValueError):
        prefilled(path).enable_trace()


def test_sparse_reads_exactly_the_routers_six_experts(tiny):
    """The point of the sparse step: each expert projection touches the router's six experts and no others (the dense step touches all of them)."""
    W, path = tiny
    p = prefilled(path, moe_decode="sparse")
    fake = sys.modules["ttnn"]
    fake.sparse_reads.clear()
    p.decode_static(5)
    reads = list(fake.sparse_reads)
    assert len(reads) == 3 * (TINY["NL"] - 1)                              # gate, up and down in each MoE layer
    for ids in reads:
        assert len(ids) == TINY["TOPK"] and len(set(ids)) == TINY["TOPK"] < TINY["NE"]
    for layer in range(TINY["NL"] - 1):                                    # the three projections of one layer use the same six, in the same order
        assert reads[3 * layer] == reads[3 * layer + 1] == reads[3 * layer + 2]


def test_sparse_router_returns_the_host_routers_experts_and_weights(tiny):
    W, path = tiny
    p = build(path, moe_decode="sparse")
    g = torch.Generator().manual_seed(4)
    x = (torch.randn(1, 1, 1, TINY["H"], generator=g) * 3).bfloat16()
    vals, idx = p._router_topk(p.layers[1], p._up(x))
    ids, w = ttnn_port.route_host(x.reshape(1, -1), p.layers[1]["gate_w_host"])
    got = dict(zip(idx.t.reshape(-1).tolist(), vals.t.float().reshape(-1).tolist()))
    want = dict(zip(ids[0].tolist(), w[0].tolist()))
    assert got.keys() == want.keys()
    assert all(abs(got[k] - want[k]) <= 0.01 * want[k] + 1e-6 for k in want)       # weights are the bf16 top-k values: within bf16 rounding


# ---- a traced port serving several prompts (the server calls reset for every request) -------------------------------------------------------
def prompt_embeds(seed, n):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, TINY["H"], generator=g) * 0.5).bfloat16()


@pytest.mark.parametrize("mode", ["dense", "sparse"])
def test_a_second_prompt_through_one_traced_port_equals_the_host_router_decode(tiny, mode):
    """reset must leave the captured trace reading the cache that the next prefill fills: the trace holds the cache buffers it was captured on."""
    W, path = tiny
    first, second = prompt_embeds(11, 37), prompt_embeds(12, 23)         # different prompts and lengths
    port = build(path, moe_decode=mode)
    port.prefill(first)
    port.enable_trace()
    for t in TOKENS[:3]:
        port.decode_static(t, traced=True)
    port.reset()
    port.prefill(second)                                                 # no enable_trace again: the same trace serves the next request
    ref = build(path)
    ref.prefill(second)
    for t in TOKENS:
        assert _cos(ref.decode(t), port.decode_static(t, traced=True)) > 0.9999, f"token {t} of the second prompt"


def test_reset_clears_the_cache_in_the_buffers_the_trace_reads(tiny):
    W, path = tiny
    port = prefilled(path, moe_decode="sparse")
    port.enable_trace()
    before = [id(t) for t in port.kc + port.vc]
    port.reset()
    assert [id(t) for t in port.kc + port.vc] == before                  # the same buffers, refilled
    assert all(float(t.t.abs().sum()) == 0.0 for t in port.kc + port.vc) and port.pos == 0


def test_enabling_the_trace_again_releases_the_first_one(tiny):
    W, path = tiny
    tt = sys.modules["ttnn"]
    port = prefilled(path, moe_decode="sparse")
    port.enable_trace()
    first = port.trace_id
    port.enable_trace()
    assert port.trace_id != first
    assert tt.live_traces() == [port.trace_id]                           # one trace allocated, not two
    assert port.decode_static(5, traced=True).shape                      # the new one runs


def test_enabling_the_trace_on_a_full_cache_is_refused_before_capturing(tiny):
    W, path = tiny
    tt = sys.modules["ttnn"]
    port = build(path, moe_decode="sparse")                              # max_len 128
    port.prefill(prompt_embeds(13, 128))                                 # fills every position
    with pytest.raises(ValueError, match="full"):
        port.enable_trace()
    assert tt.live_traces() == [] and port.trace_id is None
