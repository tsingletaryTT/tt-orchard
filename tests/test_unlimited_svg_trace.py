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
    # The reference and eager steps allocate on the device, so they run before the trace exists (any allocation while a trace is live is unsafe).
    want_ref, want_eager = [ref.decode(t) for t in TOKENS], [eager.decode_static(t) for t in TOKENS]
    traced.enable_trace()
    for t, a, r in zip(TOKENS, want_eager, want_ref):                    # six steps: the position changes every step
        b = traced.decode_static(t, traced=True)
        assert torch.equal(a, b), f"token {t}"
        # Eager and traced share the input code, so they can be wrong together (a position that never advances); the independent path cannot.
        assert _cos(r, b) > 0.9999, f"token {t} against the host-router decode"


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


def reference_decodes(path, prompt, tokens):
    """The host-router decode of `prompt`, computed before any trace is live."""
    ref = build(path)
    ref.prefill(prompt)
    return [ref.decode(t) for t in tokens]


@pytest.mark.parametrize("mode", ["dense", "sparse"])
def test_a_second_prompt_after_reset_and_prefill_equals_the_host_router_decode(tiny, mode):
    """The server's sequence: enable_trace, decode, reset, prefill a different prompt, enable_trace again, decode. The prefill drops the live trace
    (its buffers could land on memory the trace uses) and the next capture is made on the same cache buffers."""
    W, path = tiny
    first, second = prompt_embeds(11, 37), prompt_embeds(12, 23)         # different prompts and lengths
    want = reference_decodes(path, second, TOKENS)
    port = build(path, moe_decode=mode)
    port.prefill(first)
    port.enable_trace()
    for t in TOKENS[:3]:
        port.decode_static(t, traced=True)
    port.reset()
    port.prefill(second)                                                 # must not allocate while the old trace is live
    assert port.trace_id is None and sys.modules["ttnn"].live_traces() == []
    with pytest.raises(ValueError, match="enable_trace"):
        port.decode_static(TOKENS[0], traced=True)                       # the old trace is gone and no new one exists yet
    port.enable_trace()
    for t, w in zip(TOKENS, want):
        assert _cos(w, port.decode_static(t, traced=True)) > 0.9999, f"token {t} of the second prompt"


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


# ---- allocations while a trace is live ----------------------------------------------------------------------------------------------------
def test_the_stand_in_refuses_a_device_allocation_while_a_trace_is_live(tiny):
    """The instrument for the tests below: it must be able to fail. A new device buffer while a trace is live is refused; host tensors, in-place
    writes and read backs are not allocations."""
    W, path = tiny
    port = prefilled(path, moe_decode="sparse")
    port.enable_trace()
    with pytest.raises(RuntimeError, match="allocates device memory while a trace is live"):
        port._up(torch.zeros(1, 1, 32, 32).bfloat16())
    with pytest.raises(RuntimeError, match="to_device allocates device memory while a trace is live"):
        sys.modules["ttnn"].to_device(sys.modules["ttnn"].from_torch(torch.zeros(4, 4)), port.dev)
    sys.modules["ttnn"].from_torch(torch.zeros(4, 4))                    # a host tensor: allowed
    port.decode_static(5, traced=True)                                   # replay and the logits read back: allowed
    port.reset()                                                         # an in-place refill of the cache: allowed


@pytest.mark.parametrize("call", ["prefill", "decode", "decode_static"])
def test_every_call_that_allocates_drops_a_live_trace_first(tiny, call):
    W, path = tiny
    port = prefilled(path, moe_decode="sparse")
    port.enable_trace()
    assert sys.modules["ttnn"].live_traces() == [port.trace_id]
    if call == "prefill":
        port.reset()
        port.prefill(prompt_embeds(14, 20))
    elif call == "decode":
        port.decode(7)                                                   # the host-router step allocates
    else:
        port.decode_static(7)                                            # the eager static step allocates
    assert port.trace_id is None and sys.modules["ttnn"].live_traces() == []


# ---- a failed capture must not leave a runnable trace -------------------------------------------------------------------------------------
class Boom(RuntimeError):
    pass


def failing_after(n_calls, real):
    state = {"n": 0}

    def f(*a, **k):
        state["n"] += 1
        if state["n"] > n_calls:
            raise Boom("capture failed part-way")
        return real(*a, **k)
    return f


def test_a_capture_that_fails_part_way_leaves_no_trace_and_the_port_refuses_traced_steps(tiny):
    W, path = tiny
    tt = sys.modules["ttnn"]
    port = prefilled(path, moe_decode="sparse")
    port._graph = failing_after(1, port._graph)                          # the compile run works, the captured run raises
    with pytest.raises(Boom):
        port.enable_trace()
    assert port.trace_id is None                                         # recorded only after the capture ended
    assert tt.live_traces() == [] and not tt.capturing()                 # the half-captured trace is released and the capture is closed
    with pytest.raises(ValueError, match="enable_trace"):
        port.decode_static(5, traced=True)
    del port._graph                                                      # back to the real step: a new capture works
    port.enable_trace()
    assert port.decode_static(5, traced=True).shape


def test_a_failure_after_the_capture_ended_also_releases_the_trace(tiny):
    W, path = tiny
    tt = sys.modules["ttnn"]
    port = prefilled(path, moe_decode="sparse")
    real = tt.synchronize_device
    tt.synchronize_device = failing_after(1, real)                       # the first synchronize (before the capture) works, the one after fails
    try:
        with pytest.raises(Boom):
            port.enable_trace()
    finally:
        tt.synchronize_device = real
    assert port.trace_id is None and tt.live_traces() == []
    with pytest.raises(ValueError, match="enable_trace"):
        port.decode_static(5, traced=True)


# ---- a failure that cannot be recovered from leaves the port unusable (Copilot review of PR 911, round 3) --------------------------------
# After a failed capture the port closes the capture and releases the trace. If that cleanup fails too, the chip may still be in capture mode or
# hold a trace nobody can name, and any further device work could be recorded into it or land on its memory. The port then refuses all device
# work until the server is restarted, as the Granite runtime does (`pkgsrc/runtime/granite_trace.py`: mark_unusable / check_usable).
def make_unusable(port, how):
    """Drive `port` into each way recovery can fail. Returns a function that undoes the stand-in patches."""
    tt = sys.modules["ttnn"]
    saved = {k: getattr(tt, k) for k in ("begin_trace_capture", "end_trace_capture", "release_trace")}

    def boom(*a, **k):
        raise Boom("injected")
    if how == "begin_raises":
        tt.begin_trace_capture = boom
    elif how == "cleanup_end_raises":                                     # the capture fails, then closing it fails as well
        port._graph = failing_after(1, port._graph)
        tt.end_trace_capture = boom
    elif how == "cleanup_release_raises":                                 # the capture fails, the capture closes, the release fails
        port._graph = failing_after(1, port._graph)
        tt.release_trace = boom
    elif how == "release_after_end_raises":                               # the capture ended, a later step failed, and the release fails
        real = tt.synchronize_device
        tt.synchronize_device = failing_after(1, real)
        tt.release_trace = boom
        saved["synchronize_device"] = real
    else:
        raise AssertionError(how)

    def undo():
        for k, v in saved.items():
            setattr(tt, k, v)
        port.__dict__.pop("_graph", None)
    return undo


HOWS = ["begin_raises", "cleanup_end_raises", "cleanup_release_raises", "release_after_end_raises"]


@pytest.mark.parametrize("how", HOWS)
def test_a_failed_recovery_marks_the_port_unusable(tiny, how):
    W, path = tiny
    port = prefilled(path, moe_decode="sparse")
    undo = make_unusable(port, how)
    try:
        with pytest.raises((Boom, RuntimeError)) as e:
            port.enable_trace()
        assert isinstance(e.value, Boom) or "injected" in str(e.value)       # the caller sees the failure that started it
    finally:
        undo()
    assert isinstance(port.unusable, str) and "injected" in port.unusable                 # the reason is kept, and names the failure
    assert port.trace_id is None


ENTRY_POINTS = {
    "reset": lambda p: p.reset(),
    "prefill": lambda p: p.prefill(prompt_embeds(1, 20)),
    "decode": lambda p: p.decode(5),
    "decode_static": lambda p: p.decode_static(5),
    "decode_static_traced": lambda p: p.decode_static(5, traced=True),
    "enable_trace": lambda p: p.enable_trace(),
}


@pytest.mark.parametrize("entry", sorted(ENTRY_POINTS))
@pytest.mark.parametrize("how", ["begin_raises", "cleanup_end_raises"])
def test_an_unusable_port_refuses_every_device_call_even_after_the_fault_is_gone(tiny, how, entry):
    W, path = tiny
    tt = sys.modules["ttnn"]
    port = prefilled(path, moe_decode="sparse")
    undo = make_unusable(port, how)
    try:
        with pytest.raises((Boom, RuntimeError)):
            port.enable_trace()
    finally:
        undo()                                                            # the stand-in works again; the port must still refuse
    before = (list(tt.live_traces()), tt.capturing(), port.pos)
    with pytest.raises(RuntimeError, match="unusable until the server is restarted"):
        ENTRY_POINTS[entry](port)
    assert (list(tt.live_traces()), tt.capturing(), port.pos) == before     # nothing ran on the device


def test_a_release_that_fails_while_dropping_the_trace_marks_the_port_unusable(tiny):
    W, path = tiny
    tt = sys.modules["ttnn"]
    port = prefilled(path, moe_decode="sparse")
    port.enable_trace()
    real = tt.release_trace

    def boom(*a, **k):
        raise Boom("injected")
    tt.release_trace = boom
    try:
        with pytest.raises(Boom):
            port.prefill(prompt_embeds(1, 20))                            # a prefill drops the live trace first, and that fails
    finally:
        tt.release_trace = real
    assert port.unusable and port.trace_id is None
    with pytest.raises(RuntimeError, match="unusable until the server is restarted"):
        port.decode_static(5)


def test_a_capture_failure_that_cleans_up_fine_leaves_the_port_usable(tiny):
    W, path = tiny
    tt = sys.modules["ttnn"]
    port = prefilled(path, moe_decode="sparse")
    real_end, calls = tt.end_trace_capture, []

    def end_fails_once(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise Boom("first end fails")
        return real_end(*a, **k)                                          # the cleanup's end works
    tt.end_trace_capture = end_fails_once
    try:
        with pytest.raises(Boom):
            port.enable_trace()
    finally:
        tt.end_trace_capture = real_end
    assert port.unusable is None and not tt.capturing() and tt.live_traces() == []
    port.enable_trace()                                                   # a new capture works
    assert port.decode_static(5, traced=True).shape
