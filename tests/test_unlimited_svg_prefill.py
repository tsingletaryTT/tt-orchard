# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""CPU checks for the dense-masked prefill MoE of the Unlimited-SVG port (`prefill_moe="dense"`), through the torch stand-in for ttnn.

The first port runs the experts of a prefill one at a time: for each expert that has tokens it uploads the row ids, the routing weights and a
scatter matrix. That is about 57 experts per layer, a few thousand ops and uploads per prefill. The dense form runs all 64 experts as batched
matmuls over the stacked weights and scales the outputs with one routing-weight tensor per layer. These tests check that the two give the same
hidden states and cache, and that the dense form uploads once per layer however the tokens route. A pass says nothing about speed.
"""
import pytest

torch = pytest.importorskip("torch")
from test_unlimited_svg_port import TINY, _cos, tiny  # noqa: E402,F401  (tiny is a fixture)
from test_unlimited_svg_trace import PROMPT, build  # noqa: E402

import sys  # noqa: E402


def embeds(seed=2, n=PROMPT):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, TINY["H"], generator=g) * 0.5).bfloat16()


def run(path, prompt=None, **kw):
    """Prefill; returns (port, logits, per-layer hidden states, number of uploads to the device during the prefill)."""
    p = build(path, **kw)
    tt = sys.modules["ttnn"]
    uploads = []
    real = tt.from_torch
    tt.from_torch = lambda *a, **k: (uploads.append(1) if k.get("device") is not None else None, real(*a, **k))[1]
    taps = []
    try:
        lg = p.prefill(embeds() if prompt is None else prompt, tap=lambda i, h: taps.append(h.clone()))
    finally:
        tt.from_torch = real
    return p, lg, taps, len(uploads)


def test_dense_prefill_matches_the_expert_loop(tiny):
    W, path = tiny
    _, lg_a, taps_a, _ = run(path)
    _, lg_b, taps_b, _ = run(path, prefill_moe="dense")
    for i, (a, b) in enumerate(zip(taps_a, taps_b)):
        assert _cos(a, b) > 0.9999, f"layer {i}"
    assert _cos(lg_a, lg_b) > 0.9999


def test_decode_after_a_dense_prefill_matches_decode_after_the_loop_prefill(tiny):
    W, path = tiny
    a, _, _, _ = run(path)
    b, _, _, _ = run(path, prefill_moe="dense")
    for t in (5, 17, 200, 9):
        assert _cos(a.decode(t), b.decode(t)) > 0.9999, f"token {t}"


def test_dense_prefill_uploads_once_per_moe_layer_whatever_the_routing(tiny):
    W, path = tiny
    _, _, _, two = run(path, prefill_moe="dense", n_layers=2)
    _, _, _, three = run(path, prefill_moe="dense", n_layers=3)
    assert three - two == 1                                    # one routing-weight tensor for the one extra MoE layer
    other = embeds(seed=9) * 2.0                               # routes differently
    _, _, _, three_other = run(path, other, prefill_moe="dense", n_layers=3)
    assert three_other == three
    _, _, _, loop_two = run(path, n_layers=2)
    _, _, _, loop_three = run(path, n_layers=3)
    assert loop_three - loop_two > 3                           # the expert loop uploads several times per experts-with-tokens


def test_prefill_moe_is_validated(tiny):
    W, path = tiny
    with pytest.raises(ValueError):
        build(path, prefill_moe="sparse")
