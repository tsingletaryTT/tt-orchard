# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""CPU checks for the Unlimited-SVG port (scripts/unlimited_svg). No chip, no ttnn.

`ttnn_port.py` runs here through `fake_ttnn.py` (a torch stand-in for the ttnn calls it makes) on a tiny random checkpoint, and its
hidden states are compared with `mirror.py`, the pure-torch decomposition that was checked against the Hugging Face captures with the
real weights. A pass shows the port's wiring (shapes, padding rows, cache positions, routing, RoPE tables). It does not show that the
real ttnn ops accept the calls: `scripts/unlimited_svg/hw_test.py` is that check.
"""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

HERE = Path(__file__).resolve().parent.parent / "scripts" / "unlimited_svg"
sys.path.insert(0, str(HERE))
import fake_ttnn  # noqa: E402
import mirror  # noqa: E402
import ttnn_port  # noqa: E402

TINY = dict(H=64, NH=2, HD=32, NL=3, NE=8, TOPK=3, DENSE_I=96, MOE_I=32, SHARED_I=64, VOCAB=256)


@pytest.fixture()
def tiny(monkeypatch, tmp_path):
    """Shrink the model constants in both modules, write a random checkpoint with the real tensor names, install the fake ttnn."""
    for mod in (mirror, ttnn_port):
        for k, v in TINY.items():
            if hasattr(mod, k):
                monkeypatch.setattr(mod, k, v)
    monkeypatch.setattr(mirror, "NL", TINY["NL"])
    monkeypatch.setitem(sys.modules, "ttnn", sys.modules.get("ttnn"))      # restored after the test
    fake_ttnn.install()
    g = torch.Generator().manual_seed(0)
    r = lambda *s, sc=0.08: (torch.randn(*s, generator=g) * sc).bfloat16()  # noqa: E731
    H, I, M, S = TINY["H"], TINY["DENSE_I"], TINY["MOE_I"], TINY["SHARED_I"]
    W = {"model.embed_tokens.weight": r(TINY["VOCAB"], H, sc=0.5), "lm_head.weight": r(TINY["VOCAB"], H), "model.norm.weight": (1 + r(H, sc=0.1))}
    for i in range(TINY["NL"]):
        p = f"model.layers.{i}."
        for n in ("q", "k", "v", "o"):
            # q and k are large so the attention scores are peaked: with small scores every softmax is near uniform and a wrong RoPE goes unseen
            W[p + f"self_attn.{n}_proj.weight"] = r(H, H, sc=0.3 if n in ("q", "k") else 0.08)
        W[p + "input_layernorm.weight"] = 1 + r(H, sc=0.1)
        W[p + "post_attention_layernorm.weight"] = 1 + r(H, sc=0.1)
        if i == 0:
            W[p + "mlp.gate_proj.weight"], W[p + "mlp.up_proj.weight"], W[p + "mlp.down_proj.weight"] = r(I, H), r(I, H), r(H, I)
        else:
            W[p + "mlp.gate.weight"] = r(TINY["NE"], H, sc=0.5)
            for n, shp in (("gate", (S, H)), ("up", (S, H)), ("down", (H, S))):
                W[p + f"mlp.shared_experts.{n}_proj.weight"] = r(*shp)
            for e in range(TINY["NE"]):
                for n, shp in (("gate", (M, H)), ("up", (M, H)), ("down", (H, M))):
                    W[p + f"mlp.experts.{e}.{n}_proj.weight"] = r(*shp)
    path = tmp_path / "tiny.safetensors"
    safetensors_torch.save_file(W, str(path))
    return W, path


def _cos(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


def test_rotate_half_matrix_equals_rotate_half():
    x = torch.randn(5, ttnn_port.HD)
    assert torch.equal(x @ ttnn_port.rotate_half_matrix(), mirror.rotate_half(x))


def test_router_does_not_renormalise():
    g = torch.Generator().manual_seed(1)
    ids, w = ttnn_port.route_host(torch.randn(7, ttnn_port.H, generator=g), torch.randn(ttnn_port.NE, ttnn_port.H, generator=g) * 0.02)
    # flat logits: the six chosen probabilities are a part of the whole, and the router leaves them as they are
    assert ids.shape == (7, ttnn_port.TOPK) and (w.sum(-1) < 0.5).all()


# two combinations cover both options of each switch; the other two cost 15 s each for no new path
@pytest.mark.parametrize("router,decode_attn", [("host", "sdpa"), ("device", "matmul")])
def test_port_matches_the_mirror_prefill_and_decode(tiny, decode_attn, router):
    W, path = tiny
    S = 37                                                # not a multiple of 32: exercises the padding rows
    g = torch.Generator().manual_seed(2)
    emb = (torch.randn(S, TINY["H"], generator=g) * 0.5).bfloat16()
    port = ttnn_port.UnlimitedSVGPort(fake_ttnn.FakeDevice(), str(path), max_len=128, router=router, decode_attn=decode_attn,
                                      n_layers=TINY["NL"], log=lambda *a: None)
    # The mirror is given the routing the port chose, layer by layer, so the two differ only by bf16 rounding. (Routing near-ties flip on
    # a random model and would otherwise hide a real fault behind a loose threshold.)
    got, routes = {}, {}

    def tap(i, h):
        got[i] = h.clone()
        if i > 0:
            routes[i] = port.last_route

    lg = port.prefill(emb, tap=tap)
    m = mirror.Mirror({k: v for k, v in W.items()}, torch.bfloat16)
    m.route = lambda i, x: routes[i]
    col = {}
    h = m.forward(emb, 0, col)
    for i in range(TINY["NL"]):
        assert _cos(got[i], col[i]) > 0.999, f"prefill layer {i}"
    assert _cos(lg, m.logits(h)) > 0.999
    for s, t in enumerate([5, 17, 200]):
        cur = {}

        def dtap(i, hh, cur=cur):
            cur[i] = hh.clone()
            if i > 0:
                routes[i] = port.last_route

        lg = port.decode(t, tap=dtap)
        col = {}
        h = m.forward(W["model.embed_tokens.weight"][t].unsqueeze(0), S + s, col)
        for i in range(TINY["NL"]):
            assert _cos(cur[i], col[i]) > 0.999, f"decode step {s} layer {i}"
        assert _cos(lg, m.logits(h)) > 0.999
    assert port.pos == S + 3


def test_port_refuses_bad_settings(tiny):
    W, path = tiny
    for kw in ({"router": "cpu"}, {"decode_attn": "flash"}, {"max_len": 100}, {"n_layers": 0}, {"n_layers": -1}, {"n_layers": 13}, {"n_layers": True},
               {"n_layers": 2.0}):
        with pytest.raises(ValueError):
            ttnn_port.UnlimitedSVGPort(fake_ttnn.FakeDevice(), str(path), log=lambda *a: None, **{"n_layers": 1, **kw})


def test_prompt_longer_than_cache_is_refused(tiny):
    W, path = tiny
    port = ttnn_port.UnlimitedSVGPort(fake_ttnn.FakeDevice(), str(path), max_len=128, n_layers=1, log=lambda *a: None)
    with pytest.raises(ValueError):
        port.prefill(torch.zeros(129, TINY["H"]).bfloat16())
