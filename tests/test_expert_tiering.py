# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Hot experts on the chips, the rest in host memory (issue 739): the placement record, the share of picks it keeps on the chips, and a CPU model of the
tiered computation that must give the same numbers as the all-resident layer.

The share of picks a hot set keeps depends on whether each layer has its own hot set. On Qwen3-Coder-Next (the committed skew measurement) the busiest
quarter of the experts of each layer takes 81 percent of that layer's picks, but one set of expert ids shared by all 48 layers keeps 40 percent, close to the 25
percent of a random choice: the experts that are hot differ from layer to layer. The memory cost is the same for both, so the record is per layer.
"""
import json
import math
from pathlib import Path

import pytest
import torch

from orchard import expert_placement as ep

SKEW_FILE = Path(__file__).resolve().parent.parent / "docs" / "run-logs" / "2026-11-25-expert-skew-qwen3-coder-next.json"


# ---- choosing the hot experts of one layer -------------------------------------------------------------------------------

def test_the_busiest_experts_are_chosen_and_listed_in_index_order():
    assert ep.choose_hot([5, 90, 3, 70, 1, 80], 3) == [1, 3, 5]


def test_a_tie_goes_to_the_lower_expert_index():
    assert ep.choose_hot([4, 4, 4, 4, 9], 3) == [0, 1, 4]


@pytest.mark.parametrize("n_hot,want", [(0, []), (4, [0, 1, 2, 3])])
def test_none_and_all_of_the_experts_can_be_hot(n_hot, want):
    assert ep.choose_hot([1, 2, 3, 4], n_hot) == want


@pytest.mark.parametrize("load,n", [([], 0), ([1, 2], -1), ([1, 2], 3), ([1, 2], True), ([1, 2], 1.5), ([1, -1], 1), ([1, float("nan")], 1),
                                    ([1, float("inf")], 1), ([1, True], 1), ([1, "2"], 1), ("12", 1), (None, 1),
                                    ({0: 5, 1: 3}, 1), ({1, 2}, 1)])
def test_a_load_or_count_that_cannot_be_right_is_refused(load, n):
    with pytest.raises(ep.PlacementError):
        ep.choose_hot(load, n)


# ---- the record ----------------------------------------------------------------------------------------------------------

def test_a_hot_set_names_each_layers_experts_in_index_order():
    h = ep.HotSet(n_experts=6, layers=((3, 1), (0, 5)), source="test")
    assert h.layers == ((1, 3), (0, 5)) and h.layer(1) == (0, 5)


def test_the_record_round_trips_and_names_its_schema():
    h = ep.HotSet(n_experts=8, layers=((0, 1), (2, 3), (4, 5)), source="a measurement")
    rec = h.record()
    assert rec["schema"] == "orchard-hot-experts/1" and rec["n_layers"] == 3 and rec["n_experts"] == 8
    assert json.loads(json.dumps(rec)) == rec
    assert ep.HotSet.from_record(rec) == h


def test_a_set_with_the_same_experts_in_every_layer_says_so():
    assert ep.HotSet(8, ((1, 2),) * 3).uniform is True
    assert ep.HotSet(8, ((1, 2), (1, 3))).uniform is False


GOOD = {"schema": "orchard-hot-experts/1", "n_experts": 4, "n_layers": 2, "layers": [[0, 1], [2, 3]], "source": "s"}


@pytest.mark.parametrize("patch", [
    {"schema": "orchard-hot-experts/2"}, {"schema": None}, {"n_experts": 0}, {"n_experts": True}, {"n_experts": 2.5}, {"n_experts": 10 ** 9},
    {"n_layers": 3}, {"n_layers": "2"}, {"layers": []}, {"layers": "01"}, {"layers": [[0, 1], "23"]}, {"layers": [[0, 0], [2, 3]]},
    {"layers": [[0, 4], [2, 3]]}, {"layers": [[-1, 1], [2, 3]]}, {"layers": [[0, True], [2, 3]]}, {"layers": [[0, 1.0], [2, 3]]},
    {"source": 5}, {"source": "x" * 201}, {"source": "two\nlines"}, {"source": "esc\x1b[31m"},
])
def test_a_record_that_cannot_be_right_is_refused(patch):
    with pytest.raises(ep.PlacementError):
        ep.HotSet.from_record({**GOOD, **patch})


@pytest.mark.parametrize("rec", [None, [], "x", 5, {**GOOD, "extra": 1}, {k: v for k, v in GOOD.items() if k != "layers"}])
def test_a_record_of_the_wrong_shape_is_refused(rec):
    with pytest.raises(ep.PlacementError):
        ep.HotSet.from_record(rec)


def test_a_record_with_too_many_layers_is_refused():
    with pytest.raises(ep.PlacementError, match="layers"):
        ep.HotSet.from_record({**GOOD, "n_layers": 5000, "layers": [[0]] * 5000})


# ---- from measured counts ------------------------------------------------------------------------------------------------

COUNTS = [[50, 1, 40, 1], [1, 60, 1, 30], [20, 20, 1, 90]]          # three layers, four experts: counts[layer][expert]


def test_each_layer_gets_its_own_busiest_experts():
    h = ep.HotSet.from_counts(COUNTS, 2)
    assert h.layers == ((0, 2), (1, 3), (0, 3)) and h.uniform is False          # layer 2 ties on 20 and 20: the lower index


def test_one_set_for_all_layers_uses_the_counts_summed_over_the_layers():
    h = ep.HotSet.from_counts(COUNTS, 2, shared=True)       # totals 71, 81, 42, 121
    assert h.layers == ((1, 3),) * 3 and h.uniform is True


@pytest.mark.parametrize("counts", [[], [[]], [[1, 2], [1]], [[1, -2]], [[1, True]], [[1.5, 2]], "12", [[1, 2], "34"], [[1, float("nan")]]])
def test_counts_that_cannot_be_right_are_refused(counts):
    with pytest.raises(ep.PlacementError):
        ep.HotSet.from_counts(counts, 1)


def test_more_hot_experts_than_experts_is_refused():
    with pytest.raises(ep.PlacementError):
        ep.HotSet.from_counts(COUNTS, 5)


# ---- the share of picks the chips serve ------------------------------------------------------------------------------------

def test_the_share_is_the_picks_on_hot_experts_over_all_picks():
    h = ep.HotSet(4, ((0,), (1,), (3,)))
    assert ep.hit_share(h, COUNTS) == pytest.approx((50 + 60 + 90) / (92 + 92 + 131))


def test_a_set_chosen_on_the_same_counts_keeps_at_least_as_much_as_any_other_set_of_that_size():
    best = ep.HotSet.from_counts(COUNTS, 2)
    for other in (ep.HotSet(4, ((1, 3),) * 3), ep.HotSet(4, ((2, 3),) * 3), ep.HotSet.from_counts(COUNTS, 2, shared=True)):
        assert ep.hit_share(best, COUNTS) >= ep.hit_share(other, COUNTS)


def test_no_picks_have_no_share():
    assert ep.hit_share(ep.HotSet(2, ((0,),)), [[0, 0]]) is None


def test_counts_for_other_layers_or_experts_than_the_set_names_are_refused():
    with pytest.raises(ep.PlacementError, match="layers"):
        ep.hit_share(ep.HotSet(4, ((0,), (1,))), COUNTS)
    with pytest.raises(ep.PlacementError, match="experts"):
        ep.hit_share(ep.HotSet(3, ((0,),) * 3), COUNTS)


# ---- the measurement the claim rests on ------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def skew():
    return {name: res["counts"] for name, res in json.loads(SKEW_FILE.read_text()).items()}


@pytest.mark.parametrize("fraction,per_layer,shared", [(0.10, 0.538, 0.193), (0.25, 0.809, 0.403), (0.50, 0.963, 0.666)])
def test_a_hot_set_shared_by_all_layers_keeps_about_half_the_picks_a_per_layer_set_keeps(skew, fraction, per_layer, shared):
    """Qwen3-Coder-Next, 512 experts, 48 layers, the project documents: the committed measurement (docs/run-logs/2026-11-25-...)."""
    n = int(512 * fraction)
    own = ep.hit_share(ep.HotSet.from_counts(skew["docs"], n), skew["docs"])
    one = ep.hit_share(ep.HotSet.from_counts(skew["docs"], n, shared=True), skew["docs"])
    assert own == pytest.approx(per_layer, abs=0.001) and one == pytest.approx(shared, abs=0.001)
    assert one < own


def test_a_set_chosen_on_one_text_keeps_less_of_another_texts_picks(skew):
    docs_set = ep.HotSet.from_counts(skew["docs"], 128)
    code_set = ep.HotSet.from_counts(skew["code"], 128)
    assert ep.hit_share(docs_set, skew["docs"]) == pytest.approx(0.809, abs=0.001)
    assert ep.hit_share(docs_set, skew["code"]) == pytest.approx(0.640, abs=0.001)
    assert ep.hit_share(code_set, skew["code"]) == pytest.approx(0.747, abs=0.001)
    assert ep.hit_share(code_set, skew["docs"]) == pytest.approx(0.715, abs=0.001)


# ---- the tiered computation equals the all-resident one ------------------------------------------------------------------------

def moe_inputs(tokens=24, dim=16, ff=8, n=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, dim, generator=g)
    router = torch.randn(dim, n, generator=g)
    experts = [(torch.randn(dim, ff, generator=g) * 0.3, torch.randn(dim, ff, generator=g) * 0.3, torch.randn(ff, dim, generator=g) * 0.3) for _ in range(n)]
    return x, router, experts


def reference(x, router, experts, top_k):
    import torch.nn.functional as F
    probs = (x @ router).softmax(-1)
    w, idx = probs.topk(top_k, dim=-1)
    w = w / w.sum(-1, keepdim=True)
    out = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for j in range(top_k):
            g, u, d = experts[int(idx[t, j])]
            out[t] += w[t, j] * ((F.silu(x[t] @ g) * (x[t] @ u)) @ d)
    return out


@pytest.mark.parametrize("hot", [(), (0,), (1, 4, 6), tuple(range(8)), (7,)])
def test_the_tiered_layer_gives_the_all_resident_numbers_whatever_is_hot(hot):
    x, router, experts = moe_inputs()
    got = ep.tiered_moe(x, router, experts, 2, hot)
    assert torch.allclose(got, reference(x, router, experts, 2), atol=1e-5)


def test_the_tiered_layer_equals_the_split_over_chips_layer():
    x, router, experts = moe_inputs(seed=3)
    placement = ep.place_experts(8, 2, 1, 100)
    assert torch.allclose(ep.tiered_moe(x, router, experts, 3, (0, 2, 5)), ep.sharded_moe(x, router, experts, 3, placement), atol=1e-5)


def test_hot_experts_run_on_the_chips_and_the_rest_on_the_host_and_each_picked_expert_runs_once():
    x, router, experts = moe_inputs()
    ran = []
    ep.tiered_moe(x, router, experts, 2, (1, 4), on_expert=lambda tier, e: ran.append((tier, e)))
    assert len(ran) == len({e for _, e in ran}), "an expert ran twice"
    assert all((tier == "chip") == (e in (1, 4)) for tier, e in ran)
    _, idx = (x @ router).softmax(-1).topk(2, dim=-1)
    assert {e for _, e in ran} == {int(e) for e in idx.flatten()}, "an expert that no token picked ran, or one that was picked did not"


def test_with_every_expert_hot_nothing_runs_on_the_host_and_with_none_hot_nothing_runs_on_the_chips():
    x, router, experts = moe_inputs()
    tiers = []
    ep.tiered_moe(x, router, experts, 2, tuple(range(8)), on_expert=lambda t, e: tiers.append(t))
    assert set(tiers) == {"chip"}
    tiers.clear()
    ep.tiered_moe(x, router, experts, 2, (), on_expert=lambda t, e: tiers.append(t))
    assert set(tiers) == {"host"}


def test_the_hit_share_of_a_hot_set_on_real_routing_is_the_share_of_picks_the_chips_run():
    x, router, experts = moe_inputs(tokens=64)
    hot = (0, 3, 5)
    picks = {"chip": 0, "host": 0}
    ep.tiered_moe(x, router, experts, 2, hot, on_expert=lambda t, e: None)
    _, idx = (x @ router).softmax(-1).topk(2, dim=-1)
    counts = [[int((idx == e).sum()) for e in range(8)]]
    share = ep.hit_share(ep.HotSet(8, (hot,)), counts)
    assert share == pytest.approx(sum(int((idx == e).sum()) for e in hot) / idx.numel())


@pytest.mark.parametrize("hot", [(8,), (-1,), (True,), (1.5,), "12", (1, 1)])
def test_a_hot_set_that_names_no_expert_of_the_layer_is_refused(hot):
    x, router, experts = moe_inputs()
    with pytest.raises(ep.PlacementError):
        ep.tiered_moe(x, router, experts, 2, hot)


def test_a_router_and_experts_that_disagree_are_refused():
    x, router, experts = moe_inputs()
    with pytest.raises(ep.PlacementError, match="experts"):
        ep.tiered_moe(x, router, experts[:-1], 2, (0,))
    with pytest.raises(ep.PlacementError, match="top_k"):
        ep.tiered_moe(x, router, experts, 9, (0,))


# ---- review of PR 898 ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("make", [lambda: iter([1, 4]), lambda: (e for e in (1, 4)), lambda: {1, 4}, lambda: [1, 4], lambda: (1, 4), lambda: range(1, 5, 3)])
def test_the_hot_experts_may_be_any_iterable_and_are_read_once(make):
    x, router, experts = moe_inputs()
    ran = []
    got = ep.tiered_moe(x, router, experts, 2, make(), on_expert=lambda tier, e: ran.append((tier, e)))
    assert torch.allclose(got, reference(x, router, experts, 2), atol=1e-5)
    assert all((tier == "chip") == (e in (1, 4)) for tier, e in ran), "an iterator was used up before it named the hot experts"
    assert any(tier == "chip" for tier, _ in ran)


@pytest.mark.parametrize("hot", [5, 1.5, None, object()])
def test_a_hot_value_that_is_not_an_iterable_is_a_placement_error(hot):
    x, router, experts = moe_inputs()
    with pytest.raises(ep.PlacementError, match="must be an iterable"):
        ep.tiered_moe(x, router, experts, 2, hot)


def test_an_iterator_that_fails_while_it_is_read_is_a_placement_error():
    def broken():
        yield 1
        raise RuntimeError("boom")
    x, router, experts = moe_inputs()
    with pytest.raises(ep.PlacementError, match="could not be read: RuntimeError"):
        ep.tiered_moe(x, router, experts, 2, broken())


# ---- review of PR 898, round 2: the size limits come before the work they bound ---------------------------------------------------

@pytest.fixture
def no_selection(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("choose_hot ran on an input that is over a limit")
    monkeypatch.setattr(ep, "choose_hot", boom)


def test_a_layer_with_more_experts_than_the_limit_is_refused_before_any_selection(no_selection):
    with pytest.raises(ep.PlacementError, match=r"at most 65536 experts"):
        ep.HotSet.from_counts([[0] * (ep.MAX_EXPERTS + 1)], 1)


def test_more_layers_than_the_limit_are_refused_before_any_selection(no_selection):
    with pytest.raises(ep.PlacementError, match=r"at most 1024 layers"):
        ep.HotSet.from_counts([[1, 2]] * (ep.MAX_LAYERS + 1), 1)


def test_hit_share_refuses_oversized_counts_too(no_selection):
    with pytest.raises(ep.PlacementError, match="at most"):
        ep.hit_share(ep.HotSet(2, ((0,),)), [[0] * (ep.MAX_EXPERTS + 1)])
    with pytest.raises(ep.PlacementError, match="at most"):
        ep.hit_share(ep.HotSet(2, ((0,),)), [[1, 2]] * (ep.MAX_LAYERS + 1))


def test_the_length_is_checked_before_the_elements_are_scanned():
    # 70,000 strings: refused for their number, without a pass over them that would name the first wrong element.
    with pytest.raises(ep.PlacementError, match="at most"):
        ep.HotSet.from_counts([["x"] * 70000], 1)


def test_choose_hot_refuses_a_load_longer_than_the_limit():
    with pytest.raises(ep.PlacementError, match="at most"):
        ep.choose_hot([1] * (ep.MAX_EXPERTS + 1), 1)


def test_the_limits_themselves_are_allowed():
    assert len(ep.choose_hot([1] * ep.MAX_EXPERTS, 2)) == 2
    h = ep.HotSet.from_counts([[3, 1]] * ep.MAX_LAYERS, 1)
    assert len(h.layers) == ep.MAX_LAYERS and h.layers[0] == (0,)


def test_a_layer_of_exactly_the_most_experts_is_counted():
    h = ep.HotSet.from_counts([[1] * (ep.MAX_EXPERTS - 1) + [9]], 1)
    assert h.layers == ((ep.MAX_EXPERTS - 1,),) and h.n_experts == ep.MAX_EXPERTS
    assert ep.hit_share(h, [[1] * (ep.MAX_EXPERTS - 1) + [9]]) == pytest.approx(9 / (ep.MAX_EXPERTS + 8))


def test_a_layer_longer_than_the_expert_count_is_refused_before_its_ids_are_scanned(monkeypatch):
    # Review of PR 898, round 4: a layer cannot name more distinct experts than the model has, so a longer list is refused for its length.
    # 70,000 copies of one valid id used to be scanned element by element, then scanned again for duplicates.
    seen = []
    real = ep._whole
    monkeypatch.setattr(ep, "_whole", lambda v: seen.append(v) or real(v))
    with pytest.raises(ep.PlacementError, match="more experts than the model has"):
        ep.HotSet(4, ([1] * 70000,))
    assert len(seen) < 100          # n_experts and a few more, not one call per element


@pytest.mark.parametrize("bad", ["a b", "a\u0085b", "a​b", "a\x1bb"])
def test_a_source_with_a_line_separator_or_an_unprintable_character_is_refused(bad):
    # Review of PR 898, round 5: only code points below 32 and 127 were refused, so Unicode line separators and invisible characters passed.
    with pytest.raises(ep.PlacementError, match="source"):
        ep.HotSet(2, ((0,),), bad)


def test_a_source_in_another_script_is_kept():
    assert ep.HotSet(2, ((0,),), "texte-français-日本語").source == "texte-français-日本語"
