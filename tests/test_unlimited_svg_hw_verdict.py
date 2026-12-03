# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The verdict logic of scripts/unlimited_svg/hw_test.py, judged on result dictionaries (no chip, no ttnn).

Each case is a way a saved chip result could pass a plain `value < threshold` test while being wrong: a NaN metric
(`NaN < x` is False), a decode-layer cosine that the partial-layer path never looked at, a layer or step that is missing.
"""
import copy
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent / "scripts" / "unlimited_svg"
sys.path.insert(0, str(HERE))
import hw_test  # noqa: E402

GOOD = {"cos": 0.9999, "rel": 0.01, "maxabs": 0.1}


def result(n_layers, steps=2, full=False):
    r = {"prefill": {i: dict(GOOD) for i in range(n_layers)},
         "decode": {s: {"layers": {i: dict(GOOD) for i in range(n_layers)}} for s in range(steps)}}
    if full:
        r["logits_prefill"] = {**GOOD, "top1": 7, "ref_top1": 7}
        for rec in r["decode"].values():
            rec.update(logits=dict(GOOD), match=True)
    return r


def why(r, n_layers, steps=2, full=False):
    return hw_test.compute_verdict(r, n_layers, full, steps)


def test_a_clean_partial_result_passes():
    assert why(result(2), 2) == []


def test_clean_full_result_passes_and_survives_a_json_round_trip():
    import json
    r = json.loads(json.dumps(result(12, full=True)))          # keys become strings in a saved file
    assert why(r, 12, full=True) == []


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_prefill_metric_fails(bad):
    r = result(2)
    r["prefill"][1]["cos"] = bad
    assert any("non-finite" in w for w in why(r, 2))


def test_nan_in_any_metric_field_fails_not_only_cos():
    r = result(1)
    r["prefill"][0]["rel"] = float("nan")
    assert any("non-finite" in w for w in why(r, 1))


def test_non_finite_decode_layer_fails_in_a_partial_run():
    r = result(2)
    r["decode"][1]["layers"][0]["cos"] = float("nan")
    assert any("decode step 1 layer 0" in w for w in why(r, 2))


def test_low_decode_layer_cosine_fails_in_a_partial_run():
    r = result(2)
    r["decode"][0]["layers"][1]["cos"] = -1.0                  # prefill is fine; only decode is wrong
    assert any("decode step 0 layer 1" in w for w in why(r, 2))


def test_missing_layer_or_step_fails():
    r = result(2)
    del r["prefill"][1]
    assert any("prefill layer 1 was not compared" in w for w in why(r, 2))
    r = result(2)
    del r["decode"][1]
    assert any("decode step 1 was not run" in w for w in why(r, 2))
    r = result(2)
    del r["decode"][0]["layers"][1]
    assert any("decode step 0 layer 1 was not compared" in w for w in why(r, 2))


def test_full_run_checks_logits_and_top1():
    r = result(12, full=True)
    r["logits_prefill"]["cos"] = float("nan")
    assert any("prefill logits" in w for w in why(r, 12, full=True))
    r = result(12, full=True)
    r["decode"][1]["match"] = False
    assert any("matched 1 of 2" in w for w in why(r, 12, full=True))
    r = result(12, full=True)
    r["decode"][0]["logits"]["cos"] = float("nan")
    assert any("decode step 0 logits" in w for w in why(r, 12, full=True))
    r = result(12, full=True)
    r["logits_prefill"]["top1"] = 8
    assert any("top-1 differs" in w for w in why(r, 12, full=True))


def test_input_is_not_modified():
    r = result(2)
    before = copy.deepcopy(r)
    why(r, 2)
    assert r == before


def test_decode_layer_floor_is_looser_than_the_prefill_floor():
    r = result(2)
    r["decode"][0]["layers"][1]["cos"] = 0.992                 # a routing flip on one token: fine for decode, too low for a prefill layer
    assert why(r, 2) == []
    r["prefill"][1]["cos"] = 0.992
    assert any("prefill layer 1" in w for w in why(r, 2))
    r = result(2)
    r["decode"][0]["layers"][1]["cos"] = 0.98
    assert any("decode step 0 layer 1" in w for w in why(r, 2))
