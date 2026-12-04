# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The judging code of scripts/unlimited_svg/check_encoder.py, on constructed results. No weights, no capture."""
import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pkgsrc" / "runtime"))
SPEC = importlib.util.spec_from_file_location("check_encoder_under_test", ROOT / "scripts" / "unlimited_svg" / "check_encoder.py")
C = importlib.util.module_from_spec(SPEC)
sys.modules["check_encoder_under_test"] = C
SPEC.loader.exec_module(C)


def good():
    return {"image_sha_match": True,
            "projector": {"cos": 0.99999, "rel": 0.004, "maxabs": 0.1, "norm_ratio": 1.0, "bit_equal": False, "shape": [1, 1024, 1280]},
            "embeds": {"cos": 0.99999, "rel": 0.004, "maxabs": 0.1, "norm_ratio": 1.0, "bit_equal": False, "shape": [1060, 1280]},
            "structure": {"fixed_rows_equal": True, "fixed_rows": 35}}


def test_a_good_result_passes():
    assert C.compute_verdict(good()) == []


def test_every_way_to_fail_is_named():
    cases = []
    r = good(); r["image_sha_match"] = False; cases.append((r, "not the one the capture"))
    r = good(); del r["image_sha_match"]; cases.append((r, "not the one the capture"))          # not checked is not a pass
    r = good(); r["image_sha_match"] = 1; cases.append((r, "not the one the capture"))
    r = good(); r["projector"]["cos"] = C.PROJECTOR_COS_MIN - 1e-6; cases.append((r, "projector cosine"))
    r = good(); r["embeds"]["cos"] = C.EMBEDS_COS_MIN - 1e-6; cases.append((r, "embeds cosine"))
    r = good(); del r["projector"]; cases.append((r, "projector was not compared"))
    r = good(); del r["embeds"]; cases.append((r, "embeds was not compared"))
    r = good(); r["embeds"]["shape"] = [1059, 1280]; cases.append((r, "embeds shape"))
    r = good(); r["projector"]["shape"] = [1024, 1280]; cases.append((r, "projector shape"))
    r = good(); r["structure"]["fixed_rows_equal"] = False; cases.append((r, "do not equal the reference"))
    r = good(); del r["structure"]; cases.append((r, "do not equal the reference"))
    for r, text in cases:
        why = C.compute_verdict(r)
        assert any(text in w for w in why), (text, why)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), None, "0.9999", True])
@pytest.mark.parametrize("key", ["cos", "rel", "maxabs", "norm_ratio"])
def test_a_non_finite_or_non_numeric_metric_fails_even_when_cosine_looks_fine(bad, key):
    r = good()
    r["projector"][key] = bad
    assert any("non-finite" in w for w in C.compute_verdict(r))      # NaN < floor is false, so a bare threshold test would pass it


def test_the_cosine_floor_is_inclusive():
    r = good(); r["projector"]["cos"] = C.PROJECTOR_COS_MIN; r["embeds"]["cos"] = C.EMBEDS_COS_MIN
    assert C.compute_verdict(r) == []


def test_cmp_reports_bit_equality_and_a_wrong_row():
    a = torch.randn(4, 8).bfloat16()
    assert C.cmp(a, a.clone())["bit_equal"] is True and C.cmp(a, a.clone())["cos"] == pytest.approx(1.0)
    b = a.clone(); b[2, 3] += 1
    m = C.cmp(a, b)
    assert m["bit_equal"] is False and m["maxabs"] == pytest.approx(1.0, abs=0.1) and m["cos"] < 1.0


def test_structure_checks_the_rows_that_come_from_tables():
    ref = torch.randn(1060, 8).bfloat16()
    assert C.structure(ref.clone(), ref)["fixed_rows_equal"] is True
    for row in (0, 1 + 33 * 5 + 32, 1057, 1058, 1059):               # BOS, a newline row, the separator, the two text rows
        bad = ref.clone(); bad[row] += 1
        assert C.structure(bad, ref)["fixed_rows_equal"] is False, row
    other = ref.clone(); other[1] += 1                                # a projector row is compared by cosine, not here
    assert C.structure(other, ref)["fixed_rows_equal"] is True
    assert C.structure(ref[:1059], ref)["fixed_rows_equal"] is False


# the projector cosines measured against the four captures on 2026-12-03 (bf16 on the CPU, 8 threads); the bf16 noise floor measured against the module's own fp32 run
MEASURED = {"shapes": 0.99968, "chart": 0.99938, "icon": 0.99896, "flow": 0.99835}
OWN_BF16_VS_FP32 = 0.9974


@pytest.mark.parametrize("name,cos", sorted(MEASURED.items()))
def test_the_measured_results_of_the_four_captures_pass(name, cos):
    r = good()
    r["projector"]["cos"] = r["embeds"]["cos"] = cos
    assert C.compute_verdict(r) == [], name


def test_the_floor_sits_below_the_bf16_noise_and_above_a_wrong_layer():
    """If the floor were above the module's own bf16 noise, a correct encoder would fail on some images (the first floor, 0.999, did)."""
    assert C.PROJECTOR_COS_MIN < OWN_BF16_VS_FP32
    assert C.PROJECTOR_COS_MIN < min(MEASURED.values())
    assert C.PROJECTOR_COS_MIN > 0.97 and C.EMBEDS_COS_MIN > 0.97 and C.EMBEDS_COS_MIN < min(MEASURED.values())                       # the mildest wrong-layer mutation measured (GELU for quick-GELU) gave 0.969


# Magnitude (Copilot, PR 913, round 3). The measured relative errors and norm ratios of the four captures (projector; the merged embeddings match to the fourth decimal).
MEASURED_MAGNITUDE = {"shapes": (0.0254, 1.0007), "chart": (0.0353, 0.9989), "icon": (0.0455, 0.9999), "flow": (0.0574, 0.9999)}


@pytest.mark.parametrize("name,vals", sorted(MEASURED_MAGNITUDE.items()))
def test_the_measured_relative_errors_and_norm_ratios_pass(name, vals):
    r = good()
    for k in ("projector", "embeds"):
        r[k]["rel"], r[k]["norm_ratio"] = vals
    assert C.compute_verdict(r) == [], name


def _result_for(mine_projector, ref_projector, mine_embeds, ref_embeds):
    return {"image_sha_match": True, "projector": C.cmp(mine_projector, ref_projector), "embeds": C.cmp(mine_embeds, ref_embeds),
            "structure": {"fixed_rows_equal": True, "fixed_rows": 35}}


def _tensors(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, 1024, 1280, generator=g), torch.randn(1060, 1280, generator=g)


@pytest.mark.parametrize("gain", [2.0, 0.5, 1.1, 0.9, 1.03, 0.97])
def test_a_projector_output_scaled_by_a_constant_fails_although_its_cosine_is_one(gain):
    """The cosine cannot see a positive scale factor. The relative-error and norm-ratio bounds do."""
    proj, emb = _tensors()
    res = _result_for(proj * gain, proj, emb, emb)                    # only the projector rows scaled
    assert res["projector"]["cos"] == pytest.approx(1.0, abs=1e-9)
    assert not any("cosine" in w for w in C.compute_verdict(res))      # the old judging alone would have passed it
    assert C.compute_verdict(res), gain
    both = _result_for(proj * gain, proj, emb * gain, emb)
    assert C.compute_verdict(both)


def test_doubling_the_projector_rows_inside_the_merged_embeddings_fails():
    """The case in the review: the 1,024 image rows doubled in an otherwise equal merged tensor."""
    proj, emb = _tensors(1)
    mine = emb.clone()
    mine[1:1025] *= 2.0
    res = _result_for(proj * 2.0, proj, mine, emb)
    assert res["embeds"]["cos"] > 0.99 and any("embeds" in w and ("relative error" in w or "norm ratio" in w) for w in C.compute_verdict(res))


@pytest.mark.parametrize("gain", [1.0, 1.01, 0.99, 1.019, 0.981])
def test_a_small_gain_inside_the_band_with_noise_like_the_measured_passes(gain):
    proj, emb = _tensors(2)
    g = torch.Generator().manual_seed(9)
    noisy = proj * gain + 0.03 * torch.randn(proj.shape, generator=g) * proj.std()          # about 3 percent relative noise, like the measured results
    res = _result_for(noisy, proj, emb, emb)
    assert C.compute_verdict(res) == [], (gain, res["projector"])


def test_a_missing_norm_ratio_is_not_a_pass():
    r = good()
    del r["projector"]["norm_ratio"]
    assert any("missing" in w or "non-finite" in w for w in C.compute_verdict(r))


def test_the_magnitude_bounds_sit_between_the_measured_results_and_a_wrong_gain():
    worst_rel = max(v[0] for v in MEASURED_MAGNITUDE.values())
    worst_departure = max(abs(v[1] - 1.0) for v in MEASURED_MAGNITUDE.values())
    assert worst_rel < C.REL_MAX < 0.5                                   # a gain of 0.5 has a relative error of 0.5
    assert worst_departure < C.NORM_RATIO_BAND < 0.05
    assert C.REL_MAX > 0.072                                             # the module's own bf16 against float32 difference at 1,280 pixels


def test_the_relative_error_bound_catches_the_corner_the_cosine_and_the_norm_band_leave_open():
    """At the cosine floor with the norm ratio at the edge of its band the relative error is about 0.103, so the first bound adds a little beyond the other two."""
    r = good()
    r["projector"].update(cos=C.PROJECTOR_COS_MIN, norm_ratio=1.0 + C.NORM_RATIO_BAND - 1e-4, rel=0.1029)
    why = C.compute_verdict(r)
    assert len(why) == 1 and "relative error" in why[0], why


def test_cmp_reports_the_norm_ratio_and_the_relative_error_of_a_scaled_tensor():
    proj, _ = _tensors(3)
    m = C.cmp(proj * 2.0, proj)
    assert m["norm_ratio"] == pytest.approx(2.0, rel=1e-9) and m["rel"] == pytest.approx(1.0, rel=1e-9)
    m = C.cmp(proj * 0.5, proj)
    assert m["norm_ratio"] == pytest.approx(0.5, rel=1e-9) and m["rel"] == pytest.approx(0.5, rel=1e-9)
    assert C.cmp(proj, proj)["norm_ratio"] == 1.0
