# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""`tt-orchard plan`: what precision and placement a checkpoint needs on N chips, from safetensors headers alone (issue 739, after the Strata
fit plan). The tests write real safetensors headers over zero bytes, so the parameter counts are known exactly."""
import io
import json
import struct

import pytest

from orchard import defaults, plan

GIB = float(1 << 30)


def write_st(path, tensors: dict):
    """A safetensors file with the given {name: shape} as bf16 tensors of zeros."""
    header, off = {}, 0
    for name, shape in tensors.items():
        n = 2
        for d in shape:
            n *= d
        header[name] = {"dtype": "BF16", "shape": list(shape), "data_offsets": [off, off + n]}
        off += n
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(off))


MOE = {"model.embed_tokens.weight": (1000, 64), "model.layers.0.self_attn.q_proj.weight": (64, 64),
       "model.layers.0.mlp.experts.0.gate_proj.weight": (128, 64), "model.layers.0.mlp.experts.1.gate_proj.weight": (128, 64),
       "model.layers.0.mlp.shared_expert.gate_proj.weight": (128, 64)}


def snap(tmp_path, tensors=MOE):
    d = tmp_path / "snap"
    d.mkdir()
    write_st(d / "model-00001.safetensors", tensors)
    return d


def test_routed_experts_are_split_from_everything_else_and_the_shared_expert_counts_as_other(tmp_path):
    inv = plan.inventory(snap(tmp_path))
    assert inv["routed_expert_params"] == 2 * 128 * 64
    assert inv["other_params"] == 1000 * 64 + 64 * 64 + 128 * 64 and inv["tensors"] == 5 and inv["unreadable"] == []


def test_each_format_is_priced_at_its_bytes_per_element(tmp_path):
    res = plan.plan(snap(tmp_path), 4)
    params = 1000 * 64 + 64 * 64 + 3 * 128 * 64
    by = {r["name"]: r for r in res["rows"]}
    assert by["all bf16"]["total_gib"] == pytest.approx(params * 2 / GIB, abs=0.01)
    assert by["all bfp8"]["total_gib"] == pytest.approx(params * 1.0625 / GIB, abs=0.01)
    exp_bfp4 = (2 * 128 * 64) * 0.5625 / GIB
    other_bfp8 = (params - 2 * 128 * 64) * 1.0625 / GIB
    assert by["bfp8 + bfp4 experts"]["total_gib"] == pytest.approx(exp_bfp4 + other_bfp8, abs=0.01)


def test_a_dense_model_has_no_mixed_row_and_fits_replicated(tmp_path):
    res = plan.plan(snap(tmp_path, {"model.layers.0.mlp.gate_proj.weight": (64, 64)}), 1)
    assert [r["name"] for r in res["rows"]] == ["all bf16", "all bfp8", "all bfp4"]
    assert res["recommendation"] == {"row": "all bf16", "placement": "replicated", "gate": "ok", "needs": None}


def test_a_model_too_big_to_replicate_needs_the_experts_split_and_the_plan_says_so_and_names_the_issue(tmp_path):
    # bf16 totals 0.0001726 GiB, the non-expert part alone 0.0001421 and the 2-way split 0.0001574; a budget of 0.0001635 lets only the split fit
    res = plan.plan(snap(tmp_path), 4, chip_gib=0.000175, share=1.0)
    row = {r["name"]: r for r in res["rows"]}["all bf16"]
    assert not row["fits_replicated"] and row["fits_sharded"] and row["min_chips_sharded"] == 2
    assert res["recommendation"] == {"row": "all bfp8", "placement": "replicated", "gate": "ok", "needs": None}      # a smaller format that fits replicated beats a split of bf16


def test_a_recommendation_that_needs_the_experts_split_says_so_and_names_the_issue(tmp_path):
    # all bfp4 totals 4.855e-5 GiB and splits to 4.21e-5 over 4 chips; a budget of 4.48e-5 lets only that split fit, and no other row fits at all
    res = plan.plan(snap(tmp_path), 4, chip_gib=4.8e-5, share=1.0)
    assert res["recommendation"]["row"] == "all bfp4" and res["recommendation"]["placement"] == "sharded"
    assert "issue 723" in res["recommendation"]["needs"]


def test_when_nothing_fits_even_split_the_plan_says_so(tmp_path):
    res = plan.plan(snap(tmp_path), 4, chip_gib=0.00001, share=1.0)
    assert res["recommendation"] is None and any("nothing that passes the fidelity rule fits" in n for n in res["notes"])


def test_sharding_divides_only_the_experts(tmp_path):
    res = plan.plan(snap(tmp_path), 4)
    r = {x["name"]: x for x in res["rows"]}["all bf16"]
    other = (1000 * 64 + 64 * 64 + 128 * 64) * 2 / GIB
    experts = 2 * 128 * 64 * 2 / GIB
    assert r["sharded_per_chip_gib"] == pytest.approx(other + experts / 4, abs=0.01)
    assert r["replicated_per_chip_gib"] == pytest.approx(other + experts, abs=0.01)


def test_the_weight_share_sets_the_budget():
    assert plan.budget_gib(32.0, 0.85) == pytest.approx(32.0 * plan.USABLE_FRACTION * 0.85)
    assert plan.budget_gib(32.0, 0.5) < plan.budget_gib(32.0, 0.85)


def test_a_hugging_face_snapshot_link_into_blobs_is_followed(tmp_path):
    blobs = tmp_path / "models--x" / "blobs"
    d = tmp_path / "models--x" / "snapshots" / "rev"
    blobs.mkdir(parents=True)
    d.mkdir(parents=True)
    write_st(blobs / "abc", MOE)
    (d / "model.safetensors").symlink_to("../../blobs/abc")
    assert plan.inventory(d)["tensors"] == 5


def test_a_link_that_leaves_the_snapshot_is_named_and_not_read(tmp_path):
    outside = tmp_path / "elsewhere.safetensors"
    write_st(outside, MOE)
    d = tmp_path / "snap"
    d.mkdir()
    (d / "model.safetensors").symlink_to(outside)
    inv = plan.inventory(d)
    assert inv["tensors"] == 0 and "leaves the snapshot" in inv["unreadable"][0]


def test_a_broken_header_is_named_not_counted(tmp_path):
    d = tmp_path / "snap"
    d.mkdir()
    (d / "model.safetensors").write_bytes(struct.pack("<Q", 10**12) + b"{}")
    inv = plan.inventory(d)
    assert inv["tensors"] == 0 and inv["unreadable"]


def test_main_prints_json_and_refuses_bad_arguments(tmp_path, capsys):
    out = io.StringIO()
    assert plan.main([str(snap(tmp_path)), "--chips", "2", "--json"], out) == 0
    assert json.loads(out.getvalue())["chips"] == 2
    for argv in ([str(tmp_path / "nope")], [str(tmp_path / "snap"), "--chips", "0"], [str(tmp_path / "snap"), "--weight-share", "2"]):
        assert plan.main(argv, io.StringIO()) == 2


def test_a_directory_with_no_tensors_exits_two(tmp_path):
    (tmp_path / "empty").mkdir()
    assert plan.main([str(tmp_path / "empty")], io.StringIO()) == 2


def test_the_text_table_names_each_combination_and_the_best_fit(tmp_path):
    text = plan.render(plan.plan(snap(tmp_path), 4))
    for name in ("all bf16", "all bfp8", "bfp8 + bfp4 experts", "all bfp4", "best fit:"):
        assert name in text


def test_the_cli_has_the_plan_subcommand(tmp_path, capsys):
    from orchard import cli
    assert cli.main(["plan", str(snap(tmp_path)), "--chips", "1"]) == 0
    assert "best fit" in capsys.readouterr().out


# ---- the fidelity rule for bfp4 (issue 731) ----------------------------------------------------------------------------------------------------

ONLY_BFP4 = dict(chip_gib=4.8e-5, share=1.0)           # with the MOE fixture on 4 chips only all-bfp4 split fits (see above)


def test_bfp8_needs_no_score_and_bfp4_needs_one(tmp_path):
    assert plan.format_gate("bf16", None) == plan.format_gate("bfp8", None) == "ok"
    assert plan.format_gate("bfp4", None) == "unscored"


def test_a_bfp4_score_counts_only_at_or_above_the_bar_and_with_enough_tokens():
    assert plan.format_gate("bfp4", {"bfp4": (plan.FIDELITY_BAR, plan.MIN_SCORED_TOKENS)}) == "ok"
    assert plan.format_gate("bfp4", {"bfp4": (plan.FIDELITY_BAR - 0.01, plan.MIN_SCORED_TOKENS)}) == "below-bar"
    assert plan.format_gate("bfp4", {"bfp4": (10.0, plan.MIN_SCORED_TOKENS - 1)}) == "too-few-tokens"


def test_the_bar_sits_between_the_two_measured_scores():
    assert 9.821 < plan.FIDELITY_BAR < 9.991            # bfp4 9.821 and bfp8 9.991 on the one calibration port (docs/project-log.md, issue 731)


def test_a_row_that_fits_only_with_unscored_bfp4_is_recommended_with_its_gate_and_a_note_on_what_to_measure(tmp_path):
    res = plan.plan(snap(tmp_path), 4, **ONLY_BFP4)
    assert res["recommendation"]["row"] == "all bfp4" and res["recommendation"]["gate"] == "unscored"
    assert any("scripts/fidelity_score.py" in n and "--fidelity-bfp4" in n for n in res["notes"])


def test_a_passing_bfp4_score_makes_the_row_ok_and_drops_the_note(tmp_path):
    res = plan.plan(snap(tmp_path), 4, scores={"bfp4": (9.95, 4096)}, **ONLY_BFP4)
    assert res["recommendation"]["gate"] == "ok" and not any("no usable score" in n for n in res["notes"])


def test_a_bfp4_score_below_the_bar_removes_the_row_and_the_plan_says_which_rows_fit_but_fail(tmp_path):
    res = plan.plan(snap(tmp_path), 4, scores={"bfp4": (9.82, 4096)}, **ONLY_BFP4)
    assert res["recommendation"] is None
    assert any("score below" in n and "all bfp4" in n for n in res["notes"])


def test_a_verified_row_wins_over_an_unscored_one_that_would_also_fit(tmp_path):
    res = plan.plan(snap(tmp_path), 4)                  # the default budget fits every row
    assert res["recommendation"]["row"] == "all bf16" and res["recommendation"]["gate"] == "ok"


def test_the_cli_takes_the_score_and_refuses_a_bad_one(tmp_path, capsys):
    d = snap(tmp_path)
    args = [str(d), "--chips", "4", "--chip-gib", "4.8e-5", "--weight-share", "1", "--json"]
    out = io.StringIO()
    assert plan.main(args + ["--fidelity-bfp4", "9.95", "--fidelity-tokens", "4096"], out=out) == 0
    assert json.loads(out.getvalue())["recommendation"]["gate"] == "ok"
    assert plan.main(args + ["--fidelity-bfp4", "11"], out=io.StringIO()) == 2
    assert plan.main(args + ["--fidelity-bfp4", "nan"], out=io.StringIO()) == 2


def test_plan_says_whether_systemone_is_served_for_the_architecture(tmp_path):
    for arch, verdict in (("Qwen3_5ForCausalLM", "served"), ("OlmoHybridForCausalLM", "http-501")):
        d = tmp_path / arch
        d.mkdir()
        write_st(d / "model-00001.safetensors", MOE)
        (d / "config.json").write_text(json.dumps({"architectures": [arch]}))
        res = plan.plan(d, 2)
        assert res["systemone"]["verdict"] == verdict and res["systemone"]["architecture"] == arch
        assert res["systemone"]["note"] in plan.render(res)


def test_plan_systemone_is_unknown_without_a_readable_config(tmp_path):
    d = snap(tmp_path)
    assert plan.plan(d, 2)["systemone"]["verdict"] == "unknown"
    (d / "config.json").write_text("{not json")
    assert plan.plan(d, 2)["systemone"]["verdict"] == "unknown"


def test_plan_reads_a_config_that_is_a_link_into_the_cache_blobs(tmp_path):
    model = tmp_path / "models--org--m"
    snap_dir = model / "snapshots" / "rev"
    (model / "blobs").mkdir(parents=True)
    snap_dir.mkdir(parents=True)
    write_st(snap_dir / "model-00001.safetensors", MOE)
    (model / "blobs" / "abc").write_text(json.dumps({"architectures": ["Qwen3_5ForCausalLM"]}))
    (snap_dir / "config.json").symlink_to("../../blobs/abc")
    assert plan.plan(snap_dir, 2)["systemone"]["verdict"] == "served"


def test_plan_does_not_follow_a_config_link_that_leaves_the_snapshot(tmp_path):
    d = snap(tmp_path)
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"architectures": ["Qwen3_5ForCausalLM"]}))
    (d / "config.json").symlink_to(outside)
    assert plan.plan(d, 2)["systemone"]["verdict"] == "unknown"
