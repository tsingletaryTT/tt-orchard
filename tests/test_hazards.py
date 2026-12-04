# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""orchard/hazards.py: model dimensions that break known kernels, predicted from the config alone (issue 183)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from orchard import hazards as hz
from orchard import model_config as mc

FIX = Path(__file__).parent / "fixtures" / "model-configs"

# a tiny dense model whose every dimension is a whole number of tiles and trips nothing
CLEAN = {"hidden_size": 128, "intermediate_size": 256, "num_hidden_layers": 2, "num_attention_heads": 4,
         "num_key_value_heads": 2, "head_dim": 32, "vocab_size": 32000}


def cfg(**over):
    return dict(CLEAN, **over)


def names(scan):
    return {h.name for h in scan.hazards}


def test_a_clean_config_has_no_hazards_and_reports_its_tile_counts():
    s = hz.scan_model_hazards(CLEAN, CLEAN, dies=2)
    assert s.hazards == ()
    t = s.facts["tiles"]
    assert t["hidden_size"] == {"value": 128, "tiles": 4.0, "whole": True}
    assert t["intermediate_size"]["tiles"] == 8.0 and t["head_dim"]["tiles"] == 1.0


# ---- routed experts ---------------------------------------------------------------------------------

def test_257_experts_hit_the_256_mask_hazard_and_513_hit_both():
    moe = dict(num_experts_per_tok=2, moe_intermediate_size=32)
    assert names(hz.scan_model_hazards(cfg(num_experts=256, **moe), CLEAN)) == set()
    s = hz.scan_model_hazards(cfg(num_experts=257, **moe), CLEAN)
    assert names(s) == {"routed_experts_above_256"}
    s = hz.scan_model_hazards(cfg(num_experts=513, **moe), CLEAN)
    assert names(s) == {"routed_experts_above_256", "routed_experts_above_512"}


def test_512_experts_hit_only_the_256_hazard():
    s = hz.scan_model_hazards(cfg(num_experts=512, num_experts_per_tok=2, moe_intermediate_size=32), CLEAN)
    assert names(s) == {"routed_experts_above_256"}


def test_the_expert_hazard_suggests_a_router_check_at_a_high_index():
    s = hz.scan_model_hazards(cfg(num_experts=512, num_experts_per_tok=2, moe_intermediate_size=32), CLEAN)
    (h,) = s.hazards
    assert "expert index 511" in h.stage2_check
    assert h.limit == 256 and h.value == 512
    assert h.source and "issue 183" in h.source


def test_a_hazard_the_nearest_bundle_also_has_is_marked_covered():
    moe = cfg(num_experts=512, num_experts_per_tok=2, moe_intermediate_size=32)
    s = hz.scan_model_hazards(moe, moe)
    (h,) = s.hazards
    assert h.also_on_nearest is True
    assert hz.scan_model_hazards(moe, CLEAN).hazards[0].also_on_nearest is False


# ---- vocabulary per die -----------------------------------------------------------------------------

def test_vocabulary_per_die_above_65536_depends_on_the_die_count():
    big = cfg(vocab_size=131072)
    assert names(hz.scan_model_hazards(big, CLEAN, dies=1)) == {"vocab_per_die_above_65536"}
    assert names(hz.scan_model_hazards(big, CLEAN, dies=2)) == set()            # 65,536 per die equals the limit and is allowed
    assert names(hz.scan_model_hazards(cfg(vocab_size=131104), CLEAN, dies=2)) == {"vocab_per_die_above_65536"}
    assert names(hz.scan_model_hazards(cfg(vocab_size=131104), CLEAN, dies=4)) == set()


def test_vocabulary_per_die_rounds_up_when_it_does_not_divide():
    s = hz.scan_model_hazards(cfg(vocab_size=131073), CLEAN, dies=2)             # 65,536.5 per die: one die holds 65,537
    assert "vocab_per_die_above_65536" in names(s)
    assert s.facts["vocab_per_die"] == 65537


def test_vocabulary_not_a_whole_number_of_tiles_is_a_hazard():
    assert names(hz.scan_model_hazards(cfg(vocab_size=32001), CLEAN)) == {"vocab_not_whole_tiles"}
    assert names(hz.scan_model_hazards(cfg(vocab_size=32000), CLEAN)) == set()


def test_dies_must_be_a_positive_whole_number():
    for bad in (0, -1, 1.5, True, "2", None):
        with pytest.raises(hz.HazardInputError, match="dies"):
            hz.scan_model_hazards(CLEAN, CLEAN, dies=bad)


# ---- tile counts ------------------------------------------------------------------------------------

@pytest.mark.parametrize("key,value", [("hidden_size", 130), ("intermediate_size", 250), ("head_dim", 40)])
def test_a_dimension_that_is_not_a_whole_number_of_tiles_is_a_hazard(key, value):
    s = hz.scan_model_hazards(cfg(**{key: value}), CLEAN)
    assert f"{key}_not_whole_tiles" in names(s)
    assert s.facts["tiles"][key]["whole"] is False
    h = next(h for h in s.hazards if h.name == f"{key}_not_whole_tiles")
    assert h.stage2_check and h.value == value


def test_expert_and_shared_widths_are_also_checked_for_tiles():
    moe = cfg(num_experts=8, num_experts_per_tok=2, moe_intermediate_size=100, shared_expert_intermediate_size=96)
    s = hz.scan_model_hazards(moe, CLEAN)
    assert "moe_intermediate_size_not_whole_tiles" in names(s)
    assert "shared_intermediate_size_not_whole_tiles" not in names(s)       # 96 = 3 tiles


def test_a_hidden_size_of_three_tiles_is_a_known_rejected_count():
    s = hz.scan_model_hazards(cfg(hidden_size=96), CLEAN)
    assert names(s) == {"hidden_size_tile_count_rejected"}
    h = s.hazards[0]
    assert h.value == 3 and "boundary kernel" in h.why


def test_a_required_tile_multiple_can_be_supplied_and_is_checked():
    s = hz.scan_model_hazards(CLEAN, CLEAN, tile_multiples={"hidden_size": 8})   # hidden is 4 tiles
    assert names(s) == {"hidden_size_tiles_not_multiple_of_8"}
    assert names(hz.scan_model_hazards(CLEAN, CLEAN, tile_multiples={"hidden_size": 2})) == set()
    with pytest.raises(hz.HazardInputError, match="tile_multiples"):
        hz.scan_model_hazards(CLEAN, CLEAN, tile_multiples={"hidden_size": 0})
    with pytest.raises(hz.HazardInputError, match="tile_multiples"):
        hz.scan_model_hazards(CLEAN, CLEAN, tile_multiples={"banana": 2})


# ---- router top-k and kv heads -----------------------------------------------------------------------

def test_top_k_above_the_nearest_bundles_is_a_hazard():
    nearest = cfg(num_experts=64, num_experts_per_tok=4, moe_intermediate_size=64)
    ok = cfg(num_experts=64, num_experts_per_tok=4, moe_intermediate_size=64)
    bad = cfg(num_experts=64, num_experts_per_tok=8, moe_intermediate_size=64)
    assert names(hz.scan_model_hazards(ok, nearest)) == set()
    s = hz.scan_model_hazards(bad, nearest)
    assert names(s) == {"router_top_k_above_nearest"}
    assert s.hazards[0].limit == 4 and s.hazards[0].value == 8


def test_top_k_above_a_supplied_limit_is_a_hazard_and_there_is_no_built_in_limit():
    moe = cfg(num_experts=64, num_experts_per_tok=10, moe_intermediate_size=64)
    assert names(hz.scan_model_hazards(moe, moe)) == set()                          # no limit known: nothing invented
    s = hz.scan_model_hazards(moe, moe, limits={"router_top_k_max": 8})
    assert names(s) == {"router_top_k_above_limit"}
    assert s.hazards[0].limit == 8
    assert "supplied by the caller" in s.hazards[0].source


def test_top_k_exactly_at_a_supplied_limit_is_not_a_hazard():
    moe = cfg(num_experts=64, num_experts_per_tok=8, moe_intermediate_size=64)
    assert names(hz.scan_model_hazards(moe, moe, limits={"router_top_k_max": 8})) == set()


def test_kv_heads_above_the_nearest_or_a_supplied_limit():
    near = cfg(num_key_value_heads=2)
    assert names(hz.scan_model_hazards(cfg(num_key_value_heads=8), near)) == {"kv_heads_above_nearest"}
    assert names(hz.scan_model_hazards(cfg(num_key_value_heads=8), cfg(num_key_value_heads=8),
                                       limits={"kv_heads_max": 4})) == {"kv_heads_above_limit"}


def test_sliding_window_layers_above_a_supplied_limit():
    sw = cfg(num_hidden_layers=4, layer_types=["sliding_attention"] * 3 + ["full_attention"])
    assert names(hz.scan_model_hazards(sw, sw)) == set()
    assert names(hz.scan_model_hazards(sw, sw, limits={"sliding_window_layers_max": 2})) == {"sliding_window_layers_above_limit"}


def test_the_sliding_window_limit_counts_layers_over_the_whole_model_and_says_so():
    # two runs of three sliding layers: no run exceeds 3, the model has 6; the limit is defined over the whole model
    sw = cfg(num_hidden_layers=8, layer_types=["sliding_attention"] * 3 + ["full_attention"] + ["sliding_attention"] * 3 + ["full_attention"])
    assert names(hz.scan_model_hazards(sw, sw, limits={"sliding_window_layers_max": 6})) == set()
    s = hz.scan_model_hazards(sw, sw, limits={"sliding_window_layers_max": 5})
    assert names(s) == {"sliding_window_layers_above_limit"} and s.hazards[0].value == 6
    entry = hz.HAZARD_TABLE[[e.name for e in hz.HAZARD_TABLE].index("sliding_window_layers_above_limit")]
    assert "whole model" in entry.why and "per group" not in entry.why


def test_a_mistral_window_is_seen_by_the_scan_through_the_normalised_layers():
    mistral = cfg(model_type="mistral", sliding_window=4096)
    assert names(hz.scan_model_hazards(mistral, mistral, limits={"sliding_window_layers_max": 1})) == {"sliding_window_layers_above_limit"}


def test_an_unknown_limit_name_or_a_bad_limit_is_refused():
    for bad in ({"banana": 1}, {"kv_heads_max": 0}, {"kv_heads_max": True}, {"kv_heads_max": float("nan")}, "x"):
        with pytest.raises(hz.HazardInputError, match="limits"):
            hz.scan_model_hazards(CLEAN, CLEAN, limits=bad)


# ---- mixer types ------------------------------------------------------------------------------------

def test_linear_attention_the_nearest_bundle_lacks_is_a_hazard():
    lin = cfg(num_hidden_layers=2, layer_types=["linear_attention", "full_attention"], linear_num_key_heads=2,
              linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=32)
    assert names(hz.scan_model_hazards(lin, CLEAN)) == {"mixer_linear_attention_not_in_nearest"}
    assert names(hz.scan_model_hazards(lin, lin)) == set()


def test_mla_sparse_attention_and_hyper_connections_are_detected_from_config_keys():
    mla = cfg(kv_lora_rank=64, q_lora_rank=64, qk_nope_head_dim=32, qk_rope_head_dim=32, v_head_dim=32)
    assert names(hz.scan_model_hazards(mla, CLEAN)) == {"mixer_multi_latent_attention_not_in_nearest", "mla_flash_decode_needs_core_grid"}
    sparse = cfg(index_topk=2048, index_n_heads=8, index_head_dim=128)
    assert names(hz.scan_model_hazards(sparse, CLEAN)) == {"mixer_sparse_attention_not_in_nearest"}
    hyper = cfg(hc_mult=4)
    assert names(hz.scan_model_hazards(hyper, CLEAN)) == {"mixer_hyper_connections_not_in_nearest"}


def test_a_null_mixer_key_does_not_count_as_that_mixer():
    """A nearest config with `kv_lora_rank: null` has no multi-latent attention and must not hide the hazard for a model that has it."""
    mla = cfg(kv_lora_rank=64, q_lora_rank=64, qk_nope_head_dim=32, qk_rope_head_dim=32, v_head_dim=32)
    null_nearest = cfg(kv_lora_rank=None, index_topk=None, hc_mult=None)
    assert names(hz.scan_model_hazards(mla, null_nearest)) == {"mixer_multi_latent_attention_not_in_nearest", "mla_flash_decode_needs_core_grid"}
    assert hz.scan_model_hazards(null_nearest, null_nearest).facts["mixers"] == ["attention"]


def test_each_mixer_hazard_names_its_detection_rule_and_a_check():
    mla = cfg(kv_lora_rank=64, q_lora_rank=64, qk_nope_head_dim=32, qk_rope_head_dim=32, v_head_dim=32)
    (h,) = [x for x in hz.scan_model_hazards(mla, CLEAN).hazards if x.name.startswith("mixer_")]
    assert "kv_lora_rank" in h.why and h.stage2_check


def test_multi_latent_attention_hits_the_flash_decode_core_grid_hazard_with_or_without_a_nearest_bundle():
    """The flash multi-latent decode op fails at batch 1 with one latent head unless a program config limits the grid (issue 213). The hit needs no nearest bundle and
    carries the latent width plus rope width and a check that tries the op with and without the config."""
    mla = cfg(kv_lora_rank=64, q_lora_rank=64, qk_nope_head_dim=32, qk_rope_head_dim=32, v_head_dim=32)
    for nearest in (None, CLEAN, mla):
        got = {h.name: h for h in hz.scan_model_hazards(mla, nearest).hazards}
        assert "mla_flash_decode_needs_core_grid" in got
    h = got["mla_flash_decode_needs_core_grid"]
    assert h.value == 96 and "SDPAProgramConfig" in h.stage2_check and "8 by 8" in h.stage2_check
    assert "mla_flash_decode_needs_core_grid" not in names(hz.scan_model_hazards(CLEAN, None))


def test_without_a_nearest_bundle_config_the_scan_says_so_and_skips_the_comparisons():
    lin = cfg(num_hidden_layers=2, layer_types=["linear_attention", "full_attention"], linear_num_key_heads=2,
              linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=32,
              num_experts=512, num_experts_per_tok=2, moe_intermediate_size=64)
    s = hz.scan_model_hazards(lin, None)
    assert names(s) == {"routed_experts_above_256"}                                    # absolute limits still apply
    assert any("nearest" in n for n in s.notes)
    assert s.facts["mixers"] == ["attention", "linear_attention"]


# ---- table, record, errors ----------------------------------------------------------------------------

def test_the_table_has_a_limit_a_reason_and_a_source_for_every_entry():
    assert hz.HAZARD_TABLE
    for e in hz.HAZARD_TABLE:
        assert e.name and e.why and e.source and e.stage2_check
        assert e.name == e.name.lower().replace(" ", "_")
    assert len({e.name for e in hz.HAZARD_TABLE}) == len(hz.HAZARD_TABLE)


def test_every_table_entry_can_be_hit_by_some_config():
    """The table and the scan must agree: an entry no scan can produce is a dead row."""
    hit: set[str] = set()
    moe = dict(num_experts=600, num_experts_per_tok=2, moe_intermediate_size=100, shared_expert_intermediate_size=100)
    probes = [
        (cfg(hidden_size=96), CLEAN, {}),
        # the dense Qwen4 rows: dense qwen4_exp against a MoE nearest, and widths and head counts that do not divide over 2 or 4 dies
        (cfg(model_type="qwen4_exp_text", intermediate_size=14400),
         cfg(num_experts=8, num_experts_per_tok=2, moe_intermediate_size=64), {"dies": 4}),
        (cfg(hidden_size=130, intermediate_size=14400, num_attention_heads=6, num_key_value_heads=3, hc_count=5, hc_lowrank=64,
             indexer_n_heads=6), CLEAN, {"dies": 1}),
        (cfg(hidden_size=130, intermediate_size=250, head_dim=40, vocab_size=131105, **moe), CLEAN, {"dies": 1}),
        (cfg(num_experts=64, num_experts_per_tok=8, moe_intermediate_size=64, num_key_value_heads=8),
         cfg(num_experts=64, num_experts_per_tok=4, moe_intermediate_size=64, num_key_value_heads=2), {}),
        (cfg(num_experts=64, num_experts_per_tok=8, moe_intermediate_size=64, num_hidden_layers=4,
             layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "linear_attention"],
             linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=32,
             kv_lora_rank=8, qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=8, index_topk=8, hc_mult=4, ngram_size=3), CLEAN,
         {"limits": {"router_top_k_max": 4, "kv_heads_max": 1, "sliding_window_layers_max": 1}, "tile_multiples": {"hidden_size": 8}}),
        (cfg(num_hidden_layers=2, layer_types=["mamba", "attention"], mamba_n_heads=4, mamba_d_head=32, mamba_d_state=16), CLEAN, {}),
        # a looped block: layers 0 up to 2 run twice for each token
        (cfg(num_hidden_layers=4, loop_config={"core_start": 0, "core_end": 2, "num_passes": 2}), CLEAN, {}),
    ]
    for model, nearest, kw in probes:
        hit |= {h.name for h in hz.scan_model_hazards(model, nearest, **kw).hazards}
    table = {e.name for e in hz.HAZARD_TABLE}
    assert table <= hit, sorted(table - hit)


def test_record_is_plain_json_and_lists_names_and_checks():
    s = hz.scan_model_hazards(cfg(num_experts=512, num_experts_per_tok=2, moe_intermediate_size=64), CLEAN)
    rec = s.as_record()
    json.dumps(rec, allow_nan=False)
    assert rec["hazards"][0]["name"] == "routed_experts_above_256"
    assert rec["hazards"][0]["stage2_check"]
    assert rec["dies"] == 2 and rec["label"] == "prediction from the config"


def test_bad_configs_are_refused_with_the_hazard_error():
    with pytest.raises(hz.HazardInputError):
        hz.scan_model_hazards({"hidden_size": 5}, CLEAN)
    with pytest.raises(hz.HazardInputError, match="nearest"):
        hz.scan_model_hazards(CLEAN, {"hidden_size": 5})
    with pytest.raises(hz.HazardInputError):
        hz.scan_model_hazards("nope", CLEAN)


def test_the_real_catalog_configs_scan_without_error_and_the_coder_hits_the_expert_hazard():
    coder = mc.read_model_config(FIX / "qwen3-coder-next.json")
    qwen = mc.read_model_config(FIX / "qwen3.8-27b.json")
    s = hz.scan_model_hazards(coder, qwen, dies=2)
    assert "routed_experts_above_256" in names(s)
    assert "mixer_linear_attention_not_in_nearest" not in names(s)      # the 27B bundle implements it
    assert hz.scan_model_hazards(qwen, qwen, dies=2).facts["vocab_per_die"] == 124160


def test_command_line_prints_the_record_and_refuses_a_bad_file(capsys, tmp_path):
    rc = hz.main([str(FIX / "qwen3-coder-next.json"), "--nearest", str(FIX / "qwen3.8-27b.json"), "--dies", "2"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["hazards"][0]["name"] == "routed_experts_above_256"
    assert hz.main([str(tmp_path / "missing.json")]) == 2
    assert "hazards:" in capsys.readouterr().out


def test_mamba_the_nearest_bundle_lacks_is_a_hazard():
    mamba = cfg(num_hidden_layers=2, layer_types=["mamba", "attention"], mamba_n_heads=4, mamba_d_head=32, mamba_d_state=16)
    assert names(hz.scan_model_hazards(mamba, CLEAN)) == {"mixer_mamba_not_in_nearest"}
    assert names(hz.scan_model_hazards(mamba, mamba)) == set()


def test_the_real_granite_hybrid_is_scanned_and_its_mixer_named():
    granite = mc.read_model_config(FIX / "granite-4.0-h-1b.json")
    s = hz.scan_model_hazards(granite, CLEAN)
    assert "mixer_mamba_not_in_nearest" in names(s) and s.facts["mixers"] == ["attention", "mamba"]


# ---- the Qwen4 architecture preview (Qwen/Qwen3.8-Flash-Next, model_type qwen4_exp) -------------------------------
# Its config spells the indexer, the gated residual and the n-gram embedding with keys the first version of the scan did not read
# (indexer_*, hc_count, ngram_size), so the scan reported only attention and linear_attention for a model with five mixers.

QWEN4 = FIX / "qwen3.8-flash-next.json"


@pytest.mark.parametrize("key, value, mixer", [
    ("indexer_n_heads", 4, "sparse_attention"),
    ("indexer_head_dim", 128, "sparse_attention"),
    ("indexer_budget", 2048, "sparse_attention"),
    ("hc_count", 4, "hyper_connections"),
    ("hc_lowrank", 320, "hyper_connections"),
    ("ngram_size", 3, "ngram_embedding"),
    ("ngram_vocab_size_base", 20_000_000, "ngram_embedding"),
])
def test_each_qwen4_config_key_alone_names_its_mixer(key, value, mixer):
    scan = hz.scan_model_hazards(cfg(**{key: value}), CLEAN)
    assert names(scan) == {f"mixer_{mixer}_not_in_nearest"}
    assert scan.facts["mixers"] == sorted({"attention", mixer})


def test_the_real_flash_next_config_has_five_mixers_and_the_hazards_follow_from_the_nearest_bundle():
    flash = mc.read_model_config(QWEN4)
    nearest = mc.read_model_config(FIX / "qwen3.5-35b-a3b.json")      # the Qwen3.5 can: linear attention, 256 experts, top-8
    s = hz.scan_model_hazards(flash, nearest, dies=4)
    assert s.facts["mixers"] == ["attention", "hyper_connections", "linear_attention", "ngram_embedding", "sparse_attention"]
    assert names(s) == {"routed_experts_above_256", "router_top_k_above_nearest", "mixer_sparse_attention_not_in_nearest",
                        "mixer_hyper_connections_not_in_nearest", "mixer_ngram_embedding_not_in_nearest"}
    assert s.facts["vocab_per_die"] == 62080 and s.facts["routed_experts"] == 512 and s.facts["router_top_k"] == 10
    # the Qwen3.5 can already has the gated delta net, so linear attention is not a hazard here
    assert "mixer_linear_attention_not_in_nearest" not in names(s)


def test_flash_next_on_one_board_hits_the_vocabulary_hazard_that_four_chips_avoid():
    flash = mc.read_model_config(QWEN4)
    four = hz.scan_model_hazards(flash, None, dies=4)
    two = hz.scan_model_hazards(flash, None, dies=2)
    assert "vocab_per_die_above_65536" not in names(four) and four.facts["vocab_per_die"] == 62080
    assert "vocab_per_die_above_65536" in names(two) and two.facts["vocab_per_die"] == 124160


def test_the_ngram_hazard_names_its_rule_and_a_check_on_the_lookup():
    s = hz.scan_model_hazards(cfg(ngram_size=3), CLEAN)
    (h,) = s.hazards
    assert "ngram_size" in h.why and "n-gram" in h.stage2_check


def test_a_nearest_bundle_that_has_all_five_mixers_covers_flash_next():
    flash = mc.read_model_config(QWEN4)
    s = hz.scan_model_hazards(flash, flash, dies=4)
    assert not [h for h in s.hazards if h.name.startswith("mixer_")]


@pytest.mark.parametrize("over", [dict(ngram_size=3), dict(ngram_size=3, ngram_vocab_size_base=1000),
                                  dict(ngram_size=3, ngram_vocab_size_base=20_000_000)])
def test_the_ngram_hazard_does_not_claim_a_size_or_a_placement_the_config_does_not_show(over):
    """Review of PR 312: the hazard fires from key presence alone, so its text must not say the table is tens of gigabytes or lives on the host.
    A small and a large base vocabulary give the same text, and it says the size was not computed."""
    (h,) = hz.scan_model_hazards(cfg(**over), CLEAN).hazards
    text = h.why.lower()
    assert "gigabyte" not in text and "host" not in text
    assert "size not computed" in text


# ---- a dense Qwen4 (PROVISIONAL: no weights or config exist; the fixture is dimensions from public readings) -------------------

DENSE_Q4 = FIX / "qwen4-dense-provisional.json"


def dense_q4(**text_over):
    raw = mc.read_model_config(DENSE_Q4)
    raw["text_config"] = dict(raw["text_config"], **text_over)
    return raw


def test_the_dense_fixture_is_flagged_as_a_different_shape_from_a_moe_nearest_bundle_and_from_flash_next():
    flash = mc.read_model_config(QWEN4)
    s = hz.scan_model_hazards(dense_q4(), flash, dies=4)
    got = {h.name: h for h in s.hazards}
    assert "dense_model_nearest_is_moe" in got and got["dense_model_nearest_is_moe"].value == 0 and got["dense_model_nearest_is_moe"].limit == 512
    assert "dense_qwen4_not_flash_next_shape" in got
    assert "no routed experts" in got["dense_qwen4_not_flash_next_shape"].why


def test_a_dense_qwen4_is_flagged_as_not_flash_next_shaped_even_with_no_nearest_bundle():
    assert "dense_qwen4_not_flash_next_shape" in names(hz.scan_model_hazards(dense_q4(), None))
    assert "dense_model_nearest_is_moe" not in names(hz.scan_model_hazards(dense_q4(), None))


def test_a_moe_flash_next_is_not_flagged_as_dense():
    s = hz.scan_model_hazards(mc.read_model_config(QWEN4), None, dies=4)
    assert not {n for n in names(s) if n.startswith("dense_")}


def test_the_dense_fixture_reports_its_hyper_connection_numbers_from_the_config():
    s = hz.scan_model_hazards(dense_q4(), None, dies=2)
    assert s.facts["hyper_connections"] == {"hc_count": 4, "hc_lowrank": 640, "width": 20480}
    # 320 per rank at two ranks is what a TP2 reading shows; the scan takes whatever the config says
    assert hz.scan_model_hazards(dense_q4(hc_lowrank=320), None).facts["hyper_connections"]["hc_lowrank"] == 320


def test_hc_lowrank_and_hc_count_have_no_built_in_default():
    assert hz.scan_model_hazards(cfg(), None).facts["hyper_connections"] is None
    only_count = hz.scan_model_hazards(cfg(hc_count=4), None)
    assert only_count.facts["hyper_connections"] == {"hc_count": 4, "hc_lowrank": None, "width": 512}
    assert any("hc_lowrank" in n for n in only_count.notes)
    with pytest.raises(hz.HazardInputError, match="hc_lowrank"):
        hz.scan_model_hazards(cfg(hc_count=4, hc_lowrank=0), None)
    with pytest.raises(hz.HazardInputError, match="hc_count"):
        hz.scan_model_hazards(cfg(hc_count="4"), None)


def test_the_dense_fixture_passes_the_division_checks_at_one_two_and_four_dies():
    for dies in (1, 2, 4):
        s = hz.scan_model_hazards(dense_q4(), None, dies=dies)
        assert not {n for n in names(s) if n.endswith("_by_dies") or n.startswith("ffn_")}, (dies, names(s))


def test_a_hyper_connection_width_that_does_not_divide_by_the_dies_is_flagged():
    s = hz.scan_model_hazards(cfg(hidden_size=128, hc_count=4, hc_lowrank=64), None, dies=3)      # 512 over 3 dies
    (h,) = [h for h in s.hazards if h.name == "hyper_connection_width_not_divisible_by_dies"]
    assert h.value == [3] and h.limit.startswith("divisible") and "512" in h.why
    ok = hz.scan_model_hazards(cfg(hidden_size=128, hc_count=3, hc_lowrank=64), None, dies=3)    # 384 over 3, 2 and 4 dies
    assert "hyper_connection_width_not_divisible_by_dies" not in names(ok)


def test_the_hyper_connection_width_is_also_checked_at_two_and_four_dies_whatever_the_scan_dies():
    s = hz.scan_model_hazards(cfg(hidden_size=130, intermediate_size=256, hc_count=5, hc_lowrank=64), None, dies=1)   # 650: by 2, not by 4
    (h,) = [h for h in s.hazards if h.name == "hyper_connection_width_not_divisible_by_dies"]
    assert h.value == [4]


def test_a_dense_ffn_width_that_is_not_a_multiple_of_32_per_die_is_flagged():
    s = hz.scan_model_hazards(cfg(intermediate_size=14336 + 64), None, dies=4)        # 14400 / 4 = 3600, not a multiple of 32
    (h,) = [h for h in s.hazards if h.name == "ffn_per_die_not_whole_tiles"]
    assert h.value == [4] and "14400" in h.why
    assert "ffn_per_die_not_whole_tiles" not in names(hz.scan_model_hazards(cfg(intermediate_size=14336), None, dies=4))


def test_the_ffn_per_die_check_is_for_dense_layers_only():
    moe = dict(num_experts=8, num_experts_per_tok=2, moe_intermediate_size=96, intermediate_size=96)   # 96 / 4 = 24 would fail
    assert "ffn_per_die_not_whole_tiles" not in names(hz.scan_model_hazards(cfg(**moe), None, dies=4))
    assert "ffn_per_die_not_whole_tiles" in names(hz.scan_model_hazards(cfg(**moe, mlp_only_layers=[0]), None, dies=4))


@pytest.mark.parametrize("over, hazard, bad", [
    (dict(num_attention_heads=6, num_key_value_heads=2), "attention_heads_not_divisible_by_dies", [4]),
    (dict(num_attention_heads=6, num_key_value_heads=3), "kv_heads_not_divisible_by_dies", [2, 4]),
    (dict(indexer_n_heads=6, indexer_head_dim=128, indexer_budget=2048), "qsa_heads_not_divisible_by_dies", [4]),
])
def test_head_counts_that_do_not_divide_by_the_dies_are_flagged_at_two_and_four(over, hazard, bad):
    s = hz.scan_model_hazards(cfg(**over), None, dies=1)
    (h,) = [h for h in s.hazards if h.name == hazard]
    assert h.value == bad


def test_fewer_kv_heads_than_dies_is_replication_and_is_not_flagged_when_the_dies_are_a_multiple():
    assert "kv_heads_not_divisible_by_dies" not in names(hz.scan_model_hazards(cfg(num_key_value_heads=2), None, dies=4))


def test_the_existing_flash_next_hazards_do_not_change():
    flash = mc.read_model_config(QWEN4)
    nearest = mc.read_model_config(FIX / "qwen3.5-35b-a3b.json")
    for dies in (2, 4):
        got = names(hz.scan_model_hazards(flash, nearest, dies=dies))
        assert not {n for n in got if n.endswith("_by_dies") or n.startswith("dense_") or n.startswith("ffn_")}, (dies, got)


def test_a_division_hazard_the_nearest_bundle_also_has_is_marked_covered():
    odd = cfg(num_attention_heads=6, num_key_value_heads=2)
    (h,) = [h for h in hz.scan_model_hazards(odd, odd).hazards if h.name == "attention_heads_not_divisible_by_dies"]
    assert h.also_on_nearest is True


def test_the_dense_qwen4_hazard_text_names_the_native_class_and_no_longer_says_no_upstream_reference():
    """PR 51678 (2026-12-03) added the native dense class `qwen4` to transformers main. The row said 'no upstream dense reference'."""
    entry = hz._BY_NAME["dense_qwen4_not_flash_next_shape"]
    text = " ".join((entry.why, entry.source, entry.stage2_check))
    assert "no upstream dense reference" not in text
    assert "qwen4" in text and "5.26.0.dev0" in text and "PR 51678" in text
    flash = mc.read_model_config(QWEN4)
    got = {h.name: h for h in hz.scan_model_hazards(dense_q4(), flash, dies=4).hazards}
    assert "5.26.0.dev0" in got["dense_qwen4_not_flash_next_shape"].why
