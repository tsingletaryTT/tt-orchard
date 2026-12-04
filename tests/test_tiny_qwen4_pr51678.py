# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The tiny checkpoints for the classes of transformers PR 51678 (`qwen4`, `qwen4_moe`; merged 2026-12-03, in main as 5.26.0.dev0, in
no release). scripts/tiny_qwen4/make_checkpoint.py `--family qwen4|qwen4_moe`; the qwen4_exp output is covered by test_tiny_qwen4.py.

The config tests need no torch. The tests that build a checkpoint and run the CPU reference need an interpreter whose transformers has
`Qwen4ForCausalLM` (ORCHARD_QWEN4_PR_PYTHON, else ORCHARD_REFERENCE_PYTHON; build one with scripts/reference_venv.py and a git spec)
and skip without it. Nothing here opens a device, imports ttnn or ttml, or uses the network."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "tiny_qwen4" / "make_checkpoint.py"
spec = importlib.util.spec_from_file_location("make_checkpoint_pr", SCRIPT)
mk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mk)

EXPERT_KEYS = ("num_experts", "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size")
PLE_KEYS = mk.PLE_KEYS


def _pr_python():
    code = ("import torch, transformers; transformers.Qwen4ForCausalLM; transformers.Qwen4MoeForCausalLM; "
            "torch.zeros(2, 3, dtype=torch.bool).scatter(-1, torch.zeros(2, 1, dtype=torch.int32), True)")
    for cand in (os.environ.get("ORCHARD_QWEN4_PR_PYTHON"), os.environ.get("ORCHARD_REFERENCE_PYTHON"), sys.executable):
        if cand and os.path.exists(cand) and subprocess.run([cand, "-c", code], capture_output=True).returncode == 0:
            return cand
    return None


PY = _pr_python()
needs_pr = pytest.mark.skipif(PY is None, reason=(
    "SKIPPED: no interpreter whose transformers has Qwen4ForCausalLM and Qwen4MoeForCausalLM (main from 2026-12-03; set "
    "ORCHARD_QWEN4_PR_PYTHON), so the PR 51678 checkpoints were not built"))


def run_cli(*args):
    return subprocess.run([PY, str(SCRIPT), *map(str, args)], capture_output=True, text=True)


# ---- the configs (no torch) ------------------------------------------------------------------------------------

def test_the_dense_family_config_follows_the_prs_qwen4_text_config():
    cfg = mk.build_config("dense", 4, family="qwen4")
    assert cfg["model_type"] == "qwen4_text" and cfg["architectures"] == ["Qwen4ForCausalLM"]
    assert cfg["layer_types"] == ["linear_attention"] * 3 + ["indexed_attention"]
    assert cfg["indexer_n_heads"] == 16 and cfg["indexer_kv_heads"] == 1
    assert cfg["intermediate_size"] == 256
    gone = [k for k in EXPERT_KEYS + PLE_KEYS + ("full_attention_interval", "mlp_only_layers", "decoder_sparse_step") if k in cfg]
    assert gone == [], gone


def test_the_moe_family_config_has_experts_ple_and_no_dense_width():
    cfg = mk.build_config("moe", 4, family="qwen4_moe")
    assert cfg["model_type"] == "qwen4_moe_text" and cfg["architectures"] == ["Qwen4MoeForCausalLM"]
    assert cfg["layer_types"] == ["linear_attention"] * 3 + ["indexed_attention"]
    assert cfg["indexer_n_heads"] == 4
    assert all(isinstance(cfg[k], int) and cfg[k] > 0 for k in EXPERT_KEYS)
    assert "intermediate_size" not in cfg and "mlp_only_layers" not in cfg
    assert cfg["ple_layer_ids"] == [2] and cfg["layer_types"][cfg["ple_layer_ids"][0] - 1] == "linear_attention"
    ngram_heads = (cfg["ngram_size"] - 1) * cfg["heads_per_ngram"]
    assert cfg["ple_embed_dim"] % ngram_heads == 0 and cfg["eos_token_id"] is not None      # the config checks the PR's class makes


def test_no_ple_writes_an_empty_id_list_and_only_that():
    with_ple, without = mk.build_config("moe", 4, family="qwen4_moe"), mk.build_config("moe", 4, family="qwen4_moe", ple=False)
    assert without["ple_layer_ids"] == []
    assert {k: v for k, v in with_ple.items() if k != "ple_layer_ids"} == {k: v for k, v in without.items() if k != "ple_layer_ids"}


def test_the_default_family_is_still_qwen4_exp_and_is_unchanged():
    for variant in mk.VARIANTS:
        assert mk.build_config(variant, 4) == mk.build_config(variant, 4, family="qwen4_exp")
    cfg = mk.build_config("dense", 4)
    assert cfg["model_type"] == "qwen4_exp_text" and "full_attention" in cfg["layer_types"] and cfg["full_attention_interval"] == 4
    assert cfg["ple_layer_ids"] == [2] and cfg["indexer_n_heads"] == 4


@pytest.mark.parametrize("family,variant", [("qwen4", "moe"), ("qwen4", "mixed"), ("qwen4_moe", "dense"), ("qwen4_moe", "mixed")])
def test_a_variant_the_family_does_not_have_is_refused(family, variant):
    with pytest.raises(ValueError, match="has no"):
        mk.build_config(variant, 4, family=family)


def test_an_unknown_family_and_the_27b_width_on_a_pr_family_are_refused():
    with pytest.raises(ValueError, match="family"):
        mk.build_config("dense", 4, family="qwen5")
    with pytest.raises(ValueError, match="27b"):
        mk.build_config("dense", 4, "27b", family="qwen4")


@pytest.mark.parametrize("budget", [0, -4, 6, 10, True, 8.0, "8", 516, 10**20])
def test_an_indexer_budget_that_does_not_divide_by_the_ratio_is_refused(budget):
    with pytest.raises(ValueError, match="indexer-budget"):
        mk.build_config("dense", 4, family="qwen4", indexer_budget=budget)


def test_an_indexer_budget_at_the_position_limit_is_allowed():
    assert mk.build_config("dense", 4, family="qwen4", indexer_budget=512)["indexer_budget"] == 512


def test_an_indexer_budget_changes_that_key_and_no_other():
    base, small = mk.build_config("dense", 4, family="qwen4"), mk.build_config("dense", 4, family="qwen4", indexer_budget=8)
    assert base["indexer_budget"] == 16 and small["indexer_budget"] == 8
    assert {k: v for k, v in base.items() if k != "indexer_budget"} == {k: v for k, v in small.items() if k != "indexer_budget"}


def test_a_long_prompt_must_be_longer_than_twice_the_budget_and_fit_the_positions():
    cfg = mk.build_config("dense", 4, family="qwen4", indexer_budget=8)
    mk.check_long_prompt(cfg, None)
    mk.check_long_prompt(cfg, 17)
    for bad in (16, 8, 0, -1, True, 2.5, 500):
        with pytest.raises(ValueError, match="long-prompt"):
            mk.check_long_prompt(cfg, bad)


def test_a_long_prompt_leaves_the_three_standard_prompts_unchanged():
    base, more = mk.make_prompts(3), mk.make_prompts(3, 40)
    assert more[:3] == base and len(more) == 4 and len(more[3]) == 40
    assert all(mk.FIRST_BYTE_ID <= i < mk.FIRST_BYTE_ID + 256 for i in more[3])


def test_only_a_config_with_an_ngram_table_carries_a_seed():
    assert "seed" not in mk.with_seed(mk.build_config("dense", 4, family="qwen4"), 7)
    assert mk.with_seed(mk.build_config("moe", 4, family="qwen4_moe"), 7)["seed"] == 7
    assert mk.with_seed(mk.build_config("dense", 4), 7)["seed"] == 7


def test_the_family_is_read_back_from_the_model_type():
    for fam in mk.FAMILIES:
        variant = mk.FAMILY_VARIANTS[fam][0]
        assert mk.family_of(mk.build_config(variant, 4, family=fam)) == fam
    with pytest.raises(ValueError):
        mk.family_of({"model_type": "qwen3_5_text"})


def test_the_family_tables_agree():
    assert set(mk.FAMILIES) == set(mk.FAMILY_VARIANTS) == set(mk.FAMILY_CLASS) == set(mk.FAMILY_TEXT_TYPE)
    assert all(set(v) <= set(mk.VARIANTS) for v in mk.FAMILY_VARIANTS.values())


# ---- the checkpoints and the CPU reference (an interpreter with the PR's classes) ------------------------------------

def make_one(tmp_path, family, variant, *extra):
    out = tmp_path / family
    done = run_cli("--out", out, "--family", family, "--variant", variant, "--n-new", 8, "--indexer-budget", 8, "--long-prompt", 40, *extra)
    assert done.returncode == 0, (done.stdout[-1500:], done.stderr[-1500:])
    return out


def tensor_names(path):
    code = ("import json,sys,struct;f=open(sys.argv[1],'rb');n=struct.unpack('<Q',f.read(8))[0];h=json.loads(f.read(n));"
            "h.pop('__metadata__',None);print(json.dumps(sorted(h)))")
    return json.loads(subprocess.run([PY, "-c", code, str(path / "model.safetensors")], capture_output=True, text=True, check=True).stdout)


@pytest.fixture(scope="module")
def dense_pr(tmp_path_factory):
    return make_one(tmp_path_factory.mktemp("pr"), "qwen4", "dense")


@pytest.fixture(scope="module")
def moe_pr(tmp_path_factory):
    return make_one(tmp_path_factory.mktemp("pr"), "qwen4_moe", "moe")


@needs_pr
def test_the_dense_checkpoint_loads_into_the_prs_class_with_every_key_and_its_own_mlp(dense_pr):
    load = json.loads((dense_pr / "reference" / "load-report.json").read_text())
    assert load["class"] == "Qwen4ForCausalLM" and load["pass"]
    assert not (load["missing_keys"] or load["unexpected_keys"] or load["mismatched_keys"])
    assert set(load["layer_blocks"]) == {"Qwen4TextMLP"} and "dense_qwen4" not in load        # the shim is not used
    names = " ".join(tensor_names(dense_pr))
    for part in ("linear_attn.in_proj_qkv", "self_attn.indexer.index_qk_proj", "attn_hyper_connection.hc_norm", "hyper_connection_mixer",
                 "mlp.gate_proj", "lm_head"):
        assert part in names, part
    assert "ple" not in names.replace("multiple", "") and "experts" not in names


@needs_pr
def test_the_moe_checkpoint_loads_with_experts_in_every_layer_and_the_per_layer_embedding(moe_pr):
    load = json.loads((moe_pr / "reference" / "load-report.json").read_text())
    assert load["class"] == "Qwen4MoeForCausalLM" and load["pass"]
    assert not (load["missing_keys"] or load["unexpected_keys"] or load["mismatched_keys"])
    assert set(load["layer_blocks"]) == {"Qwen4MoeTextSparseMoeBlock"}
    names = tensor_names(moe_pr)
    assert any(".ple.ple_embedding.ngram_embedding.shard_" in n for n in names)           # split_ngram_parts shards on disk
    assert any(".mlp.experts.0.gate_proj.weight" in n for n in names)                      # one tensor per expert on disk
    assert any(n.endswith("mlp.shared_expert_gate.weight") for n in names)


@needs_pr
@pytest.mark.parametrize("fixture", ["dense_pr", "moe_pr"])
def test_the_long_prompt_changes_the_logits_when_the_indexer_budget_is_lifted(request, fixture):
    """Issue 638: a prompt inside the budget leaves the indexer unexercised. The 8-id prompt does here (budget 8, one block short of
    selecting); the 40-id one must not."""
    ref = json.loads((request.getfixturevalue(fixture) / "reference" / "reference-ids.json").read_text())
    check = ref["indexer_check"]
    assert check["indexer_modules"] == 1 and check["budget"] == 8
    by_len = {p["length"]: p for p in check["per_prompt"]}
    assert by_len[8]["exercised"] is False and by_len[40]["exercised"] is True and by_len[40]["max_abs_logit_diff_vs_all_blocks"] > 0
    assert [len(p["prompt_ids"]) for p in ref["prompts"]] == [8, 16, 33, 40]
    for p in ref["prompts"]:
        assert len(p["generated_ids"]) == 8 and p["first_token_ok"] and p["appended_ok"]


@needs_pr
def test_a_reference_whose_long_prompt_does_not_exercise_the_indexer_is_refused(tmp_path):
    """Zero weights give identical logits with and without the budget. The refusal must name the indexer; the degenerate decode
    would also have refused it a step later."""
    done = run_cli("--out", tmp_path / "zero", "--family", "qwen4", "--indexer-budget", 8, "--long-prompt", 40, "--weight-scale", 0,
                   "--n-new", 8)
    assert done.returncode == 3 and "did not exercise the indexer" in done.stderr, (done.stdout[-800:], done.stderr[-800:])


@needs_pr
def test_a_refresh_of_the_reference_keeps_the_long_prompt_rule(dense_pr, tmp_path):
    import shutil
    copy = tmp_path / "copy"
    shutil.copytree(dense_pr, copy)
    man = json.loads((copy / "tiny-qwen4-manifest.json").read_text())
    assert man["family"] == "qwen4" and man["long_prompt"] == 40
    done = run_cli("--reference-only", copy, "--n-new", 8)
    assert done.returncode == 0, done.stderr[-800:]
    assert json.loads((copy / "tiny-qwen4-manifest.json").read_text())["long_prompt"] == 40


@needs_pr
def test_no_ple_moe_has_no_ple_tensor(tmp_path):
    out = tmp_path / "noplep"
    done = run_cli("--out", out, "--family", "qwen4_moe", "--no-ple", "--no-reference")
    assert done.returncode == 0, done.stderr[-800:]
    assert not [n for n in tensor_names(out) if ".ple." in n]


@needs_pr
def test_a_pr_family_without_the_class_in_transformers_is_refused_naming_the_fix(tmp_path):
    """The message is built in build_model; check it with a stand-in transformers that lacks the class."""
    code = ("import sys,importlib.util,types;s=importlib.util.spec_from_file_location('m',sys.argv[1]);m=importlib.util.module_from_spec(s);"
            "s.loader.exec_module(m);cfg=m.build_config('dense',4,family='qwen4');t=types.SimpleNamespace(__version__='5.19.0')\n"
            "try:\n    m.build_model(None,t,cfg,1)\nexcept ValueError as e:\n    print(e)")
    done = subprocess.run([PY, "-c", code, str(SCRIPT)], capture_output=True, text=True)
    assert "has no Qwen4ForCausalLM" in done.stdout and "reference_venv.py" in done.stdout, (done.stdout, done.stderr)
