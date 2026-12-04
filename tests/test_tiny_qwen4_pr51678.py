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
import shutil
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


def need_free_disk(path):
    """Skip, naming the reason, when the filesystem of `path` has less free space than the script's own margin (SPACE_MARGIN_GB) plus 1 GB.
    The script checks the free space in its own process and refuses to write below the margin, so a test that runs it cannot stub the
    check, and a tiny checkpoint is refused on a host with 40 GB or less free (Copilot, round 4)."""
    probe = Path(path)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    need = (mk.SPACE_MARGIN_GB + 1) * mk.GB
    free = shutil.disk_usage(probe).free
    if free < need:
        pytest.skip(f"SKIPPED: less than {mk.SPACE_MARGIN_GB + 1} GB of free disk under {probe} ({free / mk.GB:.1f} GB); the script refuses to "
                    "write a checkpoint into the last 40 GB")


def run_cli(*args):
    if "--out" in args:
        need_free_disk(Path(args[args.index("--out") + 1]).parent)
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


# ---- review of PR 912, round 1 ---------------------------------------------------------------------------------

def test_an_explicit_indexer_budget_wins_over_the_width_preset_and_set_overrides():
    """Copilot finding 1: the 27b preset (budget 2048) was applied after the explicit budget and overwrote it."""
    assert mk.build_config("dense", 4, "27b", indexer_budget=8)["indexer_budget"] == 8
    assert mk.build_config("dense", 4, "27b", {"indexer_budget": 64}, indexer_budget=8)["indexer_budget"] == 8
    assert mk.build_config("dense", 4, "27b")["indexer_budget"] == 2048          # without the option the preset still applies


def test_an_explicit_indexer_budget_is_checked_against_the_positions_of_the_config_it_lands_in():
    """The 27b preset has 4096 positions, the tiny one 512; the bound is the final config's, not the tiny preset's."""
    assert mk.build_config("dense", 4, "27b", indexer_budget=4096)["indexer_budget"] == 4096
    with pytest.raises(ValueError, match="indexer-budget"):
        mk.build_config("dense", 4, "27b", indexer_budget=4100)
    with pytest.raises(ValueError, match="indexer-budget"):
        mk.build_config("dense", 4, indexer_budget=516)


def test_the_long_prompt_bound_uses_the_requested_generation_count():
    """Copilot finding 2: the bound always reserved 32 tokens."""
    cfg = mk.build_config("dense", 4, family="qwen4", indexer_budget=8)          # 512 positions
    mk.check_long_prompt(cfg, 500, n_new=8)
    mk.check_long_prompt(cfg, 480)                                              # the default is N_NEW
    with pytest.raises(ValueError, match="40 generated"):
        mk.check_long_prompt(cfg, 480, n_new=40)
    with pytest.raises(ValueError, match="long-prompt"):
        mk.check_long_prompt(cfg, 500)


def test_make_passes_the_requested_n_new_to_the_long_prompt_check(tmp_path):
    done = subprocess.run([sys.executable, str(SCRIPT), "--out", str(tmp_path / "x"), "--family", "qwen4", "--indexer-budget", "8",
                           "--long-prompt", "480", "--n-new", "40", "--no-reference"], capture_output=True, text=True)
    assert done.returncode == 2 and "long-prompt" in done.stderr and "40 generated" in done.stderr, (done.returncode, done.stderr[-500:])
    assert not (tmp_path / "x").exists()


def _module(budget=8, ratio=4, topk=True):
    import types
    attrs = {"token_budget": budget, "compress_ratio": ratio}
    if topk:
        attrs["block_topk"] = budget // ratio
    return types.SimpleNamespace(**attrs)


class _Model:
    def __init__(self, *mods, other=None):
        self.mods = list(mods) + ([other] if other is not None else [])

    def modules(self):
        return iter(self.mods)


@pytest.mark.parametrize("topk", [True, False])
def test_indexers_are_found_by_budget_and_ratio_whether_or_not_they_keep_block_topk(topk):
    """Copilot finding 3. e5f7ee3 (the merge of PR 51678) keeps `block_topk`, `token_budget` and `compress_ratio`; the current default
    branch (fe095140) keeps `token_budget` and `compress_ratio` and selects from the budget directly."""
    import types
    model = _Model(_module(topk=topk), _module(16, 4, topk=topk), other=types.SimpleNamespace(hidden_size=64))
    assert len(mk.indexer_modules(model)) == 2


def test_lifting_the_budget_sets_block_topk_only_where_the_module_has_it_and_restores_everything():
    with_topk, without = _module(8, 4, True), _module(8, 4, False)
    with mk.lifted_budget([with_topk, without], 40):
        assert with_topk.token_budget == without.token_budget == 44 and with_topk.block_topk == 11
        assert not hasattr(without, "block_topk")                              # nothing is added to a module that never had it
    assert (with_topk.token_budget, with_topk.block_topk, without.token_budget) == (8, 2, 8) and not hasattr(without, "block_topk")
    with pytest.raises(RuntimeError):
        with mk.lifted_budget([with_topk], 40):
            raise RuntimeError("forward failed")
    assert (with_topk.token_budget, with_topk.block_topk) == (8, 2)


def test_the_fixed_length_decode_helpers_exist_and_disable_eos_stopping():
    ref = importlib.util.spec_from_file_location("reference_run_pr", REPO / "scripts" / "tiny_qwen4" / "reference_run.py")
    mod = importlib.util.module_from_spec(ref)
    ref.loader.exec_module(mod)
    assert hasattr(mod, "cached_ids") and hasattr(mod, "uncached_ids")
    src = (REPO / "scripts" / "tiny_qwen4" / "reference_run.py").read_text()
    assert "min_new_tokens" not in src


@needs_pr
def test_a_token_equal_to_eos_does_not_make_the_cached_and_uncached_decodes_differ(dense_pr):
    """Copilot finding 4. `min_new_tokens` suppressed EOS in the cached decode only, so a prompt whose next token is the EOS id
    reported a cache mismatch. Here the EOS id is set to the token the model emits first."""
    code = r"""
import sys, json, importlib.util, torch, transformers
snap = sys.argv[1]
def load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
repo = sys.argv[2]
rr = load("rr", repo + "/scripts/tiny_qwen4/reference_run.py")
gate = load("gate", repo + "/orchard/skills/reference-gate-templates/reference_gate.py")
model, load_report = gate.load_model(torch, transformers, __import__("pathlib").Path(snap))
ids = json.loads(open(snap + "/prompts.json").read())["prompts"][0]
plain = rr.uncached_ids(torch, model, ids, 6)
model.generation_config.eos_token_id = plain[0]
model.config.eos_token_id = plain[0]
cached = rr.cached_ids(torch, model, ids, 6)
print(json.dumps({"plain": plain, "cached": cached}))
"""
    done = subprocess.run([PY, "-c", code, str(dense_pr), str(REPO)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-1500:]
    got = json.loads(done.stdout.strip().splitlines()[-1])
    assert len(got["cached"]) == 6 and got["cached"] == got["plain"], got


# ---- review of PR 912, round 2 ---------------------------------------------------------------------------------

def _snapshot(tmp_path, long_prompt=480, budget=8, manifest=True, last_len=None):
    """A snapshot directory with a config, prompts and manifest and no weights: enough to reach the checks that run before any model loads."""
    snap = tmp_path / "snap"
    snap.mkdir()
    cfg = mk.build_config("dense", 4, family="qwen4", indexer_budget=budget)
    (snap / "config.json").write_text(json.dumps(cfg))
    prompts = mk.make_prompts(1, last_len if last_len is not None else long_prompt)
    (snap / "prompts.json").write_text(json.dumps({"prompts": prompts}))
    if manifest:
        (snap / "tiny-qwen4-manifest.json").write_text(json.dumps({"long_prompt": long_prompt, "family": "qwen4", "variant": "dense", "seed": 1}))
    return snap


def test_a_reference_refresh_enforces_the_long_prompt_bound_with_the_requested_n_new(no_stack, tmp_path, capsys):
    """Copilot, round 2, finding 1. A snapshot made with --long-prompt 480 --n-new 8 fits 512 positions; refreshing it with --n-new 40 does not."""
    snap = _snapshot(tmp_path)
    assert mk.reference_only(snap, n_new=40) == 2
    err = capsys.readouterr().err
    assert "long-prompt" in err and "40 generated" in err
    assert not (snap / "reference").exists()


def test_a_reference_refresh_refuses_a_stored_long_prompt_that_is_not_in_the_prompts(no_stack, tmp_path, capsys):
    """The manifest says the long prompt has 480 ids; the last prompt has 300. The rule would be checking a prompt that is not there."""
    snap = _snapshot(tmp_path, long_prompt=480, last_len=300)
    assert mk.reference_only(snap, n_new=8) == 2
    assert "480" in capsys.readouterr().err and not (snap / "reference").exists()


def test_a_manifest_that_cannot_be_read_stops_a_refresh_with_exit_2_and_no_traceback(no_stack, tmp_path, capsys):
    snap = _snapshot(tmp_path)
    (snap / "tiny-qwen4-manifest.json").write_text("{not json")
    assert mk.reference_only(snap, n_new=8) == 2
    assert "manifest" in capsys.readouterr().err


@pytest.fixture
def no_stack(monkeypatch):
    """Stand-ins for everything in `make` that needs torch or transformers (the stack import, the size estimate, the weights, the version
    stamp), so the status and manifest tests run in an interpreter with neither (Copilot, round 3, finding 3)."""
    monkeypatch.setattr(mk, "import_stack", lambda: (None, None))
    monkeypatch.setattr(mk, "free_bytes", lambda path: 10**13)          # the real free space of the host must not decide these tests
    monkeypatch.setattr(mk, "estimate_bytes", lambda *a, **k: {"weights": 1, "tokenizer": 0, "total": 2, "parameters": 3})
    monkeypatch.setattr(mk, "write_weights", lambda torch, transformers, cfg, seed, out, scale: (out / "model.safetensors").write_bytes(b"stub"))
    monkeypatch.setattr(mk, "stack_versions", lambda: {"torch": "stub", "transformers": "stub"})


def _make_with_reference(monkeypatch, tmp_path, fake):
    monkeypatch.setattr(mk, "run_reference", fake)
    out = tmp_path / "out"
    return out, lambda: mk.make(out, "dense", 3, 4, tokenizer=False, reference=True, weight_scale=1.0, n_new=8, long_prompt=None)


def test_the_manifest_exists_before_the_reference_runs_and_says_it_is_pending(no_stack, monkeypatch, tmp_path):
    """Copilot, round 2, finding 2."""
    seen = {}

    def fake(snapshot, prompts, out_dir, **kw):
        seen["manifest"] = json.loads((snapshot / "tiny-qwen4-manifest.json").read_text())
        return {}
    out, go = _make_with_reference(monkeypatch, tmp_path, fake)
    assert go() == 0
    assert seen["manifest"]["status"] == "reference_pending" and seen["manifest"]["family"] == "qwen4_exp"
    assert json.loads((out / "tiny-qwen4-manifest.json").read_text())["status"] == "complete"


def test_a_refused_reference_leaves_a_manifest_that_says_refused_and_keeps_the_long_prompt(no_stack, monkeypatch, tmp_path):
    def fake(snapshot, prompts, out_dir, **kw):
        raise mk.ReferenceRefused("the long prompt did not exercise the indexer")
    out, go = _make_with_reference(monkeypatch, tmp_path, fake)
    monkeypatch.setattr(mk, "check_long_prompt", lambda *a, **k: None)
    assert mk.make(out, "dense", 3, 4, tokenizer=False, reference=True, weight_scale=1.0, n_new=8, long_prompt=40) == 3
    man = json.loads((out / "tiny-qwen4-manifest.json").read_text())
    assert man["status"] == "reference_refused" and man["long_prompt"] == 40 and "did not exercise" in man["reference_error"]


def test_a_crash_during_the_reference_leaves_a_pending_manifest(no_stack, monkeypatch, tmp_path):
    def fake(snapshot, prompts, out_dir, **kw):
        raise RuntimeError("killed")
    out, go = _make_with_reference(monkeypatch, tmp_path, fake)
    with pytest.raises(RuntimeError):
        go()
    assert json.loads((out / "tiny-qwen4-manifest.json").read_text())["status"] == "reference_pending"


def test_a_checkpoint_without_a_reference_says_checkpoint_only(no_stack, tmp_path):
    out = tmp_path / "bare"
    assert mk.make(out, "dense", 3, 4, tokenizer=False, reference=False, weight_scale=1.0) == 0
    assert json.loads((out / "tiny-qwen4-manifest.json").read_text())["status"] == "checkpoint_only"


@needs_pr
def test_a_retry_after_a_refused_reference_keeps_the_indexer_rule(tmp_path):
    """Copilot, round 2, finding 1 (second half). Zero weights are refused because the long prompt does not exercise the indexer. The
    manifest of the refused run keeps the long prompt, so a --reference-only retry is refused for the same reason, not for a later one."""
    out = tmp_path / "zero"
    first = run_cli("--out", out, "--family", "qwen4", "--indexer-budget", 8, "--long-prompt", 40, "--weight-scale", 0, "--n-new", 8)
    assert first.returncode == 3 and "did not exercise the indexer" in first.stderr
    man = json.loads((out / "tiny-qwen4-manifest.json").read_text())
    assert man["status"] == "reference_refused" and man["long_prompt"] == 40
    retry = run_cli("--reference-only", out, "--n-new", 8)
    assert retry.returncode == 3 and "did not exercise the indexer" in retry.stderr, retry.stderr[-600:]
    assert json.loads((out / "tiny-qwen4-manifest.json").read_text())["status"] == "reference_refused"


def _snapshot_with_reference(tmp_path, status="complete"):
    snap = _snapshot(tmp_path, long_prompt=480)
    ref = snap / "reference"
    ref.mkdir()
    for name in mk.REFERENCE_FILES:
        (ref / name).write_text(json.dumps({"complete": True, "from": "the earlier run"}))
    man = json.loads((snap / "tiny-qwen4-manifest.json").read_text())
    man["status"] = status
    (snap / "tiny-qwen4-manifest.json").write_text(json.dumps(man))
    return snap


def _status(snap):
    return json.loads((snap / "tiny-qwen4-manifest.json").read_text())["status"]


def test_a_rejected_refresh_sets_the_earlier_reference_aside_so_nothing_current_looking_remains(no_stack, tmp_path):
    """Copilot, round 3, finding 1. Refreshing with --n-new 40 is refused (exit 2) before the reference runs; the files of the earlier
    successful run used to stay and still say complete."""
    snap = _snapshot_with_reference(tmp_path)
    assert mk.reference_only(snap, n_new=40) == 2
    assert [n for n in mk.REFERENCE_FILES if (snap / "reference" / n).exists()] == []
    kept = snap / "reference.previous"
    assert sorted(p.name for p in kept.iterdir()) == sorted(mk.REFERENCE_FILES)           # the evidence is kept
    assert json.loads((kept / "generated-ids.json").read_text())["from"] == "the earlier run"
    assert _status(snap) == "reference_refused"


def test_a_second_refresh_replaces_the_previous_generation_and_does_not_nest_it(no_stack, tmp_path, monkeypatch):
    snap = _snapshot_with_reference(tmp_path)
    assert mk.reference_only(snap, n_new=40) == 2
    for name in mk.REFERENCE_FILES:                                     # a newer run's files appear, then another rejected refresh
        (snap / "reference").mkdir(exist_ok=True)
        (snap / "reference" / name).write_text(json.dumps({"complete": True, "from": "the later run"}))
    assert mk.reference_only(snap, n_new=40) == 2
    assert json.loads((snap / "reference.previous" / "generated-ids.json").read_text())["from"] == "the later run"
    assert not (snap / "reference.previous" / "reference.previous").exists()


def test_a_refresh_marks_the_manifest_pending_before_it_starts_and_a_crash_leaves_it_so(no_stack, tmp_path, monkeypatch):
    """Copilot, round 3, finding 2. The status said complete from the earlier run while the refresh was under way."""
    snap = _snapshot_with_reference(tmp_path)
    seen = {}

    def crash(snapshot, prompts, out_dir, **kw):
        seen["status_at_start"] = _status(snapshot)
        seen["reference_files_at_start"] = [n for n in mk.REFERENCE_FILES if (out_dir / n).exists()]
        raise RuntimeError("killed")
    monkeypatch.setattr(mk, "run_reference", crash)
    with pytest.raises(RuntimeError):
        mk.reference_only(snap, n_new=8)
    assert seen == {"status_at_start": "reference_pending", "reference_files_at_start": []}
    assert _status(snap) == "reference_pending"


def test_a_refresh_that_succeeds_ends_complete(no_stack, tmp_path, monkeypatch):
    snap = _snapshot_with_reference(tmp_path)
    monkeypatch.setattr(mk, "run_reference", lambda *a, **k: {})
    assert mk.reference_only(snap, n_new=8) == 0
    assert _status(snap) == "complete"


# ---- review of PR 912, round 4 ---------------------------------------------------------------------------------

def test_the_status_tests_do_not_depend_on_the_free_disk_space_of_the_host(no_stack, monkeypatch, tmp_path):
    """Copilot, round 4. `make` refuses an estimate that does not fit the free space minus 40 GB, so the stubbed status tests failed with
    SizeRefused on a host with 40 GB or less free. With 1 GB reported free the stubbed flow must still write its checkpoint and manifest."""
    import collections
    usage = collections.namedtuple("usage", "total used free")
    monkeypatch.setattr(mk.shutil, "disk_usage", lambda path: usage(10**12, 10**12 - 10**9, 10**9))
    monkeypatch.setattr(mk, "run_reference", lambda *a, **k: {})
    out = tmp_path / "small-disk"
    assert mk.make(out, "dense", 3, 4, tokenizer=False, reference=True, weight_scale=1.0, n_new=8) == 0
    assert json.loads((out / "tiny-qwen4-manifest.json").read_text())["status"] == "complete"


def test_the_checkpoint_tests_skip_by_name_when_the_host_has_too_little_free_disk(monkeypatch, tmp_path):
    """The real script checks the free space in its own process, so the tests that run it cannot stub it. They skip, naming the reason."""
    import collections
    usage = collections.namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage(10**12, 10**12 - 10**9, 10**9))
    with pytest.raises(pytest.skip.Exception, match="free disk"):
        run_cli("--out", tmp_path / "x", "--family", "qwen4")
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage(10**12, 0, 10**12))
    assert callable(need_free_disk) and need_free_disk(tmp_path) is None
