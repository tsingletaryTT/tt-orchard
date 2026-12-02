# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""scripts/hot_experts.py: a hot-expert record from a measured skew file (issue 739), and what share of each text's picks it keeps on the chips."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "hot_experts.py"
SKEW = ROOT / "docs" / "run-logs" / "2026-11-25-expert-skew-qwen3-coder-next.json"

sys.path.insert(0, str(ROOT / "scripts"))
import hot_experts as he  # noqa: E402
from orchard import expert_placement as ep  # noqa: E402


def result(counts, text="docs", model="tiny/model"):
    return {"model": model, "text": text, "text_note": "a test text", "tokens": 100, "experts": len(counts[0]), "top_k": 2, "moe_layers": len(counts),
            "counts": counts}


COUNTS_A = [[50, 1, 40, 1], [1, 60, 1, 30]]
COUNTS_B = [[1, 50, 1, 40], [60, 1, 30, 1]]


def write(tmp_path, data, name="skew.json"):
    p = tmp_path / name
    p.write_text(json.dumps(data))
    return p


def run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True, timeout=120)


def test_the_record_holds_each_layers_busiest_experts_and_says_where_they_came_from(tmp_path):
    p = write(tmp_path, {"docs": result(COUNTS_A), "code": result(COUNTS_B, "code")})
    out = tmp_path / "hot.json"
    r = run(p, "--text", "docs", "--count", 2, "--out", out)
    assert r.returncode == 0, r.stderr
    rec = json.loads(out.read_text())
    hot = ep.HotSet.from_record(rec)
    assert hot.layers == ((0, 2), (1, 3)) and hot.n_experts == 4
    assert "tiny/model" in rec["source"] and "docs" in rec["source"] and "2 of 4" in rec["source"]


def test_the_report_gives_the_share_kept_for_each_text_in_the_file(tmp_path):
    p = write(tmp_path, {"docs": result(COUNTS_A), "code": result(COUNTS_B, "code")})
    r = run(p, "--text", "docs", "--count", 2)
    assert r.returncode == 0, r.stderr
    assert "docs" in r.stdout and "code" in r.stdout
    own = ep.hit_share(ep.HotSet(4, ((0, 2), (1, 3))), COUNTS_A)
    other = ep.hit_share(ep.HotSet(4, ((0, 2), (1, 3))), COUNTS_B)
    assert f"{own:.1%}" in r.stdout and f"{other:.1%}" in r.stdout


def test_a_fraction_is_rounded_down_to_whole_experts(tmp_path):
    p = write(tmp_path, {"docs": result(COUNTS_A)})
    out = tmp_path / "hot.json"
    assert run(p, "--fraction", 0.5, "--out", out).returncode == 0
    assert len(json.loads(out.read_text())["layers"][0]) == 2


def test_shared_makes_one_set_for_every_layer(tmp_path):
    p = write(tmp_path, {"docs": result(COUNTS_A)})
    out = tmp_path / "hot.json"
    assert run(p, "--count", 2, "--shared", "--out", out).returncode == 0
    layers = json.loads(out.read_text())["layers"]
    assert layers[0] == layers[1] == [0, 3] or layers[0] == layers[1]
    assert "shared" in json.loads(out.read_text())["source"]


def test_a_file_with_one_result_needs_no_text_name(tmp_path):
    p = write(tmp_path, result(COUNTS_A))
    assert run(p, "--count", 1).returncode == 0


def test_a_file_with_several_texts_needs_a_choice_and_names_them(tmp_path):
    p = write(tmp_path, {"docs": result(COUNTS_A), "code": result(COUNTS_B, "code")})
    r = run(p, "--count", 1)
    assert r.returncode == 2 and "code" in r.stderr and "docs" in r.stderr and "--text" in r.stderr
    assert run(p, "--count", 1, "--text", "nope").returncode == 2


@pytest.mark.parametrize("args", [(), ("--count", 1, "--fraction", 0.5), ("--count", 9), ("--count", -1), ("--fraction", 0), ("--fraction", 1.5),
                                  ("--fraction", "nan"), ("--count", "x")])
def test_a_size_that_is_missing_both_or_not_possible_is_refused(tmp_path, args):
    p = write(tmp_path, {"docs": result(COUNTS_A)})
    r = run(p, *args)
    assert r.returncode == 2 and r.stderr.strip() and "Traceback" not in r.stderr


@pytest.mark.parametrize("content", ["not json", "[]", "5", '{"docs": 5}', '{"docs": {"counts": "no"}}', '{"docs": {"counts": [[1, -1]]}}', '{"counts": [[1, 2], [1]]}',
                                     '{"docs": {"counts": []}}'])
def test_a_file_that_is_not_a_skew_measurement_is_refused_without_a_traceback(tmp_path, content):
    p = tmp_path / "bad.json"
    p.write_text(content)
    r = run(p, "--count", 1)
    assert r.returncode == 2 and r.stderr.strip() and "Traceback" not in r.stderr


def test_a_missing_file_a_directory_and_a_link_are_refused(tmp_path):
    assert run(tmp_path / "nope.json", "--count", 1).returncode == 2
    assert run(tmp_path, "--count", 1).returncode == 2
    p = write(tmp_path, {"docs": result(COUNTS_A)})
    link = tmp_path / "link.json"
    link.symlink_to(p)
    assert run(link, "--count", 1).returncode == 2


def test_a_file_over_the_size_bound_is_refused(tmp_path, monkeypatch):
    p = write(tmp_path, {"docs": result(COUNTS_A)})
    monkeypatch.setattr(he, "MAX_SKEW_BYTES", 10)
    assert he.main([str(p), "--count", "1"]) == 2


def test_out_replaces_a_link_at_its_path_and_writes_the_record_whole(tmp_path):
    p = write(tmp_path, {"docs": result(COUNTS_A)})
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    out = tmp_path / "hot.json"
    out.symlink_to(victim)
    assert run(p, "--count", 1, "--out", out).returncode == 0
    assert victim.read_text() == "keep me" and not out.is_symlink()
    ep.HotSet.from_record(json.loads(out.read_text()))


def test_the_real_measurement_gives_the_numbers_of_the_run_log(tmp_path):
    out = tmp_path / "hot.json"
    r = run(SKEW, "--text", "docs", "--fraction", 0.25, "--out", out)
    assert r.returncode == 0, r.stderr
    assert "80.9%" in r.stdout and "64.0%" in r.stdout            # chosen on the docs: kept on the docs, kept on the code
    assert len(json.loads(out.read_text())["layers"]) == 48
    r2 = run(SKEW, "--text", "docs", "--fraction", 0.25, "--shared")
    assert "40.3%" in r2.stdout and "36.4%" in r2.stdout


def test_an_out_path_in_a_missing_directory_is_refused_without_a_traceback(tmp_path):
    p = write(tmp_path, {"docs": result(COUNTS_A)})
    r = run(p, "--count", 1, "--out", tmp_path / "no" / "such" / "hot.json")
    assert r.returncode == 2 and "Traceback" not in r.stderr


def test_a_fraction_that_does_not_divide_the_experts_evenly_rounds_down(tmp_path):
    p = write(tmp_path, {"docs": result(COUNTS_A)})
    out = tmp_path / "hot.json"
    assert run(p, "--fraction", 0.4, "--out", out).returncode == 0            # 0.4 of 4 experts is 1.6: one expert, not two
    assert [len(layer) for layer in json.loads(out.read_text())["layers"]] == [1, 1]


def test_a_missing_size_says_to_give_one_of_the_two(tmp_path):
    p = write(tmp_path, {"docs": result(COUNTS_A)})
    r = run(p)
    assert r.returncode == 2 and "--fraction" in r.stderr and "--count" in r.stderr


# ---- review of PR 898 ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["evil\x1b[2J", "two\nlines", "bell\x07", "tab\there", "del\x7f", "nul\x00", ""])
def test_a_text_name_with_a_control_character_or_no_name_is_refused_even_when_it_is_not_selected(tmp_path, name):
    p = write(tmp_path, {"docs": result(COUNTS_A), name: result(COUNTS_B, "other")})
    r = run(p, "--text", "docs", "--count", 1)
    assert r.returncode == 2 and "\x1b" not in r.stdout + r.stderr and "Traceback" not in r.stderr


def test_a_text_name_that_is_too_long_is_refused(tmp_path):
    p = write(tmp_path, {"docs": result(COUNTS_A), "x" * 81: result(COUNTS_B, "other")})
    assert run(p, "--text", "docs", "--count", 1).returncode == 2


def test_a_control_character_in_the_chosen_text_name_never_reaches_the_report(tmp_path):
    p = write(tmp_path, {"a\x1b[2Jb": result(COUNTS_A)})
    r = run(p, "--count", 1)
    assert r.returncode == 2 and "\x1b" not in r.stdout + r.stderr


def test_results_from_different_models_are_not_compared(tmp_path):
    # Expert 3 of one model is not expert 3 of another: a carry-over share would be a number about nothing.
    p = write(tmp_path, {"docs": result(COUNTS_A, model="org/model-a"), "code": result(COUNTS_B, "code", model="org/model-b")})
    r = run(p, "--text", "docs", "--count", 2)
    assert r.returncode == 2 and "model" in r.stderr and "org/model-a" in r.stderr and "org/model-b" in r.stderr


def test_results_of_one_model_at_different_snapshots_are_not_compared(tmp_path):
    a, b = result(COUNTS_A), result(COUNTS_B, "code")
    a["snapshot"], b["snapshot"] = "a" * 40, "b" * 40
    r = run(write(tmp_path, {"docs": a, "code": b}), "--text", "docs", "--count", 2)
    assert r.returncode == 2 and "snapshot" in r.stderr


def test_a_snapshot_that_only_one_result_names_cannot_show_the_same_weights(tmp_path):
    a, b = result(COUNTS_A), result(COUNTS_B, "code")
    a["snapshot"] = "a" * 40
    r = run(write(tmp_path, {"docs": a, "code": b}), "--text", "docs", "--count", 2)
    assert r.returncode == 2 and "snapshot" in r.stderr


@pytest.mark.parametrize("model", [None, "", 5, ["a"]])
def test_a_result_without_a_model_name_is_refused_when_it_would_be_compared_with_another(tmp_path, model):
    a, b = result(COUNTS_A), result(COUNTS_B, "code")
    a["model"] = model
    r = run(write(tmp_path, {"docs": a, "code": b}), "--text", "docs", "--count", 2)
    assert r.returncode == 2 and "model" in r.stderr


def test_the_same_model_and_snapshot_in_every_result_is_compared(tmp_path):
    a, b = result(COUNTS_A), result(COUNTS_B, "code")
    a["snapshot"] = b["snapshot"] = "c" * 40
    r = run(write(tmp_path, {"docs": a, "code": b}), "--text", "docs", "--count", 2)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("snapshot", [["x"], 5, "", {"a": 1}])
def test_a_snapshot_that_is_not_a_non_empty_string_is_refused_without_a_traceback(tmp_path, snapshot):
    a, b = result(COUNTS_A), result(COUNTS_B, "code")
    a["snapshot"] = b["snapshot"] = snapshot
    r = run(write(tmp_path, {"docs": a, "code": b}), "--text", "docs", "--count", 2)
    assert r.returncode == 2 and "Traceback" not in r.stderr


def test_a_streamed_file_with_a_text_named_counts_is_a_map_and_not_one_result(tmp_path):
    # Review of PR 898, round 4: `expert_skew_stream.py` accepts any nonempty text name, including "counts". Only a `counts` that is a list marks the
    # single-result format; a map from text names to results with one text named "counts" must still be read as a map.
    p = write(tmp_path, {"counts": result(COUNTS_A, "counts"), "code": result(COUNTS_B, "code")})
    r = run(p, "--count", 1, "--text", "code")
    assert r.returncode == 0, r.stderr
    assert "counts" in run(p, "--count", 1).stderr          # no text chosen: the names are listed, counts among them


def test_a_single_result_still_needs_no_text_name_when_its_text_is_called_counts(tmp_path):
    assert run(write(tmp_path, result(COUNTS_A, "counts")), "--count", 1).returncode == 0


def test_a_fraction_with_a_binary_rounding_error_keeps_the_whole_expert_it_names(tmp_path):
    # Review of PR 898, round 5: 100 * 0.29 is 28.999999999999996 in floating point, so truncating it kept 28 experts for a request of 29 percent.
    n = 100
    p = write(tmp_path, {"docs": result([[1] * n, [1] * n])})
    out = tmp_path / "hot.json"
    assert run(p, "--fraction", 0.29, "--out", out).returncode == 0
    assert [len(layer) for layer in json.loads(out.read_text())["layers"]] == [29, 29]
