# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The verdict logic of scripts/unlimited_svg/hw_test.py, judged on result dictionaries (no chip, no ttnn).

Each case is a way a saved chip result could pass a plain `value < threshold` test while being wrong: a NaN metric
(`NaN < x` is False), a decode-layer cosine that the partial-layer path never looked at, a layer or step that is missing.
"""
import copy
import os
import signal
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")                  # hw_test imports torch, which is not a project dependency: skip this file without it, do not fail collection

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


# ---- decode step counts and the result file (Copilot review of PR 909, round 2) ---------------------------------------------------------------
@pytest.mark.parametrize("steps", [0, -1, 1.5, True])
def test_a_decode_step_count_below_one_or_not_a_whole_number_is_not_a_pass(steps):
    """With no decode steps the decode loop and its checks do not run, so matching prefill alone must not read as a pass of the decode."""
    r = result(1, steps=0)
    reasons = hw_test.compute_verdict(r, 1, False, steps)
    assert reasons and any("decode" in x for x in reasons), reasons


def test_one_decode_step_still_passes_a_clean_partial_result():
    assert hw_test.compute_verdict(result(1, steps=1), 1, False, 1) == []


@pytest.fixture()
def cli(tmp_path, monkeypatch):
    """hw_test.main on the fake ttnn, with a spy on open_device. Returns run(*flags) -> (exit code or message, result dict or None, devices opened)."""
    from test_unlimited_svg_port import TINY  # noqa: F401
    import fake_ttnn
    import ttnn_port
    monkeypatch.setitem(sys.modules, "ttnn", sys.modules.get("ttnn"))
    tt = fake_ttnn.install()
    opened = []
    real_open = tt.open_device
    monkeypatch.setattr(tt, "open_device", lambda *a, **k: (opened.append(1), real_open(*a, **k))[1])
    import torch
    cap = tmp_path / "cap.pt"
    torch.save({}, cap)
    out = tmp_path / "out.json"

    def run(*flags, weights=None):
        monkeypatch.setattr(sys, "argv", ["hw_test.py", "--weights", str(weights or tmp_path / "missing.safetensors"), "--cap", str(cap), "--out", str(out),
                                          "--max-len", "128", *flags])
        try:
            hw_test.main()
            code = "main returned"
        except SystemExit as e:
            code = e.code
        except KeyboardInterrupt:                                  # an interrupt that escapes main must not abort the test run
            code = "KeyboardInterrupt escaped main"
        import json
        return code, (json.loads(out.read_text()) if out.exists() else None), len(opened)
    run.out, run.tt = out, tt
    return run


@pytest.mark.parametrize("steps", ["-1", "0"])
def test_main_refuses_a_decode_step_count_below_one_before_the_device_opens(cli, steps):
    code, res, opened = cli("--layers", "1", "--decode-steps", steps)
    assert isinstance(code, str) and "decode-steps" in code
    assert opened == 0 and res is None


def test_main_refuses_a_non_integer_decode_step_count(cli):
    code, res, opened = cli("--layers", "1", "--decode-steps", "1.5")
    assert code == 2 and opened == 0 and res is None                      # argparse's own refusal


PASS_JSON = b'{"verdict": {"pass": true, "reasons": []}, "evidence": "kept"}'


def previous(cli):
    return cli.out.with_name(cli.out.name + ".previous")


@pytest.mark.parametrize("flags", [["--help"], ["-h"], ["--layers", "1", "--help"]])
def test_asking_for_help_leaves_an_existing_result_untouched(cli, flags):
    cli.out.write_bytes(PASS_JSON)
    code, res, opened = cli(*flags)
    assert code == 0 and opened == 0
    assert cli.out.read_bytes() == PASS_JSON and not previous(cli).exists()


@pytest.mark.parametrize("flags", [["--layers", "1", "--decode-steps", "1.5"], ["--layers", "x"], ["--decod-steps", "2"], ["--router", "nope"],
                                   ["--layers", "1", "--no-such-flag"]])
def test_a_usage_error_leaves_an_existing_result_untouched(cli, flags):
    cli.out.write_bytes(PASS_JSON)
    code, res, opened = cli(*flags)
    assert code == 2 and opened == 0                                       # argparse's own refusal, before anything else
    assert cli.out.read_bytes() == PASS_JSON and not previous(cli).exists()


def test_a_successful_parse_moves_an_existing_result_to_dot_previous(cli):
    cli.out.write_bytes(PASS_JSON)
    code, res, opened = cli("--layers", "1")                               # the weights file is missing, so the run itself crashes
    assert previous(cli).read_bytes() == PASS_JSON                         # the evidence is kept
    assert code == 2 and res["verdict"]["pass"] is False                   # and what stands at --out is this run's result


def test_an_older_dot_previous_is_replaced(cli):
    previous(cli).write_bytes(b"older still")
    cli.out.write_bytes(PASS_JSON)
    cli("--layers", "1")
    assert previous(cli).read_bytes() == PASS_JSON


def test_a_refusal_after_parsing_has_already_moved_the_old_result_and_leaves_no_pass_at_out(cli):
    """Documented order: the old result is moved aside as soon as the arguments have parsed, before the value checks (decode steps below 1)."""
    cli.out.write_bytes(PASS_JSON)
    code, res, opened = cli("--layers", "1", "--decode-steps", "-1")
    assert isinstance(code, str) and "decode-steps" in code and opened == 0
    assert not cli.out.exists()                                            # no old pass can be read as this run's result
    assert previous(cli).read_bytes() == PASS_JSON                         # and the evidence is kept


def test_a_missing_result_file_is_fine(cli):
    code, res, opened = cli("--layers", "1")
    assert code == 2 and not previous(cli).exists()


def test_a_stale_pass_is_replaced_by_this_runs_crash(cli):
    cli.out.write_text('{"verdict": {"pass": true, "reasons": []}}')
    code, res, opened = cli("--layers", "1")                               # the weights file is missing, so the run crashes
    assert code == 2 and res["verdict"]["pass"] is False and "crash" in res


def test_a_failing_close_keeps_both_tracebacks_and_still_writes_a_failing_result(cli, monkeypatch):
    def bad_close(dev):
        raise RuntimeError("close failed")
    monkeypatch.setattr(cli.tt, "close_device", bad_close)
    code, res, opened = cli("--layers", "1")
    assert opened == 1 and code == 2
    assert "missing.safetensors" in res["crash"] or "No such file" in res["crash"] or "Error" in res["crash"]    # the run's own traceback is kept
    assert "close failed" in res["teardown_crash"]
    assert res["verdict"]["pass"] is False and "teardown failed" in res["verdict"]["reasons"] and "crash" in res["verdict"]["reasons"]


def test_a_failing_close_after_a_passing_run_makes_it_a_failure():
    res = {"verdict": {"pass": True, "reasons": []}}
    code = hw_test.add_teardown_error(res, 0, "Traceback ... close failed")
    assert code == 2 and res["verdict"]["pass"] is False and res["teardown_crash"].endswith("close failed")
    assert res["verdict"]["reasons"] == ["teardown failed"]


# ---- a saved result that records a crash or a failed teardown must fail when it is judged again offline ----------------------------------
@pytest.mark.parametrize("key", ["teardown_crash", "crash"])
def test_a_saved_result_that_records_a_crash_or_failed_teardown_fails_offline(key):
    saved = result(2)                                              # every comparison is clean
    assert why(saved, 2) == []
    saved[key] = "Traceback (most recent call last): ..."
    reasons = why(saved, 2)
    assert reasons and any("teardown" in x or "crash" in x for x in reasons), reasons


def test_the_same_holds_after_a_json_round_trip_and_for_the_full_check():
    import json
    saved = json.loads(json.dumps({**result(12, full=True), "teardown_crash": "Traceback ..."}))
    assert hw_test.compute_verdict(saved, 12, True, 2) != []


# ---- an interrupt is not a pass (Copilot review of PR 911, round 6) ----------------------------------------------------------------------------
@pytest.mark.parametrize("how,code,by", [("int", 130, "SIGINT"), ("term", 143, "SIGTERM")])
def test_an_interrupted_run_writes_a_failed_result_and_exits_non_zero(cli, monkeypatch, how, code, by):
    import ttnn_port

    def sentinel(signum, frame):
        raise RuntimeError("SIGTERM reached the process and the script had no handler of its own")
    old = signal.signal(signal.SIGTERM, sentinel)
    try:
        class Interrupted:
            def __init__(self, *a, **k):
                if how == "int":
                    raise KeyboardInterrupt
                os.kill(os.getpid(), signal.SIGTERM)
                for _ in range(1000):
                    pass
        monkeypatch.setattr(ttnn_port, "UnlimitedSVGPort", Interrupted)
        got, res, opened = cli("--layers", "1")
        assert signal.getsignal(signal.SIGTERM) is sentinel                                  # the previous handler is back
    finally:
        signal.signal(signal.SIGTERM, old)
    assert got == code and res is not None and opened == 1
    assert res["interrupted"] is True and res["interrupted_by"] == by
    assert res["verdict"]["pass"] is False and any("interrupted" in x for x in res["verdict"]["reasons"])


def test_an_interrupt_while_the_device_closes_fails_the_result(cli, monkeypatch):
    def interrupted_close(dev):
        raise KeyboardInterrupt
    monkeypatch.setattr(cli.tt, "close_device", interrupted_close)
    got, res, opened = cli("--layers", "1")
    assert got == 130 and res["interrupted"] is True and "teardown_crash" in res and res["verdict"]["pass"] is False


def test_a_saved_result_marked_interrupted_fails_offline_even_if_every_comparison_passed():
    r = result(2)
    assert why(r, 2) == []
    r["interrupted"] = True
    r["interrupted_by"] = "SIGINT"
    assert any("interrupted" in x for x in why(r, 2))
    import json
    assert any("interrupted" in x for x in why(json.loads(json.dumps(r)), 2))
