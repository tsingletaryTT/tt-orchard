# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""CPU check of `bench_decode.py` through the torch stand-in for ttnn: the flags that shape a measurement reach the port, and the result file
holds what a reader needs. The timings from the stand-in mean nothing; only the wiring is checked."""
import json
import os
import signal
import sys

import pytest

torch = pytest.importorskip("torch")
from test_unlimited_svg_port import TINY, tiny  # noqa: E402,F401  (tiny is a fixture)

import bench_decode  # noqa: E402
import ttnn_port  # noqa: E402


def run_bench(tmp_path, path, monkeypatch, *flags):
    g = torch.Generator().manual_seed(3)
    cap = {"embeds": (torch.randn(37, TINY["H"], generator=g) * 0.5).bfloat16(), "ids": [int(i) for i in torch.randint(0, TINY["VOCAB"], (64,), generator=g)],
           "logits_decode": {i: torch.randn(TINY["VOCAB"], generator=g) for i in range(8)}}
    capf, out = tmp_path / "cap.pt", tmp_path / "out.json"
    torch.save(cap, capf)
    argv = ["bench_decode.py", "--weights", str(path), "--cap", str(capf), "--out", str(out), "--max-len", "128", "--steps", "34", "--warmup", "2", *flags]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as e:
        bench_decode.main()
    return e.value.code, json.loads(out.read_text())


def run_bench_raw(tmp_path, path, monkeypatch, argv_tail, cap=None):
    """Like run_bench, but the caller gives the whole flag list and a missing or non-JSON result file is not an error. Returns (exit, result or None)."""
    out = tmp_path / "out.json"
    capf = tmp_path / "cap.pt"
    if cap is not None:
        torch.save(cap, capf)
    monkeypatch.setattr(sys, "argv", ["bench_decode.py", "--weights", str(path), "--cap", str(capf), "--out", str(out), *argv_tail])
    try:
        bench_decode.main()
        code = "main returned"
    except SystemExit as e:
        code = e.code
    except KeyboardInterrupt:                                      # an interrupt that escapes main must not abort the test run
        code = "KeyboardInterrupt escaped main"
    try:
        return code, (json.loads(out.read_text()) if out.exists() else None)
    except json.JSONDecodeError:
        return code, None


def good_cap(seed=3):
    g = torch.Generator().manual_seed(seed)
    return {"embeds": (torch.randn(37, TINY["H"], generator=g) * 0.5).bfloat16(), "ids": [int(i) for i in torch.randint(0, TINY["VOCAB"], (64,), generator=g)],
            "logits_decode": {i: torch.randn(TINY["VOCAB"], generator=g) for i in range(8)}}


FAST = ["--max-len", "128", "--steps", "34", "--warmup", "2", "--layers", "2", "--moe-decode", "sparse", "--variants", "static"]
PASS_BYTES = b'{"verdict": {"pass": true}, "evidence": "kept"}'


def test_layers_flag_builds_a_shorter_decoder(tiny, tmp_path, monkeypatch):
    seen = []
    real = ttnn_port.UnlimitedSVGPort.__init__
    monkeypatch.setattr(ttnn_port.UnlimitedSVGPort, "__init__", lambda self, *a, **k: (seen.append(k.get("n_layers")), real(self, *a, **k))[1])
    code, res = run_bench(tmp_path, tiny[1], monkeypatch, "--moe-decode", "sparse", "--layers", "2", "--variants", "traced")
    assert code == 0 and "crash" not in res, res.get("crash")
    assert seen == [2]
    assert res["variants"]["traced"]["measured_steps"] == 32


def test_prefill_timing_records_a_first_and_a_second_prefill(tiny, tmp_path, monkeypatch):
    calls = []
    real = ttnn_port.UnlimitedSVGPort.prefill
    monkeypatch.setattr(ttnn_port.UnlimitedSVGPort, "prefill", lambda self, *a, **k: (calls.append(1), real(self, *a, **k))[1])
    code, res = run_bench(tmp_path, tiny[1], monkeypatch, "--moe-decode", "sparse", "--layers", "2", "--prefill-timing", "--variants", "static")
    assert code == 0 and "crash" not in res, res.get("crash")
    first, second = res["prefill_seconds_first_then_second"]
    assert first > 0 and second > 0
    assert len(calls) == 3                      # two timing prefills, then the variant's own


def test_bench_without_the_flags_runs_all_the_layers_and_skips_prefill_timing(tiny, tmp_path, monkeypatch):
    # tiny model has 3 layers: the default of 12 must be refused by the port, and the refusal lands in the result file as a crash
    code, res = run_bench(tmp_path, tiny[1], monkeypatch, "--moe-decode", "sparse", "--variants", "static")
    assert code == 2 and "n_layers" in res["crash"]
    assert "prefill_seconds_first_then_second" not in res


@pytest.mark.parametrize("warmup", ["-1", "-8"])
def test_a_negative_warmup_is_refused_before_the_device_opens(tiny, tmp_path, monkeypatch, warmup):
    opened = []
    tt = sys.modules["ttnn"]
    monkeypatch.setattr(tt, "open_device", lambda *a, **k: opened.append(1))
    argv = ["bench_decode.py", "--weights", str(tiny[1]), "--cap", str(tmp_path / "none.pt"), "--out", str(tmp_path / "o.json"),
            "--steps", "64", "--warmup", warmup]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as e:
        bench_decode.main()
    assert isinstance(e.value.code, str) and "warmup" in e.value.code        # a message, not a bare exit status
    assert opened == [] and not (tmp_path / "o.json").exists()


# ---- the result survives a failing teardown, a stale file is kept aside, a NaN cosine fails (Copilot review of PR 911, round 3) ----------------
def test_a_clean_run_has_a_passing_verdict(tiny, tmp_path, monkeypatch):
    code, res = run_bench_raw(tmp_path, tiny[1], monkeypatch, FAST, good_cap())
    assert code == 0 and res["verdict"]["pass"] is True and res["verdict"]["reasons"] == []


def test_a_failing_close_keeps_the_measurements_and_fails_the_run(tiny, tmp_path, monkeypatch):
    def bad_close(dev):
        raise RuntimeError("close failed")
    monkeypatch.setattr(sys.modules["ttnn"], "close_device", bad_close)
    code, res = run_bench_raw(tmp_path, tiny[1], monkeypatch, FAST, good_cap())
    assert code == 2
    assert res["variants"]["static"]["measured_steps"] == 32               # the measurements were written
    assert "close failed" in res["teardown_crash"] and "crash" not in res
    assert res["verdict"]["pass"] is False and "teardown failed" in res["verdict"]["reasons"]


def test_a_run_crash_and_a_failing_close_keep_both_tracebacks(tiny, tmp_path, monkeypatch):
    def bad_close(dev):
        raise RuntimeError("close failed")
    monkeypatch.setattr(sys.modules["ttnn"], "close_device", bad_close)
    code, res = run_bench_raw(tmp_path, tiny[1], monkeypatch, ["--max-len", "128", "--steps", "34", "--warmup", "2"], good_cap())   # 12 layers: refused after the device opened
    assert code == 2 and "n_layers" in res["crash"] and "close failed" in res["teardown_crash"]
    assert {"crash", "teardown failed"} <= set(res["verdict"]["reasons"])


@pytest.mark.parametrize("flags", [["--help"], ["--steps", "x"], ["--no-such-flag"], ["--moe-decode", "nope"], ["--moe-decode", "host"]])
def test_help_and_usage_errors_leave_an_existing_result_alone(tiny, tmp_path, monkeypatch, flags):
    (tmp_path / "out.json").write_bytes(PASS_BYTES)
    code, res = run_bench_raw(tmp_path, tiny[1], monkeypatch, flags)
    assert code in (0, 2)
    assert (tmp_path / "out.json").read_bytes() == PASS_BYTES and not (tmp_path / "out.json.previous").exists()


def test_a_stale_result_is_moved_to_dot_previous_after_a_successful_parse(tiny, tmp_path, monkeypatch):
    (tmp_path / "out.json").write_bytes(PASS_BYTES)
    (tmp_path / "out.json.previous").write_bytes(b"older")
    code, res = run_bench_raw(tmp_path, tiny[1], monkeypatch, FAST, good_cap())
    assert code == 0 and (tmp_path / "out.json.previous").read_bytes() == PASS_BYTES and res["verdict"]["pass"] is True


def test_a_refusal_after_parsing_has_moved_the_old_result_and_leaves_no_pass_at_out(tiny, tmp_path, monkeypatch):
    (tmp_path / "out.json").write_bytes(PASS_BYTES)
    code, res = run_bench_raw(tmp_path, tiny[1], monkeypatch, ["--warmup", "-1", "--steps", "64"], good_cap())
    assert isinstance(code, str) and "warmup" in code
    assert not (tmp_path / "out.json").exists() and (tmp_path / "out.json.previous").read_bytes() == PASS_BYTES


@pytest.mark.parametrize("at", [0, 5])
def test_a_non_finite_logits_cosine_fails_the_verdict(tiny, tmp_path, monkeypatch, at):
    cap = good_cap()
    cap["logits_decode"][at] = torch.full((TINY["VOCAB"],), float("nan"))
    code, res = run_bench_raw(tmp_path, tiny[1], monkeypatch, FAST, cap)
    assert code == 1 and res["verdict"]["pass"] is False
    assert any("non-finite" in x for x in res["verdict"]["reasons"])


def saved(*names, cos=None, moe="sparse", requested=None):
    """A result dict shaped like the file the bench writes, for judging without a run."""
    return {"config": {"variants": requested if requested is not None else ",".join(names), "moe_decode": moe},
            "variants": {n: {"variant": n, "moe_mode": "host" if n == "legacy" else moe, "logits_cos_vs_capture_first8": cos or [0.9] * 8} for n in names}}


def test_the_verdict_function_judges_a_saved_result_too():
    ok = saved("static")
    assert bench_decode.compute_verdict(ok) == []
    bad = json.loads(json.dumps(saved("static", cos=[0.9, float("nan")] + [0.9] * 6)))      # NaN survives JSON
    assert bench_decode.compute_verdict(bad) != []
    assert bench_decode.compute_verdict({**ok, "variants": {}}) != []                   # nothing measured
    assert bench_decode.compute_verdict({**ok, "crash": "tb"}) != [] and bench_decode.compute_verdict({**ok, "teardown_crash": "tb"}) != []


def test_a_non_finite_traced_against_untraced_cosine_fails_the_verdict():
    ok = {**saved("static"), "traced_vs_untraced_cos_first8": [1.0] * 8}
    assert bench_decode.compute_verdict(ok) == []
    for bad in ([1.0, float("nan")] + [1.0] * 6, [float("inf")] * 8, "x"):
        res = json.loads(json.dumps({**ok, "traced_vs_untraced_cos_first8": bad}))
        assert any("traced and untraced" in x for x in bench_decode.compute_verdict(res)), bad


# ---- the requested variants are the measured variants (Copilot review of PR 911, round 4) -------------------------------------------------
def opened_devices(monkeypatch):
    opened = []
    real = sys.modules["ttnn"].open_device
    monkeypatch.setattr(sys.modules["ttnn"], "open_device", lambda *a, **k: (opened.append(1), real(*a, **k))[1])
    return opened


@pytest.mark.parametrize("variants,word", [("static,typo", "typo"), ("", "empty"), (" ", "empty"), ("static,,traced", "empty"), ("static,static", "twice"),
                                           ("traced,legacy,traced", "twice"), ("Static", "Static"), ("static;traced", "static;traced")])
def test_a_bad_variant_list_is_refused_before_the_device_opens(tiny, tmp_path, monkeypatch, variants, word):
    opened = opened_devices(monkeypatch)
    code, res = run_bench_raw(tmp_path, tiny[1], monkeypatch, [*FAST[:-2], "--variants", variants], good_cap())
    assert isinstance(code, str) and word in code and "--variants" in code      # a usage message naming the problem
    assert opened == [] and res is None                                        # no device, and no result file that could pass


@pytest.mark.parametrize("variants", ["legacy", "static", "traced", "legacy,static,traced", "traced,static"])
def test_every_valid_variant_list_is_measured_exactly_as_requested(tiny, tmp_path, monkeypatch, variants):
    code, res = run_bench_raw(tmp_path, tiny[1], monkeypatch, [*FAST[:-2], "--variants", variants], good_cap())
    assert code == 0 and res["verdict"]["pass"] is True
    assert list(res["variants"]) == variants.split(",")
    assert all(v["variant"] == n for n, v in res["variants"].items())


def test_spaces_around_names_do_not_change_what_is_measured(tiny, tmp_path, monkeypatch):
    code, res = run_bench_raw(tmp_path, tiny[1], monkeypatch, [*FAST[:-2], "--variants", "static, traced"], good_cap())
    assert code == 0 and list(res["variants"]) == ["static", "traced"]              # ' traced' still runs the traced variant (it once ran as an eager step under that key)
    assert res["traced_equals_untraced_first8"] is True and res["variants"]["traced"]["variant"] == "traced"


@pytest.mark.parametrize("moe,variants,want", [
    ("sparse", "legacy,static,traced", {"legacy": "host", "static": "sparse", "traced": "sparse"}),
    ("dense", "legacy,static", {"legacy": "host", "static": "dense"}),          # --moe-decode has no effect on `legacy`, and the row says so
])
def test_a_row_says_which_moe_path_it_measured(tiny, tmp_path, monkeypatch, moe, variants, want):
    """`legacy` is the host-router decode whatever --moe-decode says; static and traced use the mode that was asked for."""
    code, res = run_bench_raw(tmp_path, tiny[1], monkeypatch, [*FAST[:-2], "--moe-decode", moe, "--variants", variants], good_cap())
    assert {n: v["moe_mode"] for n, v in res["variants"].items()} == want, res.get("crash")


def test_a_variant_that_crashes_gets_no_row_and_fails_the_verdict(tiny, tmp_path, monkeypatch):
    real = ttnn_port.UnlimitedSVGPort.decode_static

    def traced_fails(self, token, traced=False, tap=None):
        if traced:
            raise RuntimeError("traced step failed")
        return real(self, token, traced=traced, tap=tap)
    monkeypatch.setattr(ttnn_port.UnlimitedSVGPort, "decode_static", traced_fails)
    code, res = run_bench_raw(tmp_path, tiny[1], monkeypatch, [*FAST[:-2], "--variants", "static,traced"], good_cap())
    assert code == 2 and list(res["variants"]) == ["static"] and "traced step failed" in res["crash"]
    assert any("traced" in x and "not measured" in x for x in res["verdict"]["reasons"])


def test_the_verdict_compares_measured_with_requested_variants():
    cv = bench_decode.compute_verdict
    assert cv(saved("legacy", "static", "traced")) == []
    assert cv(saved("static", "traced", requested="static,traced")) == []
    assert any("traced" in x and "not measured" in x for x in cv(saved("static", requested="static,traced")))               # requested, never measured
    assert any("legacy" in x for x in cv(saved("static", "legacy", requested="static")))                                  # measured, never requested
    assert any("twice" in x for x in cv(saved("static", requested="static,static")))                                      # one name run twice
    assert any("typo" in x for x in cv(saved("static", requested="static,typo")))                                         # an unknown name
    assert cv(saved("static", requested="")) != [] and cv(saved("static", requested="static,")) != []                      # empty names
    assert cv(saved("static", requested="Static")) != []
    res = saved("static")
    del res["config"]["variants"]
    assert any("not recorded" in x for x in cv(res))                                                                       # nothing to compare with
    assert cv({**res, "config": {}}) != [] and cv({"variants": res["variants"]}) != []


def test_the_verdict_checks_each_rows_label_and_moe_path():
    cv = bench_decode.compute_verdict
    res = saved("static", "traced")
    res["variants"]["traced"]["variant"] = "static"                                  # a row filed under another name than it measured
    assert any("traced" in x and "label" in x for x in cv(res))
    res = saved("static", "traced")
    res["variants"]["static"]["moe_mode"] = "dense"                                  # measured under another mode than the config asked for
    assert any("static" in x and "mode" in x for x in cv(res))
    res = saved("legacy")
    res["variants"]["legacy"]["moe_mode"] = "sparse"                                 # legacy is always the host path
    assert any("legacy" in x and "mode" in x for x in cv(res))
    res = saved("static")
    del res["variants"]["static"]["moe_mode"]
    assert any("static" in x and "mode" in x for x in cv(res))


def test_a_saved_result_is_re_judged_from_its_json_the_same_way():
    res = json.loads(json.dumps(saved("static", requested="static,traced")))
    assert bench_decode.compute_verdict(res) != []


# ---- an interrupt between variants is not a pass (Copilot review of PR 911, round 6) -------------------------------------------------------
@pytest.fixture()
def sigterm_sentinel():
    """If SIGTERM reaches the process while the script has no handler of its own, the test fails and pytest is not killed."""
    def sentinel(signum, frame):
        raise RuntimeError("SIGTERM reached the process and the script had no handler of its own")
    old = signal.signal(signal.SIGTERM, sentinel)
    yield sentinel
    signal.signal(signal.SIGTERM, old)


def interrupt_at(monkeypatch, where, n, how):
    real, calls = getattr(ttnn_port.UnlimitedSVGPort, where), []

    def wrapper(self, *a, **k):
        calls.append(1)
        if len(calls) == n:
            if how == "int":
                raise KeyboardInterrupt
            os.kill(os.getpid(), signal.SIGTERM)
            for _ in range(1000):
                pass
        return real(self, *a, **k)
    monkeypatch.setattr(ttnn_port.UnlimitedSVGPort, where, wrapper)


@pytest.mark.parametrize("how,code,by", [("int", 130, "SIGINT"), ("term", 143, "SIGTERM")])
@pytest.mark.parametrize("where,n,done", [("reset", 2, 0), ("reset", 3, 1), ("reset", 4, 2), ("prefill", 2, 1), ("decode", 10, 0), ("decode_static", 10, 1), ("decode_static", 40, 2)])
def test_an_interrupt_between_or_inside_variants_writes_a_failed_result(tiny, tmp_path, monkeypatch, sigterm_sentinel, how, code, by, where, n, done):
    """Variants legacy, static, traced: the interrupt lands before or inside one of them. Only finished variants have rows. (The port's constructor
    calls `reset` once, so the first `reset` of a variant is the second call; each static or traced variant makes 34 `decode_static` calls.)"""
    interrupt_at(monkeypatch, where, n, how)
    got, res = run_bench_raw(tmp_path, tiny[1], monkeypatch, [*FAST[:-2], "--variants", "legacy,static,traced"], good_cap())
    assert got == code and res is not None
    assert res["interrupted"] is True and res["interrupted_by"] == by
    assert len(res["variants"]) == done
    assert res["verdict"]["pass"] is False and any("interrupted" in x for x in res["verdict"]["reasons"])
    assert signal.getsignal(signal.SIGTERM) is sigterm_sentinel


def test_an_interrupt_in_a_single_variant_run_leaves_no_row_and_no_pass(tiny, tmp_path, monkeypatch, sigterm_sentinel):
    interrupt_at(monkeypatch, "decode_static", 20, "int")
    got, res = run_bench_raw(tmp_path, tiny[1], monkeypatch, [*FAST[:-2], "--variants", "static"], good_cap())
    assert got == 130 and res["variants"] == {} and res["verdict"]["pass"] is False


@pytest.mark.parametrize("how,code", [("int", 130), ("term", 143)])
def test_an_interrupt_while_the_device_closes_fails_a_run_that_had_finished(tiny, tmp_path, monkeypatch, sigterm_sentinel, how, code):
    def interrupted_close(dev):
        if how == "int":
            raise KeyboardInterrupt
        os.kill(os.getpid(), signal.SIGTERM)
        for _ in range(1000):
            pass
    monkeypatch.setattr(sys.modules["ttnn"], "close_device", interrupted_close)
    got, res = run_bench_raw(tmp_path, tiny[1], monkeypatch, FAST, good_cap())
    assert got == code and list(res["variants"]) == ["static"] and res["interrupted"] is True and "teardown_crash" in res
    assert res["verdict"]["pass"] is False


def test_a_saved_interrupted_bench_result_fails_the_verdict():
    res = {**saved("static"), "interrupted": True, "interrupted_by": "SIGINT"}
    assert any("interrupted" in x for x in bench_decode.compute_verdict(json.loads(json.dumps(res))))
