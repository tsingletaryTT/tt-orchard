# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""CPU check of `bench_decode.py` through the torch stand-in for ttnn: the flags that shape a measurement reach the port, and the result file
holds what a reader needs. The timings from the stand-in mean nothing; only the wiring is checked."""
import json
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
    with pytest.raises(SystemExit) as e:
        bench_decode.main()
    try:
        return e.value.code, (json.loads(out.read_text()) if out.exists() else None)
    except json.JSONDecodeError:
        return e.value.code, None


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
    assert set(res["verdict"]["reasons"]) == {"crash", "teardown failed"}


@pytest.mark.parametrize("flags", [["--help"], ["--steps", "x"], ["--no-such-flag"], ["--moe-decode", "nope"]])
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


def test_the_verdict_function_judges_a_saved_result_too():
    ok = {"variants": {"static": {"logits_cos_vs_capture_first8": [0.9] * 8}}}
    assert bench_decode.compute_verdict(ok) == []
    bad = json.loads(json.dumps({"variants": {"static": {"logits_cos_vs_capture_first8": [0.9, float("nan")] + [0.9] * 6}}}))   # NaN survives JSON
    assert bench_decode.compute_verdict(bad) != []
    assert bench_decode.compute_verdict({"variants": {}}) != []                         # nothing measured
    assert bench_decode.compute_verdict({**ok, "crash": "tb"}) != [] and bench_decode.compute_verdict({**ok, "teardown_crash": "tb"}) != []


def test_a_non_finite_traced_against_untraced_cosine_fails_the_verdict():
    ok = {"variants": {"static": {"logits_cos_vs_capture_first8": [0.9] * 8}}, "traced_vs_untraced_cos_first8": [1.0] * 8}
    assert bench_decode.compute_verdict(ok) == []
    for bad in ([1.0, float("nan")] + [1.0] * 6, [float("inf")] * 8, "x"):
        res = json.loads(json.dumps({**ok, "traced_vs_untraced_cos_first8": bad}))
        assert any("traced and untraced" in x for x in bench_decode.compute_verdict(res)), bad
