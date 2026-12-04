# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""`check_reuse.py` through the torch stand-in for ttnn: different prompts served in turn by one port with a trace, each compared with its own capture.
Only the wiring is checked; the timings from the stand-in mean nothing."""
import json
import os
import signal
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from test_unlimited_svg_port import TINY, tiny  # noqa: E402,F401  (tiny is a fixture)
from test_unlimited_svg_trace import build, prompt_embeds  # noqa: E402

import check_reuse  # noqa: E402


def make_cap(path, tmp_path, name, seed, n):
    """A capture whose ids and decode logits are the host-router decode of its own prompt (greedy), so the traced decode can be held to it."""
    emb = prompt_embeds(seed, n)
    ref = build(path)
    ref.prefill(emb)
    ids, logits = [3], {}
    for s in range(8):
        lg = ref.decode(ids[s])
        logits[s] = lg
        ids.append(int(lg.argmax()))
    f = tmp_path / f"{name}.pt"
    torch.save({"embeds": emb, "ids": ids, "logits_decode": logits}, f)
    return f


@pytest.fixture()
def caps(tiny, tmp_path):
    W, path = tiny
    return {"a": make_cap(path, tmp_path, "a", 21, 37), "b": make_cap(path, tmp_path, "b", 22, 23)}, path, tmp_path


def run(monkeypatch, path, tmp_path, caps_list, *flags):
    out = tmp_path / "reuse.json"
    monkeypatch.setattr(sys, "argv", ["check_reuse.py", "--weights", str(path), "--caps", *map(str, caps_list), "--out", str(out), "--max-len", "128", "--layers", "3", *flags])
    try:
        check_reuse.main()
        code = "main returned"
    except SystemExit as e:
        code = e.code
    except KeyboardInterrupt:                                      # an interrupt that escapes main (the old behaviour) must not abort the test run
        code = "KeyboardInterrupt escaped main"
    try:
        return code, (json.loads(out.read_text()) if out.exists() else None)
    except json.JSONDecodeError:                                   # a file that is not a result (the stale-file test writes one)
        return code, None


def test_three_prompts_in_a_row_each_match_their_own_capture(caps, monkeypatch):
    c, path, tmp = caps
    code, res = run(monkeypatch, path, tmp, [c["a"], c["b"], c["a"]], "--moe-decode", "sparse")
    assert code == 0 and res["verdict"]["pass"], res
    assert [r["cap"] for r in res["rounds"]] == ["a.pt", "b.pt", "a.pt"]
    assert all(r["top1_matches"] == 8 and min(r["logits_cos"]) > 0.99 and r["enable_trace_seconds"] > 0 for r in res["rounds"])


def test_a_round_that_does_not_match_its_capture_fails_the_verdict(caps, monkeypatch):
    c, path, tmp = caps
    bad = torch.load(c["b"], weights_only=False)
    bad["logits_decode"] = {s: torch.randn(TINY["VOCAB"]) for s in range(8)}     # the capture the second round is held to is wrong
    torch.save(bad, c["b"])
    code, res = run(monkeypatch, path, tmp, [c["a"], c["b"]], "--moe-decode", "sparse")
    assert code == 1 and not res["verdict"]["pass"]
    assert any("round 1" in x for x in res["verdict"]["reasons"]) and not any("round 0" in x for x in res["verdict"]["reasons"])


def test_a_wrong_next_id_alone_fails_the_verdict(caps, monkeypatch):
    c, path, tmp = caps
    bad = torch.load(c["b"], weights_only=False)
    bad["ids"] = [bad["ids"][0]] + [(i + 1) % TINY["VOCAB"] for i in bad["ids"][1:]]       # the logits stay right, the expected next ids are wrong
    torch.save(bad, c["b"])
    code, res = run(monkeypatch, path, tmp, [c["a"], c["b"]], "--moe-decode", "sparse")
    assert code == 1 and any("top-1" in x and "round 1" in x for x in res["verdict"]["reasons"])


def test_a_prefill_that_allocates_with_a_trace_live_is_seen_as_a_crash(caps, monkeypatch):
    """If the port stopped dropping the trace before a prefill, the stand-in refuses the allocation and the run reports a crash, not a pass."""
    import ttnn_port
    c, path, tmp = caps
    monkeypatch.setattr(ttnn_port.UnlimitedSVGPort, "_release_trace", lambda self: None)
    code, res = run(monkeypatch, path, tmp, [c["a"], c["b"]], "--moe-decode", "sparse")
    assert code == 2 and "allocates device memory while a trace is live" in res["crash"] and not res["verdict"]["pass"]


@pytest.mark.parametrize("flags,caps_n", [(["--steps", "0"], 2), (["--steps", "9"], 2), ([], 1)])
def test_bad_arguments_are_refused_before_the_device_opens(caps, monkeypatch, flags, caps_n):
    c, path, tmp = caps
    opened = []
    monkeypatch.setattr(sys.modules["ttnn"], "open_device", lambda *a, **k: opened.append(1))
    code, res = run(monkeypatch, path, tmp, [c["a"], c["b"]][:caps_n], *flags)
    assert isinstance(code, str) and opened == [] and res is None


def test_help_and_a_stale_result(caps, monkeypatch):
    c, path, tmp = caps
    (tmp / "reuse.json").write_bytes(b"old pass")
    code, res = run(monkeypatch, path, tmp, [c["a"], c["b"]], "--help")
    assert code == 0 and (tmp / "reuse.json").read_bytes() == b"old pass"          # help touches nothing
    code, res = run(monkeypatch, path, tmp, [c["a"], c["b"]], "--moe-decode", "sparse")
    assert code == 0 and (tmp / "reuse.json.previous").read_bytes() == b"old pass"   # a real run moves it aside


# ---- teardown failure and non-finite cosines (Copilot review of PR 911, round 3) ---------------------------------------------------------
def test_a_failing_close_keeps_the_rounds_and_fails_the_run(caps, monkeypatch):
    c, path, tmp = caps
    def bad_close(dev):
        raise RuntimeError("close failed")
    monkeypatch.setattr(sys.modules["ttnn"], "close_device", bad_close)
    code, res = run(monkeypatch, path, tmp, [c["a"], c["b"]], "--moe-decode", "sparse")
    assert code == 2 and len(res["rounds"]) == 2 and "crash" not in res                  # the measurements and the round verdict were kept
    assert "close failed" in res["teardown_crash"]
    assert res["verdict"]["pass"] is False and "teardown failed" in res["verdict"]["reasons"]


@pytest.mark.parametrize("at", [0, 7])
def test_a_nan_logits_cosine_fails_the_round_and_the_verdict(caps, monkeypatch, at):
    c, path, tmp = caps
    bad = torch.load(c["b"], weights_only=False)
    bad["logits_decode"][at] = torch.full((TINY["VOCAB"],), float("nan"))         # the cosine against this step is NaN
    torch.save(bad, c["b"])
    code, res = run(monkeypatch, path, tmp, [c["a"], c["b"]], "--moe-decode", "sparse")
    assert code == 1 and res["verdict"]["pass"] is False
    assert any("round 1" in x and "non-finite" in x for x in res["verdict"]["reasons"]) and not any("round 0" in x for x in res["verdict"]["reasons"])


def rounds(*coss, steps=3, requested=None):
    """A result dict as the run writes it: the rounds that finished and the caps that were asked for (by default the same number)."""
    n_req = len(coss) if requested is None else requested
    return {"config": {"caps": [f"/somewhere/c{n}.pt" for n in range(n_req)]},
            "rounds": [{"round": n, "cap": f"c{n}.pt", "top1_matches": steps, "steps": steps, "logits_cos": list(c)} for n, c in enumerate(coss)]}


def test_compute_verdict_passes_good_rounds_and_fails_each_defect():
    nan, inf = float("nan"), float("inf")
    assert check_reuse.compute_verdict(rounds([0.999] * 3, [0.995] * 3)) == []
    for bad in ([nan, 1.0, 1.0], [1.0, nan, 1.0], [1.0, 1.0, nan], [inf, 1.0, 1.0], [None, 1.0, 1.0], ["0.999"] * 3, [0.5, 1.0, 1.0], [1.0, 1.0], []):
        assert check_reuse.compute_verdict(rounds([1.0] * 3, bad)) != [], bad
    assert check_reuse.compute_verdict({"rounds": []}) != []                                 # nothing ran
    ok = rounds([1.0] * 3)
    assert check_reuse.compute_verdict({**ok, "crash": "tb"}) != [] and check_reuse.compute_verdict({**ok, "teardown_crash": "tb"}) != []
    miss = rounds([1.0] * 3)
    miss["rounds"][0]["top1_matches"] = 2
    assert any("top-1" in x for x in check_reuse.compute_verdict(miss))


def test_a_saved_result_with_a_nan_cosine_is_judged_the_same_after_a_json_round_trip():
    saved = json.loads(json.dumps(rounds([1.0] * 3, [1.0, float("nan"), 1.0])))              # json writes and reads NaN
    assert check_reuse.compute_verdict(saved) != []


# ---- an interrupted run is not a pass (Copilot review of PR 911, round 6) ---------------------------------------------------------------------
# Ctrl-C or SIGTERM while the second prompt is served used to leave one finished round, no crash, and so a passing verdict: success without
# any reuse. The result now records the caps asked for and the rounds finished, an interrupt marks it failed, and the verdict needs every
# requested round (and at least two).
@pytest.fixture()
def sigterm_sentinel():
    """Stands in for the process's own SIGTERM handling: if SIGTERM reaches the process while the script has not installed a handler, the test fails
    and the pytest process is not killed. It also shows that the script puts back what it found."""
    def sentinel(signum, frame):
        raise RuntimeError("SIGTERM reached the process and the script had no handler of its own")
    old = signal.signal(signal.SIGTERM, sentinel)
    yield sentinel
    signal.signal(signal.SIGTERM, old)


def interrupt_in_round(monkeypatch, n, how, where="prefill"):
    """Make the n-th call (1-based) of `where` on the port interrupt the process: `how` is 'int' (KeyboardInterrupt) or 'term' (a real SIGTERM)."""
    import ttnn_port
    real, calls = getattr(ttnn_port.UnlimitedSVGPort, where), []

    def wrapper(self, *a, **k):
        calls.append(1)
        if len(calls) == n:
            if how == "int":
                raise KeyboardInterrupt
            os.kill(os.getpid(), signal.SIGTERM)
            for _ in range(1000):                                             # the handler runs between bytecodes of this thread
                pass
        return real(self, *a, **k)
    monkeypatch.setattr(ttnn_port.UnlimitedSVGPort, where, wrapper)


@pytest.mark.parametrize("how,code,by", [("int", 130, "SIGINT"), ("term", 143, "SIGTERM")])
@pytest.mark.parametrize("n,done", [(1, 0), (2, 1), (3, 2)])
def test_an_interrupt_in_a_round_writes_a_failed_result_with_the_rounds_done(caps, monkeypatch, sigterm_sentinel, how, code, by, n, done):
    c, path, tmp = caps
    interrupt_in_round(monkeypatch, n, how)
    got, res = run(monkeypatch, path, tmp, [c["a"], c["b"], c["a"]], "--moe-decode", "sparse")
    assert got == code and res is not None                                    # non-zero exit, and the file was still written
    assert res["interrupted"] is True and res["interrupted_by"] == by
    assert res["rounds_requested"] == 3 and res["rounds_completed"] == done == len(res["rounds"])
    assert [Path(x).name for x in res["config"]["caps"]] == ["a.pt", "b.pt", "a.pt"]    # the caps that were asked for
    assert res["verdict"]["pass"] is False
    assert any("interrupted" in x for x in res["verdict"]["reasons"]) and any(f"{done} of 3 rounds" in x for x in res["verdict"]["reasons"])
    assert signal.getsignal(signal.SIGTERM) is sigterm_sentinel                # the script put the previous handler back


def test_an_interrupt_in_the_middle_of_a_round_does_not_count_that_round(caps, monkeypatch, sigterm_sentinel):
    c, path, tmp = caps
    interrupt_in_round(monkeypatch, 12, "int", where="decode_static")           # 8 traced steps in round 1, so this is the fourth step of round 2
    got, res = run(monkeypatch, path, tmp, [c["a"], c["b"]], "--moe-decode", "sparse")
    assert got == 130 and res["rounds_completed"] == 1 and res["verdict"]["pass"] is False


def test_an_interrupt_closes_the_device_and_keeps_a_stale_result_aside(caps, monkeypatch, sigterm_sentinel):
    c, path, tmp = caps
    (tmp / "reuse.json").write_bytes(b"old pass")
    closed = []
    real = sys.modules["ttnn"].close_device
    monkeypatch.setattr(sys.modules["ttnn"], "close_device", lambda d: (closed.append(1), real(d))[1])
    interrupt_in_round(monkeypatch, 2, "int")
    got, res = run(monkeypatch, path, tmp, [c["a"], c["b"]], "--moe-decode", "sparse")
    assert closed == [1] and (tmp / "reuse.json.previous").read_bytes() == b"old pass" and res["interrupted"]


def test_the_sigterm_handler_is_installed_only_for_the_run(caps, monkeypatch, sigterm_sentinel):
    c, path, tmp = caps
    seen = []
    import ttnn_port
    real = ttnn_port.UnlimitedSVGPort.prefill
    monkeypatch.setattr(ttnn_port.UnlimitedSVGPort, "prefill", lambda self, *a, **k: (seen.append(signal.getsignal(signal.SIGTERM)), real(self, *a, **k))[1])
    got, res = run(monkeypatch, path, tmp, [c["a"], c["b"]], "--moe-decode", "sparse")
    assert got == 0 and seen and all(h is not sigterm_sentinel for h in seen)   # during the run the script's own handler is in place
    assert signal.getsignal(signal.SIGTERM) is sigterm_sentinel                 # and afterwards the previous one is back


def test_the_verdict_needs_every_requested_round_and_at_least_two():
    cv = check_reuse.compute_verdict
    assert cv(rounds([1.0] * 3, [1.0] * 3)) == []
    assert any("1 of 2 rounds" in x for x in cv(rounds([1.0] * 3, requested=2)))                    # the round that did not finish
    assert any("0 of 2 rounds" in x for x in cv(rounds(requested=2)))
    assert any("2 of 3 rounds" in x for x in cv(rounds([1.0] * 3, [1.0] * 3, requested=3)))
    assert any("at least two" in x for x in cv(rounds([1.0] * 3)))                                 # one prompt alone does not exercise reuse
    assert any("3 of 2 rounds" in x for x in cv(rounds([1.0] * 3, [1.0] * 3, [1.0] * 3, requested=2)))   # more rounds than asked for is also not what was requested
    res = rounds([1.0] * 3, [1.0] * 3)
    res["interrupted"] = True
    assert any("interrupted" in x for x in cv(res))
    res = rounds([1.0] * 3, [1.0] * 3)
    del res["config"]["caps"]
    assert any("not recorded" in x for x in cv(res))                                               # nothing to compare the rounds with
    assert cv({"rounds": res["rounds"]}) != []


def test_the_verdict_checks_that_each_round_is_the_cap_that_was_asked_for():
    cv = check_reuse.compute_verdict
    res = rounds([1.0] * 3, [1.0] * 3)
    res["rounds"][1]["cap"] = "c0.pt"                                                              # the second round served the first prompt again
    assert any("round 1" in x and "c1.pt" in x for x in cv(res))
    res = rounds([1.0] * 3, [1.0] * 3)
    res["rounds"][1]["round"] = 0
    assert any("round" in x and "number" in x for x in cv(res))


def test_a_saved_interrupted_result_is_judged_the_same_after_a_json_round_trip():
    res = json.loads(json.dumps({**rounds([1.0] * 3, requested=2), "interrupted": True, "rounds_completed": 1, "rounds_requested": 2}))
    why = check_reuse.compute_verdict(res)
    assert any("interrupted" in x for x in why) and any("1 of 2" in x for x in why)


def test_the_chip_result_already_on_disk_still_passes_the_new_verdict():
    """The result of the real chip run (reuse.json, 18:03) has the shape the script wrote then: no rounds_requested, only `config.caps`."""
    saved = {"config": {"caps": ["/x/shapes.pt", "/x/chart.pt", "/x/icon.pt", "/x/flow.pt", "/x/shapes.pt"]},
             "rounds": [{"round": n, "cap": c, "top1_matches": 8, "steps": 8, "logits_cos": [0.995] * 8}
                        for n, c in enumerate(["shapes.pt", "chart.pt", "icon.pt", "flow.pt", "shapes.pt"])]}
    assert check_reuse.compute_verdict(saved) == []


@pytest.mark.parametrize("how,code", [("int", 130), ("term", 143)])
def test_an_interrupt_while_the_device_closes_fails_a_run_that_had_finished(caps, monkeypatch, sigterm_sentinel, how, code):
    c, path, tmp = caps

    def interrupted_close(dev):
        if how == "int":
            raise KeyboardInterrupt
        os.kill(os.getpid(), signal.SIGTERM)
        for _ in range(1000):
            pass
    monkeypatch.setattr(sys.modules["ttnn"], "close_device", interrupted_close)
    got, res = run(monkeypatch, path, tmp, [c["a"], c["b"]], "--moe-decode", "sparse")
    assert got == code and res["rounds_completed"] == 2 and res["interrupted"] is True and "teardown_crash" in res
    assert res["verdict"]["pass"] is False
