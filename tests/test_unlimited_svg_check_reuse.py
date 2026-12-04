# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""`check_reuse.py` through the torch stand-in for ttnn: different prompts served in turn by one port with a trace, each compared with its own capture.
Only the wiring is checked; the timings from the stand-in mean nothing."""
import json
import sys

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
    with pytest.raises(SystemExit) as e:
        check_reuse.main()
    try:
        return e.value.code, (json.loads(out.read_text()) if out.exists() else None)
    except json.JSONDecodeError:                                   # a file that is not a result (the stale-file test writes one)
        return e.value.code, None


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
