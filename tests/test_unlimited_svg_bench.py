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
