# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""A missing optional module must not leave an older passing result in place (review of PR 913, round 12).

The check scripts under `scripts/unlimited_svg/` import torch, ttnn, PIL, tokenizers and safetensors. When one of those imports was at the top of the
file, a machine without it died on the ImportError before the script reached its code that moves the old `--out` aside and writes a result, so a
passing file from an earlier run stayed where a reader would take it for the new run. Each script now imports them inside the recorded run.

Each case runs the script in a child process in which the named module cannot be imported (an import hook, as in
`test_unlimited_svg_run_without_extras.py`), with an older passing `--out` present, and requires: the old file moved to `.previous`, a new `--out` that
says `crash` and fails, and exit status 2. The test itself imports none of the blocked modules, so it runs on a machine without them.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts" / "unlimited_svg"
CHILD = r"""
import runpy, sys
BLOCKED = set(sys.argv[1].split(","))
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"No module named '{name.split('.')[0]}' (blocked for this check)", name=name.split(".")[0])
sys.meta_path.insert(0, Block())
script = sys.argv[2]
sys.argv = [script, *sys.argv[3:]]
runpy.run_path(script, run_name="__main__")
"""
OLD = {"verdict": {"pass": True, "why": []}, "pass": True, "note": "an older run"}


def args_for(script, out, tmp_path):
    nope = lambda n: str(tmp_path / n)  # noqa: E731  paths that do not exist: the run must fail on the import first, or on the file after it
    return {
        "check_server.py": ["--model-dir", nope("m"), "--cap", nope("c.pt"), "--image", nope("i.png"), "--out", out],
        "check_encoder.py": ["--weights", nope("w.safetensors"), "--tokenizer", nope("t.json"), "--cap", nope("c.pt"), "--image", nope("i.png"), "--out", out],
        "measure_memory.py": ["--image", nope("i.png"), "--pipeline", "float32", "--out", out],
        "hw_test.py": ["--weights", nope("w.safetensors"), "--cap", nope("c.pt"), "--out", out],
        "bench_decode.py": ["--weights", nope("w.safetensors"), "--cap", nope("c.pt"), "--out", out],
        "check_reuse.py": ["--weights", nope("w.safetensors"), "--caps", nope("a.pt"), nope("b.pt"), "--out", out],
    }[script]


CPU_SCRIPTS = ["check_server.py", "check_encoder.py", "measure_memory.py"]
CHIP_SCRIPTS = ["hw_test.py", "bench_decode.py", "check_reuse.py"]
CASES = [(s, m) for s in CPU_SCRIPTS for m in ("torch", "PIL", "tokenizers", "safetensors")] + [(s, m) for s in CHIP_SCRIPTS for m in ("torch", "ttnn")]


@pytest.mark.parametrize("script,blocked", CASES)
def test_a_missing_module_gives_a_crash_result_and_moves_the_old_result_aside(tmp_path, script, blocked):
    out = tmp_path / "result.json"
    out.write_text(json.dumps(OLD) + "\n")
    r = subprocess.run([sys.executable, "-c", CHILD, blocked, str(SCRIPTS / script), *args_for(script, str(out), tmp_path)],
                       capture_output=True, text=True, timeout=300, cwd=str(tmp_path))
    log = (r.stdout + r.stderr)[-1500:]
    assert out.exists(), f"no result was written\n{log}"
    new = json.loads(out.read_text())
    assert new != OLD and new.get("pass") is not True and new["verdict"]["pass"] is False, new
    assert "crash" in new, new
    prev = Path(str(out) + ".previous")
    assert prev.exists() and json.loads(prev.read_text()) == OLD, f"the older result was not kept at .previous\n{log}"
    assert r.returncode == 2, (r.returncode, log)
