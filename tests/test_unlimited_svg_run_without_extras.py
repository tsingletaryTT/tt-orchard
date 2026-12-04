# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The Unlimited-SVG test files must pass or skip, never fail or error, on a machine that lacks torch, PIL, tokenizers, safetensors or `tt_kernel`.

`tests/test_unlimited_svg_collect_without_torch.py` checks that these files collect. Collecting is not enough: a test that imports PIL inside the code
it calls, or a gate test that needs `tt_kernel`, collects fine and then fails at run time (found on a bare virtual environment with pytest only).
This test runs the files in a child process in which the named module cannot be imported (an import hook, so it does not depend on what the shared
environment has installed) and requires that no test fails or errors. Skips are allowed; each skip must name the missing feature.
"""
import re
import subprocess
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
CHILD = r"""
import sys
BLOCKED = set(sys.argv[1].split(","))
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"No module named '{name.split('.')[0]}' (blocked for this check)", name=name.split(".")[0])
sys.meta_path.insert(0, Block())
for m in [m for m in sys.modules if m.split(".")[0] in BLOCKED]:
    del sys.modules[m]
import pytest
sys.exit(pytest.main(["-q", "-rs", "-p", "no:cacheprovider", "-p", "no:xdist", *sys.argv[2:]]))
"""
OWN = Path(__file__).name
COLLECT_GUARD = "test_unlimited_svg_collect_without_torch.py"


def unlimited_svg_test_files():
    names = {p.name for p in TESTS.glob("test_*unlimited_svg*.py")} - {OWN, COLLECT_GUARD}
    return sorted(str(TESTS / n) for n in names)


def run_blocking(blocked: str, files):
    r = subprocess.run([sys.executable, "-c", CHILD, blocked, *files], capture_output=True, text=True, timeout=900, cwd=str(TESTS.parent))
    return r, r.stdout + r.stderr


def test_there_are_files_to_run():
    names = {Path(f).name for f in unlimited_svg_test_files()}
    assert {"test_can_unlimited_svg.py", "test_unlimited_svg_asgi.py", "test_unlimited_svg_encoder.py", "test_unlimited_svg_check_encoder.py"} <= names


@pytest.mark.parametrize("blocked", ["PIL", "tt_kernel", "PIL,tt_kernel", "torch", "tokenizers", "safetensors"])
def test_the_unlimited_svg_test_files_do_not_fail_when_a_module_is_missing(blocked):
    files = unlimited_svg_test_files()
    if blocked in ("tt_kernel",):                   # the others skip at import when torch, PIL or tokenizers is present, so only the can test can differ
        files = [f for f in files if Path(f).name == "test_can_unlimited_svg.py"]
    r, out = run_blocking(blocked, files)
    summary = out.strip().splitlines()[-1] if out.strip() else ""
    assert not re.search(r"\b\d+ (failed|error)", summary) and "FAILED" not in out and "ERROR" not in out, out[-3500:]
    assert r.returncode in (0, 5), (r.returncode, out[-3500:])
    skips = [line for line in out.splitlines() if line.startswith("SKIPPED")]
    assert all(re.search(r"(installed|not importable|could not import|No module|needs|requires|missing|not available)", s) for s in skips), skips
