# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Collecting the Unlimited-SVG test files must not fail on a machine without torch or without safetensors (neither is a project dependency).

A test file that imports a script which imports torch, with no `pytest.importorskip("torch")` before it, raises ModuleNotFoundError at collection
and stops the whole run. This test collects those files in a child process in which `import torch` fails, and requires that nothing errors.
The child blocks torch with an import hook, so the check does not depend on what the shared environment has installed.
"""
import subprocess
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
CHILD = r"""
import sys
class Block:
    def find_spec(self, name, path=None, target=None):
        top = name.split(".")[0]
        if top == BLOCKED:
            raise ModuleNotFoundError(f"No module named '{top}' (blocked for this check)", name=top)
BLOCKED = sys.argv[1]
sys.meta_path.insert(0, Block())
for m in [m for m in sys.modules if m.split(".")[0] == BLOCKED]:
    del sys.modules[m]
import pytest
sys.exit(pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider", *sys.argv[2:]]))
"""


def unlimited_svg_test_files():
    names = {p.name for p in TESTS.glob("test_*unlimited_svg*.py")} - {Path(__file__).name}
    return sorted(str(TESTS / n) for n in names)


def test_there_are_files_to_check():
    assert unlimited_svg_test_files()


@pytest.mark.parametrize("blocked", ["torch", "safetensors"])
def test_the_unlimited_svg_test_files_collect_without_torch_or_safetensors(blocked):
    files = unlimited_svg_test_files()
    r = subprocess.run([sys.executable, "-c", CHILD, blocked, *files], capture_output=True, text=True, timeout=300, cwd=str(TESTS.parent))
    out = r.stdout + r.stderr
    assert "ERROR" not in out and "ModuleNotFoundError" not in out, out[-3000:]
    assert r.returncode in (0, 5), (r.returncode, out[-3000:])        # 5 is "nothing collected" when every file skips itself
