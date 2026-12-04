# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Collecting the Unlimited-SVG test files must not fail on a machine without torch or without safetensors (neither is a project dependency).

A test file that imports a script which imports torch, with no `pytest.importorskip("torch")` before it, raises ModuleNotFoundError at collection
and stops the whole run. This test collects those files in a child process in which `import torch` fails, and requires that nothing errors.
The child blocks torch with an import hook, so the check does not depend on what the shared environment has installed.
"""
import re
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


SCRIPTS = TESTS.parent / "scripts" / "unlimited_svg"


def script_modules():
    """The module names in scripts/unlimited_svg (mirror, ttnn_port, fake_ttnn, hw_test, bench_decode, ...), which import torch."""
    return sorted(p.stem for p in SCRIPTS.glob("*.py"))


def unlimited_svg_test_files(tests_dir=TESTS):
    """Every test file that can reach those scripts: named for them, or mentioning scripts/unlimited_svg, or importing one of their modules.
    A file with an ordinary name that imports `fake_ttnn` is caught by the last two rules."""
    mods = "|".join(map(re.escape, script_modules()))
    imports = re.compile(rf"^\s*(?:import|from)\s+(?:{mods})\b", re.M)
    found = set()
    for p in tests_dir.glob("test_*.py"):
        if p.name == Path(__file__).name:
            continue
        text = p.read_text(errors="replace")
        if "unlimited_svg" in p.name or "unlimited_svg" in text or imports.search(text):
            found.add(str(p))
    return sorted(found)


def collect_with_blocked(blocked, files):
    r = subprocess.run([sys.executable, "-c", CHILD, blocked, *files], capture_output=True, text=True, timeout=300, cwd=str(TESTS.parent))
    return r.returncode, r.stdout + r.stderr


def test_there_are_files_to_check():
    names = {Path(f).name for f in unlimited_svg_test_files()}
    assert {"test_unlimited_svg_port.py", "test_unlimited_svg_trace.py", "test_unlimited_svg_bench.py", "test_unlimited_svg_hw_verdict.py"} <= names


def test_files_with_ordinary_names_are_found_by_what_they_import(tmp_path):
    (tmp_path / "test_plain_name.py").write_text("import fake_ttnn\n")
    (tmp_path / "test_by_path.py").write_text("P = 'scripts/unlimited_svg/x.py'\n")
    (tmp_path / "test_unrelated.py").write_text("import json\n")
    found = {Path(f).name for f in unlimited_svg_test_files(tmp_path)}
    assert found == {"test_plain_name.py", "test_by_path.py"}


def test_the_guard_fails_on_an_unguarded_file_with_an_ordinary_name_and_passes_on_a_guarded_one(tmp_path):
    """The collection check must be able to fail: an ordinary-named file that imports a torch-using script with no skip errors without torch."""
    bad = tmp_path / "test_plain_name.py"
    bad.write_text("import sys\nsys.path.insert(0, %r)\nimport mirror\n\ndef test_x():\n    pass\n" % str(SCRIPTS))
    rc, out = collect_with_blocked("torch", [str(bad)])
    assert rc != 0 and "ERROR" in out, out[-1500:]
    good = tmp_path / "test_plain_name_guarded.py"
    good.write_text("import sys\nimport pytest\npytest.importorskip('torch')\nsys.path.insert(0, %r)\nimport mirror\n\ndef test_x():\n    pass\n" % str(SCRIPTS))
    rc, out = collect_with_blocked("torch", [str(good)])
    assert "ERROR" not in out and rc in (0, 5), out[-1500:]


@pytest.mark.parametrize("blocked", ["torch", "safetensors"])
def test_the_unlimited_svg_test_files_collect_without_torch_or_safetensors(blocked):
    files = unlimited_svg_test_files()
    rc, out = collect_with_blocked(blocked, files)
    assert "ERROR" not in out and "ModuleNotFoundError" not in out, out[-3000:]
    assert rc in (0, 5), (rc, out[-3000:])        # 5 is "nothing collected" when every file skips itself
