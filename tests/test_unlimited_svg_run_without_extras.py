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


def run_blocking(blocked: str, files, env=None):
    r = subprocess.run([sys.executable, "-c", CHILD, blocked, *files], capture_output=True, text=True, timeout=900, cwd=str(TESTS.parent), env=env)
    return r, r.stdout + r.stderr


# A skip is allowed only when its reason says a feature is missing. The words below are the whole list; a reason that matches none of them fails the guard.
SKIP_REASON = re.compile(r"(installed|not importable|could not import|No module|needs|requires|missing|not available)")


def unknown_skips(out: str):
    """The SKIPPED lines of a `pytest -rs` report whose reason is not one of the known ones."""
    return [line for line in out.splitlines() if line.startswith("SKIPPED") and not SKIP_REASON.search(line)]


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
    assert unknown_skips(out) == [], unknown_skips(out)


def test_the_skip_check_accepts_the_known_reasons_and_rejects_an_unknown_one():
    """The whitelist stays strict: a skip whose reason names nothing known fails the guard."""
    known = ["SKIPPED [1] tests/x.py:3: could not import 'PIL': No module named 'PIL'", "SKIPPED [1] tests/x.py:9: resident-peak reset not available here"]
    assert unknown_skips("\n".join(known)) == []
    odd = "SKIPPED [1] tests/x.py:5: skipped because it is Tuesday"
    assert unknown_skips("\n".join([*known, odd])) == [odd]
    # Round 6: the platform skip of the memory test has one exact wording; a skip that only mentions the resident peak is not that skip.
    peak_only = "SKIPPED [1] tests/x.py:7: the resident peak looked odd"
    assert unknown_skips(peak_only) == [peak_only]
    assert unknown_skips("SKIPPED [1] tests/x.py:7: resident-peak reset not available here (/proc/self/clear_refs cannot be written: x)") == []
    assert unknown_skips("tests/x.py::test_a SKIPPED (unrelated) in the middle of a line") == []   # only report lines that start with SKIPPED count


def test_the_memory_test_skips_with_a_reason_the_guard_knows_when_the_resident_peak_cannot_be_reset():
    """Review of PR 913, round 5. On a container, a non-Linux host or a read-only /proc the memory test cannot reset the resident peak and skips. The guard
    must accept that skip. The child is pointed, through UNLIMITED_SVG_TEST_CLEAR_REFS, at a file that cannot be written."""
    import os
    pytest.importorskip("torch")                   # without torch or PIL the encoder test file skips whole, and there is no memory test to point at the override
    pytest.importorskip("PIL")
    env = dict(os.environ, UNLIMITED_SVG_TEST_CLEAR_REFS="/proc/self/no-such-directory/clear_refs")
    r, out = run_blocking("tt_kernel", [str(TESTS / "test_unlimited_svg_encoder.py"), "-k", "largest_allowed_image"], env=env)
    assert r.returncode in (0, 5), (r.returncode, out[-2500:])
    skips = [line for line in out.splitlines() if line.startswith("SKIPPED")]
    assert len(skips) == 1 and "clear_refs" in skips[0], out[-2500:]       # it skipped (the override took effect) and did not pass or fail
    assert unknown_skips(out) == [], unknown_skips(out)
