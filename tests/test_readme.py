# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The README is checked against the code it describes.

A reader with no other source follows README.md command by command, so these tests check what can
drift without anyone noticing:

(a) every `--flag` the README shows for `orchard.supervisor run` or `control` exists in the real
    argparse parser. The parser is built by calling the module's own `parse` with
    `ArgumentParser.parse_args` replaced, so nothing runs and no hardware is touched. Any other
    `--flag` in the README must belong to another command line in this repository (hardware
    check, park check, sizing; read the same way) or be listed in
    OTHER_TOOL_FLAGS with the external tool it belongs to, so a misspelt supervisor flag cannot
    hide in prose;
(b) every relative link points to a file or directory that exists, and every in-page anchor
    matches a heading;
(c) the README holds no absolute path under /home/ or /mnt/ and no email address, because it is
    written for people on other machines;
(d) the README names every stage 0 to 8, by the name the stage table in orchard/stages.py uses,
    and has a table row for each stage number.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pytest

from orchard import cli, hardware_check, operator_checks, park_check, rolefit, setup_machine, sizing, supervisor
from orchard.stages import STAGES

REPO = Path(__file__).resolve().parent.parent
README = REPO / "README.md"

# Flags of external tools the README shows, with the tool each belongs to. A flag here is not
# checked against any parser; keep the list short and name the tool.
OTHER_TOOL_FLAGS = {
    "--cache-dir": "hf download",
    "--ulimit": "docker run (the README names the option a package card advises: section 5.9ec)",
    "--collect-noc-traces": "python -m tracy (tt-metal's profiler front end; passed through by tt-orchard profile --noc-traces)",
    "--no-web-server":"python -m tracy (tt-metal's profiler front end; section 5.9ea shows the command tt-orchard profile builds)",
    "--delete": "rsync (named as something the command runner does not stop)",
    "--force": "gozer (the README says never to pass it)",
    "--help": "gozer reset --help",
    "--host-decoder": "pinned_generate.py in a staged audio package (section 5.9fb)",
    "--mode": "tt-toplike (each Machine view button starts it with one)",
    "--rotate": "tt-toplike (its kiosk rotation, one of the Machine views)",
    "--backend": "tt-toplike (the page always runs its sysfs backend)",
    "--owner-pid": "gozer acquire",
    "--tt-metal-dir": "tt-lang-setup-external-tt-metal (section 5.9a); tt-orchard ttlang-consistency has its own",
    "--extra-index-url": "uv pip install (section 5.9a)",
    "--out": "tt-model package-thin",
    "--version": "tt-model --version",
    "--catalog": "tt model search / tt-model search (the research catalog row)",
    "--cross-precision": "python -m orchard.audio_reference check",
    "--unmatched": "python -m orchard.audio_reference control",
    "--expect-src": "make_reference.py (the audio reference script)",
    "--prompt": "make_reference.py (the audio reference script)",
    "--duration": "make_reference.py (the audio reference script)",
    "--steps": "make_reference.py (the audio reference script)",
    "--cfg-scale": "make_reference.py (the audio reference script)",
    "--width": "scripts/tiny_qwen4/make_checkpoint.py (the tiny Qwen4 rehearsal checkpoint; tests/test_tiny_qwen4_width.py)",
    "--set": "scripts/tiny_qwen4/make_checkpoint.py (a width override)",
    "--max-gb": "scripts/tiny_qwen4/make_checkpoint.py (the size limit)",
    "--fraction": "scripts/hot_experts.py (the share of each layer's experts kept on the chips; tests/test_hot_experts_script.py)",
    "--count": "scripts/hot_experts.py (how many experts of each layer are kept on the chips)",
    "--shared": "scripts/hot_experts.py (one hot set for all layers)",
}

FLAG = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]*")


def _text() -> str:
    return README.read_text(encoding="utf-8")


class _Captured(Exception):
    """Raised in place of parsing, so the caller stops before it acts on any arguments."""


def _captured_parser(module, call) -> argparse.ArgumentParser:
    """The ArgumentParser on which `call` invokes parse_args. Nothing is parsed: parse_args is
    replaced by a function that records the parser and raises, so code after it never runs."""
    captured: list[argparse.ArgumentParser] = []

    def fake_parse_args(self, args=None, namespace=None):
        captured.append(self)
        raise _Captured

    mp = pytest.MonkeyPatch()
    mp.setattr(argparse.ArgumentParser, "parse_args", fake_parse_args)
    try:
        call(module)
    except _Captured:
        pass
    finally:
        mp.undo()
    assert captured, f"{module.__name__} built no parser"
    return captured[0]


def _option_strings(parser: argparse.ArgumentParser) -> set[str]:
    return {s for a in parser._actions for s in a.option_strings}


def _subparsers(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    return {}


def supervisor_flags() -> set[str]:
    """The flags of `python3 -m orchard.supervisor run`, `control` and `status`."""
    top = _captured_parser(supervisor, lambda m: m.parse([]))
    subs = _subparsers(top)
    assert set(subs) == {"run", "control", "status"}, sorted(subs)
    return _option_strings(subs["run"]) | _option_strings(subs["control"]) | _option_strings(subs["status"])


def other_repo_flags() -> set[str]:
    """The flags of the repository's other command lines (hardware check, park check, sizing)."""
    flags: set[str] = set()
    flags |= _option_strings(_captured_parser(hardware_check, lambda m: m.parse_args([])))
    flags |= _option_strings(_captured_parser(park_check, lambda m: m.parse_args([])))
    flags |= _option_strings(_captured_parser(sizing, lambda m: m.main([])))
    flags |= _option_strings(_captured_parser(operator_checks, lambda m: m.main([])))
    flags |= _option_strings(_captured_parser(rolefit, lambda m: m.main([])))
    flags |= _option_strings(_captured_parser(setup_machine, lambda m: m.main([])))
    flags |= tt_orchard_flags()
    from orchard import caches, suite_control
    flags |= _option_strings(caches.parser())
    flags |= _option_strings(suite_control._parser())      # its options come after a REMAINDER in the tt-orchard parser
    from orchard import drop_watch                           # the same: `drop-watch ACTION ...` passes its options on
    for action in drop_watch.parser()._actions:
        for sub in getattr(action, "choices", None) or {}:
            if hasattr(action.choices[sub], "_actions"):
                flags |= _option_strings(action.choices[sub])
    return flags


def tt_orchard_flags() -> set[str]:
    """The flags of `tt-orchard` and each of its subcommands, including a subcommand's own subcommands (`reported accept`)."""
    def walk(parser: argparse.ArgumentParser) -> set[str]:
        flags = _option_strings(parser)
        for sub in _subparsers(parser).values():
            flags |= walk(sub)
        return flags
    return walk(cli._parser())


def supervisor_shown_flags(text: str) -> set[str]:
    """Flags the README shows for the supervisor: every flag in a fenced block that runs
    orchard.supervisor, and the first column of each table row that starts with a flag."""
    shown: set[str] = set()
    for block in re.findall(r"```[^\n]*\n(.*?)```", text, flags=re.S):
        if "orchard.supervisor" in block:
            shown |= set(FLAG.findall(block))
    for row in re.findall(r"^\|\s*`(--[a-z][a-z0-9-]*)`\s*\|", text, flags=re.M):
        shown.add(row)
    return shown


# ---- (a) flags ------------------------------------------------------------------------------------

def test_the_readme_shows_supervisor_flags_at_all():
    # Without this, a README that dropped the run command would pass (a) with nothing to check.
    shown = supervisor_shown_flags(_text())
    assert {"--model", "--run-dir", "--tiers", "--coder-target"} <= shown


def test_every_supervisor_flag_the_readme_shows_exists():
    real = supervisor_flags()
    missing = sorted(supervisor_shown_flags(_text()) - real)
    assert not missing, f"README shows flags that orchard.supervisor does not have: {missing}"


def test_every_run_flag_has_a_row_in_the_readme_flag_table():
    # The reverse of the check above: a flag added to `run` must be explained to the reader.
    top = _captured_parser(supervisor, lambda m: m.parse([]))
    run = _option_strings(_subparsers(top)["run"]) - {"-h", "--help"}
    rows = set(re.findall(r"^\|\s*`(--[a-z][a-z0-9-]*)`\s*\|", _text(), flags=re.M))
    missing = sorted(run - rows)
    assert not missing, f"README's run flag table has no row for: {missing}"


def test_every_other_flag_in_the_readme_is_accounted_for():
    known = supervisor_flags() | other_repo_flags() | set(OTHER_TOOL_FLAGS)
    unknown = sorted(set(FLAG.findall(_text())) - known)
    assert not unknown, (f"README names flags that no parser here has and OTHER_TOOL_FLAGS does "
                         f"not list: {unknown}")


# ---- (b) links ------------------------------------------------------------------------------------

def _slug(heading: str) -> str:
    """GitHub's anchor for a heading: lower case, punctuation dropped, spaces to hyphens."""
    s = heading.strip().lower()
    s = re.sub(r"[^\w\- ]", "", s)
    return s.replace(" ", "-")


def test_every_relative_link_points_to_something_that_exists():
    broken = []
    for target in re.findall(r"\]\(([^)\s]+)\)", _text()):
        if re.match(r"[a-z][a-z0-9+.-]*:", target) or target.startswith("#"):
            continue                       # a URL, mailto, or an in-page anchor (checked below)
        path = target.split("#", 1)[0]
        if not (REPO / path).exists():
            broken.append(target)
    assert not broken, f"README links to paths that do not exist: {broken}"


def test_every_in_page_anchor_matches_a_heading():
    text = _text()
    anchors = {_slug(h) for h in re.findall(r"^#{1,6}\s+(.+)$", text, flags=re.M)}
    broken = [a for a in re.findall(r"\]\(#([^)]+)\)", text) if a not in anchors]
    assert not broken, f"README anchors with no matching heading: {broken}"


# ---- (c) nothing from one machine or one person -----------------------------------------------------

def test_no_absolute_home_or_mnt_path():
    hits = re.findall(r"/(?:home|mnt)/\S*", _text())
    assert not hits, f"README holds absolute paths from one machine: {hits}"


def test_no_email_address():
    hits = re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", _text())
    assert not hits, f"README holds email addresses: {hits}"


# ---- (d) stages -------------------------------------------------------------------------------------

def test_the_readme_names_every_stage():
    text = _text()
    lower = text.lower()
    assert [s.number for s in STAGES] == list(range(9))
    missing_names = [f"{s.number}: {s.name}" for s in STAGES if s.name.lower() not in lower]
    assert not missing_names, f"README does not name these stages as orchard/stages.py does: {missing_names}"
    missing_rows = [n for n in range(9) if not re.search(rf"^\|\s*{n}\s*\|", text, flags=re.M)]
    assert not missing_rows, f"README has no table row for stages {missing_rows}"


def test_every_flag_of_the_tt_orchard_command_is_in_the_readme():
    missing = sorted(f for f in tt_orchard_flags() if f not in ("-h", "--help") and f"`{f}`" not in _text()
                     and f" {f}" not in _text() and f"[{f}" not in _text())
    assert not missing, f"the README does not mention these tt-orchard flags: {missing}"


# ---- the tt-lang pair: README and site agree with orchard/ttlang_pin.py ---------------------------------------

def test_the_readme_gives_the_pair_commands_from_the_pin_record():
    from orchard import ttlang_pin
    text = _text()
    assert f"tt-lang-light=={ttlang_pin.WHEEL_VERSION}" in text and ttlang_pin.WHEEL_INDEX in text
    assert "tt-lang-setup-external-tt-metal" in text and ttlang_pin.TT_METAL_REF[:7] in text
    assert "(x + g - 1) // g" in text and "atom_rules.py" in text and "safetensors" in text


def test_the_readme_and_the_site_link_the_granite_run_log_that_is_on_main():
    log = "docs/run-logs/2026-10-28-granite-mamba2-real-port.md"
    assert (REPO / log).is_file()
    assert f"({log})" in _text()
    assert log in (REPO / "site" / "index.html").read_text(encoding="utf-8")
