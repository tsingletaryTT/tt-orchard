# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""How rolefit finds and reads the run logs (issue 855).

`python3 -m orchard.rolefit --logs DIR` once hung for over an hour because a named pipe called `pipe.jsonl` stood inside the logs
folder: opening a pipe for reading blocks until something opens the other end. The logs folder holds files that agents and tests wrote, so
the scan reads only regular files, opens nothing else, and says what it skipped.

A test that could hang runs in a child process with a timeout and a memory limit (tests/hostile_inputs.py, the repo's rule), so a
regression fails the test and does not stall the suite.
"""
import errno
import json
import os
import subprocess

import pytest

from fake_model import FakeModel, call, final
from hostile_inputs import run_limited
from orchard import boundedwalk, rolefit
from test_rolefit import log_line, write_log


def _pipe(root, rel):
    """A real named pipe. Only the test that runs in a limited child (below) uses one: a regression to blocking opens would stall a pytest process."""
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    os.mkfifo(path)
    return path


def _link(root, rel):
    """A link to nothing. The scan skips it without following it, as it skips a pipe, and a regression cannot make a test block on it (review of
    PR 881, round 3: the hostile-input rule in tests/hostile_inputs.py)."""
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(root / "does-not-exist")
    return path


def test_a_named_pipe_called_jsonl_is_skipped_and_counted_and_the_scan_finishes(tmp_path):
    write_log(tmp_path, "run-a/stages/1", [log_line(1), log_line(2)])
    _pipe(tmp_path, "leftover/log/pipe.jsonl")
    code = (f"import json\nfrom orchard import rolefit\n"
            f"scan = rolefit.scan_logs([{str(tmp_path)!r}])\n"
            f"print(json.dumps({{'turns': len(scan.turns), 'skipped': scan.skipped}}))\n")
    try:
        done = run_limited(code, timeout=20)
    except subprocess.TimeoutExpired:
        pytest.fail("the scan blocked on a named pipe")
    assert done.returncode == 0, done.stderr
    seen = json.loads(done.stdout)
    assert seen["turns"] == 2
    assert seen["skipped"] == ["leftover/log/pipe.jsonl"]


def test_a_link_called_jsonl_is_skipped_and_never_followed(tmp_path):
    real = write_log(tmp_path / "elsewhere", "run-z/stages/1", [log_line(1)])   # outside the scanned folder
    logs = tmp_path / "logs"
    write_log(logs, "run-a/stages/1", [log_line(1)])
    link = logs / "run-b" / "log" / "run-00001.jsonl"
    link.parent.mkdir(parents=True)
    link.symlink_to(real)
    scan = rolefit.scan_logs([logs])
    assert len(scan.turns) == 1, "only the regular file was read"
    assert scan.skipped == ["run-b/log/run-00001.jsonl"]


def test_only_files_named_jsonl_under_a_log_folder_count_as_skipped(tmp_path):
    write_log(tmp_path, "run-a/stages/1", [log_line(1)])
    _link(tmp_path, "run-a/stages/1/notes.fifo")      # not a log name: not counted
    _link(tmp_path, "run-a/other/pipe.jsonl")        # no `log` folder above it: not counted
    scan = rolefit.scan_logs([tmp_path])
    assert len(scan.turns) == 1 and scan.skipped == []


def test_the_skipped_list_keeps_the_count_and_only_the_first_few_names(tmp_path):
    write_log(tmp_path, "run-a/stages/1", [log_line(1)])
    for i in range(rolefit.SKIPPED_NAMES_SHOWN + 3):
        _link(tmp_path, f"p{i:02d}/log/x.jsonl")
    scan = rolefit.scan_logs([tmp_path])
    assert scan.skipped_count == rolefit.SKIPPED_NAMES_SHOWN + 3
    assert len(scan.skipped) == rolefit.SKIPPED_NAMES_SHOWN
    assert scan.summary()["skipped_count"] == scan.skipped_count


def test_a_walk_that_passes_its_entry_limit_stops_and_says_so_without_raising(tmp_path, monkeypatch):
    for i in range(6):
        write_log(tmp_path, f"run-{i}/stages/1", [log_line(1)])
    monkeypatch.setattr(rolefit, "LOG_WALK_ENTRIES", 5)
    scan = rolefit.scan_logs([tmp_path])
    assert scan.stopped and "more than 5 entries" in scan.stopped[0]
    assert scan.summary()["stopped"] == scan.stopped


def test_a_logs_folder_that_is_a_link_is_followed_because_the_operator_chose_it(tmp_path):
    real = tmp_path / "real"
    write_log(real, "run-a/stages/1", [log_line(1)])
    alias = tmp_path / "alias"
    alias.symlink_to(real)
    assert len(rolefit.scan_logs([alias]).turns) == 1


def test_a_missing_logs_folder_is_reported_as_not_found(tmp_path):
    scan = rolefit.scan_logs([tmp_path / "nope"])
    assert scan.turns == [] and scan.stopped and "nope" in scan.stopped[0]


def test_the_command_reports_the_skip_count_in_the_result_and_on_the_summary_line(tmp_path, capsys):
    write_log(tmp_path, "run-a/stages/1", [log_line(i) for i in range(1, 4)])
    _link(tmp_path, "leftover/log/link.jsonl")
    out = tmp_path / "result.json"
    with FakeModel(lambda r: call("shell", command="ls")) as server:
        rolefit.main(["--endpoint", server.endpoint, "--model", "fake", "--logs", str(tmp_path), "--out", str(out),
                      "--turns", "3", "--repeats", "1", "--sizes", "128"])
    res = json.loads(out.read_text())
    assert res["logs"]["skipped_count"] == 1 and res["logs"]["skipped"] == ["leftover/log/link.jsonl"]
    assert "skipped 1 log entry that is not a regular file" in capsys.readouterr().out


def test_a_folder_given_as_a_log_folder_itself_is_read(tmp_path):
    # `--logs run/stages/2/log` names the log folder directly: no `log` folder lies below it, and its files still count.
    log_dir = tmp_path / "run" / "stages" / "2" / "log"
    log_dir.mkdir(parents=True)
    (log_dir / "run-00001.jsonl").write_text(log_line(1) + "\n")
    assert len(rolefit.scan_logs([log_dir]).turns) == 1


@pytest.mark.parametrize("bad", ["a\0b", "x" * 5000, 42, None])
def test_a_folder_that_is_not_a_usable_path_is_reported_and_never_raises(bad):
    # Checklist item 1: a NUL byte, a name past the limit and a value that is not a path each become one named reason.
    scan = rolefit.scan_logs([bad])
    assert scan.turns == [] and len(scan.stopped) == 1


def test_a_log_folder_that_is_a_link_keeps_the_name_the_operator_gave_it(tmp_path):
    # Review of PR 881: `--logs .../log` where `log` links to a folder called `archive`. The resolved path has no `log` part, and the files in it were
    # ignored with no skipped or stopped reason. The operator-supplied name decides which files qualify; the resolved path is what is walked.
    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "run-00001.jsonl").write_text(log_line(1) + "\n")
    link = tmp_path / "log"
    link.symlink_to(archive)
    scan = rolefit.scan_logs([link])
    assert len(scan.turns) == 1 and scan.files_read == 1


def test_a_link_to_a_folder_with_no_log_name_anywhere_still_finds_nothing_and_says_nothing_is_wrong(tmp_path):
    # The rule itself is unchanged: with no `log` part in the supplied or the resolved path, a loose .jsonl is not a run log.
    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "run-00001.jsonl").write_text(log_line(1) + "\n")
    link = tmp_path / "alias"
    link.symlink_to(archive)
    assert rolefit.scan_logs([link]).turns == []


def test_a_link_to_a_log_folder_is_read_because_the_resolved_path_names_a_log_folder(tmp_path):
    # The other half of the rule: the supplied name (`alias`) has no `log` part, and the folder it resolves to does.
    target = tmp_path / "run" / "stages" / "2" / "log"
    target.mkdir(parents=True)
    (target / "run-00001.jsonl").write_text(log_line(1) + "\n")
    alias = tmp_path / "alias"
    alias.symlink_to(target)
    assert len(rolefit.scan_logs([alias]).turns) == 1


@pytest.mark.parametrize("code", [errno.ENOENT, errno.EACCES])
def test_an_os_error_during_the_walk_is_recorded_and_the_result_is_still_written(tmp_path, monkeypatch, code):
    # Review of PR 881, round 2: a log removed between `entry.is_file()` and `entry.stat()` raises a raw OSError out of the walk, and the command
    # exited without writing its result. The walk is made to raise what that race raises, after one file was read.
    write_log(tmp_path, "run-a/stages/1", [log_line(1)])
    real = boundedwalk.Walk

    class Racy(real):
        def __iter__(self):
            yield from real.__iter__(self)
            raise OSError(code, os.strerror(code), str(tmp_path / "private-name"))
    monkeypatch.setattr(boundedwalk, "Walk", Racy)
    scan = rolefit.scan_logs([tmp_path])
    assert len(scan.turns) == 1 and len(scan.stopped) == 1
    assert errno.errorcode[code] in scan.stopped[0]
    assert "private-name" not in scan.stopped[0], "only the errno name is kept; the exception's own path text is dropped"


def test_turns_that_were_not_selected_are_not_kept_alive_while_the_replay_runs(tmp_path, monkeypatch):
    # Review of PR 881, round 4: `main` kept the whole scan, with every turn of every log and its full prompt, referenced until it returned, so a
    # run of many logs held all of them in memory for the whole replay. Only the turns that were selected for the replay need to stay.
    import gc
    import weakref
    write_log(tmp_path, "run-a/stages/1", [log_line(i) for i in range(1, 7)])
    refs = []
    real_scan = rolefit.scan_logs

    def spy(dirs):
        scan = real_scan(dirs)
        refs.extend(weakref.ref(t) for t in scan.turns)
        return scan
    monkeypatch.setattr(rolefit, "scan_logs", spy)
    alive_at_replay = []

    def script(request):
        if request["messages"][0]["content"].startswith("What is 7 times 6"):
            return final("42")
        if "tools" in request and not alive_at_replay:
            gc.collect()
            alive_at_replay.append(sum(1 for r in refs if r() is not None))
        return call("shell", command="ls")
    out = tmp_path / "r.json"
    with FakeModel(script) as server:
        code = rolefit.main(["--endpoint", server.endpoint, "--model", "fake", "--logs", str(tmp_path), "--out", str(out),
                             "--turns", "2", "--repeats", "1", "--sizes", "128"])
    result = json.loads(out.read_text())
    # Review of PR 881, round 5: the run must take its intended path. With `final` not imported the canary callback raised, the canary failed and the
    # test still passed on the checks below, so the exit code and the verdict are asserted first.
    assert code == 0 and result["verdict"]["passed"] is True, result["canary"]
    assert len(refs) == 6 and alive_at_replay == [2], alive_at_replay          # 2 selected turns, 4 released
    assert result["logs"]["turns"] == 6, "the result still reports how many turns the logs held"


def test_releasing_the_turns_empties_the_list_and_keeps_the_count_in_the_summary(tmp_path):
    # The contract of `release_turns`: a summary taken after the release still says how many turns the logs held.
    write_log(tmp_path, "run-a/stages/1", [log_line(i) for i in range(1, 5)])
    scan = rolefit.scan_logs([tmp_path])
    assert len(scan.turns) == 4 and scan.turns_found == 4
    scan.release_turns()
    assert scan.turns == [] and scan.turns_found == 4 and scan.summary()["turns"] == 4


# ---- names that reach the terminal (review of PR 881, round 7) -----------------------------------------------------------------------
#
# Entries under the logs folder are named by agents and tests. The summary line prints some of those names, and a name can hold an escape
# sequence (redraw the screen, move the cursor), a newline (a second, invented line of output) or a right-to-left override (text that reads
# backwards). The JSON result keeps the raw name, which JSON escapes; only the printed line needs the names made printable.

EVIL = ["evil\x1b[2Jscreen.jsonl", "two\nlines.jsonl", "back\rspace.jsonl", "bell\x07.jsonl", "flip‮gnp.jsonl", "nul-ish\x7f.jsonl"]


def _only_printable(text):
    return all(c.isprintable() for c in text)


@pytest.mark.parametrize("raw, shown", [("plain-name.jsonl", "plain-name.jsonl"), ("a\x1bb", "a\\x1bb"), ("a\nb", "a\\x0ab"), ("a\rb", "a\\x0db"),
                                         ("‮", "\\u202e"), (" ", "\\u2028"), ("\x7f", "\\x7f"), ("\udc80", "\\udc80"),
                                         ("\U000e0001", "\\U000e0001"), ("emoji \U0001f600 ok", "emoji \U0001f600 ok"), ("a\\x1bb", "a\\\\x1bb"),
                                         ("naïve-ünï.jsonl", "naïve-ünï.jsonl")])
def test_printable_escapes_what_a_terminal_would_act_on_and_keeps_the_rest(raw, shown):
    assert rolefit.printable(raw) == shown


def test_printable_cuts_a_long_name_and_says_so():
    shown = rolefit.printable("n" * 500, limit=20)
    assert shown == "n" * 20 + "…" and _only_printable(shown)
    assert rolefit.printable("n" * 20, limit=20) == "n" * 20, "a name at the limit is not marked as cut"


@pytest.mark.parametrize("not_text", [None, 7, b"bytes", ["a"], {"a": 1}])
def test_printable_gives_nothing_for_a_value_that_is_not_text(not_text):
    assert rolefit.printable(not_text) == ""


def test_the_summary_part_for_skipped_entries_holds_no_control_character(tmp_path):
    write_log(tmp_path, "run-a/stages/1", [log_line(1)])
    for name in EVIL:
        _link(tmp_path, f"leftover/log/{name}")
    scan = rolefit.scan_logs([tmp_path])
    assert scan.skipped_count == len(EVIL)
    text = scan.describe()
    assert text and _only_printable(text) and "\n" not in text and "\x1b" not in text and "‮" not in text, repr(text)
    assert "\\x1b" in text, "the escape is shown, so the operator can see what the name held"


def test_the_summary_part_for_unreadable_files_and_stopped_walks_holds_no_control_character(tmp_path, monkeypatch):
    write_log(tmp_path, "run-a/stages/1", [log_line(1)])
    monkeypatch.setattr(rolefit, "LOG_MAX_BYTES", 1)                         # every real log file is now too large to read
    scan = rolefit.scan_logs([tmp_path, tmp_path / "gone\x1b[31mred\nline"])
    assert scan.unreadable_count == 1 and len(scan.stopped) == 1
    text = scan.describe()
    assert _only_printable(text) and "\n" not in text and "\x1b" not in text, repr(text)


def test_an_unreadable_file_with_a_hostile_name_is_shown_escaped(tmp_path, monkeypatch):
    path = tmp_path / "run-a" / "stages" / "1" / "log" / "evil\x1b[2J.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(log_line(1) + "\n")
    monkeypatch.setattr(rolefit, "LOG_MAX_BYTES", 1)
    text = rolefit.scan_logs([tmp_path]).describe()
    assert "\x1b" not in text and "evil\\x1b[2J.jsonl" in text


def test_the_command_prints_one_clean_line_for_a_hostile_name_and_keeps_the_raw_name_in_the_result(tmp_path, capsys):
    write_log(tmp_path, "run-a/stages/1", [log_line(i) for i in range(1, 4)])
    _link(tmp_path, "leftover/log/evil\x1b[2J\nFAKE LINE: role fit for fake: PASS.jsonl")
    out = tmp_path / "result.json"
    with FakeModel(lambda r: call("shell", command="ls")) as server:
        rolefit.main(["--endpoint", server.endpoint, "--model", "fake", "--logs", str(tmp_path), "--out", str(out),
                      "--turns", "3", "--repeats", "1", "--sizes", "128"])
    printed = capsys.readouterr().out
    assert printed.count("\n") == 1 and "\x1b" not in printed, repr(printed)       # one line, no invented second one
    assert "skipped 1 log entry that is not a regular file" in printed
    raw = json.loads(out.read_text())["logs"]["skipped"]
    assert raw == ["leftover/log/evil\x1b[2J\nFAKE LINE: role fit for fake: PASS.jsonl"], "the result keeps the name as it is"
