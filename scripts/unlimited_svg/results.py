# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The result-file rule for the check scripts that have no device to close (`check_server.py`, `check_encoder.py`, `measure_memory.py`).

An older result file at `--out` must never stand for a run that did not finish. So the script moves it aside before it does anything (to
`<out>.previous`, replacing an older `.previous`: the old result is evidence and is kept), and then every way the run can end writes a result:

  * a normal end writes the result and the exit code follows its verdict;
  * an exception writes `crash` (the traceback) and a failing verdict, and exits 2;
  * Ctrl-C and SIGTERM write `interrupted` and a failing verdict, and exit 130 and 143 (see `interrupts.py`);
  * a `SystemExit` raised inside the run writes a failing verdict too.

The heavy imports (torch, ttnn, PIL, tokenizers, safetensors) happen inside the recorded run in every script, never at the top of the file: an
ImportError at the top would end the script before the old file is moved and before any result is written
(`tests/test_unlimited_svg_import_failures.py` runs each script with a module blocked).

`hw_test.py`, `bench_decode.py` and `check_reuse.py` follow the same rule with a device to close in between; they keep their own code for it.
"""
import json
import traceback
from pathlib import Path

import interrupts


def move_aside(*paths) -> None:
    """Move each existing path (a file or a link) to `<name>.previous`. Exits with a message if it cannot, because a result that cannot be moved
    could still be taken for the new one. A path of None (an option that was not given) is skipped."""
    for path in paths:
        if not path:
            continue
        p = Path(path)
        if p.exists() or p.is_symlink():
            try:
                p.replace(p.with_name(p.name + ".previous"))
            except OSError as e:
                raise SystemExit(f"cannot move the existing {p} aside ({e}); move or remove it and run again") from None


def run_recorded(res: dict, body, out=None, indent=None) -> int:
    """Run `body()` (which fills `res` and returns an exit code), then write `res` to `out` and print it, whatever happened. Returns the exit code."""
    restore_sigterm = interrupts.terminate_as_interrupt()
    try:
        code = body()
    except KeyboardInterrupt as e:
        code = interrupts.record(res, e)
        res["verdict"] = {"pass": False, "why": [f"interrupted ({res['interrupted_by']})"]}
    except SystemExit as e:
        res["crash"] = f"SystemExit({e.code!r}) inside the run"
        res["verdict"] = {"pass": False, "why": ["the run ended with SystemExit"]}
        code = 2
    except Exception:  # noqa: BLE001 - the traceback goes into the result file
        res["crash"] = traceback.format_exc()
        res["verdict"] = {"pass": False, "why": ["crash"]}
        code = 2
    finally:
        restore_sigterm()
    text = json.dumps(res, indent=indent)
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)
    return code
