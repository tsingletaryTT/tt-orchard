# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Ctrl-C and SIGTERM as one kind of interruption, for the chip scripts (`hw_test.py`, `bench_decode.py`, `check_reuse.py`).

Without this, Ctrl-C leaves the script's `finally` block to write whatever the run had so far, and a plain SIGTERM ends the process with no result
file at all. A partial result must never read as a finished one, so each script catches `KeyboardInterrupt`, records `interrupted: true` and who
sent it, fails the verdict, writes the file and exits non-zero (130 for Ctrl-C, 143 for SIGTERM, the shell's usual values).
"""
import signal
import traceback


class Terminated(KeyboardInterrupt):
    """SIGTERM, raised in the main thread as an interrupt so the script's cleanup and result writing run."""


def _raise_terminated(signum, frame):
    raise Terminated()


def terminate_as_interrupt():
    """Make SIGTERM raise `Terminated`. Returns a function that puts the previous handler back (call it in a `finally`).
    Outside the main thread a handler cannot be installed; the previous behaviour is kept and the returned function does nothing."""
    try:
        previous = signal.signal(signal.SIGTERM, _raise_terminated)
    except ValueError:
        return lambda: None
    return lambda: signal.signal(signal.SIGTERM, previous)


def record(res, exc):
    """Write the interruption into the result dict and return the exit status to use."""
    term = isinstance(exc, Terminated)
    res["interrupted"] = True
    res["interrupted_by"] = "SIGTERM" if term else "SIGINT"
    res["interrupt_traceback"] = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    return 143 if term else 130
