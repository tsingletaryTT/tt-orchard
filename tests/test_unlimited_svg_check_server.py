# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The start-up wait of `scripts/unlimited_svg/check_server.py`: a server thread that dies while starting must fail the check at once, with the
thread's own error, and a server that never starts must fail within the time given. No chip, no network, no real server."""
import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("torch", reason="torch is not installed (check_server imports it)")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "unlimited_svg"))
import check_server as C  # noqa: E402


class FakeServer:
    """What `uvicorn.Server` offers the check: `run()`, `started` and `should_exit`."""
    def __init__(self, run):
        self.started, self.should_exit, self._run = False, False, run

    def run(self):
        self._run(self)


def comes_up(s):
    s.started = True
    while not s.should_exit:
        time.sleep(0.01)


def test_a_server_that_comes_up_is_started_and_stops_on_request():
    st = C.ServerThread(FakeServer(comes_up))
    st.start(timeout=10)
    assert st.server.started and st.thread.is_alive()
    st.stop()
    assert not st.thread.is_alive() and st.error is None


def test_a_thread_that_dies_while_starting_fails_at_once_with_its_error():
    """Copilot, PR 913, round 2: the wait polled `server.started` for ever, so a server that died at start-up hung the check."""
    def dies(s):
        raise OSError("address already in use")

    st = C.ServerThread(FakeServer(dies))
    with pytest.raises(RuntimeError, match="address already in use") as e:
        st.start(timeout=30)                              # a generous bound: the error must come from the dead thread, not from the bound
    assert isinstance(e.value.__cause__, OSError) and not isinstance(e.value, TimeoutError)


def test_a_system_exit_in_the_thread_is_reported_too():
    def exits(s):
        raise SystemExit(1)                               # uvicorn calls sys.exit(1) when it cannot bind its port

    with pytest.raises(RuntimeError, match="SystemExit"):
        C.ServerThread(FakeServer(exits)).start(timeout=30)


def test_a_thread_that_returns_without_starting_is_reported():
    with pytest.raises(RuntimeError, match="exited before it started"):
        C.ServerThread(FakeServer(lambda s: None)).start(timeout=30)


def test_a_server_that_never_starts_fails_within_the_bound():
    release = threading.Event()
    st = C.ServerThread(FakeServer(lambda s: release.wait(20)))
    try:
        with pytest.raises(TimeoutError, match="did not start"):
            st.start(timeout=0.3)
    finally:
        release.set()
        st.thread.join(timeout=5)


# ---- the CPU stand-in follows the port's trace rules (the server now calls enable_trace and decode_static) --------------------------------

def _cpu_decoder():
    pytest.importorskip("safetensors", reason="safetensors is not installed (cpu_decoder imports mirror, which reads safetensors)")
    import cpu_decoder
    dec = object.__new__(cpu_decoder.CpuDecoder)            # no weights: only the call rules are under test
    dec.dtype, dec.max_len, dec.pos, dec.trace_live = None, 64, 0, False
    return cpu_decoder, dec


def test_the_cpu_decoder_refuses_a_traced_step_without_a_capture_and_a_prefill_drops_the_capture():
    import torch
    cpu_decoder, dec = _cpu_decoder()
    dec.pos = 5
    with pytest.raises(ValueError, match="enable_trace"):
        dec.decode_static(1, traced=True)
    dec.enable_trace()
    assert dec.trace_live and cpu_decoder.CpuDecoder.unusable is None
    dec.m = type("M", (), {"forward": lambda self, e, p: e, "logits": lambda self, h: torch.zeros(3)})()
    dec.dtype = torch.float32
    dec.prefill(torch.zeros(4, 2))
    assert not dec.trace_live                                # the prefill released it, as the port's does
    with pytest.raises(ValueError, match="enable_trace"):
        dec.decode_static(1, traced=True)
