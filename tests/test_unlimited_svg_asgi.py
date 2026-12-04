# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The Unlimited-SVG ASGI front end (pkgsrc/server/unlimited_svg_asgi.py) against stand-ins. No chip, no real weights, no network.

The decoder is a scripted stand-in (or, in the last test, the real port on the torch stand-in for ttnn, `scripts/unlimited_svg/fake_ttnn.py`), and
the host encoder is a stub that records the image it was given. The image path is real: data URLs, base64, PIL, header checks and limits all run.
What this does not show: that the real encoder and the chip decoder give the right SVG. `scripts/unlimited_svg/check_encoder.py` and the chip run do.
"""
import asyncio
import base64
import functools
import importlib.util
import io
import json
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
PIL = pytest.importorskip("PIL")
tokenizers = pytest.importorskip("tokenizers")
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("unlimited_svg_asgi_under_test", ROOT / "pkgsrc" / "server" / "unlimited_svg_asgi.py")
S = importlib.util.module_from_spec(SPEC)
sys.modules["unlimited_svg_asgi_under_test"] = S
SPEC.loader.exec_module(S)

EOS = 300
VOCAB = 301
LIMITS = {"max_image_bytes": 1 << 20, "max_pixels": 4_000_000, "max_side": 5000, "max_tokens": 64}


def byte_tokenizer():
    """A byte-level tokenizer with one token per byte (ids 0 to 255), so that a multi-byte character spans several tokens."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    tok = Tokenizer(models.BPE({c: i for i, c in enumerate(sorted(alphabet))}, [], unk_token=None))
    tok.pre_tokenizer, tok.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    return tok


def png(size=(8, 6), mode="RGB", color=(200, 30, 30)):
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, "PNG")
    return buf.getvalue()


def data_url(raw, mime="image/png"):
    return f"data:{mime};base64," + base64.b64encode(raw).decode()


def message(url, text=None):
    parts = ([{"type": "text", "text": text}] if text else []) + [{"type": "image_url", "image_url": {"url": url}}]
    return [{"role": "user", "content": parts}]


class Script:
    """A decoder stand-in that emits a fixed list of token ids, then the end token. Records what it was asked."""

    def __init__(self, ids, bad_logits_at=None):
        self.ids, self.bad_at = list(ids), bad_logits_at
        self.resets = self.prefills = 0
        self.fed = []
        self.prefill_shapes = []
        self.calls = []                          # every call the server made, in order: "reset", "prefill", "enable_trace", "decode_static(traced)"
        self.unusable = None                     # the port's own attribute: a reason string once a trace failure could not be recovered from

    def _logits(self, i):
        x = torch.zeros(VOCAB)
        x[self.ids[i] if i < len(self.ids) else EOS] = 5.0
        if self.bad_at == i:
            x[7] = float("nan")
        return x

    def reset(self):
        self.resets += 1
        self.fed = []
        self.calls.append("reset")

    def prefill(self, embeds):
        self.prefills += 1
        self.prefill_shapes.append(tuple(embeds.shape))
        self.calls.append("prefill")
        self.trace_live = False                  # like the port: a prefill drops the trace
        return self._logits(0)

    def enable_trace(self):
        self.calls.append("enable_trace")
        self.trace_live = True

    def decode_static(self, token, traced=False):
        """The only decode call the server may make (the port's `decode` is the legacy host-router path, which the server no longer uses)."""
        self.calls.append(f"decode_static({'traced' if traced else 'eager'})")
        if traced and not getattr(self, "trace_live", False):
            raise ValueError("no complete trace: call enable_trace()")        # the port's own refusal
        self.fed.append(token)
        return self._logits(len(self.fed))


class StubEncoder:
    def __init__(self, rows=1060, boom=False, delay=0.0):
        self.rows, self.boom, self.delay, self.seen = rows, boom, delay, []

    def embeds(self, image):
        self.seen.append((image.size, image.mode))
        if self.delay:
            time.sleep(self.delay)
        if self.boom:
            raise RuntimeError("encoder exploded")
        return torch.zeros(self.rows, 8, dtype=torch.bfloat16)


@pytest.fixture()
def server(monkeypatch):
    tok = byte_tokenizer()
    svg = '<svg xmlns="http://www.w3.org/2000/svg"><circle r="5"/></svg>'
    dec = Script(tok.encode(svg).ids)
    S.STATE.clear()
    S.STATE.update(tok=tok, eos={EOS}, max_len=4096, limits=dict(LIMITS), encoder=StubEncoder(), decoder=dec)
    assert S.LOCK.acquire(blocking=False)
    S.LOCK.release()
    yield type("Srv", (), {"tok": tok, "svg": svg, "dec": dec, "enc": S.STATE["encoder"]})
    S.STATE.clear()
    if not S.LOCK.acquire(blocking=False):
        S.LOCK.release()
        raise AssertionError("a test left the single request slot taken")
    S.LOCK.release()


def drive(method, path, body=None, *, chunks=None, disconnect_after=None, limit_wait=10, headers=(), open_ended=False):
    """Call the ASGI app once. Returns (status, headers dict, body bytes). `chunks` sends the body in pieces. `disconnect_after` seconds later the client leaves. `headers` are raw (name, value) pairs; `open_ended` leaves the body unfinished (the client
    stops sending without leaving)."""
    sent, inbox = [], asyncio.Queue()
    consumed = {"bytes": 0}

    async def receive():
        msg = await inbox.get()
        consumed["bytes"] += len(msg.get("body", b""))
        return msg

    async def send(msg):
        sent.append(msg)

    async def go():
        raw = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
        pieces = chunks if chunks is not None else [raw or b""]
        for i, p in enumerate(pieces):
            await inbox.put({"type": "http.request", "body": p, "more_body": open_ended or i < len(pieces) - 1})
        task = asyncio.ensure_future(S.app({"type": "http", "method": method, "path": path, "headers": list(headers)}, receive, send))
        if disconnect_after is not None:
            await asyncio.sleep(disconnect_after)
            await inbox.put({"type": "http.disconnect"})
        await asyncio.wait_for(task, timeout=limit_wait)

    asyncio.run(go())
    start = next((m for m in sent if m["type"] == "http.response.start"), None)
    out = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    drive.consumed = consumed["bytes"]
    return (start["status"] if start else None), ({k.decode(): v.decode() for k, v in start["headers"]} if start else {}), out


def chat(srv_body, **kw):
    status, headers, out = drive("POST", "/v1/chat/completions", srv_body, **kw)
    return status, headers, (json.loads(out) if out.startswith(b"{") else out)


def ask(url=None, text=None, **fields):
    return {"messages": message(data_url(png()) if url is None else url, text), **fields}


# ---- routes ----------------------------------------------------------------------------------------------------------------

def test_health_models_and_unknown_routes(server):
    s, _, b = drive("GET", "/health")
    assert s == 200 and json.loads(b)["status"] == "ok" and json.loads(b)["context"] == 4096
    s, _, b = drive("GET", "/v1/models")
    assert s == 200 and json.loads(b)["data"][0]["id"] == "baidu/Unlimited-SVG"
    assert drive("GET", "/nope")[0] == 404
    assert drive("GET", "/v1/chat/completions")[0] == 404
    assert drive("POST", "/v1/completions", b"{}")[0] == 404


# ---- the happy path --------------------------------------------------------------------------------------------------------

def test_an_image_gives_the_svg_text(server):
    s, _, r = chat(ask(text="describe it", temperature=0.7, seed=3, return_token_ids=True))
    assert s == 200
    ch = r["choices"][0]
    assert ch["message"] == {"role": "assistant", "content": server.svg} and ch["finish_reason"] == "stop"
    assert ch["token_ids"] == server.tok.encode(server.svg).ids
    assert r["usage"] == {"prompt_tokens": 1060, "completion_tokens": len(ch["token_ids"]), "total_tokens": 1060 + len(ch["token_ids"])}
    assert any("greedy" in n for n in r["notes"]) and any("text" in n for n in r["notes"])
    assert server.enc.seen == [((8, 6), "RGB")] and server.dec.resets == 1 and server.dec.prefills == 1
    assert server.dec.prefill_shapes == [(1060, 8)]


def test_the_reply_reports_the_time_the_host_took_to_prepare_the_image(server):
    S.STATE["encoder"] = StubEncoder(delay=0.3)
    s, _, r = chat(ask())
    assert s == 200 and 0.3 <= r["timings"]["encode_s"] < 10 and r["timings"]["prefill_s"] >= 0


def test_each_generated_token_is_fed_back_in_order(server):
    ids = server.tok.encode(server.svg).ids
    chat(ask())
    assert server.dec.fed == ids              # the end token is chosen after the last feed, so every id goes back in once and in order


def test_max_tokens_cuts_the_text_and_says_length_without_a_wasted_step(server):
    ids = server.tok.encode(server.svg).ids
    s, _, r = chat(ask(max_tokens=3, return_token_ids=True))
    assert s == 200 and r["choices"][0]["finish_reason"] == "length" and r["choices"][0]["token_ids"] == ids[:3]
    assert r["choices"][0]["message"]["content"] == server.svg[:3]
    assert server.dec.fed == ids[:2]          # no decode call for a token that would not be used


def test_the_context_limit_also_cuts_the_text(server):
    S.STATE["max_len"] = 1062                 # 1060 prompt rows leave room for two tokens
    s, _, r = chat(ask(return_token_ids=True))
    assert s == 200 and r["choices"][0]["finish_reason"] == "length" and len(r["choices"][0]["token_ids"]) == 2


def test_a_prompt_that_fills_the_context_is_a_400_and_nothing_runs(server):
    S.STATE["max_len"] = 1060
    s, _, r = chat(ask())
    assert s == 400 and "context limit" in r["error"]["message"] and server.dec.prefills == 0


def test_a_multibyte_character_split_across_tokens_is_never_cut_in_half(server):
    text = "<svg><text>café € \U0001f600</text></svg>"
    server.dec.ids = server.tok.encode(text).ids
    s, _, r = chat(ask())
    assert r["choices"][0]["message"]["content"] == text and "�" not in r["choices"][0]["message"]["content"]
    status, _, raw = drive("POST", "/v1/chat/completions", ask(stream=True))
    events = [json.loads(e[6:]) for e in raw.decode().split("\n\n") if e.startswith("data: {")]
    pieces = [e["choices"][0]["delta"].get("content", "") for e in events]
    assert status == 200 and "".join(pieces) == text and all("�" not in p for p in pieces)
    assert len([p for p in pieces if p]) < len(server.dec.ids)                     # the bytes of one character were joined into one piece


def test_the_stream_has_a_role_chunk_content_chunks_a_finish_chunk_and_done(server):
    s, h, raw = drive("POST", "/v1/chat/completions", ask(stream=True))
    assert s == 200 and h["content-type"] == "text/event-stream"
    text = raw.decode()
    assert text.endswith("data: [DONE]\n\n")
    events = [json.loads(e[6:]) for e in text.split("\n\n") if e.startswith("data: {")]
    assert events[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert "".join(e["choices"][0]["delta"].get("content", "") for e in events) == server.svg
    assert events[-1]["choices"][0] == {"index": 0, "delta": {}, "finish_reason": "stop"}


# ---- admission comes before the body: a busy server reads nothing ----------------------------------------------------------------

def slot_is_free():
    got = S.LOCK.acquire(blocking=False)
    if got:
        S.LOCK.release()
    return got


def test_a_busy_server_refuses_before_it_reads_any_of_the_body(server):
    """Copilot, PR 913: the busy check ran after the whole body was buffered, so many concurrent uploads could each hold a body in memory."""
    assert S.LOCK.acquire(blocking=False)                         # another request is running
    try:
        s, h, _ = drive("POST", "/v1/chat/completions", chunks=[b"x" * 10_000] * 5)
        assert s == 503 and h["retry-after"] == "5" and drive.consumed == 0
    finally:
        S.LOCK.release()
    assert server.dec.prefills == 0


def test_a_declared_length_over_the_limit_is_refused_before_any_body_is_read(server):
    limit = S.max_body_bytes()
    s, _, r = drive("POST", "/v1/chat/completions", chunks=[b"{}"], headers=[(b"content-length", str(limit + 1).encode())])
    assert s == 413 and drive.consumed == 0 and slot_is_free()
    s, _, _ = drive("POST", "/v1/chat/completions", ask(), headers=[(b"content-length", str(limit).encode())])      # at the limit: read, and answered
    assert s == 200


@pytest.mark.parametrize("value", [b"abc", b"-1", b"1e3", b" ", b"10 20", b"\xff", b"9" * 40])
def test_an_unusable_content_length_is_a_400_and_nothing_is_read(server, value):
    s, _, _ = drive("POST", "/v1/chat/completions", chunks=[b"{}"], headers=[(b"content-length", value)])
    assert s in (400, 413) and drive.consumed == 0 and slot_is_free()


def test_the_slot_is_free_after_every_way_a_body_can_be_refused(server):
    S.STATE["limits"]["max_image_bytes"] = 3000
    assert drive("POST", "/v1/chat/completions", chunks=[b"x" * 10_000] * 50)[0] == 413 and slot_is_free()      # too large while reading
    assert drive("POST", "/v1/chat/completions", b"")[0] == 400 and slot_is_free()                          # empty
    assert drive("POST", "/v1/chat/completions", b"not json")[0] == 400 and slot_is_free()                  # not JSON
    assert drive("POST", "/v1/chat/completions", {"messages": []})[0] == 400 and slot_is_free()             # a request the validator refuses
    drive("POST", "/v1/chat/completions", chunks=[b'{"messages'], open_ended=True, disconnect_after=0.2)      # the client leaves mid-body
    assert slot_is_free() and server.dec.prefills == 0


def test_a_body_that_stops_arriving_gets_408_and_frees_the_slot(server, monkeypatch):
    monkeypatch.setattr(S, "BODY_READ_TIMEOUT_S", 0.3)
    s, _, _ = drive("POST", "/v1/chat/completions", chunks=[b'{"messages'], open_ended=True)
    assert s == 408 and slot_is_free()
    assert chat(ask())[0] == 200                                   # and the server still serves


def test_a_slow_upload_holds_the_slot_so_a_second_request_is_refused_at_once(server, monkeypatch):
    """The slot is taken at admission, before the body is read, so a request still uploading holds the slot."""
    monkeypatch.setattr(S, "BODY_READ_TIMEOUT_S", 5)
    t = threading.Thread(target=lambda: drive("POST", "/v1/chat/completions", chunks=[b'{"messages'], open_ended=True, disconnect_after=1.0))
    t.start()
    time.sleep(0.4)
    s, h, _ = drive("POST", "/v1/chat/completions", chunks=[b"{}"])
    t.join(timeout=10)
    assert s == 503 and slot_is_free()                              # (drive.consumed is shared with the other thread here, so it is not read)


# ---- streaming: include_usage and the notes --------------------------------------------------------------------------------------

def sse_events(raw):
    return [json.loads(e[6:]) for e in raw.decode().split("\n\n") if e.startswith("data: {")]


def test_a_stream_gives_usage_in_a_last_chunk_when_asked(server):
    s, _, raw = drive("POST", "/v1/chat/completions", ask(stream=True, stream_options={"include_usage": True}))
    ev = sse_events(raw)
    n_out = len(server.tok.encode(server.svg).ids)
    assert s == 200 and raw.decode().endswith("data: [DONE]\n\n")
    assert ev[-1]["choices"] == [] and ev[-1]["usage"] == {"prompt_tokens": 1060, "completion_tokens": n_out, "total_tokens": 1060 + n_out}
    assert ev[-2]["choices"][0]["finish_reason"] == "stop"                         # the usage chunk follows the finish chunk
    assert all("usage" not in e for e in ev[:-1])


@pytest.mark.parametrize("opts", [None, {}, {"include_usage": False}])
def test_a_stream_has_no_usage_chunk_unless_asked(server, opts):
    body = ask(stream=True) if opts is None else ask(stream=True, stream_options=opts)
    s, _, raw = drive("POST", "/v1/chat/completions", body)
    assert s == 200 and all("usage" not in e for e in sse_events(raw)) and sse_events(raw)[-1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("opts", [{"include_usage": "yes"}, {"include_usage": 1}, {"include_usage": None}, {"continuous_usage_stats": True}, {"x": 1}])
def test_stream_options_are_checked(server, opts):
    s, _, r = chat(ask(stream=True, stream_options=opts))
    assert s == 400 and server.dec.prefills == 0


def test_stream_options_without_a_stream_are_refused(server):
    s, _, r = chat(ask(stream_options={"include_usage": True}))
    assert s == 400 and "stream" in r["error"]["message"]


def test_the_first_stream_event_carries_the_notes_like_a_plain_reply(server):
    s, _, raw = drive("POST", "/v1/chat/completions", ask(text="describe it", temperature=0.7, stream=True))
    ev = sse_events(raw)
    assert s == 200 and ev[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert any("greedy" in n for n in ev[0]["notes"]) and any("text" in n for n in ev[0]["notes"])
    assert all("notes" not in e for e in ev[1:])
    s, _, raw = drive("POST", "/v1/chat/completions", ask(stream=True))
    assert "notes" not in sse_events(raw)[0]                                      # no notes, no key


# ---- the request body is gathered without copying it again for every chunk -------------------------------------------------------

class _CountedBytes(bytes):
    """A chunk that notices when it is added to another bytes object (`body += chunk` copies the whole buffer each time)."""
    adds = []

    def __radd__(self, other):
        _CountedBytes.adds.append(len(other))
        return bytes.__add__(other, bytes(self))

    def __add__(self, other):
        _CountedBytes.adds.append(len(self))
        return bytes.__add__(bytes(self), other)


def _read(chunks, limit):
    inbox = [{"type": "http.request", "body": c, "more_body": i < len(chunks) - 1} for i, c in enumerate(chunks)]

    async def receive():
        return inbox.pop(0)

    return asyncio.run(S._read_body(receive, limit))


def test_the_body_is_not_built_by_repeated_concatenation():
    """Copilot, PR 913, round 2: `body += chunk` copies everything read so far for each chunk, so a body of n chunks costs n squared."""
    _CountedBytes.adds.clear()
    chunks = [_CountedBytes(bytes([65 + i % 26]) * 100) for i in range(300)]
    body, why = _read(chunks, 1 << 20)
    assert why is None and body == b"".join(bytes(c) for c in chunks) and type(body) is bytes
    assert _CountedBytes.adds == []


def test_the_body_cap_is_still_checked_for_every_chunk():
    chunks = [b"x" * 100] * 50
    body, why = _read(chunks, 1000)
    assert body is None and why == "too large"
    seen = []

    async def receive():                        # counts how many chunks are taken from the client before the refusal
        seen.append(1)
        return {"type": "http.request", "body": b"x" * 100, "more_body": True}

    assert asyncio.run(S._read_body(receive, 1000)) == (None, "too large") and len(seen) == 11
    assert _read([b"x" * 500, b"y" * 500], 1000) == (b"x" * 500 + b"y" * 500, None)             # exactly at the cap is accepted
    assert _read([b""], 10) == (None, "empty") and _read([b"ab", b"", b"cd"], 10) == (b"abcd", None)


# ---- streaming: the generated token ids ---------------------------------------------------------------------------------------------

def test_a_stream_carries_the_token_ids_in_its_chunks_when_asked(server):
    """The request field `return_token_ids` is accepted for a plain reply and for a stream; the ids of the stream add up to the plain reply's."""
    s, _, plain = chat(ask(return_token_ids=True))
    want = plain["choices"][0]["token_ids"]
    assert not [k for k in plain["timings"] if k.startswith("_")]                       # the live id list is not part of the reply
    s2, _, raw = drive("POST", "/v1/chat/completions", ask(stream=True, return_token_ids=True))
    ev = sse_events(raw)
    got = [i for e in ev for ch in e["choices"] for i in ch.get("token_ids", [])]
    assert s == s2 == 200 and got == want == server.tok.encode(server.svg).ids
    content = [e for e in ev if e["choices"] and e["choices"][0]["delta"].get("content")]
    assert content and all(e["choices"][0]["token_ids"] for e in content)                  # a chunk with text names the tokens behind it
    assert "token_ids" in ev[-1]["choices"][0] and ev[-1]["choices"][0]["finish_reason"] == "stop"
    assert "token_ids" not in ev[0]["choices"][0]                                          # the role chunk has no tokens


def test_stream_token_ids_cover_tokens_that_gave_no_text_yet(server):
    text = "<svg>\u20ac</svg>"                                               # the euro sign is three byte tokens and gives text only after the third
    server.dec.ids = server.tok.encode(text).ids
    s, _, raw = drive("POST", "/v1/chat/completions", ask(stream=True, return_token_ids=True))
    ev = sse_events(raw)
    assert [i for e in ev for ch in e["choices"] for i in ch.get("token_ids", [])] == server.dec.ids
    assert "".join(e["choices"][0]["delta"].get("content", "") for e in ev if e["choices"]) == text


def test_a_stream_has_no_token_ids_unless_asked(server):
    s, _, raw = drive("POST", "/v1/chat/completions", ask(stream=True))
    assert all("token_ids" not in ch for e in sse_events(raw) for ch in e["choices"])
    s, _, raw = drive("POST", "/v1/chat/completions", ask(stream=True, return_token_ids=False))
    assert all("token_ids" not in ch for e in sse_events(raw) for ch in e["choices"])


# ---- cancelling a request (the task is cancelled, as a server does on shutdown or a dropped connection) ---------------------------------

def run_in_own_loop(make_coro, timeout=25):
    """Run a coroutine on its own event loop in a thread, and fail instead of hanging when it does not finish (a cleanup that waits for ever
    cannot be cancelled by `wait_for` either). On a hang the slot is freed so that later tests are not poisoned."""
    out = {}

    def target():
        try:
            out["value"] = asyncio.run(make_coro())
        except BaseException as exc:  # noqa: BLE001
            out["error"] = exc

    th = threading.Thread(target=target, daemon=True)
    th.start()
    th.join(timeout)
    if th.is_alive():
        if S.LOCK.locked():
            S.LOCK.release()
        pytest.fail(f"the request did not finish within {timeout} s after it was cancelled (cleanup is waiting for ever)")
    if "error" in out:
        raise out["error"]
    return out["value"]


class _Call:
    """One request to the ASGI app on the running loop."""
    def __init__(self, body, *, open_ended=False):
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.inbox, self.sent = asyncio.Queue(), []
        self.inbox.put_nowait({"type": "http.request", "body": raw, "more_body": open_ended})
        self.task = asyncio.ensure_future(S.app({"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": []}, self._receive, self._send))

    async def _receive(self):
        return await self.inbox.get()

    async def _send(self, msg):
        self.sent.append(msg)

    @property
    def status(self):
        return next((m["status"] for m in self.sent if m["type"] == "http.response.start"), None)

    async def finish(self, timeout=20):
        await asyncio.wait_for(asyncio.shield(self.task), timeout)
        return self.status


async def _cancel_and_check(call, then=None, second=None):
    call.task.cancel()
    if then:
        then()
    done, _ = await asyncio.wait({call.task}, timeout=15)
    assert call.task in done, "the cancelled request never finished"
    assert slot_is_free()
    again = _Call(second if second is not None else ask())                                  # the server must still serve
    assert await again.finish() == 200


def test_cancelling_a_request_whose_worker_is_still_queued_frees_the_slot(server):
    """Copilot, PR 913, round 3: cancelling the awaiting task cancelled the executor job while it was still queued, so `call()` never ran, `done`
    never resolved and the cleanup waited for ever with the slot locked (every later request got 503). Here the executor has one thread and it is busy."""
    from concurrent.futures import ThreadPoolExecutor
    gate = threading.Event()

    async def go():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        blocker = loop.run_in_executor(None, gate.wait, 30)                 # takes the only worker
        call = _Call(ask())
        await asyncio.sleep(0.4)                                             # the request is now waiting for its preparation job to start
        assert not slot_is_free() and server.enc.seen == []
        await _cancel_and_check_queued(call, loop, blocker)

    async def _cancel_and_check_queued(call, loop, blocker):
        call.task.cancel()
        await asyncio.sleep(0.1)
        gate.set()
        await blocker
        done, _ = await asyncio.wait({call.task}, timeout=15)
        assert call.task in done, "the cancelled request never finished"
        assert slot_is_free()
        assert len(server.enc.seen) == 0                                     # a job that was cancelled before it started does no work
        second = _Call(ask())
        assert await second.finish() == 200

    try:
        run_in_own_loop(go)
    finally:
        gate.set()


def test_cancelling_during_the_body_read_frees_the_slot(server):
    async def go():
        call = _Call(b'{"messages', open_ended=True)
        await asyncio.sleep(0.3)
        assert not slot_is_free()
        await _cancel_and_check(call)

    run_in_own_loop(go)


def test_cancelling_during_the_image_preparation_frees_the_slot(server):
    S.STATE["encoder"] = StubEncoder(delay=0.8)

    async def go():
        call = _Call(ask())
        await asyncio.sleep(0.3)                                             # the encoder is running in its thread
        await _cancel_and_check(call)

    run_in_own_loop(go)
    assert server.dec.prefills == 1                                          # only the second request reached the decoder


class _SlowScript(Script):
    steps = 0                                                                # every decode step of every request

    def decode_static(self, token, traced=False):
        _SlowScript.steps += 1
        time.sleep(0.05)
        return super().decode_static(token, traced)


def test_cancelling_during_generation_stops_it_and_frees_the_slot(server):
    _SlowScript.steps = 0
    slow = _SlowScript(server.tok.encode("<svg>" + "x" * 400 + "</svg>").ids)
    S.STATE["decoder"] = slow

    async def go():
        call = _Call(ask(max_tokens=400))
        await asyncio.sleep(0.6)
        assert _SlowScript.steps > 0                                         # generating
        await _cancel_and_check(call, second=ask(max_tokens=2))

    run_in_own_loop(go)
    assert _SlowScript.steps < 60                                            # the cancelled request stopped (it had 400 steps, about 20 s, to go)


def test_cancelling_a_stream_during_generation_frees_the_slot(server):
    _SlowScript.steps = 0
    slow = _SlowScript(server.tok.encode("<svg>" + "x" * 400 + "</svg>").ids)
    S.STATE["decoder"] = slow

    async def go():
        call = _Call(ask(stream=True, max_tokens=400))
        await asyncio.sleep(0.6)
        assert any(m["type"] == "http.response.body" and m.get("body") for m in call.sent)
        await _cancel_and_check(call, second=ask(max_tokens=2))

    run_in_own_loop(go)
    assert _SlowScript.steps < 60


def test_a_job_cancelled_before_it_starts_does_no_decoder_work(server):
    """`generate` looks at the cancellation flag before it resets and prefills, so a queued job for a request that is gone costs nothing."""
    gone = threading.Event()
    gone.set()
    r = {"max_tokens": 5, "return_token_ids": False}
    assert list(S.generate(torch.zeros(1060, 8, dtype=torch.bfloat16), r, {}, gone)) == []
    assert server.dec.resets == 0 and server.dec.prefills == 0


def test_a_preparation_cancelled_before_it_starts_does_not_run_the_encoder(server):
    gone = threading.Event()
    gone.set()
    with pytest.raises(S.RequestError, match="cancelled"):
        S.prepare({"image_url": data_url(png())}, gone)
    assert server.enc.seen == []


# ---- the request validator --------------------------------------------------------------------------------------------------

GOOD = data_url(png())


@pytest.mark.parametrize("body", [
    b"not json", b"[]", b"null", b'{"messages": 5}', json.dumps({"messages": []}).encode(),
    {"messages": [{"role": "user", "content": "text only"}]},
    {"messages": [{"role": "user", "content": [{"type": "text", "text": "x"}]}]},
    {"messages": message(GOOD) + message(GOOD)},                                                    # two images
    {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": GOOD}}] * 2}]},
    {"messages": [{"role": "assistant", "content": [{"type": "image_url", "image_url": {"url": GOOD}}]}]},
    {"messages": [{"role": "system", "content": [{"type": "image_url", "image_url": {"url": GOOD}}]}]},
    {"messages": [{"role": "tool", "content": "x"}]},
    {"messages": ["x"]}, {"messages": [{"role": "user"}]}, {"messages": [{"role": "user", "content": 5}]},
    {"messages": [{"role": "user", "content": [5]}]},
    {"messages": [{"role": "user", "content": [{"type": "video_url"}]}]},
    {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
    {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": 5}}]}]},
    {"messages": [{"role": "user", "content": [{"type": "text", "text": 5}]}]},
    {"messages": message(GOOD), "tools": []}, {"messages": message(GOOD), "n": 2}, {"messages": message(GOOD), "n": True},
    {"messages": message(GOOD), "logprobs": True}, {"messages": message(GOOD), "stop": "x"}, {"messages": message(GOOD), "response_format": {}},
    {"messages": message(GOOD), "stream": "yes"}, {"messages": message(GOOD), "return_token_ids": 1}, {"messages": message(GOOD), "stream_options": []},
    {"messages": message(GOOD), "model": 5},
    {"messages": message(GOOD), "temperature": -1}, {"messages": message(GOOD), "temperature": True}, {"messages": message(GOOD), "temperature": "0"},
    {"messages": message(GOOD), "top_p": 0}, {"messages": message(GOOD), "top_p": 1.5}, {"messages": message(GOOD), "seed": 1.5},
    {"messages": message(GOOD), "seed": True},
    {"messages": message(GOOD), "max_tokens": 0}, {"messages": message(GOOD), "max_tokens": -1}, {"messages": message(GOOD), "max_tokens": True},
    {"messages": message(GOOD), "max_tokens": 10 ** 20}, {"messages": message(GOOD), "max_tokens": "5"}, {"messages": message(GOOD), "max_tokens": 32769},
    {"messages": message(GOOD), "max_tokens": 1.0}, {"messages": message(GOOD), "max_completion_tokens": 0},
    {"messages": message(GOOD), "max_tokens": None}, {"messages": message(GOOD), "max_tokens": [5]}, {"messages": message(GOOD), "max_tokens": {}},
    {"messages": message(GOOD), "max_tokens": float("nan")}, {"messages": message(GOOD), "max_tokens": 10 ** 400},
    {"messages": message(GOOD), "temperature": float("nan")}, {"messages": message(GOOD), "temperature": float("inf")}, {"messages": message(GOOD), "temperature": 10 ** 400},
    {"messages": message(GOOD), "top_p": float("nan")}, {"messages": message(GOOD), "temperature": []}, {"messages": message(GOOD), "temperature": {}},
    {"messages": message(GOOD), "n": 10 ** 400}, {"messages": message(GOOD), "n": None}, {"messages": message(GOOD), "n": [1]},
    {"messages": message(GOOD), "model": None}, {"messages": message(GOOD), "stream": None}, {"messages": message(GOOD), "return_token_ids": None},
    {"messages": [{"role": None, "content": "x"}]}, {"messages": [{"role": ["user"], "content": "x"}]}, {"messages": [{"role": "user", "content": None}]},
    {"messages": [{"role": "user", "content": [{"type": None}]}]}, {"messages": [{"role": "user", "content": [{"type": ["image_url"]}]}]},
    {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": None}]}]}, {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": []}]}]},
    {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": None}}]}]},
    {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": ["data:image/png;base64,QUFB"]}}]}]},
    {"messages": message("data:image/png;base64,QUFB\x00")}, {"messages": message("\x00data:image/png;base64,QUFB")}, {"messages": message("data:image/png;charset=utf-8;base64,QUFB")},
    {"messages": message("data:image/png;base64,QUFB\nQUFB")}, {"messages": message(GOOD + " ")},
    {"messages": [{"role": "user", "content": [{"type": "text", "text": "x\x00"}]}]},
], ids=lambda b: (b if isinstance(b, bytes) else json.dumps(b)[:60]).__str__()[:60])
def test_a_request_the_server_cannot_honour_is_a_400_and_the_model_is_untouched(server, body):
    s, _, r = chat(body)
    assert s == 400 and "error" in r and r["error"]["message"].startswith("bad request")
    assert server.dec.prefills == 0 and server.enc.seen == []


@pytest.mark.parametrize("url,why", [
    ("http://example.com/cat.png", "does not fetch"), ("https://example.com/cat.png", "does not fetch"), ("file:///etc/passwd", "does not fetch"),
    ("ftp://example.com/x", "does not fetch"), ("/home/x/cat.png", "does not fetch"), ("", "does not fetch"),
    ("data:image/png;base64", "look like"), ("data:image/png,AAAA", "look like"), ("data:text/plain;base64,QUFB", "not accepted"),
    ("data:image/svg+xml;base64,QUFB", "not accepted"), ("data:image/tiff;base64,QUFB", "not accepted"),
    ("data:image/png;base64,!!!!", "base64"), ("data:image/png;base64,QUFB=QUFB", "base64"), ("data:image/png;base64,", "empty"),
    ("data:image/png;base64,QUFB", "could not be read"),                                   # valid base64, not an image
    ("DATA:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 20).decode(), "could not be"),     # a PNG signature and nothing else
    (data_url(png(), "image/jpeg"), "says JPEG but the image is PNG"),
])
def test_a_bad_image_url_is_a_400_with_a_reason(server, url, why):
    s, _, r = chat(ask(url))
    assert s == 400 and why in r["error"]["message"], r
    assert server.dec.prefills == 0 and server.enc.seen == []


def test_the_server_never_opens_a_network_connection(server, monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("the server tried to use the network")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    s, _, r = chat(ask("http://169.254.169.254/latest/meta-data/"))
    assert s == 400 and "does not fetch" in r["error"]["message"]
    s, _, r = chat(ask())
    assert s == 200


def test_a_truncated_or_corrupt_image_is_a_400(server):
    buf = io.BytesIO()
    Image.effect_noise((64, 64), 60).convert("RGB").save(buf, "PNG")
    raw = buf.getvalue()
    for blob in (raw[: len(raw) // 2], raw[:30], raw[: len(raw) * 9 // 10]):
        s, _, r = chat(ask(data_url(blob)))
        assert s == 400 and "image" in r["error"]["message"], r
    assert server.dec.prefills == 0


@pytest.mark.parametrize("size", [(10000, 10000), (20000, 20000)])
def test_a_decompression_bomb_is_refused_from_its_header_before_a_pixel_is_decoded(server, monkeypatch, size):
    """A one-bit PNG of 10,000 x 10,000 pixels is a few kilobytes on disk and 100 million pixels once decoded (PIL's own guard lets it through to our check;
    it refuses 20,000 x 20,000 at open). Neither may reach `load()`."""
    buf = io.BytesIO()
    Image.new("1", size).save(buf, "PNG")
    assert len(buf.getvalue()) < 200_000
    url = data_url(buf.getvalue())
    decoded = []
    real_load = Image.Image.load
    monkeypatch.setattr(Image.Image, "load", lambda self, *a, **k: (decoded.append(self.size), real_load(self, *a, **k))[1])
    s, _, r = chat(ask(url))
    assert s == 400 and ("pixels" in r["error"]["message"] or "longest side" in r["error"]["message"]), r
    assert decoded == [] and server.enc.seen == []


def test_an_image_just_over_the_pixel_limit_is_not_decoded_either(server, monkeypatch):
    url = data_url(png((4001, 1001), "L", 3))                      # built before the spy, because saving an image loads it
    decoded = []
    real_load = Image.Image.load
    monkeypatch.setattr(Image.Image, "load", lambda self, *a, **k: (decoded.append(self.size), real_load(self, *a, **k))[1])
    s, _, r = chat(ask(url))
    assert s == 400 and "pixels" in r["error"]["message"] and decoded == []


@pytest.mark.parametrize("size,mode,key", [((4001, 1001), "L", "pixels"), ((1, 5001), "L", "longest side"), ((5001, 1), "L", "longest side"),
                                           ((2001, 2000), "L", "pixels")])
def test_the_pixel_and_side_limits_apply_at_the_stated_values(server, size, mode, key):
    s, _, r = chat(ask(data_url(png(size, mode, 3))))
    assert s == 400 and key in r["error"]["message"], r


@pytest.mark.parametrize("size", [(2000, 2000), (5000, 1), (1, 1), (1, 5000)])
def test_an_image_at_the_limit_is_accepted(server, size):
    s, _, r = chat(ask(data_url(png(size, "L", 3))))
    assert s == 200, r
    assert server.enc.seen[-1][0] == size


def test_the_byte_limit_is_checked_on_the_encoded_text_before_any_decoding(server, monkeypatch):
    S.STATE["limits"]["max_image_bytes"] = 100
    called = []
    monkeypatch.setattr(S.base64, "b64decode", lambda *a, **k: called.append(1))
    s, _, r = chat(ask("data:image/png;base64," + "A" * 4000))
    assert s == 400 and "larger than 100 bytes" in r["error"]["message"] and called == []
    monkeypatch.undo()
    exact = png((2, 2))
    S.STATE["limits"]["max_image_bytes"] = len(exact)
    assert chat(ask(data_url(exact)))[0] == 200
    S.STATE["limits"]["max_image_bytes"] = len(exact) - 1
    s, _, r = chat(ask(data_url(exact)))
    assert s == 400 and "larger than" in r["error"]["message"]
    # One byte over, with a length that makes the encoded text look as if it fits: only the check on the decoded bytes can refuse it.
    padded = exact + b"\0" * (-len(exact) % 3)                    # trailing bytes after the PNG's end marker; PIL ignores them
    S.STATE["limits"]["max_image_bytes"] = len(padded) - 1
    s, _, r = chat(ask(data_url(padded)))
    assert s == 400 and f"the image is {len(padded)} bytes" in r["error"]["message"], r
    S.STATE["limits"]["max_image_bytes"] = len(padded)
    assert chat(ask(data_url(padded)))[0] == 200


def test_pil_modes_and_formats_that_the_card_flow_handles_reach_the_encoder_as_opened(server):
    for mode, color in (("RGBA", (1, 2, 3, 0)), ("LA", (5, 0)), ("P", 3), ("1", 1), ("CMYK", (1, 2, 3, 4))):
        buf = io.BytesIO()
        Image.new(mode, (9, 7), color).save(buf, "PNG" if mode != "CMYK" else "JPEG")
        s, _, r = chat(ask(data_url(buf.getvalue(), "image/png" if mode != "CMYK" else "image/jpeg")))
        assert s == 200, (mode, r)
    gif, webp, bmp = io.BytesIO(), io.BytesIO(), io.BytesIO()
    Image.new("P", (4, 4)).save(gif, "GIF")
    Image.new("RGB", (4, 4)).save(webp, "WEBP")
    Image.new("RGB", (4, 4)).save(bmp, "BMP")
    for raw, mime in ((gif.getvalue(), "image/gif"), (webp.getvalue(), "image/webp"), (bmp.getvalue(), "image/bmp")):
        assert chat(ask(data_url(raw, mime)))[0] == 200


def test_a_body_over_the_limit_is_a_413_and_is_not_read_to_the_end(server):
    S.STATE["limits"]["max_image_bytes"] = 3000
    limit = S.max_body_bytes()
    chunks = [b"x" * 10_000] * 50                                  # 500 kB offered; the limit is about 68 kB
    s, _, r = drive("POST", "/v1/chat/completions", chunks=chunks)
    assert s == 413 and drive.consumed <= limit + 10_000 and drive.consumed < 500_000
    assert server.dec.prefills == 0


def test_an_empty_body_is_a_400(server):
    assert drive("POST", "/v1/chat/completions", b"")[0] == 400


# ---- the single slot -----------------------------------------------------------------------------------------------------------

def test_a_second_request_gets_503_with_retry_after_and_the_first_still_finishes(server):
    S.STATE["encoder"].delay = 0.6
    out = {}

    def first():
        out["a"] = chat(ask())

    t = threading.Thread(target=first)
    t.start()
    time.sleep(0.25)
    s, h, r = chat(ask())
    t.join(timeout=20)
    assert s == 503 and h["retry-after"] == "5" and out["a"][0] == 200
    assert server.dec.prefills == 1


def test_a_failing_encoder_gives_500_and_frees_the_slot(server):
    S.STATE["encoder"] = StubEncoder(boom=True)
    s, _, r = chat(ask())
    assert s == 500 and "exploded" not in json.dumps(r) and server.dec.prefills == 0
    S.STATE["encoder"] = StubEncoder()
    assert chat(ask())[0] == 200


def test_non_finite_logits_fail_the_request_and_free_the_slot(server):
    server.dec.bad_at = 2
    s, _, r = chat(ask())
    assert s == 500 and r["error"]["message"] == "generation failed: RuntimeError"
    server.dec.bad_at = None
    assert chat(ask())[0] == 200


def test_an_infinite_logit_is_refused_too(server):
    class Inf(Script):
        def _logits(self, i):
            x = super()._logits(i)
            x[3] = float("inf")
            return x
    S.STATE["decoder"] = Inf(server.dec.ids)
    assert chat(ask())[0] == 500


def test_a_client_that_leaves_while_the_model_generates_stops_it_and_frees_the_slot(server):
    class Slow(Script):
        def decode_static(self, token, traced=False):
            time.sleep(0.05)
            return super().decode_static(token, traced)
    slow = Slow(server.tok.encode("<svg>" + "x" * 400 + "</svg>").ids)
    S.STATE["decoder"] = slow
    t0 = time.time()
    drive("POST", "/v1/chat/completions", ask(), disconnect_after=0.4)
    assert time.time() - t0 < 5 and len(slow.fed) < 200                       # about 20 s of work if nobody had cancelled
    assert S.LOCK.acquire(blocking=False)
    S.LOCK.release()


def test_a_client_that_leaves_while_the_image_is_prepared_frees_the_slot(server):
    S.STATE["encoder"] = StubEncoder(delay=0.8)
    t0 = time.time()
    drive("POST", "/v1/chat/completions", ask(), disconnect_after=0.2)
    assert time.time() - t0 < 5 and server.dec.prefills == 0                  # it did not go on to decode for nobody
    assert S.LOCK.acquire(blocking=False)
    S.LOCK.release()


def test_a_streaming_client_that_leaves_frees_the_slot(server):
    class Slow(Script):
        def decode_static(self, token, traced=False):
            time.sleep(0.05)
            return super().decode_static(token, traced)
    S.STATE["decoder"] = Slow(server.tok.encode("<svg>" + "x" * 400 + "</svg>").ids)
    t0 = time.time()
    drive("POST", "/v1/chat/completions", ask(stream=True), disconnect_after=0.5)
    assert time.time() - t0 < 5


# ---- settings -------------------------------------------------------------------------------------------------------------------

def test_settings_defaults_and_overrides():
    a = S.settings({})
    assert (a["max_len"], a["max_tokens"], a["max_image_bytes"], a["max_pixels"], a["max_side"]) == (8192, 4096, 16 << 20, 40_000_000, 12_000)
    b = S.settings({"UNLIMITED_SVG_MAX_LEN": "4096", "UNLIMITED_SVG_MAX_PIXELS": "1000000", "UNLIMITED_SVG_MODEL_DIR": "/x"})
    assert b["max_len"] == 4096 and b["max_pixels"] == 1_000_000 and b["model_dir"] == "/x" and b["max_tokens"] == 4096


@pytest.mark.parametrize("name,value", [("UNLIMITED_SVG_MAX_LEN", "100"), ("UNLIMITED_SVG_MAX_LEN", "32769"), ("UNLIMITED_SVG_MAX_LEN", "8191"),
                                        ("UNLIMITED_SVG_MAX_LEN", "abc"), ("UNLIMITED_SVG_MAX_LEN", "1e3"), ("UNLIMITED_SVG_MAX_LEN", str(10 ** 20)),
                                        ("UNLIMITED_SVG_MAX_IMAGE_BYTES", "0"), ("UNLIMITED_SVG_MAX_IMAGE_BYTES", str((64 << 20) + 1)),
                                        ("UNLIMITED_SVG_MAX_IMAGE_BYTES", "-5"), ("UNLIMITED_SVG_MAX_PIXELS", "100000001"), ("UNLIMITED_SVG_MAX_PIXELS", "0"),
                                        ("UNLIMITED_SVG_MAX_SIDE", "30001"), ("UNLIMITED_SVG_MAX_SIDE", ""), ("UNLIMITED_SVG_MAX_TOKENS", "0"),
                                        ("UNLIMITED_SVG_MAX_TOKENS", "9000")])
def test_a_setting_outside_its_ceiling_is_refused_at_start(name, value):
    if value == "":
        assert S.settings({name: value})["max_side"] == 12_000                    # an empty value means "not set"
        return
    with pytest.raises(ValueError):
        S.settings({name: value})


def test_the_ceilings_themselves_are_accepted():
    a = S.settings({"UNLIMITED_SVG_MAX_LEN": "32768", "UNLIMITED_SVG_MAX_IMAGE_BYTES": str(64 << 20), "UNLIMITED_SVG_MAX_PIXELS": "100000000",
                    "UNLIMITED_SVG_MAX_SIDE": "30000", "UNLIMITED_SVG_MAX_TOKENS": "32768"})
    assert a["max_len"] == 32768 and a["max_side"] == 30000


# ---- start-up with the real port on the torch stand-in for ttnn ------------------------------------------------------------------------

def test_start_up_wires_the_encoder_and_the_port_and_serves_a_request(tmp_path, monkeypatch):
    """`startup` against a tiny checkpoint: the real `UnlimitedSVGPort` runs on `fake_ttnn`, the encoder is a stub. The server's greedy loop must
    give the same tokens as driving the port by hand, which shows the reset, the prefill, the position and the token feedback are wired right."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts" / "unlimited_svg"))
    import fake_ttnn
    import ttnn_port
    from test_unlimited_svg_port import TINY
    from safetensors.torch import save_file

    for k, v in TINY.items():
        if k != "NL":                                                    # the port's own default depth stays 12; the two-layer model is passed below
            monkeypatch.setattr(ttnn_port, k, v)
    monkeypatch.setitem(sys.modules, "ttnn", sys.modules.get("ttnn"))       # capture the original first, so that teardown puts it back
    fake_ttnn.install()
    g = torch.Generator().manual_seed(0)
    r = lambda *s, sc=0.08: (torch.randn(*s, generator=g) * sc).bfloat16()  # noqa: E731
    H, I, M, SH = TINY["H"], TINY["DENSE_I"], TINY["MOE_I"], TINY["SHARED_I"]
    W = {"model.embed_tokens.weight": r(TINY["VOCAB"], H, sc=0.5), "lm_head.weight": r(TINY["VOCAB"], H, sc=0.5), "model.norm.weight": 1 + r(H, sc=0.1)}
    for i in range(2):                                                    # a dense layer and one MoE layer keep the stand-in quick
        p = f"model.layers.{i}."
        for n in "qkvo":
            W[p + f"self_attn.{n}_proj.weight"] = r(H, H, sc=0.2 if n in "qk" else 0.08)
        W[p + "input_layernorm.weight"], W[p + "post_attention_layernorm.weight"] = 1 + r(H, sc=0.1), 1 + r(H, sc=0.1)
        if i == 0:
            W[p + "mlp.gate_proj.weight"], W[p + "mlp.up_proj.weight"], W[p + "mlp.down_proj.weight"] = r(I, H), r(I, H), r(H, I)
        else:
            W[p + "mlp.gate.weight"] = r(TINY["NE"], H, sc=0.5)
            for n, shp in (("gate", (SH, H)), ("up", (SH, H)), ("down", (H, SH))):
                W[p + f"mlp.shared_experts.{n}_proj.weight"] = r(*shp)
            for e in range(TINY["NE"]):
                for n, shp in (("gate", (M, H)), ("up", (M, H)), ("down", (H, M))):
                    W[p + f"mlp.experts.{e}.{n}_proj.weight"] = r(*shp)
    mdir = tmp_path / "m"
    mdir.mkdir()
    save_file(W, str(mdir / "model-00001-of-000001.safetensors"))
    byte_tokenizer().save(str(mdir / "tokenizer.json"))
    (mdir / "config.json").write_text(json.dumps({"language_config": {"eos_token_id": 255}}))

    class Enc:
        @staticmethod
        def load(weights, tokenizer):
            assert weights.endswith("model-00001-of-000001.safetensors") and tokenizer.endswith("tokenizer.json")
            return Enc()

        def embeds(self, image):
            return (torch.randn(37, H, generator=torch.Generator().manual_seed(4)) * 0.5).bfloat16()

    monkeypatch.setattr(S, "_load_module", lambda name: types_ns(Encoder=Enc) if name == "unlimited_svg_encoder" else types_ns(UnlimitedSVGPort=functools.partial(ttnn_port.UnlimitedSVGPort, n_layers=2)))
    S.STATE.clear()
    a = S.settings({"UNLIMITED_SVG_MODEL_DIR": str(mdir)})
    a["max_len"] = 128                                                    # settings() refuses a context this small; the tiny port needs it
    a["max_tokens"] = 4
    close = S.startup(a)
    try:
        assert S.STATE["eos"] == {255} and S.STATE["max_len"] == 128 and S.STATE["limits"]["max_pixels"] == 40_000_000
        # The reference port is built and run before the server's first request: the stand-in refuses a new buffer while a trace is live (as the chip would),
        # and the server's first request leaves its trace live.
        ref = ttnn_port.UnlimitedSVGPort(fake_ttnn.FakeDevice(), str(mdir / "model-00001-of-000001.safetensors"), max_len=128, n_layers=2, log=lambda *x: None)
        lg, want = ref.prefill(Enc().embeds(None)), []
        for _ in range(4):
            t = int(lg.argmax())
            if t == 255:
                break
            want.append(t)
            lg = ref.decode(t)
        s, _, resp = chat(ask(max_tokens=4, return_token_ids=True), limit_wait=600)
        assert s == 200, resp
        got = resp["choices"][0]["token_ids"]
        assert got[:len(want)] == want and len(got) >= 1
        assert S.STATE["decoder"].moe_decode == "sparse" and S.STATE["decoder"].trace_id is not None          # the real port ran its traced path
        s2, _, again = chat(ask(max_tokens=4, return_token_ids=True), limit_wait=600)
        assert again["choices"][0]["token_ids"] == got                                     # a second request starts from a clean position
    finally:
        close()


def test_a_port_that_fails_to_load_closes_the_device_and_the_error_reaches_the_caller(tmp_path, monkeypatch):
    import types
    mdir = tmp_path / "m"
    mdir.mkdir()
    (mdir / "model-00001-of-000001.safetensors").write_bytes(b"")
    byte_tokenizer().save(str(mdir / "tokenizer.json"))
    (mdir / "config.json").write_text(json.dumps({"language_config": {"eos_token_id": 1}}))
    closed = []
    fake = types.ModuleType("ttnn")
    fake.open_device = lambda device_id=0, **kw: "dev"
    fake.close_device = lambda dev: closed.append(dev)
    monkeypatch.setitem(sys.modules, "ttnn", fake)

    class Enc:
        @staticmethod
        def load(*a):
            return "encoder"

    def boom(*a, **k):
        raise RuntimeError("weights did not fit")
    monkeypatch.setattr(S, "_load_module", lambda name: types_ns(Encoder=Enc) if name == "unlimited_svg_encoder" else types_ns(UnlimitedSVGPort=boom))
    S.STATE.clear()
    a = S.settings({"UNLIMITED_SVG_MODEL_DIR": str(mdir)})
    with pytest.raises(RuntimeError, match="did not fit"):
        S.startup(a)
    assert closed == ["dev"]
    S.STATE.clear()


@pytest.mark.parametrize("env_rev,expect_rev", [(None, "b639846504cd82058351bd2db65da17c4a848b6c"), ("a" * 40, "a" * 40), ("", "b639846504cd82058351bd2db65da17c4a848b6c")])
def test_the_download_is_pinned_and_fetches_no_python_files_from_the_repository(tmp_path, monkeypatch, env_rev, expect_rev):
    import fnmatch
    import types
    seen = {}

    def fake_download(repo, **kw):
        seen.update(repo=repo, **kw)
        raise KeyError("stop here")                                   # nothing after the download is under test
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=fake_download))
    monkeypatch.delenv("HF_MODEL", raising=False)
    monkeypatch.delenv("TT_MODEL_WEIGHTS_REVISION", raising=False)
    if env_rev is not None:
        monkeypatch.setenv("TT_MODEL_WEIGHTS_REVISION", env_rev)
    with pytest.raises(KeyError):
        S.startup(S.settings({}))
    assert seen["repo"] == "baidu/Unlimited-SVG" and seen["revision"] == expect_rev
    wanted = ["config.json", "tokenizer.json", "model-00001-of-000001.safetensors"]
    unwanted = ["modeling_unlimitedsvg.py", "deepencoder.py", "configuration_deepseek_v2.py", "conversation.py", "assets/logo.png", "README.md", "model.pt", "x.bin"]
    match = lambda f: any(fnmatch.fnmatch(f, pat) for pat in seen["allow_patterns"])  # noqa: E731
    assert all(match(f) for f in wanted) and not any(match(f) for f in unwanted)


def test_a_model_directory_without_exactly_one_checkpoint_is_refused_at_start(tmp_path):
    for names in ((), ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")):
        mdir = tmp_path / f"m{len(names)}"
        mdir.mkdir()
        for n in names:
            (mdir / n).write_bytes(b"")
        with pytest.raises(RuntimeError, match="expected one"):
            S.startup(S.settings({"UNLIMITED_SVG_MODEL_DIR": str(mdir)}))


def types_ns(**kw):
    import types
    return types.SimpleNamespace(**kw)


def test_the_start_up_test_puts_the_original_ttnn_module_back(tmp_path):
    """Copilot, PR 913: the test installed its stand-in before the monkeypatch captured the old entry, so teardown restored the stand-in."""
    missing = object()
    before = sys.modules.get("ttnn", missing)
    mp = pytest.MonkeyPatch()
    try:
        test_start_up_wires_the_encoder_and_the_port_and_serves_a_request(tmp_path, mp)
        assert sys.modules.get("ttnn", missing) is not before                 # the stand-in was in place during the test
    finally:
        mp.undo()
    assert sys.modules.get("ttnn", missing) is before


# ---- extreme aspect ratios through the real preprocessing (review of PR 913, round 6) -----------------------------------------------

class PreparingEncoder(StubEncoder):
    """The stub encoder, but the image goes through the module's real `prepare_image` first, so a failure there reaches the server as it would in service."""

    def embeds(self, image):
        S._load_module("unlimited_svg_encoder").prepare_image(image)
        return super().embeds(image)


@pytest.mark.parametrize("size", [(5000, 1), (1, 5000)])
def test_a_one_pixel_wide_or_high_image_is_served_and_not_a_500(server, size):
    """The size checks accept these (5,000 pixels, longest side 5,000), and `ImageOps.pad` used to raise on them, which was a 500 for a valid request."""
    S.STATE["encoder"] = PreparingEncoder()
    s, _, r = chat(ask(url=data_url(png(size=size))))
    assert s == 200, (s, r)
    assert server.dec.prefills == 1 and r["choices"][0]["message"]["content"] == server.svg


# ---- the traced per-request sequence (PR 911 as merged) ------------------------------------------------------------------------

def test_every_request_runs_reset_prefill_enable_trace_and_then_traced_steps_in_that_order(server):
    """The port's rules: `prefill` drops a live trace, `enable_trace` captures it again, and a traced step without a trace is refused. So each request
    must be reset, prefill, enable_trace, then one traced step per token after the first. Two requests in a row show that the trace is captured again."""
    for _ in range(2):
        assert chat(ask())[0] == 200
    n_steps = len(server.dec.ids)                             # the first token comes from the prefill's logits; each token, the last one included, then takes a step
    one = ["reset", "prefill", "enable_trace"] + ["decode_static(traced)"] * n_steps
    assert n_steps >= 2 and server.dec.calls == one + one


def test_a_prefill_that_ends_the_text_does_not_capture_a_trace(server):
    """A first token that is the end token, or a limit of one token, needs no decode step, so no capture (about 30 to 90 ms on the chip) is paid."""
    S.STATE["decoder"] = Script([])                           # the logits of the prefill already name the end token
    assert chat(ask())[0] == 200
    assert S.STATE["decoder"].calls == ["reset", "prefill"]
    S.STATE["decoder"] = Script(server.dec.ids)
    assert chat(ask(max_tokens=1))[0] == 200
    assert S.STATE["decoder"].calls == ["reset", "prefill"]


def test_a_streamed_request_uses_the_same_sequence(server):
    s, _, _ = chat(ask(stream=True))
    assert s == 200
    assert server.dec.calls[:3] == ["reset", "prefill", "enable_trace"] and set(server.dec.calls[3:]) == {"decode_static(traced)"}


def test_no_eager_or_legacy_decode_is_called(server):
    """An eager step releases the trace, and the legacy `decode` reads back to the host at every layer. The server uses neither."""
    assert chat(ask())[0] == 200
    assert not any("eager" in c for c in server.dec.calls) and not hasattr(server.dec, "decode")


def test_a_port_that_is_unusable_makes_the_server_refuse_with_a_clear_error_and_not_serve(server):
    server.dec.unusable = "begin_trace_capture failed (RuntimeError('boom')); the chip may be in capture mode"
    s, _, r = chat(ask())
    msg = r["error"]["message"]
    assert s == 503 and "unusable" in msg and "restart" in msg
    assert "boom" not in msg and "begin_trace_capture" not in msg           # the reason is for the log, not for the client
    assert server.dec.calls == []                                            # nothing was put on the device
    assert S.LOCK.acquire(blocking=False)
    S.LOCK.release()
    s2, _, r2 = chat(ask(stream=True))
    assert s2 == 503 and server.dec.calls == []


def test_health_says_so_when_the_port_is_unusable(server):
    s, _, raw = drive("GET", "/health")
    assert s == 200 and json.loads(raw)["status"] == "ok"
    server.dec.unusable = "release of trace 3 failed"
    s, _, raw = drive("GET", "/health")
    r = json.loads(raw)
    assert s == 503 and r["status"] == "unusable" and "restart" in r["detail"] and "trace 3" not in raw.decode()


def test_a_request_that_makes_the_port_unusable_fails_and_the_next_one_is_refused(server):
    class Breaks(Script):
        def enable_trace(self):
            self.unusable = "capture of trace 1 failed and releasing it failed too"
            raise RuntimeError("capture failed")
    S.STATE["decoder"] = Breaks(server.dec.ids)
    s, _, r = chat(ask())
    assert s == 500 and "capture failed" not in json.dumps(r)
    before = list(S.STATE["decoder"].calls)
    s, _, r = chat(ask())
    assert s == 503 and "unusable" in r["error"]["message"]
    assert S.STATE["decoder"].calls == before                                # the second request touched nothing


def test_the_unusable_reason_is_written_to_the_server_log_once(server, capsys):
    server.dec.unusable = "release of trace 9 failed (RuntimeError('x'))"
    chat(ask())
    chat(ask())
    err = capsys.readouterr().err
    assert err.count("trace 9") == 1


def test_start_up_opens_the_device_with_a_trace_region_and_builds_the_sparse_port(tmp_path, monkeypatch):
    """A trace needs a trace region on the device, and the traced step needs `moe_decode="sparse"` (the only mode run on the chip with the sequence)."""
    import types
    mdir = tmp_path / "m"
    mdir.mkdir()
    (mdir / "model-00001-of-000001.safetensors").write_bytes(b"")
    byte_tokenizer().save(str(mdir / "tokenizer.json"))
    (mdir / "config.json").write_text(json.dumps({"language_config": {"eos_token_id": 1}}))
    seen = {}
    fake = types.ModuleType("ttnn")

    def open_device(device_id=0, **kw):
        seen["open"] = (device_id, kw)
        return "dev"
    fake.open_device, fake.close_device = open_device, lambda dev: None
    monkeypatch.setitem(sys.modules, "ttnn", fake)

    class Enc:
        @staticmethod
        def load(*a):
            return "encoder"

    def port(dev, path, **kw):
        seen["port"] = kw
        raise RuntimeError("stop here")
    monkeypatch.setattr(S, "_load_module", lambda name: types_ns(Encoder=Enc) if name == "unlimited_svg_encoder" else types_ns(UnlimitedSVGPort=port))
    S.STATE.clear()
    with pytest.raises(RuntimeError, match="stop here"):
        S.startup(S.settings({"UNLIMITED_SVG_MODEL_DIR": str(mdir)}))
    assert seen["open"][1] == {"trace_region_size": 256 * 1024 * 1024}      # the 256 MB the chip runs used
    assert seen["port"]["moe_decode"] == "sparse"
    S.STATE.clear()


def test_the_trace_region_is_a_setting_with_bounds():
    assert S.settings({})["trace_region_mb"] == 256
    assert S.settings({"UNLIMITED_SVG_TRACE_REGION_MB": "512"})["trace_region_mb"] == 512
    for bad in ("0", "63", "4097", "x", "-5"):
        with pytest.raises(ValueError):
            S.settings({"UNLIMITED_SVG_TRACE_REGION_MB": bad})


# ---- a client that stops reading holds the slot, and the buffered output is bounded (review of PR 913, round 8) ----------------------

STREAM_BOUND = 8          # the most events the worker may have queued for a client that has stopped reading (S.STREAM_QUEUE_MAX)


class _StalledCall(_Call):
    """A client that takes the response start and `reads` body messages, and then stops reading: its `send` waits for `gate`."""

    def __init__(self, body, reads=1):
        self.gate, self.reads, self.bodies = asyncio.Event(), reads, 0
        super().__init__(body)

    async def _send(self, msg):
        if msg["type"] == "http.response.body":
            self.bodies += 1
            if self.bodies > self.reads:
                await self.gate.wait()
        self.sent.append(msg)


def _long_text(server, n=400):
    return Script(server.tok.encode("<svg>" + "x" * n + "</svg>").ids)


async def _busy_answer():
    second = _Call(ask())
    status = await second.finish(timeout=10)
    return status, second


def test_the_buffered_output_of_a_client_that_stops_reading_is_bounded_and_the_decoder_waits(server):
    """Review of PR 913, round 8: the queue between the decode job and the sender had no limit, so a client that stopped reading let the whole answer pile up
    in memory (and let the slot go at the end of generation, so the next request ran). With the bound, the decoder is held after a few events."""
    assert S.STREAM_QUEUE_MAX == STREAM_BOUND
    long = _long_text(server)
    S.STATE["decoder"] = long

    async def go():
        call = _StalledCall(ask(stream=True, max_tokens=400))
        await asyncio.sleep(1.0)                                              # far longer than 400 steps take when nothing holds them
        stuck_at = len(long.fed)
        assert stuck_at <= STREAM_BOUND + 3, stuck_at                         # queue + one in the blocked send + one in the worker's hand + one in progress
        await asyncio.sleep(0.5)
        assert len(long.fed) == stuck_at                                      # still held: it does not creep on
        assert not slot_is_free()
        call.gate.set()                                                       # the client reads again
        assert await call.finish() == 200
        assert len(long.fed) > 300                                            # the decoder then ran to the end
        assert slot_is_free()

    run_in_own_loop(go)


def test_a_second_request_gets_the_busy_answer_while_a_stream_is_stalled_even_after_generation_ended(server):
    """The whole answer fits in the queue here, so generation ends while the client has read nothing. The slot must stay taken until the stream is drained."""
    S.STATE["decoder"] = Script(server.tok.encode("<svg/>").ids)             # a handful of events, fewer than the bound

    async def go():
        call = _StalledCall(ask(stream=True), reads=0)
        await asyncio.sleep(0.8)
        assert S.STATE["decoder"].calls[-1] == "decode_static(traced)" and len(S.STATE["decoder"].fed) == 6   # generation is over
        assert not slot_is_free()
        status, second = await _busy_answer()
        assert status == 503 and any(m.get("body") for m in second.sent) and S.STATE["decoder"].prefills == 1
        call.gate.set()
        assert await call.finish() == 200
        assert slot_is_free()
        again = _Call(ask())
        assert await again.finish() == 200

    run_in_own_loop(go)


def test_the_slot_is_released_only_after_the_worker_job_has_ended_when_the_client_leaves(server):
    gate = threading.Event()
    started = threading.Event()

    class Held(Script):
        def decode_static(self, token, traced=False):
            started.set()
            gate.wait(20)                                                     # the worker is inside a decoder call
            return super().decode_static(token, traced)

    S.STATE["decoder"] = Held(server.tok.encode("<svg>" + "x" * 100 + "</svg>").ids)

    async def go():
        call = _StalledCall(ask(stream=True, max_tokens=400))
        while not started.is_set():
            await asyncio.sleep(0.05)
        call.inbox.put_nowait({"type": "http.disconnect"})                   # the client leaves; the sender is done, the worker is not
        await asyncio.sleep(0.6)
        assert not slot_is_free(), "the slot was released while the worker job was still running"
        gate.set()
        done, _ = await asyncio.wait({call.task}, timeout=15)
        assert call.task in done and slot_is_free()
        assert await _Call(ask()).finish() == 200

    try:
        run_in_own_loop(go)
    finally:
        gate.set()


def test_a_client_that_stalls_and_then_leaves_frees_the_slot_and_stops_the_decoder(server):
    long = _long_text(server)
    S.STATE["decoder"] = long

    async def go():
        call = _StalledCall(ask(stream=True, max_tokens=400))
        await asyncio.sleep(0.6)
        held_at = len(long.fed)
        call.inbox.put_nowait({"type": "http.disconnect"})
        done, _ = await asyncio.wait({call.task}, timeout=15)
        assert call.task in done and slot_is_free()
        assert len(long.fed) <= held_at + 2                                   # the held decoder did not run on for nobody
        assert await _Call(ask()).finish() == 200

    run_in_own_loop(go)


def test_a_client_that_never_reads_is_dropped_after_the_send_timeout(server, monkeypatch):
    monkeypatch.setattr(S, "SEND_TIMEOUT_S", 0.6)
    long = _long_text(server)
    S.STATE["decoder"] = long

    async def go():
        call = _StalledCall(ask(stream=True, max_tokens=400))
        done, _ = await asyncio.wait({call.task}, timeout=15)
        assert call.task in done, "the request waited for ever on a client that does not read"
        assert slot_is_free() and len(long.fed) <= STREAM_BOUND + 3
        assert await _Call(ask()).finish() == 200

    run_in_own_loop(go)


def test_a_plain_reply_to_a_client_that_does_not_read_holds_the_slot_until_it_is_sent(server):
    class Stalled(_Call):
        def __init__(self, body):
            self.gate = asyncio.Event()
            super().__init__(body)

        async def _send(self, msg):
            if msg["type"] == "http.response.body":
                await self.gate.wait()
            self.sent.append(msg)

    async def go():
        call = Stalled(ask())
        await asyncio.sleep(0.8)
        assert server.dec.fed and not slot_is_free()                          # generation is over and the reply is waiting to go out
        status, _ = await _busy_answer()
        assert status == 503
        call.gate.set()
        assert await call.finish() == 200 and slot_is_free()

    run_in_own_loop(go)


# ---- a JSON body that nests too deeply is a 400 (review of PR 913, round 8) ----------------------------------------------------------

DEEP = 100_000          # far past the recursion limit, and 100 KB, under the body limit


@pytest.mark.parametrize("body", [b"[" * DEEP, b'{"a":' * DEEP, b'{"messages":' + b"[" * DEEP, b'{"stream": true, "x": ' + b"[" * DEEP + b"]" * DEEP + b"}"], ids=["brackets", "objects", "messages-left-open", "stream-true"])
def test_a_deeply_nested_body_is_a_400_and_not_an_unhandled_error(server, body):
    assert len(body) < S.max_body_bytes()
    s, _, r = chat(body)
    assert s == 400 and "JSON" in r["error"]["message"] and "Traceback" not in json.dumps(r)
    assert slot_is_free() and server.dec.prefills == 0


def test_a_deeply_nested_body_is_refused_for_a_streamed_request_too(server):
    body = json.dumps({"stream": True, "messages": message(data_url(png()))}).encode()[:-1] + b',"x":' + b"[" * DEEP + b"}"
    s, _, r = chat(body)
    assert s == 400 and slot_is_free()


def test_a_body_at_the_limit_of_small_containers_does_not_run_out_of_memory(server):
    """Nothing else the parser can be given under the body limit is as costly as many empty containers (about 25 times the body in objects). Measure it."""
    import resource
    limit = S.max_body_bytes()
    body = b"[" + b"[]," * (limit // 3 - 2) + b"[]]"
    assert len(body) <= limit
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    s, _, r = chat(body)
    grew_mb = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1024
    assert s == 400 and "JSON object" in r["error"]["message"]
    assert grew_mb < 1500, grew_mb                                           # measured on the dev box: 515 MB at the default limit


# ---- shutdown closes the device only when no request is using it (review of PR 913, round 9) ---------------------------------------------

def test_close_when_idle_closes_once_when_the_slot_is_free_and_not_at_all_when_the_wait_runs_out():
    closed = []
    assert S._close_when_idle(lambda: closed.append(1), timeout=1) is True
    assert closed == [1] and slot_is_free()
    assert S.LOCK.acquire(blocking=False)                                    # a request holds the slot (its worker thread may be using the decoder)
    try:
        t0 = time.time()
        assert S._close_when_idle(lambda: closed.append(2), timeout=0.3) is False
        assert 0.25 < time.time() - t0 < 5 and closed == [1], "the device was closed while a request held the slot"
    finally:
        S.LOCK.release()


def test_a_shutdown_that_times_out_waiting_for_a_running_request_does_not_close_the_device_and_says_so(server, monkeypatch):
    """The thread of a request keeps using the decoder after its task is cancelled, so closing the device on a failed wait could pull the chip from under it."""
    monkeypatch.setattr(S, "CLOSE_WAIT_S", 0.5)
    gate, started, closed = threading.Event(), threading.Event(), []

    class Held(Script):
        def decode_static(self, token, traced=False):
            started.set()
            gate.wait(20)
            return super().decode_static(token, traced)

    S.STATE["decoder"] = Held(server.dec.ids)
    monkeypatch.setattr(S, "startup", lambda a: (lambda: closed.append("closed")))

    async def go():
        inbox, sent = asyncio.Queue(), []

        async def receive():
            return await inbox.get()

        async def send(msg):
            sent.append(msg["type"])
        life = asyncio.ensure_future(S.app({"type": "lifespan"}, receive, send))
        await inbox.put({"type": "lifespan.startup"})
        for _ in range(100):
            if "lifespan.startup.complete" in sent:
                break
            await asyncio.sleep(0.02)
        req = _Call(ask())
        while not started.is_set():
            await asyncio.sleep(0.05)
        await inbox.put({"type": "lifespan.shutdown"})
        await asyncio.wait_for(life, 15)
        assert closed == [], "the device was closed while a request thread was still using the decoder"
        assert "lifespan.shutdown.failed" in sent and "lifespan.shutdown.complete" not in sent
        gate.set()
        await req.finish()

    try:
        run_in_own_loop(go)
    finally:
        gate.set()


def test_the_shutdown_timeout_is_written_to_stderr(monkeypatch, capsys):
    monkeypatch.setattr(S, "CLOSE_WAIT_S", 0.2)
    assert S.LOCK.acquire(blocking=False)
    try:
        assert S._close_when_idle(lambda: None) is False
    finally:
        S.LOCK.release()
    err = capsys.readouterr().err
    assert "shutdown" in err and "still open" in err


def test_a_normal_shutdown_closes_the_device_once_and_completes(server, monkeypatch):
    closed = []
    monkeypatch.setattr(S, "startup", lambda a: (lambda: closed.append("closed")))

    async def go():
        inbox, sent = asyncio.Queue(), []

        async def receive():
            return await inbox.get()

        async def send(msg):
            sent.append(msg["type"])
        life = asyncio.ensure_future(S.app({"type": "lifespan"}, receive, send))
        await inbox.put({"type": "lifespan.startup"})
        await inbox.put({"type": "lifespan.shutdown"})
        await asyncio.wait_for(life, 15)
        return sent

    sent = run_in_own_loop(go)
    assert closed == ["closed"] and sent == ["lifespan.startup.complete", "lifespan.shutdown.complete"]


# ---- UTF-8 bytes held between tokens (review of PR 913, round 9) -------------------------------------------------------------------

class _CountingTok:
    """Wraps a tokenizer and counts what is handed to `decode`, to show how much work the text pieces cost."""

    def __init__(self, tok):
        self.tok, self.calls, self.ids_decoded = tok, 0, 0

    def decode(self, ids, *a, **k):
        self.calls += 1
        self.ids_decoded += len(ids)
        return self.tok.decode(ids, *a, **k)

    def __getattr__(self, name):
        return getattr(self.tok, name)


def _pieces_for(tok, ids):
    p = S._Pieces(tok)
    out = [p.add(i) for i in ids]
    out.append(p.flush())
    return p, out


def test_a_long_run_of_invalid_bytes_keeps_at_most_three_bytes_pending_and_costs_linear_work():
    """Review of PR 913, round 9: a complete U+FFFD also ends in U+FFFD, so the old test took it for an unfinished character and kept every invalid byte in
    `pending`, decoding the whole run again on every token (quadratic work, and one huge piece at the end)."""
    tok = _CountingTok(byte_tokenizer())
    n = 3000
    invalid = _ids_for_bytes(tok.tok, b"\xff" * n)
    p = S._Pieces(tok)
    biggest = 0
    for i in invalid:
        piece = p.add(i)
        biggest = max(biggest, len(piece))
        assert len(p.pending_bytes()) <= 3
    tail = p.flush()
    assert biggest <= 1 and tail == ""                                      # each invalid byte comes out as soon as it arrives
    assert tok.ids_decoded <= 3 * n and tok.calls <= 3 * n                  # the old code decoded n * (n + 1) / 2 = 4.5 million ids here


def _ids_for_bytes(tok, data):
    """Token ids of a byte-level tokenizer for the given raw bytes: one id per byte."""
    from tokenizers import pre_tokenizers
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    rev = {}
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))        # the GPT-2 byte-to-character table
    cs, n = list(bs), 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    for b, c in zip(bs, cs):
        rev[b] = chr(c)
    assert set(rev.values()) == set(alphabet)
    return [tok.token_to_id(rev[b]) for b in data]


def test_pieces_equal_the_old_decode_for_valid_and_for_broken_text():
    tok = byte_tokenizer()
    for text in ["", "<svg>plain ascii</svg>", "café 中文 \U0001f600 end", "é" * 50]:
        ids = tok.encode(text).ids
        _, out = _pieces_for(tok, ids)
        assert "".join(out) == tok.decode(ids) == text
    raw = b"ok \xe4\xb8 broken \xff\xfe \xe4\xb8\xad done \xf0\x9f"                       # invalid and incomplete sequences, a valid one, a cut one at the end
    ids = _ids_for_bytes(tok, raw)
    _, out = _pieces_for(tok, ids)
    assert "".join(out) == tok.decode(ids) == raw.decode("utf-8", "replace")


def test_a_character_split_across_tokens_comes_out_whole_and_late():
    tok = byte_tokenizer()
    ids = _ids_for_bytes(tok, "中".encode())                                           # three bytes, three tokens
    p = S._Pieces(tok)
    assert [p.add(i) for i in ids] == ["", "", "中"] and p.pending_bytes() == b""


def test_a_piece_is_never_longer_than_one_token_plus_the_three_held_bytes():
    """The 10-event bound on buffered output assumes this: a piece holds one token's bytes and at most three held ones."""
    tok = byte_tokenizer()
    ids = _ids_for_bytes(tok, b"\xe4\xb8" + b"\xff" * 200)
    p = S._Pieces(tok)
    assert max(len(p.add(i).encode()) for i in ids) <= 3 * (1 + 3)


# ---- options that used to be accepted and ignored without a word (review of PR 913, round 10) -------------------------------------------

def _with_image_url(**image_url):
    return {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url(png()), **image_url}}]}]}


def test_detail_auto_or_absent_is_served_like_a_plain_image_url(server):
    assert chat(_with_image_url())[0] == 200
    assert chat(_with_image_url(detail="auto"))[0] == 200


@pytest.mark.parametrize("detail", ["high", "low", "HIGH", 3, None, ""])
def test_a_detail_other_than_auto_is_refused_because_the_image_is_always_processed_the_same_way(server, detail):
    s, _, r = chat(_with_image_url(detail=detail))
    assert s == 400 and "detail" in r["error"]["message"] and server.dec.prefills == 0


def test_an_unknown_key_in_image_url_is_refused_and_named(server):
    s, _, r = chat(_with_image_url(resize="fit", other=1))
    assert s == 400 and "other" in r["error"]["message"] and "resize" in r["error"]["message"]


def test_an_unknown_key_on_a_part_or_a_message_is_refused_and_named(server):
    body = _with_image_url()
    body["messages"][0]["content"][0]["cache_control"] = {"type": "ephemeral"}
    s, _, r = chat(body)
    assert s == 400 and "cache_control" in r["error"]["message"]
    body = _with_image_url()
    body["messages"][0]["name"] = "alice"
    s, _, r = chat(body)
    assert s == 400 and "name" in r["error"]["message"]
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "lang": "en"},
                                                       {"type": "image_url", "image_url": {"url": data_url(png())}}]}]}
    s, _, r = chat(body)
    assert s == 400 and "lang" in r["error"]["message"]
    assert server.dec.prefills == 0


def test_a_request_with_only_text_and_one_image_url_still_works(server):
    s, _, r = chat({"messages": [{"role": "system", "content": "be brief"},
                                 {"role": "user", "content": [{"type": "text", "text": "redraw this"}, {"type": "image_url", "image_url": {"url": data_url(png()), "detail": "auto"}}]}]})
    assert s == 200 and r["choices"][0]["message"]["content"] == server.svg


def test_a_model_name_that_is_not_this_one_is_ignored_and_the_reply_says_so(server):
    s, _, r = chat(ask(model="gpt-4o"))
    assert s == 200 and any("model" in n and "gpt-4o" in n for n in r["notes"])
    s, _, r = chat(ask(model=S.MODEL_ID))
    assert s == 200 and not any("model" in n for n in r.get("notes", []))


# ---- device clean-up on the start-up and shutdown paths (review of PR 913, round 11) -----------------------------------------------------

def _startup_dir(tmp_path):
    mdir = tmp_path / "m"
    mdir.mkdir()
    (mdir / "model-00001-of-000001.safetensors").write_bytes(b"")
    byte_tokenizer().save(str(mdir / "tokenizer.json"))
    (mdir / "config.json").write_text(json.dumps({"language_config": {"eos_token_id": 1}}))
    return mdir


def _fake_ttnn(monkeypatch, *, open_device=None, close_device=None):
    import types
    closed = []
    fake = types.ModuleType("ttnn")
    fake.open_device = open_device or (lambda device_id=0, **kw: "dev")

    def close(dev):
        closed.append(dev)
        if close_device:
            close_device(dev)
    fake.close_device = close
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    return closed


class _Enc:
    @staticmethod
    def load(*a):
        return "encoder"


def _modules(monkeypatch, port):
    monkeypatch.setattr(S, "_load_module", lambda name: types_ns(Encoder=_Enc) if name == "unlimited_svg_encoder" else types_ns(UnlimitedSVGPort=port))


def test_a_failed_close_after_a_failed_port_build_does_not_hide_the_port_error(tmp_path, monkeypatch, capsys):
    """The close ran inside the except block, so an error from `close_device` replaced the error that caused the failure."""
    mdir = _startup_dir(tmp_path)

    def bad_close(dev):
        raise OSError("device busy on close")

    def boom(*a, **k):
        raise RuntimeError("weights did not fit")
    closed = _fake_ttnn(monkeypatch, close_device=bad_close)
    _modules(monkeypatch, boom)
    S.STATE.clear()
    with pytest.raises(RuntimeError, match="did not fit"):
        S.startup(S.settings({"UNLIMITED_SVG_MODEL_DIR": str(mdir)}))
    assert closed == ["dev"]
    err = capsys.readouterr().err
    assert "device busy on close" in err and "may still be open" in err
    S.STATE.clear()


def test_a_failure_after_the_port_is_built_closes_the_device(tmp_path, monkeypatch):
    """The `ready` line is written after the port is built; a closed stdout (BrokenPipeError) there used to leave the chip open."""
    mdir = _startup_dir(tmp_path)
    closed = _fake_ttnn(monkeypatch)
    _modules(monkeypatch, lambda *a, **k: object())

    class Broken:
        def write(self, *_):
            raise BrokenPipeError("the reader has gone")

        def flush(self):
            raise BrokenPipeError("the reader has gone")
    monkeypatch.setattr(sys, "stdout", Broken())
    S.STATE.clear()
    with pytest.raises(BrokenPipeError):
        S.startup(S.settings({"UNLIMITED_SVG_MODEL_DIR": str(mdir)}))
    assert closed == ["dev"]
    assert "decoder" not in S.STATE, "a failed start-up left a decoder in STATE for a closed device"
    S.STATE.clear()


def test_a_device_that_will_not_open_has_nothing_to_close_and_its_error_reaches_the_caller(tmp_path, monkeypatch):
    mdir = _startup_dir(tmp_path)

    def refuse(device_id=0, **kw):
        raise RuntimeError("trace region of 268435456 bytes refused")
    closed = _fake_ttnn(monkeypatch, open_device=refuse)
    _modules(monkeypatch, lambda *a, **k: object())
    S.STATE.clear()
    with pytest.raises(RuntimeError, match="trace region"):
        S.startup(S.settings({"UNLIMITED_SVG_MODEL_DIR": str(mdir)}))
    assert closed == []
    S.STATE.clear()


def _lifespan(monkeypatch, startup, *messages):
    """Drive the lifespan with `startup` in place of the real one; returns what was sent as (type, message) pairs."""
    monkeypatch.setattr(S, "startup", startup)

    async def go():
        inbox, sent = asyncio.Queue(), []

        async def receive():
            return await inbox.get()

        async def send(msg):
            sent.append((msg["type"], msg.get("message")))
        life = asyncio.ensure_future(S.app({"type": "lifespan"}, receive, send))
        for m in messages:
            await inbox.put({"type": m})
        await asyncio.wait_for(life, 15)
        return sent
    return run_in_own_loop(go)


def test_a_failed_start_up_is_reported_as_failed_with_the_error_and_written_to_stderr(monkeypatch, capsys):
    def fails(a):
        raise RuntimeError("weights did not fit")
    sent = _lifespan(monkeypatch, fails, "lifespan.startup")
    assert [t for t, _ in sent] == ["lifespan.startup.failed"] and "weights did not fit" in sent[0][1] and "RuntimeError" in sent[0][1]
    assert "start-up failed" in capsys.readouterr().err


def test_a_device_that_fails_to_close_at_shutdown_is_reported_as_a_failed_shutdown_not_an_exception(monkeypatch, capsys):
    """A raise from `close_device` used to escape the lifespan task: no shutdown message, a traceback in the server's own logs, and the slot released."""
    def close():
        raise OSError("device busy on close")
    sent = _lifespan(monkeypatch, lambda a: close, "lifespan.startup", "lifespan.shutdown")
    kinds = [t for t, _ in sent]
    assert kinds == ["lifespan.startup.complete", "lifespan.shutdown.failed"], kinds
    assert "device busy on close" in sent[1][1]
    err = capsys.readouterr().err
    assert "device busy on close" in err and "may still be open" in err
    assert S.LOCK.acquire(blocking=False), "the slot was left held after a failed close"
    S.LOCK.release()


# ---- a start-up that is cancelled while the port builds (review of PR 913, round 12) --------------------------------------------------------

def _blocked_build_world(tmp_path, monkeypatch):
    """The real `startup` over a fake ttnn, with a port build that blocks until the test lets it go."""
    mdir = _startup_dir(tmp_path)
    closed = _fake_ttnn(monkeypatch)
    building, release = threading.Event(), threading.Event()

    def build(*a, **k):
        building.set()
        assert release.wait(30)
        return object()
    _modules(monkeypatch, build)
    monkeypatch.setenv("UNLIMITED_SVG_MODEL_DIR", str(mdir))
    S.STATE.clear()
    return closed, building, release


def _wait_for(cond, seconds=10):
    deadline = time.time() + seconds
    while time.time() < deadline and not cond():
        time.sleep(0.02)
    return cond()


def test_a_start_up_cancelled_while_the_port_builds_closes_the_device_it_opened_once(tmp_path, monkeypatch):
    """The start-up runs in an executor thread. Cancelling the lifespan task does not stop that thread, so it went on to open the chip and return a
    close function that nobody held."""
    closed, building, release = _blocked_build_world(tmp_path, monkeypatch)
    sent = []

    async def go():
        inbox = asyncio.Queue()

        async def receive():
            return await inbox.get()

        async def send(msg):
            sent.append(msg["type"])
        life = asyncio.ensure_future(S.app({"type": "lifespan"}, receive, send))
        await inbox.put({"type": "lifespan.startup"})
        while not building.is_set():
            await asyncio.sleep(0.02)
        life.cancel()
        with pytest.raises(asyncio.CancelledError):
            await life
        assert closed == [], "the device was closed before the build ended"
        release.set()
        for _ in range(500):
            if closed:
                break
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.3)                                    # a second close, if there were one, would show here
    try:
        run_in_own_loop(go)
    finally:
        release.set()
    assert closed == ["dev"], closed
    assert "lifespan.startup.complete" not in sent
    S.STATE.clear()


def test_the_cancel_takes_the_close_function_of_a_start_up_that_had_already_delivered_it_once():
    """The other order: the thread has already delivered its close function when the cancel arrives. The cancel hands it to the caller, which closes it."""
    close = lambda: None  # noqa: E731
    hand = S._StartupHandoff()
    assert S._deliver_startup(hand, close) is close
    assert S._abandon_startup(hand) is close
    assert S._abandon_startup(hand) is None                         # a second cancel has nothing to close


def test_a_start_up_that_ends_after_the_cancel_closes_its_own_device(monkeypatch):
    closed = []
    hand = S._StartupHandoff()
    assert S._abandon_startup(hand) is None                         # the cancel came first: nothing delivered yet
    assert S._deliver_startup(hand, lambda: closed.append("c")) is None
    assert closed == ["c"]


def test_a_start_up_that_finished_just_before_the_cancel_is_closed_off_the_event_loop_once(monkeypatch):
    """The loop is held while the thread finishes, so the cancel reaches the task with the close function already delivered."""
    closed, built, hold, loop_thread = [], threading.Event(), threading.Event(), []

    def start(a):
        built.set()
        hold.wait(5)                                                # the thread waits until the test has the loop blocked
        return lambda: closed.append(threading.current_thread() is loop_thread[0])
    monkeypatch.setattr(S, "startup", start)

    async def go():
        loop_thread.append(threading.current_thread())
        inbox = asyncio.Queue()

        async def receive():
            return await inbox.get()

        async def send(msg):
            pass
        life = asyncio.ensure_future(S.app({"type": "lifespan"}, receive, send))
        await inbox.put({"type": "lifespan.startup"})
        await asyncio.sleep(0.05)                                   # the task is waiting for the thread
        assert built.wait(5)
        hold.set()
        time.sleep(0.3)                                             # blocks the loop: the thread finishes and delivers, the task has not resumed
        life.cancel()
        with pytest.raises(asyncio.CancelledError):
            await life
        await asyncio.sleep(0.2)
    run_in_own_loop(go)
    assert closed == [False], closed                                # closed once, and not on the event loop's thread


def test_a_start_up_that_is_not_cancelled_hands_its_close_function_to_the_lifespan_and_shutdown_closes_once(monkeypatch):
    closed = []
    sent = _lifespan(monkeypatch, lambda a: (lambda: closed.append("c")), "lifespan.startup", "lifespan.shutdown")
    assert [t for t, _ in sent] == ["lifespan.startup.complete", "lifespan.shutdown.complete"] and closed == ["c"]


# ---- a lifespan task that is cancelled after start-up (review of PR 913, round 13) -----------------------------------------------------------

def test_a_lifespan_cancelled_after_start_up_closes_the_device_once(monkeypatch):
    """Cancelled while it waits for the shutdown message, the lifespan task used to end with the device still open."""
    closed = []
    monkeypatch.setattr(S, "startup", lambda a: (lambda: closed.append("c")))

    async def go():
        inbox, sent = asyncio.Queue(), []

        async def receive():
            return await inbox.get()

        async def send(msg):
            sent.append(msg["type"])
        life = asyncio.ensure_future(S.app({"type": "lifespan"}, receive, send))
        await inbox.put({"type": "lifespan.startup"})
        for _ in range(200):
            if "lifespan.startup.complete" in sent:
                break
            await asyncio.sleep(0.02)
        life.cancel()
        with pytest.raises(asyncio.CancelledError):
            await life
        return sent
    sent = run_in_own_loop(go)
    assert closed == ["c"] and "lifespan.shutdown.complete" not in sent


def test_a_lifespan_cancelled_during_shutdown_does_not_close_the_device_a_second_time(monkeypatch):
    closed, gate = [], threading.Event()

    def close():
        gate.wait(10)
        closed.append("c")
    monkeypatch.setattr(S, "startup", lambda a: close)

    async def go():
        inbox, sent = asyncio.Queue(), []

        async def receive():
            return await inbox.get()

        async def send(msg):
            sent.append(msg["type"])
        life = asyncio.ensure_future(S.app({"type": "lifespan"}, receive, send))
        await inbox.put({"type": "lifespan.startup"})
        await inbox.put({"type": "lifespan.shutdown"})
        await asyncio.sleep(0.3)                                  # the close is running in its thread and waits on the gate
        life.cancel()
        gate.set()
        with pytest.raises(asyncio.CancelledError):
            await life
        await asyncio.sleep(0.3)
    run_in_own_loop(go)
    assert closed == ["c"], closed


# ---- the cancelled lifespan must not block the event loop (review of PR 913, round 14) ---------------------------------------------------

def _cancel_with_a_request_running(monkeypatch, *, wait_s, cancels=1, release_after=None):
    """The lifespan is cancelled while a request holds the slot (its worker thread is held on a gate). Returns what the test needs to judge it."""
    monkeypatch.setattr(S, "CLOSE_WAIT_S", wait_s)
    gate, started, closed, out = threading.Event(), threading.Event(), [], {}

    class Held(Script):
        def decode_static(self, token, traced=False):
            started.set()
            gate.wait(30)
            return super().decode_static(token, traced)
    monkeypatch.setattr(S, "startup", lambda a: (lambda: closed.append("closed")))

    async def go():
        inbox, sent, ticks = asyncio.Queue(), [], [0]

        async def receive():
            return await inbox.get()

        async def send(msg):
            sent.append(msg["type"])

        gaps = [0.0]

        async def ticker():
            last = time.monotonic()
            while True:
                ticks[0] += 1
                await asyncio.sleep(0.01)
                now = time.monotonic()
                gaps[0] = max(gaps[0], now - last)           # the longest time the loop went without running this coroutine
                last = now
        life = asyncio.ensure_future(S.app({"type": "lifespan"}, receive, send))
        await inbox.put({"type": "lifespan.startup"})
        for _ in range(200):
            if "lifespan.startup.complete" in sent:
                break
            await asyncio.sleep(0.02)
        S.STATE["decoder"] = Held(S.STATE["decoder"].ids if S.STATE.get("decoder") else [])
        req = _Call(ask())
        while not started.is_set():
            await asyncio.sleep(0.02)
        tick = asyncio.ensure_future(ticker())
        for _ in range(cancels):
            life.cancel()
            await asyncio.sleep(0.1)
        before = ticks[0]
        out["pending_during_wait"] = not life.done()
        await asyncio.sleep(0.6)
        out["ticks_during_wait"] = ticks[0] - before
        out["max_gap"] = gaps[0]
        out["closed_during_wait"] = list(closed)
        if release_after:
            gate.set()
            out["request_status"] = await req.finish()
        try:
            await asyncio.wait_for(life, 20)
        except asyncio.CancelledError:
            out["life_cancelled"] = True
        if not release_after:
            gate.set()
            await req.finish()
        tick.cancel()
        out["closed"] = list(closed)
        out["slot_free"] = slot_is_free()
    try:
        run_in_own_loop(go, timeout=40)
    finally:
        gate.set()
    return out


def test_a_lifespan_cancelled_while_a_request_runs_keeps_the_loop_alive_and_closes_once_when_the_request_ends(server, monkeypatch):
    out = _cancel_with_a_request_running(monkeypatch, wait_s=5, release_after=True)
    assert out["max_gap"] < 0.4, f"the event loop was blocked for {out['max_gap']:.2f} s"
    assert out["ticks_during_wait"] >= 20 and out["pending_during_wait"] and out["closed_during_wait"] == []
    assert out["request_status"] == 200 and out["life_cancelled"] and out["slot_free"]
    assert out["closed"] == ["closed"], out


def test_a_second_cancel_of_the_lifespan_does_not_stop_the_wait_and_the_close_still_happens_once(server, monkeypatch):
    out = _cancel_with_a_request_running(monkeypatch, wait_s=5, cancels=3, release_after=True)
    assert out["max_gap"] < 0.4 and out["ticks_during_wait"] >= 20 and out["closed"] == ["closed"], out


def test_a_request_that_never_ends_gives_a_timeout_message_no_close_and_a_loop_that_never_blocked(server, monkeypatch, capsys):
    out = _cancel_with_a_request_running(monkeypatch, wait_s=0.8, release_after=False)
    assert out["max_gap"] < 0.4, f"the event loop was blocked for {out['max_gap']:.2f} s"
    assert out["ticks_during_wait"] >= 20 and out["life_cancelled"] and out["closed"] == [], out
    assert "shutdown timeout" in capsys.readouterr().err
