# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The ASGI front end of the Unlimited-SVG package (baidu/Unlimited-SVG), for a v6 thin bundle of kind `tt-dit-server`.

The model turns one image into SVG text. The image side (SAM, CLIP, projector) runs on the host in torch (`unlimited_svg_encoder.py`).
The 12-layer decoder runs on one Blackhole chip (`unlimited_svg_port.py`). Both ship next to this file in `extra_code/`. The weights stay
on the Hugging Face Hub: the app downloads the pinned revision on first start (`HF_MODEL` and `TT_MODEL_WEIGHTS_REVISION` are set by run.sh).

    GET  /health               200 {"status": "ok", ...}
    GET  /v1/models
    POST /v1/chat/completions  messages (one image_url part, a data URL), max_tokens or max_completion_tokens, stream

A request carries the image the way OpenAI vision requests do:

    {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}]}], "max_tokens": 4096}

The rules, each answered with a 400 and a sentence that says what to change:
  * exactly one image part in the whole request, in a user message; its URL must be a `data:` URL holding a PNG, JPEG, WebP, GIF or BMP.
    The server never fetches a URL, and it never runs code that came with the model repository (`infer()` passes model output to `eval()`);
  * the image is limited in bytes, in pixels and in each side (see below), and its header is checked before any pixel is decoded;
  * text parts are accepted and ignored (the model's prompt is fixed: `<image> SVG:`), as are system messages. The reply says so in `notes`;
  * decoding is greedy. `temperature`, `top_p` and `seed` are checked and ignored, and the reply says so in `notes`;
  * a key the server does not read is refused in the same way: an extra key on a message, on a part or on the `image_url` object, and a `detail` other
    than `auto`. The image is always processed the same way, so another `detail` would be accepted and ignored. `model` is not checked against this
    server's name; a different name is served anyway and the reply says so in `notes`;
  * any field the server does not know is refused. Ignoring `tools`, `n` or `response_format` would answer a different question.

The reply is the generated SVG text in `choices[0].message.content`. `finish_reason` is `stop` when the model ended the text itself and `length`
when `max_tokens` or the context limit cut it; text cut at the limit is not valid SVG. One request runs at a time: a second one gets 503 with
Retry-After at once. The work runs in a worker thread, so /health answers while a request generates. A client that leaves ends the request at the
next token and frees the slot. The slot is held until the response has gone out and the worker job has ended: the events of a stream pass through a queue of at
most 8 (`STREAM_QUEUE_MAX`), the decoder waits when it is full, and a client that stops reading for 120 s (`SEND_TIMEOUT_S`) is dropped. The buffered output of a
stream is therefore at most 10 events (8 queued, one being sent, one in the worker's hand): about 2.3 KB for typical tokens and about 10 KB if every event
carried a 128-character token of escaped non-ASCII text.

Settings come from the environment (uvicorn passes no flags):

    UNLIMITED_SVG_MODEL_DIR        a directory with config.json, model-*.safetensors and tokenizer.json (default: the pinned revision, downloaded)
    UNLIMITED_SVG_MAX_LEN          context limit in tokens, prompt included (default 8192, at most 32768; a multiple of 128)
    UNLIMITED_SVG_MAX_TOKENS       default `max_tokens` when a request gives none (default 4096)
    UNLIMITED_SVG_MAX_IMAGE_BYTES  largest decoded image file (default 16 MiB, at most 64 MiB)
    UNLIMITED_SVG_MAX_PIXELS       most pixels in the image, width times height (default 40,000,000, at most 100,000,000)
    UNLIMITED_SVG_MAX_SIDE         longest side in pixels (default 12,000, at most 30,000)
    UNLIMITED_SVG_TRACE_REGION_MB  the device's trace region in MB (default 256, the size the chip runs used; from 64 to 4096)

The decoder runs from a ttnn trace (PR 911's port, `moe_decode="sparse"`). Each request calls `reset()`, `prefill(embeds)`, `enable_trace()` (once the first
token needs a step) and then `decode_static(token, traced=True)` per token. If the port reports itself unusable (`port.unusable`, set when a failed trace
capture or release could not be undone) the server answers 503 to every chat request and to /health, and stays that way until it is restarted.

The device opens when the server starts (the ASGI lifespan) and closes when it stops. At shutdown the server waits up to 600 s for a running request (the slot is
held until the request's worker thread has ended) and closes the device only when it got the slot. If the wait runs out it does not close the device, writes
"shutdown timeout" to stderr and answers the lifespan with `lifespan.shutdown.failed`; the process then exits with the chip still open.
"""
import asyncio
import base64
import binascii
import concurrent.futures
import importlib.util
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_ID = "baidu/Unlimited-SVG"
PINNED_REVISION = "b639846504cd82058351bd2db65da17c4a848b6c"      # used when run.sh has not set TT_MODEL_WEIGHTS_REVISION
# Only the files the package reads are downloaded. The repository's Python files (modeling_*.py, deepencoder.py and the rest) are not fetched, so
# nothing that could run them is on disk even by accident.
DOWNLOAD_PATTERNS = ["config.json", "tokenizer.json", "model*.safetensors", "LICENSE"]
EOS_FALLBACK = 1
IMAGE_FORMATS = ("PNG", "JPEG", "WEBP", "GIF", "BMP")
MIME_TO_FORMAT = {"image/png": "PNG", "image/jpeg": "JPEG", "image/jpg": "JPEG", "image/webp": "WEBP", "image/gif": "GIF", "image/bmp": "BMP"}
DATA_URL = re.compile(r"data:([a-z]+/[a-z0-9.+-]+);base64,", re.IGNORECASE)
MAX_JSON_OVERHEAD = 64 * 1024     # room in the request body for everything except the image
CLOSE_WAIT_S = 600.0              # shutdown waits this long for a running request before it closes the model anyway
LOCK = threading.Lock()
STREAM_QUEUE_MAX = 8              # events the decode job may have queued for the sender; plus one in the sender's hand and one in the job's, at most 10 exist
SEND_TIMEOUT_S = 120.0            # the longest one send to the client may take before the request is dropped; the request holds the single slot until it is sent
SEND_POLL_S = 0.1                 # how often a waiting send looks for a client that has left
BODY_READ_TIMEOUT_S = 120.0       # the longest a client may take to send its whole body; the request holds the single slot while it does
STATE = {}

# Hard ceilings for the environment settings: a setting above one is refused at start-up, so a typo cannot open the server to a decompression bomb.
CEIL = {"max_len": 32768, "max_image_bytes": 64 << 20, "max_pixels": 100_000_000, "max_side": 30_000}


def _env_int(e, name, default, lo, hi):
    raw = e.get(name)
    if raw is None or raw == "":
        return default
    try:
        v = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be a whole number, got {raw!r}") from None
    if not lo <= v <= hi:
        raise ValueError(f"{name} must be from {lo} to {hi}, got {v}")
    return v


def settings(environ=None):
    e = os.environ if environ is None else environ
    a = {"model_dir": e.get("UNLIMITED_SVG_MODEL_DIR") or None,
         "max_len": _env_int(e, "UNLIMITED_SVG_MAX_LEN", 8192, 1280, CEIL["max_len"]),
         "max_image_bytes": _env_int(e, "UNLIMITED_SVG_MAX_IMAGE_BYTES", 16 << 20, 1, CEIL["max_image_bytes"]),
         "max_pixels": _env_int(e, "UNLIMITED_SVG_MAX_PIXELS", 40_000_000, 1, CEIL["max_pixels"]),
         "max_side": _env_int(e, "UNLIMITED_SVG_MAX_SIDE", 12_000, 1, CEIL["max_side"]),
         "trace_region_mb": _env_int(e, "UNLIMITED_SVG_TRACE_REGION_MB", 256, 64, 4096)}
    if a["max_len"] % 128:
        raise ValueError("UNLIMITED_SVG_MAX_LEN must be a multiple of 128 (the decoder's attention key chunk)")
    a["max_tokens"] = _env_int(e, "UNLIMITED_SVG_MAX_TOKENS", 4096, 1, a["max_len"])
    return a


class RequestError(ValueError):
    """A request the server refuses. The message goes to the client, so it names the field and says what to change."""


# The fields the server honours or knowingly ignores. Any other field is refused with a 400.
ALLOWED_FIELDS = {"messages", "model", "max_tokens", "max_completion_tokens", "stream", "stream_options", "temperature", "top_p", "seed", "n",
                  "return_token_ids"}
IGNORED_SAMPLING = ("temperature", "top_p", "seed")


def _limits():
    """The image limits in force (the settings, or the defaults before start-up has run)."""
    return STATE.get("limits") or settings({})


def max_body_bytes(limits=None) -> int:
    """The largest request body: a base64 image of the largest allowed size, plus room for the rest of the JSON."""
    lim = limits or _limits()
    return (lim["max_image_bytes"] + 2) // 3 * 4 + MAX_JSON_OVERHEAD


def _only_keys(obj, allowed, where):
    """Refuse a key the server would otherwise take and ignore. The message names the keys and says which ones are read."""
    extra = sorted(str(k) for k in obj if k not in allowed)
    if extra:
        raise RequestError(f"{where}: unsupported key(s) {', '.join(extra[:5])}; the server reads only {', '.join(sorted(allowed))}"[:300])


def _image_part(part, where):
    if not isinstance(part, dict):
        raise RequestError(f"{where} must be an object")
    kind = part.get("type")
    if kind == "text":
        _only_keys(part, ("type", "text"), where)
        if not isinstance(part.get("text"), str):
            raise RequestError(f"{where}: a text part needs a string `text`")
        return None
    if kind != "image_url":
        raise RequestError(f"{where}: part type must be 'text' or 'image_url', got {kind!r}"[:200])
    _only_keys(part, ("type", "image_url"), where)
    iu = part.get("image_url")
    if isinstance(iu, dict):
        _only_keys(iu, ("url", "detail"), f"{where}.image_url")
        # The image is always processed the same way (the encoder has no low-detail mode), so a different `detail` would be accepted and
        # ignored. "auto" is what clients send when they say nothing, so it is the only value that matches what the server does.
        if "detail" in iu and iu["detail"] != "auto":
            raise RequestError(f"{where}.image_url.detail must be 'auto' or absent: the image is always processed the same way")
        url = iu.get("url")
    else:
        url = iu if isinstance(iu, str) else None
    if not isinstance(url, str):
        raise RequestError(f"{where}: image_url needs a string `url` (or an object with one)")
    return url


def extract_image_url(messages) -> tuple[str, bool]:
    """The one image URL in `messages`, and whether any text or system content was ignored. Raises RequestError for anything else."""
    if not isinstance(messages, list) or not messages:
        raise RequestError("messages must be a non-empty list")
    urls, ignored = [], False
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            raise RequestError(f"messages[{i}] must be an object")
        _only_keys(m, ("role", "content"), f"messages[{i}]")
        role, content = m.get("role"), m.get("content")
        if role not in ("user", "system"):
            raise RequestError(f"messages[{i}].role must be 'user' or 'system' (the model answers one image; it has no conversation)")
        if isinstance(content, str):
            parts = [{"type": "text", "text": content}]
        elif isinstance(content, list):
            parts = content
        else:
            raise RequestError(f"messages[{i}].content must be a string or a list of parts")
        for j, p in enumerate(parts):
            url = _image_part(p, f"messages[{i}].content[{j}]")
            if url is None:
                ignored = True
                continue
            if role != "user":
                raise RequestError(f"messages[{i}]: an image must be in a user message")
            urls.append(url)
        if role == "system":
            ignored = True
    if len(urls) != 1:
        raise RequestError(f"the request must hold exactly one image_url part, found {len(urls)}")
    return urls[0], ignored


def decode_data_url(url: str, max_bytes: int) -> tuple[bytes, str]:
    """(image file bytes, PIL format name) from a `data:image/...;base64,` URL. Never fetches anything. The size is checked on the encoded text first,
    so a large URL costs no decode."""
    if not url.lower().startswith("data:"):
        raise RequestError("image_url.url must be a data: URL with base64 content; the server does not fetch URLs")
    m = DATA_URL.match(url)
    if not m:
        raise RequestError("image_url.url must look like data:image/png;base64,<data>")
    fmt = MIME_TO_FORMAT.get(m.group(1).lower())
    if fmt is None:
        raise RequestError(f"the image type {m.group(1)!r} is not accepted; send PNG, JPEG, WebP, GIF or BMP")
    b64 = url[m.end():]
    if len(b64) * 3 // 4 > max_bytes + 2:
        raise RequestError(f"the image is larger than {max_bytes} bytes")
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError):
        raise RequestError("the image data is not valid base64") from None
    if not raw:
        raise RequestError("the image data is empty")
    if len(raw) > max_bytes:
        raise RequestError(f"the image is {len(raw)} bytes and the limit is {max_bytes}")
    return raw, fmt


def open_checked_image(raw: bytes, limits: dict, expect_format=None):
    """Open image bytes with PIL. The header gives the size, which is checked against the limits before any pixel is decoded (a decompression
    bomb is small on disk and huge in memory). Returns a fully decoded PIL image. Raises RequestError."""
    import io
    import warnings
    from PIL import Image
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)       # the explicit size check below decides
            im = Image.open(io.BytesIO(raw), formats=list(IMAGE_FORMATS))
    except Image.DecompressionBombError:
        raise RequestError(f"the image has more than {2 * Image.MAX_IMAGE_PIXELS} pixels (decompression bomb limit)") from None
    except Exception:  # noqa: BLE001  PIL raises OSError, SyntaxError, ValueError, UnidentifiedImageError and others for a bad file
        raise RequestError("the image could not be read as PNG, JPEG, WebP, GIF or BMP") from None
    try:
        if expect_format is not None and im.format != expect_format:
            raise RequestError(f"the data URL says {expect_format} but the image is {im.format}")
        w, h = im.size
        if not (isinstance(w, int) and isinstance(h, int) and w >= 1 and h >= 1):
            raise RequestError("the image has no size")
        if w > limits["max_side"] or h > limits["max_side"]:
            raise RequestError(f"the image is {w} by {h} pixels and the longest side may be {limits['max_side']}")
        if w * h > limits["max_pixels"]:
            raise RequestError(f"the image is {w * h} pixels and the limit is {limits['max_pixels']}")
        try:
            im.load()
        except Exception:  # noqa: BLE001  a truncated or corrupt file
            raise RequestError("the image could not be decoded (the file is damaged or cut short)") from None
        return im
    except BaseException:
        im.close()
        raise


def parse_request(body: bytes, limits=None) -> dict:
    """The checked fields of a chat request. Raises RequestError with a message for the client. The image is not decoded here, only located."""
    lim = limits or _limits()
    try:
        obj = json.loads(body)
    except ValueError as exc:
        raise RequestError(f"the body is not JSON: {str(exc)[:100]}") from None
    except RecursionError:
        # A body of 100,000 opening brackets is far under the size limit and nests past the interpreter's limit. (A MemoryError is not reachable under the
        # limit: the costliest body, many empty containers, built about 515 MB from a 21 MiB body when measured, and the single slot means one parse at a time.)
        raise RequestError("the body is not JSON the server can read: it nests too deeply") from None
    if not isinstance(obj, dict):
        raise RequestError("the body must be a JSON object")
    unknown = sorted(str(k) for k in obj if k not in ALLOWED_FIELDS)
    if unknown:
        raise RequestError(f"unsupported field(s): {', '.join(unknown[:5])}")
    if "n" in obj and (isinstance(obj["n"], bool) or not isinstance(obj["n"], int) or obj["n"] != 1):
        raise RequestError("n must be 1: the server returns one completion")
    for flag in ("stream", "return_token_ids"):
        if flag in obj and not isinstance(obj[flag], bool):
            raise RequestError(f"{flag} must be true or false")
    include_usage = False
    if "stream_options" in obj:
        so = obj["stream_options"]
        if not isinstance(so, dict):
            raise RequestError("stream_options must be an object")
        if obj.get("stream") is not True:
            raise RequestError('stream_options is only allowed with "stream": true')
        unknown_so = sorted(str(k) for k in so if k != "include_usage")
        if unknown_so:
            raise RequestError(f"unsupported stream_options field(s): {', '.join(unknown_so[:5])}")
        if "include_usage" in so and not isinstance(so["include_usage"], bool):
            raise RequestError("stream_options.include_usage must be true or false")
        include_usage = so.get("include_usage", False)
    if "model" in obj and not isinstance(obj["model"], str):
        raise RequestError("model must be a string")
    model_note = obj.get("model") not in (None, MODEL_ID)
    url, ignored = extract_image_url(obj.get("messages"))
    mt = obj.get("max_completion_tokens", obj.get("max_tokens", lim.get("max_tokens", 4096)))
    if not isinstance(mt, int) or isinstance(mt, bool) or not 1 <= mt <= CEIL["max_len"]:
        raise RequestError(f"max_tokens must be a whole number from 1 to {CEIL['max_len']}")
    sampling = [k for k in IGNORED_SAMPLING if obj.get(k) is not None]
    t, p, s = obj.get("temperature"), obj.get("top_p"), obj.get("seed")
    if t is not None and (isinstance(t, bool) or not isinstance(t, (int, float)) or not 0 <= t <= 5):
        raise RequestError("temperature must be a number from 0 to 5")
    if p is not None and (isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 < p <= 1):
        raise RequestError("top_p must be a number above 0 and at most 1")
    if s is not None and (isinstance(s, bool) or not isinstance(s, int)):
        raise RequestError("seed must be a whole number")
    notes = []
    if ignored:
        notes.append("text and system messages are ignored: the prompt is fixed (<image> SVG:)")
    if sampling:
        notes.append(f"decoding is greedy; {', '.join(sampling)} ignored")
    if model_note:
        notes.append(f"model {obj['model'][:60]!r} is ignored: this server serves only {MODEL_ID}")
    return {"image_url": url, "max_tokens": mt, "stream": obj.get("stream", False), "return_token_ids": obj.get("return_token_ids", False),
            "include_usage": include_usage, "notes": notes}


# ------------------------------------------------------------------------------------------------ the model side ------------
def _load_module(name):
    """`name` from this file's directory (a bundle's extra_code/) or from the repository (../runtime, or scripts/unlimited_svg for the port)."""
    candidates = [HERE / f"{name}.py", HERE.parent / "runtime" / f"{name}.py"]
    if name == "unlimited_svg_port":
        candidates.append(HERE.parent.parent / "scripts" / "unlimited_svg" / "ttnn_port.py")
    for f in candidates:
        if f.is_file():
            spec = importlib.util.spec_from_file_location(name, f)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            return mod
    raise RuntimeError(f"{name}.py was not found next to this file or in the repository")


def _close_after_failure(close):
    """Close the device on the way out of a failed start-up. An error from the close is written to stderr and does not replace the error that caused
    the failure (the caller re-raises that one), so the log names the cause first and then says the chip may still be open."""
    try:
        close()
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"serve: start-up failed and close_device then raised {type(exc).__name__}: {str(exc)[:200]}; the device may still be open, "
                         "and the lease and any reset of the chip are the operator's\n")


class _StartupHandoff:
    """Who closes the device when the start-up thread and the awaiting lifespan task part ways. Cancelling the task does not stop the thread (an
    executor thread cannot be cancelled), so the thread can finish opening the chip after nobody is waiting for it. Exactly one side closes it, decided
    under `lock`: the thread when the cancel came first, the cancel when the thread had already delivered its close function."""

    def __init__(self):
        self.lock = threading.Lock()
        self.cancelled = False
        self.closer = None


def _deliver_startup(hand, close):
    """Called in the start-up thread with the close function of a finished start-up. Returns it when the lifespan is still waiting. When the lifespan
    was cancelled first, closes the device here and returns None."""
    with hand.lock:
        if not hand.cancelled:
            hand.closer = close
            return close
    _close_after_failure(close)
    return None


def _abandon_startup(hand):
    """Called when the lifespan task is cancelled while the start-up runs. Returns the close function of a start-up that had already delivered it
    (the caller closes the device, off the event loop; see `_finish_in_executor`), or None when the start-up is still running and will see `cancelled`
    and close itself. Takes the lock only to flip the flag, so it does not block."""
    with hand.lock:
        hand.cancelled = True
        close, hand.closer = hand.closer, None
    return close


async def _finish_in_executor(fn, *args):
    """Run `fn(*args)` in the default executor and wait for it to end, through any number of cancels of the awaiting task: the job is shielded, so a
    cancel does not abandon it, and the wait goes on. The event loop is never blocked: the slot wait and the close of a cancelled lifespan run in the
    thread. The caller re-raises its own CancelledError afterwards."""
    fut = asyncio.get_running_loop().run_in_executor(None, fn, *args)
    while True:
        try:
            return await asyncio.shield(fut)
        except asyncio.CancelledError:
            if fut.done():
                return fut.result()


def _startup_thread(a, hand):
    """The executor job of the lifespan: `startup(a)`, then the hand-off. A start-up that fails closes its own device (see `startup`)."""
    return _deliver_startup(hand, startup(a))


def startup(a):
    """Download the weights if needed, read the tokenizer and config, build the host encoder, open the chip and load the decoder.
    Returns a function that closes everything."""
    if not a["model_dir"]:
        from huggingface_hub import snapshot_download
        a["model_dir"] = snapshot_download(os.environ.get("HF_MODEL") or MODEL_ID, revision=os.environ.get("TT_MODEL_WEIGHTS_REVISION") or PINNED_REVISION,
                                           allow_patterns=DOWNLOAD_PATTERNS)
    mdir = Path(a["model_dir"])
    weights = sorted(mdir.glob("model*.safetensors"))
    if len(weights) != 1:
        raise RuntimeError(f"expected one model*.safetensors in the model directory, found {len(weights)}")
    from tokenizers import Tokenizer
    STATE["tok"] = Tokenizer.from_file(str(mdir / "tokenizer.json"))
    cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
    eos = (cfg.get("language_config") or {}).get("eos_token_id", EOS_FALLBACK)
    STATE["eos"] = {int(eos)} if isinstance(eos, int) else {int(x) for x in eos}
    STATE["max_len"], STATE["limits"] = a["max_len"], {k: a[k] for k in ("max_image_bytes", "max_pixels", "max_side", "max_tokens")}
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = a["max_pixels"]                  # PIL's own guard as a second layer under the explicit header check
    encoder_mod = _load_module("unlimited_svg_encoder")
    t0 = time.time()
    STATE["encoder"] = encoder_mod.Encoder.load(str(weights[0]), str(mdir / "tokenizer.json"))
    enc_s = time.time() - t0
    port_mod = _load_module("unlimited_svg_port")
    import ttnn
    dev = ttnn.open_device(device_id=0, trace_region_size=a["trace_region_mb"] << 20)      # the decode is replayed from a trace, which needs a trace region
    t0 = time.time()
    try:
        # "sparse" is the mode that ran with this call sequence on a chip (PR 911): the device routes and only the six chosen experts of a layer are read.
        dec = port_mod.UnlimitedSVGPort(dev, str(weights[0]), max_len=a["max_len"], moe_decode="sparse", log=lambda *_: None)
        STATE["decoder"] = dec
        # The ready line is inside the try: a closed stdout (BrokenPipeError) here would otherwise leave the chip open with no one to close it.
        print(json.dumps({"event": "ready", "model": MODEL_ID, "chips": 1, "mesh": "1x1", "max_len": a["max_len"], "encoder_load_seconds": round(enc_s, 1),
                          "decoder_load_seconds": round(time.time() - t0, 1), "decoding": "greedy", "moe_decode": "sparse", "traced": True,
                          "trace_region_mb": a["trace_region_mb"], "limits": STATE["limits"]}), flush=True)
    except BaseException:
        STATE.pop("decoder", None)
        _close_after_failure(lambda: ttnn.close_device(dev))
        raise

    def close():
        ttnn.close_device(dev)
    return close


def prepare(r, cancelled=None):
    """The worker-thread part before decoding: decode the image under the limits, then run the host encoder. Returns the prefill embeddings.
    Raises RequestError for a bad image (before any streamed byte is sent), or when `cancelled` is already set (the request is gone before its job
    started, so the encoder, which takes about a minute, is not run for nobody)."""
    if cancelled is not None and cancelled.is_set():
        raise RequestError("the request was cancelled before its image was prepared")
    lim = _limits()
    t0 = time.time()
    raw, fmt = decode_data_url(r["image_url"], lim["max_image_bytes"])
    im = open_checked_image(raw, lim, fmt)
    try:
        embeds = STATE["encoder"].embeds(im)
    finally:
        im.close()
    r["encode_s"] = time.time() - t0                          # image decoding and the host encoder, reported in `timings`
    return embeds


def _finite_argmax(logits) -> int:
    import torch
    x = logits.reshape(-1).float()
    if not bool(torch.isfinite(x).all()):
        raise RuntimeError("the decoder returned non-finite logits")
    return int(x.argmax())


def _byte_level_table():
    """Character to byte for the byte-level BPE alphabet (the GPT-2 table: printable bytes stand for themselves, the others are shifted to 256 and up)."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, n = list(bs), 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_BYTE_OF_CHAR = _byte_level_table()


class _Pieces:
    """Turns token ids into text pieces. The bytes of each token go through an incremental UTF-8 decoder (errors replaced), which keeps only an unfinished
    trailing sequence (at most 3 bytes) and returns every complete character, a complete U+FFFD for an invalid byte included, at once. The pieces joined equal
    `bytes.decode("utf-8", "replace")` of all the tokens' bytes, which is what the tokenizer's decode of all the ids gives. The work per token is constant: one
    decode of one id, and the held bytes are never decoded again. A piece is at most one token's bytes plus the three held ones."""

    def __init__(self, tok):
        import codecs
        self.tok = tok
        self.dec = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def _token_bytes(self, token_id: int) -> bytes:
        text = self.tok.decode([token_id])                   # one id: constant work, and nothing is held back on a whole character
        if "\ufffd" not in text:
            return text.encode("utf-8")                       # also right for a special token (decodes to nothing) and for added tokens
        name = self.tok.id_to_token(token_id)                 # a part of a character, or an invalid byte: the raw byte is the token's own
        if name is not None and all(ch in _BYTE_OF_CHAR for ch in name):
            return bytes(_BYTE_OF_CHAR[ch] for ch in name)
        return text.encode("utf-8")                           # a token that really contains U+FFFD

    def add(self, token_id: int) -> str:
        return self.dec.decode(self._token_bytes(token_id))

    def pending_bytes(self) -> bytes:
        """The bytes held back because they start a character that is not finished yet (never more than 3)."""
        return self.dec.getstate()[0]

    def flush(self) -> str:
        text = self.dec.decode(b"", final=True)               # a character still unfinished at the end becomes U+FFFD
        self.dec.reset()
        return text


def generate(embeds, r, timings, cancelled=None):
    """Yield (text piece, finish reason or None). Fills `timings`. Stops on the end token, the token budget or the context limit. Greedy."""
    if cancelled is not None and cancelled.is_set():       # a job that was queued for a request that is gone does no decoder work
        return
    dec, tok = STATE["decoder"], STATE["tok"]
    n_prompt = int(embeds.shape[0])
    limit = min(r["max_tokens"], STATE["max_len"] - n_prompt)
    if limit < 1:
        raise RequestError(f"the prompt is {n_prompt} tokens and the context limit is {STATE['max_len']}")
    # The port's sequence for a traced decode (PR 911): `reset` empties the cache in place and allocates nothing, `prefill` allocates and so drops any live
    # trace, `enable_trace` captures it again, and each later token is one replay. The capture waits for the first token that needs a step, so a prompt
    # whose first token ends the text does not pay for one.
    dec.reset()
    t0 = time.time()
    logits = dec.prefill(embeds)
    t1 = time.time()
    trace_on = False
    timings.update(prompt_tokens=n_prompt, prefill_s=t1 - t0, completion_tokens=0)
    pieces, ids, finish = _Pieces(tok), [], "length"
    timings["_ids_live"] = ids                   # the list grows as tokens are chosen; a stream reads the new part with each piece
    for step in range(limit):
        if cancelled is not None and cancelled.is_set():
            return
        nxt = _finite_argmax(logits)
        if nxt in STATE["eos"]:
            finish = "stop"
            break
        ids.append(nxt)
        timings["completion_tokens"] = len(ids)
        text = pieces.add(nxt)
        if text:
            yield text, None
        if step + 1 < limit:
            if not trace_on:
                t_cap = time.time()
                dec.enable_trace()
                timings["trace_s"] = time.time() - t_cap
                trace_on = True
            logits = dec.decode_static(nxt, traced=True)
    tail = pieces.flush()
    if tail:
        yield tail, None
    t2 = time.time()
    n = len(ids)
    timings["decode_s"] = t2 - t1
    timings["_ids"] = list(ids)
    timings["decode_tok_s"] = (n - 1) / (t2 - t1) if n > 1 and t2 > t1 else None
    yield "", finish


# ------------------------------------------------------------------------------------------------ HTTP plumbing -------------
def _set_done(future):
    if not future.done():
        future.set_result(None)


def _run_in_thread(loop, fn, *args):
    """Run fn(*args) in a worker thread. Returns (the result future, `done`). `done` resolves when the thread has finished, even if the task that
    awaits the result future is cancelled: cancelling that future does not stop the thread, so cleanup waits on `done`."""
    done = loop.create_future()

    def call():
        try:
            return fn(*args)
        finally:
            try:
                loop.call_soon_threadsafe(_set_done, done)
            except RuntimeError:        # the loop is already closed
                pass
    fut = loop.run_in_executor(None, call)
    # Shielded: cancelling the task that awaits the result must not cancel the executor job. A job cancelled while it is still queued never runs
    # `call()`, so `done` would never resolve and the cleanup (which waits on `done`) would wait for ever with the single request slot locked.
    fut.add_done_callback(lambda f: f.cancelled() or f.exception())       # an error nobody awaits any more is not reported as "never retrieved"
    return asyncio.shield(fut), done


async def _wait_done(done):
    """Wait until the worker thread has finished, however many times this task is cancelled meanwhile. Returns True when a cancellation arrived."""
    cancelled = False
    while not done.done():
        try:
            await asyncio.shield(done)
        except asyncio.CancelledError:
            cancelled = True
    return cancelled


def _close_when_idle(close, timeout=None):
    """Close the device once no request holds the slot. The slot is held until the request's worker thread has ended (see `_chat_route`), so a successful
    acquire means no thread is using the decoder. If the wait runs out the device is NOT closed: cancelling a request's task does not stop its thread, and
    closing the chip under it is worse than leaving it open. Returns True when the device was closed."""
    wait = CLOSE_WAIT_S if timeout is None else timeout
    if not LOCK.acquire(timeout=wait):
        sys.stderr.write(f"serve: shutdown timeout: a request still held the slot after {wait:g} s, so the device was not closed and is still open; "
                         "the lease and any reset of the chip are the operator's\n")
        return False
    try:
        close()
        return True
    finally:
        LOCK.release()


async def _reply(send, code, obj, headers=(), gone=None):
    """Send a JSON reply. `gone` (an Event) ends the wait for a client that has left; either way a client that does not read is dropped after SEND_TIMEOUT_S."""
    body = json.dumps(obj).encode()
    await _send_watching(send, {"type": "http.response.start", "status": code,
                                "headers": [(k.lower().encode(), v.encode()) for k, v in (*headers, ("Content-Type", "application/json"),
                                                                                           ("Content-Length", str(len(body))))]}, gone)
    await _send_watching(send, {"type": "http.response.body", "body": body}, gone)


async def _read_body(receive, limit):
    """The request body, or (None, reason). Stops reading once the body passes `limit`, so a large upload costs no more than `limit` bytes of memory."""
    chunks, size = [], 0                            # joined once at the end: `body += chunk` would copy everything read so far for every chunk
    while True:
        msg = await receive()
        if msg["type"] == "http.disconnect":
            return None, "disconnected"
        chunk = msg.get("body", b"")
        size += len(chunk)
        if size > limit:                            # checked per chunk, so an upload costs no more than the limit plus one chunk
            return None, "too large"
        chunks.append(chunk)
        if not msg.get("more_body"):
            body = b"".join(chunks)
            return (body, None) if body else (None, "empty")


def _obj(kind, cid, created, choice, extra=None):
    return {"id": cid, "object": kind, "created": created, "model": MODEL_ID, "choices": [] if choice is None else [choice], **(extra or {})}


def _round(timings):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in timings.items()}


def _complete(embeds, r, cid, created, cancelled=None):
    """Non-streaming: generate everything and return the reply object. The caller holds the slot until the reply has gone out."""
    timings, pieces, finish = {"encode_s": r.get("encode_s")}, [], "length"
    for piece, fin in generate(embeds, r, timings, cancelled):          # the slot is released by the route, after the reply has been sent
        pieces.append(piece)
        finish = fin or finish
    ids_out = timings.pop("_ids", None)
    timings.pop("_ids_live", None)
    n_out = timings.get("completion_tokens", 0)
    choice = {"index": 0, "message": {"role": "assistant", "content": "".join(pieces)}, "finish_reason": finish}
    if r["return_token_ids"] and ids_out is not None:        # an extension for checking the port against a reference, as vLLM has one
        choice["token_ids"] = ids_out
    n_prompt = timings.get("prompt_tokens", int(embeds.shape[0]))
    extra = {"usage": {"prompt_tokens": n_prompt, "completion_tokens": n_out, "total_tokens": n_prompt + n_out}, "timings": _round(timings)}
    if r["notes"]:
        extra["notes"] = r["notes"]
    return _obj("chat.completion", cid, created, choice, extra)


class _Abandoned(Exception):
    """The client has left, or has stopped reading for too long: the job that feeds the stream must stop."""


def _bounded_put(loop, queue, cancelled):
    """A `put` for the decode thread that waits while the queue is full (the sender is slower than the decoder) and gives up with `_Abandoned` as soon as
    `cancelled` is set. The wait is in short steps so that a client that left is noticed at once."""
    def put(item):
        fut = asyncio.run_coroutine_threadsafe(queue.put(item), loop)
        while True:
            try:
                return fut.result(timeout=SEND_POLL_S)
            except concurrent.futures.TimeoutError:
                if cancelled.is_set():
                    fut.cancel()
                    raise _Abandoned() from None
    return put


async def _send_watching(send, msg, gone=None):
    """`await send(msg)` but give up when `gone` (an Event set when the client leaves) is set, with `_Abandoned`, and after SEND_TIMEOUT_S, with
    asyncio.TimeoutError. A client that has stopped reading would otherwise hold the request, and with it the single slot, for ever; and a send that has
    not completed keeps the response in memory, so the slot is held until it has."""
    task = asyncio.ensure_future(send(msg))
    waited = 0.0
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=SEND_POLL_S)
            if done:
                return task.result()
            waited += SEND_POLL_S
            if gone is not None and gone.is_set():
                raise _Abandoned()
            if waited >= SEND_TIMEOUT_S:
                raise asyncio.TimeoutError()
    finally:
        if not task.done():
            task.cancel()


def _stream_worker(embeds, r, cid, created, put, cancelled):
    sse = lambda ch, extra=None: ("data: " + json.dumps(_obj("chat.completion.chunk", cid, created, ch, extra)) + "\n\n").encode()  # noqa: E731
    timings = {}
    gen = generate(embeds, r, timings, cancelled)
    try:
        # the first event carries the notes (what the server ignored), as a plain reply does
        put(sse({"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}, {"notes": r["notes"]} if r["notes"] else None))
        finish = "length"
        sent = 0                                  # how many token ids went out already (with return_token_ids, each chunk names the tokens since the last one)

        def new_ids():
            nonlocal sent
            live = timings.get("_ids_live") or []
            out, sent = list(live[sent:]), len(live)
            return {"token_ids": out} if r["return_token_ids"] else {}

        for piece, fin in gen:
            if cancelled.is_set():
                sys.stderr.write("serve: the client left before the response was complete\n")
                return
            if piece:
                put(sse({"index": 0, "delta": {"content": piece}, "finish_reason": None, **new_ids()}))
            finish = fin or finish
        last = sse({"index": 0, "delta": {}, "finish_reason": finish, **new_ids()})
        if r["include_usage"]:                    # stream_options.include_usage: one more chunk with no choices, then [DONE] (the OpenAI form)
            n_prompt, n_out = timings.get("prompt_tokens", int(embeds.shape[0])), timings.get("completion_tokens", 0)
            last += sse(None, {"usage": {"prompt_tokens": n_prompt, "completion_tokens": n_out, "total_tokens": n_prompt + n_out}})
        put(last + b"data: [DONE]\n\n")
    except _Abandoned:
        sys.stderr.write("serve: the client left or stopped reading; the stream was dropped\n")
    except Exception as exc:  # noqa: BLE001  a failure on the chip must reach the log; the stream then ends without [DONE]
        sys.stderr.write(f"serve: generation failed: {type(exc).__name__}: {exc}\n")
    finally:
        gen.close()
        if not cancelled.is_set():              # the end marker; a sender that has gone needs none and a full queue must not hold the job
            try:
                put(None)
            except _Abandoned:
                pass


async def _prepare_in_thread(loop, receive, r):
    """Run `prepare` in a worker thread while watching for a client that leaves. Returns (embeds or None, error message or None, client_left).
    The slot is held by the caller and is released by the caller when this returns no embeds."""
    left = []
    gone = threading.Event()                    # set when the client leaves or this task is cancelled; a job that has not started then does nothing

    async def watch():
        while True:
            if (await receive())["type"] == "http.disconnect":
                left.append(True)
                gone.set()
                return

    watcher = asyncio.ensure_future(watch())
    worker, done = _run_in_thread(loop, prepare, r, gone)
    try:
        embeds = await worker
        return embeds, None, bool(left)
    except RequestError as exc:
        return None, str(exc), bool(left)
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"serve: image preparation failed: {type(exc).__name__}: {exc}\n")
        return None, "", bool(left)
    finally:
        gone.set()
        watcher.cancel()
        await _wait_done(done)


def _declared_length(scope):
    """The body size the client declared in Content-Length, or None. Raises RequestError for a value that is not a plain decimal number."""
    values = {v for k, v in scope.get("headers") or () if k.lower() == b"content-length"}
    if not values:
        return None
    if len(values) > 1:
        raise RequestError("conflicting Content-Length headers")
    raw = next(iter(values))
    if not re.fullmatch(rb"[0-9]{1,30}", raw):
        raise RequestError("Content-Length is not a whole number")
    return int(raw)


UNUSABLE_MESSAGE = "the chip is unusable until the server is restarted (a trace failure could not be recovered from; the reason is in the server log)"


def _unusable_reason():
    """The decoder's own `unusable` reason, or None. The port sets it when a failed trace capture or release leaves the chip in a state it cannot repair; after
    that it refuses all work, and so does the server. Only a restart (a new process, a reset chip) clears it."""
    reason = getattr(STATE.get("decoder"), "unusable", None)
    if reason is not None and not STATE.get("unusable_logged"):
        STATE["unusable_logged"] = True
        sys.stderr.write(f"serve: the decoder is unusable and the server refuses requests until it is restarted: {reason}\n")
    return reason


async def _chat_route(scope, receive, send):
    if _unusable_reason() is not None:
        return await _reply(send, 503, {"error": {"message": UNUSABLE_MESSAGE}})
    # Admission first. The single slot is taken before any of the body is read, so a request that cannot be served costs no memory, and a request
    # that is still uploading holds the slot. The slot is released in one place, the `finally` below, and only when everything the request holds is
    # finished: the worker job has ended and the response has been sent in full or the client has gone. A client that stops reading therefore holds the slot
    # (until SEND_TIMEOUT_S), because the upload and the buffered output stay in memory while the send waits.
    if not LOCK.acquire(blocking=False):
        return await _reply(send, 503, {"error": {"message": "the server is busy with another request; retry shortly"}}, [("Retry-After", "5")])
    try:
        return await _serve_admitted(scope, receive, send)
    except asyncio.TimeoutError:
        sys.stderr.write(f"serve: the client did not read its response within {SEND_TIMEOUT_S:g} s; the request was dropped\n")
    finally:
        LOCK.release()


async def _serve_admitted(scope, receive, send):
    loop = asyncio.get_running_loop()
    limit = max_body_bytes()
    too_large = f"request body is larger than {limit} bytes (the image limit plus base64 overhead)"
    try:
        declared = _declared_length(scope)
    except RequestError as exc:
        return await _reply(send, 400, {"error": {"message": f"bad request: {exc}"}})
    if declared is not None and declared > limit:
        return await _reply(send, 413, {"error": {"message": too_large}})
    try:
        body, why = await asyncio.wait_for(_read_body(receive, limit), BODY_READ_TIMEOUT_S)
    except asyncio.TimeoutError:
        return await _reply(send, 408, {"error": {"message": "the request body did not arrive in time"}})
    if body is None:
        if why == "disconnected":
            return
        return await _reply(send, 413 if why == "too large" else 400,
                            {"error": {"message": "request body is empty" if why == "empty" else too_large}})
    try:
        r = parse_request(body)
    except RequestError as exc:
        return await _reply(send, 400, {"error": {"message": f"bad request: {exc}"}})
    cid, created = f"chatcmpl-{int(time.time() * 1000)}", int(time.time())
    embeds, err, left = await _prepare_in_thread(loop, receive, r)
    if left:                                     # the client left while the image was being prepared: nothing to send
        return
    if embeds is None:
        if err:
            return await _reply(send, 400, {"error": {"message": f"bad request: {err}"}})
        return await _reply(send, 500, {"error": {"message": "image preparation failed"}})
    if int(embeds.shape[0]) >= STATE["max_len"]:
        return await _reply(send, 400, {"error": {"message": f"the prompt is {int(embeds.shape[0])} tokens and the context limit is {STATE['max_len']}"}})
    if not r["stream"]:
        cancelled, left_ev, left_flag = threading.Event(), threading.Event(), []

        async def watch():                      # an abandoned request must stop generating and free the single slot
            while True:
                if (await receive())["type"] == "http.disconnect":
                    left_flag.append(True)
                    left_ev.set()
                    cancelled.set()
                    return

        watcher = asyncio.ensure_future(watch())      # it keeps watching while the reply is sent, so a client that left during the send is noticed
        try:
            worker, done = _run_in_thread(loop, _complete, embeds, r, cid, created, cancelled)
            try:
                status, payload = 200, await worker
            except RequestError as exc:
                status, payload = 400, {"error": {"message": f"bad request: {exc}"}}
            except Exception as exc:  # noqa: BLE001
                sys.stderr.write(f"serve: generation failed: {type(exc).__name__}: {exc}\n")
                status, payload = 500, {"error": {"message": f"generation failed: {type(exc).__name__}"}}
            finally:
                cancelled.set()
                await _wait_done(done)
            if left_flag:
                return
            try:
                return await _reply(send, status, payload, gone=left_ev)
            except _Abandoned:
                return
            except asyncio.TimeoutError:
                raise
            except Exception:  # noqa: BLE001  the connection may already be closed
                return
        finally:
            watcher.cancel()
    queue, cancelled = asyncio.Queue(maxsize=STREAM_QUEUE_MAX), threading.Event()
    put = _bounded_put(loop, queue, cancelled)

    async def watch_disconnect():
        while True:
            if (await receive())["type"] == "http.disconnect":
                cancelled.set()
                return

    watcher = asyncio.ensure_future(watch_disconnect())
    worker, done = _run_in_thread(loop, _stream_worker, embeds, r, cid, created, put, cancelled)
    try:
        await _send_watching(send, {"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]}, cancelled)
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), SEND_POLL_S)
            except asyncio.TimeoutError:
                if cancelled.is_set():           # the client left (or the job gave up) and no end marker is coming
                    break
                continue
            if item is None:
                break
            await _send_watching(send, {"type": "http.response.body", "body": item, "more_body": True}, cancelled)
        if not cancelled.is_set():
            await _send_watching(send, {"type": "http.response.body", "body": b""}, cancelled)
    except _Abandoned:
        pass                                     # the client left while a send was waiting
    finally:
        cancelled.set()
        watcher.cancel()
        await _wait_done(done)


async def _http(scope, receive, send):
    path, method = scope["path"].rstrip("/"), scope["method"]
    if method == "GET" and path == "/v1/models":
        return await _reply(send, 200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "baidu"}]})
    if method == "GET" and path == "/health":
        if _unusable_reason() is not None:
            return await _reply(send, 503, {"status": "unusable", "model": MODEL_ID, "detail": UNUSABLE_MESSAGE})
        return await _reply(send, 200, {"status": "ok", "model": MODEL_ID, "context": STATE.get("max_len")})
    if method == "POST" and path == "/v1/chat/completions":
        return await _chat_route(scope, receive, send)
    await _reply(send, 404, {"error": {"message": "not found"}})


async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        close = None
        shutting_down = False
        try:
            while True:
                msg = await receive()
                if msg["type"] == "lifespan.startup":
                    hand = _StartupHandoff()
                    try:
                        close = await asyncio.get_running_loop().run_in_executor(None, _startup_thread, settings(), hand)
                    except asyncio.CancelledError:
                        # the thread goes on; whichever side is second closes the device (see _StartupHandoff)
                        delivered = _abandon_startup(hand)
                        if delivered is not None:
                            await _finish_in_executor(_close_after_failure, delivered)
                        raise
                    except BaseException as exc:  # noqa: BLE001
                        sys.stderr.write(f"serve: start-up failed: {type(exc).__name__}: {exc}\n")
                        await send({"type": "lifespan.startup.failed", "message": f"{type(exc).__name__}: {exc}"})
                        return
                    await send({"type": "lifespan.startup.complete"})
                elif msg["type"] == "lifespan.shutdown":
                    closed = True
                    shutting_down = True
                    if close:
                        try:
                            closed = await asyncio.get_running_loop().run_in_executor(None, _close_when_idle, close)
                        except Exception as exc:  # noqa: BLE001  a close that raises is a failed shutdown, said in the lifespan protocol and in the log
                            sys.stderr.write(f"serve: shutdown failed: close_device raised {type(exc).__name__}: {str(exc)[:200]}; the device may still be open, "
                                             "and the lease and any reset of the chip are the operator's\n")
                            await send({"type": "lifespan.shutdown.failed", "message": f"close_device raised {type(exc).__name__}: {str(exc)[:200]}"})
                            return
                    if closed:
                        await send({"type": "lifespan.shutdown.complete"})
                    else:
                        await send({"type": "lifespan.shutdown.failed", "message": "shutdown timeout: a request was still running, the device was not closed"})
                    return
        except asyncio.CancelledError:
            # Cancelled while it waits for the next message (or while it sends the start-up reply): the shutdown message will not come, so the device
            # is closed here. A cancel during the shutdown itself finds the close already running in its thread, and it is not closed a second time.
            if close is not None and not shutting_down:
                sys.stderr.write("serve: the lifespan task was cancelled, closing the device\n")
                try:
                    # In the executor, so that a request that still holds the slot can run its own clean-up (which needs this loop) and release it.
                    await _finish_in_executor(_close_when_idle, close)
                except Exception as exc:  # noqa: BLE001
                    sys.stderr.write(f"serve: close_device raised {type(exc).__name__}: {str(exc)[:200]}; the device may still be open\n")
            raise
    elif scope["type"] == "http":
        await _http(scope, receive, send)
