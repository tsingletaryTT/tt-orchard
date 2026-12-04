# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""End-to-end check of the Unlimited-SVG server on the CPU: real HTTP (uvicorn on 127.0.0.1), the real validator, the real host encoder and real
weights, with `cpu_decoder.CpuDecoder` (the torch mirror) in place of the chip. No chip, no lease, no network beyond the loopback socket.

    python check_server.py --model-dir DIR --cap shapes.pt --image shapes.png [--max-tokens 64] [--out result.json]

DIR holds `model-*.safetensors`, `tokenizer.json` and `config.json` of the pinned revision. The request is sent as a data URL. The generated token ids
are compared with the Hugging Face capture's ids (`ids` in the capture, greedy, bf16, CPU). Both sides are bf16 but the op order differs, so a near-tie can
flip a token; the result reports the length of the common prefix and the first difference, and it does not claim an exact match beyond that.
Exit code 0 when `build_result` finds evidence: status 200, a capture and a reply of at least 8 ids (the chip test's 8 decode steps), the first 8 ids equal,
non-empty text, token counts that agree with the ids returned, and the expected prompt length. A reply that stopped at `--max-tokens` (`finish_reason`
"length") can still pass, because the check compares a prefix. It exits 1 otherwise, and `why` in the output says each reason.

An older file at `--out` is moved to `<out>.previous` before anything runs (see `results.py`), and every way the run can end writes `--out`: an error anywhere (a
missing file, a server that does not start, a refused connection) writes `crash` and a failing result and exits 2, so a file at `--out` always belongs to this run.
"""
import argparse
import base64
import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

# torch, ttnn, PIL, tokenizers and safetensors are imported inside the recorded run, never here: an ImportError at the top would end the script before
# the older --out is moved aside and before a result is written (see results.py).

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "pkgsrc" / "runtime"))
sys.path.insert(0, str(HERE.parents[1] / "pkgsrc" / "server"))

import results  # noqa: E402


class ServerThread:
    """Runs a `uvicorn.Server` in a thread and waits for it to come up. A thread that dies while starting (a port in use, an import error)
    fails the wait at once with that error, and a server that never starts fails after `timeout` seconds, so the check cannot hang."""

    def __init__(self, server):
        self.server, self.error = server, None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        try:
            self.server.run()
        except BaseException as exc:  # noqa: BLE001  uvicorn calls sys.exit(1) when it cannot bind, which is a SystemExit
            self.error = exc

    def start(self, timeout: float = 120.0, poll: float = 0.05) -> None:
        self.thread.start()
        deadline = time.monotonic() + timeout
        while not self.server.started:
            if not self.thread.is_alive():
                why = f"{type(self.error).__name__}: {self.error}" if self.error is not None else "it returned without an error"
                raise RuntimeError(f"the server thread exited before it started ({why})") from self.error
            if time.monotonic() > deadline:
                raise TimeoutError(f"the server did not start within {timeout} s")
            time.sleep(poll)

    def stop(self, timeout: float = 10.0) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=timeout)


MIN_TOKENS = 8                      # the chip test's 8 decode steps; a reply or a capture shorter than this proves nothing
PROMPT_TOKENS = 1060                # prompt rows for any image: the encoder's image rows plus 3 (E.N_IMAGE_ROWS + 3, asserted in tests/test_unlimited_svg_encoder.py)


def build_result(status, reply, ref, min_tokens: int = MIN_TOKENS, prompt_tokens: int = PROMPT_TOKENS) -> dict:
    """The check's result and verdict from the server's answer, with no I/O so a test can feed it any reply. `res["pass"]` is true only when there is
    evidence: the reference holds at least `min_tokens` ids, the reply returned at least that many, the first `min_tokens` match the reference, the text
    is not empty, the reported token counts agree with the ids returned, and the prompt had the length expected for the check image. `res["why"]` lists
    every reason it did not pass. A reply that does not have the expected shape (no choice, no ids, no usage) fails with a reason; it does not raise."""
    why = []
    try:
        choice = reply["choices"][0]
        ids = choice["token_ids"]
        text = choice["message"]["content"]
        finish = choice["finish_reason"]
        usage = reply["usage"]
        got_prompt, got_completion = usage["prompt_tokens"], usage["completion_tokens"]
        if not isinstance(ids, list) or not isinstance(text, str):
            raise TypeError("token_ids must be a list and content a string")
    except (KeyError, IndexError, TypeError) as exc:
        return {"status": status, "pass": False, "why": [f"the reply does not have the expected shape: {type(exc).__name__}: {str(exc)[:100]}"]}
    ref = list(ref)
    compared = min(len(ids), len(ref))
    n = 0
    while n < compared and ids[n] == ref[n]:
        n += 1
    if status != 200:
        why.append(f"status is {status}, expected 200")
    if len(ref) < min_tokens:
        why.append(f"the capture holds {len(ref)} ids, fewer than the {min_tokens} the check needs")
    if len(ids) < min_tokens:
        why.append(f"the reply returned {len(ids)} ids, fewer than {min_tokens}")
    if n < min_tokens:
        why.append(f"only {n} leading ids match the capture, fewer than {min_tokens}")
    if not text.strip():
        why.append("the reply text is empty")
    if got_completion != len(ids):
        why.append(f"usage.completion_tokens is {got_completion} but {len(ids)} ids came back")
    if got_prompt != prompt_tokens:
        why.append(f"prompt_tokens is {got_prompt}, expected {prompt_tokens}")
    if finish not in ("stop", "length"):
        why.append(f"finish_reason is {finish!r}")
    return {"status": status, "finish_reason": finish, "completion_tokens": len(ids), "prompt_tokens": got_prompt, "common_prefix_with_capture": n,
            "compared": compared, "first_difference": None if n == compared else {"index": n, "got": ids[n], "capture": ref[n]}, "timings": reply.get("timings"),
            "text_head": text[:200], "pass": not why, "why": why}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--cap", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    results.move_aside(a.out)                  # an older result must not stand for this run; see results.py
    res = {}
    return results.run_recorded(res, lambda: _run(a, res), a.out)


def post_json(url, body: bytes, timeout):
    """(status, parsed JSON or {}) of a POST. An HTTP error status is returned (it is not raised), so the verdict sees it; a body that is not JSON gives {}
    (the verdict then fails on the reply's shape). A connection error is raised and ends up in `crash`."""
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status, raw = r.status, r.read()
    except urllib.error.HTTPError as exc:
        status, raw = exc.code, exc.read()
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = {}
    return status, parsed


def _run(a, res) -> int:
    import torch
    import cpu_decoder
    import unlimited_svg_asgi as S
    import unlimited_svg_encoder as E
    import uvicorn
    from tokenizers import Tokenizer
    mdir = Path(a.model_dir)
    weights = sorted(mdir.glob("model*.safetensors"))
    assert len(weights) == 1
    cap = torch.load(a.cap, weights_only=False)             # trusted: written on this machine by hf_capture.py
    t = time.time()
    S.STATE.update(tok=Tokenizer.from_file(str(mdir / "tokenizer.json")), eos={1}, max_len=8192)
    S.STATE["limits"] = {k: v for k, v in S.settings({}).items() if k in ("max_image_bytes", "max_pixels", "max_side", "max_tokens")}
    S.STATE["encoder"] = E.Encoder.load(str(weights[0]), str(mdir / "tokenizer.json"))
    S.STATE["decoder"] = cpu_decoder.CpuDecoder(str(weights[0]))
    load_s = time.time() - t
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(uvicorn.Config(S.app, host="127.0.0.1", port=port, lifespan="off", log_level="warning"))
    st = ServerThread(server)
    try:
        st.start()                              # raises at once if the thread dies, or after the bound if the server never comes up
        raw = Path(a.image).read_bytes()
        body = json.dumps({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(raw).decode()}}]}],
                           "max_tokens": a.max_tokens, "return_token_ids": True}).encode()
        t = time.time()
        status, reply = post_json(f"http://127.0.0.1:{port}/v1/chat/completions", body, 7200)
    finally:
        st.stop()
    wall = time.time() - t
    res.update(build_result(status, reply, cap["ids"]))
    res.update({"wall_s": round(wall, 1), "load_s": round(load_s, 1)})
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
