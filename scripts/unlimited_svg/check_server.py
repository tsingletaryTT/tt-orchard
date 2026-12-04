# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""End-to-end check of the Unlimited-SVG server on the CPU: real HTTP (uvicorn on 127.0.0.1), the real validator, the real host encoder and real
weights, with `cpu_decoder.CpuDecoder` (the torch mirror) in place of the chip. No chip, no lease, no network beyond the loopback socket.

    python check_server.py --model-dir DIR --cap shapes.pt --image shapes.png [--max-tokens 64] [--out result.json]

DIR holds `model-*.safetensors`, `tokenizer.json` and `config.json` of the pinned revision. The request is sent as a data URL. The generated token ids
are compared with the Hugging Face capture's ids (`ids` in the capture, greedy, bf16, CPU). Both sides are bf16 but the op order differs, so a near-tie can
flip a token; the result reports the length of the common prefix and the first difference, and it does not claim an exact match beyond that.
Exit code 0 when the server answered 200 with a complete reply whose first 8 tokens match the capture (the same bar as the chip test's 8 decode steps), 1 otherwise.
"""
import argparse
import base64
import json
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "pkgsrc" / "runtime"))
sys.path.insert(0, str(HERE.parents[1] / "pkgsrc" / "server"))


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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--cap", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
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
    st.start()                                  # raises at once if the thread dies, or after the bound if the server never comes up
    raw = Path(a.image).read_bytes()
    body = json.dumps({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(raw).decode()}}]}],
                       "max_tokens": a.max_tokens, "return_token_ids": True}).encode()
    t = time.time()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=7200) as r:
            status, reply = r.status, json.loads(r.read())
    finally:
        st.stop()
    wall = time.time() - t
    ids = reply["choices"][0]["token_ids"]
    ref = cap["ids"]
    n = 0
    while n < min(len(ids), len(ref)) and ids[n] == ref[n]:
        n += 1
    res = {"status": status, "finish_reason": reply["choices"][0]["finish_reason"], "completion_tokens": len(ids), "prompt_tokens": reply["usage"]["prompt_tokens"],
           "common_prefix_with_capture": n, "compared": min(len(ids), len(ref)), "first_difference": None if n == min(len(ids), len(ref)) else {"index": n, "got": ids[n], "capture": ref[n]},
           "timings": reply.get("timings"), "wall_s": round(wall, 1), "load_s": round(load_s, 1), "text_head": reply["choices"][0]["message"]["content"][:200]}
    res["pass"] = status == 200 and n >= min(8, len(ref)) and reply["usage"]["prompt_tokens"] == 1060
    if a.out:
        Path(a.out).write_text(json.dumps(res) + "\n", encoding="utf-8")
    print(json.dumps(res))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
