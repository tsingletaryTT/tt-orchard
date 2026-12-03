# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Hardware test for ttnn_port.py: prefill on a captured input, per-layer comparison, then 8 teacher-forced decode steps.

Run under a gozer lease (this opens the chip). One Blackhole chip is enough (about 6 GB of weights and cache).

    python hw_test.py --weights W.safetensors --cap shapes.pt --out result.json [--layers N] [--router host|device]
                      [--decode-attn sdpa|matmul] [--expert-dtype bf16|bfp8] [--max-len 2048]

--layers N runs only the first N layers and compares only those layers (N=1 is the dense layer, N=2 adds the first MoE layer);
the logits are not compared then. The capture file is a `torch.load`-able dict written by hf_capture.py (keys: embeds,
layers_prefill, layers_decode, routes_prefill, routes_decode, logits_prefill, logits_decode, ids). It is trusted input
produced on this machine; it is loaded with weights_only=False because it holds tuples and a string.

Result JSON: config, timing, per-layer cosine and relative error for prefill and for each decode step, router agreement,
logits comparison, top-1 matches, and `verdict` with the thresholds used. Exit code 0 on pass, 1 on fail, 2 on a crash
(the traceback is also written to the JSON).
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Thresholds, chosen from the CPU mirror (docs/run-logs/2026-12-03-unlimited-svg-mirror.md in this PR): a bf16 mirror with its own
# routing reaches per-layer cosine >= 0.9989 free-running and logits cosine 0.9996; routing near-ties flip for 1 to 5 percent
# of tokens even on the CPU. A chip with fp32 accumulation should land near that; 0.995 leaves room for bf16 op differences
# without hiding a wrong layer (a wrong RoPE or a missing weight drops the cosine far below 0.99).
LAYER_COS_MIN = 0.995
LOGITS_COS_MIN = 0.995
DECODE_LOGITS_COS_MIN = 0.99


def cmp(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return {"cos": float(torch.nn.functional.cosine_similarity(a, b, dim=0)), "rel": float((a - b).norm() / b.norm()),
            "maxabs": float((a - b).abs().max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--cap", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--router", default="host", choices=["host", "device"])
    ap.add_argument("--decode-attn", default="sdpa", choices=["sdpa", "matmul"])
    ap.add_argument("--expert-dtype", default="bf16", choices=["bf16", "bfp8"])
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--decode-steps", type=int, default=8)
    ap.add_argument("--device-id", type=int, default=0)
    a = ap.parse_args()
    res = {"config": vars(a), "prefill": {}, "decode": {}}
    dev = None
    try:
        import ttnn
        import ttnn_port as P
        R = torch.load(a.cap, weights_only=False)
        full = a.layers == P.NL
        t0 = time.time()
        dev = ttnn.open_device(device_id=a.device_id)
        port = P.UnlimitedSVGPort(dev, a.weights, max_len=a.max_len, expert_dtype=a.expert_dtype, router=a.router,
                                  decode_attn=a.decode_attn, n_layers=a.layers, log=lambda m: print(m, flush=True))
        res["load_seconds"] = time.time() - t0
        # ---- prefill
        t0 = time.time()
        routes = {}

        def tap(i, h):
            res["prefill"][i] = cmp(h, R["layers_prefill"][i])
            if i > 0:
                ids = port.last_route[0]
                ref = R["routes_prefill"][i][0]
                routes[i] = float((ids.sort(-1).values == ref.sort(-1).values).all(-1).float().mean())
        lg = port.prefill(R["embeds"], tap=tap)
        res["prefill_seconds"] = time.time() - t0          # includes a host read back per layer
        res["router_set_match_prefill"] = routes
        if full:
            res["logits_prefill"] = {**cmp(lg, R["logits_prefill"]), "top1": int(lg.argmax()), "ref_top1": int(R["logits_prefill"].argmax())}
        # ---- decode, teacher forced on the reference ids so every step is comparable
        ids = R["ids"]
        times, ok = [], 0
        for s in range(a.decode_steps):
            cur, rm = {}, {}

            def dtap(i, h, cur=cur, rm=rm, s=s):
                cur[i] = cmp(h, R["layers_decode"][s][i])
                if i > 0:
                    rm[i] = bool((port.last_route[0].sort(-1).values == R["routes_decode"][s][i][0].sort(-1).values).all())
            t0 = time.time()
            lg = port.decode(ids[s], tap=dtap)
            times.append(time.time() - t0)
            rec = {"layers": cur, "router_set_match": rm}
            if full:
                rec["logits"] = cmp(lg, R["logits_decode"][s])
                rec["top1"], rec["ref_next"] = int(lg.argmax()), ids[s + 1]
                rec["match"] = rec["top1"] == rec["ref_next"]
                ok += rec["match"]
            res["decode"][s] = rec
        res["decode_seconds_per_step_with_readback"] = times
        # ---- verdict
        why = []
        for i, v in res["prefill"].items():
            if v["cos"] < LAYER_COS_MIN:
                why.append(f"prefill layer {i} cosine {v['cos']:.5f} < {LAYER_COS_MIN}")
        if full:
            if res["logits_prefill"]["top1"] != res["logits_prefill"]["ref_top1"]:
                why.append("prefill top-1 differs from the reference")
            if res["logits_prefill"]["cos"] < LOGITS_COS_MIN:
                why.append(f"prefill logits cosine {res['logits_prefill']['cos']:.5f} < {LOGITS_COS_MIN}")
            if ok != a.decode_steps:
                why.append(f"decode top-1 matched {ok} of {a.decode_steps} steps")
            for s, r in res["decode"].items():
                if r["logits"]["cos"] < DECODE_LOGITS_COS_MIN:
                    why.append(f"decode step {s} logits cosine {r['logits']['cos']:.5f} < {DECODE_LOGITS_COS_MIN}")
        res["verdict"] = {"pass": not why, "reasons": why, "thresholds": {"layer_cos_min": LAYER_COS_MIN, "logits_cos_min": LOGITS_COS_MIN,
                                                                           "decode_logits_cos_min": DECODE_LOGITS_COS_MIN}}
        code = 0 if not why else 1
    except Exception:  # noqa: BLE001 - the traceback goes into the result file
        res["crash"] = traceback.format_exc()
        res["verdict"] = {"pass": False, "reasons": ["crash"]}
        code = 2
    finally:
        if dev is not None:
            import ttnn
            ttnn.close_device(dev)
        Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res["verdict"]), flush=True)
    sys.exit(code)


if __name__ == "__main__":
    main()
