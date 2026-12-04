# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Chip check of the server's sequence: one port, one trace region, several different prompts in a row.

Run under a gozer lease (this opens the chip). One Blackhole chip is enough.

    python check_reuse.py --weights W.safetensors --caps shapes.pt chart.pt shapes.pt --out reuse.json [--moe-decode sparse] [--steps 8]

For each capture in turn: `reset`, `prefill` the capture's embeddings, `enable_trace` (timed), then decode `--steps` teacher-forced steps through the
trace. A prefill drops the live trace (a buffer allocated while a trace is live can land on memory the trace uses), so every round captures again.
Every round is compared with its own capture: top-1 against the capture's next id and logits cosine against the capture's decode logits. Naming the
first capture again at the end shows that a second use of the same prompt still matches after a different prompt went through the same buffers.
A round that decodes from a previous prompt's cache or from overwritten buffers fails here. The timing of `enable_trace` after the first round is
the cost of a recapture on warm kernels.

Exit status: 0 pass, 1 a round failed, 2 a crash. The result file holds the rounds, the timings, the host load average and the verdict.
"""
import argparse
import json
import math
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

DECODE_LOGITS_COS_MIN = 0.99          # the same floor hw_test.py holds the decode logits to


def cos(a, b):
    return float(torch.nn.functional.cosine_similarity(a.double().flatten(), b.double().flatten(), dim=0))


def _finite_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def compute_verdict(res):
    """The reasons a result fails, as a list (empty means it passes). Pure over the result dict, so a saved file can be judged again.

    Every comparison is written so that a value which is not a finite number fails: `not (finite and cos >= floor)`, never `cos < floor`, which
    is False for NaN. A cosine list shorter than the steps also fails (a truncated list would pass a `min`).
    """
    why = []
    if "crash" in res:
        why.append("crash")
    if "teardown_crash" in res:
        why.append("teardown failed")
    rounds = res.get("rounds") or []
    if not rounds and "crash" not in res:
        why.append("no round ran")
    for r in rounds:
        tag = f"round {r.get('round')} ({r.get('cap')})"
        steps = r.get("steps")
        if not (isinstance(steps, int) and not isinstance(steps, bool) and steps >= 1):
            why.append(f"{tag}: the step count is not recorded")
            continue
        if r.get("top1_matches") != steps:
            why.append(f"{tag}: top-1 matched {r.get('top1_matches')} of {steps} steps")
        coss = r.get("logits_cos")
        if not isinstance(coss, list) or len(coss) != steps:
            why.append(f"{tag}: logits cosine recorded for {len(coss) if isinstance(coss, list) else 0} of {steps} steps")
        elif not all(_finite_number(c) for c in coss):
            why.append(f"{tag}: non-finite logits cosine")
        elif not all(c >= DECODE_LOGITS_COS_MIN for c in coss):
            why.append(f"{tag}: logits cosine {min(coss):.5f} < {DECODE_LOGITS_COS_MIN}")
    return why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--caps", required=True, nargs="+", help="captures in the order they are served; name one twice to see it served again")
    ap.add_argument("--out", required=True)
    ap.add_argument("--moe-decode", default="sparse", choices=["dense", "dense_loop", "sparse"])
    ap.add_argument("--steps", type=int, default=8, help="teacher-forced traced steps per round (the captures hold 8 decode logits)")
    ap.add_argument("--layers", type=int, default=12, help="build only the first N layers (for a stand-in run; the real check uses all 12)")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--trace-region-mb", type=int, default=256)
    ap.add_argument("--device-id", type=int, default=0)
    a = ap.parse_args()                       # --help and usage errors exit here, before anything on disk is touched
    out = Path(a.out)
    if out.exists() or out.is_symlink():
        try:
            out.replace(out.with_name(out.name + ".previous"))     # an older result must not stand for this run, and it is kept
        except OSError as e:
            sys.exit(f"cannot move the existing --out aside ({e}); move or remove it and run again")
    if len(a.caps) < 2:
        sys.exit("--caps needs at least two captures: one prompt alone does not exercise reuse")
    if not 1 <= a.steps <= 8:
        sys.exit("--steps must be from 1 to 8 (a capture holds the logits of 8 decode steps)")
    res = {"config": vars(a), "rounds": []}
    dev, code = None, 2
    try:
        import ttnn
        import ttnn_port as P
        dev = ttnn.open_device(device_id=a.device_id, trace_region_size=a.trace_region_mb * 1024 * 1024)
        port = P.UnlimitedSVGPort(dev, a.weights, max_len=a.max_len, router="host", moe_decode=a.moe_decode, n_layers=a.layers, log=lambda m: print(m, flush=True))
        for n, cap in enumerate(a.caps):
            R = torch.load(cap, weights_only=False)               # trusted capture made on this machine
            ids = R["ids"]
            if len(ids) < a.steps + 1:
                raise ValueError(f"{cap} holds {len(ids)} ids; --steps {a.steps} needs {a.steps + 1}")
            port.reset()
            t = time.perf_counter()
            port.prefill(R["embeds"])
            prefill_s = time.perf_counter() - t
            t = time.perf_counter()
            port.enable_trace()
            capture_s = time.perf_counter() - t
            times, match, coss = [], 0, []
            for s in range(a.steps):
                t = time.perf_counter()
                lg = port.decode_static(ids[s], traced=True)
                times.append(time.perf_counter() - t)
                match += int(lg.argmax()) == ids[s + 1]
                coss.append(cos(lg, R["logits_decode"][s]))
            rec = {"round": n, "cap": Path(cap).name, "prefill_seconds": prefill_s, "enable_trace_seconds": capture_s,
                   "median_traced_step_s": statistics.median(times), "top1_matches": match, "steps": a.steps, "logits_cos": coss,
                   "loadavg": os.getloadavg()[0]}
            res["rounds"].append(rec)
            print(json.dumps({k: rec[k] for k in ("round", "cap", "enable_trace_seconds", "median_traced_step_s", "top1_matches")}), flush=True)
        code = 0                              # the verdict is computed once, in the finally block, from the whole result
    except Exception:  # noqa: BLE001 - the traceback goes into the result file
        res["crash"] = traceback.format_exc()
        code = 2
    finally:
        try:
            if dev is not None:
                import ttnn
                ttnn.close_device(dev)
        except Exception:  # noqa: BLE001 - kept next to the run's own traceback; the result is still written
            res["teardown_crash"] = traceback.format_exc()
            code = 2
        finally:
            why = compute_verdict(res)
            res["verdict"] = {"pass": not why, "reasons": why, "logits_cos_min": DECODE_LOGITS_COS_MIN}
            if code == 0 and why:
                code = 1
            out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["verdict"]), flush=True)
    sys.exit(code)


if __name__ == "__main__":
    main()
