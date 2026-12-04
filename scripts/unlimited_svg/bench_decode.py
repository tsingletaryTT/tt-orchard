# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Decode speed of the Unlimited-SVG port: host-router decode, static decode untraced, static decode traced, side by side.

Run under a gozer lease (this opens the chip). One Blackhole chip is enough.

    python bench_decode.py --weights W.safetensors --cap shapes.pt --out bench.json [--moe-decode dense|dense_loop|sparse]
                           [--steps 48] [--warmup 8] [--trace-region-mb 256] [--variants legacy,static,traced]
                           [--layers 12] [--prefill-timing] [--prefill-moe loop|dense]

Every variant starts from its own prefill of the capture's embeddings and then decodes the same token sequence (the capture's greedy ids, fed as
given, so the three variants do identical work at identical positions). Per step it records wall time around the whole `decode` call: input copies,
the device work and the read back of the logits. The first `--warmup` steps are not in the median (kernel compilation, first trace run). The median
over the remaining steps (at least 32) is the number to quote, with the host load average read before and after each variant.

`--layers N` builds the port with only the first N layers (the logits are then not the model's, so top-1 and cosine numbers are meaningless;
only the step time is). Step time against N gives the cost of one MoE layer (the slope) and the cost of everything else, the lm head and the
fixed ops (the intercept), with no profiler. `--prefill-timing` times the first prefill (cold program cache) and a second one in the same
process (warm cache) before the variants run; the difference is the compile and program-creation share of a prefill.

It also records what each variant produced: top-1 agreement with the capture's next id at every step, and logits cosine against the capture for the
steps the capture holds (the first 8), and traced against untraced static logits (should be identical).
"""
import argparse
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))


def cos(a, b):
    return float(torch.nn.functional.cosine_similarity(a.double().flatten(), b.double().flatten(), dim=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--cap", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--moe-decode", default="dense", choices=["dense", "dense_loop", "sparse"])
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--trace-region-mb", type=int, default=256)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--variants", default="legacy,static,traced")
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--layers", type=int, default=12, help="build only the first N layers (timing only; the outputs are not the model's)")
    ap.add_argument("--prefill-moe", default="loop", choices=["loop", "dense"], help="expert loop (first port) or dense-masked batched prefill")
    ap.add_argument("--prefill-timing", action="store_true", help="time a first and a second prefill in one process")
    a = ap.parse_args()
    if a.steps - a.warmup < 32:
        sys.exit("steps minus warmup must be at least 32 (the median needs 32 measured steps)")
    res = {"config": vars(a), "variants": {}}
    dev = None
    try:
        import ttnn
        import ttnn_port as P
        R = torch.load(a.cap, weights_only=False)           # trusted capture made on this machine
        ids = R["ids"]
        if len(ids) < a.steps + 1:
            sys.exit(f"the capture holds {len(ids)} ids; --steps {a.steps} needs {a.steps + 1}")
        dev = ttnn.open_device(device_id=a.device_id, trace_region_size=a.trace_region_mb * 1024 * 1024)
        t0 = time.time()
        port = P.UnlimitedSVGPort(dev, a.weights, max_len=a.max_len, router="host", moe_decode=a.moe_decode, n_layers=a.layers, prefill_moe=a.prefill_moe, log=lambda m: print(m, flush=True))
        res["load_seconds"] = time.time() - t0
        if a.prefill_timing:
            pt = []
            for _ in range(2):
                port.reset()
                t = time.perf_counter()
                port.prefill(R["embeds"])
                pt.append(time.perf_counter() - t)
            res["prefill_seconds_first_then_second"] = pt
            res["prefill_timing_loadavg"] = os.getloadavg()[0]
            print("prefill first, second:", pt, flush=True)
        logits_by_variant = {}
        for name in a.variants.split(","):
            port.reset()
            port.prefill(R["embeds"])
            if name == "traced":
                port.enable_trace()
            load0 = os.getloadavg()[0]
            times, tops, lg = [], [], []
            for s in range(a.steps):
                t = time.perf_counter()
                if name == "legacy":
                    out = port.decode(ids[s])
                else:
                    out = port.decode_static(ids[s], traced=(name == "traced"))
                times.append(time.perf_counter() - t)
                tops.append(int(out.argmax()))
                if s < 8:
                    lg.append(out)
            logits_by_variant[name] = lg
            m = times[a.warmup:]
            v = {"median_step_s": statistics.median(m), "median_tok_s": 1.0 / statistics.median(m), "min_step_s": min(m), "max_step_s": max(m),
                 "measured_steps": len(m), "first_steps_s": times[:a.warmup], "loadavg_before": load0, "loadavg_after": os.getloadavg()[0],
                 "top1_matches_capture": sum(1 for s in range(a.steps) if tops[s] == ids[s + 1]), "steps": a.steps,
                 "logits_cos_vs_capture_first8": [cos(lg[s], R["logits_decode"][s]) for s in range(8)]}
            res["variants"][name] = v
            print(name, json.dumps({k: v[k] for k in ("median_step_s", "median_tok_s", "loadavg_before", "loadavg_after", "top1_matches_capture")}), flush=True)
        if "static" in logits_by_variant and "traced" in logits_by_variant:
            res["traced_equals_untraced_first8"] = all(torch.equal(x, y) for x, y in zip(logits_by_variant["static"], logits_by_variant["traced"]))
            res["traced_vs_untraced_cos_first8"] = [cos(x, y) for x, y in zip(logits_by_variant["static"], logits_by_variant["traced"])]
    except Exception:  # noqa: BLE001 - the traceback goes into the result file
        res["crash"] = traceback.format_exc()
    finally:
        if dev is not None:
            import ttnn
            ttnn.close_device(dev)
        Path(a.out).write_text(json.dumps(res, indent=1))
    sys.exit(2 if "crash" in res else 0)


if __name__ == "__main__":
    main()
