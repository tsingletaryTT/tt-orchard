# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Decode speed of the Unlimited-SVG port: host-router decode, static decode untraced, static decode traced, side by side.

Run under a gozer lease (this opens the chip). One Blackhole chip is enough.

    python bench_decode.py --weights W.safetensors --cap shapes.pt --out bench.json [--moe-decode dense|dense_loop|sparse]
                           [--steps 48] [--warmup 8] [--trace-region-mb 256] [--variants legacy,static,traced]
                           [--layers 12] [--prefill-timing]

`--variants` is a comma-separated list of `legacy` (the host-router decode, `port.decode`), `static` (the static graph run eagerly) and `traced` (the
same graph replayed from a trace). An empty name, an unknown name or a name given twice is refused before the device opens. Each row records its own
`variant` label and the `moe_mode` it ran: `legacy` is always `host` (`--moe-decode` does not apply to it), `static` and `traced` run the mode asked for.
A variant that did not finish has no row. `compute_verdict` fails when the measured names differ from the requested names recorded in the config
(a missing, extra or repeated name), also when it judges a saved file.

Every variant starts from its own prefill of the capture's embeddings and then decodes the same token sequence (the capture's greedy ids, fed as
given, so the three variants do identical work at identical positions). Per step it records wall time around the whole `decode` call: input copies,
the device work and the read back of the logits. The first `--warmup` steps are not in the median (kernel compilation, first trace run). The median
over the remaining steps (at least 32) is the number to quote, with the host load average read before and after each variant.

`--layers N` builds the port with only the first N layers (the logits are then not the model's, so top-1 and cosine numbers are meaningless;
only the step time is). Step time against N gives the cost of one MoE layer (the slope) and the cost of everything else, the lm head and the
fixed ops (the intercept), with no profiler. `--prefill-timing` times the first prefill (cold program cache) and a second one in the same
process (warm cache) before the variants run; the difference is the compile and program-creation share of a prefill.

The result file always gets written: after a crash, and after a failed `close_device` too (kept as `teardown_crash`, next to the run's own `crash`).
An existing `--out` is moved to `<out>.previous` once the arguments parse (`--help` and usage errors touch nothing). Exit status: 0 the run completed,
1 a non-finite logits cosine, 2 a crash or a failed teardown, 130 Ctrl-C, 143 SIGTERM (the result is written and marked `interrupted`, and it fails). The verdict (`compute_verdict`) judges only that the run completed and every cosine is
a finite number. It does not judge accuracy: the numbers are for speed, and `hw_test.py` and `check_reuse.py` hold the accuracy floors.

It also records what each variant produced: top-1 agreement with the capture's next id at every step, and logits cosine against the capture for the
steps the capture holds (the first 8), and traced against untraced static logits (should be identical).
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

# torch, ttnn, PIL, tokenizers and safetensors are imported inside the recorded run, never here: an ImportError at the top would end the script before
# the older --out is moved aside and before a result is written (see results.py).

sys.path.insert(0, str(Path(__file__).resolve().parent))
import interrupts  # noqa: E402


VARIANTS = ("legacy", "static", "traced")


def parse_variants(text):
    """The names in a --variants value, in order, exactly as written (blank names kept, so a validator can see them)."""
    return [v.strip() for v in str(text).split(",")]


def moe_path(name, moe_decode):
    """The MoE path a variant really runs. `legacy` is the host-router decode (`port.decode`) whatever --moe-decode says; `static` and `traced`
    run the mode that was asked for. Recorded in every row so a row cannot be read as measuring another path than it did."""
    return "host" if name == "legacy" else moe_decode


def cos(a, b):
    import torch
    return float(torch.nn.functional.cosine_similarity(a.double().flatten(), b.double().flatten(), dim=0))


def compute_verdict(res):
    """The reasons a bench result fails, as a list (empty means it passes). Pure over the result dict, so a saved file can be judged again.

    A NaN or infinite cosine is a failure: every comparison below is written so that a value which is not a finite number fails.
    """
    why = []
    if "crash" in res:
        why.append("crash")
    if "teardown_crash" in res:
        why.append("teardown failed")
    if res.get("interrupted"):
        why.append(f"the run was interrupted ({res.get('interrupted_by', 'unknown signal')}) before it finished")
    variants = res.get("variants") or {}
    if not variants and "crash" not in res:
        why.append("no variant was measured")
    # The measured variants must be the requested ones, each once, under the label they ran as and the MoE path the config asked for.
    cfg = res.get("config") if isinstance(res.get("config"), dict) else {}
    if not isinstance(cfg.get("variants"), str):
        why.append("the requested variants are not recorded in the config")
        requested = []
    else:
        requested = parse_variants(cfg["variants"])
        if any(r == "" for r in requested):
            why.append("the requested variant list has an empty name")
        unknown = sorted({r for r in requested if r and r not in VARIANTS})
        if unknown:
            why.append(f"unrecognised requested variant name(s): {', '.join(unknown)}")
        for r in sorted({r for r in requested if requested.count(r) > 1}):
            why.append(f"variant {r} was requested twice")
    for r in dict.fromkeys(requested):
        if r in VARIANTS and r not in variants:
            why.append(f"requested variant {r} was not measured")
    for name in variants:
        if name not in requested:
            why.append(f"variant {name} was measured but not requested")
    for name, v in variants.items():
        if not isinstance(v, dict):
            why.append(f"{name}: the row is not a record")
            continue
        if v.get("variant") != name:
            why.append(f"{name}: the row's label is {v.get('variant')!r}")
        want = moe_path(name, cfg.get("moe_decode"))
        if v.get("moe_mode") != want:
            why.append(f"{name}: measured under MoE mode {v.get('moe_mode')!r}, expected {want!r}")
        coss = v.get("logits_cos_vs_capture_first8")
        if not isinstance(coss, list) or not coss:
            why.append(f"{name}: no logits cosines recorded")
        elif not all(isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(c) for c in coss):
            why.append(f"{name}: non-finite logits cosine against the capture")
    tc = res.get("traced_vs_untraced_cos_first8")
    if tc is not None and not (isinstance(tc, list) and all(isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(c) for c in tc)):
        why.append("non-finite cosine between traced and untraced logits")
    return why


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
    ap.add_argument("--prefill-timing", action="store_true", help="time a first and a second prefill in one process")
    a = ap.parse_args()                       # --help and usage errors exit here, before anything on disk is touched
    out_path = Path(a.out)
    if out_path.exists() or out_path.is_symlink():
        try:
            out_path.replace(out_path.with_name(out_path.name + ".previous"))     # an older result must not stand for this run, and it is kept
        except OSError as e:
            sys.exit(f"cannot move the existing --out aside ({e}); move or remove it and run again")
    if a.warmup < 0:
        sys.exit("--warmup must not be negative (a negative count would take the median over the wrong steps)")
    if a.steps - a.warmup < 32:
        sys.exit("steps minus warmup must be at least 32 (the median needs 32 measured steps)")
    names = parse_variants(a.variants)
    if any(n == "" for n in names):
        sys.exit(f"--variants {a.variants!r} has an empty name; give a comma-separated list from {', '.join(VARIANTS)}")
    bad = [n for n in names if n not in VARIANTS]
    if bad:
        sys.exit(f"--variants names {', '.join(map(repr, bad))}, which does not exist; the names are {', '.join(VARIANTS)}")
    dups = sorted({n for n in names if names.count(n) > 1})
    if dups:
        sys.exit(f"--variants names {', '.join(dups)} twice; each variant runs once, because the second row would replace the first under one name")
    res = {"config": vars(a), "variants": {}}
    dev, interrupt_code = None, 0
    restore_sigterm = interrupts.terminate_as_interrupt()      # SIGTERM becomes an interrupt, so the result is written
    try:
        import torch
        import ttnn
        import ttnn_port as P
        R = torch.load(a.cap, weights_only=False)           # trusted capture made on this machine
        ids = R["ids"]
        if len(ids) < a.steps + 1:
            sys.exit(f"the capture holds {len(ids)} ids; --steps {a.steps} needs {a.steps + 1}")
        dev = ttnn.open_device(device_id=a.device_id, trace_region_size=a.trace_region_mb * 1024 * 1024)
        t0 = time.time()
        port = P.UnlimitedSVGPort(dev, a.weights, max_len=a.max_len, router="host", moe_decode=a.moe_decode, n_layers=a.layers, log=lambda m: print(m, flush=True))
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
        for name in names:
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
            v = {"variant": name, "moe_mode": moe_path(name, a.moe_decode), "median_step_s": statistics.median(m), "median_tok_s": 1.0 / statistics.median(m), "min_step_s": min(m), "max_step_s": max(m),
                 "measured_steps": len(m), "first_steps_s": times[:a.warmup], "loadavg_before": load0, "loadavg_after": os.getloadavg()[0],
                 "top1_matches_capture": sum(1 for s in range(a.steps) if tops[s] == ids[s + 1]), "steps": a.steps,
                 "logits_cos_vs_capture_first8": [cos(lg[s], R["logits_decode"][s]) for s in range(8)]}
            res["variants"][name] = v
            print(name, json.dumps({k: v[k] for k in ("median_step_s", "median_tok_s", "loadavg_before", "loadavg_after", "top1_matches_capture")}), flush=True)
        if "static" in logits_by_variant and "traced" in logits_by_variant:
            res["traced_equals_untraced_first8"] = all(torch.equal(x, y) for x, y in zip(logits_by_variant["static"], logits_by_variant["traced"]))
            res["traced_vs_untraced_cos_first8"] = [cos(x, y) for x, y in zip(logits_by_variant["static"], logits_by_variant["traced"])]
    except KeyboardInterrupt as e:  # Ctrl-C or SIGTERM: the variants finished so far are kept, the run is marked failed
        interrupt_code = interrupts.record(res, e)
    except Exception:  # noqa: BLE001 - the traceback goes into the result file
        res["crash"] = traceback.format_exc()
    finally:
        try:
            if dev is not None:
                import ttnn
                ttnn.close_device(dev)
        except KeyboardInterrupt as e:  # an interrupt while the device closes: the device may still be open, so this fails too
            res["teardown_crash"] = traceback.format_exc()
            interrupt_code = interrupts.record(res, e)
        except Exception:  # noqa: BLE001 - kept next to the run's own traceback; the measurements are still written
            res["teardown_crash"] = traceback.format_exc()
        finally:
            restore_sigterm()
            why = compute_verdict(res)
            res["verdict"] = {"pass": not why, "reasons": why}
            out_path.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["verdict"]), flush=True)
    sys.exit(interrupt_code or (2 if ("crash" in res or "teardown_crash" in res) else (0 if not why else 1)))


if __name__ == "__main__":
    main()
