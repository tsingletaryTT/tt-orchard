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
logits comparison, top-1 matches, and `verdict` with the thresholds used. Exit code 0 on pass, 1 on fail, 130 on Ctrl-C and 143 on SIGTERM (the result is written, marked `interrupted`, and fails), 2 on a crash
(the traceback is also written to the JSON).
"""
import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

# torch, ttnn, PIL, tokenizers and safetensors are imported inside the recorded run, never here: an ImportError at the top would end the script before
# the older --out is moved aside and before a result is written (see results.py).

sys.path.insert(0, str(Path(__file__).resolve().parent))
import interrupts  # noqa: E402

# Thresholds, chosen from the CPU mirror (docs/run-logs/2026-12-03-unlimited-svg-mirror.md in this PR): a bf16 mirror with its own
# routing reaches per-layer cosine >= 0.9989 free-running and logits cosine 0.9996; routing near-ties flip for 1 to 5 percent
# of tokens even on the CPU. A chip with fp32 accumulation should land near that; 0.995 leaves room for bf16 op differences
# without hiding a wrong layer (a wrong RoPE or a missing weight drops the cosine far below 0.99).
LAYER_COS_MIN = 0.995
LOGITS_COS_MIN = 0.995
DECODE_LOGITS_COS_MIN = 0.99
# A decode layer is one 1,280-vector, so one routing flip moves its cosine more than it moves a 1,060-row prefill layer. The CPU fp32 mirror
# reaches 0.9942 at decode step 0 layer 11 on the shapes capture, and the first chip run reached 0.9926 (all 8 top-1 matches). 0.99 is the same
# floor as the decode logits; a NaN, a sign flip or a wrong layer is far below it.
DECODE_LAYER_COS_MIN = 0.99


def cmp(a, b):
    import torch
    a, b = a.double().flatten(), b.double().flatten()
    return {"cos": float(torch.nn.functional.cosine_similarity(a, b, dim=0)), "rel": float((a - b).norm() / b.norm()),
            "maxabs": float((a - b).abs().max())}


def _finite(m):
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in m.values())


def compute_verdict(res, n_layers, full, decode_steps):
    """The reasons a result fails (empty list: pass). Works on the result dict alone, so a saved result can be re-judged offline.
    A comparison with a non-finite metric fails (NaN < threshold is false, so a plain threshold test would pass it). Every expected
    prefill layer and every expected decode step and layer must be present, a recorded `crash` or `teardown_crash` fails, and every recorded prefill layer is held to LAYER_COS_MIN and every
    recorded decode layer to DECODE_LAYER_COS_MIN, in partial runs (--layers N) too."""
    why = []
    # A saved result records its own failures. A crash or a failed teardown always fails the verdict, however clean the comparisons look.
    if res.get("crash"):
        why.append("the run crashed (see `crash` in the result)")
    if res.get("teardown_crash"):
        why.append("teardown failed (see `teardown_crash` in the result)")
    if res.get("interrupted"):
        why.append(f"the run was interrupted ({res.get('interrupted_by', 'unknown signal')}) before it finished")
    if type(decode_steps) is not int or decode_steps < 1:
        # no decode loop means no decode check: matching prefill alone must not count as a pass
        why.append(f"decode steps must be a whole number of at least 1, got {decode_steps!r}: decode was not checked")
        decode_steps = 0
    for i in range(n_layers):
        v = res.get("prefill", {}).get(i, res.get("prefill", {}).get(str(i)))
        if v is None:
            why.append(f"prefill layer {i} was not compared")
        elif not _finite(v):
            why.append(f"prefill layer {i} has a non-finite metric {v}")
        elif v["cos"] < LAYER_COS_MIN:
            why.append(f"prefill layer {i} cosine {v['cos']:.5f} < {LAYER_COS_MIN}")
    for s in range(decode_steps):
        rec = res.get("decode", {}).get(s, res.get("decode", {}).get(str(s)))
        if rec is None:
            why.append(f"decode step {s} was not run")
            continue
        for i in range(n_layers):
            v = rec.get("layers", {}).get(i, rec.get("layers", {}).get(str(i)))
            if v is None:
                why.append(f"decode step {s} layer {i} was not compared")
            elif not _finite(v):
                why.append(f"decode step {s} layer {i} has a non-finite metric {v}")
            elif v["cos"] < DECODE_LAYER_COS_MIN:
                why.append(f"decode step {s} layer {i} cosine {v['cos']:.5f} < {DECODE_LAYER_COS_MIN}")
        if full:
            lg = rec.get("logits")
            if lg is None or not _finite(lg):
                why.append(f"decode step {s} logits missing or non-finite")
            elif lg["cos"] < DECODE_LOGITS_COS_MIN:
                why.append(f"decode step {s} logits cosine {lg['cos']:.5f} < {DECODE_LOGITS_COS_MIN}")
    if full:
        lp = res.get("logits_prefill")
        if lp is None or not _finite({k: lp[k] for k in ("cos", "rel", "maxabs")}):
            why.append("prefill logits missing or non-finite")
        else:
            if lp["top1"] != lp["ref_top1"]:
                why.append("prefill top-1 differs from the reference")
            if lp["cos"] < LOGITS_COS_MIN:
                why.append(f"prefill logits cosine {lp['cos']:.5f} < {LOGITS_COS_MIN}")
        ok = sum(1 for r in res.get("decode", {}).values() if r.get("match"))
        if decode_steps and ok != decode_steps:
            why.append(f"decode top-1 matched {ok} of {decode_steps} steps")
    return why


def add_teardown_error(res, code, tb):
    """Record a failure to close the device. The result is a failure whatever the run did, the traceback goes next to the run's own (`crash`, if any),
    and the exit status is 2. Returns the new exit status."""
    res["teardown_crash"] = tb
    v = res.setdefault("verdict", {"pass": False, "reasons": []})
    v["pass"] = False
    v["reasons"] = [*v.get("reasons", []), "teardown failed"]
    return 2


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
    a = ap.parse_args()                      # --help and usage errors exit here, before anything on disk is touched
    out = Path(a.out)
    if out.exists() or out.is_symlink():
        # An older result must not stand for this run, and it is evidence, so it is moved aside (replacing an older .previous), not deleted.
        # This happens as soon as the arguments have parsed, so a refusal in the value checks below leaves no old pass at --out either.
        try:
            out.replace(out.with_name(out.name + ".previous"))
        except OSError as e:
            sys.exit(f"cannot move the existing --out aside ({e}); move or remove it and run again")
    if a.decode_steps < 1:
        sys.exit("--decode-steps must be at least 1: with none, the decode loop and its checks do not run")
    res = {"config": vars(a), "prefill": {}, "decode": {}}
    dev = None
    code = 2                                   # replaced when the run reaches a verdict
    restore_sigterm = interrupts.terminate_as_interrupt()      # SIGTERM becomes an interrupt, so the result is written
    try:
        import torch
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
        res["prefill_seconds"] = time.time() - t0          # the parity test's duration, not a prefill speed: it includes a host read back per layer and, on a first run, kernel compilation (a prefill without them takes about 0.3 s warm; see bench_decode.py --prefill-timing)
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
        why = compute_verdict(res, a.layers, full, a.decode_steps)
        res["verdict"] = {"pass": not why, "reasons": why, "thresholds": {"layer_cos_min": LAYER_COS_MIN, "logits_cos_min": LOGITS_COS_MIN,
                                                                           "decode_logits_cos_min": DECODE_LOGITS_COS_MIN,
                                                                           "decode_layer_cos_min": DECODE_LAYER_COS_MIN}}
        code = 0 if not why else 1
    except KeyboardInterrupt as e:  # Ctrl-C or SIGTERM: what was compared so far is kept, the run is marked failed
        code = interrupts.record(res, e)
        res["verdict"] = {"pass": False, "reasons": [f"interrupted ({res['interrupted_by']})"]}
    except Exception:  # noqa: BLE001 - the traceback goes into the result file
        res["crash"] = traceback.format_exc()
        res["verdict"] = {"pass": False, "reasons": ["crash"]}
        code = 2
    finally:
        try:
            if dev is not None:
                import ttnn
                ttnn.close_device(dev)
        except KeyboardInterrupt as e:  # an interrupt while the device closes: the device may still be open, so this fails too
            add_teardown_error(res, code, traceback.format_exc())
            code = interrupts.record(res, e)
        except Exception:  # noqa: BLE001 - kept next to the run's own traceback; the result is still written
            code = add_teardown_error(res, code, traceback.format_exc())
        finally:
            restore_sigterm()
            Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res["verdict"]), flush=True)
    sys.exit(code)


if __name__ == "__main__":
    main()
