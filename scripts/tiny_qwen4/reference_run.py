#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Run the CPU reference on a tiny Qwen4-family checkpoint and print what was checked, as JSON.

    python3 reference_run.py <snapshot dir written by make_checkpoint.py> [--n-new 16] [--out report.json]

Run it with the reference interpreter (torch and a transformers that has the class the checkpoint names). It loads through
`reference_gate.load_model`, the loader stage 1 uses, and then, for every prompt in the snapshot's `prompts.json`:

  * a forward pass without a cache: the logits have shape (1, length, vocab) and are finite;
  * a greedy decode of `--n-new` tokens, one full forward pass per token, no cache (what the stage 1 reference records);
  * the same decode through `model.generate` with the key-value and state cache on and EOS stopping off, so both runs have `--n-new` ids;
  * whether the cached ids equal the uncached ids, and the first position where they differ (bf16 ties can differ; the report says so
    and does not call that a failure);
  * the indexer check of make_checkpoint.indexer_check: the largest logit change when every block is kept.

What it does NOT check: that any output is right (random weights, no outside reference), the vision tower, multi-token prediction,
batches above 1, or any device. Nothing imports ttnn or ttml, opens a device or uses the network.

Exit codes: 0 report written; 2 bad snapshot; 3 a forward pass is not finite or the weights did not load cleanly.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATES = HERE.parent.parent / "orchard" / "skills" / "reference-gate-templates"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def first_difference(a: list, b: list):
    """Index of the first position where the two id lists differ, or None when they are equal."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def uncached_ids(torch, model, ids: list, n_new: int) -> list:
    """`n_new` greedy ids, one full forward pass per token and no cache. An EOS id is an ordinary token here."""
    seq = list(ids)
    for _ in range(n_new):
        with torch.inference_mode():
            seq.append(int(torch.argmax(model(input_ids=torch.tensor([seq]), use_cache=False).logits[0, -1].float())))
    return seq[len(ids):]


def cached_ids(torch, model, ids: list, n_new: int) -> list:
    """`n_new` greedy ids from `generate` with the cache on. EOS stopping is off, so a token equal to the EOS id is kept and the run has
    the same length as the uncached loop. (A minimum-length option is not used: it suppresses EOS in the cached run only, which would make a
    prompt whose next token is EOS report a cache mismatch.)"""
    x = torch.tensor([ids], dtype=torch.long)
    # `eos_token_id=None` as an argument turns EOS stopping off (checked on transformers e5f7ee3 and fe095140). Setting it to None on a
    # copy of the generation config does not: generation falls back to the model config's id and stops at it.
    with torch.inference_mode():
        gen = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=n_new, do_sample=False, use_cache=True,
                             eos_token_id=None, pad_token_id=model.config.pad_token_id)
    return gen[0, len(ids):].tolist()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("snapshot")
    ap.add_argument("--n-new", type=int, default=16)
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    snap = Path(args.snapshot)
    if not (snap / "prompts.json").is_file() or not (snap / "config.json").is_file():
        print(f"reference_run: {snap} has no prompts.json or config.json", file=sys.stderr)
        return 2
    import torch
    import transformers
    mk = load_module("make_checkpoint", HERE / "make_checkpoint.py")
    gate = load_module("reference_gate", TEMPLATES / "reference_gate.py")
    model, load = gate.load_model(torch, transformers, snap)
    if not load["pass"]:
        print(f"reference_run: the load was not clean: {json.dumps({k: load[k][:5] for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys')})}",
              file=sys.stderr)
        return 3
    vocab = model.config.vocab_size
    report = {"torch": torch.__version__, "transformers": transformers.__version__, "class": load["class"],
              "layer_types": list(model.config.layer_types), "load_seconds": load["seconds"], "n_new": args.n_new, "prompts": []}
    prompts = json.loads((snap / "prompts.json").read_text())["prompts"]
    for ids in prompts:
        t0 = time.time()
        x = torch.tensor([ids], dtype=torch.long)
        with torch.inference_mode():
            logits = model(input_ids=x, use_cache=False).logits
        finite = bool(torch.isfinite(logits.float()).all())
        shape_ok = tuple(logits.shape) == (1, len(ids), vocab)
        if not (finite and shape_ok):
            print(f"reference_run: forward over {len(ids)} ids: shape {tuple(logits.shape)}, finite {finite}", file=sys.stderr)
            return 3
        plain = uncached_ids(torch, model, ids, args.n_new)
        cached = cached_ids(torch, model, ids, args.n_new)
        report["prompts"].append({
            "length": len(ids), "logits_shape": list(logits.shape), "finite": finite,
            "uncached_ids": plain, "cached_ids": cached, "cached_equals_uncached": cached == plain,
            "first_difference": first_difference(plain, cached), "distinct_ids": len(set(plain)), "seconds": round(time.time() - t0, 1)})
    report["indexer_check"] = mk.indexer_check(torch, model, prompts)
    report["not_checked"] = ["correctness against any outside reference", "vision tower", "multi-token prediction", "batch above 1", "any device"]
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
