#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""A hot-expert record from a measured skew file, and the share of each text's picks it keeps on the chips (issue 739).

`scripts/expert_skew.py` and `scripts/expert_skew_stream.py` count how often each expert of each layer was picked on a text. This script chooses the
busiest experts of every layer from those counts, writes the choice as an `orchard-hot-experts/1` record (`orchard.expert_placement.HotSet`) that a plan,
a run or a port can read, and prints what share of the picks on every text in the file that choice keeps on the chips. The set is chosen on one text;
the other texts show how well it carries over (Qwen3-Coder-Next, a quarter of the experts: 81 percent on the text it was chosen on and 64 percent on
the other). By default each layer has its own set. `--shared` makes one set for all layers, which costs the same memory and keeps about half as many
picks (docs/run-logs/2026-12-02-hot-set-per-layer-vs-shared.md).

Usage:
    python3 scripts/hot_experts.py SKEW_FILE (--fraction F | --count N) [--text NAME] [--shared] [--out FILE]

Exit codes: 0 done, 2 a refused input (nothing is written). Reads only the file named, through safeio.
"""
from __future__ import annotations

import argparse
import math
from fractions import Fraction
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from orchard import expert_placement as ep, safeio  # noqa: E402

MAX_SKEW_BYTES = 64 * 1024 * 1024          # the largest measurement written so far is a quarter of a megabyte
MAX_TEXT_NAME = 80


class Refused(Exception):
    """An input that cannot be used; the message says why."""


def load_counts(path) -> dict:
    """{text name: (counts[layer][expert], model)} from a skew file: one result, or a map from a text name to a result."""
    try:
        data = safeio.read_json(path, max_bytes=MAX_SKEW_BYTES)
    except (safeio.SafeReadError, ValueError) as exc:
        raise Refused(f"{path}: {exc}") from exc
    if isinstance(data, dict) and isinstance(data.get("counts"), list):        # a text may be named "counts": only a list marks one result
        data = {str(data.get("text") or "the text"): data}
    if not isinstance(data, dict) or not data:
        raise Refused("the file is neither one skew result nor a map from a text name to a result")
    out, identity = {}, {}
    for name, res in data.items():
        if not isinstance(name, str) or not 1 <= len(name) <= MAX_TEXT_NAME or not name.isprintable():
            raise Refused(f"a text name must be 1 to {MAX_TEXT_NAME} printable characters (control characters are refused, as in {name[:20]!r})")
        if not isinstance(res, dict) or "counts" not in res:
            raise Refused(f"the result for {str(name)[:40]!r} has no counts (write the file with scripts/expert_skew.py --json or expert_skew_stream.py)")
        try:
            ep._counts_shape(res["counts"])
        except ep.PlacementError as exc:
            raise Refused(f"the counts for {str(name)[:40]!r}: {exc}") from exc
        model = res.get("model") if isinstance(res.get("model"), str) else "an unnamed model"
        out[str(name)] = (res["counts"], "".join(c for c in model[:60] if c.isprintable()))
        identity[str(name)] = (res.get("model"), res.get("snapshot"))
    _same_weights(identity)
    return out


def _label(v) -> str:
    return repr("".join(c for c in str(v)[:60] if c.isprintable()))


def _same_weights(identity: dict) -> None:
    """Results are compared with each other, and an expert index means something only for one set of weights. Several results must name the same
    model, and when any names a snapshot every one must name the same snapshot; a shortened display label cannot show that two results share weights."""
    if len(identity) < 2:
        return
    if any(not isinstance(m, str) or not m for m, _ in identity.values()):
        raise Refused("results are compared with each other, so each must name its model (a string in `model`)")
    if any(s is not None and (not isinstance(s, str) or not s) for _, s in identity.values()):
        raise Refused("a `snapshot` must be a non-empty string")
    models = {m for m, _ in identity.values()}
    if len(models) > 1:
        raise Refused("the file mixes models (" + ", ".join(sorted(_label(m) for m in models)) + "); an expert index of one is not an expert of another, "
                      "so a share carried between them would mean nothing")
    snaps = {s for _, s in identity.values()}
    if len(snaps) > 1:               # two snapshots, or one result that names its snapshot and another that does not
        raise Refused("the results do not all name the same model snapshot (`snapshot`), so they may not share weights")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("skew_file")
    p.add_argument("--text", help="the text to choose the hot experts on (needed when the file holds several)")
    size = p.add_mutually_exclusive_group()
    size.add_argument("--fraction", type=float, help="the share of each layer's experts to keep on the chips, above 0 and at most 1")
    size.add_argument("--count", type=int, help="how many experts of each layer to keep on the chips")
    p.add_argument("--shared", action="store_true", help="one set for all layers, chosen on the counts summed over the layers")
    p.add_argument("--out", help="write the record here as JSON")
    a = p.parse_args(argv)
    try:
        texts = load_counts(a.skew_file)
        if a.text is None:
            if len(texts) != 1:
                raise Refused("the file holds several texts (" + ", ".join(sorted(t[:40] for t in texts)) + "); pick one with --text")
            a.text = next(iter(texts))
        if a.text not in texts:
            raise Refused(f"no text named {a.text[:40]!r}; the file has " + ", ".join(sorted(t[:40] for t in texts)))
        counts, model = texts[a.text]
        n_experts = len(counts[0])
        if (a.fraction is None) == (a.count is None):
            raise Refused("give exactly one of --fraction and --count")
        if a.fraction is not None:
            if not (isinstance(a.fraction, float) and math.isfinite(a.fraction) and 0 < a.fraction <= 1):      # finite: ok argparse made it a float
                raise Refused("--fraction must be above 0 and at most 1")
            n_hot = math.floor(n_experts * Fraction(repr(a.fraction)))      # the decimal as typed: 100 * 0.29 is 28.999999999999996 in floating point
        else:
            n_hot = a.count
        source = (f"chosen on {model}, text {a.text[:40]}: {n_hot} of {n_experts} experts per layer, "
                  + ("one set shared by all layers" if a.shared else "a set for each layer"))
        hot = ep.HotSet.from_counts(counts, n_hot, shared=a.shared, source=source)
        report = [f"{source}", f"{'text':24} {'share of picks kept on the chips':>34}"]
        for name, (c, _) in texts.items():
            share = ep.hit_share(hot, c)
            report.append(f"{name[:24]:24} {('no picks' if share is None else f'{share:.1%}'):>34}" + ("   (chosen on this text)" if name == a.text else ""))
        if a.out:
            import json
            try:
                safeio.atomic_write(a.out, json.dumps(hot.record(), indent=1) + "\n")
            except OSError as exc:
                raise Refused(f"cannot write {a.out[:200]!r}: {type(exc).__name__}") from exc
    except (Refused, ep.PlacementError) as exc:
        print(f"hot_experts: {exc}", file=sys.stderr)
        return 2
    print("\n".join(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
