# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Check the host encoder (pkgsrc/runtime/unlimited_svg_encoder.py) against a Hugging Face CPU capture. CPU only, no chip, no lease.

    python check_encoder.py --weights W.safetensors --tokenizer tokenizer.json --cap shapes.pt --image shapes.png [--out result.json]

The capture (`hf_capture.py`, kept outside the repository with the weights) holds `projector` (the linear projector's output as the Hugging Face model
computed it), `embeds` (the decoder's prefill input after the merge) and `image_sha256` (the hash of the padded 2048 x 2048 pixels it was run on).
This script runs the same image through `Encoder`, compares the three, and prints one JSON line with a verdict. Exit code 0 pass, 1 fail, 2 for an error. An older file at `--out` (and at `--save-embeds`) is moved to `.previous` first, and every way the run
can end writes `--out` (an error writes `crash` and a failing verdict), so a file there always belongs to this run (see `results.py`).

The capture is trusted input produced on this machine and is loaded with `weights_only=False` (it holds a string and tuples). The encoder itself
reads only safetensors.

What a pass shows: preprocessing gives the same pixels as the card flow, the encoder reproduces the Hugging Face projector output to bf16 noise, and the
merge puts the rows where the Hugging Face merge puts them. What it does not show: anything about the decoder, or about images other than the ones captured.
"""
import argparse
import hashlib
import math
import sys
import time
from pathlib import Path

# torch, ttnn, PIL, tokenizers and safetensors are imported inside the recorded run, never here: an ImportError at the top would end the script before
# the older --out is moved aside and before a result is written (see results.py).

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pkgsrc" / "runtime"))
import results  # noqa: E402

# Thresholds. The reference is the Hugging Face bf16 CPU run. Both sides compute in bf16 but with a different op order (this module bounds the size of the
# attention bias and never builds the whole 16,384 x 16,384 one), so bf16 rounding makes them differ. How much is bf16 noise: at 1,280 pixels, with the real
# weights, this module in fp32 and the repository's own `deepencoder.py` in fp32 gave bit-identical SAM and CLIP outputs (so the layers are the same), while this
# module in bf16 against its own fp32 run differed by 7.2 percent relative (cosine 0.9974) at the projector (an earlier run of the same comparison gave 6.0 percent,
# cosine 0.9982; the difference between the two runs was not traced).
# Measured against the four captures at 2,048 pixels (projector cosine): shapes 0.99968, chart 0.99938, icon 0.99896, flow 0.99835.
# History, stated because it matters: the first run (shapes) led to a floor of 0.999. The icon and flow runs then fell below it with nothing wrong, since bf16 noise
# alone gives a cosine down to 0.997. The floor was therefore moved to 0.995, after seeing all four results.
# What 0.995 can and cannot show. It catches a wrong layer (the real-weight mutations of GELU for quick-GELU, a zeroed relative-position bias, a skipped
# pre-layer-norm and swapped projector inputs gave 0.969, 0.346, 0.482 and 0.085). It cannot see a resize of a position table with the wrong kernel (0.9989
# for CLIP, 0.9967 for SAM on the shapes image), which is inside the bf16 noise; unit tests pin those kernels, and the fp32 comparison with the repository's
# layers is the evidence that the layers are the same. The row check and the image hash catch a wrong merge layout and a wrong pad colour.
# Magnitude. The cosine ignores a positive scale factor: a projector output doubled, or halved, still gives a cosine of 1.0 against an equal-norm reference (Copilot, PR 913,
# round 3; doubling only the 1,024 projector rows gives a merged cosine of 0.9958). Two more bounds, on the same two tensors:
#   - relative error, norm(mine - ref) / norm(ref), at most 0.10. Measured on the four captures: 0.0254 (shapes), 0.0353 (chart), 0.0455 (icon), 0.0574 (flow), the same for
#     the merged embeddings. The largest is about 57 percent of the ceiling; the module's own bf16 against float32 difference at 1,280 pixels was 0.072, also below it.
#   - norm ratio, norm(mine) / norm(ref), within 1 +/- 0.02. Measured: 1.0007, 0.9989, 0.9999, 0.9999 (projector), so the largest departure is 0.0011, about 5 percent of the band.
#     This bound is the sharp one for a gain error: a gain of 1.03 has a relative error of only about 0.03, inside the first bound, and a norm ratio of 1.03, outside the second.
# Scaled by 2 gives a relative error of 1.0 and a norm ratio of 2.0; scaled by 0.5 gives 0.5 and 0.5. Both fail both bounds. These tolerances were chosen after the four
# measurements above, with wide room on each side, and they do not detect a change of the output by less than 2 percent in norm.
PROJECTOR_COS_MIN = 0.995
EMBEDS_COS_MIN = 0.995
REL_MAX = 0.10
NORM_RATIO_BAND = 0.02
EXACT_ROWS = "BOS, newline rows, separator and the two text rows"


def cmp(a, b) -> dict:
    import torch
    a2, b2 = a.double().flatten(), b.double().flatten()
    return {"cos": float(torch.nn.functional.cosine_similarity(a2, b2, dim=0)), "rel": float((a2 - b2).norm() / b2.norm()),
            "maxabs": float((a2 - b2).abs().max()), "norm_ratio": float(a2.norm() / b2.norm()), "bit_equal": bool(torch.equal(a, b)), "shape": list(a.shape)}


def structure(emb, ref) -> dict:
    import torch
    """Rows that come straight from a table (the embedding rows, `image_newline`, `view_seperator`) must equal the reference bit for bit."""
    n = ref.shape[0]
    newline_rows = [1 + 33 * r + 32 for r in range(32)]
    fixed = [0] + newline_rows + [1057, n - 2, n - 1]
    return {"fixed_rows_equal": bool(emb.shape == ref.shape and all(torch.equal(emb[i], ref[i]) for i in fixed)), "fixed_rows": len(fixed)}


def compute_verdict(res: dict) -> list:
    """The reasons a result fails (empty list: pass). Works on the result dictionary alone. A NaN metric fails."""
    why = []
    if res.get("image_sha_match") is not True:
        why.append("the padded image is not the one the capture was made from (sha256 differs or was not checked)")
    for key, floor in (("projector", PROJECTOR_COS_MIN), ("embeds", EMBEDS_COS_MIN)):
        m = res.get(key)
        if not isinstance(m, dict):
            why.append(f"{key} was not compared")
            continue
        vals = [m.get(k) for k in ("cos", "rel", "maxabs", "norm_ratio")]
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in vals):
            why.append(f"{key} has a non-finite or missing metric {vals}")
            continue
        if m["cos"] < floor:
            why.append(f"{key} cosine {m['cos']:.6f} < {floor}")
        if m["rel"] > REL_MAX:
            why.append(f"{key} relative error {m['rel']:.4f} > {REL_MAX}")
        if abs(m["norm_ratio"] - 1.0) > NORM_RATIO_BAND:
            why.append(f"{key} norm ratio {m['norm_ratio']:.4f} is outside 1 +/- {NORM_RATIO_BAND}")
    if res.get("embeds", {}).get("shape") != [1060, 1280]:
        why.append(f"embeds shape {res.get('embeds', {}).get('shape')} is not [1060, 1280]")
    if res.get("projector", {}).get("shape") != [1, 1024, 1280]:
        why.append(f"projector shape {res.get('projector', {}).get('shape')} is not [1, 1024, 1280]")
    if res.get("structure", {}).get("fixed_rows_equal") is not True:
        why.append(f"{EXACT_ROWS} do not equal the reference")
    return why


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--cap", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16",
                    help="float32 runs the same module in full precision, to show how much of a difference from the capture is bf16 noise (the verdict applies to bfloat16 only)")
    ap.add_argument("--save-embeds", help="write the merged embeddings to this .pt file (an older file there is moved to .previous first)")
    a = ap.parse_args(argv)
    results.move_aside(a.out, a.save_embeds)    # an older result (or embeddings file) must not stand for this run; see results.py
    res = {}
    return results.run_recorded(res, lambda: _run(a, res), a.out)


def _run(a, res) -> int:
    import torch
    if a.threads:
        torch.set_num_threads(a.threads)
    import unlimited_svg_encoder as E
    from PIL import Image
    cap = torch.load(a.cap, weights_only=False)             # trusted: written on this machine by hf_capture.py
    res.update({"cap": Path(a.cap).name, "image": Path(a.image).name, "torch": torch.__version__, "threads": torch.get_num_threads()})
    t = time.time()
    enc = E.Encoder.load(a.weights, a.tokenizer, dtype=getattr(torch, a.dtype))
    res["dtype"] = a.dtype
    res["load_s"] = round(time.time() - t, 1)
    res["prompt_tail_ids"] = enc.text_ids
    with Image.open(a.image) as im:
        padded = E.prepare_image(im)
    res["image_sha_match"] = hashlib.sha256(padded.tobytes()).hexdigest() == cap["image_sha256"]
    t = time.time()
    proj = enc.project(padded)
    res["project_s"] = round(time.time() - t, 1)
    emb = enc.merge(proj)
    res["projector"] = cmp(proj, cap["projector"][0])
    res["embeds"] = cmp(emb, cap["embeds"])
    res["structure"] = structure(emb, cap["embeds"])
    why = compute_verdict(res)
    res["verdict"] = {"pass": not why, "why": why,
                      "thresholds": {"projector_cos_min": PROJECTOR_COS_MIN, "embeds_cos_min": EMBEDS_COS_MIN}}
    if a.save_embeds:
        torch.save(emb, a.save_embeds)
    return 0 if res["verdict"]["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
