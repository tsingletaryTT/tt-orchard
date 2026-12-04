# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Measure the host memory the Unlimited-SVG image path takes for one image. CPU only, no chip, no lease.

    python measure_memory.py --image big.png --pipeline float32 [--weights W.safetensors --tokenizer tokenizer.json] [--out result.json]

Run one image per process: the peak of a process cannot be split between two images. The script reads the Linux process status (`VmRSS`, and `VmHWM`, the
peak resident size, which it resets between stages by writing 5 to /proc/self/clear_refs) and, for tensor allocations, the torch profiler's memory events
(the peak of the running sum of allocations and frees that torch made; that is the "peak tensor memory"). Memory held by PIL is in the resident size only.

Two pixel pipelines are compared. Both start from the same prepared 2048 x 2048 RGB image and both give the encoder a bfloat16 tensor.
  float32     the code in the repository now (`to_tensor` keeps float32 and the caller casts once);
  bf16-early  the code before review round 1 of PR 913 (`to_tensor` cast to bfloat16 itself), reproduced below.

An older file at `--out` is moved to `<out>.previous` first, and an error writes `crash` into `--out` (exit 2), so a file there belongs to this run (`results.py`).

Without --weights only the image stages run, so the figures hold the image alone. With --weights the encoder runs too and the figures include it.
The stages, in order: `decode` (the server's own `open_checked_image`, with the server's limits), `prepare` (`prepare_image`: EXIF, alpha, resize and pad
to 2048), `pixels` (the tensor the encoder receives), `encode` (the tower and the merge; only with --weights).
"""
import argparse
import os
import sys
import time
from pathlib import Path

# torch, ttnn, PIL, tokenizers and safetensors are imported inside the recorded run, never here: an ImportError at the top would end the script before
# the older --out is moved aside and before a result is written (see results.py).

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "pkgsrc" / "runtime"))
sys.path.insert(0, str(ROOT / "pkgsrc" / "server"))

import results  # noqa: E402


def to_tensor_bf16_early(padded):
    import torch
    import unlimited_svg_encoder as enc
    """`to_tensor` as it was before review round 1 of PR 913: float32 scaling and then the cast to bfloat16 inside the function."""
    buf = torch.frombuffer(bytearray(padded.tobytes()), dtype=torch.uint8).reshape(enc.IMAGE_SIZE, enc.IMAGE_SIZE, 3)
    x = buf.permute(2, 0, 1).float() / 255.0
    return ((x - 0.5) / 0.5).to(torch.bfloat16).unsqueeze(0)


def status_kb(key: str) -> int:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(key + ":"):
                return int(line.split()[1])
    raise RuntimeError(f"no {key} in /proc/self/status")


def reset_peak() -> None:
    """Set VmHWM to the current resident size (Linux 4.0 and later)."""
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")


def tensor_peak_bytes(prof) -> int:
    """Peak of the running sum of torch's CPU allocations (positive) and frees (negative), in time order."""
    evs = sorted(prof.profiler.function_events, key=lambda e: e.time_range.start)
    cur = peak = 0
    for e in evs:
        cur += e.self_cpu_memory_usage
        peak = max(peak, cur)
    return peak


class Stage:
    """Context manager: reset the peak, run the body under the torch memory profiler, record resident peak and tensor peak."""

    def __init__(self, out: dict, name: str, profile: bool = True):
        self.out, self.name, self.profile = out, name, profile

    def __enter__(self):
        from torch.profiler import ProfilerActivity, profile
        self.rss0 = status_kb("VmRSS")
        reset_peak()
        self.t0 = time.time()
        self.prof = profile(activities=[ProfilerActivity.CPU], profile_memory=True) if self.profile else None
        if self.prof:
            self.prof.__enter__()
        return self

    def __exit__(self, *exc):
        if self.prof:
            self.prof.__exit__(*exc)
        rec = {"seconds": round(time.time() - self.t0, 2), "rss_start_mb": round(self.rss0 / 1024, 1), "rss_end_mb": round(status_kb("VmRSS") / 1024, 1),
               "peak_rss_mb": round(status_kb("VmHWM") / 1024, 1), "peak_rss_above_start_mb": round((status_kb("VmHWM") - self.rss0) / 1024, 1)}
        if self.prof:
            rec["peak_tensor_mb"] = round(tensor_peak_bytes(self.prof) / 2**20, 1)
        self.out[self.name] = rec
        return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--pipeline", choices=("float32", "bf16-early"), required=True)
    ap.add_argument("--weights")
    ap.add_argument("--tokenizer")
    ap.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16", help="the encoder's dtype (the server uses bfloat16)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-pixels", type=int, default=None, help="the server's UNLIMITED_SVG_MAX_PIXELS (default: the server's own default)")
    ap.add_argument("--max-side", type=int, default=None)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    results.move_aside(a.out)                  # an older result must not stand for this run; see results.py
    out = {}
    return results.run_recorded(out, lambda: _run(a, out), a.out, indent=1)


def _run(a, out) -> int:
    import torch
    import unlimited_svg_encoder as enc
    torch.set_num_threads(a.threads)
    import unlimited_svg_asgi as srv

    env = {}
    if a.max_pixels:
        env["UNLIMITED_SVG_MAX_PIXELS"] = str(a.max_pixels)
    if a.max_side:
        env["UNLIMITED_SVG_MAX_SIDE"] = str(a.max_side)
    lim = srv.settings(env)
    out.update({"pipeline": a.pipeline, "image": os.path.basename(a.image), "image_bytes": os.path.getsize(a.image), "limits": {k: lim[k] for k in ("max_pixels", "max_side", "max_image_bytes")},
           "threads": a.threads, "encoder_dtype": a.dtype, "torch": torch.__version__, "loadavg_at_start": list(os.getloadavg()), "rss_at_start_mb": round(status_kb("VmRSS") / 1024, 1)})
    encoder = None
    if a.weights:
        t0 = time.time()
        encoder = enc.Encoder.load(a.weights, a.tokenizer, dtype=getattr(torch, a.dtype))
        out["weights_loaded"] = {"seconds": round(time.time() - t0, 1), "rss_mb": round(status_kb("VmRSS") / 1024, 1), "peak_rss_mb": round(status_kb("VmHWM") / 1024, 1)}
    raw = Path(a.image).read_bytes()
    with Stage(out, "decode", profile=False):
        im = srv.open_checked_image(raw, lim)
    out["image_size"], out["image_mode"] = list(im.size), im.mode
    # The server keeps the decoded bytes and the decoded image alive until the encoder has finished (`prepare` closes the image after `embeds`), so
    # so does this script: both are released after the encode stage.
    with Stage(out, "prepare", profile=False):
        padded = enc.prepare_image(im)
    to_tensor = enc.to_tensor if a.pipeline == "float32" else to_tensor_bf16_early
    with Stage(out, "pixels"):
        px = to_tensor(padded)
        px = px.to(encoder.text_rows.dtype if encoder is not None else torch.bfloat16)      # the caller's cast; a no-op for bf16-early with a bf16 encoder
    out["pixels_dtype"] = str(px.dtype)
    out["image_held_through_encode"] = True
    if encoder is not None:
        with Stage(out, "encode"):
            with torch.inference_mode():
                emb = encoder.merge(encoder.tower.project(px))
        out["embeds_shape"] = list(emb.shape)
    im.close()
    del raw
    # The peak is reset at the start of each stage, so the process peak is the largest of the stage peaks and the weight load.
    peaks = [out[k]["peak_rss_mb"] for k in ("decode", "prepare", "pixels", "encode") if k in out] + [out.get("weights_loaded", {}).get("peak_rss_mb", 0.0)]
    out["peak_rss_process_mb"] = max(peaks)
    out["loadavg_at_end"] = list(os.getloadavg())
    return 0


if __name__ == "__main__":
    sys.exit(main())
