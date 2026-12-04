# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Compare the packaged encoder's SAM and CLIP layers with the model repository's own `deepencoder.py`. CPU only, no chip, no lease.

    python cross_check_encoder.py --weights W.safetensors --repo-code DIR_WITH_deepencoder.py --image shapes.png [--side 1280]

The repository's file is imported here, from a local copy of the model repository, only to compare. The packaged code (`pkgsrc/runtime/unlimited_svg_encoder.py`)
never imports it, and this script is not part of the bundle. The same real weights are loaded into both implementations in float32 and both get the same
padded image. It prints one JSON line: the relative and absolute differences of the SAM output and of the CLIP output (0.0 means bit for bit equal), and the
packaged module in bfloat16 against the float32 projector output (a measure of bf16 noise at this size).

At 1,280 by 1,280 pixels with the real weights (shapes image), the run on 2026-12-03 gave SAM and CLIP differences of exactly 0.0, and a bf16 against
float32 projector difference of 7.2 percent relative (cosine 0.9974). An earlier run of the same comparison gave 6.0 percent (cosine 0.9982); the difference
between the two was not traced. The full 2,048 pixel size was not run here: the repository's float32 SAM takes long on a CPU and the layers are the
same at any size, because the window and relative-position code is shared.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pkgsrc" / "runtime"))


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--repo-code", required=True, help="a directory holding the model repository's deepencoder.py")
    ap.add_argument("--image", required=True)
    ap.add_argument("--side", type=int, default=1280)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    sys.path.insert(0, a.repo_code)
    import deepencoder as D                       # the model repository's code, local copy, imported to compare only
    import unlimited_svg_encoder as E
    from PIL import Image, ImageOps
    from safetensors import safe_open
    sd = {}
    with safe_open(a.weights, "pt") as f:
        for k in f.keys():
            if k.startswith(("model.sam_model.", "model.vision_model.", "model.projector.")):
                sd[k[len("model."):]] = f.get_tensor(k).float()
    ref_sam, ref_clip = D.build_sam_vit_b(), D.build_clip_l()
    ref_sam.load_state_dict({k[len("sam_model."):]: v for k, v in sd.items() if k.startswith("sam_model.")}, strict=True)
    ref_clip.load_state_dict({k[len("vision_model."):]: v for k, v in sd.items() if k.startswith("vision_model.")}, strict=False)
    ref_sam.eval()
    ref_clip.eval()
    with torch.device("meta"):
        mine = E.VisionTower()
    own = {k: v.clone() for k, v in sd.items() if not k.startswith("projector.")}
    own.update({"projector.layers.weight": sd["projector.layers.weight"], "projector.layers.bias": sd["projector.layers.bias"],
                "image_newline": torch.zeros(1280), "view_seperator": torch.zeros(1280)})
    mine.load_state_dict(own, strict=True, assign=True)
    mine.eval()
    with Image.open(a.image) as im:
        pad = ImageOps.pad(E.flatten_alpha(im), (a.side, a.side), method=Image.Resampling.BICUBIC, color=E.GREY)
    x = torch.from_numpy(np.asarray(pad).copy()).permute(2, 0, 1).float().div(255).sub(0.5).div(0.5).unsqueeze(0)
    out = {"side": a.side}
    with torch.inference_mode():
        t = time.time()
        s_ref = ref_sam(x)
        out["ref_sam_s"] = round(time.time() - t, 1)
        t = time.time()
        s_me = mine.sam_model(x)
        out["my_sam_s"] = round(time.time() - t, 1)
        out["sam_rel"], out["sam_maxabs"] = rel(s_me, s_ref), float((s_me - s_ref).abs().max())
        c_ref, c_me = ref_clip(x, s_ref), mine.vision_model(s_ref)                       # both CLIPs get the reference's SAM output
        out["clip_rel"], out["clip_maxabs"] = rel(c_me, c_ref), float((c_me - c_ref).abs().max())
        feats = torch.cat((c_ref[:, 1:], s_ref.flatten(2).permute(0, 2, 1)), -1)
        p_ref = torch.nn.functional.linear(feats, sd["projector.layers.weight"], sd["projector.layers.bias"])
        p_bf = mine.to(torch.bfloat16).project(x.bfloat16())
        out["bf16_vs_fp32_projector_rel"] = rel(p_bf.float(), p_ref)
        out["bf16_vs_fp32_projector_cos"] = float(torch.nn.functional.cosine_similarity(p_bf.double().flatten(), p_ref.double().flatten(), dim=0))
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
