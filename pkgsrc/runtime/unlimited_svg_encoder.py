# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The image side of baidu/Unlimited-SVG on the host, in plain torch: image preparation, the SAM ViT-B and CLIP-L encoder, the linear
projector, and the merge into the decoder's input embeddings.

Why this file exists. The model repository ships its own Python (`deepencoder.py`, `modeling_unlimitedsvg.py`) and loading it needs
`trust_remote_code`. Its `infer()` also passes model output to `eval()`. This module re-states the encoder, the projector and the
merge in about 300 lines, reads only tensors from the safetensors file, imports nothing from the repository, and never calls `infer()`.
Nothing here executes code that came with the weights.

Where the layers come from: the encoder blocks follow `deepencoder.py` of baidu/Unlimited-SVG (MIT licence), which in turn adapts
Meta's segment-anything image encoder (Apache-2.0) and the DeepSeek-OCR CLIP tower (MIT). `tests/test_unlimited_svg_encoder.py` and
`scripts/unlimited_svg/check_encoder.py` compare this module with the Hugging Face CPU captures (projector output and merged embeddings).

The flow (the card's, for a 2048 by 2048 global view and no tiles):

  1. flatten alpha onto white, apply the EXIF orientation, `ImageOps.pad` to 2048 x 2048 with grey 127 (bicubic);
  2. scale to 0..1, normalise with mean 0.5 and std 0.5, cast to bfloat16;
  3. SAM ViT-B (patch 16, so a 128 x 128 grid; windows of 14 with four global blocks; relative position bias) gives a
     [1024, 32, 32] map after two stride-2 convolutions;
  4. CLIP-L takes that map as its patch embeddings (a class token and a position table interpolated from 16 x 16 to 32 x 32), and its
     1,024 patch rows are concatenated with the SAM rows into 2,048 features;
  5. the projector (one linear layer, 2048 to 1280) gives 1,024 vectors;
  6. the merge: 32 rows of (32 vectors, then `image_newline`), then `view_seperator` (1,057 vectors; the spelling is the checkpoint's),
     placed between BOS and the tokens of " SVG:". That is 1 + 1,057 + 2 = 1,060 decoder positions.

Memory: the global SAM blocks add a relative-position bias of 16,384 x 16,384 per head (537 MB of bf16, 1.07 GB of float32, each). `bias_budget` bounds the bytes
of bias built at once, counted in the dtype the encoder runs in (default 1.5 GB: two heads at a time in a bfloat16 global block, one at a time in float32, while a
windowed block, whose bias is 196 x 196, runs all its heads in one call). The answer does not depend on the budget (attention is per head);
`tests/test_unlimited_svg_encoder.py` checks that. The image path before the encoder has its own bound, `IMAGE_STAGE_BUDGET` (the same 1.5 GB): the pixel tensor is
2048 x 2048 whatever the size of the upload, so what grows with the upload is the decoded image and the copies `prepare_image` makes of it.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE_SIZE = 2048                 # the card's global view; the model was also trained at 1024 and 1280 but the card flow is 2048
GREY = (127, 127, 127)            # int(0.5 * 255), the fill the model code uses
PATCH = 16
GRID = IMAGE_SIZE // PATCH        # 128 SAM patches per side
OUT_SIDE = GRID // 4              # 32 after the two stride-2 convolutions
N_VISION = OUT_SIDE * OUT_SIDE    # 1024 projector vectors
N_IMAGE_ROWS = OUT_SIDE * (OUT_SIDE + 1) + 1       # 32 rows of 33, plus the separator = 1057
H = 1280                          # decoder width
BOS_ID = 0
PROMPT_TAIL = " SVG:"             # the card's prompt "<image> SVG:" with the image marker removed (the text after it)
DEFAULT_BIAS_BUDGET = 1_500_000_000      # bytes of attention bias materialised at once in the SAM blocks (counted in the dtype the encoder runs in)
IMAGE_STAGE_BUDGET = DEFAULT_BIAS_BUDGET  # bytes the image path (decode, EXIF, alpha, resize, pixel tensor) may add to the process for the largest image the server accepts


# ------------------------------------------------------------------------------------------------ image preparation ----------
def flatten_alpha(image):
    """Composite transparent pixels onto white, as the card does, so that they do not turn black. Returns an RGB image (the same object when the input is
    already opaque RGB, so a caller must not change it)."""
    from PIL import Image
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image if image.mode == "RGB" else image.convert("RGB")      # the caller only reads the result; no copy of a large RGB image
    rgba = image if image.mode == "RGBA" else image.convert("RGBA")       # no copy of a large RGBA image that is already RGBA
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def prepare_image(image):
    """The card's preprocessing: EXIF transpose, alpha flattened onto white, long edge scaled to 2048 and centred on a grey 2048 x 2048 canvas.
    `image` is an opened PIL image. Returns an RGB PIL image of exactly 2048 x 2048. An image more than 4,096 times longer than wide (or the reverse)
    becomes a line one pixel thick, as the server accepts it; the module does not refuse it."""
    from PIL import Image, ImageOps
    flat = flatten_alpha(_oriented(image))
    w, h = flat.size
    short = round(min(w, h) / max(w, h) * IMAGE_SIZE)                        # the scaled short edge, rounded the way `ImageOps.pad` rounds it
    if short >= 1:
        return ImageOps.pad(flat, (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.BICUBIC, color=GREY)
    # A ratio above 4,096 to 1 (5,000 by 1, 12,000 by 2) scales to a short edge that rounds to zero, and `ImageOps.pad` then fails in the resize. The server's
    # size checks accept such an image, so it is served: the short edge is one pixel, centred on the grey canvas as `ImageOps.pad` would have centred it.
    new = (IMAGE_SIZE, 1) if w >= h else (1, IMAGE_SIZE)
    out = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), GREY)
    out.paste(flat.resize(new, Image.Resampling.BICUBIC), (0, round((IMAGE_SIZE - 1) * 0.5)) if w >= h else (round((IMAGE_SIZE - 1) * 0.5), 0))
    return out


def _oriented(image):
    """The image with its EXIF orientation applied. `ImageOps.exif_transpose` returns a full copy even when there is nothing to turn, which at the
    pixel limit is 400 MB of RGBA for no reason, so an image without a turning orientation is returned as it is (the caller only reads it)."""
    from PIL import ImageOps
    image.load()
    if image.getexif().get(0x0112, 1) in (1, None):                       # 0x0112 is the Orientation tag; 1 means upright
        return image
    return ImageOps.exif_transpose(image)


def to_tensor(padded) -> torch.Tensor:
    """[1, 3, 2048, 2048] float32: scale to 0..1, subtract 0.5 and divide by 0.5 (the model's normalisation). The cast to the encoder's dtype is done by
    the caller (`Encoder.project`), once, so that a float32 encoder sees unrounded pixels and a bfloat16 one gets the same rounding the reference applies."""
    if padded.size != (IMAGE_SIZE, IMAGE_SIZE) or padded.mode != "RGB":
        raise ValueError(f"expected a {IMAGE_SIZE}x{IMAGE_SIZE} RGB image, got {padded.size} {padded.mode}")
    buf = torch.frombuffer(bytearray(padded.tobytes()), dtype=torch.uint8).reshape(IMAGE_SIZE, IMAGE_SIZE, 3)
    x = buf.permute(2, 0, 1).float() / 255.0
    return ((x - 0.5) / 0.5).unsqueeze(0)


# ------------------------------------------------------------------------------------------------ SAM ViT-B ------------------
def _interp_abs_pos(pos: torch.Tensor, tgt: int) -> torch.Tensor:
    """pos [1, S, S, C] -> [1, tgt, tgt, C]: bicubic with antialiasing in float32, then back to the stored dtype (as the model code does)."""
    if pos.size(1) == tgt:
        return pos
    dt = pos.dtype
    x = F.interpolate(pos.permute(0, 3, 1, 2).float(), size=(tgt, tgt), mode="bicubic", antialias=True, align_corners=False)
    return x.to(dt).permute(0, 2, 3, 1)


def _get_rel_pos(q_size: int, k_size: int, rel_pos: torch.Tensor) -> torch.Tensor:
    max_rel = int(2 * max(q_size, k_size) - 1)
    if rel_pos.shape[0] != max_rel:
        dt = rel_pos.dtype
        r = F.interpolate(rel_pos.float().reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1), size=max_rel, mode="linear").to(dt)
        rel_pos = r.reshape(-1, max_rel).permute(1, 0)
    q = torch.arange(q_size)[:, None] * max(k_size / q_size, 1.0)
    k = torch.arange(k_size)[None, :] * max(q_size / k_size, 1.0)
    return rel_pos[((q - k) + (k_size - 1) * max(q_size / k_size, 1.0)).long()]


def _rel_bias(q: torch.Tensor, rel_h: torch.Tensor, rel_w: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Decomposed relative-position bias for q [n, h*w, d]: returns [n, h*w, h*w]."""
    Rh, Rw = _get_rel_pos(h, h, rel_h), _get_rel_pos(w, w, rel_w)
    n, _, d = q.shape
    rq = q.reshape(n, h, w, d)
    bh = torch.einsum("bhwc,hkc->bhwk", rq, Rh).reshape(n, h * w, h, 1)
    bw = torch.einsum("bhwc,wkc->bhwk", rq, Rw).reshape(n, h * w, 1, w)
    return (bh + bw).reshape(n, h * w, h * w)


def slices_per_call(n_tokens: int, budget: int, itemsize: int = 2) -> int:
    """How many (window, head) slices of attention bias, each n_tokens x n_tokens of `itemsize` bytes an element (2 for the server's bfloat16, 4 for
    float32), fit in `budget` bytes (at least one)."""
    return max(1, budget // (n_tokens * n_tokens * itemsize))


class _SamAttention(nn.Module):
    def __init__(self, dim: int, heads: int, size: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.rel_pos_h = nn.Parameter(torch.zeros(2 * size - 1, dim // heads))
        self.rel_pos_w = nn.Parameter(torch.zeros(2 * size - 1, dim // heads))
        self.bias_budget = DEFAULT_BIAS_BUDGET

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, Hh, W, _ = x.shape
        qkv = self.qkv(x).reshape(B, Hh * W, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, B * self.heads, Hh * W, -1).unbind(0)       # [B*heads, N, d]
        outs = []
        N = Hh * W
        step = slices_per_call(N, self.bias_budget, q.element_size())
        for s in range(0, B * self.heads, step):                               # slices are independent, so chunking does not change the result
            qc, kc, vc = q[s:s + step], k[s:s + step], v[s:s + step]
            bias = _rel_bias(qc, self.rel_pos_h, self.rel_pos_w, Hh, W)
            n = qc.shape[0]
            outs.append(F.scaled_dot_product_attention(qc.view(1, n, Hh * W, -1), kc.view(1, n, Hh * W, -1), vc.view(1, n, Hh * W, -1),
                                                       attn_mask=bias.view(1, n, Hh * W, Hh * W)).view(n, Hh * W, -1))
            del bias                                                           # freed before the next chunk builds its own, so the peak is one mask
        o = torch.cat(outs, 0).view(B, self.heads, Hh, W, -1).permute(0, 2, 3, 1, 4).reshape(B, Hh, W, -1)
        return self.proj(o)


def _window_partition(x: torch.Tensor, ws: int):
    B, Hh, W, C = x.shape
    ph, pw = (ws - Hh % ws) % ws, (ws - W % ws) % ws
    if ph or pw:
        x = F.pad(x, (0, 0, 0, pw, 0, ph))
    Hp, Wp = Hh + ph, W + pw
    x = x.view(B, Hp // ws, ws, Wp // ws, ws, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws, ws, C), (Hp, Wp)


def _window_unpartition(win: torch.Tensor, ws: int, pad_hw, hw):
    Hp, Wp = pad_hw
    Hh, W = hw
    B = win.shape[0] // (Hp * Wp // ws // ws)
    x = win.view(B, Hp // ws, Wp // ws, ws, ws, -1).permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, -1)
    return x[:, :Hh, :W, :].contiguous() if (Hp > Hh or Wp > W) else x


class _SamMLP(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.lin1, self.lin2 = nn.Linear(dim, hidden), nn.Linear(hidden, dim)

    def forward(self, x):
        return self.lin2(F.gelu(self.lin1(x)))


class _SamBlock(nn.Module):
    def __init__(self, dim: int, heads: int, window: int):
        super().__init__()
        self.window = window
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        # a window block's bias table is sized for its window (14), a global block's for the 64 x 64 grid of the 1024 pixel pretraining
        self.attn = _SamAttention(dim, heads, window if window else 1024 // PATCH)
        self.mlp = _SamMLP(dim, dim * 4)

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        if self.window > 0:
            Hh, W = x.shape[1], x.shape[2]
            x, pad_hw = _window_partition(x, self.window)
        x = self.attn(x)
        if self.window > 0:
            x = _window_unpartition(x, self.window, pad_hw, (Hh, W))
        x = shortcut + x
        return x + self.mlp(self.norm2(x))


class _LayerNorm2d(nn.Module):
    def __init__(self, c: int, eps: float = 1e-6):
        super().__init__()
        self.weight, self.bias, self.eps = nn.Parameter(torch.ones(c)), nn.Parameter(torch.zeros(c)), eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        return self.weight[:, None, None] * ((x - u) / torch.sqrt(s + self.eps)) + self.bias[:, None, None]


class _PatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, 768, kernel_size=PATCH, stride=PATCH)

    def forward(self, x):
        return self.proj(x).permute(0, 2, 3, 1)


class SamEncoder(nn.Module):
    """SAM ViT-B image encoder with the two extra stride-2 convolutions (`net_2`, `net_3`) this model adds. [1,3,2048,2048] -> [1,1024,32,32]."""
    GLOBAL = (2, 5, 8, 11)

    def __init__(self):
        super().__init__()
        self.patch_embed = _PatchEmbed()
        self.pos_embed = nn.Parameter(torch.zeros(1, 1024 // PATCH, 1024 // PATCH, 768))
        self.blocks = nn.ModuleList(_SamBlock(768, 12, 0 if i in self.GLOBAL else 14) for i in range(12))
        self.neck = nn.Sequential(nn.Conv2d(768, 256, 1, bias=False), _LayerNorm2d(256), nn.Conv2d(256, 256, 3, padding=1, bias=False), _LayerNorm2d(256))
        self.net_2 = nn.Conv2d(256, 512, 3, stride=2, padding=1, bias=False)
        self.net_3 = nn.Conv2d(512, 1024, 3, stride=2, padding=1, bias=False)

    def forward(self, x):
        x = self.patch_embed(x)
        x = x + _interp_abs_pos(self.pos_embed, x.size(1))
        for blk in self.blocks:
            x = blk(x)
        x = self.neck(x.permute(0, 3, 1, 2))
        return self.net_3(self.net_2(x))


# ------------------------------------------------------------------------------------------------ CLIP-L ---------------------
class _ClipEmbeddings(nn.Module):
    def __init__(self):
        super().__init__()
        self.class_embedding = nn.Parameter(torch.zeros(1024))
        self.patch_embedding = nn.Conv2d(3, 1024, kernel_size=14, stride=14, bias=False)       # unused here: SAM's map stands in for it
        self.position_embedding = nn.Embedding(257, 1024)

    def forward(self, patch_embeds: torch.Tensor) -> torch.Tensor:
        p = patch_embeds.flatten(2).transpose(1, 2)                       # [1, 1024, 1024]
        cls = self.class_embedding.expand(p.shape[0], 1, -1)
        x = torch.cat([cls, p], dim=1)
        pos = self.position_embedding.weight.unsqueeze(0)                  # [1, 257, 1024]
        src, tgt = int(math.sqrt(pos.shape[1] - 1)), int(math.sqrt(x.shape[1]))
        if src != tgt:
            dt = pos.dtype
            grid = pos[0, 1:].reshape(1, src, src, -1).permute(0, 3, 1, 2).float()
            grid = F.interpolate(grid, size=(tgt, tgt), mode="bicubic", antialias=True, align_corners=False).to(dt)
            pos = torch.cat([pos[0, :1], grid.permute(0, 2, 3, 1).reshape(tgt * tgt, -1)], 0).unsqueeze(0)
        return x + pos


class _ClipAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv_proj, self.out_proj = nn.Linear(dim, dim * 3), nn.Linear(dim, dim)

    def forward(self, x):
        b, s, _ = x.shape
        q, k, v = self.qkv_proj(x).view(b, s, 3, self.heads, -1).unbind(2)
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return self.out_proj(o.transpose(1, 2).reshape(b, s, -1))


class _ClipMLP(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, hidden), nn.Linear(hidden, dim)

    def forward(self, x):
        y = self.fc1(x)
        return self.fc2(y * torch.sigmoid(1.702 * y))                      # quick_gelu


class _ClipBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_norm1, self.layer_norm2 = nn.LayerNorm(1024, eps=1e-5), nn.LayerNorm(1024, eps=1e-5)
        self.self_attn, self.mlp = _ClipAttention(1024, 16), _ClipMLP(1024, 4096)

    def forward(self, x):
        h = x + self.self_attn(self.layer_norm1(x))
        return h + self.mlp(self.layer_norm2(h))


class _ClipTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(_ClipBlock() for _ in range(24))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class ClipEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = _ClipEmbeddings()
        self.pre_layrnorm = nn.LayerNorm(1024, eps=1e-5)                   # the checkpoint's spelling
        self.transformer = _ClipTransformer()

    def forward(self, sam_map: torch.Tensor) -> torch.Tensor:
        return self.transformer(self.pre_layrnorm(self.embeddings(sam_map)))


# ------------------------------------------------------------------------------------------------ the whole image side -------
class VisionTower(nn.Module):
    """SAM, CLIP, projector, and the two learned separator vectors. Parameter names match the checkpoint (without the `model.` prefix)."""

    def __init__(self):
        super().__init__()
        self.sam_model, self.vision_model = SamEncoder(), ClipEncoder()
        self.projector = nn.Module()
        self.projector.layers = nn.Linear(2048, H)
        self.image_newline = nn.Parameter(torch.zeros(H))
        self.view_seperator = nn.Parameter(torch.zeros(H))

    def project(self, pixels: torch.Tensor) -> torch.Tensor:
        """[1,3,2048,2048] bf16 -> projector output [1, 1024, 1280] (what the Hugging Face hook on `projector` records)."""
        sam = self.sam_model(pixels)                                       # [1, 1024, 32, 32]
        clip = self.vision_model(sam)                                      # [1, 1025, 1024]
        feats = torch.cat((clip[:, 1:], sam.flatten(2).permute(0, 2, 1)), dim=-1)      # [1, 1024, 2048]
        return self.projector.layers(feats)

    def merge_image_rows(self, proj: torch.Tensor) -> torch.Tensor:
        """projector output [1, 1024, 1280] -> the 1,057 image rows: 32 x (32 vectors + image_newline), then view_seperator."""
        g = proj.reshape(OUT_SIDE, OUT_SIDE, H)
        g = torch.cat([g, self.image_newline[None, None, :].expand(OUT_SIDE, 1, H)], dim=1).reshape(-1, H)
        return torch.cat([g, self.view_seperator[None, :]], dim=0)


def _encoder_tensor_names(f) -> list[str]:
    return [k for k in f.keys() if k.startswith(("model.sam_model.", "model.vision_model.", "model.projector.", "model.image_newline", "model.view_seperator"))]


class Encoder:
    """Loads the image side from a safetensors file and turns a PIL image into the decoder's prefill embeddings.

        enc = Encoder.load(weights_path, tokenizer_path)
        embeds = enc.embeds(pil_image)          # [1060, 1280] bfloat16

    `weights_path` is read through safetensors only (no pickle). `tokenizer_path` is the `tokenizer.json` of the same revision."""

    def __init__(self, tower: VisionTower, text_ids: list[int], text_rows: torch.Tensor, bos_row: torch.Tensor):
        self.tower, self.text_ids, self.text_rows, self.bos_row = tower, text_ids, text_rows, bos_row

    @classmethod
    def load(cls, weights_path: str, tokenizer_path: str, bias_budget: int = DEFAULT_BIAS_BUDGET, dtype=torch.bfloat16) -> "Encoder":
        from safetensors import safe_open
        from tokenizers import Tokenizer
        with torch.device("meta"):
            tower = VisionTower()
        with safe_open(weights_path, "pt") as f:
            sd = {k[len("model."):]: f.get_tensor(k).to(dtype) for k in _encoder_tensor_names(f)}
            ids = Tokenizer.from_file(tokenizer_path).encode(PROMPT_TAIL, add_special_tokens=False).ids
            sl = f.get_slice("model.embed_tokens.weight")
            rows = torch.cat([sl[i:i + 1] for i in ids], 0).to(dtype)         # only the rows this prompt uses
            bos = sl[BOS_ID:BOS_ID + 1].to(dtype)
        for k in tower.state_dict():
            if k not in sd:
                raise ValueError(f"the checkpoint has no tensor model.{k}")
        extra = sorted(set(sd) - set(tower.state_dict()))
        if extra:
            raise ValueError(f"the checkpoint has encoder tensors this module does not know: {extra[:5]}")
        tower.load_state_dict(sd, strict=True, assign=True)
        tower.eval()
        for m in tower.modules():
            if isinstance(m, _SamAttention):
                m.bias_budget = bias_budget
        return cls(tower, list(ids), rows, bos)

    @torch.inference_mode()
    def project(self, padded_image) -> torch.Tensor:
        return self.tower.project(to_tensor(padded_image).to(self.text_rows.dtype))

    @torch.inference_mode()
    def merge(self, proj: torch.Tensor) -> torch.Tensor:
        """projector output [1, 1024, 1280] -> prefill embeddings [1060, 1280]: BOS, the image rows, then the rows of " SVG:"."""
        return torch.cat([self.bos_row, self.tower.merge_image_rows(proj), self.text_rows], 0)

    @torch.inference_mode()
    def embeds(self, image) -> torch.Tensor:
        """An opened PIL image -> prefill embeddings [1060, 1280] bfloat16 (preprocessing, encoder, projector, merge)."""
        return self.merge(self.project(prepare_image(image)))
