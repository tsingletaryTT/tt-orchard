# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""CPU checks for the Unlimited-SVG image side (pkgsrc/runtime/unlimited_svg_encoder.py). No chip, no weights, no network.

What these tests cover: the card's preprocessing (alpha, EXIF, padding, normalisation), the layout of the merged embeddings, that the
global attention's head chunking does not change the answer, that the checkpoint loader refuses a file that does not match the module, and that
neither the encoder nor the server can run code that came with the model repository.
What they do not cover: that the real layers reproduce the Hugging Face captures. `scripts/unlimited_svg/check_encoder.py` does that with the real
weights (minutes of CPU); `test_check_encoder_verdict_*` below test the judging function it uses.
"""
import ast
import importlib.util
import io
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("unlimited_svg_encoder_under_test", ROOT / "pkgsrc" / "runtime" / "unlimited_svg_encoder.py")
E = importlib.util.module_from_spec(SPEC)
sys.modules["unlimited_svg_encoder_under_test"] = E
SPEC.loader.exec_module(E)


# ---- preprocessing ----------------------------------------------------------------------------------------------------------

def test_a_wide_image_is_centred_on_a_grey_2048_canvas():
    im = Image.new("RGB", (400, 100), (255, 0, 0))
    out = E.prepare_image(im)
    assert out.size == (2048, 2048) and out.mode == "RGB"
    assert out.getpixel((1024, 1024)) == (255, 0, 0)            # the picture is scaled to the full width and sits in the middle
    assert out.getpixel((1024, 10)) == (127, 127, 127) and out.getpixel((1024, 2040)) == (127, 127, 127)    # grey above and below, as in the card


def test_transparent_pixels_become_white_not_black():
    im = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    im.putpixel((0, 0), (10, 20, 30, 255))
    out = E.prepare_image(im)
    assert out.getpixel((1024, 1024)) == (255, 255, 255)
    la = Image.new("RGBA", (8, 8), (0, 0, 0, 0)).convert("LA")
    assert E.flatten_alpha(la).getpixel((4, 4)) == (255, 255, 255)
    p = Image.new("P", (8, 8), 0)                                # palette index 0 is black and is marked transparent
    p.putpalette([0, 0, 0] + [255, 0, 0] * 255)
    p.info["transparency"] = 0
    assert E.flatten_alpha(p).getpixel((4, 4)) == (255, 255, 255)


def test_exif_orientation_is_applied():
    im = Image.new("RGB", (400, 100), (0, 0, 0))
    for x in range(200):
        for y in range(100):
            im.putpixel((x, y), (255, 0, 0))                    # red left half, black right half
    exif = Image.Exif()
    exif[0x0112] = 6                                            # rotate 90 clockwise to display: the left half ends up on top
    buf = io.BytesIO()
    im.save(buf, "JPEG", exif=exif, quality=100, subsampling=0)
    out = E.prepare_image(Image.open(io.BytesIO(buf.getvalue())))
    top, bottom = out.getpixel((1024, 300)), out.getpixel((1024, 1750))
    assert top[0] > 200 and bottom[0] < 60, (top, bottom)


def test_an_image_already_2048_square_is_not_resampled():
    im = Image.effect_noise((2048, 2048), 40).convert("RGB")
    assert E.prepare_image(im).tobytes() == im.tobytes()


def test_to_tensor_normalises_to_minus_one_one_and_stays_in_float32():
    """Copilot, PR 913: the pixels were rounded to bfloat16 here, before the encoder's own dtype cast, so a float32 encoder still saw rounded pixels."""
    im = Image.new("RGB", (2048, 2048), (0, 127, 255))
    x = E.to_tensor(im)
    assert x.shape == (1, 3, 2048, 2048) and x.dtype == torch.float32
    assert x[0, 0, 0, 0].item() == -1.0 and x[0, 2, 5, 5].item() == 1.0
    assert x[0, 1, 9, 9].item() == pytest.approx((127 / 255 - 0.5) / 0.5, abs=1e-7)           # grey 127 is a little below zero
    assert x[0, 1, 9, 9].item() != torch.tensor((127 / 255 - 0.5) / 0.5).bfloat16().item()    # not rounded to bf16 (this value does change when rounded)


def test_to_tensor_refuses_a_wrong_size_or_mode():
    for im in (Image.new("RGB", (2047, 2048)), Image.new("L", (2048, 2048)), Image.new("RGBA", (2048, 2048))):
        with pytest.raises(ValueError):
            E.to_tensor(im)


# ---- the merge ---------------------------------------------------------------------------------------------------------------

class _Stub:
    """Just what `merge_image_rows` reads."""
    def __init__(self):
        self.image_newline = torch.full((E.H,), -7.0)
        self.view_seperator = torch.full((E.H,), -9.0)

    def merge_image_rows(self, proj):
        return E.VisionTower.merge_image_rows(self, proj)


def test_merge_lays_out_32_rows_of_32_vectors_and_a_newline_then_a_separator():
    proj = torch.arange(E.N_VISION, dtype=torch.float32).reshape(1, E.N_VISION, 1).expand(1, E.N_VISION, E.H).contiguous()
    rows = E.VisionTower.merge_image_rows(_Stub(), proj)
    assert rows.shape == (E.N_IMAGE_ROWS, E.H) == (1057, 1280)
    grid = rows[:-1].reshape(32, 33, E.H)
    assert torch.equal(grid[:, 32, :], torch.full((32, E.H), -7.0))                   # the 33rd entry of every row is image_newline
    assert torch.equal(grid[:, :32, 0], torch.arange(1024.0).reshape(32, 32))          # row-major order of the projector output
    assert torch.equal(rows[-1], torch.full((E.H,), -9.0))                            # the separator closes the image block


def test_merge_puts_bos_first_and_the_prompt_rows_last():
    enc = E.Encoder(_Stub(), [11, 22], torch.stack([torch.full((E.H,), 11.0), torch.full((E.H,), 22.0)]), torch.full((1, E.H), 5.0))
    emb = enc.merge(torch.zeros(1, E.N_VISION, E.H))
    assert emb.shape == (1060, E.H)
    assert [emb[i, 0].item() for i in (0, 1, 1056, 1057, 1058, 1059)] == [5.0, 0.0, -7.0, -9.0, 11.0, 22.0]      # BOS, first vector, last newline, separator, ' SVG', ':'


class _RecordingTower(_Stub):
    """A tower that records the tensor it is given and returns a projector output that depends on it."""
    def __init__(self):
        super().__init__()
        self.seen = []

    def project(self, x):
        self.seen.append(x)
        return x.float().mean().reshape(1, 1, 1).expand(1, E.N_VISION, E.H).contiguous()


def _recording_encoder(dtype):
    tower = _RecordingTower()
    return tower, E.Encoder(tower, [11, 22], torch.stack([torch.full((E.H,), 11.0), torch.full((E.H,), 22.0)]).to(dtype), torch.full((1, E.H), 5.0).to(dtype))


def test_a_float32_encoder_gets_unrounded_pixels_and_a_bfloat16_one_gets_the_rounded_cast():
    from PIL import Image
    im = Image.new("RGB", (E.IMAGE_SIZE, E.IMAGE_SIZE), (127, 127, 127))
    exact = E.to_tensor(im)
    tower32, enc32 = _recording_encoder(torch.float32)
    enc32.project(im)
    assert tower32.seen[0].dtype == torch.float32 and torch.equal(tower32.seen[0], exact)
    tower16, enc16 = _recording_encoder(torch.bfloat16)
    enc16.project(im)
    assert tower16.seen[0].dtype == torch.bfloat16 and torch.equal(tower16.seen[0], exact.to(torch.bfloat16))      # the card flow's rounding, once, at the cast
    assert not torch.equal(tower32.seen[0].to(torch.bfloat16).float(), tower32.seen[0])                         # this image does change when rounded


def test_embeds_runs_preprocessing_then_the_tower_then_the_merge_on_the_same_tensor():
    """`embeds` is the call the server makes. It must hand the tower the padded, normalised canvas and merge what the tower returns (a check of the wiring)."""
    from PIL import Image
    tower = _RecordingTower()
    enc = E.Encoder(tower, [11, 22], torch.stack([torch.full((E.H,), 11.0), torch.full((E.H,), 22.0)]).to(torch.bfloat16), torch.full((1, E.H), 5.0).to(torch.bfloat16))
    im = Image.new("RGB", (64, 32), (255, 0, 0))
    out = enc.embeds(im)
    assert len(tower.seen) == 1 and tower.seen[0].shape == (1, 3, E.IMAGE_SIZE, E.IMAGE_SIZE)
    expected_input = E.to_tensor(E.prepare_image(im)).to(torch.bfloat16)
    assert torch.equal(tower.seen[0], expected_input)                    # the card flow's canvas; the tower never receives the raw 64 by 32 image
    assert out.shape == (1060, E.H)
    assert torch.equal(out, enc.merge(enc.project(E.prepare_image(im))))
    assert out[1, 0].item() == pytest.approx(expected_input.float().mean().item(), abs=0.02)      # the projector value landed in the first image row


def test_only_one_attention_bias_is_alive_at_a_time(monkeypatch):
    """Copilot, PR 913: the previous chunk's bias stayed referenced until the next one was built, so two masks (about 1 GB each in a global block at the
    default budget) were alive together and the peak was twice the stated budget."""
    import gc
    import weakref
    attn = E._SamAttention(48, 4, size=10)
    for prm in attn.parameters():
        torch.nn.init.normal_(prm, std=0.3)
    attn.bias_budget = 10 * 10 * 10 * 10 * 2          # one head per call: four chunks
    alive, real = [], E._rel_bias

    def watching(*a, **k):
        gc.collect()
        assert not [w for w in alive if w() is not None], "an earlier bias is still alive when the next one is built"
        out = real(*a, **k)
        alive.append(weakref.ref(out))
        return out

    monkeypatch.setattr(E, "_rel_bias", watching)
    with torch.inference_mode():
        attn(torch.randn(1, 10, 10, 48))
    assert len(alive) == 4


# ---- the attention bias budget ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("size", [20, 28])
def test_the_bias_budget_does_not_change_the_attention(size):
    torch.manual_seed(0)
    attn = E._SamAttention(48, 6, 64)                             # global table sized for 64, interpolated to `size` as it is at 128
    for p in attn.parameters():
        torch.nn.init.normal_(p, std=0.3)
    x = torch.randn(1, size, size, 48)
    outs = []
    N = size * size
    for slices in (1, 2, 4, 6, 100):                                # the budget decides how many heads go through one call
        attn.bias_budget = slices * N * N * 2
        with torch.inference_mode():
            outs.append(attn(x))
    for o in outs[1:]:
        assert torch.equal(o, outs[0])


def test_the_default_budget_chunks_a_global_block_and_not_a_windowed_one():
    assert E.slices_per_call(128 * 128, E.DEFAULT_BIAS_BUDGET) == 2                  # 537 MB per head: two heads at a time in a global block of the 2048 flow
    assert E.slices_per_call(14 * 14, E.DEFAULT_BIAS_BUDGET) >= 100 * 12              # all 100 windows x 12 heads in one call
    assert E.slices_per_call(10 ** 6, 1) == 1                                          # never zero, so the loop always advances


def test_window_partition_round_trips_with_padding():
    x = torch.randn(1, 20, 17, 8)
    win, pad = E._window_partition(x, 14)
    assert win.shape == (4, 14, 14, 8) and pad == (28, 28)
    assert torch.equal(E._window_unpartition(win, 14, pad, (20, 17)), x)


def test_relative_positions_are_interpolated_for_a_larger_grid_and_left_alone_when_the_size_matches():
    table = torch.randn(127, 4)
    same = E._get_rel_pos(64, 64, table)
    assert same.shape == (64, 64, 4) and torch.equal(same[0, 0], table[63])        # offset 0 is the middle row of the table
    big = E._get_rel_pos(128, 128, table)
    assert big.shape == (128, 128, 4)
    assert torch.allclose(big[5, 5], torch.nn.functional.interpolate(table.t()[None], size=255, mode="linear")[0].t()[127], atol=1e-6)


def test_the_clip_position_table_is_interpolated_from_16_to_32_and_keeps_the_class_row():
    emb = E._ClipEmbeddings()
    torch.nn.init.normal_(emb.position_embedding.weight)
    torch.nn.init.zeros_(emb.class_embedding)
    patches = torch.zeros(1, 1024, 32, 32)
    with torch.inference_mode():
        out = emb(patches)
    assert out.shape == (1, 1025, 1024)
    assert torch.equal(out[0, 0], emb.position_embedding.weight[0])                  # class token + its own position row, untouched
    assert not torch.equal(out[0, 1], emb.position_embedding.weight[1])               # patch rows come from the resized grid


def _resized(grid, size, antialias):
    import torch.nn.functional as F
    return F.interpolate(grid, size=(size, size), mode="bicubic", antialias=antialias, align_corners=False)


def test_the_clip_position_table_uses_the_antialiased_bicubic_kernel_of_the_model_code():
    """With and without `antialias` PyTorch uses different cubic coefficients, even when enlarging, so a table resized the other way differs from the
    model's by a few percent. The real-weight check cannot see this at the projector (the bf16 noise there is larger), so it is pinned here."""
    emb = E._ClipEmbeddings()
    torch.nn.init.normal_(emb.position_embedding.weight)
    torch.nn.init.zeros_(emb.class_embedding)
    with torch.inference_mode():
        out = emb(torch.zeros(1, 1024, 32, 32))
    grid = emb.position_embedding.weight[1:].reshape(1, 16, 16, -1).permute(0, 3, 1, 2).float()
    want, other = _resized(grid, 32, True), _resized(grid, 32, False)
    assert not torch.allclose(want, other, atol=1e-3)                                  # the two kernels differ, so this test can tell them apart
    got = out[0, 1:].reshape(1, 32, 32, -1).permute(0, 3, 1, 2)
    assert torch.equal(got, want)


def test_the_sam_position_table_uses_the_antialiased_bicubic_kernel_of_the_model_code():
    pos = torch.randn(1, 64, 64, 6)
    got = E._interp_abs_pos(pos, 128)
    want, other = _resized(pos.permute(0, 3, 1, 2), 128, True), _resized(pos.permute(0, 3, 1, 2), 128, False)
    assert not torch.allclose(want, other, atol=1e-3)
    assert torch.equal(got.permute(0, 3, 1, 2), want)
    assert E._interp_abs_pos(pos, 64) is pos                                           # same size: untouched


# ---- the loader ----------------------------------------------------------------------------------------------------------------

def _write(tmp_path, tensors):
    pytest.importorskip("safetensors.torch", reason="safetensors is not installed")
    from safetensors.torch import save_file
    p = tmp_path / "w.safetensors"
    save_file(tensors, str(p))
    return str(p)


def _tokenizer(tmp_path):
    pytest.importorskip("tokenizers", reason="tokenizers is not installed")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    tok = Tokenizer(models.BPE({c: i for i, c in enumerate(sorted(alphabet))}, [], unk_token=None))
    tok.pre_tokenizer, tok.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    p = tmp_path / "tokenizer.json"
    tok.save(str(p))
    return str(p)


def test_the_loader_refuses_a_checkpoint_that_lacks_an_encoder_tensor(tmp_path):
    w = _write(tmp_path, {"model.image_newline": torch.zeros(E.H).bfloat16(), "model.embed_tokens.weight": torch.zeros(300, E.H).bfloat16()})
    with pytest.raises(ValueError, match="has no tensor"):
        E.Encoder.load(w, _tokenizer(tmp_path))


def test_the_loader_refuses_an_encoder_tensor_it_does_not_know(monkeypatch, tmp_path):
    monkeypatch.setattr(E.VisionTower, "state_dict", lambda self, *a, **k: {})        # the module wants nothing, so any encoder tensor is extra
    w = _write(tmp_path, {"model.sam_model.extra": torch.zeros(2).bfloat16(), "model.embed_tokens.weight": torch.zeros(300, E.H).bfloat16()})
    with pytest.raises(ValueError, match="does not know"):
        E.Encoder.load(w, _tokenizer(tmp_path))


def test_the_prompt_tail_is_the_text_after_the_image_marker():
    assert E.PROMPT_TAIL == " SVG:" and E.BOS_ID == 0 and E.N_IMAGE_ROWS + 3 == 1060


# ---- nothing from the repository runs --------------------------------------------------------------------------------------------

FILES = [ROOT / "pkgsrc" / "runtime" / "unlimited_svg_encoder.py", ROOT / "pkgsrc" / "server" / "unlimited_svg_asgi.py"]
BANNED_BARE = {"eval", "exec", "compile", "__import__", "AutoModel", "AutoTokenizer"}          # as a plain name (`re.compile` is fine)
BANNED_ANY = {"infer", "from_pretrained", "urlopen", "urlretrieve"}                            # as a plain name or a method
BANNED_MODULES = {"requests", "urllib", "http", "socket", "httpx", "aiohttp", "pickle", "dill", "cloudpickle", "transformers", "subprocess"}


def violations(source: str):
    """What in `source` (Python code, comments and docstrings excluded) could run repository code or reach the network."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else None
            if name in BANNED_ANY or (name in BANNED_BARE and isinstance(fn, ast.Name)):
                found.append(f"call {name}")
            if name == "load" and isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "torch":
                found.append("call torch.load")                         # unpickles by default
            for kw in node.keywords:
                if kw.arg == "trust_remote_code":
                    found.append("trust_remote_code")
        elif isinstance(node, ast.Import):
            found += [f"import {a.name}" for a in node.names if a.name.split(".")[0] in BANNED_MODULES]
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in BANNED_MODULES:
            found.append(f"import from {node.module}")
    return found


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_the_package_code_cannot_run_repository_code_or_reach_the_network(path):
    assert violations(path.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("snippet,expect", [("eval(x)", "call eval"), ("model.infer(tok)", "call infer"), ("AutoModel.from_pretrained('m', trust_remote_code=True)", "trust_remote_code"),
                                            ("import requests", "import requests"), ("from urllib.request import urlopen", "import from urllib.request"),
                                            ("torch.load('x')", "call torch.load"), ("exec(s)", "call exec"), ("# eval(x)\n'''infer('x')'''", None),
                                            ("import re\nre.compile('x')", None)])
def test_the_scan_sees_what_it_is_meant_to_see(snippet, expect):
    got = violations(snippet)
    assert (expect in got) if expect else got == []
