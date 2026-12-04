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
        attn.bias_budget = slices * N * N * x.element_size()        # x is float32 here, so a slice of bias is 4 bytes an element
        with torch.inference_mode():
            outs.append(attn(x))
    for o in outs[1:]:
        assert torch.equal(o, outs[0])


def test_the_default_budget_chunks_a_global_block_and_not_a_windowed_one():
    assert E.slices_per_call(128 * 128, E.DEFAULT_BIAS_BUDGET) == 2                  # 537 MB per head: two heads at a time in a global block of the 2048 flow
    assert E.slices_per_call(14 * 14, E.DEFAULT_BIAS_BUDGET) >= 100 * 12              # all 100 windows x 12 heads in one call
    assert E.slices_per_call(10 ** 6, 1) == 1                                          # never zero, so the loop always advances


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_every_bias_the_attention_builds_fits_the_budget_in_the_dtype_it_runs_in(dtype):
    """Review of PR 913, memory round. The budget counted two bytes an element, so a float32 encoder built a bias twice the size the budget allowed
    (two 1.07 GB heads, 2.15 GB, against 1.5 GB at the 2048 flow; measured: peak tensor memory 2,368 MB against 1,184 MB for bfloat16). This watches the
    bias tensors the attention really builds, at a small size, so the wiring is checked and not only `slices_per_call`."""
    attn = E._SamAttention(48, 6, 16).to(dtype)
    for p in attn.parameters():
        torch.nn.init.normal_(p, std=0.3)
    size = 16
    N = size * size
    budget = 2 * N * N * dtype.itemsize + 7                          # room for exactly two slices in this dtype
    attn.bias_budget = budget
    built = []
    real = E._rel_bias

    def spy(*a, **k):
        out = real(*a, **k)
        built.append(out.numel() * out.element_size())
        return out
    E._rel_bias = spy
    try:
        with torch.inference_mode():
            attn(torch.randn(1, size, size, 48).to(dtype))
    finally:
        E._rel_bias = real
    assert built and max(built) <= budget, (dtype, built, budget)
    assert len(built) == 3                                           # 6 heads, two at a time: the budget really chunks


def test_slices_per_call_counts_the_element_size():
    n = 128 * 128
    assert E.slices_per_call(n, E.DEFAULT_BIAS_BUDGET, 2) == 2        # bfloat16: 537 MB a head
    assert E.slices_per_call(n, E.DEFAULT_BIAS_BUDGET, 4) == 1        # float32: 1.07 GB a head, so one at a time (never zero)
    assert E.slices_per_call(n, E.DEFAULT_BIAS_BUDGET) == 2           # the default is the server's bfloat16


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


# ---- host memory of the image path (review of PR 913, memory round) --------------------------------------------------------------

# A child process opens the largest image the server accepts by default, runs the image path the server runs (the decode that `open_checked_image` does, then
# `prepare_image`, then `to_tensor` and the caller's cast), and reports how far the resident peak rose above the process before it started. One image per
# process, because the peak of a process cannot be split between two images. The image is RGBA, the mode with the most copies. The source file is written
# by an earlier child so that this process, and the one measuring, hold no leftovers from building it.
_CHILD = r"""
import io, json, sys
sys.path.insert(0, sys.argv[1])
mode, path, side = sys.argv[2], sys.argv[3], int(sys.argv[4])
from PIL import Image
if mode == "make":
    Image.new("RGBA", (side, side), (10, 120, 200, 128)).save(path, "PNG")
    sys.exit(0)
import torch
import unlimited_svg_encoder as E

def kb(key):
    for line in open("/proc/self/status"):
        if line.startswith(key + ":"):
            return int(line.split()[1])

raw = open(path, "rb").read()
import os
try:
    open(os.environ.get("UNLIMITED_SVG_TEST_CLEAR_REFS", "/proc/self/clear_refs"), "w").write("5")      # peak resident size := current size
except OSError as exc:                                              # no /proc (not Linux), a read-only /proc, or a container that forbids it
    print("the resident peak cannot be reset:", exc, file=sys.stderr)
    sys.exit(77)
base = kb("VmRSS")
Image.MAX_IMAGE_PIXELS = None
im = Image.open(io.BytesIO(raw))
im.load()                                                           # decoded, as `open_checked_image` leaves it
px = E.to_tensor(E.prepare_image(im)).to(torch.bfloat16)
im.close()
print(json.dumps({"base_kb": base, "peak_kb": kb("VmHWM"), "rss_end_kb": kb("VmRSS"), "dtype": str(px.dtype)}))
"""


_NO_PEAK_RESET = 77                    # the exit code the child uses for "this system does not let a process reset its resident peak"


def _asgi():
    spec = importlib.util.spec_from_file_location("unlimited_svg_asgi_memory_test", ROOT / "pkgsrc" / "server" / "unlimited_svg_asgi.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["unlimited_svg_asgi_memory_test"] = m
    spec.loader.exec_module(m)
    return m


def _measure_image_path(tmp_path, side):
    import subprocess
    png = tmp_path / "big.png"
    run = lambda *a: subprocess.run([sys.executable, "-I", "-c", _CHILD, str(ROOT / "pkgsrc" / "runtime"), *a], capture_output=True, text=True, timeout=300)  # noqa: E731
    made = run("make", str(png), str(side))
    assert made.returncode == 0, made.stderr[-500:]
    got = run("measure", str(png), str(side))
    if got.returncode == _NO_PEAK_RESET:
        pytest.skip(f"resident-peak reset not available here (/proc/self/clear_refs cannot be written: {got.stderr.strip()[-120:]})")
    assert got.returncode == 0, got.stderr[-500:]
    return __import__("json").loads(got.stdout.strip().splitlines()[-1])


def test_the_largest_allowed_image_keeps_the_image_path_inside_its_budget(tmp_path):
    """A real measurement: the growth in resident peak for the largest default image, and the same figure scaled to the largest image the settings can
    allow (UNLIMITED_SVG_MAX_PIXELS up to its ceiling), must each stay under `IMAGE_STAGE_BUDGET`. The scaling is linear in pixels and so errs high,
    since the pixel tensor and the model's own buffers do not grow with the upload. Measured on the dev box (RGBA, torch 2.7, Pillow 10.4): 6,324 x 6,324 grew the
    peak by 371 MiB with the copies removed (651 MiB before), and 10,000 x 10,000 by 861 MiB (1,624 MiB before)."""
    srv = _asgi()
    default_pixels, ceiling_pixels = srv.settings({})["max_pixels"], srv.CEIL["max_pixels"]
    side = int(default_pixels ** 0.5)
    assert side * side <= default_pixels and side <= srv.settings({})["max_side"]
    r = _measure_image_path(tmp_path, side)
    assert r["dtype"] == "torch.bfloat16"
    grew = (r["peak_kb"] - r["base_kb"]) * 1024
    per_pixel = grew / (side * side)
    assert grew <= E.IMAGE_STAGE_BUDGET, f"the default largest image grew the peak by {grew / 1e9:.2f} GB, budget {E.IMAGE_STAGE_BUDGET / 1e9:.2f} GB"
    at_ceiling = per_pixel * ceiling_pixels
    assert at_ceiling <= E.IMAGE_STAGE_BUDGET, (f"{per_pixel:.1f} bytes a pixel puts the largest image the settings allow ({ceiling_pixels} pixels) at "
                                                f"{at_ceiling / 1e9:.2f} GB, budget {E.IMAGE_STAGE_BUDGET / 1e9:.2f} GB")


def test_the_prepared_image_is_the_same_whether_or_not_the_copies_are_skipped():
    """`prepare_image` no longer copies an image that has no EXIF turn and is already RGB or RGBA. The result must equal what the copying calls gave."""
    from PIL import ImageOps
    import random
    rnd = random.Random(0)

    def old(image):
        im = ImageOps.exif_transpose(image)
        if im.mode not in ("RGBA", "LA", "PA") and "transparency" not in im.info:
            im = im.convert("RGB")
        else:
            rgba = im.convert("RGBA")
            im = Image.new("RGB", rgba.size, (255, 255, 255))
            im.paste(rgba, mask=rgba.getchannel("A"))
        return ImageOps.pad(im, (2048, 2048), method=Image.Resampling.BICUBIC, color=E.GREY)

    def noise(mode, n):
        return Image.frombytes(mode, (60, 40), bytes(rnd.randrange(256) for _ in range(60 * 40 * n)))
    cases = {"RGB": noise("RGB", 3), "RGBA": noise("RGBA", 4), "L": noise("L", 1), "LA": noise("LA", 2)}
    p = noise("L", 1).convert("P")
    p.info["transparency"] = 3
    cases["P with transparency"] = p
    for turn in (3, 6, 8):
        im = noise("RGBA", 4)
        exif = im.getexif()
        exif[0x0112] = turn
        buf = io.BytesIO()
        im.save(buf, "PNG", exif=exif)
        cases[f"RGBA turned {turn}"] = Image.open(io.BytesIO(buf.getvalue()))
    for name, im in cases.items():
        assert E.prepare_image(im).tobytes() == old(im).tobytes(), name


def test_prepare_image_does_not_change_the_image_it_is_given():
    """The copies are skipped because the callers only read. Pin that: the pixels and the mode of the input are the same afterwards."""
    for mode, colour in (("RGB", (1, 2, 3)), ("RGBA", (1, 2, 3, 4))):
        im = Image.new(mode, (30, 20), colour)
        before = (im.mode, im.size, im.tobytes())
        E.prepare_image(im)
        assert (im.mode, im.size, im.tobytes()) == before


# ---- extreme aspect ratios (review of PR 913, round 6) ---------------------------------------------------------------------------

@pytest.mark.parametrize("size", [(5000, 1), (1, 5000), (12000, 2), (2, 12000), (4097, 1), (1, 4097)])
def test_a_one_pixel_wide_or_high_image_is_prepared_and_not_refused(size):
    """`ImageOps.pad` rounds the short edge of the scaled image to a whole number of pixels, and for a ratio above 4,096 to 1 that is zero, which makes the
    resize raise ValueError (the server turned that into a 500). The size checks of the server let such an image through (5,000 by 1 is 5,000 pixels). The short
    edge is now at least one pixel and the line sits in the middle of the grey canvas."""
    w, h = size
    out = E.prepare_image(Image.new("RGB", size, (255, 0, 0)))
    assert out.size == (2048, 2048) and out.mode == "RGB"
    assert out.getpixel((1024, 1024)) == (255, 0, 0)                  # the line, in the middle (the pad rounds the offset 1023.5 to 1024)
    assert out.getpixel((1024, 1000)) == (127, 127, 127) if w > h else out.getpixel((1000, 1024)) == (127, 127, 127)    # grey on both sides of it


def test_the_edge_just_inside_the_zero_case_still_takes_pillows_own_path():
    """4,095 by 1 scales to a short edge of 0.5001 pixels, which rounds to 1: no clamp is needed and the result must equal `ImageOps.pad`'s."""
    from PIL import ImageOps
    im = Image.frombytes("RGB", (4095, 1), (bytes(range(256)) * 49)[:4095 * 3])
    want = ImageOps.pad(im, (2048, 2048), method=Image.Resampling.BICUBIC, color=E.GREY)
    assert E.prepare_image(im).tobytes() == want.tobytes()


def test_a_one_pixel_high_image_with_alpha_is_prepared():
    im = Image.new("RGBA", (5000, 1), (0, 0, 255, 255))
    assert E.prepare_image(im).getpixel((1024, 1024)) == (0, 0, 255)
