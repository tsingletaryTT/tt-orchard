# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The Unlimited-SVG can (config/can.unlimited-svg.toml): the spec, the files it ships, the boot check's request and answer test, and a real staged
bundle through the gate. No chip, no network, nothing is installed and nothing is uploaded.

What this does not show: that the bundle boots. `tt-orchard can boot` opens the chip and needs a lease, so it is a separate step. These tests check
that what the boot check will send is a request the server accepts, and that the answer test passes a real SVG and fails an unfinished one.
"""
import base64
import hashlib
import importlib.util
import json
import re
import shutil
import sys
import tomllib
from pathlib import Path

import pytest

from orchard import can

ROOT = Path(__file__).resolve().parent.parent


def _importable(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


# staging runs the `tt-model` program, and the gate reads the manifest with tt-model's own module `tt_kernel`; both are needed
HAVE_TT_MODEL = shutil.which("tt-model") is not None and _importable("tt_kernel")
needs_tt_model = pytest.mark.skipif(not HAVE_TT_MODEL, reason="tt-model and its tt_kernel module are not both installed")
REV = "b639846504cd82058351bd2db65da17c4a848b6c"
CARD = ROOT / "pkgsrc" / "can" / "unlimited-svg-README.md"

# the Hugging Face CPU run of the five-shape image (bf16, greedy): a complete SVG, the answer the boot check's pattern is written against
HF_SVG = '''<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">
  <g id="background">
    <path fill="#fff" d="M0 128H1024V896H0Z"/>
  </g>
  <g id="rectangle" font-size="20">
    <path d="M80 210H458V459H80Z" fill="#df2e2e" stroke="#000" stroke-width="8"/>
  </g>
  <g id="diagonal-mark">
    <path d="M665 740 977 666 979 675 667 749Z" fill="#000"/>
  </g>
</svg>'''


@pytest.fixture(scope="module")
def spec():
    return can.load_spec(ROOT / "config" / "can.unlimited-svg.toml", base=ROOT)


@pytest.fixture(scope="module")
def server():
    """The server module, loaded from its file (the package would put it in extra_code/)."""
    s = importlib.util.spec_from_file_location("unlimited_svg_asgi_can_test", ROOT / "pkgsrc" / "server" / "unlimited_svg_asgi.py")
    m = importlib.util.module_from_spec(s)
    sys.modules["unlimited_svg_asgi_can_test"] = m
    s.loader.exec_module(m)
    return m


def test_the_spec_loads_and_says_what_the_card_and_server_say(spec, server):
    assert (spec.name, spec.kind, spec.app, spec.mesh, spec.device_count) == ("unlimited-svg-blackhole", "tt-dit-server", "unlimited_svg_asgi:app", "P150", 1)
    assert (spec.repo, spec.revision) == ("baidu/Unlimited-SVG", REV)
    assert server.PINNED_REVISION == spec.revision                  # the server downloads the revision the manifest records
    assert spec.card_profile == "catalog"
    assert spec.model_py.name == "unlimited_svg_model.py"


def test_every_file_the_spec_names_exists_and_the_port_ships_as_it_is_in_the_repository(spec):
    for src, dst in spec.extra_code + spec.bundle_files:
        assert src.is_file(), f"{src} ({dst}) is missing"
    assert {dst for _, dst in spec.extra_code} == {"unlimited_svg_asgi.py", "unlimited_svg_encoder.py", "unlimited_svg_port.py"}
    port = dict((dst, src) for src, dst in spec.extra_code)["unlimited_svg_port.py"]
    assert port == ROOT / "scripts" / "unlimited_svg" / "ttnn_port.py"       # the decode-speed work changes that file; the can ships whatever is there


def test_the_notice_and_license_ship_and_name_the_upstream_model_and_its_licence():
    notice = (ROOT / "pkgsrc/can/unlimited-svg-NOTICE.txt").read_text(encoding="utf-8")        # shipped as NOTICE, with the model's LICENSE
    assert "baidu/Unlimited-SVG" in notice and "Apache" in notice
    assert "/home/" not in notice and "/mnt/" not in notice
    assert (ROOT / "LICENSE").is_file()


def test_the_port_is_found_by_the_name_the_bundle_gives_it(server):
    """The server looks for `unlimited_svg_port` next to itself (the bundle) before the repository path (a checkout)."""
    text = (ROOT / "pkgsrc" / "server" / "unlimited_svg_asgi.py").read_text(encoding="utf-8")
    assert "unlimited_svg_port" in text and "unlimited_svg_encoder" in text


def test_the_pins_are_exact_and_the_port_is_not_one_the_project_keeps_free(spec):
    assert can.requirement_problems("\n".join(spec.requirements) + "\n") == []
    names = {re.split(r"[=<>~!\[; ]", r, maxsplit=1)[0].lower() for r in spec.requirements}
    assert {"ttnn", "torch", "pillow", "safetensors", "tokenizers", "huggingface_hub", "uvicorn", "fastapi"} <= names
    assert not names & {"torchvision", "einops", "easydict", "addict", "transformers"}      # the encoder is plain torch; the repository's code is not installed
    assert spec.port == 20190
    others = [tomllib.loads(p.read_text(encoding="utf-8"))["can"].get("port") for p in sorted((ROOT / "config").glob("can.*.toml"))
              if p.name != "can.unlimited-svg.toml"]       # read as TOML: some other specs name wheels that are not in a checkout
    assert spec.port not in others


def test_the_card_passes_the_catalog_profile_and_names_what_was_not_measured():
    text = CARD.read_text(encoding="utf-8")
    assert can.card_problems(text, "catalog") == []
    low = text.lower()
    assert "not measured" in low or "no speed" in low           # the card does not claim a rate it has not measured
    for word in ("/home/", "/mnt/", "hf_"):
        assert word not in text


# ---- what the boot check sends and expects

def boot_bodies(spec, model="baidu/Unlimited-SVG"):
    """The four chat bodies `can.boot_check` builds from this spec (orchard/can.py): the answer, the rate request (plain and streamed), the stream."""
    ck = spec.check
    extra = {"model": model, **ck.request_extra}
    answer = {"messages": [{"role": "user", "content": ck.prompt}], "max_tokens": ck.max_tokens, **extra}
    rate = {"messages": [{"role": "user", "content": ck.rate_prompt}], "max_tokens": ck.rate_max_tokens, **extra}
    rate_stream = {**rate, "stream": True, "stream_options": {"include_usage": True}}
    stream = {"messages": [{"role": "user", "content": ck.prompt}], "max_tokens": ck.max_tokens, "stream": True, **extra}
    return {"answer": answer, "rate": rate, "rate_stream": rate_stream, "stream": stream}


def test_the_boot_check_sends_the_image_in_every_request(spec):
    for name, body in boot_bodies(spec).items():
        content = body["messages"][0]["content"]
        assert isinstance(content, list) and [p["type"] for p in content] == ["image_url"], name
        assert body["messages"][0]["role"] == "user"


def test_the_servers_validator_accepts_every_boot_check_request_and_reads_the_same_image(spec, server):
    pytest.importorskip("PIL", reason="PIL is not installed, and the server opens the image with it")
    limits = server.settings({})
    urls = set()
    for name, body in boot_bodies(spec).items():
        r = server.parse_request(json.dumps(body).encode(), limits)
        assert r["notes"] == [], name                    # nothing in the check's request is ignored
        assert r["max_tokens"] == body["max_tokens"] and r["stream"] == body.get("stream", False)
        urls.add(r["image_url"])
    assert len(urls) == 1
    raw, mime = server.decode_data_url(urls.pop(), limits["max_image_bytes"])
    assert mime == "PNG"                              # the format the data URL names (checked against the image by open_checked_image)
    assert hashlib.sha256(raw).hexdigest().startswith("aeffe1dc")        # the five-shape image from the bring-up (800 by 600)
    im = server.open_checked_image(raw, limits, expect_format="PNG")
    assert im.size == (800, 600) and im.format == "PNG"


def test_the_check_request_fits_under_the_servers_body_limit(spec, server):
    for body in boot_bodies(spec).values():
        assert len(json.dumps(body).encode()) < server.max_body_bytes(server.settings({}))


def test_the_check_asks_for_enough_tokens_for_the_reference_svg_and_waits_for_the_ready_line(spec):
    ck = spec.check
    assert ck.max_tokens >= 640 and ck.rate_max_tokens == 96 and ck.stream is True
    assert '"mesh": "1x1"' in ck.ready_contains and '"event": "ready"' in ck.ready_contains
    assert 0 < ck.min_decode_tok_s <= 1.0           # a liveness floor; the measured rates are on the card


def test_the_answer_pattern_passes_a_whole_svg_and_fails_text_that_is_not_one(spec):
    pat = re.compile(spec.check.expect)
    assert pat.search(HF_SVG) and pat.search("\n" + HF_SVG + "\n")
    for shape in ("path d='M0 0'", "rect width='1' height='1'", "circle r='1'", "ellipse rx='1' ry='1'", "line x2='1'", "polygon points='0,0 1,1 0,1'", "polyline points='0,0 1,1'", "text x='1'"):
        assert pat.search(f"<svg viewBox='0 0 1 1'><g>\n<{shape}/></g></svg>"), shape
    cut = HF_SVG[: HF_SVG.index('<g id="rectangle"')]                     # a server stuck at the token cap: no closing tag
    empty = ('<svg viewBox="0 0 1024 1024"></svg>', '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1 1">\n</svg>',
             '<svg viewBox="0 0 1 1"><g id="a"></g></svg>', '<svg viewBox="0 0 1 1"><defs></defs><g/></svg>')
    for bad in (cut, HF_SVG[:-7], "Paris", "", "<svg>" + "</svg>", "I cannot draw this.\n" + HF_SVG, HF_SVG + "\nand then more text", *empty):
        assert not pat.search(bad), bad[:60]


def test_the_checks_embedded_image_is_a_real_png_of_the_expected_size(spec):
    url = spec.check.request_extra["messages"][0]["content"][0]["image_url"]["url"]
    head, b64 = url.split(",", 1)
    assert head == "data:image/png;base64"
    raw = base64.b64decode(b64, validate=True)
    assert raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) < 20_000
    assert int.from_bytes(raw[16:20], "big") == 800 and int.from_bytes(raw[20:24], "big") == 600


# ---- a real staged bundle

@pytest.fixture(scope="module")
def staged(spec, tmp_path_factory):
    out = tmp_path_factory.mktemp("can") / "unlimited-svg-blackhole"
    return can.stage(spec, out), out


@needs_tt_model
def test_a_staged_bundle_passes_the_gate_and_holds_the_server_and_the_encoder(spec, staged):
    rec, pkg = staged
    assert can.gate(pkg, spec) == []
    names = {p.relative_to(pkg).as_posix() for p in pkg.rglob("*") if p.is_file()}
    assert {"run.sh", "install.sh", "requirements.txt", "README.md", "SHA256SUMS", "tt_kernel_manifest.json", "unlimited_svg_model.py", "LICENSE", "NOTICE",
            "extra_code/unlimited_svg_asgi.py", "extra_code/unlimited_svg_encoder.py", "extra_code/unlimited_svg_port.py"} <= names
    assert rec["kind"] == "tt-dit-server" and rec["weights"]["revision"] == REV
    run = (pkg / "run.sh").read_text()
    assert "0.0.0.0" not in run and "${PORT:-20190}" in run


@needs_tt_model
def test_the_staged_bundle_has_no_weights_no_machine_paths_and_no_credentials(staged):
    _, pkg = staged
    big = [p for p in pkg.rglob("*") if p.is_file() and p.stat().st_size > 2_000_000]
    assert big == []
    # only the files this change ships (tt-model's own run.sh names /mnt in a comment; the gate's scrub covers the rest)
    ours = [*pkg.glob("extra_code/*.py"), pkg / "unlimited_svg_model.py", pkg / "README.md", pkg / "NOTICE"]
    text = "\n".join(p.read_text(errors="replace") for p in ours)
    assert "/home/" not in text and "/mnt/" not in text and "hf_" + "A" not in text


@needs_tt_model
def test_the_gate_fails_when_a_shipped_file_changes_after_staging(spec, staged, tmp_path):
    _, pkg = staged
    copy = tmp_path / "copy"
    shutil.copytree(pkg, copy)
    target = copy / "extra_code" / "unlimited_svg_asgi.py"
    target.write_text(target.read_text() + "\n# edited after staging\n")
    problems = can.gate(copy, spec)
    assert any("SHA256SUMS" in p or "sha256" in p.lower() or "checksum" in p.lower() for p in problems), problems
