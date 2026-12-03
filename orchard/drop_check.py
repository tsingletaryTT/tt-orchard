# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The release-day check: which route a new Qwen release takes, from its config alone.

    tt-orchard drop-check Qwen/Qwen4-27B [--revision SHA] [--capabilities FILE] [--from-dir DIR] [--json] [--out FILE]

It reads only small files of the release (config.json, generation_config.json, tokenizer files, the chat template and the
weight index), never a weight file, and never sends a Hugging Face token. It refuses any organisation outside ALLOWED_ORGS
before it makes a request: on 2026-11-09 several look-alike "Qwen4-27B" repositories appeared under other names, one holding a
zip file that looked like malware bait.

Verdicts and routes:
  covered / covered-with-notes  route "qwen4-package": the Qwen4 package's capabilities file (orchard-capabilities.json) covers
                                every value the release's config sets; or route "qwen3.8-bundle": the release has Qwen3.8-27B's
                                architecture and widths, so the Qwen3.8 bundle serves it as a weights swap.
  not-covered                   route "full-port": something the package cannot serve (experts, an n-gram embedding, a missing or
                                malformed key, a width that does not split over 2 and 4 chips, a value outside a capability rule,
                                or no capabilities file yet). Each reason is named.
  needs-operator                the release needs a reference interpreter whose transformers has its architecture class
                                (scripts/reference_venv.py builds one); the operator sets reference_python and runs it again.
  refused                       the repository id or revision is not acceptable, or a request was redirected outside
                                huggingface.co and the hf.co content hosts, or to a Hub path outside the allowed
                                organisations (redirect_problem); nothing from that response was read.

The capabilities file (schema 1), shipped with the Qwen4 package:
  {"schema": 1, "bundle": "<org>/<name>", "model_types": [...], "architectures": [...],
   "keys": {"<config key>": {"equals": v} | {"one_of": [...]} | {"multiple_of": n} | {"min": n, "max": n}, ...},
   "features": {"indexer": "off" | "exact-up-to-2051" | "full", "mtp": "ignored", "vision": "off"}}
EXAMPLE_CAPABILITIES is the file for the package as planned; stage 0's triage reads the same file (plan track C1).

The Qwen4 rules follow transformers 5.19.0 `qwen4_exp` (hyper-connections, QSA indexer, gated delta net) and the dense layer rule
of orchard/skills/reference-gate-templates/qwen4_dense.py. No Qwen4-27B config was public when this was written.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from orchard import bundle_capabilities, safeio
from orchard.safeio import is_finite_number

ALLOWED_ORGS = ("Qwen",)
QWEN4_BUNDLE = "mando2222/qwen4-27b-dense-v6-thin"
QWEN38_BUNDLE = "mando2222/qwen3.8-27b-dflash2-vision-p300x2-q4kv-v6-thin"
HUB = "https://huggingface.co"
HUB_HOST = "huggingface.co"
# The Hub redirects a large file (tokenizer.json of a Qwen repository, for one) to a content-delivery host under hf.co, such as
# cdn-lfs.hf.co or cas-bridge.xethub.hf.co. A request may end there, or on the Hub host under an allowed organisation, and nowhere else.
CONTENT_DOMAIN = "hf.co"
# A Hub path that names a repository: /<org>/<name>/..., /api/models/<org>/<name>..., /api/resolve-cache/models/<org>/<name>/...
HUB_REPO_PATH = re.compile(r"/(?:api/models/|api/resolve-cache/models/)?([^/]+)/([^/?#]+)(?:/.*)?")
USER_AGENT = "tt-orchard-drop-check"
TIMEOUT_S = 30

EXIT_COVERED, EXIT_REFUSED, EXIT_NOT_COVERED, EXIT_NEEDS_OPERATOR, EXIT_NOT_FOUND, EXIT_UNREACHABLE = 0, 2, 3, 4, 5, 6
EXIT_FOR = {"covered": EXIT_COVERED, "covered-with-notes": EXIT_COVERED, "refused": EXIT_REFUSED,
            "not-covered": EXIT_NOT_COVERED, "needs-operator": EXIT_NEEDS_OPERATOR, "not-found": EXIT_NOT_FOUND,
            "unreachable": EXIT_UNREACHABLE}

# The files read, with the most bytes each may have. Only config.json is required.
METADATA_FILES = {"config.json": 1 << 20, "generation_config.json": 1 << 20, "tokenizer_config.json": 8 << 20,
                  "chat_template.jinja": 1 << 20, "tokenizer.json": 64 << 20, "model.safetensors.index.json": 16 << 20}
MAX_METADATA_BYTES = max(METADATA_FILES.values())
MAX_INFO_BYTES = 8 << 20          # the Hub's API record of a repository

REPO_RE = re.compile(r"([A-Za-z0-9][A-Za-z0-9_-]{0,38})/([A-Za-z0-9][A-Za-z0-9._-]{0,95})")
REV_RE = re.compile(r"[0-9a-f]{40}")
FILE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")

QWEN35_TYPES = ("qwen3_5", "qwen3_5_text")
QWEN4_EXP_TYPES = ("qwen4_exp", "qwen4_exp_text")
QWEN4_DENSE_TYPES = ("qwen4", "qwen4_text")        # transformers PR 51678 (merged 2026-12-03): in main (5.26.0.dev0), in no release yet
QWEN4_MOE_TYPES = ("qwen4_moe", "qwen4_moe_text")  # the same PR: a mixture-of-experts block in every layer, no intermediate_size key
QWEN4_NEW_TYPES = QWEN4_DENSE_TYPES + QWEN4_MOE_TYPES   # types the reference interpreter (transformers 5.19.0) does not have
QWEN4_TYPES = QWEN4_EXP_TYPES + QWEN4_NEW_TYPES

# Qwen3.8-27B's widths (tests/fixtures/model-configs/qwen3.8-27b.json). A qwen3_5 release with all of them is a weights swap.
QWEN38_SHAPE = {"hidden_size": 5120, "num_hidden_layers": 64, "num_attention_heads": 24, "num_key_value_heads": 4,
                "head_dim": 256, "vocab_size": 248320, "intermediate_size": 17408, "linear_num_key_heads": 16,
                "linear_num_value_heads": 48, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4}
QWEN38_TOKENIZER_SHA256 = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"

COUNT_KEYS = ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size",
              "vocab_size", "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim",
              "linear_conv_kernel_dim", "hc_count", "hc_lowrank")
REQUIRED_QWEN4_KEYS = COUNT_KEYS + ("rms_norm_eps", "hidden_act", "layer_types", "output_gate_type", "rope_parameters",
                                    "tie_word_embeddings")
INDEXER_KEYS = ("indexer_n_heads", "indexer_kv_heads", "indexer_head_dim", "indexer_budget", "indexer_compress_ratio")
LAYER_KINDS = ("linear_attention", "full_attention", "indexed_attention")
MAX_COUNT = 10 ** 7
CHIP_COUNTS = (2, 4)
TILE = 32

EXAMPLE_CAPABILITIES = {
    "schema": 1,
    "bundle": QWEN4_BUNDLE,
    "model_types": list(QWEN4_EXP_TYPES),
    "architectures": ["Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM"],
    "keys": {"hidden_size": {"equals": 5120}, "num_attention_heads": {"equals": 24}, "head_dim": {"equals": 256},
             "num_key_value_heads": {"one_of": [2, 4]}, "intermediate_size": {"multiple_of": 128},
             "linear_num_key_heads": {"equals": 16}, "linear_num_value_heads": {"equals": 48},
             "linear_key_head_dim": {"equals": 128}, "linear_value_head_dim": {"equals": 128},
             "linear_conv_kernel_dim": {"equals": 4}, "vocab_size": {"equals": 248320}, "hc_count": {"equals": 4},
             "hc_lowrank": {"one_of": [320, 640]}, "output_gate_type": {"one_of": ["silu", "sigmoid"]},
             "hidden_act": {"equals": "silu"}},
    "features": {"indexer": "exact-up-to-2051", "mtp": "ignored", "vision": "off"},
}
INDEXER_FEATURES = ("off", "exact-up-to-2051", "full")
NO_CAPABILITIES = ("the Qwen4 package declares no capabilities (no orchard-capabilities.json), so the drop-in route is not "
                   "ready")
UNUSABLE_FILE = "the bundle's orchard-capabilities.json cannot be used"   # the start of config_reasons' reason for a broken file


class Unreadable(RuntimeError):
    """A file of the release exists but cannot be read safely (a link, a special file, a read error)."""


class HubUnreachable(RuntimeError):
    """The Hub did not answer: a connection error, a timeout, a cut-off body or an HTTP status other than 401, 403 and 404.
    Deliberately not an Unreadable: fetch_metadata turns an unreadable file into a reason, and an outage must not become reasons
    that send a release down the full-port route."""


class TooLarge(Unreadable):
    """A file is larger than its budget."""


class RedirectRefused(Unreadable):
    """A request ended, after the Hub's redirects, on a URL outside the Hub and its content hosts, or on a Hub path outside the allowed
    organisations (issue 667). Nothing from that response is used. fetch_metadata does not turn it into a reason: the check stops and
    the release is refused, since its files may belong to another repository."""


_BAD = object()     # _parse_json's result when the bytes are missing or not JSON (a JSON null is a value)


# ---- identifiers ----------------------------------------------------------------------------------------------------

def repo_problem(repo) -> str | None:
    """None when `repo` is a plain org/name in an allowed organisation; else why it is refused."""
    if not isinstance(repo, str):
        return f"the repository id must be a string, got {type(repo).__name__}"
    m = REPO_RE.fullmatch(repo)
    if not m or ".." in repo:
        return "the repository id must be org/name with letters, digits, '.', '_' and '-' only"
    if m.group(1) not in ALLOWED_ORGS:
        return f"organisation {m.group(1)!r} is not allowed (allowed: {', '.join(ALLOWED_ORGS)})"
    return None


def redirect_problem(asked: str, final) -> str | None:
    """None when a request for `asked` that ended on `final` (urllib's geturl(), after any redirects) may be read; else why not.

    No redirect (`final` equal to `asked`) is accepted: the URL was built from a checked repository id. After a redirect the final URL
    must be https on the default port with no user name, and its host must be huggingface.co or hf.co or a host under hf.co. On
    huggingface.co the path must name a repository (org/name, as repo_problem accepts it) in an allowed organisation."""
    if final == asked:
        return None
    if not isinstance(final, str):
        return "the response did not say which URL it came from"
    try:
        u = urllib.parse.urlsplit(final)
        host, port = (u.hostname or "").lower(), u.port
    except ValueError:
        return "the response came from a URL that cannot be parsed"
    where = f"{host or '?'}{u.path}"
    if u.scheme != "https" or port not in (None, 443) or u.username is not None or u.password is not None:
        return f"the request was redirected to {u.scheme}://{where}, which is not a plain https URL"
    if host == CONTENT_DOMAIN or host.endswith("." + CONTENT_DOMAIN):
        return None
    if host != HUB_HOST:
        return f"the request was redirected to {host or '?'}, outside the Hub and its content hosts"
    m = HUB_REPO_PATH.fullmatch(u.path)
    if not m or repo_problem(f"{m.group(1)}/{m.group(2)}"):
        return f"the request was redirected to {where}, which is not under an allowed organisation ({', '.join(ALLOWED_ORGS)})"
    return None


def revision_problem(rev) -> str | None:
    if not isinstance(rev, str) or not REV_RE.fullmatch(rev):
        return "the revision must be a 40-character commit hash"
    return None


def _file_problem(name) -> str | None:
    if not isinstance(name, str) or not FILE_RE.fullmatch(name) or ".." in name:
        return "a file name must be a plain name in the repository root"
    return None


# ---- value checks ---------------------------------------------------------------------------------------------------

def _count(tc: dict, key: str, reasons: list) -> int | None:
    v = tc.get(key)
    if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= MAX_COUNT:
        reasons.append(f"{key} is {_show(v)}; it must be a whole number from 1 to {MAX_COUNT}")
        return None
    return v


def _show(v) -> str:
    text = json.dumps(v, default=repr) if not isinstance(v, float) or is_finite_number(v) else repr(v)
    return text if len(text) <= 60 else text[:57] + "..."


def _number(v) -> bool:
    return is_finite_number(v)


def _parse_json(raw, name: str, reasons: list):
    """The JSON value of a release file, parsed strictly (no NaN or Infinity, no repeated key, no lone surrogate, bounded nesting:
    safeio.parse_json_bytes), or _BAD with the reason appended."""
    if not isinstance(raw, (bytes, bytearray)):
        reasons.append(f"{name} is missing")
        return _BAD
    try:
        return safeio.parse_json_bytes(bytes(raw), max_bytes=MAX_METADATA_BYTES)
    except safeio.SafeReadError as exc:
        reasons.append(f"{name} is not valid JSON ({type(exc).__name__}: {exc})")   # safeio's messages hold none of the input
        return _BAD


def _moe_layers(tc: dict, n_layers: int | None, reasons: list, moe_type: bool = False) -> list[int]:
    """Layers with a routed-expert block, by the dense rule of qwen4_dense.py (Intel's vLLM patch). A `qwen4_moe` type has the block
    in every layer whatever `decoder_sparse_step` or `mlp_only_layers` say (its classes do not read them), and its config class defaults
    num_experts to 512, so a config.json without the key still counts as mixture-of-experts."""
    experts = tc.get("num_experts", 1 if moe_type else 0)
    if moe_type and (isinstance(experts, bool) or not isinstance(experts, int) or experts <= 0):
        # qwen4_moe's config raises for num_experts <= 0, so 0, null and false are errors here and not "no experts" (PR 905 review)
        reasons.append(f"num_experts is {_show(experts)}; a {tc.get('model_type', 'qwen4_moe')} config needs a positive whole number")
        return []
    if experts in (None, 0):
        return []
    if isinstance(experts, bool) or not isinstance(experts, int) or experts < 0:
        reasons.append(f"num_experts is {_show(experts)}; it must be a whole number")
        return []
    if moe_type:
        return list(range(n_layers or 0))     # no decoder_sparse_step or mlp_only_layers in qwen4_moe: a sparse block in every layer (PR 905 review)
    step = tc.get("decoder_sparse_step", 1)
    dense = tc.get("mlp_only_layers", []) or []
    if isinstance(step, bool) or not isinstance(step, int) or step < 1 or not isinstance(dense, list):
        reasons.append("decoder_sparse_step or mlp_only_layers is malformed")
        return []
    return [i for i in range(n_layers or 0) if i not in dense and (i + 1) % step == 0]


def _split_problems(tc: dict, counts: dict) -> list[str]:
    out = []
    for n in CHIP_COUNTS:
        for key in ("num_attention_heads", "linear_num_key_heads", "linear_num_value_heads"):
            v = counts.get(key)
            if v and v % n:
                out.append(f"{key} {v} does not divide over {n} chips")
        kv = counts.get("num_key_value_heads")
        if kv and kv % n and n % kv:
            out.append(f"num_key_value_heads {kv} neither divides over {n} chips nor replicates across them")
        for key in ("hidden_size", "intermediate_size"):
            v = counts.get(key)
            if v and v % (n * TILE):
                out.append(f"{key} {v} does not give whole {TILE}-wide tiles on {n} chips")
    return sorted(set(out))


# ---- the classifier -------------------------------------------------------------------------------------------------

def _command(route: str | None, repo: str, qwen4_bundle: str, qwen38_bundle: str) -> list[str]:
    if route == "qwen4-package":
        return ["tt-orchard", "bringup", repo, "--base", qwen4_bundle]
    if route == "qwen3.8-bundle":
        return ["tt-orchard", "bringup", repo, "--base", qwen38_bundle]
    if route == "full-port":
        return ["tt-orchard", "bringup", repo, "--base", qwen38_bundle, "--full-port"]
    return []


def _tokenizer_notes(files: dict) -> list[str]:
    notes = []
    tok = files.get("tokenizer.json")
    if isinstance(tok, (bytes, bytearray)):
        sha = hashlib.sha256(tok).hexdigest()
        notes.append("tokenizer matches Qwen3.8" if sha == QWEN38_TOKENIZER_SHA256 else
                     f"tokenizer differs from Qwen3.8 (sha256 {sha[:16]})")
    template = files.get("chat_template.jinja")
    if not isinstance(template, (bytes, bytearray)):
        tcfg = _parse_json(files.get("tokenizer_config.json"), "tokenizer_config.json", [])
        template = tcfg.get("chat_template") if isinstance(tcfg, dict) else None
        template = template.encode() if isinstance(template, str) else None
    if template is not None:
        notes.append("chat template has enable_thinking" if b"enable_thinking" in template else
                     "chat template has no enable_thinking toggle; thinking on/off is prompted differently from Qwen3.8")
    return notes


def classify(repo, revision, files: dict, *, capabilities=None, dev_config=None, class_probe=None,
             qwen4_bundle: str = QWEN4_BUNDLE, qwen38_bundle: str = QWEN38_BUNDLE) -> dict:
    """The verdict for `repo` at `revision` from its metadata `files` ({name: bytes}). Pure: no I/O apart from `class_probe`,
    a callable (list of class names) -> {name: bool} that asks the reference interpreter, or None when no interpreter is named.
    `capabilities` is the Qwen4 package's parsed orchard-capabilities.json (None: the package has none) and `dev_config` the
    config.json of the package's own weights (None: not found). The config side of the capability check is stage 0's own code,
    orchard.bundle_capabilities.config_reasons, so the two cannot disagree about a config; tensor rules need the weight headers
    and are applied only at stage 0.
    """
    out = {"repo": repo if isinstance(repo, str) else None, "revision": revision if isinstance(revision, str) else None,
           "verdict": None, "route": None, "reasons": [], "notes": [], "facts": {}, "command": []}
    problem = repo_problem(repo) or revision_problem(revision)
    if problem:
        out.update(verdict="refused", reasons=[problem])
        return out
    reasons, operator, notes = [], [], []
    cfg = _parse_json(files.get("config.json"), "config.json", reasons)
    if cfg is _BAD:
        cfg = None
    elif not isinstance(cfg, dict):
        reasons.append(f"config.json is a JSON {type(cfg).__name__}; an object is needed")
        cfg = None
    route = "full-port"
    if cfg is not None:
        tc = cfg.get("text_config", cfg)
        if not isinstance(tc, dict):
            reasons.append("config.json text_config is not an object")
            tc = {}
        mtype = cfg.get("model_type") if isinstance(cfg.get("model_type"), str) else tc.get("model_type")
        arch = cfg.get("architectures")
        arch = [a for a in arch if isinstance(a, str)] if isinstance(arch, list) else []
        out["facts"] = {"model_type": mtype, "architectures": arch,
                        **{k: tc.get(k) for k in COUNT_KEYS if _number(tc.get(k))}}
        if mtype in QWEN35_TYPES:
            diff = [f"{k} is {_show(tc.get(k))}; Qwen3.8-27B has {v}" for k, v in QWEN38_SHAPE.items() if tc.get(k) != v]
            if diff:
                reasons += diff
            else:
                route = "qwen3.8-bundle"
        elif mtype in QWEN4_TYPES:
            route = "qwen4-package"
            counts = {k: _count(tc, k, reasons) for k in COUNT_KEYS if k in tc}
            # A qwen4_moe config has moe_intermediate_size and shared_expert_intermediate_size and no intermediate_size.
            required = tuple(k for k in REQUIRED_QWEN4_KEYS if not (mtype in QWEN4_MOE_TYPES and k == "intermediate_size"))
            reasons += [f"{k} is missing from the config" for k in required if k not in tc]
            rope = tc.get("rope_parameters")
            theta = rope.get("rope_theta") if isinstance(rope, dict) else tc.get("rope_theta")
            if not _number(theta) or theta <= 0:
                reasons.append("rope_theta is missing or not a positive number (transformers would silently use 10000)")
            if not isinstance(tc.get("rms_norm_eps"), (int, float)) or isinstance(tc.get("rms_norm_eps"), bool):
                reasons.append(f"rms_norm_eps is {_show(tc.get('rms_norm_eps'))}; a number is needed") if "rms_norm_eps" in tc else None
            layers = tc.get("layer_types")
            n_layers = counts.get("num_hidden_layers")
            if "layer_types" in tc and (not isinstance(layers, list) or any(x not in LAYER_KINDS for x in layers)
                                         or (n_layers and len(layers) != n_layers)):
                reasons.append(f"layer_types must list one of {', '.join(LAYER_KINDS)} for each of the num_hidden_layers layers")
            moe = _moe_layers(tc, n_layers, reasons, mtype in QWEN4_MOE_TYPES)
            if moe:
                reasons.append(f"mixture-of-experts layers ({len(moe)} of {n_layers}); the Qwen4 package serves dense layers only")
            ple = tc.get("ple_layer_ids")
            if ple:
                reasons.append(f"an n-gram per-layer embedding (ple_layer_ids {_show(ple)}); the package does not serve it")
            present = [k for k in INDEXER_KEYS if k in tc]
            indexer = bool(present)
            if present and len(present) != len(INDEXER_KEYS):
                reasons.append("the indexer keys are incomplete: " + ", ".join(k for k in INDEXER_KEYS if k not in tc) + " missing")
            elif present:
                for k in INDEXER_KEYS:
                    _count(tc, k, reasons)
                if tc.get("indexer_kv_heads") not in (1, None):
                    reasons.append(f"indexer_kv_heads is {_show(tc.get('indexer_kv_heads'))}; the QSA indexer has 1")
            reasons += _split_problems(tc, {k: v for k, v in counts.items() if v})
            if capabilities is None:
                reasons.append(NO_CAPABILITIES)
            else:
                cap_reasons = bundle_capabilities.config_reasons(capabilities, cfg, dev_config)
                reasons += cap_reasons
                if not any(r.startswith(UNUSABLE_FILE) for r in cap_reasons) and isinstance(capabilities, dict):
                    feats = capabilities.get("features")
                    feature = feats.get("indexer", "off") if isinstance(feats, dict) else "off"
                    if indexer and feature == "off":
                        reasons.append("the release has a QSA indexer and the package does not serve one")
                    elif indexer and feature == "exact-up-to-2051":
                        notes.append("the release has a QSA indexer; the package serves it with max_model_len 2048, where the "
                                     "indexer selects every block and attention is exact")
                if dev_config is None:
                    notes.append("the package's own weights config was not found, so config keys that differ from it were "
                                 "not checked here; stage 0 checks them")
            mtp = tc.get("mtp_num_hidden_layers") or (cfg.get("mtp") if isinstance(cfg.get("mtp"), dict) else None)
            if mtp:
                notes.append("the release has an MTP head; it is served without speculative decoding")
            if mtype in QWEN4_NEW_TYPES:
                probe = class_probe(arch) if callable(class_probe) and arch else None
                missing = [a for a in arch if not (isinstance(probe, dict) and probe.get(a) is True)]
                if missing:
                    operator.append(f"the reference interpreter's transformers has no {', '.join(missing)} (or was not "
                                    "checked); build one with scripts/reference_venv.py '<transformers spec>' and set "
                                    "reference_python in config/bringup.toml")
        else:
            reasons.append(f"model_type {mtype!r} is neither Qwen3.8's ({', '.join(QWEN35_TYPES)}) nor Qwen4's "
                           f"({', '.join(QWEN4_TYPES)})")
    notes += _tokenizer_notes(files)
    if reasons:
        route = "full-port"
        out.update(verdict="not-covered", reasons=reasons)
    elif operator:
        out.update(verdict="needs-operator", reasons=operator)
    else:
        out.update(verdict="covered-with-notes" if notes and route == "qwen4-package" else "covered")
    out["route"] = route
    out["notes"] = notes
    out["command"] = _command(route, repo, qwen4_bundle, qwen38_bundle)
    return out


# ---- reading the release ----------------------------------------------------------------------------------------------

class HubClient:
    """Reads public files of a Hugging Face repository with no token. `opener` stands in for urllib.request.urlopen."""

    def __init__(self, opener=None, base: str = HUB):
        self.opener = opener or urllib.request.urlopen
        self.base = base

    def _open(self, url: str, max_bytes: int) -> bytes | None:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with self.opener(req, timeout=TIMEOUT_S) as resp:
                problem = redirect_problem(url, resp.geturl())       # checked before the body is read (issue 667)
                if problem:
                    raise RedirectRefused(f"{url.rsplit('/', 1)[-1]}: {problem}; nothing from it was read")
                data = resp.read(max_bytes + 1)
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403, 404):
                return None
            raise HubUnreachable(f"the Hub answered HTTP {exc.code}") from exc
        except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
            raise HubUnreachable(f"the Hub did not answer ({type(exc).__name__})") from exc
        if len(data) > max_bytes:
            raise TooLarge(f"{url.rsplit('/', 1)[-1]} is larger than {max_bytes} bytes")
        return data

    def info(self, repo: str, revision: str | None = None) -> dict | None:
        """The model's API record (sha, lastModified, siblings with sizes), or None when it does not exist or is gated."""
        p = repo_problem(repo) or (revision_problem(revision) if revision is not None else None)
        if p:
            raise ValueError(p)
        path = f"/api/models/{repo}" + (f"/revision/{revision}" if revision else "") + "?blobs=true"
        raw = self._open(self.base + path, MAX_INFO_BYTES)
        if raw is None:
            return None
        try:
            return safeio.parse_json_bytes(raw, max_bytes=MAX_INFO_BYTES, expect=dict)
        except safeio.SafeReadError:
            return None

    def get(self, repo: str, revision: str, name: str, *, max_bytes: int) -> bytes | None:
        p = repo_problem(repo) or revision_problem(revision) or _file_problem(name)
        if p:
            raise ValueError(p)
        return self._open(f"{self.base}/{repo}/resolve/{revision}/{name}", max_bytes)


class DirClient:
    """A release laid out in a directory: info.json (the API record) and the files. For tests and simulated releases."""

    def __init__(self, path):
        self.path = Path(path)

    def info(self, repo: str, revision: str | None = None) -> dict | None:
        try:
            value = safeio.read_json(self.path / "info.json", max_bytes=MAX_INFO_BYTES)
        except (OSError, ValueError, safeio.SafeReadError):
            return None
        return value if isinstance(value, dict) else None

    def get(self, repo: str, revision: str, name: str, *, max_bytes: int) -> bytes | None:
        if _file_problem(name):
            raise ValueError(_file_problem(name))
        path = self.path / name
        if not os.path.lexists(path):
            return None
        try:
            return safeio.read_bytes(path, max_bytes=max_bytes)
        except safeio.TooLarge as exc:
            raise TooLarge(f"{name} is larger than {max_bytes} bytes") from exc
        except (OSError, ValueError, safeio.SafeReadError) as exc:
            raise Unreadable(f"{name} cannot be read safely ({type(exc).__name__})") from exc


MANIFEST = "tt_kernel_manifest.json"


def default_hf_home() -> Path:
    return Path(os.environ["HF_HOME"]) if os.environ.get("HF_HOME") else Path.home() / ".cache" / "huggingface"


def bundle_inputs(bundle_dir, hf_home) -> tuple[object, dict | None, list[str]]:
    """(capabilities, dev_config, notes) from an installed Qwen4 package: its orchard-capabilities.json (None when it ships none,
    a string naming the problem when the file cannot be read, which config_reasons then refuses), and the config.json of the
    weights its manifest names, from the Hugging Face cache at `hf_home` (None, with a note, when it is not there)."""
    notes: list[str] = []
    b = Path(bundle_dir)
    caps = None
    cap_path = b / bundle_capabilities.FILE
    if os.path.lexists(cap_path):
        try:
            caps = safeio.read_json(cap_path, max_bytes=bundle_capabilities.MAX_BYTES)
        except (OSError, ValueError, safeio.SafeReadError) as exc:
            caps = f"unreadable ({type(exc).__name__})"
    try:
        man = safeio.read_json(b / MANIFEST, max_bytes=1 << 20)
    except (OSError, ValueError, safeio.SafeReadError) as exc:
        notes.append(f"the package's {MANIFEST} cannot be read ({type(exc).__name__}), so its own weights config was not found")
        return caps, None, notes
    w = man.get("weights") if isinstance(man, dict) else None
    repo, rev = (w.get("repo_id"), w.get("revision")) if isinstance(w, dict) else (None, None)
    if not isinstance(repo, str) or not REPO_RE.fullmatch(repo) or ".." in repo or revision_problem(rev):
        notes.append(f"the package's {MANIFEST} names no weights repository at a 40-character revision, so its own weights "
                     "config was not found")
        return caps, None, notes
    org, name = repo.split("/", 1)
    snap = Path(hf_home) / "hub" / f"models--{org}--{name}" / "snapshots" / rev
    path = snap / "config.json"
    if not os.path.lexists(path):
        notes.append(f"the package's weights {repo}@{rev[:12]} are not in the Hugging Face cache at {hf_home}, so their config "
                     "was not found")
        return caps, None, notes
    target = safeio.resolved_inside(path, snap)
    if target is None:
        notes.append(f"the config.json of {repo}@{rev[:12]} links outside its cache, so it was not read")
        return caps, None, notes
    try:
        dev = safeio.read_json(target, max_bytes=1 << 20)
    except (OSError, ValueError, safeio.SafeReadError) as exc:
        notes.append(f"the config.json of {repo}@{rev[:12]} cannot be read ({type(exc).__name__})")
        return caps, None, notes
    return caps, dev, notes


def fetch_metadata(client, repo: str, revision: str) -> tuple[dict, list[str]]:
    """({name: bytes}, problems) for METADATA_FILES. A missing file is left out; an oversize file is a problem."""
    files, problems = {}, []
    for name, cap in METADATA_FILES.items():
        try:
            data = client.get(repo, revision, name, max_bytes=cap)
        except RedirectRefused:
            raise
        except Unreadable as exc:
            problems.append(str(exc))
            continue
        if data is not None:
            files[name] = data
    return files, problems


def index_shards(raw) -> set[str] | None:
    """The shard file names a safetensors weight index lists, or None when it cannot be read."""
    idx = _parse_json(raw, "model.safetensors.index.json", [])
    idx = None if idx is _BAD else idx
    wm = idx.get("weight_map") if isinstance(idx, dict) else None
    if not isinstance(wm, dict) or not wm or not all(isinstance(v, str) and not _file_problem(v) for v in wm.values()):
        return None
    return set(wm.values())


def class_probe_for(python: str | None):
    """A class_probe that asks `python` (the reference interpreter) through orchard.stack_pins; None without an interpreter."""
    if not python:
        return None
    from orchard import stack_pins

    def probe(classes):
        res = stack_pins.probe_interpreter(python, list(classes))
        return res.get("classes") if res.get("state") == "answered" else None
    return probe


# ---- command line ---------------------------------------------------------------------------------------------------

def parser(add_help: bool = True) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tt-orchard drop-check", add_help=add_help,
                                description="say which bring-up route a new Qwen release takes, from its config alone")
    p.add_argument("repo", help="the release, org/name (organisation must be one of: " + ", ".join(ALLOWED_ORGS) + ")")
    p.add_argument("--revision", help="a 40-character commit (default: the repository's current one)")
    p.add_argument("--capabilities", help="the Qwen4 package's orchard-capabilities.json (default: the one in --bundle-dir)")
    p.add_argument("--bundle-dir", help="the installed Qwen4 package's directory: its capabilities file and, through its manifest "
                                        "and --hf-home, the config of its own weights")
    p.add_argument("--hf-home", help="the Hugging Face cache that holds the package's weights (default $HF_HOME or ~/.cache/huggingface)")
    p.add_argument("--dev-config", help="the config.json of the package's own weights (default: found through --bundle-dir)")
    p.add_argument("--bundle", default=QWEN4_BUNDLE, help=f"the Qwen4 package (default {QWEN4_BUNDLE})")
    p.add_argument("--qwen38-bundle", default=QWEN38_BUNDLE, help="the Qwen3.8 bundle for a same-architecture release")
    p.add_argument("--reference-python", help="the reference interpreter to ask for a new architecture class")
    p.add_argument("--from-dir", help="read the release from a directory (info.json plus files), for tests and rehearsals")
    p.add_argument("--json", action="store_true", help="print the result as JSON")
    p.add_argument("--out", help="also write the result as JSON to this file")
    return p


def _unreachable(args, exc) -> dict:
    return {"repo": args.repo, "revision": args.revision, "verdict": "unreachable", "route": None,
            "reasons": [f"{exc}; nothing was decided, so run the check again later"], "notes": [], "facts": {}, "command": []}


def _refused(repo, revision, reason: str) -> tuple[dict, int]:
    """The "refused" result: a bad repository id or revision, or a request the Hub redirected away (redirect_problem)."""
    return ({"repo": repo if isinstance(repo, str) else None, "revision": revision if isinstance(revision, str) else None,
             "verdict": "refused", "route": None, "reasons": [reason], "notes": [], "facts": {}, "command": []}, EXIT_REFUSED)


def run(args) -> tuple[dict, int]:
    problem = repo_problem(args.repo) or (revision_problem(args.revision) if args.revision else None)
    if problem:
        return _refused(args.repo, args.revision, problem)
    client = DirClient(args.from_dir) if args.from_dir else HubClient()
    try:
        info = client.info(args.repo, args.revision)
    except HubUnreachable as exc:
        return _unreachable(args, exc), EXIT_UNREACHABLE
    except RedirectRefused as exc:
        return _refused(args.repo, args.revision, str(exc))
    if info is None:
        return ({"repo": args.repo, "revision": args.revision, "verdict": "not-found", "route": None,
                 "reasons": ["the repository does not exist, is private or gated, or the Hub did not answer"], "notes": [],
                 "facts": {}, "command": []}, EXIT_NOT_FOUND)
    revision = args.revision or info.get("sha")
    caps, dev, extra_notes = None, None, []
    if args.bundle_dir:
        caps, dev, extra_notes = bundle_inputs(args.bundle_dir, args.hf_home or default_hf_home())
    if args.capabilities:
        try:
            caps = safeio.read_json(args.capabilities, max_bytes=bundle_capabilities.MAX_BYTES)
        except (OSError, ValueError, safeio.SafeReadError) as exc:
            caps = f"unreadable ({type(exc).__name__})"
    if args.dev_config:
        try:
            dev = safeio.read_json(args.dev_config, max_bytes=1 << 20)
        except (OSError, ValueError, safeio.SafeReadError) as exc:
            dev, extra_notes = None, extra_notes + [f"--dev-config cannot be read ({type(exc).__name__})"]
    try:
        files, problems = fetch_metadata(client, args.repo, revision) if not revision_problem(revision) else ({}, [])
    except HubUnreachable as exc:
        return _unreachable(args, exc), EXIT_UNREACHABLE
    except RedirectRefused as exc:
        return _refused(args.repo, revision, str(exc))
    res = classify(args.repo, revision, files, capabilities=caps, dev_config=dev,
                   class_probe=class_probe_for(args.reference_python), qwen4_bundle=args.bundle, qwen38_bundle=args.qwen38_bundle)
    res["notes"] = extra_notes + res["notes"]
    if problems:
        res["reasons"] = problems + res["reasons"]
        if res["verdict"] in ("covered", "covered-with-notes"):
            res["verdict"], res["route"] = "not-covered", "full-port"
            res["command"] = _command("full-port", args.repo, args.bundle, args.qwen38_bundle)
    return res, EXIT_FOR[res["verdict"]]


def render(res: dict) -> str:
    lines = [f"{res['repo']} @ {(res.get('revision') or '?')[:12]}: {res['verdict']}" +
             (f" (route {res['route']})" if res.get("route") else "")]
    lines += [f"  reason: {r}" for r in res.get("reasons", [])]
    lines += [f"  note:   {n}" for n in res.get("notes", [])]
    if res.get("command"):
        lines.append("  next:   " + " ".join(res["command"]))
    return "\n".join(lines)


def report(args, out=None) -> int:
    """Run the check for parsed `args`, print the result to `out` and write --out. The exit code follows the verdict."""
    res, code = run(args)
    print(json.dumps(res, indent=1) if args.json else render(res), file=out or sys.stdout)
    if args.out:
        safeio.atomic_write(args.out, json.dumps(res, indent=1) + "\n")
    return code


def main(argv=None) -> int:
    return report(parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
