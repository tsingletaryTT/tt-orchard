# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The `POST /v1/systemone` contract (vLLM structured decisions, served on Tenstorrent by vllm-tt-plugin PR 360), as strict checks.

Standard library only. `tt-orchard systemone-check` (orchard/systemone_check.py) sends requests built here and judges answers with the
functions here. Nothing in this module opens a socket or a file.

Where each rule comes from. The request and answer shape was read on 2026-12-03 from three places: the body of vllm-tt-plugin PR 360,
the plugin's own device test `tests/tt/test_systemone.py` at plugin commit 65c5421 (the merge of the PR), and the question rules of
Hugging Face transformers' decision module (`parse_questions`, `label_token_ids`). vLLM 0.33.0 itself was not available on this machine, so
no field here was read from vLLM's endpoint source. A rule marked ASSUMED below is an inference that the first live answer must confirm.

Request:

    {"model": str, "state": str | object | array, "questions": {NAME: QUESTION, ...},
     "chat_template_kwargs": {...}}                      # optional; Qwen3 templates need {"enable_thinking": false}
    QUESTION = {"type": "choice", "instructions": str, "criteria": {LABEL: description, ...}}     # 1 to 255 labels
             | {"type": "noul",   "instructions": str, "criteria": {"true": str, "false": str}}   # criteria optional, instructions or criteria needed
             | {"type": "score",  "instructions": str, "criteria": [level, ...]}                  # 1 to 10 levels, lowest first

Unknown top-level keys, unknown question keys and unknown question types (for example `box`, which needs images) are refused. The check sends text only.

Answer:

    {"answers": {NAME: {"choice": LABEL (choice only), "probabilities": {LABEL: p, ...}}},
     "diagnostics": {NAME: {"label_mass": m, "confidence": c, "argmax_is_label": bool, "logprobs": {LABEL: lp}}}}

  - `probabilities` has one entry per label (choice: the criteria keys; noul: 2; score: one per level) and sums to 1. The plugin test asserts a sum
    of 1 within 1e-6 and a `label_mass` of 0.908 for the same request.  So `label_mass` is the share of the next-token probability that fell on the
    label tokens, and `probabilities` are the label logprobs renormalised over the labels. The workstream brief asked for a sum "within tolerance of
    label_mass"; the plugin test contradicts that, and this module follows the test.
  - `label_mass` is in (0, 1]. A label mass of 0 means the model put nothing on the labels, and the probabilities mean nothing.
  - `choice` is one of the labels and is the largest probability (ASSUMED: the plugin test checks `choice == "billing"` on a clear case only).
  - `confidence` is optional here (the brief names it, the plugin test does not read it); when present it is a finite number from 0 to 1 (ASSUMED range).
  - `logprobs` is optional (ASSUMED: the plugin test does not read it). When present, each entry must equal log(p) + log(label_mass).
  - Extra keys are allowed and are returned in the `extras` list so a report can name them.

The architecture table `SUPPORTED_ARCHITECTURES` copies the one in the announcement of PR 360 (vLLM 0.33.0 `READ_STRATEGIES`): `Qwen3ForCausalLM`,
`Gemma4*` and `Qwen3_5*`. Any other architecture gets HTTP 501. It was not read from vLLM source. Check it again when a 0.33.0 tree is on the machine.
"""
from __future__ import annotations

import fnmatch
import json
import math

from orchard import safeio

QUESTION_KINDS = ("choice", "noul", "score")
MAX_QUESTIONS = 64                 # transformers' request model caps a request at 64 questions
MAX_CHOICE_LABELS = 255            # the cap used by the typed-decision client library
MAX_SCORE_LEVELS = 10
MAX_TEXT_CHARS = 8000              # one instruction or one criterion description
MAX_NAME_CHARS = 64                # a question name or a label
MAX_STATE_BYTES = 64 << 10
MAX_REQUEST_BYTES = 256 << 10
MAX_MODEL_CHARS = 256
SUM_TOLERANCE = 1e-4               # the plugin test uses 1e-6; a wire format that rounds to 6 digits needs a little room
MASS_CEILING = 1.0 + 1e-6
LOGPROB_TOLERANCE = 1e-3
TIE_TOLERANCE = 1e-9

REQUEST_KEYS = ("model", "state", "questions", "chat_template_kwargs")
QUESTION_KEYS = ("type", "instructions", "criteria")

# vLLM 0.33.0 READ_STRATEGIES, as the announcement of vllm-tt-plugin PR 360 states it. Patterns are fnmatch patterns on the architecture string.
SUPPORTED_ARCHITECTURES = ("Qwen3ForCausalLM", "Gemma4*", "Qwen3_5*")

SERVED, HTTP_501, UNKNOWN = "served", "http-501", "unknown"


class ContractError(ValueError):
    """A request that breaks the contract. The message names the field and holds no input text beyond a field name."""


# ---- architecture ---------------------------------------------------------------------------------------------------------


def architecture_support(architecture) -> str:
    """`served` when vLLM's decisions endpoint takes the architecture, `http-501` when it answers 501, `unknown` when no architecture string is given."""
    if not isinstance(architecture, str) or not architecture.strip():
        return UNKNOWN
    return SERVED if any(fnmatch.fnmatchcase(architecture, pat) for pat in SUPPORTED_ARCHITECTURES) else HTTP_501


def architectures_support(architectures) -> tuple[str, str | None]:
    """(verdict, the architecture it rests on) for the `architectures` list of a config.json. vLLM reads the first entry."""
    first = architectures[0] if isinstance(architectures, list) and architectures else None
    return architecture_support(first), (first if isinstance(first, str) else None)


def support_note(architectures, speculative: bool | None = None) -> str:
    """One sentence for a plan or card: whether `/v1/systemone` can be served for this architecture, and the drafter limit."""
    verdict, arch = architectures_support(architectures)
    if verdict == UNKNOWN:
        return "/v1/systemone: no architecture is listed in the config, so support cannot be said"
    if verdict == HTTP_501:
        return f"/v1/systemone: {arch} is not in vLLM 0.33.0's table, so the server answers HTTP 501"
    tail = ""
    if speculative:
        tail = "; refused while speculative decoding is on (the plugin answers 400)"
    return f"/v1/systemone: {arch} is in vLLM 0.33.0's table, so it can be served with the plugin from PR 360 and host sampling{tail}; not yet run on a board"


# ---- numbers and text -----------------------------------------------------------------------------------------------------


def _number(x) -> bool:
    """A finite int or float that a float can hold. A bool is not a number here, and neither is an integer too large for a float."""
    return safeio.fits_float(x)


def _text(x, what: str, limit: int, *, empty_ok: bool = False) -> str:
    if not isinstance(x, str):
        raise ContractError(f"{what} must be text")
    if len(x) > limit:
        raise ContractError(f"{what} is longer than {limit} characters")
    if not empty_ok and not x.strip():
        raise ContractError(f"{what} must not be empty")
    if any(ord(c) < 32 and c not in "\t\n\r" or 0xD800 <= ord(c) <= 0xDFFF for c in x):
        raise ContractError(f"{what} holds a control character or a lone surrogate")
    return x


def _state_strings(x, depth: int = 0) -> None:
    """Every string in a state (and every object key) is held to the text rule; nesting deeper than 16 is refused."""
    if depth > 16:
        raise ContractError("state is nested more than 16 levels deep")
    if isinstance(x, str):
        _text(x, "state text", MAX_STATE_BYTES, empty_ok=True)
    elif isinstance(x, dict):
        for k, v in x.items():
            _state_strings(k, depth + 1)
            _state_strings(v, depth + 1)
    elif isinstance(x, list):
        for v in x:
            _state_strings(v, depth + 1)


def _description(x, what: str) -> None:
    if x is not None:
        _text(x, what, MAX_TEXT_CHARS, empty_ok=True)


# ---- the request ----------------------------------------------------------------------------------------------------------


def _validate_question(name: str, q) -> None:
    where = f"question {name!r}"
    if not isinstance(q, dict):
        raise ContractError(f"{where} must be an object")
    unknown = sorted(set(q) - set(QUESTION_KEYS))
    if unknown:
        raise ContractError(f"{where} has unknown keys {unknown}")
    kind = q.get("type")
    if kind not in QUESTION_KINDS:
        raise ContractError(f"{where} has type {kind!r}; the kinds are {', '.join(QUESTION_KINDS)} (text only: box and image questions are refused)")
    if "instructions" in q:
        _text(q["instructions"], f"{where} instructions", MAX_TEXT_CHARS)
    crit = q.get("criteria")
    if kind == "choice":
        if "instructions" not in q:
            raise ContractError(f"{where} needs instructions")
        if not isinstance(crit, dict) or not 1 <= len(crit) <= MAX_CHOICE_LABELS:
            raise ContractError(f"{where} needs criteria: an object of 1 to {MAX_CHOICE_LABELS} labels")
        for label, desc in crit.items():
            _text(label, f"{where} label", MAX_NAME_CHARS)
            _description(desc, f"{where} description of {label!r}")
    elif kind == "score":
        if "instructions" not in q:
            raise ContractError(f"{where} needs instructions")
        if not isinstance(crit, list) or not 1 <= len(crit) <= MAX_SCORE_LEVELS:
            raise ContractError(f"{where} needs criteria: a list of 1 to {MAX_SCORE_LEVELS} levels, lowest first")
        for i, level in enumerate(crit):
            _text(level, f"{where} level {i}", MAX_TEXT_CHARS)
    else:                                                  # noul
        if "instructions" not in q and crit is None:
            raise ContractError(f"{where} needs instructions or criteria")
        if crit is not None:
            if not isinstance(crit, dict) or set(crit) - {"true", "false"}:
                raise ContractError(f"{where} criteria may hold only the keys true and false")
            for label, desc in crit.items():
                _description(desc, f"{where} description of {label!r}")


def validate_request(doc) -> dict:
    """The request itself when it keeps the contract, or ContractError naming the first problem. Bounded: at most MAX_REQUEST_BYTES of JSON."""
    if not isinstance(doc, dict):
        raise ContractError("the request must be an object")
    unknown = sorted(set(doc) - set(REQUEST_KEYS))
    if unknown:
        raise ContractError(f"the request has unknown keys {unknown}")
    _text(doc.get("model"), "model", MAX_MODEL_CHARS)
    if "state" not in doc:
        raise ContractError("the request needs a state")
    state = doc["state"]
    if not isinstance(state, (str, dict, list)):
        raise ContractError("state must be text, an object or an array")
    _state_strings(state)
    try:
        size = len(json.dumps(state, allow_nan=False).encode("utf-8"))
        total = len(json.dumps(doc, allow_nan=False).encode("utf-8"))
    except (ValueError, TypeError, RecursionError):
        raise ContractError("the request cannot be written as JSON (NaN, Infinity or a type JSON lacks)") from None
    if size > MAX_STATE_BYTES:
        raise ContractError(f"state is larger than {MAX_STATE_BYTES} bytes")
    if total > MAX_REQUEST_BYTES:
        raise ContractError(f"the request is larger than {MAX_REQUEST_BYTES} bytes")
    questions = doc.get("questions")
    if not isinstance(questions, dict) or not 1 <= len(questions) <= MAX_QUESTIONS:
        raise ContractError(f"questions must be an object of 1 to {MAX_QUESTIONS} questions")
    for name, q in questions.items():
        _text(name, "a question name", MAX_NAME_CHARS)
        _validate_question(name, q)
    ctk = doc.get("chat_template_kwargs")
    if ctk is not None and not isinstance(ctk, dict):
        raise ContractError("chat_template_kwargs must be an object")
    return doc


def build_request(model: str, state, questions: dict, *, enable_thinking: bool = False) -> dict:
    """A validated request. `enable_thinking` false is sent because Qwen3 templates otherwise open a thinking block before the label."""
    return validate_request({"model": model, "state": state, "questions": questions, "chat_template_kwargs": {"enable_thinking": enable_thinking}})


def expected_labels(question: dict) -> list[str] | None:
    """The labels a choice question names; None for noul and score, whose label names are not fixed by the request."""
    return list(question["criteria"]) if question["type"] == "choice" else None


def expected_label_count(question: dict) -> int:
    kind = question["type"]
    return len(question["criteria"]) if kind in ("choice", "score") else 2


# ---- the answer -----------------------------------------------------------------------------------------------------------


def validate_response(doc, request: dict) -> tuple[list[str], dict]:
    """(problems, view). `problems` lists every way the answer breaks the contract for this request; empty means it keeps it. `view` maps a question
    name to {"probabilities", "label_mass", "confidence", "logprobs", "choice", "extras"} for the questions that parsed, so a caller can go on to
    compare numbers. Nothing is raised for a bad answer."""
    problems: list[str] = []
    view: dict = {}
    questions = request["questions"]
    if not isinstance(doc, dict):
        return ["the answer is not a JSON object"], view
    answers, diags = doc.get("answers"), doc.get("diagnostics")
    if not isinstance(answers, dict):
        return ["the answer has no `answers` object"], view
    if not isinstance(diags, dict):
        problems.append("the answer has no `diagnostics` object (label_mass is read from it)")
        diags = {}
    if set(answers) != set(questions):
        problems.append(f"answers are for {sorted(answers)}, the request asked {sorted(questions)}")
    for name, q in questions.items():
        a, d = answers.get(name), diags.get(name)
        if not isinstance(a, dict):
            problems.append(f"{name}: no answer")
            continue
        probs = a.get("probabilities")
        if not isinstance(probs, dict) or not probs:
            problems.append(f"{name}: no `probabilities` object")
            continue
        if not all(isinstance(k, str) and _number(v) for k, v in probs.items()):
            problems.append(f"{name}: a probability is not a finite number")
            continue
        bad = [k for k, v in probs.items() if not 0.0 <= v <= 1.0]
        if bad:
            problems.append(f"{name}: probabilities outside 0 to 1 for {bad}")
            continue                                        # no arithmetic on an out-of-range distribution (1e308 + 1e308 overflows fsum)
        if len(probs) != expected_label_count(q):
            problems.append(f"{name}: {len(probs)} probabilities for {expected_label_count(q)} labels")
        want = expected_labels(q)
        if want is not None and set(probs) != set(want):
            problems.append(f"{name}: probability labels {sorted(probs)} differ from the criteria {sorted(want)}")
        total = math.fsum(probs.values())
        if abs(total - 1.0) > SUM_TOLERANCE:
            problems.append(f"{name}: probabilities sum to {total:.6f}; they must sum to 1 within {SUM_TOLERANCE:g}")
        top = max(probs.values())
        if q["type"] == "choice":
            choice = a.get("choice")
            if not isinstance(choice, str) or choice not in probs:
                problems.append(f"{name}: choice {choice!r} is not one of the labels")
            elif probs[choice] < top - TIE_TOLERANCE:
                problems.append(f"{name}: choice {choice!r} is not the label with the largest probability")
        entry = {"probabilities": probs, "label_mass": None, "confidence": None, "logprobs": None, "choice": a.get("choice"),
                 "extras": sorted(set(a) - {"choice", "probabilities", "type"})}
        if not isinstance(d, dict):
            problems.append(f"{name}: no diagnostics")
            view[name] = entry
            continue
        mass = d.get("label_mass")
        if not _number(mass) or not 0.0 < mass <= MASS_CEILING:
            problems.append(f"{name}: label_mass {mass!r} is not a number in (0, 1]")
        else:
            entry["label_mass"] = safeio.as_float(mass)
        if "confidence" in d:
            c = d["confidence"]
            if not _number(c) or not 0.0 <= c <= MASS_CEILING:
                problems.append(f"{name}: confidence {c!r} is not a number from 0 to 1")
            else:
                entry["confidence"] = safeio.as_float(c)
        if "argmax_is_label" in d and not isinstance(d["argmax_is_label"], bool):
            problems.append(f"{name}: argmax_is_label is not true or false")
        if "logprobs" in d:
            problems += _logprob_problems(name, d["logprobs"], probs, entry)
        entry["extras"] += sorted(set(d) - {"label_mass", "confidence", "argmax_is_label", "logprobs"})
        view[name] = entry
    return problems, view


def _logprob_problems(name: str, lps, probs: dict, entry: dict) -> list[str]:
    """When the server reports label logprobs, each must equal log(probability) + log(label_mass), and their exponentials must add up to label_mass."""
    if not isinstance(lps, dict) or set(lps) != set(probs) or not all(_number(v) and v <= LOGPROB_TOLERANCE for v in lps.values()):
        return [f"{name}: logprobs must be one finite number at most 0 for each label"]
    entry["logprobs"] = {k: safeio.as_float(v) for k, v in lps.items()}
    mass = entry["label_mass"]
    if mass is None:
        return []
    out = []
    for k, p in probs.items():
        if p <= 0.0:
            if lps[k] > -30.0:
                out.append(f"{name}: label {k!r} has probability 0 but logprob {lps[k]:.3f}")
            continue
        want = math.log(p) + math.log(mass)
        if abs(lps[k] - want) > LOGPROB_TOLERANCE:
            out.append(f"{name}: logprob of {k!r} is {lps[k]:.5f}, log(probability) + log(label_mass) is {want:.5f}")
    return out


# ---- label tokens ---------------------------------------------------------------------------------------------------------


def label_token_problems(labels, encode) -> list[str]:
    """Why a label set would give a wrong `label_mass`. `encode(text)` returns the token ids of `text` with no special tokens added.
    Each label must be one token, with and without a leading space, and no two labels may share an id. A label that is two tokens
    never matches the single token id the sampler reads, so its mass is lost."""
    problems: list[str] = []
    seen: dict[int, str] = {}
    for label in labels:
        ids = {}
        for variant, text in (("bare", label), ("leading space", " " + label)):
            toks = list(encode(text))
            ids[variant] = toks
            if len(toks) != 1:
                problems.append(f"label {label!r} ({variant}) is {len(toks)} tokens and must be exactly 1")
        for variant, toks in ids.items():
            if len(toks) == 1:
                if toks[0] in seen and seen[toks[0]] != label:
                    problems.append(f"labels {seen[toks[0]]!r} and {label!r} share token id {toks[0]}")
                seen.setdefault(toks[0], label)
    return problems
