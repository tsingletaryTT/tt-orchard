# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""`tt-orchard systemone-check`: check a RUNNING server's `POST /v1/systemone` (structured decisions; contract in orchard/systemone_contract.py).

    tt-orchard systemone-check URL [--model NAME] [--cases FILE] [--reference FILE] [--repeats N] [--expect-501] [--tokenizer DIR] [--json]

The command sends requests to a server that someone else started (`tt-model serve`, under a gozer lease). It opens no device, starts no server and
takes no lease. The address rules are those of `speech-check`: this machine only, the port is required, ports 8000 and 8100 to 8103 are refused, and a
redirect is a failure.

What each check rests on:

  health, models       GET /health answers 200; GET /v1/models lists a model id (the first is used unless --model is given).
  request              the first case is posted. HTTP 501 fails with the name `architecture` (vLLM serves the endpoint only for Qwen3ForCausalLM, Gemma4*
                       and Qwen3_5*); HTTP 400 that mentions speculative decoding fails with `speculative decoding`; an error that says no logprobs were
                       available fails with `label logprobs` (the plugin before PR 360 dropped `logprob_token_ids`). With --expect-501 a 501 passes and
                       the run stops, which is how a model outside the table is recorded. Any of these stops the run: later checks need an answer.
  contract CASE        the answer keeps the contract: every question answered, probabilities in 0..1 summing to 1, one per label, `label_mass` in (0, 1],
                       `choice` the largest probability, and logprobs equal to log(p) + log(label_mass) when the server reports them.
  label mass CASE      `label_mass` is at least --min-mass (default 0.5). A low mass means the model put its next token somewhere other than the labels.
  repeat               the first case is posted --repeats more times (default 2, temperature 0 is vLLM's setting for these requests). Probabilities and label
                       mass must match the first answer within --repeat-tol (default 1e-6; the plugin author saw bit-identical answers).
  state matters        with the built-in cases, the billing ticket and the shipping ticket must not give the same distribution (the largest difference in any
                       label probability at least 0.01). A server that ignores `logprob_token_ids`, or the state, gives one fixed answer and fails here.
  reference CASE       with --reference, per label: the reference logprobs are turned into probabilities over the labels and compared with the server's,
                       and the reference label mass (sum of exp(logprob)) with the server's. Passes when the top label agrees on every question, no probability
                       differs by more than --max-prob-diff and no mass by more than --max-mass-diff. The defaults (0.30 and 0.30) are provisional: they sit
                       just above the only comparison PR 360 reports (0.27 on a 0.6B model against a fp32 CPU run). Measure a 27B model first and tighten them.
  label tokens         with --tokenizer DIR (a local tokenizer; needs `transformers`), each choice label is one token with and without a leading space.

Reference file (`--reference`): {"schema": 1, "source": "how it was made", "cases": {CASE: {QUESTION: {LABEL: logprob, ...}}}}. The logprobs must be of
the same label tokens at the same position of the same prompt the server rendered; the command cannot check that, and says so.

Cases (`--cases`): {"cases": [{"name": "...", "state": ..., "questions": {...}}]}. Each is validated with the request contract. Without it the three built-in
cases run: a billing ticket, a shipping ticket and a retrieval-gate question.

Not checked, and printed as such: concurrency and mixing with completions, cold against prefix-cached prefill (PR 360 saw 1.06 nat of difference on one
382-token prompt), images and assets, speed, labels of more than the cases hold, and everything about the prompt the server renders from a question.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass

from orchard import safeio, systemone_contract as contract
from orchard.speech_check import (FORBIDDEN_PORTS, JSON_LIMIT, Result, SpeechCheckError, _clip, _Failed, _health, _models, _request,  # noqa: F401
                                  model_ids_of, parse_base_url, _check_timeout)

DEFAULT_MIN_MASS = 0.5
DEFAULT_REPEATS = 2
DEFAULT_REPEAT_TOL = 1e-6
DEFAULT_MAX_PROB_DIFF = 0.30
DEFAULT_MAX_MASS_DIFF = 0.30
STATE_DIFFERENCE_MIN = 0.01
ANSWER_LIMIT = 4 << 20
FILE_LIMIT = 4 << 20
MAX_CASES = 32
MAX_REPEATS = 20

TICKET = "My card was charged twice for one order."
SHIPPING = "My parcel was due three weeks ago and has not arrived."
TICKET_QUESTIONS = {
    "team": {"type": "choice", "instructions": "Which team should handle this ticket?",
             "criteria": {"billing": "payments and refunds", "shipping": "deliveries", "security": "account access"}},
    "urgent": {"type": "noul", "instructions": "Does the customer need a reply within the hour?", "criteria": {"true": "the account is locked or money is moving"}},
    "tone": {"type": "score", "instructions": "How upset is the customer?", "criteria": ["calm", "annoyed", "furious"]},
}
GATE_STATE = {"question": "Who wrote the report?", "passages": ["The report was published in 2021.", "Its author list is on page 2."], "retrieval_available": True}
GATE_QUESTIONS = {
    "action": {"type": "choice", "instructions": "Do the passages hold a complete chain of support for an answer?",
               "criteria": {"answer": "the evidence is complete", "retrieve": "the evidence is incomplete and another search is possible",
                            "stop": "the evidence is incomplete and no search is possible"}},
}
BUILTIN_CASES = (("ticket-billing", TICKET, TICKET_QUESTIONS), ("ticket-shipping", SHIPPING, TICKET_QUESTIONS), ("gate", GATE_STATE, GATE_QUESTIONS))


@dataclass
class Case:
    name: str
    state: object
    questions: dict


def builtin_cases() -> list[Case]:
    return [Case(n, s, q) for n, s, q in BUILTIN_CASES]


# ---- inputs ---------------------------------------------------------------------------------------------------------------


def load_cases(path: str) -> list[Case]:
    """The cases of a --cases file, each validated against the request contract. Raises SpeechCheckError (one line) for a bad file."""
    try:
        doc = safeio.read_json(path, max_bytes=FILE_LIMIT, expect=dict)
    except (safeio.SafeReadError, OSError) as exc:
        raise SpeechCheckError(f"--cases {path}: {exc}") from None
    rows = doc.get("cases")
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_CASES:
        raise SpeechCheckError(f"--cases: `cases` must be a list of 1 to {MAX_CASES} cases")
    out, names = [], set()
    for row in rows:
        if not isinstance(row, dict) or set(row) - {"name", "state", "questions"} or not isinstance(row.get("name"), str):
            raise SpeechCheckError("--cases: each case is an object with `name`, `state` and `questions` only")
        if row["name"] in names or not row["name"].strip() or len(row["name"]) > 64:
            raise SpeechCheckError(f"--cases: case name {row['name'][:40]!r} is empty, too long or repeated")
        names.add(row["name"])
        try:
            contract.validate_request({"model": "x", "state": row.get("state"), "questions": row.get("questions")})
        except contract.ContractError as exc:
            raise SpeechCheckError(f"--cases: case {row['name'][:40]!r}: {exc}") from None
        out.append(Case(row["name"], row["state"], row["questions"]))
    return out


def load_reference(path: str) -> dict:
    """{case: {question: {label: logprob}}} from a --reference file, with every number checked. Raises SpeechCheckError."""
    try:
        doc = safeio.read_json(path, max_bytes=FILE_LIMIT, expect=dict)
    except (safeio.SafeReadError, OSError) as exc:
        raise SpeechCheckError(f"--reference {path}: {exc}") from None
    if type(doc.get("schema")) is not int or doc["schema"] != 1 or not isinstance(doc.get("source"), str) or not isinstance(doc.get("cases"), dict):
        raise SpeechCheckError('--reference: needs {"schema": 1, "source": text, "cases": {...}}')
    for case, qs in doc["cases"].items():
        if not isinstance(qs, dict):
            raise SpeechCheckError(f"--reference: case {case[:40]!r} must map question names to label logprobs")
        if not qs:
            raise SpeechCheckError(f"--reference: case {case[:40]!r} must hold at least one question")
        for q, lps in qs.items():
            if (not isinstance(lps, dict) or not 1 <= len(lps) <= contract.MAX_CHOICE_LABELS
                    or not all(isinstance(k, str) and contract._number(v) and v <= 1e-6 for k, v in lps.items())):
                raise SpeechCheckError(f"--reference: {case[:40]!r}/{q[:40]!r} must be 1 or more labels with a finite logprob of at most 0")
    return doc["cases"]


# ---- one request ----------------------------------------------------------------------------------------------------------


def post_decision(host: str, port: int, request: dict, timeout: float) -> tuple[int, bytes]:
    """(status, body) of one POST /v1/systemone. Raises _Failed when nothing came back to judge."""
    body = json.dumps(request).encode()
    status, _, data = _request(host, port, "POST", "/v1/systemone", body=body, headers={"Content-Type": "application/json"}, timeout=timeout, limit=ANSWER_LIMIT)
    return status, data


def classify_failure(status: int, body: bytes) -> tuple[str, str]:
    """(check name, sentence) for an answer that is not 200."""
    text = body.decode("utf-8", "replace")[:2000]
    low = text.lower()
    if status == 501:
        return "architecture", ("HTTP 501: vLLM serves /v1/systemone only for Qwen3ForCausalLM, Gemma4* and Qwen3_5* architectures, "
                                f"and this model's is not among them. Server said: {_clip(text, 200)!r}")
    if status == 400 and "speculative" in low:
        return "speculative decoding", f"HTTP 400: the plugin refuses decision requests while speculative decoding is on. Server said: {_clip(text, 200)!r}"
    if "no logprobs" in low or "logprob_token_ids" in low:
        return "label logprobs", f"HTTP {status}: the server did not return label logprobs (a plugin without PR 360 drops logprob_token_ids). Server said: {_clip(text, 200)!r}"
    return "request", f"HTTP {status}. Server said: {_clip(text, 200)!r}"


def _parse(body: bytes):
    try:
        return safeio.parse_json_bytes(body, max_bytes=ANSWER_LIMIT, expect=dict)
    except safeio.SafeReadError as exc:
        return str(exc)


# ---- numbers --------------------------------------------------------------------------------------------------------------


def reference_probabilities(lps: dict) -> tuple[dict, float]:
    """(probability of each label over the labels, label mass) from reference label logprobs. The mass is the sum of exp(logprob)."""
    top = max(lps.values())
    exps = {k: math.exp(v - top) for k, v in lps.items()}
    norm = math.fsum(exps.values())
    return {k: v / norm for k, v in exps.items()}, math.exp(top) * norm


def compare_to_reference(view: dict, ref: dict, max_prob_diff: float, max_mass_diff: float) -> tuple[list[str], dict]:
    """(problems, numbers) for one case. `view` is validate_response's view, `ref` maps question name to label logprobs."""
    problems, numbers = [], {}
    for q, lps in ref.items():
        got = view.get(q)
        if got is None or got["label_mass"] is None:
            problems.append(f"{q}: the server gave no usable answer to compare")
            continue
        probs = got["probabilities"]
        if set(probs) != set(lps):
            problems.append(f"{q}: the reference labels {sorted(lps)} differ from the server's {sorted(probs)}")
            continue
        rp, rm = reference_probabilities(lps)
        diff = max(abs(rp[k] - probs[k]) for k in rp)
        mdiff = abs(rm - got["label_mass"])
        # tied top labels (within the contract's tie tolerance) must not make the verdict depend on JSON key order: the tops need one label in common
        top_ref = {k for k, v in rp.items() if v >= max(rp.values()) - contract.TIE_TOLERANCE}
        top_srv = {k for k, v in probs.items() if v >= max(probs.values()) - contract.TIE_TOLERANCE}
        same_top = bool(top_ref & top_srv)
        numbers[q] = {"max_prob_diff": diff, "mass_diff": mdiff, "top_agrees": same_top, "server_mass": got["label_mass"], "reference_mass": rm}
        if not same_top:
            problems.append(f"{q}: the top label differs (server {sorted(top_srv)}, reference {sorted(top_ref)})")
        if diff > max_prob_diff:
            problems.append(f"{q}: a label probability differs by {diff:.3f}, limit {max_prob_diff:g}")
        if mdiff > max_mass_diff:
            problems.append(f"{q}: label mass differs by {mdiff:.3f} (server {got['label_mass']:.3f}, reference {rm:.3f}), limit {max_mass_diff:g}")
    return problems, numbers


def answers_differ(a: dict, b: dict) -> float:
    """The largest absolute difference between two views' label probabilities and label masses, over the questions both hold."""
    worst = 0.0
    for q in a.keys() & b.keys():
        pa, pb = a[q]["probabilities"], b[q]["probabilities"]
        if set(pa) != set(pb):
            return math.inf
        worst = max([worst] + [abs(pa[k] - pb[k]) for k in pa])
        if a[q]["label_mass"] is not None and b[q]["label_mass"] is not None:
            worst = max(worst, abs(a[q]["label_mass"] - b[q]["label_mass"]))
    return worst


# ---- the run --------------------------------------------------------------------------------------------------------------


def check(url: str, *, model: str | None = None, cases: list[Case] | None = None, reference: dict | None = None, repeats: int = DEFAULT_REPEATS,
          repeat_tol: float = DEFAULT_REPEAT_TOL, min_mass: float = DEFAULT_MIN_MASS, max_prob_diff: float = DEFAULT_MAX_PROB_DIFF,
          max_mass_diff: float = DEFAULT_MAX_MASS_DIFF, expect_501: bool = False, encode=None, timeout: float = 600.0) -> list[Result]:
    """The results of every check. Raises SpeechCheckError for a bad address or option, before anything is sent."""
    host, port = parse_base_url(url)
    timeout = _check_timeout(timeout)
    if not 0 <= repeats <= MAX_REPEATS:
        raise SpeechCheckError(f"--repeats must be 0 to {MAX_REPEATS}")
    for name, val in (("--repeat-tol", repeat_tol), ("--min-mass", min_mass), ("--max-prob-diff", max_prob_diff), ("--max-mass-diff", max_mass_diff)):
        if not contract._number(val) or val < 0:
            raise SpeechCheckError(f"{name} must be a number, zero or more")
    builtin = cases is None
    cases = cases or builtin_cases()
    results = [_health(host, port, timeout)]
    mres = _models(host, port, timeout)
    results.append(mres)
    name = model or ((mres.data.get("ids") or [None])[0])
    if not name:
        results.append(Result("request", "fail", "no model name: /v1/models listed none and --model was not given"))
        return results
    try:
        requests = {c.name: contract.build_request(name, c.state, c.questions) for c in cases}
    except contract.ContractError as exc:
        raise SpeechCheckError(f"request contract: {exc}") from None

    answers: dict[str, dict] = {}                         # case name -> the view of its answer
    for i, c in enumerate(cases):
        try:
            status, body = post_decision(host, port, requests[c.name], timeout)
        except _Failed as exc:
            results.append(Result("request", "fail", f"POST /v1/systemone ({c.name}): {exc}"))
            return results
        if status != 200:
            what, sentence = classify_failure(status, body)
            if i == 0 and what == "architecture" and expect_501:
                results.append(Result("architecture", "pass", "HTTP 501 as expected: this architecture is outside vLLM's table", {"status": 501}))
            else:
                results.append(Result(what, "fail", f"{c.name}: {sentence}", {"status": status}))
            return results
        doc = _parse(body)
        problems, view = contract.validate_response(doc, requests[c.name]) if isinstance(doc, dict) else ([f"the answer is not usable JSON: {doc}"], {})
        results.append(Result(f"contract {c.name}", "fail" if problems else "pass",
                              "; ".join(problems[:6]) if problems else f"{len(view)} questions answered; probabilities sum to 1 and labels match",
                              {"extras": sorted({e for v in view.values() for e in v["extras"]}), "reports_logprobs": any(v["logprobs"] for v in view.values())}))
        masses = {q: v["label_mass"] for q, v in view.items() if v["label_mass"] is not None}
        low = {q: m for q, m in masses.items() if m < min_mass}
        results.append(Result(f"label mass {c.name}", "fail" if low or len(masses) != len(c.questions) else "pass",
                              (f"label mass below {min_mass:g}: " + ", ".join(f"{q} {m:.3f}" for q, m in low.items())) if low
                              else ("label mass missing for some question" if len(masses) != len(c.questions) else "label mass " + ", ".join(f"{q} {m:.3f}" for q, m in masses.items())),
                              {"label_mass": masses, "min_mass": min_mass}))
        if not problems:
            answers[c.name] = view
        if i == 0 and problems:
            return results                                # nothing later can be judged on an answer that breaks the contract

    first = cases[0]
    if first.name in answers and repeats:
        worst = 0.0
        for _ in range(repeats):
            try:
                status, body = post_decision(host, port, requests[first.name], timeout)
            except _Failed as exc:
                results.append(Result("repeat", "fail", f"repeat request: {exc}"))
                break
            doc = _parse(body) if status == 200 else None
            problems, view = contract.validate_response(doc, requests[first.name]) if isinstance(doc, dict) else (["no usable answer"], {})
            if problems:
                results.append(Result("repeat", "fail", f"a repeat request gave HTTP {status} or an answer that breaks the contract: {'; '.join(problems[:3])}"))
                break
            worst = max(worst, answers_differ(answers[first.name], view))
        else:
            ok = worst <= repeat_tol
            results.append(Result("repeat", "pass" if ok else "fail",
                                  f"{repeats} repeats of {first.name}: largest difference {worst:.3g}, limit {repeat_tol:g}", {"max_difference": worst, "repeat_tol": repeat_tol}))

    if builtin and {"ticket-billing", "ticket-shipping"} <= answers.keys():
        # the label probabilities alone are compared here: label mass is not what tells the two tickets apart
        pa, pb = answers["ticket-billing"]["team"]["probabilities"], answers["ticket-shipping"]["team"]["probabilities"]
        diff = max(abs(pa[k] - pb[k]) for k in pa)
        results.append(Result("state matters", "pass" if diff >= STATE_DIFFERENCE_MIN else "fail",
                              f"billing and shipping tickets differ by {diff:.3f} in the largest label probability, at least {STATE_DIFFERENCE_MIN:g} needed",
                              {"max_label_probability_difference": diff}))

    if reference is not None:
        for c in cases:
            ref = reference.get(c.name)
            if ref is None or c.name not in answers:
                continue
            if not ref:                                    # a library caller can pass what the file reader refuses
                results.append(Result(f"reference {c.name}", "fail", "the reference for this case holds no questions, so nothing was compared"))
                continue
            problems, numbers = compare_to_reference(answers[c.name], ref, max_prob_diff, max_mass_diff)
            results.append(Result(f"reference {c.name}", "fail" if problems else "pass",
                                  "; ".join(problems[:6]) if problems else f"{len(numbers)} questions within {max_prob_diff:g} probability and {max_mass_diff:g} mass of the reference",
                                  {"questions": numbers, "max_prob_diff": max_prob_diff, "max_mass_diff": max_mass_diff}))
        if not any(r.name.startswith("reference ") for r in results):
            results.append(Result("reference", "fail", "the reference file holds none of the cases that ran"))

    if encode is not None:
        # Uniqueness of token ids is a property of one question's label set: labels of different questions are never compared with each other.
        problems, checked = [], 0
        for c in cases:
            for qname, q in c.questions.items():
                if q["type"] != "choice":
                    continue
                checked += 1
                problems += [f"{c.name}/{qname}: {p}" for p in contract.label_token_problems(list(q["criteria"]), encode)]
        results.append(Result("label tokens", "fail" if problems else "pass", "; ".join(problems[:6]) if problems else f"{checked} choice questions have single-token, distinct labels", {"questions": checked}))
    return results


def not_checked(results: list[Result], *, reference_given: bool, tokenizer_given: bool, custom_cases: bool, repeats: int) -> list[str]:
    """What the run did not check, worked out from the results that were recorded and the options, with the reason for each omission."""
    ran = {r.name for r in results}
    stop = next((r for r in results if r.status == "fail"), None)
    expected_501 = any(r.name == "architecture" and r.status == "pass" for r in results)
    ended = ("the run ended early: HTTP 501 was expected" if expected_501 else f"the run ended early at `{stop.name}`" if stop is not None else "the run ended early")
    lines = ["concurrency and decision requests mixed with completions", "cold prefill against prefix-cached prefill (PR 360 saw 1.06 nat on one 382-token prompt)",
             "images and assets", "speed", "the prompt the server renders from a question, so no reference can be proved to share it"]
    if not any(n.startswith("reference") for n in ran):
        lines.insert(0, f"agreement with a CPU reference: {'--reference was given but ' + ended if reference_given else 'no --reference was given'}")
    if "label tokens" not in ran:
        lines.insert(0, f"label tokenization: {'--tokenizer was given but ' + ended if tokenizer_given else 'no --tokenizer was given'}")
    if "repeat" not in ran:
        lines.append("repeatability: " + ("--repeats 0 was given" if repeats == 0 else ended))
    if "state matters" not in ran:
        lines.append("dependence on the state: " + ("--cases replaced the built-in billing and shipping tickets" if custom_cases else ended))
    if not any(r.data.get("reports_logprobs") for r in results):
        lines.append("logprob consistency: the server's answer carries no logprobs, so log(p) + log(label_mass) was not compared with anything")
    return lines


# ---- the command ----------------------------------------------------------------------------------------------------------


def parser(add_help: bool = True) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tt-orchard systemone-check", add_help=add_help,
                                description="check a running server's /v1/systemone (structured decisions): contract, label mass, repeatability, agreement with a reference. "
                                            "The server must be on this machine; the port is required and 8000 and 8100 to 8103 are refused. No device is opened and no lease is needed.")
    p.add_argument("url", help="the server address with its port, for example http://127.0.0.1:20000")
    p.add_argument("--model", help="the model name to send (default: the first id /v1/models lists)")
    p.add_argument("--cases", metavar="FILE", help="JSON file of cases to send instead of the built-in three")
    p.add_argument("--reference", metavar="FILE", help="JSON file of CPU reference label logprobs per case and question")
    p.add_argument("--repeats", type=int, default=DEFAULT_REPEATS, help=f"extra posts of the first case for the repeatability check (default {DEFAULT_REPEATS})")
    p.add_argument("--repeat-tol", type=float, default=DEFAULT_REPEAT_TOL, help="largest difference between repeats (default %(default)g)")
    p.add_argument("--min-mass", type=float, default=DEFAULT_MIN_MASS, help="smallest label mass that passes (default %(default)g)")
    p.add_argument("--max-prob-diff", type=float, default=DEFAULT_MAX_PROB_DIFF, help="largest label-probability difference from the reference (default %(default)g, provisional)")
    p.add_argument("--max-mass-diff", type=float, default=DEFAULT_MAX_MASS_DIFF, help="largest label-mass difference from the reference (default %(default)g, provisional)")
    p.add_argument("--expect-501", action="store_true", help="record a model outside vLLM's table: HTTP 501 passes and the run stops")
    p.add_argument("--tokenizer", metavar="DIR", help="a local tokenizer directory: check each choice label is one token (needs transformers)")
    p.add_argument("--timeout", type=float, default=600.0, help="seconds to wait for each answer (default 600)")
    p.add_argument("--json", action="store_true", help="print JSON")
    return p


def _encoder(path: str):
    """A function from text to token ids, from a local tokenizer directory. Raises SpeechCheckError when it cannot be loaded."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    except Exception as exc:                              # noqa: BLE001  any load failure is a refusal with one line
        raise SpeechCheckError(f"--tokenizer {path}: {type(exc).__name__}") from None
    return lambda text: tok(text, add_special_tokens=False)["input_ids"]


def run(args, out=None) -> int:
    """0 when every check passed, 1 when one failed, 2 (one line on stderr, nothing sent) for a refusal."""
    out = out or sys.stdout
    try:
        cases = load_cases(args.cases) if args.cases else None
        reference = load_reference(args.reference) if args.reference else None
        encode = _encoder(args.tokenizer) if args.tokenizer else None
        results = check(args.url, model=args.model, cases=cases, reference=reference, repeats=args.repeats, repeat_tol=args.repeat_tol, min_mass=args.min_mass,
                        max_prob_diff=args.max_prob_diff, max_mass_diff=args.max_mass_diff, expect_501=args.expect_501, encode=encode, timeout=args.timeout)
    except SpeechCheckError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    passed = all(r.status == "pass" for r in results)
    skipped = not_checked(results, reference_given=reference is not None, tokenizer_given=encode is not None, custom_cases=cases is not None, repeats=args.repeats)
    if args.json:
        print(json.dumps({"url": args.url, "passed": passed, "checks": [r.as_dict() for r in results], "not_checked": skipped,
                          "rule": {"min_mass": args.min_mass, "repeat_tol": args.repeat_tol, "max_prob_diff": args.max_prob_diff, "max_mass_diff": args.max_mass_diff,
                                   "sum_tolerance": contract.SUM_TOLERANCE}}, indent=2), file=out)
        return 0 if passed else 1
    print(f"╔══ systemone-check at {args.url}", file=out)
    for r in results:
        print(f"║  {r.status:<4}  {r.name}: {r.detail}", file=out)
    print("╠══ not checked", file=out)
    for line in skipped:
        print(f"║  {line}", file=out)
    n_pass = sum(r.status == "pass" for r in results)
    print(f"╚══ {n_pass} passed, {len(results) - n_pass} failed", file=out)
    return 0 if passed else 1
