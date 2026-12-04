#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""One mutation per guard of the /v1/systemone contract and check (issue 878). Each one edits a source file, runs the named tests, and expects a failure.

    python3 scripts/mutations/systemone.py [name ...]

It refuses to start on a dirty working tree (commit first), restores every file in a `finally` and on SIGTERM, and checks that the baseline test
run is green before it reads any row. A row is `RED` when a test failed under the mutation (the guard has a test) and `SURVIVED` when none did.
"""
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
K = "orchard/systemone_contract.py"
C = "orchard/systemone_check.py"
P = "orchard/plan.py"
UK, UC, UP = "tests/test_systemone_contract.py", "tests/test_systemone_check.py", "tests/test_plan.py"

# name: (file, old text, new text, tests to run)
MUTATIONS = {
    "table-drops-qwen3_5": (K, 'SUPPORTED_ARCHITECTURES = ("Qwen3ForCausalLM", "Gemma4*", "Qwen3_5*")', 'SUPPORTED_ARCHITECTURES = ("Qwen3ForCausalLM", "Gemma4*")', UK),
    "table-matches-prefix": (K, "fnmatch.fnmatchcase(architecture, pat)", "architecture.startswith(pat.rstrip('*'))", UK),
    "request-unknown-kind": (K, "    if kind not in QUESTION_KINDS:", "    if False:", UK),
    "request-unknown-keys": (K, "    unknown = sorted(set(doc) - set(REQUEST_KEYS))\n    if unknown:", "    unknown = []\n    if unknown:", UK),
    "request-question-count": (K, "not 1 <= len(questions) <= MAX_QUESTIONS", "not 1 <= len(questions)", UK),
    "request-total-size": (K, "    if total > MAX_REQUEST_BYTES:", "    if False:", UK),
    "request-state-bytes": (K, "    if size > MAX_STATE_BYTES:", "    if False:", UK),
    "request-state-control-chars": (K, "    _state_strings(state)\n    try:", "    try:", UK),
    "request-label-count": (K, "not 1 <= len(crit) <= MAX_CHOICE_LABELS", "not 1 <= len(crit)", UK),
    "request-score-levels": (K, "not 1 <= len(crit) <= MAX_SCORE_LEVELS", "not 1 <= len(crit)", UK),
    "answer-sum": (K, "        if abs(total - 1.0) > SUM_TOLERANCE:", "        if False:", UK),
    "answer-range": (K, "        if bad:\n            problems.append(f\"{name}: probabilities outside", "        if False:\n            problems.append(f\"{name}: probabilities outside", UK),
    "answer-label-count": (K, "        if len(probs) != expected_label_count(q):", "        if False:", UK),
    "answer-labels-match-criteria": (K, "        if want is not None and set(probs) != set(want):", "        if False:", UK),
    "answer-choice-is-argmax": (K, "            elif probs[choice] < top - TIE_TOLERANCE:", "            elif False:", UK),
    "answer-label-mass-range": (K, "        if not _number(mass) or not 0.0 < mass <= MASS_CEILING:", "        if not _number(mass):", UK),
    "answer-diagnostics-required": (K, "        if not isinstance(d, dict):\n            problems.append(f\"{name}: no diagnostics\")", "        if False:\n            problems.append(f\"{name}: no diagnostics\")", UK),
    "answer-questions-match": (K, "    if set(answers) != set(questions):", "    if False:", UK),
    "answer-logprob-equals-log-p-plus-mass": (K, "        if abs(lps[k] - want) > LOGPROB_TOLERANCE:", "        if False:", UK),
    "label-tokens-single": (K, "            if len(toks) != 1:", "            if False:", UK),
    "label-tokens-distinct": (K, "                if toks[0] in seen and seen[toks[0]] != label:", "                if False:", UK),
    "check-501-named": (C, "    if status == 501:\n        return \"architecture\"", "    if False:\n        return \"architecture\"", UC),
    "check-501-stops": (C, "                results.append(Result(what, \"fail\", f\"{c.name}: {sentence}\", {\"status\": status}))\n            return results", "                results.append(Result(what, \"fail\", f\"{c.name}: {sentence}\", {\"status\": status}))\n            pass", UC),
    "check-expect-501-only-on-501": (C, "if i == 0 and what == \"architecture\" and expect_501:", "if i == 0 and expect_501:", UC),
    "check-speculative-named": (C, "    if status == 400 and \"speculative\" in low:", "    if False:", UC),
    "check-missing-logprobs-named": (C, "    if \"no logprobs\" in low or \"logprob_token_ids\" in low:", "    if False:", UC),
    "check-state-matters": (C, "\"pass\" if diff >= STATE_DIFFERENCE_MIN else \"fail\"", "\"pass\"", UC),
    "check-repeat-tolerance": (C, "            ok = worst <= repeat_tol", "            ok = True", UC),
    "check-repeat-compares-masses": (C, "        if a[q][\"label_mass\"] is not None and b[q][\"label_mass\"] is not None:", "        if False:", UC),
    "check-min-mass": (C, "\"fail\" if low or len(masses) != len(c.questions) else \"pass\"", "\"fail\" if len(masses) != len(c.questions) else \"pass\"", UC),
    "check-missing-mass": (C, "\"fail\" if low or len(masses) != len(c.questions) else \"pass\"", "\"fail\" if low else \"pass\"", UC),
    "check-contract-stops-run": (C, "        if i == 0 and problems:\n            return results", "        if False:\n            return results", UC),
    "check-reference-top-label": (C, "        if not same_top:", "        if False:", UC),
    "check-reference-prob-limit": (C, "        if diff > max_prob_diff:", "        if False:", UC),
    "check-reference-mass-limit": (C, "        if mdiff > max_mass_diff:", "        if False:", UC),
    "check-reference-must-match-a-case": (C, "        if not any(r.name.startswith(\"reference \") for r in results):", "        if False:", UC),
    "check-reference-arithmetic": (C, "    return {k: v / norm for k, v in exps.items()}, math.exp(top) * norm", "    return {k: v / norm for k, v in exps.items()}, norm", UC),
    "check-not-checked-logprobs": (C, "    if not reports_logprobs:", "    if False:", UC),
    "check-reference-empty-case-file": (C, '        if not qs:\n            raise SpeechCheckError(f"--reference: case', '        if False:\n            raise SpeechCheckError(f"--reference: case', UC),
    "check-reference-empty-case-library": (C, "            if not ref:                                    # a library caller", "            if False:                                    # a library caller", UC),
    "check-timeout-bound": (C, "    timeout = _check_timeout(timeout)\n", "", UC),
    "check-reference-schema-type": (C, 'if type(doc.get("schema")) is not int or doc["schema"] != 1 or', 'if doc.get("schema") != 1 or', UC),
    "answer-no-arithmetic-out-of-range": (K, "            continue                                        # no arithmetic on an out-of-range", "            pass                                        # no arithmetic on an out-of-range", UK),
    "answer-choice-is-text": (K, "            if not isinstance(choice, str) or choice not in probs:", "            if choice not in probs:", UK),
    "plan-config-link-resolved": (P, "    target = safeio.resolved_inside(Path(snapshot) / \"config.json\", snapshot)", "    target = str(Path(snapshot) / \"config.json\")", UP),
    "plan-config-link-stays-inside": (P, "    target = safeio.resolved_inside(Path(snapshot) / \"config.json\", snapshot)", "    target = safeio.resolved(Path(snapshot) / \"config.json\")", UP),
    "check-reference-one-label": (C, "or not 1 <= len(lps) <= contract.MAX_CHOICE_LABELS", "or not 2 <= len(lps) <= contract.MAX_CHOICE_LABELS", UC),
    "check-reference-empty-labels": (C, "or not 1 <= len(lps) <= contract.MAX_CHOICE_LABELS", "or not 0 <= len(lps) <= contract.MAX_CHOICE_LABELS", UC),
    "check-reference-ties": (C, "        same_top = bool(top_ref & top_srv)", "        same_top = max(rp, key=rp.get) == max(probs, key=probs.get)", UC),
    "check-label-tokens-pooled": (C, 'contract.label_token_problems(list(q["criteria"]), encode)', 'contract.label_token_problems(sorted({k for c2 in cases for q2 in c2.questions.values() if q2["type"] == "choice" for k in q2["criteria"]}), encode)', UC),
    "check-not-checked-reference-from-option": (C, '    if not any(n.startswith("reference") for n in ran):', '    if not reference_given:', UC),
    "check-not-checked-tokenizer-from-option": (C, '    if "label tokens" not in ran:', '    if not tokenizer_given:', UC),
    "check-not-checked-repeat": (C, '    if "repeat" not in ran:', '    if False:', UC),
    "check-not-checked-state": (C, '    if "state matters" not in ran:', '    if False:', UC),
    "check-not-checked-expected-501-reason": (C, 'if expected_501 else f"the run ended early at', 'if False else f"the run ended early at', UC),
    "check-option-bounds": (C, "        if not contract._number(val) or val < 0:", "        if False:", UC),
    "plan-systemone-verdict": (P, "    verdict, arch = systemone_contract.architectures_support(archs)", "    verdict, arch = 'served', None", UP),
}


def run_tests(tests: str) -> bool:
    """True when the tests pass."""
    p = subprocess.run([sys.executable, "-m", "pytest", *tests.split(), "-q", "-x", "-p", "no:cacheprovider"], cwd=ROOT, capture_output=True, text=True)
    return p.returncode == 0


def main(names: list[str]) -> int:
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if dirty:
        print("the working tree is not clean; commit first", file=sys.stderr)
        return 2
    chosen = names or list(MUTATIONS)
    unknown = [n for n in chosen if n not in MUTATIONS]
    if unknown:
        print(f"unknown mutations: {unknown}", file=sys.stderr)
        return 2
    originals: dict[Path, str] = {}

    def restore(*_):
        for path, text in originals.items():
            path.write_text(text)
        originals.clear()

    def on_term(signum, frame):
        restore()
        sys.exit(130)

    signal.signal(signal.SIGTERM, on_term)
    try:
        if not run_tests(" ".join(sorted({m[3] for m in MUTATIONS.values()}))):
            print("the baseline is not green; no row is read", file=sys.stderr)
            return 2
        survived = 0
        for name in chosen:
            rel, old, new, tests = MUTATIONS[name]
            path = ROOT / rel
            text = path.read_text()
            if text.count(old) != 1:
                print(f"{name:42} STALE   (the old text occurs {text.count(old)} times)")
                survived += 1
                continue
            originals[path] = text
            path.write_text(text.replace(old, new))
            green = run_tests(tests)
            restore()
            print(f"{name:42} {'SURVIVED' if green else 'RED'}")
            survived += green
        return 1 if survived else 0
    finally:
        restore()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
