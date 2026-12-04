# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""`tt-orchard systemone-check` (orchard/systemone_check.py) against fake servers on localhost.

Each fake binds port 0 (far from 8000 and 8100 to 8103). The answer shape follows the plugin's own device test (vllm-tt-plugin
tests/tt/test_systemone.py): `answers[NAME]["probabilities"]`, `answers[NAME]["choice"]`, `diagnostics[NAME]["label_mass"]`. The fakes stand for the
servers the check must tell apart: a good one, one that answers 501, one that ignores logprob_token_ids, one whose probabilities drift, and others.
No test needs a chip.
"""
from __future__ import annotations

import io
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from orchard import cli, systemone_check as sc, systemone_contract as contract

LOGITS = {   # case state keyword -> logits over the choice labels (billing, shipping, security)
    "charged": [3.0, 0.0, 0.5], "parcel": [0.0, 3.0, 0.5]}


def softmax(xs):
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    return [v / sum(e) for v in e]


class Fake:
    """`cfg` picks the behaviour; `seen` records every POST body that arrived."""

    def __init__(self, **cfg):
        self.cfg = cfg
        self.seen = []
        self.calls = 0
        fake = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def send(self, code, body=b"", extra=()):
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                for k, v in extra:
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/health":
                    return self.send(200, b"{}")
                if self.path == "/v1/models":
                    return self.send(200, json.dumps({"data": [{"id": "fake/model"}]}).encode())
                self.send(404, b"{}")

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                fake.seen.append(json.loads(body))
                fake.calls += 1
                if self.path != "/v1/systemone":
                    return self.send(404, b"{}")
                if fake.cfg.get("redirect"):
                    return self.send(302, b"", extra=[("Location", "http://127.0.0.1:8000/")])
                if (st := fake.cfg.get("status")):
                    return self.send(st, fake.cfg.get("body", b'{"detail": "x"}'))
                raw = fake.cfg.get("raw")
                if raw is not None:
                    return self.send(200, raw)
                self.send(200, json.dumps(fake.answer(fake.seen[-1])).encode())

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def answer(self, req):
        cfg = self.cfg
        state = json.dumps(req["state"])
        key = "charged" if "charged" in state else "parcel" if "parcel" in state else None
        out, diags = {}, {}
        for name, q in req["questions"].items():
            n = contract.expected_label_count(q)
            labels = list(q["criteria"]) if q["type"] == "choice" else (["true", "false"] if q["type"] == "noul" else [str(i) for i in range(n)])
            if cfg.get("ignore") or key is None:
                p = [1.0 / n] * n                                  # one fixed answer whatever the state is
            elif q["type"] == "choice":
                p = softmax((LOGITS[key] + [0.0] * n)[:n])
            else:
                p = softmax([1.0] + [0.0] * (n - 1))
            if cfg.get("jitter"):                                  # a different answer on every call
                p = softmax([math.log(v) + 0.01 * self.calls * (i + 1) for i, v in enumerate(p)])
            if cfg.get("drift"):                                   # probabilities that no longer sum to 1
                p = [v * 0.9 for v in p]
            out[name] = {"probabilities": dict(zip(labels, p))}
            if q["type"] == "choice":
                out[name]["choice"] = labels[max(range(n), key=p.__getitem__)] if not cfg.get("bad_choice") else labels[-1]
            mass = cfg.get("mass", 0.9)
            if cfg.get("mass_jitter"):                             # only the label mass moves between calls
                mass = 0.5 + 0.001 * self.calls
            diags[name] = {"label_mass": mass, "confidence": 0.8, "argmax_is_label": True}
            if cfg.get("logprobs") is not None:
                diags[name]["logprobs"] = {k: math.log(v) + math.log(mass) + cfg["logprobs"] for k, v in zip(labels, p)}
        return {"model": req["model"], "answers": out, "diagnostics": diags}

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def fake():
    made = []

    def make(**cfg):
        made.append(Fake(**cfg))
        return made[-1]
    yield make
    for f in made:
        f.close()


def by_name(results):
    return {r.name: r for r in results}


def failed(results):
    return sorted(r.name for r in results if r.status == "fail")


# ---- a good server ------------------------------------------------------------------------------------------------------

def test_a_good_server_passes_every_check(fake):
    f = fake()
    res = sc.check(f.url)
    assert failed(res) == [], [(r.name, r.detail) for r in res if r.status == "fail"]
    names = {r.name for r in res}
    assert {"health", "models", "contract ticket-billing", "contract gate", "repeat", "state matters", "label mass ticket-shipping"} <= names
    assert all(req["model"] == "fake/model" and req["chat_template_kwargs"] == {"enable_thinking": False} for req in f.seen)
    assert f.calls == 3 + sc.DEFAULT_REPEATS


# ---- HTTP 501 -----------------------------------------------------------------------------------------------------------

def test_http_501_fails_as_architecture_and_stops_the_run(fake):
    f = fake(status=501, body=b'{"detail": "not supported"}')
    res = sc.check(f.url)
    assert failed(res) == ["architecture"] and "Qwen3_5*" in by_name(res)["architecture"].detail
    assert f.calls == 1


def test_expect_501_records_an_unsupported_model_as_a_pass(fake):
    f = fake(status=501)
    res = sc.check(f.url, expect_501=True)
    assert failed(res) == [] and by_name(res)["architecture"].status == "pass"


def test_expect_501_does_not_hide_a_server_that_answers(fake):
    f = fake()
    res = sc.check(f.url, expect_501=True)
    assert not any(r.name == "architecture" for r in res) and failed(res) == []


def test_speculative_decoding_refusal_is_named(fake):
    f = fake(status=400, body=b'{"detail": "Speculative decoding does not support logprob_token_ids"}')
    assert failed(sc.check(f.url)) == ["speculative decoding"]


def test_an_error_about_missing_logprobs_is_named(fake):
    f = fake(status=400, body=b'{"detail": "No logprobs available"}')
    assert failed(sc.check(f.url)) == ["label logprobs"]


def test_another_error_status_is_a_failed_request(fake):
    assert failed(sc.check(fake(status=500).url)) == ["request"]


def test_a_redirect_is_a_failure_and_is_not_followed(fake):
    res = sc.check(fake(redirect=True).url)
    assert failed(res) == ["request"] and "redirect" in by_name(res)["request"].detail


# ---- a server that ignores logprob_token_ids ----------------------------------------------------------------------------

def test_a_server_that_gives_one_fixed_answer_fails_state_matters(fake):
    res = sc.check(fake(ignore=True).url)
    assert failed(res) == ["state matters"], [(r.name, r.detail) for r in res if r.status == "fail"]


def test_a_server_with_no_label_mass_fails(fake):
    res = sc.check(fake(mass=0.0).url)
    assert "contract ticket-billing" in failed(res)


def test_a_low_label_mass_fails_its_own_check(fake):
    res = sc.check(fake(mass=0.2).url)
    assert failed(res) == ["label mass gate", "label mass ticket-billing", "label mass ticket-shipping"]
    assert failed(sc.check(fake(mass=0.2).url, min_mass=0.1)) == []


# ---- drifted probabilities ----------------------------------------------------------------------------------------------

def test_probabilities_that_do_not_sum_to_one_fail_the_contract_and_stop(fake):
    f = fake(drift=True)
    res = sc.check(f.url)
    assert failed(res)[0].startswith("contract") and "sum to" in by_name(res)["contract ticket-billing"].detail
    assert f.calls == 1 and not any(r.name == "repeat" for r in res)


def test_probabilities_that_change_between_calls_fail_repeat(fake):
    res = sc.check(fake(jitter=True).url)
    assert failed(res) == ["repeat"] and "limit" in by_name(res)["repeat"].detail
    assert failed(sc.check(fake(jitter=True).url, repeat_tol=1.0)) == []


def test_repeats_zero_skips_the_repeat_check(fake):
    assert not any(r.name == "repeat" for r in sc.check(fake(jitter=True).url, repeats=0))


def test_a_choice_that_is_not_the_top_label_fails(fake):
    assert "contract ticket-billing" in failed(sc.check(fake(bad_choice=True).url))


def test_logprobs_when_reported_must_match_the_probabilities(fake):
    assert failed(sc.check(fake(logprobs=0.0).url)) == []
    res = sc.check(fake(logprobs=0.5).url)
    assert "contract ticket-billing" in failed(res)


def test_an_answer_that_is_not_json_is_a_contract_failure(fake):
    res = sc.check(fake(raw=b"not json").url)
    assert failed(res) == ["contract ticket-billing", "label mass ticket-billing"]


# ---- reference ----------------------------------------------------------------------------------------------------------

def reference_for(p_billing, mass=0.9):
    """Reference label logprobs that give the server's own probabilities when p_billing is the server's top share."""
    rest = (1 - p_billing)
    probs = {"billing": p_billing, "shipping": rest * 0.7, "security": rest * 0.3}
    return {"team": {k: math.log(v * mass) for k, v in probs.items()}}


def server_billing_probability():
    return softmax(LOGITS["charged"])[0]


def test_a_matching_reference_passes_and_a_far_one_fails(fake):
    p = softmax(LOGITS["charged"])
    labels = ["billing", "shipping", "security"]
    good = {"ticket-billing": {"team": {k: math.log(v * 0.9) for k, v in zip(labels, p)}}}
    res = sc.check(fake().url, reference=good)
    assert failed(res) == [] and by_name(res)["reference ticket-billing"].status == "pass"
    flipped = {"ticket-billing": {"team": {k: math.log(v * 0.9) for k, v in zip(labels, reversed(p))}}}
    r = by_name(sc.check(fake().url, reference=flipped))["reference ticket-billing"]
    assert r.status == "fail" and "top label differs" in r.detail
    off_mass = {"ticket-billing": {"team": {k: math.log(v * 0.4) for k, v in zip(labels, p)}}}
    r = by_name(sc.check(fake().url, reference=off_mass, max_mass_diff=0.1))["reference ticket-billing"]
    assert r.status == "fail" and "label mass differs" in r.detail
    assert by_name(sc.check(fake().url, reference=off_mass, max_mass_diff=0.6))["reference ticket-billing"].status == "pass"


def test_a_reference_for_no_running_case_fails(fake):
    res = sc.check(fake().url, reference={"other": {"team": {"a": -1.0, "b": -2.0}}})
    assert failed(res) == ["reference"]


def test_probability_difference_limit(fake):
    p = softmax(LOGITS["charged"])
    labels = ["billing", "shipping", "security"]
    nearly = [p[0] - 0.2, p[1] + 0.1, p[2] + 0.1]
    ref = {"ticket-billing": {"team": {k: math.log(v * 0.9) for k, v in zip(labels, nearly)}}}
    assert by_name(sc.check(fake().url, reference=ref, max_prob_diff=0.1))["reference ticket-billing"].status == "fail"
    assert by_name(sc.check(fake().url, reference=ref, max_prob_diff=0.3))["reference ticket-billing"].status == "pass"


def test_reference_arithmetic():
    probs, mass = sc.reference_probabilities({"a": math.log(0.3), "b": math.log(0.1)})
    assert probs["a"] == pytest.approx(0.75) and probs["b"] == pytest.approx(0.25) and mass == pytest.approx(0.4)


# ---- inputs -------------------------------------------------------------------------------------------------------------

def test_label_token_check_uses_the_given_encoder(fake):
    vocab = {"billing": [1], " billing": [2], "shipping": [3], " shipping": [4], "security": [5, 6], " security": [7], "answer": [8], " answer": [9],
             "retrieve": [10], " retrieve": [11], "stop": [12], " stop": [13]}
    res = sc.check(fake().url, encode=vocab.__getitem__)
    r = by_name(res)["label tokens"]
    assert r.status == "fail" and "security" in r.detail


def test_cases_file_is_validated(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"cases": [{"name": "a", "state": "s", "questions": {"q": {"type": "box", "instructions": "x"}}}]}))
    with pytest.raises(sc.SpeechCheckError, match="box"):
        sc.load_cases(str(p))
    p.write_text(json.dumps({"cases": [{"name": "a", "state": "s", "questions": {"q": {"type": "noul", "instructions": "x"}}},
                                        {"name": "a", "state": "s", "questions": {"q": {"type": "noul", "instructions": "x"}}}]}))
    with pytest.raises(sc.SpeechCheckError, match="repeated"):
        sc.load_cases(str(p))
    p.write_text(json.dumps({"cases": [{"name": "a", "state": "s", "questions": {"q": {"type": "noul", "instructions": "x"}}}]}))
    assert [c.name for c in sc.load_cases(str(p))] == ["a"]
    with pytest.raises(sc.SpeechCheckError):
        sc.load_cases(str(tmp_path / "missing.json"))


def test_reference_file_is_validated(tmp_path):
    p = tmp_path / "r.json"
    for bad in ({"schema": 2, "source": "s", "cases": {}}, {"schema": 1, "cases": {}},
                {"schema": 1, "source": "s", "cases": {"c": {"q": {"a": 0.5, "b": -1.0}}}},
                {"schema": 1, "source": "s", "cases": {"c": {"q": {}}}}):
        p.write_text(json.dumps(bad))
        with pytest.raises(sc.SpeechCheckError):
            sc.load_reference(str(p))
    p.write_text(json.dumps({"schema": 1, "source": "s", "cases": {"c": {"q": {"a": -1.0, "b": -2.0}}}}))
    assert sc.load_reference(str(p)) == {"c": {"q": {"a": -1.0, "b": -2.0}}}
    p.write_text(json.dumps({"schema": 1, "source": "s", "cases": {"c": {"q": {"only": -0.5}}}}))     # a one-label choice or one-level score is a valid question
    assert sc.load_reference(str(p)) == {"c": {"q": {"only": -0.5}}}


@pytest.mark.parametrize("url", ["http://127.0.0.1:8000", "http://127.0.0.1:8101", "http://127.0.0.1", "http://example.com:9000", "https://127.0.0.1:9000"])
def test_addresses_speech_check_refuses_are_refused_before_anything_is_sent(url):
    with pytest.raises(sc.SpeechCheckError):
        sc.check(url)


def test_bad_options_are_refused(fake):
    f = fake()
    for kw in ({"repeats": -1}, {"repeats": 99}, {"repeat_tol": -1.0}, {"min_mass": float("nan")}):
        with pytest.raises(sc.SpeechCheckError):
            sc.check(f.url, **kw)
    assert f.calls == 0


# ---- the command --------------------------------------------------------------------------------------------------------

def test_command_prints_checks_and_the_not_checked_list_and_exits_by_result(fake):
    args = sc.parser().parse_args([fake().url])
    out = io.StringIO()
    assert sc.run(args, out) == 0
    text = out.getvalue()
    assert "systemone-check at" in text and "not checked" in text and "no --reference was given" in text and "no --tokenizer was given" in text
    assert "carries no logprobs" in text
    args = sc.parser().parse_args([fake(status=501).url])
    assert sc.run(args, io.StringIO()) == 1


def test_command_json_and_refusal_exit_code(fake, capsys):
    out = io.StringIO()
    assert sc.run(sc.parser().parse_args([fake().url, "--json"]), out) == 0
    doc = json.loads(out.getvalue())
    assert doc["passed"] is True and doc["rule"]["sum_tolerance"] == contract.SUM_TOLERANCE and doc["not_checked"]
    assert sc.run(sc.parser().parse_args(["http://127.0.0.1:8000"]), io.StringIO()) == 2
    assert "8000" in capsys.readouterr().err


def test_reported_logprobs_remove_the_not_checked_line(fake):
    out = io.StringIO()
    sc.run(sc.parser().parse_args([fake(logprobs=0.0).url]), out)
    assert "carries no logprobs" not in out.getvalue()


def test_the_subcommand_is_registered():
    import subprocess, sys
    p = subprocess.run([sys.executable, "-m", "orchard.cli", "systemone-check", "--help"], capture_output=True, text=True)
    assert p.returncode == 0 and "--expect-501" in p.stdout


def test_expect_501_does_not_excuse_other_errors(fake):
    for st in (400, 500):
        assert failed(sc.check(fake(status=st).url, expect_501=True)) == ["request"]


def test_a_label_mass_that_moves_between_calls_fails_repeat(fake):
    assert failed(sc.check(fake(mass_jitter=True).url)) == ["repeat"]


# ---- Copilot review of PR 908 ---------------------------------------------------------------------------------------------

def test_a_reference_case_with_no_questions_is_refused_by_the_file_reader(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"schema": 1, "source": "s", "cases": {"ticket-billing": {}}}))
    with pytest.raises(sc.SpeechCheckError, match="at least one question"):
        sc.load_reference(str(p))


def test_a_reference_that_compares_nothing_does_not_pass(fake):
    # check() is also a library entry point: an empty per-case reference must fail there, not pass with zero comparisons
    res = sc.check(fake().url, reference={"ticket-billing": {}})
    r = by_name(res)["reference ticket-billing"]
    assert r.status == "fail" and "no questions" in r.detail


def test_a_reference_for_a_question_the_case_lacks_fails(fake):
    res = sc.check(fake().url, reference={"ticket-billing": {"nope": {"a": -1.0, "b": -2.0}}})
    assert by_name(res)["reference ticket-billing"].status == "fail"


@pytest.mark.parametrize("bad", [-1.0, 0.0, float("nan"), float("inf"), 86401.0, True, "5"])
def test_timeout_is_bounded_before_anything_is_sent(fake, bad):
    f = fake()
    with pytest.raises(sc.SpeechCheckError, match="--timeout"):
        sc.check(f.url, timeout=bad)
    assert f.calls == 0


def test_the_command_exits_2_for_a_bad_timeout(fake, capsys):
    f = fake()
    for t in ("-1", "nan", "inf", "0", "86401"):
        assert sc.run(sc.parser().parse_args([f.url, "--timeout", t]), io.StringIO()) == 2
    assert f.calls == 0 and "--timeout" in capsys.readouterr().err


def test_a_reference_schema_of_true_is_refused(tmp_path):
    p = tmp_path / "r.json"
    p.write_text('{"schema": true, "source": "s", "cases": {"c": {"q": {"a": -1.0, "b": -2.0}}}}')
    with pytest.raises(sc.SpeechCheckError):
        sc.load_reference(str(p))


def test_a_one_label_reference_compares(fake):
    assert contract.validate_request({"model": "m", "state": "s", "questions": {"q": {"type": "choice", "instructions": "x", "criteria": {"only": ""}}}})
    probs, mass = sc.reference_probabilities({"only": math.log(0.6)})
    assert probs == {"only": 1.0} and mass == pytest.approx(0.6)


def test_tied_top_labels_compare_the_same_in_either_key_order():
    view = {"q": {"probabilities": {"billing": 0.5, "shipping": 0.5}, "label_mass": 0.9}}
    for order in (("billing", "shipping"), ("shipping", "billing")):
        ref = {"q": {k: math.log(0.45) for k in order}}
        problems, numbers = sc.compare_to_reference(view, ref, 0.3, 0.3)
        assert problems == [] and numbers["q"]["top_agrees"] is True
    # a real disagreement still fails
    view2 = {"q": {"probabilities": {"billing": 0.9, "shipping": 0.1}, "label_mass": 0.9}}
    problems, _ = sc.compare_to_reference(view2, {"q": {"billing": math.log(0.1), "shipping": math.log(0.8)}}, 0.99, 0.99)
    assert any("top label differs" in p for p in problems)
    problems, _ = sc.compare_to_reference(view2, {"q": {"billing": math.log(0.45), "shipping": math.log(0.45)}}, 0.9, 0.9)
    assert problems == []                     # the server's single top label is one of the reference's tied labels


# ---- Copilot review of PR 908, round 3 --------------------------------------------------------------------------------------

def test_token_ids_are_unique_within_a_question_and_not_across_questions(fake, tmp_path):
    """yes/no and YES/NO map to the same ids under a case-normalising tokenizer; they are two questions, so that is fine."""
    cases = [sc.Case("c", "s", {"a": {"type": "choice", "instructions": "x", "criteria": {"yes": "", "no": ""}},
                                "b": {"type": "choice", "instructions": "y", "criteria": {"YES": "", "NO": ""}}})]
    enc = lambda t: [{"yes": 1, "no": 2}[t.strip().lower()]]
    r = by_name(sc.check(fake().url, cases=cases, encode=enc, repeats=0))["label tokens"]
    assert r.status == "pass", r.detail
    # within one question the same collision is still a failure
    bad = [sc.Case("c", "s", {"a": {"type": "choice", "instructions": "x", "criteria": {"yes": "", "YES": ""}}})]
    r = by_name(sc.check(fake().url, cases=bad, encode=enc, repeats=0))["label tokens"]
    assert r.status == "fail" and "share token id" in r.detail and "c/a" in r.detail


def run_text(argv):
    out = io.StringIO()
    code = sc.run(sc.parser().parse_args(argv), out)
    return code, out.getvalue()


def test_an_expected_501_still_lists_reference_and_tokenizer_as_not_checked(fake, tmp_path):
    ref = tmp_path / "r.json"
    ref.write_text(json.dumps({"schema": 1, "source": "s", "cases": {"ticket-billing": {"team": {"a": -1.0, "b": -2.0}}}}))
    code, text = run_text([fake(status=501).url, "--expect-501", "--reference", str(ref), "--json"])
    doc = json.loads(text)
    lines = " | ".join(doc["not_checked"])
    assert code == 0 and "--reference was given but the run ended early: HTTP 501 was expected" in lines
    assert "dependence on the state: the run ended early" in lines and "repeatability: the run ended early" in lines


def test_a_run_that_stopped_names_the_failing_check(fake):
    code, text = run_text([fake(status=400, body=b'{"detail": "No logprobs available"}').url, "--json"])
    assert code == 1 and "ended early at `label logprobs`" in " | ".join(json.loads(text)["not_checked"])


def test_custom_cases_and_zero_repeats_are_disclosed(fake, tmp_path):
    cf = tmp_path / "c.json"
    cf.write_text(json.dumps({"cases": [{"name": "a", "state": "s", "questions": {"q": {"type": "noul", "instructions": "x"}}}]}))
    code, text = run_text([fake().url, "--cases", str(cf), "--repeats", "0", "--json"])
    lines = " | ".join(json.loads(text)["not_checked"])
    assert "--cases replaced the built-in billing and shipping tickets" in lines and "--repeats 0 was given" in lines


def test_a_full_default_run_discloses_neither(fake):
    code, text = run_text([fake().url, "--json"])
    lines = " | ".join(json.loads(text)["not_checked"])
    assert code == 0 and "repeatability" not in lines and "dependence on the state" not in lines


def test_tokenizer_and_reference_that_ran_leave_the_not_checked_list(fake):
    results = sc.check(fake().url, encode=lambda t: [abs(hash(t.strip())) % 1000 + 5], repeats=0)
    lines = " | ".join(sc.not_checked(results, reference_given=False, tokenizer_given=True, custom_cases=False, repeats=0))
    assert "label tokenization" not in lines and "--repeats 0 was given" in lines


def test_a_tokenizer_given_to_a_run_that_ended_early_is_listed_with_the_reason(fake):
    results = sc.check(fake(status=501).url, expect_501=True, encode=lambda t: [1])
    lines = " | ".join(sc.not_checked(results, reference_given=False, tokenizer_given=True, custom_cases=False, repeats=2))
    assert "label tokenization: --tokenizer was given but the run ended early: HTTP 501 was expected" in lines
