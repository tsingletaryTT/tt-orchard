# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The /v1/systemone request and answer contract (orchard/systemone_contract.py). Pure functions: no server, no chip."""
from __future__ import annotations

import copy
import math

import pytest

from orchard import systemone_contract as c

Q = {"team": {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "money", "shipping": "parcels"}},
     "urgent": {"type": "noul", "instructions": "Urgent?"},
     "tone": {"type": "score", "instructions": "How upset?", "criteria": ["calm", "annoyed", "furious"]}}


def request():
    return c.build_request("m", "a ticket", copy.deepcopy(Q))


def answer(mass=0.9, **over):
    doc = {"answers": {"team": {"choice": "billing", "probabilities": {"billing": 0.75, "shipping": 0.25}},
                       "urgent": {"probabilities": {"true": 0.4, "false": 0.6}},
                       "tone": {"probabilities": {"0": 0.2, "1": 0.3, "2": 0.5}}},
           "diagnostics": {n: {"label_mass": mass, "confidence": 0.5, "argmax_is_label": True} for n in Q}}
    doc.update(over)
    return doc


# ---- request ------------------------------------------------------------------------------------------------------------

def test_a_good_request_is_accepted_and_asks_for_no_thinking():
    assert request()["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.parametrize("edit,fragment", [
    (lambda d: d.update(extra=1), "unknown keys"),
    (lambda d: d.update(model=""), "model"),
    (lambda d: d.pop("state"), "state"),
    (lambda d: d.update(state=5), "state"),
    (lambda d: d.update(questions={}), "questions"),
    (lambda d: d.update(questions={f"q{i}": Q["urgent"] for i in range(c.MAX_QUESTIONS + 1)}), "questions"),
    (lambda d: d["questions"]["team"].update(type="box"), "box"),
    (lambda d: d["questions"]["team"].update(type="rank"), "kinds are"),
    (lambda d: d["questions"]["team"].update(extra=1), "unknown keys"),
    (lambda d: d["questions"]["team"].update(criteria={}), "criteria"),
    (lambda d: d["questions"]["team"].update(criteria={"x" * 65: "d"}), "longer"),
    (lambda d: d["questions"]["tone"].update(criteria=["l"] * 11), "levels"),
    (lambda d: d["questions"]["team"].update(criteria={f"l{i}": "d" for i in range(c.MAX_CHOICE_LABELS + 1)}), "1 to 255 labels"),
    (lambda d: d["questions"]["urgent"].update(criteria={"maybe": "x"}), "true and false"),
    (lambda d: d["questions"]["urgent"].pop("instructions"), "instructions or criteria"),
    (lambda d: d["questions"]["team"].update(instructions="x" * (c.MAX_TEXT_CHARS + 1)), "longer"),
    (lambda d: d.update(state="x" * (c.MAX_STATE_BYTES + 1)), "state"),
    (lambda d: d.update(state=float("nan")), "state"),
    (lambda d: d.update(chat_template_kwargs=[1]), "chat_template_kwargs"),
    (lambda d: d.update(state="bad \x00 byte"), "control"),
])
def test_each_bad_request_is_refused_and_named(edit, fragment):
    d = request()
    edit(d)
    with pytest.raises(c.ContractError, match=fragment):
        c.validate_request(d)


def test_the_whole_request_is_bounded():
    q = {f"q{i}": {"type": "choice", "instructions": "x" * 7000, "criteria": {"a": "y" * 7000}} for i in range(20)}
    with pytest.raises(c.ContractError, match="request is larger"):
        c.validate_request({"model": "m", "state": "s", "questions": q})


# ---- architecture table -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("arch,verdict", [
    ("Qwen3ForCausalLM", c.SERVED), ("Qwen3_5ForCausalLM", c.SERVED), ("Qwen3_5ForConditionalGeneration", c.SERVED),
    ("Gemma4ForCausalLM", c.SERVED), ("Gemma4UnifiedForConditionalGeneration", c.SERVED),
    ("Qwen3MoeForCausalLM", c.HTTP_501), ("OlmoHybridForCausalLM", c.HTTP_501), ("MiniCPM3ForCausalLM", c.HTTP_501),
    ("Qwen3ForCausalLMX", c.HTTP_501), ("qwen3forcausallm", c.HTTP_501),
    ("", c.UNKNOWN), (None, c.UNKNOWN), (7, c.UNKNOWN),
])
def test_architecture_table(arch, verdict):
    assert c.architecture_support(arch) == verdict


def test_support_reads_the_first_architecture_of_a_config_list():
    assert c.architectures_support(["Qwen3_5ForCausalLM", "Other"]) == (c.SERVED, "Qwen3_5ForCausalLM")
    assert c.architectures_support([]) == (c.UNKNOWN, None) and c.architectures_support("Qwen3ForCausalLM") == (c.UNKNOWN, None)
    assert "501" in c.support_note(["OlmoHybridForCausalLM"])
    assert "speculative" in c.support_note(["Qwen3ForCausalLM"], speculative=True)


# ---- answer -------------------------------------------------------------------------------------------------------------

def test_a_good_answer_has_no_problems():
    problems, view = c.validate_response(answer(), request())
    assert problems == [] and view["team"]["label_mass"] == 0.9 and view["team"]["choice"] == "billing"


@pytest.mark.parametrize("edit,fragment", [
    (lambda d: d["answers"]["team"]["probabilities"].update(billing=0.5), "must sum to 1"),
    (lambda d: d["answers"]["team"]["probabilities"].update(billing=1.5, shipping=-0.5), "outside 0 to 1"),
    (lambda d: d["answers"]["team"].update(choice="shipping"), "largest probability"),
    (lambda d: d["answers"]["team"].update(choice="other"), "not one of the labels"),
    (lambda d: d["answers"]["team"]["probabilities"].update(other=0.0), "3 probabilities for 2"),
    (lambda d: d["answers"]["tone"]["probabilities"].pop("2"), "probabilities for 3"),
    (lambda d: d["answers"]["urgent"]["probabilities"].update(true="x"), "not a finite number"),
    (lambda d: d["answers"].pop("tone"), "answers are for"),
    (lambda d: d["diagnostics"].pop("team"), "no diagnostics"),
    (lambda d: d["diagnostics"]["team"].update(label_mass=0.0), "label_mass"),
    (lambda d: d["diagnostics"]["team"].update(label_mass=1.2), "label_mass"),
    (lambda d: d["diagnostics"]["team"].update(label_mass=float("nan")), "label_mass"),
    (lambda d: d["diagnostics"]["team"].update(confidence=2), "confidence"),
    (lambda d: d["diagnostics"]["team"].update(argmax_is_label="yes"), "argmax_is_label"),
    (lambda d: d.pop("diagnostics"), "no `diagnostics`"),
    (lambda d: d["answers"]["team"]["probabilities"].update(shipping=0.25, other=0.0) or d["answers"]["team"]["probabilities"].pop("shipping"), "criteria"),
])
def test_each_bad_answer_is_reported(edit, fragment):
    d = answer()
    edit(d)
    problems, _ = c.validate_response(d, request())
    assert any(fragment in p for p in problems), problems


def test_a_reply_that_is_not_an_object_or_has_no_answers_is_one_problem():
    assert c.validate_response([], request())[0] and c.validate_response({"x": 1}, request())[0] == ["the answer has no `answers` object"]


def test_logprobs_must_equal_log_probability_plus_log_mass():
    d = answer(mass=0.8)
    d["diagnostics"]["team"]["logprobs"] = {"billing": math.log(0.75 * 0.8), "shipping": math.log(0.25 * 0.8)}
    assert c.validate_response(d, request())[0] == []
    d["diagnostics"]["team"]["logprobs"]["billing"] = math.log(0.75)               # forgot the mass
    problems, _ = c.validate_response(d, request())
    assert any("logprob of 'billing'" in p for p in problems)
    d["diagnostics"]["team"]["logprobs"] = {"billing": 0.5, "shipping": -1.0}      # a positive logprob
    assert any("at most 0" in p for p in c.validate_response(d, request())[0])


def test_extra_keys_are_allowed_and_listed():
    d = answer()
    d["answers"]["team"]["note"] = "x"
    d["diagnostics"]["team"]["entropy"] = 0.3
    _, view = c.validate_response(d, request())
    assert view["team"]["extras"] == ["note", "entropy"]


# ---- label tokens -------------------------------------------------------------------------------------------------------

def test_label_tokens_must_be_single_distinct_tokens():
    vocab = {"yes": [1], " yes": [2], "no": [3], " no": [4], "maybe": [5, 6], " maybe": [7], "dup": [3], " dup": [8]}
    probs = c.label_token_problems(["yes", "no"], vocab.__getitem__)
    assert probs == []
    probs = c.label_token_problems(["yes", "maybe"], vocab.__getitem__)
    assert len(probs) == 1 and "'maybe' (bare) is 2 tokens" in probs[0]
    assert any("share token id 3" in p for p in c.label_token_problems(["no", "dup"], vocab.__getitem__))


def test_state_size_is_counted_in_bytes_not_characters():
    with pytest.raises(c.ContractError, match="state is larger"):
        c.validate_request({"model": "m", "state": "é" * 40000, "questions": {"u": Q["urgent"]}})


def test_an_integer_too_large_for_a_float_is_a_problem_and_not_a_crash():
    d = answer()
    d["answers"]["team"]["probabilities"]["billing"] = 10 ** 400
    problems, _ = c.validate_response(d, request())
    assert any("not a finite number" in p for p in problems)
    d = answer()
    d["diagnostics"]["team"]["label_mass"] = 10 ** 400
    assert any("label_mass" in p for p in c.validate_response(d, request())[0])


# ---- Copilot review of PR 908 ---------------------------------------------------------------------------------------------

def test_a_distribution_outside_0_to_1_is_reported_before_any_arithmetic():
    d = answer()
    d["answers"]["team"]["probabilities"] = {"billing": 1e308, "shipping": 1e308}
    problems, _ = c.validate_response(d, request())      # math.fsum would overflow on these two
    assert any("outside 0 to 1" in p for p in problems)


@pytest.mark.parametrize("choice", [[], {}, [1], {"a": 1}, 3, None, True])
def test_a_choice_that_is_not_text_is_a_problem_and_not_a_crash(choice):
    d = answer()
    d["answers"]["team"]["choice"] = choice
    problems, _ = c.validate_response(d, request())
    assert any("choice" in p for p in problems)


@pytest.mark.parametrize("junk", [[], {}, "x", 3, None, [[]], {"a": []}])
def test_junk_in_every_answer_slot_never_raises(junk):
    for path in (("answers", "team"), ("answers", "team", "probabilities"), ("answers", "team", "choice"), ("diagnostics", "team"),
                 ("diagnostics", "team", "label_mass"), ("diagnostics", "team", "confidence"), ("diagnostics", "team", "logprobs"),
                 ("diagnostics", "team", "argmax_is_label"), ("answers",), ("diagnostics",)):
        d = answer()
        node = d
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = junk
        c.validate_response(d, request())
