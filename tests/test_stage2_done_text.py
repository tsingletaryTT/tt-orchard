# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The stage 2 task text opens with what finished looks like (issue 859).

In the Hy4-flash trial a model wrote its port at turn 14 and then spent 46 turns on 24 file writes and 30 shell calls without giving a final
answer, and the stage escalated. In another attempt the model read for 12 turns before it wrote. It made no tool-call mistakes and used the stage
tools: it had not been told what done looks like.

The opening paragraph names the command, the line that command prints when it passes, what does not count, the turn budget, a plain sentence
before each shell call, and a notes file. One correction to the issue's wording: `last-check` shows the run from before the step, and a write does
not run the check again, so a clean `last-check` cannot be the sign that the current port is done. The sign is the line `gate-check` prints; the
supervisor's own check runs after the model replies with no tool call.

These tests tie the text to what the tools print and to the limits the agent really has, so a change on either side turns one red.
"""
import inspect
from types import SimpleNamespace

import pytest

from orchard import agent, defaults, port_facts, supervisor
from test_armf_precheck import WITH_LINEAR, run_tool, stage


def _opening():
    return port_facts.prepare_note(facts=True, skeleton=True, excerpts=True).split("\n\n")[0]


def test_the_note_opens_with_the_paragraph_that_says_what_finished_looks_like():
    opening = _opening()
    assert opening.startswith("How you know this step is finished.")
    assert "`python3 stages/2/stage_tools.py gate-check`" in opening


def test_the_sign_in_the_text_is_the_line_gate_check_really_prints(tmp_path):
    d = stage(tmp_path, WITH_LINEAR, tools=True)
    done = run_tool(d, "gate-check")
    assert done.returncode == 0
    assert port_facts.DONE_SIGN in done.stdout.splitlines()[0]
    assert f"`{port_facts.DONE_SIGN}`" in _opening()


def test_after_the_sign_the_model_replies_with_no_tool_call_and_the_supervisor_checks_on_the_chips():
    opening = _opening()
    assert "reply with a short summary and no tool call" in opening
    assert "supervisor runs the real check after that" in opening


@pytest.mark.parametrize("not_a_sign", ["a file written", "a command that printed no error", "`gate-check` ending without that line",
                                         "`last-check`"])
def test_the_text_names_what_does_not_count_as_finished(not_a_sign):
    assert not_a_sign in _opening()


def test_last_check_is_not_offered_as_the_sign_because_it_shows_an_older_run():
    opening = _opening()
    assert "`last-check` shows an older run" in opening
    assert "last-check` names no failed check" not in opening


def test_the_turn_budget_in_the_text_is_the_budget_the_agent_step_really_has():
    default = inspect.signature(agent.AgentStep.__init__).parameters["max_turns"].default
    assert default == defaults.AGENT_MAX_TURNS
    assert f"You have {default} model turns in this step" in _opening()
    assert f"within {port_facts.FIRST_VERSION_TURNS} turns" in port_facts.prepare_note(facts=True, skeleton=True)


def test_a_different_budget_given_to_the_note_is_the_one_it_states():
    assert "You have 25 model turns in this step" in port_facts.prepare_note(facts=True, skeleton=True, turns=25)


def test_the_text_asks_for_one_plain_sentence_before_each_shell_call():
    assert "Before each shell command, write one plain sentence that says what it is for." in _opening()


def test_the_text_names_the_notes_file_and_says_a_repair_step_reads_it():
    opening = _opening()
    assert f"`stages/2/{port_facts.NOTES_NAME}`" in opening and "a repair step reads it" in opening


@pytest.mark.parametrize("failure", [{"kind": "numerics", "agreement": 0.5625, "n": 32, "mismatches": 14, "first_mismatch": 0,
                                      "rows": [(0, 100, 7)], "port_sha256": "a" * 64},
                                     {"kind": "port", "op": "prefill"}])
def test_a_repair_step_is_told_to_read_the_notes_file_first(failure):
    text = supervisor.Supervisor._repair_text(SimpleNamespace(), 2, 1, 3, failure, "FAILED: boom")
    assert f"If you kept notes, they are in `stages/2/{port_facts.NOTES_NAME}`: read them first." in text


def test_the_text_keeps_the_rule_that_the_first_version_comes_early():
    note = port_facts.prepare_note(facts=True, skeleton=True)
    assert f"Write your first version of `port_model.py` within {port_facts.FIRST_VERSION_TURNS} turns" in note


# ------------------------------------------------------------------------------------ review of PR 881, round 3: the opening goes first

def test_lift_opening_returns_the_done_paragraph_and_the_rest_of_the_note():
    note = port_facts.prepare_note(facts=True, skeleton=True, excerpts=True)
    opening, rest = port_facts.lift_opening(note)
    assert opening == port_facts.done_text()
    assert rest == note.split("\n\n", 1)[1] and port_facts.DONE_START not in rest


def test_lift_opening_leaves_any_other_note_alone():
    for other in ("Port repair round 1 of 3. Read the notes.", "", None):
        assert port_facts.lift_opening(other) == (None, other)


def test_lift_opening_of_a_note_that_is_only_the_opening_leaves_nothing_behind():
    assert port_facts.lift_opening(port_facts.done_text()) == (port_facts.done_text(), None)


def test_a_note_that_is_not_text_is_left_alone():
    assert port_facts.lift_opening(7) == (None, 7)
