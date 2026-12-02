# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Each coder step records how much of its prompt the server took from a prefix cache (issue 888).

A server with a prefix cache reports `usage.prompt_tokens_details.cached_tokens`. The step keeps it in the response event and adds the
totals to the transcript entry of the ledger, so a run log says whether the layout of the prompts earned a hit. A server that reports
nothing leaves the totals null: zero would say "no hit", which is a different statement.
"""
import json

import pytest

from fake_model import FakeModel, call, final, turn
from orchard.agent import AgentStep, Tools, agent_env
from orchard.ledger import Ledger


@pytest.fixture
def run(tmp_path):
    (tmp_path / "run" / "stages" / "0" / "evidence").mkdir(parents=True)
    with Ledger(tmp_path / "run" / "ledger.jsonl") as led:
        yield tmp_path / "run", led


class Control:
    def nudge(self, agent, message): ...
    def escalate(self, agent, stage): ...
    def pause(self, reason, evidence): ...
    def take_nudges(self, agent): return []
    def stop_reason(self): return None


def go(run, script):
    run_dir, ledger = run
    sd = run_dir / "stages" / "0"
    events = []
    with FakeModel(script) as fm:
        s = AgentStep(agent="stage-agent", endpoint=fm.endpoint, model="fake", tools=Tools(run_dir, sd, agent_env(run_dir)),
                      ledger=ledger, stage=0, phase="run", feed=events.append, control=Control(), run_dir=run_dir,
                      evidence_dir=sd / "evidence", log_path=sd / "log" / "run-1.jsonl", clock=lambda: 1000.0)
        s.run("system", "user")
    transcript = [e["data"] for e in ledger.read() if e["event"] == "evidence" and e["data"].get("what") == "transcript"][-1]
    return transcript, [e for e in events if e.kind == "response"], sd / "log" / "run-1.jsonl"


def two_turns(first, second):
    return lambda r: (call("shell", command="echo hi", **{}) | first) if turn(r) == 0 else (final("done") | second)


def test_the_response_event_and_the_transcript_carry_the_cached_tokens(run):
    t, responses, _ = go(run, two_turns({"cached_tokens": 0}, {"cached_tokens": 120}))
    assert [r.cached_tokens for r in responses] == [0, 120]
    # FakeModel reports prompt_tokens = 100 + 10 * len(messages): 2 messages, then 4.
    assert [r.input_tokens for r in responses] == [120, 140]
    assert t["prompt_tokens"] == 260 and t["cached_tokens"] == 120


def test_a_server_that_reports_no_cache_count_leaves_the_totals_null_not_zero(run):
    t, responses, _ = go(run, two_turns({}, {}))
    assert [r.cached_tokens for r in responses] == [None, None]
    assert t["prompt_tokens"] == 260 and t["cached_tokens"] is None


def test_replies_that_report_a_count_are_summed_and_the_others_are_not_counted_as_zero(run):
    t, _, _ = go(run, two_turns({}, {"cached_tokens": 90}))
    assert t["cached_tokens"] == 90


@pytest.mark.parametrize("bad", [True, -5, "120", 1.5, 10**9])
def test_a_count_that_cannot_be_right_is_ignored(run, bad):
    # A bool, a negative number, a string, a fraction, and a count larger than the prompt are the server's mistakes, not measurements.
    t, responses, _ = go(run, two_turns({"cached_tokens": bad}, {}))
    assert responses[0].cached_tokens is None and t["cached_tokens"] is None


def test_the_transcript_log_keeps_the_usage_object_as_the_server_sent_it(run):
    _, _, log = go(run, two_turns({"cached_tokens": 7}, {}))
    first = json.loads(log.read_text().splitlines()[0])
    assert first["usage"]["prompt_tokens_details"] == {"cached_tokens": 7}
