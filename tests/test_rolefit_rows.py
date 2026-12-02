# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The role-fit replay sends each recorded turn's whole prompt (issue 892).

A run-log row holds the messages added since the row before it (orchard/agent.py `_log`), and the reply separately. Only the first row of a
conversation, or the first after a restart, holds the system message and the task. The role-fit test used to send each row's `sent` as the
prompt, so turn 3 of a step reached the candidate as one tool message with nothing before it.
"""
import json

from fake_model import FakeModel, call
from orchard import rolefit

SYSTEM = {"role": "system", "content": "You are the agent for stage 2."}
USER = {"role": "user", "content": "Write the port."}


def tool(i, chars=0):
    return {"role": "tool", "tool_call_id": f"c{i}", "content": f"result {i}" + "x" * chars}


def assistant(i):
    return {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function",
                                                               "function": {"name": "shell", "arguments": json.dumps({"command": f"ls {i}"})}}]}


def row(turn, sent, received, finish="tool_calls"):
    return json.dumps({"turn": turn, "sent": sent, "received": received, "finish_reason": finish, "usage": {}})


def write(tmp_path, lines):
    p = tmp_path / "run-a" / "stages" / "2" / "log" / "prepare-00001.jsonl"
    p.parent.mkdir(parents=True)
    p.write_text("\n".join(lines) + "\n")


def three_rows(chars=0):
    return [row(1, [SYSTEM, USER], assistant(1)), row(2, [tool(1, chars)], assistant(2)), row(3, [tool(2, chars)], assistant(3))]


def test_a_later_turn_holds_the_whole_conversation_before_it(tmp_path):
    write(tmp_path, three_rows())
    turns = rolefit.collect_turns([tmp_path], limit=10)
    assert [len(t.messages) for t in turns] == [2, 4, 6]
    assert turns[2].messages == [SYSTEM, USER, assistant(1), tool(1), assistant(2), tool(2)]


def test_the_size_limit_counts_the_whole_prompt_not_the_new_messages(tmp_path):
    # Each tool result is 20,000 characters, so turn 3's prompt is about 40,000 characters although its own `sent` is one 20,000 character message.
    write(tmp_path, three_rows(chars=20_000))
    assert [t.turn for t in rolefit.collect_turns([tmp_path], limit=10, max_prompt_chars=30_000)] == [1, 2]


def test_a_failure_turn_is_replayed_with_the_conversation_that_led_to_it(tmp_path):
    lines = three_rows() + [row(4, [tool(3)], {"role": "assistant", "content": ""}, finish="length")]
    write(tmp_path, lines)
    fails = rolefit.collect_failures([tmp_path])
    assert [t.turn for t in fails] == [4] and fails[0].messages[0] == SYSTEM and len(fails[0].messages) == 8


def test_the_replay_sends_the_whole_prompt_to_the_candidate(tmp_path):
    write(tmp_path, three_rows())
    turns = rolefit.collect_turns([tmp_path], limit=10)[2:]
    with FakeModel(lambda r: call("shell", command="ls")) as server:
        rolefit.replay(server.endpoint, "fake", turns)
    assert [m["role"] for m in server.requests[0]["messages"]] == ["system", "user", "assistant", "tool", "assistant", "tool"]


# ---- review of PR 895: a log that does not begin with the system message --------------------------------------------

def test_turns_of_a_continuation_log_are_left_out_and_counted(tmp_path):
    # A continuation or wrap-up log starts with the new user message only (orchard/agent.py `continue_with`); its turns have no whole prompt.
    cont = [row(1, [{"role": "user", "content": "wrap up"}], assistant(1)), row(2, [tool(1)], assistant(2))]
    write(tmp_path, cont)
    scan = rolefit.scan_logs([tmp_path])
    assert rolefit.collect_turns([tmp_path], limit=10, scan=scan) == []
    assert scan.summary()["partial_turns_skipped"] == 2
    assert "2 turn(s) of logs that do not begin with the system message" in scan.describe()


def test_a_complete_log_leaves_the_count_at_zero_and_says_nothing(tmp_path):
    write(tmp_path, three_rows())
    scan = rolefit.scan_logs([tmp_path])
    assert scan.summary()["partial_turns_skipped"] == 0 and scan.describe() == ""
