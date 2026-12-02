# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Replay a recorded stage's coder steps against a server and report the share of prompt tokens it served from its prefix cache (issue 888).

A run log row holds the messages added since the row before it, and the reply separately. Only the first row of a conversation, or the first
after a restart, holds the whole prompt. Replaying a row's `sent` alone would send a lone tool message, so the replay rebuilds each request.
"""
import json

import pytest

from fake_model import FakeModel, final
from orchard import cache_replay as cr

SYS = {"role": "system", "content": "rules"}
USER = {"role": "user", "content": "task"}


def tool(i):
    return {"role": "tool", "tool_call_id": f"c{i}", "content": f"result {i}"}


def reply(i):
    return {"role": "assistant", "content": f"step {i}"}


def row(turn, sent, received, **more):
    return {"turn": turn, "sent": sent, "received": received, "finish_reason": "stop", **more}


LOG = [row(1, [SYS, USER], reply(1)), row(2, [tool(1)], reply(2)), row(3, [tool(2)], reply(3))]


def test_each_request_holds_the_whole_conversation_so_far():
    reqs = cr.rebuild_requests(LOG)
    assert [len(r) for r in reqs] == [2, 4, 6]
    assert reqs[2] == [SYS, USER, reply(1), tool(1), reply(2), tool(2)]


def test_a_row_that_starts_with_a_system_message_starts_the_conversation_again():
    # The agent logs a replacement conversation from its start after a restart (orchard/agent.py, `_restart_fresh`).
    log = LOG + [row(4, [SYS, {"role": "user", "content": "fresh"}], reply(4)), row(5, [tool(4)], reply(5))]
    reqs = cr.rebuild_requests(log)
    assert reqs[3] == [SYS, {"role": "user", "content": "fresh"}]
    assert reqs[4] == [SYS, {"role": "user", "content": "fresh"}, reply(4), tool(4)]


def test_a_reply_that_the_loop_did_not_keep_is_not_added_to_the_conversation():
    # An empty or truncated reply is logged but never appended (`bad` in the agent loop); the next row's sent then holds the nudge.
    log = [row(1, [SYS, USER], {"role": "assistant", "content": ""}, finish_reason="length"),
           row(2, [{"role": "user", "content": "nudge"}], reply(2))]
    assert cr.rebuild_requests(log)[1] == [SYS, USER, {"role": "user", "content": "nudge"}]


def test_lines_that_are_not_turn_records_are_skipped():
    text = "\n".join(["not json", json.dumps({"turn": "x"}), json.dumps(LOG[0]), json.dumps([1, 2])])
    assert len(cr.read_rows(text)) == 1


def test_the_share_is_cached_over_prompt_and_null_when_nothing_was_reported():
    s = cr.summarize([{"prompt_tokens": 100, "cached_tokens": 0}, {"prompt_tokens": 300, "cached_tokens": 200}])
    assert s == {"requests": 2, "prompt_tokens": 400, "cached_tokens": 200, "share": 0.5, "reported": 2}
    n = cr.summarize([{"prompt_tokens": 100, "cached_tokens": None}])
    assert n["cached_tokens"] is None and n["share"] is None and n["reported"] == 0


def test_requests_that_reported_no_count_stay_out_of_the_share():
    s = cr.summarize([{"prompt_tokens": 100, "cached_tokens": None}, {"prompt_tokens": 300, "cached_tokens": 150}])
    assert s["share"] == 0.5 and s["prompt_tokens"] == 300 and s["reported"] == 1


def test_replay_sends_the_rebuilt_requests_in_order_with_one_output_token(tmp_path):
    seen = []

    def script(request):
        seen.append(request)
        return {**final("x"), "cached_tokens": 10 * len(seen)}

    with FakeModel(script) as fm:
        res = cr.replay(fm.endpoint, "fake", LOG)
    assert [len(r["messages"]) for r in seen] == [2, 4, 6]
    assert all(r["max_tokens"] == 1 and r["temperature"] == 0 and r["stream"] is False for r in seen)
    assert all(r["tools"] for r in seen), "the tool definitions are part of the prompt and sit near its start"
    assert [r["cached_tokens"] for r in res] == [10, 20, 30]


def test_a_failed_request_is_recorded_and_the_replay_goes_on():
    def script(request):
        return 500 if len(request["messages"]) == 4 else final("x")

    with FakeModel(script) as fm:
        res = cr.replay(fm.endpoint, "fake", LOG)
    assert [r["error"] is None for r in res] == [True, False, True]


def test_request_extra_fields_are_added_to_every_request():
    seen = []
    with FakeModel(lambda r: (seen.append(r), final("x"))[1]) as fm:
        cr.replay(fm.endpoint, "fake", LOG[:1], extra={"chat_template_kwargs": {"enable_thinking": False}})
    assert seen[0]["chat_template_kwargs"] == {"enable_thinking": False}


def test_a_reply_cut_off_in_the_middle_of_its_text_is_not_kept_either():
    # finish_reason "length" with text and no tool call is a "truncated" reply in the agent loop: logged, not appended.
    log = [row(1, [SYS, USER], {"role": "assistant", "content": "I will start by"}, finish_reason="length"),
           row(2, [{"role": "user", "content": "nudge"}], reply(2))]
    assert cr.rebuild_requests(log)[1] == [SYS, USER, {"role": "user", "content": "nudge"}]


# ---- the log named on the command line is read through safeio ----------------------------------------------------

def run_main(tmp_path, *paths, extra=()):
    return cr.main(["--endpoint", "http://127.0.0.1:9/v1", "--model", "m", "--logs", *map(str, paths), *extra])


def test_a_log_that_is_a_link_is_refused_not_followed(tmp_path, capsys):
    real = tmp_path / "real.jsonl"
    real.write_text(json.dumps(LOG[0]) + "\n")
    link = tmp_path / "link.jsonl"
    link.symlink_to(real)
    assert run_main(tmp_path, link) == 2
    assert "cannot read" in capsys.readouterr().err


def test_a_log_that_is_a_directory_or_a_fifo_is_refused_without_blocking(tmp_path, capsys):
    import os
    d = tmp_path / "dir.jsonl"
    d.mkdir()
    fifo = tmp_path / "fifo.jsonl"
    os.mkfifo(fifo)
    assert run_main(tmp_path, d) == 2
    assert run_main(tmp_path, fifo) == 2


def test_a_log_over_the_size_cap_is_refused(tmp_path, monkeypatch, capsys):
    big = tmp_path / "big.jsonl"
    big.write_text(json.dumps(LOG[0]) + "\n")
    monkeypatch.setattr(cr, "MAX_LOG_BYTES", 10)
    assert run_main(tmp_path, big) == 2
    assert "cannot read" in capsys.readouterr().err


def test_a_missing_log_is_refused(tmp_path):
    assert run_main(tmp_path, tmp_path / "nope.jsonl") == 2


def test_the_out_file_is_written_whole_and_a_link_at_its_path_is_replaced_not_written_through(tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    out = tmp_path / "out.json"
    out.symlink_to(victim)
    log = tmp_path / "log.jsonl"
    log.write_text(json.dumps(LOG[0]) + "\n")
    with FakeModel(lambda r: final("x")) as fm:
        code = cr.main(["--endpoint", fm.endpoint, "--model", "m", "--logs", str(log), "--out", str(out)])
    assert code == 0 and victim.read_text() == "keep me"
    assert not out.is_symlink() and json.loads(out.read_text())["files"][0]["requests"] == 1


# ---- review of PR 895 ---------------------------------------------------------------------------------------------

def cut_call(i):
    return {"id": f"c{i}", "type": "function", "function": {"name": "write_file", "arguments": '{"path": "a", "content": "half a fi'}}


def whole_call(i):
    return {"id": f"c{i}", "type": "function", "function": {"name": "shell", "arguments": json.dumps({"command": f"ls {i}"})}}


def test_a_reply_cut_off_inside_a_tool_call_keeps_only_the_complete_calls():
    # The agent removes an incomplete call before it appends the reply (orchard/agent.py `call_complete`), and keeps the others.
    capped = {"role": "assistant", "content": "", "tool_calls": [whole_call(1), cut_call(2)]}
    log = [row(1, [SYS, USER], capped, finish_reason="length"), row(2, [tool(1)], reply(2))]
    kept = cr.rebuild_requests(log)[1][2]
    assert kept == {"role": "assistant", "content": "", "tool_calls": [whole_call(1)]}


def test_a_reply_whose_only_tool_call_was_cut_off_is_not_kept():
    capped = {"role": "assistant", "content": "", "tool_calls": [cut_call(1)]}
    log = [row(1, [SYS, USER], capped, finish_reason="length"), row(2, [{"role": "user", "content": "nudge"}], reply(2))]
    assert cr.rebuild_requests(log)[1] == [SYS, USER, {"role": "user", "content": "nudge"}]


def test_a_reply_that_ended_normally_keeps_all_its_calls_even_if_an_argument_is_odd():
    # Only a length stop can cut a call, and the agent filters only then.
    odd = {"role": "assistant", "content": "", "tool_calls": [cut_call(1)]}
    assert cr.rebuild_requests([row(1, [SYS, USER], odd, finish_reason="tool_calls"), row(2, [tool(1)], reply(2))])[1][2]["tool_calls"] == [cut_call(1)]


def test_a_log_that_starts_without_its_system_message_cannot_be_rebuilt_and_is_skipped():
    # A continuation or wrap-up log starts with only the new user message (orchard/agent.py `continue_with`).
    cont = [row(1, [{"role": "user", "content": "wrap up"}], reply(1)), row(2, [tool(1)], reply(2))]
    assert cr.rebuild_requests(cont) == [None, None]
    seen = []
    with FakeModel(lambda r: (seen.append(r), final("x"))[1]) as fm:
        res = cr.replay(fm.endpoint, "fake", cont)
    assert seen == [] and [r["error"] for r in res] == ["no full prompt in the log (a continuation)"] * 2
    assert cr.summarize(res)["requests"] == 0, "a skipped row is not a request"


def test_rows_after_a_system_message_in_a_log_that_began_without_one_are_rebuilt():
    log = [row(1, [{"role": "user", "content": "wrap up"}], reply(1)), row(2, [SYS, USER], reply(2)), row(3, [tool(2)], reply(3))]
    assert [None if r is None else len(r) for r in cr.rebuild_requests(log)] == [None, 2, 4]


def test_a_reply_that_is_valid_json_but_not_an_object_is_an_error_row_and_the_replay_goes_on():
    from orchard.canary import CanaryError

    def http(url, body, timeout):
        if len(body["messages"]) == 4:
            raise CanaryError("returned JSON that is not an object")
        return {"usage": {"prompt_tokens": 10}}

    res = cr.replay("http://x/v1", "m", LOG, http=http)
    assert [r["error"] is None for r in res] == [True, False, True]


def test_a_log_name_with_a_newline_or_escape_cannot_add_lines_to_the_summary(tmp_path, capsys):
    name = "evil\nFAKE LINE\x1b[31m.jsonl"
    log = tmp_path / name
    log.write_text(json.dumps(LOG[0]) + "\n")
    with FakeModel(lambda r: final("x")) as fm:
        code = cr.main(["--endpoint", fm.endpoint, "--model", "m", "--logs", str(log)])
    out = capsys.readouterr().out
    assert code == 0 and "FAKE LINE" in out and "\x1b" not in out
    assert all(not line.startswith("FAKE LINE") for line in out.splitlines())


# ---- review of PR 895, round 2 -------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [7, "x", {"a": 1}, None, [5, "y"]])
def test_a_reply_whose_tool_calls_is_not_a_list_of_objects_does_not_stop_the_rebuild(bad):
    odd = {"role": "assistant", "content": "text", "tool_calls": bad}
    reqs = cr.rebuild_requests([row(1, [SYS, USER], odd), row(2, [tool(1)], reply(2))])
    assert reqs[1][2] == {"role": "assistant", "content": "text"}, "no usable call, so the reply is its text alone"


def test_requests_are_made_one_at_a_time_and_the_rows_are_not_all_held():
    import inspect
    assert inspect.isgenerator(cr.iter_requests(LOG))
    first = next(cr.iter_requests(LOG))
    assert first[1] == [SYS, USER]
    assert cr.rebuild_requests(LOG) == [m for _, m in cr.iter_requests(LOG)]


def test_the_characters_of_a_prompt_include_the_tool_call_arguments_and_names():
    big = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "write_file", "arguments": "x" * 5000}}]}
    got = [(r["turn"], chars) for r, _, _, chars in cr.walk([row(1, [SYS, USER], big), row(2, [tool(1)], reply(2))])]
    assert got[0][1] == len(SYS["content"]) + len(USER["content"])
    assert got[1][1] >= got[0][1] + 5000 + len("write_file")
