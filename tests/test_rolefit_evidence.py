# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""What a rolefit verdict says it did not check (issue 858), and a thinking-off run that still reasons (issue 856).

A PASS must not rest on the absence of evidence. When no failure turn was replayed the verdict still passes (a model with no recorded
failures is a legitimate case) and now says `failures` was not checked. When a run asked for thinking off and the server kept reasoning,
the run was not an off run, and the verdict says so.
"""
import json

import pytest

from fake_model import FakeModel, call, final
from orchard import rolefit
from hostile_inputs import run_limited
from test_rolefit import log_line, write_log

CANARY = "What is 7 times 6"


def _run(tmp_path, script, *extra, turns=3):
    out = tmp_path / "result.json"
    with FakeModel(script) as server:
        code = rolefit.main(["--endpoint", server.endpoint, "--model", "fake", "--logs", str(tmp_path / "logs"), "--out", str(out),
                             "--turns", str(turns), "--repeats", "1", "--sizes", "128", *extra])
        sent = list(server.requests)
    return code, json.loads(out.read_text()), sent


def _good(request):
    if request["messages"][0]["content"].startswith(CANARY):
        return final("42")
    return call("shell", command="ls")


def _reasons_anyway(request):
    """A server that ignores the Qwen switch: every reply carries reasoning text."""
    reply = _good(request)
    return {**reply, "reasoning_content": "Let me think about this first."}


def _logs(tmp_path, *, failures=False):
    lines = [log_line(i) for i in range(1, 4)]
    if failures:
        # a turn that failed live: cut off at max_tokens with no text and no tool call (the recorded failure `truncated`)
        lines.append(log_line(4, finish="length", reply={"role": "assistant", "content": ""}))
    write_log(tmp_path / "logs", "run-a/stages/1", lines)


# ------------------------------------------------------------------------------------------------- 858: what was not checked

def test_a_pass_with_no_failure_turn_replayed_says_failures_were_not_checked(tmp_path, capsys):
    _logs(tmp_path)
    code, res, _ = _run(tmp_path, _good)
    assert code == 0 and res["verdict"]["passed"] is True
    assert res["verdict"]["not_checked"] == ["failures"]
    assert res["failures"]["not_checked"] is True and res["failures"]["passed"] is True
    assert "PASS (not checked: failures)" in capsys.readouterr().out


def test_a_pass_that_replayed_a_failure_turn_has_nothing_unchecked(tmp_path, capsys):
    _logs(tmp_path, failures=True)
    code, res, _ = _run(tmp_path, _good)
    assert code == 0 and res["verdict"]["not_checked"] == [] and res["failures"]["not_checked"] is False
    out = capsys.readouterr().out
    assert "PASS;" in out and "not checked" not in out


def test_require_failure_replay_turns_an_unchecked_failures_part_into_a_failure(tmp_path):
    _logs(tmp_path)
    code, res, _ = _run(tmp_path, _good, "--require-failure-replay")
    assert code == 1 and res["verdict"]["failed"] == ["failures"] and res["verdict"]["passed"] is False


def test_require_failure_replay_passes_when_a_failure_turn_was_replayed_and_did_not_repeat(tmp_path):
    _logs(tmp_path, failures=True)
    code, res, _ = _run(tmp_path, _good, "--require-failure-replay")
    assert code == 0 and res["verdict"]["failed"] == []


def test_judge_failures_keeps_passed_and_adds_the_flag():
    assert rolefit.judge_failures([]) | {"note": None} == {"passed": True, "replayed": [], "note": None, "not_checked": True}
    again = [{"failed_again": 1}]
    assert rolefit.judge_failures(again)["passed"] is False and rolefit.judge_failures(again)["not_checked"] is False
    assert rolefit.judge_failures([], require=True)["passed"] is False


def test_verdict_without_the_flag_in_its_parts_still_works():
    parts = {"canary": {"passed": True}, "format": {"passed": True}, "failures": {"passed": True}}
    assert rolefit.verdict(parts) == {"passed": True, "failed": [], "not_checked": []}


# ------------------------------------------------------------------------------------- 856: request fields and the thinking check

def test_request_extra_is_added_to_every_request_the_run_sends(tmp_path):
    _logs(tmp_path, failures=True)
    code, res, sent = _run(tmp_path, _good, "--request-extra", '{"reasoning_effort": "no_think"}')
    assert sent and all(r.get("reasoning_effort") == "no_think" for r in sent)
    assert res["request"]["request_extra"] == {"reasoning_effort": "no_think"}


def test_request_extra_cannot_replace_a_field_the_replay_depends_on(tmp_path, capsys):
    _logs(tmp_path)
    for key in ("model", "messages", "tools", "stream", "max_tokens", "temperature", "n"):
        code, _, _ = (None, None, None)
        out = tmp_path / "r.json"
        with FakeModel(_good) as server:
            code = rolefit.main(["--endpoint", server.endpoint, "--model", "fake", "--logs", str(tmp_path / "logs"), "--out", str(out),
                                 "--request-extra", json.dumps({key: 1})])
            assert server.requests == [], key
        assert code == 2 and key in capsys.readouterr().err


@pytest.mark.parametrize("text", ["not json", "[1, 2]", '"x"', "null", "{"])
def test_request_extra_must_be_a_json_object(tmp_path, capsys, text):
    _logs(tmp_path)
    with FakeModel(_good) as server:
        code = rolefit.main(["--endpoint", server.endpoint, "--model", "fake", "--logs", str(tmp_path / "logs"),
                             "--out", str(tmp_path / "r.json"), "--request-extra", text])
        assert server.requests == []
    assert code == 2 and "--request-extra" in capsys.readouterr().err


def test_the_result_records_what_was_sent_to_turn_thinking_off(tmp_path):
    _logs(tmp_path)
    _, res, _ = _run(tmp_path, _good, "--thinking-off", "--request-extra", '{"reasoning_effort": "no_think"}')
    assert res["request"] == {"thinking_off": True, "chat_template_kwargs": {"enable_thinking": False},
                              "request_extra": {"reasoning_effort": "no_think"}}
    _, plain, _ = _run(tmp_path, _good)
    assert plain["request"] == {"thinking_off": False, "chat_template_kwargs": None, "request_extra": None}


def test_a_thinking_off_run_whose_server_still_reasons_is_reported_as_not_off(tmp_path, capsys):
    _logs(tmp_path)
    code, res, _ = _run(tmp_path, _reasons_anyway, "--thinking-off")
    check = res["thinking_off"]
    assert check["asked"] is True and check["honoured"] is False
    assert check["replies_with_reasoning"] == check["replies"] == 3
    assert "thinking-off" in res["verdict"]["not_checked"]
    out = capsys.readouterr().out
    assert "thinking-off not honoured: 3 of 3 replies still hold reasoning" in out


def test_a_thinking_off_run_whose_server_obeys_is_reported_as_off(tmp_path):
    _logs(tmp_path)
    code, res, _ = _run(tmp_path, _good, "--thinking-off")
    assert res["thinking_off"] == {"asked": True, "honoured": True, "replies": 3, "replies_with_reasoning": 0}
    assert "thinking-off" not in res["verdict"]["not_checked"]


def test_a_run_that_did_not_ask_for_thinking_off_is_not_checked_for_it(tmp_path):
    _logs(tmp_path)
    _, res, _ = _run(tmp_path, _reasons_anyway)
    assert res["thinking_off"]["asked"] is False and res["thinking_off"]["honoured"] is None
    assert "thinking-off" not in res["verdict"]["not_checked"]


def test_one_reply_with_reasoning_is_enough_to_say_thinking_off_was_not_honoured(tmp_path):
    _logs(tmp_path)
    seen = {"n": 0}

    def script(request):
        reply = _good(request)
        if request["messages"][0]["content"].startswith(CANARY) or "tools" not in request:
            return reply
        seen["n"] += 1
        return {**reply, "reasoning_content": "hm"} if seen["n"] == 2 else reply
    _, res, _ = _run(tmp_path, script, "--thinking-off")
    assert res["thinking_off"]["honoured"] is False and res["thinking_off"]["replies_with_reasoning"] == 1


def test_a_think_tag_in_the_reply_text_counts_as_reasoning(tmp_path):
    # A server whose reasoning parser is off leaves the thinking inside the content between think tags.
    _logs(tmp_path)

    def script(request):
        if request["messages"][0]["content"].startswith(CANARY):
            return final("42")
        return final("<think>work it out</think>done")
    _, res, _ = _run(tmp_path, script, "--thinking-off")
    assert res["thinking_off"]["honoured"] is False and res["thinking_off"]["replies_with_reasoning"] == 3


def test_a_thinking_off_run_with_no_reply_to_read_says_it_could_not_check(tmp_path, capsys):
    (tmp_path / "logs").mkdir()                       # no logs, so no turn is replayed
    code, res, _ = _run(tmp_path, _good, "--thinking-off")
    assert res["thinking_off"]["honoured"] is None and res["thinking_off"]["replies"] == 0
    assert "thinking-off" in res["verdict"]["not_checked"]
    assert "thinking-off could not be checked: no reply was read" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------ review of PR 881: repeats below one

@pytest.mark.parametrize("count", ["0", "-1"])
def test_a_repeat_count_below_one_is_refused_before_any_request_is_sent(tmp_path, capsys, count):
    # With zero repeats replay_failures sent nothing and still returned a row per failure, so `not_checked` was False and
    # --require-failure-replay could pass on no evidence.
    _logs(tmp_path, failures=True)
    out = tmp_path / "r.json"
    with FakeModel(_good) as server:
        code = rolefit.main(["--endpoint", server.endpoint, "--model", "fake", "--logs", str(tmp_path / "logs"), "--out", str(out),
                             "--repeats", count, "--require-failure-replay"])
        assert server.requests == []
    assert code == 2 and "--repeats" in capsys.readouterr().err and not out.exists()


@pytest.mark.parametrize("count", [0, -3])
def test_replay_failures_refuses_a_repeat_count_below_one_for_library_callers_too(count):
    turn = rolefit.Turn("s", 1, [], {}, "length", 0, "truncated")
    with pytest.raises(ValueError, match="repeats"):
        rolefit.replay_failures("http://127.0.0.1:9/v1", "m", [turn], repeats=count)


def test_a_repeat_count_of_one_is_accepted(tmp_path):
    _logs(tmp_path, failures=True)
    code, res, _ = _run(tmp_path, _good, "--require-failure-replay")        # _run passes --repeats 1
    assert code == 0 and res["failures"]["replayed"][0]["repeats"] == 1


# ------------------------------------------------------------------------------------ review of PR 881, round 2: empty think wrappers

@pytest.mark.parametrize("content", ["<think>\n\n</think>\n\n42", "\n\n</think>\n\n42", "<think></think>42", "<THINK>  </THINK>42",
                                     "<think>\n\n</think>\n\n<think>\n</think>42", "42"])
def test_an_empty_think_wrapper_is_not_reasoning(content):
    # A server with thinking off often still writes an empty wrapper (the repo's own evidence file holds `<think>\n\n</think>`).
    assert rolefit.holds_reasoning({"role": "assistant", "content": content}) is False


@pytest.mark.parametrize("message", [
    {"content": "<think>work it out</think>42"},                           # a closed pair with text
    {"content": "work it out</think>42"},                                  # the opening tag was in the prompt: text before a lone closing tag
    {"content": "<think>work it out and then"},                            # an opening tag that never closes, with text after it
    {"content": "<think>\n\n</think>\n\n<think>real</think>42"},          # an empty pair does not hide a populated one
    {"content": "", "reasoning_content": "work it out"},                   # the reasoning field, vLLM before 0.11
    {"content": "42", "reasoning": "work it out"},                         # the reasoning field, later vLLM
    {"content": "", "tool_calls": [{"id": "c1"}], "reasoning_content": "hm"},
])
def test_populated_reasoning_is_still_detected(message):
    assert rolefit.holds_reasoning({"role": "assistant", **message}) is True


@pytest.mark.parametrize("message", [None, "text", 7, [], {"content": None}, {"content": 5}, {"reasoning_content": "  \n "}])
def test_a_message_that_is_not_a_usable_chat_message_holds_no_reasoning(message):
    assert rolefit.holds_reasoning(message) is False


def test_a_thinking_off_run_whose_server_writes_an_empty_wrapper_is_reported_as_off(tmp_path):
    _logs(tmp_path)

    def script(request):
        if request["messages"][0]["content"].startswith(CANARY):
            return final("42")
        return final("<think>\n\n</think>\n\n42")
    _, res, _ = _run(tmp_path, script, "--thinking-off")
    assert res["thinking_off"]["honoured"] is True and res["thinking_off"]["replies_with_reasoning"] == 0
    assert "thinking-off" not in res["verdict"]["not_checked"]


# ------------------------------------------------------------------------------------ review of PR 881, round 8: time on many think tags

@pytest.mark.parametrize("expression", ["'<think>' * 100000", "'<think>a' * 100000", "'<think></think>' * 50000 + '42'", "'</think>' * 100000",
                                        "'<think>  ' * 80000 + '</think>'", "'x</think>' * 60000"])
def test_a_reply_made_of_many_think_tags_is_judged_in_one_pass(expression):
    # The candidate model is untrusted and the check runs on every replay and every failure retry. A lazy `<think>(.*?)</think>` scanned to the end of
    # the reply for each opening tag with no closer: 112 KB of `<think>` took 10 s, and the time grew with the square of the length. The text is
    # built inside a limited child with a timeout (tests/hostile_inputs.py), so a regression fails here and does not stall the suite.
    import subprocess
    code = f"from orchard import rolefit\nrolefit.holds_reasoning({{'content': {expression}}})\n"
    try:
        done = run_limited(code, timeout=30)
    except subprocess.TimeoutExpired:
        pytest.fail(f"{expression} took longer than 30 s")
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("content, expected", [
    ("<think>a<think>b", True),                 # text between two opening tags, and the second never closes
    ("<think>a<think>", True),                  # text between two opening tags, with nothing after the second
    ("<THINK>work</THINK>42", True),            # the tags match in any letter case
    ("<think><think>", False), ("<think>  <think>  </think>", False), ("</think></think>", False),
    ("a<think></think>", False),                # text before an opening tag is answer text
    ("a<think></think>b", False), ("<think></think><think></think>42", False),
    ("x<think></think>y</think>", True),        # text before a lone closing tag, whatever empty pairs lie between
    ("<think>real</think><think></think>", True), ("<think>\n</think>\n<think>\n", False), ("<think>\n</think>\n<think>go", True),
])
def test_think_tag_edge_cases_are_judged_by_the_text_between_the_tags(content, expected):
    assert rolefit.holds_reasoning({"content": content}) is expected


# ------------------------------------------------------------------------------------ review of PR 881, round 9: a reply that fails after it was read

# The model under test is untrusted. A reply that raised inside `_one` after it arrived (object-valued tool arguments made `json.loads` raise
# TypeError; a malformed tool call raised AttributeError, which `_one` did not catch at all) became an error row, the thinking-off check skipped
# error rows, and a reply that reasoned vanished from its count: three replies with one of them reasoning and failing reported "honoured".

def _tool_call_reply(arguments, **extra):
    return {"role": "assistant", "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "shell", "arguments": arguments}}], **extra}


def _one_row(message):
    turn = rolefit.Turn("s", 1, [{"role": "user", "content": "hi"}], {}, None, 2, None)

    def http(url, body, timeout):
        return {"choices": [{"index": 0, "message": message, "finish_reason": "stop"}], "usage": {"completion_tokens": 5}}
    return rolefit._one("http://127.0.0.1:9/v1", "m", turn, 0.0, http, lambda: 0.0, None)


@pytest.mark.parametrize("arguments, expected", [({"command": "ls"}, "ok"), ('{"command": "ls"}', "ok"), ([1, 2], "bad_arguments"),
                                                 (7, "bad_arguments"), ({"wrong": 1}, "bad_arguments"), ("not json", "bad_arguments"),
                                                 ("", "bad_arguments"), (None, "bad_arguments")])
def test_classify_accepts_object_arguments_as_the_agent_loop_does(arguments, expected):
    # The loop turns anything that is not a string into JSON text (orchard/agent.py), so a server that sends the arguments as an object works
    # in it; the role-fit test must say the same.
    assert rolefit.classify(_tool_call_reply(arguments), "tool_calls") == expected


def test_a_reply_with_object_arguments_is_judged_and_its_reasoning_is_kept():
    row = _one_row(_tool_call_reply({"command": "ls"}, reasoning_content="let me think"))
    assert row["verdict"] == "ok" and row["reasoned"] is True


@pytest.mark.parametrize("tool_calls", [[5], ["x"], [None], [{"function": 3}], [{"function": {"name": "shell", "arguments": object()}}]])
def test_a_malformed_tool_call_is_an_error_row_that_still_says_whether_the_reply_reasoned(tool_calls):
    row = _one_row({"role": "assistant", "content": "", "tool_calls": tool_calls, "reasoning_content": "let me think"})
    assert row["verdict"] in ("error", "unknown_tool", "bad_arguments"), row
    assert row["reasoned"] is True, row


def test_a_reply_that_could_not_be_read_at_all_has_no_reasoning_verdict():
    turn = rolefit.Turn("s", 1, [{"role": "user", "content": "hi"}], {}, None, 2, None)

    def http(url, body, timeout):
        raise OSError("connection refused")
    row = rolefit._one("http://127.0.0.1:9/v1", "m", turn, 0.0, http, lambda: 0.0, None)
    assert row["verdict"] == "error" and row["reasoned"] is None


def test_the_thinking_off_check_counts_an_error_row_that_reasoned_and_skips_one_it_could_not_read():
    rows = [{"verdict": "error", "reasoned": True}, {"verdict": "ok", "reasoned": False}, {"verdict": "ok", "reasoned": False},
            {"verdict": "error", "reasoned": None}]
    assert rolefit.thinking_off_check(True, rows) == {"asked": True, "honoured": False, "replies": 3, "replies_with_reasoning": 1}
    assert rolefit.thinking_off_check(True, [{"verdict": "error", "reasoned": None}])["honoured"] is None


@pytest.mark.parametrize("bad_reply", [_tool_call_reply({"command": "ls"}, reasoning_content="think"),
                                       {"role": "assistant", "content": "", "tool_calls": [5], "reasoning_content": "think"}])
def test_a_thinking_off_run_where_one_reply_reasons_and_fails_is_not_reported_as_honoured(tmp_path, bad_reply):
    _logs(tmp_path)
    seen = {"n": 0}

    def script(request):
        if request["messages"][0]["content"].startswith(CANARY):
            return final("42")
        if "tools" not in request:
            return final("x")
        seen["n"] += 1
        return bad_reply if seen["n"] == 1 else call("shell", command="ls")
    code, res, _ = _run(tmp_path, script, "--thinking-off")
    assert res["thinking_off"]["honoured"] is False and res["thinking_off"]["replies_with_reasoning"] == 1, res["thinking_off"]
    assert "thinking-off" in res["verdict"]["not_checked"]
