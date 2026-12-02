# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Replay recorded coder steps against a server and report how much of each prompt it took from its prefix cache (issue 888).

    python3 -m orchard.cache_replay --endpoint http://127.0.0.1:20000/v1 --model <served id> \\
        --logs stages/2/log/prepare-00126.jsonl stages/2/log/finish-00140.jsonl --out cache.json

A run log row holds the messages added since the row before it and the reply separately (orchard/agent.py `_log`). Only the first row of a
conversation, or the first after a restart, holds the whole prompt. This module rebuilds each request from the rows, sends the requests of
each log file in order with the loop's tool definitions, one output token and temperature 0, and reads `usage.prompt_tokens_details.cached_tokens`
from each answer. Files are replayed in the order given, so the first request of a later file shows whether it reused the earlier file's prompt.

What the numbers are and are not:
- The tool definitions are the ones this checkout sends (`orchard.agent.TOOL_SCHEMAS`), which may differ from the recorded run's. The server
  puts them near the start of the prompt, so a difference lowers the share at every request of a file after the first.
- The replay asks for one output token and does not send the recorded reply as a generation, so the server cached the earlier prompt but not
  the recorded reply. A live loop also caches its own replies, so a live share can be a little higher than this one.
- A server that reports no count gives a null share, which is not zero. Nothing here estimates a count from timing.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from orchard import safeio
from orchard.agent import TOOL_SCHEMAS, cached_tokens_of, call_complete
from orchard.canary import CanaryError, post_json

REQUEST_TIMEOUT_S = 900.0
MAX_LOG_BYTES = 64 * 1024 * 1024        # a run log of a long step is a few megabytes; this bounds a hostile one


def read_rows(text: str) -> list[dict]:
    """The turn records of one run log. A line that is not one (not JSON, or without turn, sent and received) is skipped."""
    rows = []
    for line in text.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("turn"), int) and isinstance(row.get("sent"), list) and isinstance(row.get("received"), dict):
            rows.append(row)
    return rows


def _kept(row: dict) -> dict | None:
    """The message the loop added to the conversation for this row's reply, or None when it added none. Mirrors orchard/agent.py: a reply cut
    off at max_tokens loses the tool calls whose arguments are incomplete (`call_complete`) and keeps the rest; with no call left, a cut-off
    reply and an empty reply are not added."""
    reply = row["received"]
    content = reply.get("content") if isinstance(reply.get("content"), str) else ""
    raw = reply.get("tool_calls")
    calls = [c for c in raw if isinstance(c, dict)] if isinstance(raw, list) else []         # a value from the log: anything can be there
    capped = row.get("finish_reason") == "length"
    if capped and calls:
        calls = [c for c in calls if call_complete(c)]
    if calls:
        return {"role": "assistant", "content": content, "tool_calls": calls}
    if capped or not content.strip():
        return None
    return {"role": "assistant", "content": content}


def message_chars(message) -> int:
    """The characters a message adds to a prompt: its text, and for an assistant message the name and arguments of each tool call (a
    `write_file` call carries a whole generated file there while its text is empty)."""
    if not isinstance(message, dict):
        return 0
    n = len(message["content"]) if isinstance(message.get("content"), str) else 0
    calls = message.get("tool_calls")
    for call in calls if isinstance(calls, list) else []:
        fn = call.get("function") if isinstance(call, dict) and isinstance(call.get("function"), dict) else {}
        args = fn.get("arguments")
        n += len(fn["name"]) if isinstance(fn.get("name"), str) else 0
        n += len(args) if isinstance(args, str) else len(json.dumps(args, default=str)) if args is not None else 0
    return n


def walk(rows: list[dict]):
    """One pass over the rows of a log. Yields (row, conversation, length, chars) for each row: `conversation` is the list of messages of the
    conversation the row belongs to and `length` says how many of them were sent in the row's request (the list is shared by every row of
    the conversation and only grows, so `conversation[:length]` is the request at any later time); `chars` is the request's size from
    `message_chars`. A row whose first message is a system message starts a new conversation. A row before the first such row has no whole
    prompt: a continuation or wrap-up log starts with only the new user message (orchard/agent.py `continue_with`), and the earlier messages are
    in another log. Its conversation is None."""
    conv: list | None = None
    chars = 0
    for row in rows:
        sent = row["sent"]
        if sent and isinstance(sent[0], dict) and sent[0].get("role") == "system":
            conv, chars = [], 0
        if conv is None:
            yield row, None, 0, 0
            continue
        conv.extend(sent)
        chars += sum(message_chars(m) for m in sent)
        yield row, conv, len(conv), chars
        kept = _kept(row)
        if kept is not None:
            conv.append(kept)
            chars += message_chars(kept)


def iter_requests(rows: list[dict]):
    """(row, messages) for each row, one at a time; `messages` is a new list, or None when the row has no whole prompt. Nothing is kept
    between rows, so a long log does not hold a copy of the history for every turn."""
    for row, conv, length, _ in walk(rows):
        yield row, (None if conv is None else list(conv[:length]))


def rebuild_requests(rows: list[dict]) -> list[list | None]:
    """The messages of the request behind each row, in order, all at once (for short logs and tests; `iter_requests` for a long one)."""
    return [messages for _, messages in iter_requests(rows)]


def _tokens(value) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def replay(endpoint: str, model: str, rows: list[dict], *, extra: dict | None = None, http=post_json, clock=time.time) -> list[dict]:
    """Send the rebuilt requests of one log in order. One result per request: turn, messages, prompt_tokens, cached_tokens (None when the
    server did not report one), seconds and error (None, or the reason the request failed; the replay goes on)."""
    results = []
    for row, messages in iter_requests(rows):
        if messages is None:
            results.append({"turn": row["turn"], "messages": 0, "prompt_tokens": None, "cached_tokens": None, "seconds": None, "skipped": True,
                            "error": "no full prompt in the log (a continuation)"})
            continue
        body = {"model": model, "messages": messages, "tools": TOOL_SCHEMAS, "temperature": 0, "max_tokens": 1, "stream": False, **(extra or {})}
        res = {"turn": row["turn"], "messages": len(messages), "prompt_tokens": None, "cached_tokens": None, "seconds": None, "error": None}
        t0 = clock()
        try:
            data = http(endpoint.rstrip("/") + "/chat/completions", body, REQUEST_TIMEOUT_S)
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            res.update(prompt_tokens=_tokens(usage.get("prompt_tokens")), cached_tokens=cached_tokens_of(usage))
        except (OSError, ValueError, KeyError, TypeError, AttributeError, CanaryError) as exc:
            res["error"] = f"{type(exc).__name__}: {exc}"[:300]
        res["seconds"] = round(max(clock() - t0, 0.0), 3)
        results.append(res)
    return results


def summarize(results: list[dict]) -> dict:
    """Totals over the requests that reported a cached-token count. `share` is cached over prompt tokens of those requests, None when none did."""
    counted = [r for r in results if r.get("cached_tokens") is not None and r.get("prompt_tokens")]
    prompt = sum(r["prompt_tokens"] for r in counted)
    cached = sum(r["cached_tokens"] for r in counted) if counted else None
    return {"requests": len([r for r in results if not r.get("skipped")]), "prompt_tokens": prompt, "cached_tokens": cached,
            "share": round(cached / prompt, 4) if counted and prompt else None, "reported": len(counted)}


def main(argv=None, *, http=post_json) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--endpoint", required=True, help="the server's /v1 URL")
    p.add_argument("--model", required=True, help="the model id the server serves")
    p.add_argument("--logs", nargs="+", required=True, help="run log files (stages/N/log/*.jsonl), replayed in this order")
    p.add_argument("--request-extra", help="JSON object added to every request (for example chat_template_kwargs)")
    p.add_argument("--out", help="write the full result here as JSON")
    a = p.parse_args(argv)
    try:
        extra = json.loads(a.request_extra) if a.request_extra else None
        if extra is not None and not isinstance(extra, dict):
            raise ValueError("not an object")
    except ValueError as exc:
        print(f"cache_replay: --request-extra must be a JSON object ({exc})", file=sys.stderr)
        return 2
    from orchard.rolefit import printable          # imported here: rolefit imports this module
    files, everything = [], []
    for path in a.logs:
        try:
            # safeio refuses a link, a FIFO or a directory, and a file over the cap, instead of blocking or reading it all.
            text = safeio.read_bytes(path, max_bytes=MAX_LOG_BYTES).decode("utf-8", errors="replace")
        except safeio.SafeReadError as exc:
            print(f"cache_replay: cannot read {str(path)[:200]!r}: {str(exc)[:300]!r}", file=sys.stderr)       # repr escapes control characters
            return 2
        rows = read_rows(text)
        results = replay(a.endpoint, a.model, rows, extra=extra, http=http)
        files.append({"log": path.rsplit("/", 1)[-1], **summarize(results), "rows_skipped": sum(1 for r in results if r.get("skipped")),
                      "first_request": summarize(results[:1]), "results": results})
        everything += results
        f0 = files[-1]
        share = "no count reported" if f0["share"] is None else f"{f0['share'] * 100:.1f} percent"
        skipped = f" ({f0['rows_skipped']} rows skipped: no full prompt in the log)" if f0["rows_skipped"] else ""
        print(f"{printable(f0['log'], 80)}: {f0['requests']} requests{skipped}, {f0['prompt_tokens']} prompt tokens, cached {share}")
    total = summarize(everything)
    print(f"all: {total['requests']} requests, cached share "
          f"{'not reported' if total['share'] is None else format(total['share'] * 100, '.1f') + ' percent'}")
    if a.out:
        try:
            safeio.atomic_write(a.out, json.dumps({"endpoint": a.endpoint, "model": a.model, "total": total, "files": files}, indent=2) + "\n")
        except OSError as exc:
            print(f"cache_replay: cannot write {str(a.out)[:200]!r}: {type(exc).__name__}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
