# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The role-fit test: can a candidate model do the agent role in this loop?

A model takes a role in tiers.toml only after it passes this test. The success rates and capability scores
in docs/analysis were never measured, so they decide nothing. The test replays what the loop actually sent
and checks what comes back.

    python3 -m orchard.rolefit --endpoint http://127.0.0.1:20010/v1 --model Qwen/Qwen3-Coder-Next \\
        --logs /path/to/orchard-runs --out result.json

What it does, in order:

1. Canary. "What is 7 times 6?" must come back with 42 (the question the coder gets on its first start).
2. Format. It picks up to 50 recorded turns from the run logs (each log row holds the messages the loop added at
   that turn and the reply it got; a turn's prompt is rebuilt from the rows before it), spread evenly across the logs, and sends each prompt, with the loop's own
   tool definitions, to the candidate at temperature 0. A reply passes when it is a well-formed tool call
   (a known tool, JSON arguments with the required keys) or non-empty text, and was not cut off at
   max_tokens. The bar is 95 percent.
3. Failures. Every recorded turn that failed in a live run (cut off at max_tokens, or empty with no tool
   call) is replayed several times at a higher temperature, and any repeat of a failure fails the part.
   The live failures came from a model that circled in its reasoning (docs/run-logs).
4. Throughput. End-to-end prefill and decode speed at 8K and 32K prompt tokens. It has no bar: the result
   file records it, because the loop's step budgets depend on it.
5. Prefix reuse (issue 360). A coding agent resends its whole context every turn, so a server that serves a repeated
   long prefix from a cache answers sooner than one that does not. Three one-token requests with a long prompt: A,
   a different prompt B of the same size (the control), and A again. The server's cached-token count decides when it
   reports one; otherwise the repeat's time against the control's, and the result says which. Recorded, with no bar.
6. Tokens per reply (issue 361). Each replayed reply's completion tokens, and the reasoning tokens and answer tokens
   of a model that reasons (reported by the server, or estimated from the share of reasoning characters, and the
   result says which), with the distribution and the cap those counts support. Recorded, with no bar.

What the result says it did not read or check (issues 855, 856, 858):

- The log scan (`scan_logs`) walks each logs folder through `boundedwalk.Walk` and opens regular `*.jsonl` files under a `log` folder only. A link,
  named pipe or device with that name is skipped, counted and named (`logs.skipped_count`, the first few names, printed with control characters escaped by `printable`); a missing folder or a walk past its
  entry or depth limit is named in `logs.stopped`. A named pipe once blocked the command for an hour.
- A part that passed with nothing to test says so: with no failure turn replayed, `verdict.not_checked` holds `failures` and the summary line reads
  `PASS (not checked: failures)`. `--require-failure-replay` turns that into a failure.
- `--thinking-off` sends the Qwen switch, and `--request-extra JSON` adds fields to every request for another family (Hy4-flash takes
  `reasoning_effort: "no_think"`). The replies are inspected afterwards: a reply that holds reasoning text (an empty `<think></think>` wrapper is not text) means the run was not an off run, and
  `thinking-off` joins `not_checked`. A reply that reasoned and then failed a later check (object arguments, a malformed tool call) still counts. The result's `request` records what was sent.

The endpoint must be on this machine, as with the tier config. Nothing here talks to a remote service.
"""
from __future__ import annotations

import argparse
import contextlib
import errno
import json
import os
import re
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from orchard import boundedwalk, defaults, safeio, served_chat, served_verify
from orchard import cache_replay
from orchard.agent import TOOL_SCHEMAS
from orchard.canary import post_json

FORMAT_BAR = 0.95
FAILURE_REPLAYS = 5
FAILURE_TEMPERATURE = 0.7       # choice: the loop decodes greedily, so a repeat at temperature 0 would only
                                # say "the same". A higher temperature asks whether the failure is a habit.
MAX_PROMPT_CHARS = 60_000       # choice: replays of very long prompts take minutes each
MAX_FAILURE_TURNS = 20
MIN_REPLY_FRACTION = 0.9        # choice: a throughput reply must fill 90 percent of its token budget to be timed
REQUEST_TIMEOUT_S = 900.0
CANARY_PROMPT = "What is 7 times 6? Reply with only the number."
TOOL_NAMES = {t["function"]["name"]: t["function"]["parameters"].get("required", []) for t in TOOL_SCHEMAS}
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")
LOG_WALK_ENTRIES = 50_000       # choice: a logs folder of many runs holds a few thousand entries; past this the scan stops and says so
LOG_WALK_DEPTH = 12             # choice: runs/<run>/stages/<n>/log/<file> is six levels; the rest is room for a nested archive
LOG_MAX_BYTES = 128 << 20       # choice: a run log with every full prompt reaches tens of megabytes; a file past this is reported and left unread
SKIPPED_NAMES_SHOWN = 5         # the summary names this many skipped entries and counts the rest
SHOWN_CHARS = 160               # choice: the most characters of one name or reason the printed summary line shows; a longer one is cut and marked


def printable(x, limit: int = SHOWN_CHARS) -> str:
    """`x` made safe to print on a terminal (review of PR 881, round 7). Entries under the logs folder are named by agents and tests, and a name can
    hold an escape sequence (it redraws the screen or moves the cursor), a newline (a second, invented line of output) or a right-to-left override
    (text that reads backwards). Every character that is not printable becomes an escape (`\\x1b`, `\\u202e`), a backslash is doubled so an escape
    cannot be forged by typing one, and a text over `limit` characters is cut with an ellipsis. A value that is not text gives "".

    Only the printed line needs this. The JSON result keeps the raw name, and JSON escapes control characters itself."""
    if not isinstance(x, str):
        return ""
    out = []
    for c in x[:limit]:
        n = ord(c)
        if c == "\\":
            out.append("\\\\")
        elif c.isprintable():
            out.append(c)
        else:
            out.append(f"\\x{n:02x}" if n < 0x100 else f"\\u{n:04x}" if n < 0x10000 else f"\\U{n:08x}")
    return "".join(out) + ("…" if len(x) > limit else "")


@dataclass
class Turn:
    source: str
    turn: int
    messages: list | None
    recorded: dict
    finish_reason: str | None
    prompt_chars: int = 0
    recorded_failure: str | None = field(default=None)
    # A scanned turn holds (conversation, length) in place of its own list: every turn of one conversation shares the conversation's list, so a log
    # of n rows does not hold n lists of growing length (review of PR 895). `materialize` makes the turn's own list for the turns that are chosen.
    prompt: tuple | None = field(default=None, repr=False)

    def materialize(self) -> "Turn":
        if self.messages is None and self.prompt is not None:
            conv, length = self.prompt
            self.messages = list(conv[:length])
            self.prompt = None        # the turn has its own list now; the pointer would keep the whole conversation (and the rows after this one) alive
        return self


def _recorded_failure(reply: dict, finish) -> str | None:
    if finish == "length":
        return "truncated"
    content = reply.get("content")
    if not (reply.get("tool_calls") or (content.strip() if isinstance(content, str) else content)):      # a log value: not always text
        return "empty"
    return None


def _turns_from_text(text: str, source: str) -> list[Turn]:
    return _turns_and_partial(text, source)[0]


def _turns_and_partial(text: str, source: str) -> tuple[list[Turn], int]:
    """(replayable turns, number of turns left out) of one run log (a line that is not a JSON turn record is skipped).

    A row of the log holds the messages added since the row before it, and the reply separately (orchard/agent.py `_log`), so a turn's prompt is
    rebuilt from the rows before it (issue 892; `cache_replay.rebuild_requests`). `prompt_chars` counts that whole prompt."""
    rows = cache_replay.read_rows(text)
    turns, partial = [], 0
    for row, conv, length, chars in cache_replay.walk(rows):
        if conv is None:               # a continuation or wrap-up log: its first row starts with the new user message, so there is no whole prompt
            partial += 1
            continue
        turns.append(Turn(source, row["turn"], None, row["received"], row.get("finish_reason"), chars,
                          _recorded_failure(row["received"], row.get("finish_reason")), prompt=(conv, length)))
    return turns, partial


@dataclass
class LogScan:
    """What a scan of the logs folders found, and what it did not read (issue 855).

    `turns` are the replayable turns in a fixed order. `skipped` names the first few entries called `*.jsonl` under a log folder that were
    a link, a named pipe, a device or a socket, and `skipped_count` counts all of them: none is opened. `unreadable` names the regular
    files that could not be read (too large, changed while read, no permission). `stopped` holds a reason for each folder whose walk ended
    early (missing, or past the entry or depth limit), so a reader can tell "no logs found" from "the walk did not finish".

    Every turn of every log is held here with the place of its prompt in the conversation (not a list of its own), so a command that goes on to make requests calls `release_turns` once it has chosen
    the turns to replay: the unselected ones then leave memory for the whole replay (review of PR 881, round 4). `turns_found` keeps the count."""
    turns: list = field(default_factory=list)
    turns_found: int = 0
    files_read: int = 0
    skipped: list = field(default_factory=list)
    skipped_count: int = 0
    unreadable: list = field(default_factory=list)
    unreadable_count: int = 0
    partial_turns_skipped: int = 0      # turns of logs that do not begin with the system message (continuation logs): no whole prompt to replay
    stopped: list = field(default_factory=list)

    def release_turns(self) -> None:
        """Drop the held turns (the count stays in `turns_found`)."""
        self.turns = []

    def summary(self) -> dict:
        return {"files_read": self.files_read, "turns": self.turns_found, "partial_turns_skipped": self.partial_turns_skipped,
                "skipped_count": self.skipped_count, "skipped": self.skipped,
                "unreadable_count": self.unreadable_count, "unreadable": self.unreadable, "stopped": self.stopped}

    def describe(self) -> str:
        """The part of the summary line that names what was not read (empty when everything was). Every name and reason goes through `printable`:
        the names come from the logs folder, which agents and tests write."""
        out = []
        n = self.skipped_count
        if n:
            shown = ", ".join(printable(name) for name in self.skipped)
            more = f" and {n - len(self.skipped)} more" if n > len(self.skipped) else ""
            noun = "entry that is not a regular file" if n == 1 else "entries that are not regular files"
            out.append(f"skipped {n} log {noun} ({shown}{more})")
        if self.unreadable_count:
            out.append(f"could not read {self.unreadable_count} log file(s) ({', '.join(printable(u) for u in self.unreadable)})")
        if self.partial_turns_skipped:
            out.append(f"left out {self.partial_turns_skipped} turn(s) of logs that do not begin with the system message "
                       "(a continuation or wrap-up log has no whole prompt to replay)")
        out += [f"log scan stopped: {printable(reason)}" for reason in self.stopped]
        return "; ".join(out)


def scan_logs(dirs) -> LogScan:
    """Read the replayable turns under each folder in `dirs`, reading regular files only.

    A named pipe called `x.jsonl` blocks any open for reading until a writer appears, and a link or device may point anywhere, so the
    folder is walked through `boundedwalk.Walk` (descriptors, no link followed, bounded entries and depth). Only a regular file named
    `*.jsonl` with a `log` folder above it (or a folder given as `.../log` itself) is opened; any other entry of that name is counted in
    `skipped` and never opened. The folder the operator names may itself be a link: it is resolved first, because the operator chose
    it. What lies below it was written by agents and tests."""
    scan = LogScan()
    for d in dirs:
        try:
            supplied = os.fsdecode(os.fspath(d))
            root = os.path.realpath(supplied)
            is_dir = os.path.isdir(root)
        except (ValueError, OSError, TypeError):      # a NUL byte, a name past the limit, a value that is not a path: one named reason, no raise
            scan.stopped.append(f"{str(d)[:80]!r}: not a usable folder path")
            continue
        if not is_dir:
            scan.stopped.append(f"{d}: not a directory")
            continue
        # The folder is walked at its resolved path, and the name the operator gave it decides which files qualify: `--logs .../log` where `log` is
        # a link to a folder called `archive` still names a log folder (review of PR 881). The resolved path counts too, so a link to a log folder works.
        root_is_log = "log" in Path(supplied).parts or "log" in Path(root).parts
        found: list[tuple[tuple, list[Turn]]] = []
        walk = boundedwalk.Walk(root, LOG_WALK_ENTRIES, LOG_WALK_DEPTH)
        try:
            with contextlib.closing(iter(walk)) as entries:
                for parts, kind, identity in entries:
                    if not parts[-1].endswith(".jsonl") or not (root_is_log or "log" in parts[:-1]):
                        continue
                    name = "/".join(parts)
                    if kind != "file":
                        scan.skipped_count += 1
                        if len(scan.skipped) < SKIPPED_NAMES_SHOWN:
                            scan.skipped.append(name)
                        continue
                    try:
                        text = walk.read(parts, identity, LOG_MAX_BYTES).decode("utf-8", errors="replace")
                    except safeio.SafeReadError as exc:
                        scan.unreadable_count += 1
                        if len(scan.unreadable) < SKIPPED_NAMES_SHOWN:
                            scan.unreadable.append(f"{name}: {exc}")
                        continue
                    scan.files_read += 1
                    turns_here, partial_here = _turns_and_partial(text, name)
                    scan.partial_turns_skipped += partial_here
                    found.append((parts, turns_here))
        except boundedwalk.Limit as exc:
            scan.stopped.append(f"{d} {exc}")
        except safeio.SafeReadError as exc:
            scan.stopped.append(f"{d}: {exc}")
        except OSError as exc:
            # A log removed between `entry.is_file()` and `entry.stat()` raises FileNotFoundError out of the walk, and a folder that cannot be listed
            # raises PermissionError (review of PR 881, round 2). Only the errno name is kept: an OSError's own text can hold a path.
            scan.stopped.append(f"{d}: the walk ended early ({errno.errorcode.get(exc.errno, 'error') if exc.errno else 'error'})")
        for _, turns in sorted(found, key=lambda item: item[0]):
            scan.turns += turns
    scan.turns_found = len(scan.turns)
    return scan


def collect_turns(dirs, *, limit: int = 50, max_prompt_chars: int = MAX_PROMPT_CHARS, scan: LogScan | None = None) -> list[Turn]:
    """Turns that worked in a live run, spread evenly across the logs, the same selection every time. `scan` reuses a scan already made."""
    scan = scan_logs(dirs) if scan is None else scan
    good = [t for t in scan.turns if t.recorded_failure is None and t.prompt_chars <= max_prompt_chars]
    chosen = good if len(good) <= limit else [good[int(i * len(good) / limit)] for i in range(limit)]
    return [t.materialize() for t in chosen]


def collect_failures(dirs, *, limit: int = MAX_FAILURE_TURNS, max_prompt_chars: int = MAX_PROMPT_CHARS, scan: LogScan | None = None) -> list[Turn]:
    """Recorded turns that failed live: cut off at max_tokens, or empty with no tool call. `scan` reuses a scan already made."""
    scan = scan_logs(dirs) if scan is None else scan
    bad = [t for t in scan.turns if t.recorded_failure and t.prompt_chars <= max_prompt_chars]
    return [t.materialize() for t in bad[:limit]]


def classify(message: dict, finish) -> str:
    """ok, truncated, empty, unknown_tool or bad_arguments."""
    if finish == "length":
        return "truncated"
    calls = message.get("tool_calls") or []
    if calls:
        for c in calls:
            if (c.get("function") or {}).get("name") not in TOOL_NAMES:
                return "unknown_tool"
        for c in calls:
            fn = c["function"]
            raw = fn.get("arguments") or ""
            # The agent loop turns anything that is not a string into JSON text (orchard/agent.py), so a server that sends the arguments as an
            # object works in it, and it does here (review of PR 881, round 9: `json.loads` of an object raised TypeError and dropped the row).
            try:
                args = json.loads(raw if isinstance(raw, str) else json.dumps(raw))
            except ValueError:
                return "bad_arguments"
            if not isinstance(args, dict) or any(k not in args for k in TOOL_NAMES[fn["name"]]):
                return "bad_arguments"
        return "ok"
    return "ok" if (message.get("content") or "").strip() else "empty"


_THINK_TAG = re.compile(r"</?think>", re.IGNORECASE)      # one fixed tag: the scan below is a single pass, with no backtracking


def holds_reasoning(message) -> bool:
    """Does one chat reply hold reasoning text (issue 856)? True when the reasoning field (`reasoning_content`, or `reasoning` in later vLLM)
    has text, or the content holds think tags around text. An empty wrapper is not reasoning: a server with thinking off often still writes
    `<think>\\n\\n</think>` before the answer (review of PR 881, round 2; the repo's own evidence holds one). In the content, text counts when it is

    - before a closing tag (between a pair, or before a lone closing tag, as when the template put the opening tag in the prompt);
    - between two opening tags, or
    - after an opening tag that never closes.

    Text before an opening tag is the answer, and a tag with only white space around it holds none.

    The content is read in one pass over the tags (review of PR 881, round 8). The model under test is untrusted, and a lazy `<think>(.*?)</think>`
    scanned to the end of the reply for each opening tag that had no closer: 112 KB of `<think>` took 10 s, and the time grew with the square of
    the length. Anything that is not a chat message holds no reasoning."""
    if not isinstance(message, dict):
        return False
    for key in ("reasoning_content", "reasoning"):
        if isinstance(message.get(key), str) and message[key].strip():
            return True
    content = message.get("content")
    if not isinstance(content, str):
        return False
    last, inside = 0, False                 # where the text since the previous tag starts, and whether an opening tag is still open
    for tag in _THINK_TAG.finditer(content):
        text = content[last:tag.start()]
        if tag.group()[1] == "/":           # a closing tag: text before it was inside a pair, or before a lone closing tag
            if text.strip():
                return True
            inside = False
        else:                               # an opening tag: text before it is the answer, unless a tag opened earlier and never closed
            if inside and text.strip():
                return True
            inside = True
        last = tag.end()
    return inside and bool(content[last:].strip())


def _chat(endpoint: str, body: dict, http) -> dict:
    return http(endpoint.rstrip("/") + "/chat/completions", body, REQUEST_TIMEOUT_S)


def _one(endpoint, model, turn: Turn, temperature, http, clock, kwargs) -> dict:
    body = {"model": model, "messages": turn.messages, "tools": TOOL_SCHEMAS, "temperature": temperature,
            "max_tokens": defaults.AGENT_MAX_TOKENS, "stream": False}
    if kwargs:
        body["chat_template_kwargs"] = kwargs
    row = {"source": turn.source, "turn": turn.turn}
    start = clock()
    reasoned = None              # None until a reply has been read; set before anything that can raise on its shape (review of PR 881, round 9)
    try:
        data = _chat(endpoint, body, http)
        choice = data["choices"][0]
        reasoned = holds_reasoning(choice.get("message"))
        split = served_verify.reasoning_split(data)
        row.update(verdict=classify(choice.get("message") or {}, choice.get("finish_reason")),
                   reasoned=reasoned,
                   finish_reason=choice.get("finish_reason"),
                   completion_tokens=(data.get("usage") or {}).get("completion_tokens"), detail="",
                   reasoning_tokens=split["reasoning_tokens"] if split else None, answer_tokens=split["answer_tokens"] if split else None,
                   token_basis=split["basis"] if split else None)
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:       # a malformed reply from the model under test must not end the run
        row.update(verdict="error", finish_reason=None, completion_tokens=None, detail=f"{type(exc).__name__}: {exc}",
                   reasoned=reasoned, reasoning_tokens=None, answer_tokens=None, token_basis=None)
    row["seconds"] = round(max(clock() - start, 0.0), 3)
    return row


def replay(endpoint, model, turns, *, temperature: float = 0.0, http=post_json, clock=time.time,
           chat_template_kwargs=None) -> list[dict]:
    return [_one(endpoint, model, t, temperature, http, clock, chat_template_kwargs) for t in turns]


def replay_failures(endpoint, model, fails, *, repeats: int = FAILURE_REPLAYS,
                    temperature: float = FAILURE_TEMPERATURE, http=post_json, clock=time.time,
                    chat_template_kwargs=None) -> list[dict]:
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        # With none, no request would be sent and each failure would still get a row that says it did not repeat (review of PR 881).
        raise ValueError(f"repeats must be a whole number of 1 or more, got {repeats!r}")
    out = []
    for t in fails:
        verdicts = [_one(endpoint, model, t, temperature, http, clock, chat_template_kwargs)["verdict"]
                    for _ in range(repeats)]
        out.append({"source": t.source, "turn": t.turn, "recorded_failure": t.recorded_failure,
                    "repeats": repeats, "failed_again": sum(v != "ok" for v in verdicts), "verdicts": verdicts})
    return out


def judge_format(results: list[dict], bar: float = FORMAT_BAR) -> dict:
    n = len(results)
    ok = sum(1 for r in results if r["verdict"] == "ok")
    by = {}
    for r in results:
        by[r["verdict"]] = by.get(r["verdict"], 0) + 1
    return {"passed": n > 0 and ok / n >= bar, "n": n, "ok": ok, "fraction": round(ok / n, 4) if n else None,
            "bar": bar, "by_verdict": by}


def judge_failures(replayed: list[dict], *, require: bool = False) -> dict:
    """The failure-replay part. With nothing replayed, `passed` stays True (a model with no recorded failures is a real case) and
    `not_checked` is True, so a reader can tell "no failures found" from "no failures looked for" (issue 858). With `require`, nothing
    replayed fails the part."""
    unchecked = not replayed
    if not unchecked:
        note = "every recorded failure turn was replayed and none repeated"
    elif require:
        note = "no recorded failure turns were found in the logs, so nothing was replayed; --require-failure-replay makes that a failure"
    else:
        note = "no recorded failure turns were found in the logs, so nothing was replayed"
    return {"passed": all(r["failed_again"] == 0 for r in replayed) and not (require and unchecked),
            "replayed": replayed, "note": note, "not_checked": unchecked}


def thinking_off_check(asked: bool, replayed: list[dict]) -> dict:
    """Did a run that asked for thinking off get it (issue 856)? The Qwen switch (`enable_thinking: false`) is ignored by other model
    families, and a server that ignores it keeps reasoning, so the run was not an off run. `honoured` is True when no replayed reply holds
    reasoning text, False when one does, and None when the run did not ask or no reply could be read.

    A row counts when its reply was read, whatever else went wrong with it: a reply that reasoned and then failed a later step (object arguments, a
    malformed tool call) is still a reply that reasoned (review of PR 881, round 9). Only a row with no reasoning verdict (the request failed,
    or the reply had no choice to read) is left out."""
    rows = [r for r in replayed if r.get("reasoned") is not None]
    with_reasoning = sum(1 for r in rows if r.get("reasoned"))
    honoured = (with_reasoning == 0) if (asked and rows) else None
    return {"asked": asked, "honoured": honoured, "replies": len(rows), "replies_with_reasoning": with_reasoning}


def verdict(parts: dict) -> dict:
    """passed and failed as before, plus `not_checked`: the parts that passed on no evidence (nothing replayed) and a thinking-off run
    that was not an off run. A name in `not_checked` does not change `passed`."""
    failed = [name for name in ("canary", "format", "failures") if not parts[name]["passed"]]
    not_checked = [name for name in ("failures",) if parts[name].get("not_checked")]
    off = parts.get("thinking_off") or {}
    if off.get("asked") and off.get("honoured") is not True:
        not_checked.append("thinking-off")
    return {"passed": not failed, "failed": failed, "not_checked": not_checked}


def throughput(endpoint, model, *, sizes=(8192, 32768), out_tokens: int = 256, http=post_json,
               clock=time.time, chat_template_kwargs=None) -> dict:
    """Prefill and decode speed at each prompt size: a request that asks for one token times the prefill, and
    a request that asks for `out_tokens` times prefill plus decode, so the difference is the decode time."""
    decode, prefill, errors = {}, {}, {}
    for size in sizes:
        key = str(size)
        text = "The quick brown fox jumps over the lazy dog. " * (size * 4 // 45 + 1)

        def timed(max_tokens):
            # Each request opens with its own line. A server with prefix caching (the fused-decode coder has
            # it on) would otherwise answer the second request from the first one's cache, and the
            # difference of the two times would understate the prefill and overstate the decode speed.
            body = {"model": model, "messages": [{"role": "user",
                                                  "content": f"Request {uuid.uuid4()}.\n{text}\nNow write a long, detailed "
                                                             "explanation of the text above, at least 400 words."}],
                    "temperature": 0, "max_tokens": max_tokens, "stream": False}
            if chat_template_kwargs:
                body["chat_template_kwargs"] = chat_template_kwargs
            t0 = clock()
            data = _chat(endpoint, body, http)
            return clock() - t0, data.get("usage") or {}
        try:
            t_pre, u_pre = timed(1)
            t_full, u_full = timed(out_tokens)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            decode[key], prefill[key], errors[key] = None, None, f"{type(exc).__name__}: {exc}"
            continue
        n = u_full.get("completion_tokens") or 0
        dt = t_full - t_pre
        if n < out_tokens * MIN_REPLY_FRACTION:
            # The difference of the two times is the decode time only when the reply fills the budget. A short
            # reply leaves a difference of mostly noise (18.8 tok/s measured on a coder that decodes at 107).
            decode[key] = None
            errors[key] = f"the reply was {n} of {out_tokens} tokens, too short to time the decode"
        elif dt <= 0:
            decode[key] = None
            errors[key] = (f"the request for {out_tokens} tokens finished no later than the request for one "
                           f"({t_full:.1f} s and {t_pre:.1f} s), so the decode time cannot be taken from the difference; "
                           "run the test again")
        else:
            decode[key] = round((n - 1) / dt, 2) if n > 1 else None
        pt = u_pre.get("prompt_tokens") or 0
        prefill[key] = round(pt / t_pre, 1) if pt and t_pre > 0 else None
    return {"decode_tok_s": decode, "prefill_tok_s": prefill, "out_tokens": out_tokens, "errors": errors,
            "note": "end to end through the server, one request at a time, temperature 0"}


def token_report(results: list[dict]) -> dict:
    """Completion, reasoning and answer tokens of the replayed replies (issue 361), their distribution, the basis of each split (reported by
    the server, estimated by characters, or no reasoning text) and the cap the counts support (served_chat.token_summary)."""
    rows = [r for r in results if r.get("verdict") != "error"]
    out = served_chat.token_summary([r.get("completion_tokens") for r in rows], [r.get("reasoning_tokens") for r in rows],
                                    [r.get("answer_tokens") for r in rows], defaults.AGENT_MAX_TOKENS)
    bases: dict[str, int] = {}
    for r in rows:
        if r.get("token_basis"):
            bases[r["token_basis"]] = bases.get(r["token_basis"], 0) + 1
    out["split_basis"] = bases
    out["note"] = ("reasoning tokens are the server's count when it reports one and otherwise an estimate from the share of reasoning "
                   "characters; the cap is the largest reply with a margin, a figure to read and not a setting")
    return out


def prefix_reuse(endpoint, model, *, tokens: int = 1500, http=post_json, clock=time.time, chat_template_kwargs=None) -> dict:
    """Does the server serve a repeated long prefix faster (issue 360)? Three one-token chat requests with a long prompt: A, a different
    prompt of the same size B (the control, so warm kernels are not taken for a cache), and A again. The judge is
    served_verify.check_prefix_reuse; nothing here fails the test, because a server without prefix caching is a fact to record."""
    text = "The quick brown fox jumps over the lazy dog. " * (tokens * 4 // 45 + 1)
    first_prompt = f"Document {uuid.uuid4()}.\n{text}\nSummarise the text above in one word."
    other_prompt = f"Document {uuid.uuid4()}.\n{text}\nSummarise the text above in one word."

    def timed(prompt):
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 1, "stream": False}
        if chat_template_kwargs:
            body["chat_template_kwargs"] = chat_template_kwargs
        t0 = clock()
        data = _chat(endpoint, body, http)
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
        return {"seconds": max(clock() - t0, 0.0), "prompt_tokens": usage.get("prompt_tokens"), "cached_tokens": details.get("cached_tokens")}
    try:
        first, control, repeat = timed(first_prompt), timed(other_prompt), timed(first_prompt)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"name": "prefix_reuse", "state": "not_checked", "detail": f"a request failed: {type(exc).__name__}: {exc}"}
    return served_verify.check_prefix_reuse(first, repeat, control, declared=False)


def _canary(endpoint, model, http, kwargs) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": CANARY_PROMPT}], "temperature": 0,
            "max_tokens": 64, "stream": False}
    if kwargs:
        body["chat_template_kwargs"] = kwargs
    try:
        text = (_chat(endpoint, body, http)["choices"][0]["message"].get("content") or "")
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        return {"passed": False, "answer": None, "detail": f"{type(exc).__name__}: {exc}"}
    return {"passed": "42" in text, "answer": text.strip()[:200]}


# `n` is reserved because the checks read the first choice of each reply: a request for several choices would leave the others uninspected (review of PR 881, round 4).
REQUEST_RESERVED = frozenset({"model", "messages", "tools", "stream", "max_tokens", "temperature", "n"})


def parse_request_extra(text: str | None) -> tuple[dict | None, str | None]:
    """The `--request-extra` object, or (None, the reason it is refused). Absent text is (None, None). The fields the replay depends on
    are refused, so an extra field cannot change what is replayed or how much of the reply is read."""
    if text is None:
        return None, None
    try:
        doc = json.loads(text)
    except ValueError as exc:
        return None, f"is not JSON ({exc})"
    if not isinstance(doc, dict) or not doc:
        return None, "must be a non-empty JSON object, for example '{\"reasoning_effort\": \"no_think\"}'"
    clash = sorted(REQUEST_RESERVED & set(doc))
    if clash:
        return None, f"may not set {', '.join(clash)}: the replay sets those itself"
    return doc, None


def _with_extra(http, extra: dict | None):
    """`http` with the extra fields added to the body of every request. Every request of the run goes through it (canary, replays,
    failure replays, throughput, prefix reuse)."""
    if not extra:
        return http

    def send(url, body, *rest, **kw):
        return http(url, {**body, **extra}, *rest, **kw)
    return send


def main(argv=None, *, http=post_json) -> int:
    p = argparse.ArgumentParser(prog="python3 -m orchard.rolefit", description=__doc__.split("\n\n")[0])
    p.add_argument("--endpoint", required=True, help="a local OpenAI-style endpoint, with /v1")
    p.add_argument("--model", required=True)
    p.add_argument("--logs", action="append", required=True, help="a directory of run logs (repeatable)")
    p.add_argument("--out", required=True, help="where to write the result JSON")
    p.add_argument("--turns", type=int, default=50)
    p.add_argument("--repeats", type=int, default=FAILURE_REPLAYS)
    p.add_argument("--sizes", default="8192,32768", help="prompt sizes in tokens for the speed measurement")
    p.add_argument("--thinking-off", action="store_true",
                   help="ask for thinking off: send enable_thinking=false, as the loop does for the Qwen3.8 coder. That switch belongs to "
                        "Qwen chat templates; add --request-extra for another family. The replies are checked afterwards, and the result "
                        "says when the server kept reasoning")
    p.add_argument("--request-extra", metavar="JSON",
                   help="a JSON object whose fields are added to every chat request, for example '{\"reasoning_effort\": \"no_think\"}' "
                        "for Hy4-flash. A field with the same name as one the request already sends (chat_template_kwargs) replaces it; "
                        "the fields the replay depends on (" + ", ".join(sorted(REQUEST_RESERVED)) + ") are refused. The result records it")
    p.add_argument("--require-failure-replay", action="store_true",
                   help="fail the failures part when no recorded failure turn was found (without it, that case passes and is listed as not checked)")
    args = p.parse_args(argv)
    if urlparse(args.endpoint).hostname not in LOCAL_HOSTS:
        print("refused: the endpoint must be local (127.0.0.1 or localhost); this test sends recorded "
              "prompts and talks to nothing remote", file=sys.stderr)
        return 2
    if args.repeats < 1:
        print(f"refused: --repeats must be 1 or more, got {args.repeats}; with none, no failure turn would be replayed", file=sys.stderr)
        return 2
    extra, problem = parse_request_extra(args.request_extra)
    if problem:
        print(f"refused: --request-extra {problem}", file=sys.stderr)
        return 2
    http = _with_extra(http, extra)
    kwargs = {"enable_thinking": False} if args.thinking_off else None
    scan = scan_logs(args.logs)
    turns = collect_turns(args.logs, limit=args.turns, scan=scan)
    fails = collect_failures(args.logs, scan=scan)
    parts = {"canary": _canary(args.endpoint, args.model, http, kwargs), "logs": scan.summary()}
    scan.release_turns()          # `turns` and `fails` hold what the replay needs; the rest of the logs need not stay in memory while it runs
    replayed = replay(args.endpoint, args.model, turns, http=http, chat_template_kwargs=kwargs)
    parts["format"] = {**judge_format(replayed), "sources": sorted({t.source for t in turns})}
    parts["failures"] = judge_failures(replay_failures(args.endpoint, args.model, fails, repeats=args.repeats,
                                                       http=http, chat_template_kwargs=kwargs),
                                       require=args.require_failure_replay)
    parts["request"] = {"thinking_off": args.thinking_off, "chat_template_kwargs": kwargs, "request_extra": extra}
    parts["thinking_off"] = thinking_off_check(args.thinking_off, replayed)
    parts["throughput"] = throughput(args.endpoint, args.model, sizes=tuple(int(s) for s in args.sizes.split(",")),
                                     http=http, chat_template_kwargs=kwargs)
    parts["prefix_reuse"] = prefix_reuse(args.endpoint, args.model, http=http, chat_template_kwargs=kwargs)
    parts["tokens"] = token_report(replayed)
    result = {"model": args.model, "endpoint": args.endpoint,
              "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **parts, "verdict": verdict(parts)}
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    v = result["verdict"]
    status = "PASS" if v["passed"] else "FAIL " + ", ".join(v["failed"])
    if v["not_checked"]:
        status += f" (not checked: {', '.join(v['not_checked'])})"
    notes = [scan.describe()] if scan.describe() else []
    off = parts["thinking_off"]
    if off["asked"] and off["honoured"] is False:
        notes.append(f"thinking-off not honoured: {off['replies_with_reasoning']} of {off['replies']} replies still hold reasoning")
    elif off["asked"] and off["honoured"] is None:
        notes.append("thinking-off could not be checked: no reply was read")
    print(f"role fit for {args.model}: {status}; format "
          f"{parts['format']['ok']}/{parts['format']['n']}; failure turns replayed "
          f"{len(parts['failures']['replayed'])}; decode tok/s {parts['throughput']['decode_tok_s']}"
          + "".join(f"; {n}" for n in notes))
    return 0 if v["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
