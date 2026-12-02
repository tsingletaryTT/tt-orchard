# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Fakes for the supervisor tests: a two-board machine, its coder, and a scripted bring-up.

`Machine` is the state a crash leaves behind: leases (with the pid that owns each), and whether the
coder container runs and on which chips. `MachineAdapter` behaves like gozer through the adapter
interface: a lease whose owner pid is dead is reaped at the next acquire once no device is open,
reset and release refuse while a device is open, and a chip of a running container shows
HELD-FOREIGN. `MachineCoder` behaves like a container coder. `FakeContainers` stands in for the
docker label search after each stage 4 test. `bringup` is a model script that walks
stages 0 to 8 by writing the files each gate reads (stage 2's result follows the skill the
supervisor named); it answers from the request alone, as a greedy
server would, so a restarted supervisor gets the same answers.
"""
from __future__ import annotations

import hashlib
import json
import re
import socket
import time

from fake_model import call, final, turn
from fakes import Crash, FakeClock
from orchard.adapters import AdapterError, ChipState, Lease, LeaseLost, Queued, Refused
from orchard.defaults import FIRST_BOOT_PROMPT
from orchard.ledger import Ledger
from orchard.server import NotReady, StopCheck
from orchard.stages import SHIPPED_TEMPLATES

BOARDS = {"B0": ("0000:01:00.0", "0000:02:00.0"), "B1": ("0000:03:00.0", "0000:04:00.0")}
DEV = {c: i for i, c in enumerate(BOARDS["B0"] + BOARDS["B1"])}
CANARY_ANSWER = "42"


class CrashingLedger(Ledger):
    """A ledger whose process dies right after an append is on disk: the k-th append, or the first
    entry for which `crash_if(entry)` is true."""

    def __init__(self, path, crash_after=0, crash_if=None):
        super().__init__(path)
        self.crash_after, self.crash_if, self.appended = crash_after, crash_if, 0

    def append(self, *args, **kwargs):
        entry = super().append(*args, **kwargs)
        self.appended += 1
        if self.appended == self.crash_after or (self.crash_if and self.crash_if(entry)):
            raise Crash(f"killed after ledger event {entry['seq']}: {entry['event']}")
        return entry


class Machine:
    def __init__(self, owner_pid=100):
        self.owner_pid = owner_pid           # the live supervisor; every other owner pid is dead
        self.leases: dict[str, tuple[Lease, int]] = {}
        self.coder_running = False
        self.coder_chips: tuple[str, ...] = ()
        self.coder_starts = 0
        self.coder_answer = CANARY_ANSWER
        self.sanity_answer = "42"           # what the coder says to the first-boot arithmetic question
        self.asked: list[str] = []          # every prompt put to the coder, in order
        self.never_ready = False
        self.ready_s = 20.0                 # what a coder start or a restore reports as its wait for readiness
        self.resets: list[tuple[str, str]] = []
        self.n = 0

    def held(self) -> set[str]:
        return set(self.coder_chips) if self.coder_running else set()


KEPT_PID = 4321                      # the kept coder's container process, as gozer sees it


class MachineAdapter:
    def __init__(self, machine: Machine, owner_pid=None):
        self.m = machine
        self.owner_pid = owner_pid or machine.owner_pid
        self.calls: list[tuple] = []

    def _reap(self):
        for lid, (lease, owner) in list(self.m.leases.items()):
            if owner != self.m.owner_pid and not set(lease.chips) & self.m.held():
                del self.m.leases[lid]

    def acquire(self, chips, who, reason, *, queue=False, exact=None):
        self.calls.append(("acquire", chips, exact))
        self._reap()
        busy = {c for lease, _ in self.m.leases.values() for c in lease.chips} | self.m.held()
        free = [b for b, cs in BOARDS.items() if not set(cs) & busy and (exact is None or exact in cs)]
        need = max(1, chips // 2)
        if len(free) < need:
            if queue:
                raise Queued("t1")
            raise Refused("no free board")
        take = free[:need]
        got = tuple(c for b in take for c in BOARDS[b])
        self.m.n += 1
        lease = Lease(f"L{self.m.n}", got, tuple(DEV[c] for c in got),
                      {"TT_VISIBLE_DEVICES": ",".join(got)}, tuple(take))
        self.m.leases[lease.lease_id] = (lease, self.owner_pid)
        return lease

    def claim(self, ticket, chips, who, reason):
        return self.acquire(chips, who, reason, queue=True)

    def cancel(self, ticket):
        self.calls.append(("cancel", ticket))

    def release(self, lease, keep_running=False):
        self.calls.append(("release-keep" if keep_running else "release", lease.lease_id))
        if lease.lease_id not in self.m.leases:
            raise LeaseLost(f"no lease {lease.lease_id}")
        if not keep_running and set(lease.chips) & self.m.held():
            raise Refused("device still open")
        del self.m.leases[lease.lease_id]
        if not keep_running:
            self.m.resets.append(("release", lease.lease_id))

    def adopt(self, unit, who, reason):
        """gozer adopt: a lease judged by the processes holding the board (KEPT_PID), not a supervisor."""
        self.calls.append(("adopt", unit))
        chips = tuple(BOARDS[unit])
        if not set(chips) <= self.m.held() or any(set(chips) & set(l.chips) for l, _ in self.m.leases.values()):
            raise AdapterError(f"gozer adopt {unit} exited 12: not held, or already leased")
        self.m.n += 1
        lease = Lease(f"A{self.m.n}", chips, tuple(DEV[c] for c in chips),
                      {"TT_VISIBLE_DEVICES": ",".join(chips)}, (unit,))
        self.m.leases[lease.lease_id] = (lease, ("adopted", who))
        return lease.lease_id, [KEPT_PID]

    def reset(self, lease):
        self.calls.append(("reset", lease.lease_id))
        entry = self.m.leases.get(lease.lease_id)
        if entry is None or entry[1] != self.owner_pid:
            raise LeaseLost(f"no lease {lease.lease_id} for pid {self.owner_pid}")
        if set(lease.chips) & self.m.held():
            raise Refused("device still open")
        self.m.resets.append(("reset", lease.lease_id))

    def status(self):
        owner_of = {c: o for lease, o in self.m.leases.values() for c in lease.chips}
        held, out = self.m.held(), []
        for board, chips in BOARDS.items():
            for c in chips:
                if c not in owner_of:
                    out.append(ChipState(c, "BUSY-UNTRACKED" if c in held else "FREE", None,
                                         board=board, dev_index=DEV[c]))
                    continue
                owner = owner_of[c]
                if isinstance(owner, tuple):             # an adopted lease: judged by the holder
                    out.append(ChipState(c, "HELD" if c in held else "STALE", owner[1], board=board,
                                         dev_index=DEV[c], lease_pid=KEPT_PID))
                    continue
                state = ("HELD-FOREIGN" if c in held else
                         "CLAIMED" if owner == self.m.owner_pid else "STALE")
                out.append(ChipState(c, state, "orchard", board=board, dev_index=DEV[c],
                                     lease_pid=owner))
        return out


class MachineCoder:
    """A container coder: it outlives the supervisor, and docker is the stop check."""

    def __init__(self, machine: Machine):
        self.m = machine

    def start(self, lease):
        self.m.coder_running, self.m.coder_chips = True, tuple(lease.chips)
        self.m.coder_starts += 1

    def stop(self):
        self.m.coder_running = False
        return {"how": "tt-model stop", "mesh_reset": False}

    def confirm_stopped(self):
        ok = not self.m.coder_running
        return StopCheck(ok, {"docker_ps": ok}, {})

    def wait_ready(self, budget_s):
        if self.m.never_ready:
            raise NotReady(budget_s)
        return self.m.ready_s

    def ask(self, prompt):
        if not self.m.coder_running:
            raise ConnectionRefusedError("the coder is down")
        self.m.asked.append(prompt)
        if prompt == FIRST_BOOT_PROMPT:
            return self.m.sanity_answer
        return self.m.coder_answer

    def record(self):
        return {"kind": "container", "target": "fake/qwen-coder", "port": 8000}

    def adopt(self, record):
        return None


class FakeContainers:
    """The supervisor's docker label search (orchard/supervisor.py, LabelledContainers).

    `listings` are the answers to successive list() calls; the last one repeats. The default finds
    nothing. A test that wants a container left behind passes [["c1"], []] (found, then gone after
    the stop) or [["c1"]] (it never goes away)."""

    def __init__(self, listings=None):
        self.listings = [list(x) if x is not None else None for x in (listings or [[]])]
        self.calls: list[tuple] = []

    def list(self, label):
        self.calls.append(("list", label))
        return self.listings.pop(0) if len(self.listings) > 1 else self.listings[0]

    def remove(self, cid):
        self.calls.append(("remove", cid))


# ---- the scripted bring-up ------------------------------------------------------------------------

def ev(n, *names):
    return [f"stages/{n}/evidence/{x}" for x in names or ("notes.txt",)]


# The gates compare the stage's copy of each template, and the sha256 its evidence carries, with the shipped file (orchard/stages.py).
TEMPLATE_TEXT = {name: path.read_text() for name, path in SHIPPED_TEMPLATES.items()}
TEMPLATE_SHA = {name: hashlib.sha256(text.encode()).hexdigest() for name, text in TEMPLATE_TEXT.items()}

DELTA = {"template_sha256": TEMPLATE_SHA["delta_triage.py"], "model": "Altworld/Hemmingway-1", "nearest_model": "Qwen/Qwen3.8-27B", "path": "weights-only",
         "differences": [{"area": a, "finding": "checked", "evidence": ev(0)}
                         for a in ("config", "tensors", "tensor_names", "tokenizer", "files",
                                   "generation_config")],
         "hazards": [{"area": a, "finding": "noted"} for a in ("tensor_cache", "drafter", "disk")]}


def note(n):
    return {"goal": "bring up Hemmingway-1", "stage": n, "evidence": ev(n),
            "next_action": "read the test output", "check_on_return": "the test exit code"}


def hw(n):
    return {"evidence/notes.txt": f"stage {n} plan",
            "hw_test.json": {"command": f"printenv > stages/{n}/evidence/devices.txt",
                             "deadline_s": 60},
            "handoff.json": note(n)}


def done(n):
    return ev(n, "hw-test-output.txt", "devices.txt")


# Stage 4 on the weights-only path: one test per chip configuration, each a small Python script in
# configs/<chips>/ that records the chips it was given and writes the swap report the gate reads.
FAKE_SWAP_TEST = """import json, os, pathlib
here = pathlib.Path(__file__).resolve().parent
(here / "evidence").mkdir(exist_ok=True)
keys = ("TT_VISIBLE_DEVICES", "ORCHARD_DEVICE_IDS", "ORCHARD_TEST_LABEL")
(here / "evidence" / "devices.txt").write_text("".join(f"{k}={os.environ.get(k)}\\n" for k in keys))
(here / "evidence" / "swap-check.json").write_text(json.dumps({"result_draft": {"top1_agreement": 0.94}}))
"""
SWAP_SCRIPTS = {1: "serve_and_compare.py", 2: "serve_and_compare.py", 4: "serve_and_compare_container.py"}


def fake_cache(n):
    """An absolute tensor cache path nothing creates (the fake tests never touch it)."""
    return f"/nonexistent/orchard-fake-cache/hemmingway-1/{n}chip/tt_cache"


def swap_prepare(caches=None, deadline=60):
    files = {"evidence/notes.txt": "stage 4 plan", "handoff.json": note(4),
             "hw_tests.json": {"tests": [{"chips": n, "script": s, "deadline_s": deadline}
                                         for n, s in SWAP_SCRIPTS.items()]}}
    for n, script in SWAP_SCRIPTS.items():
        files[f"configs/{n}/{script}"] = FAKE_SWAP_TEST
        # A container configuration (what the graft decision does not hold to a build), named the way a real one is.
        files[f"configs/{n}/swap_config.json"] = {"package": "fake/pkg", "profile": f"p{n}", "tt_cache": (caches or {}).get(n, fake_cache(n))}
    return files


def swap_entry(n, ok=True):
    """One configs entry of stage 4's result.json, as the weights-swap-configs skill writes it."""
    if not ok:
        return {"chips": n, "pass": False, "reason": "does not fit",
                "evidence": [f"stages/4/tests/{n}/output.txt"]}
    return {"chips": n, "pass": True, "kind": "container" if n == 4 else "bundle", "serves": True,
            "server_ready_s": 120.0, "coherent": True, "free_run_text": "The sea was calm.",
            "top1_agreement": 0.94, "n_tokens": 32, "cache_dir": fake_cache(n),
            "evidence": [f"stages/4/configs/{n}/evidence/swap-check.json", f"stages/4/tests/{n}/output.txt"]}


FILES = {
    (0, "run"): {"evidence/notes.txt": "configs, tensors and tokenizers compared", "delta.json": DELTA,
                 "delta_triage.py": TEMPLATE_TEXT["delta_triage.py"]},
    (1, "run"): {"evidence/notes.txt": "greedy decode matches", "reference_gate.py": TEMPLATE_TEXT["reference_gate.py"],
                 "evidence/summary.json": {"verdict": "pass", "template_sha256": TEMPLATE_SHA["reference_gate.py"],
                                           "checks": {n: True for n in ("loads", "tokenizer round trip", "decodes forward",
                                                                        "matches the card")}},
                 "reference.json": {"verdict": "pass", "checks": [
                     {"name": n, "pass": True, "evidence": ev(1)}
                     for n in ("loads", "tokenizer round trip", "decodes forward", "matches the card")]}},
    (2, "prepare"): hw(2),
    (2, "repair"): {},            # a full-port stage 2's repair round (issue 420): by default the coder changes nothing and the round ends
    # The fake run's delta says weights-only, so stage 2 runs the weights-swap-check skill.
    (2, "finish"): {"result.json": {"serves": True, "server_ready_s": 280.5, "coherent": True,
                                    "free_run_text": "The sea was calm that morning.",
                                    "top1_agreement": 0.94, "n_tokens": 32,
                                    "cache_dir": "cache/hemmingway-1/tt_cache", "evidence": done(2)}},
    (3, "prepare"): hw(3),
    (3, "finish"): {"result.json": {"parity": True, "top1": 0.97, "evidence": done(3)}},
    # The fake run's delta says weights-only, so stage 4 runs one test per chip configuration.
    (4, "prepare"): swap_prepare(),
    (4, "finish"): {"result.json": {"configs": [swap_entry(n) for n in SWAP_SCRIPTS]}},
    (5, "prepare"): hw(5),
    (5, "finish"): {"result.json": {"checks": {k: {"pass": True, "evidence": done(5)}
                                               for k in ("boots", "passkey", "canary")}}},
    (6, "prepare"): hw(6),
    (6, "finish"): {"result.json": {"numbers": [
        {"name": "decode", "value": 80.0, "unit": "tok/s/user", "label": "measured", "evidence": done(6)},
        {"name": "ttft", "value": None, "unit": "ms", "label": "TODO"}],
        "qualitative": {"evidence": done(6)}}},
    (8, "run"): {"bundle/RESULTS.md": "Stages 0 to 6 passed. Stage 7 was skipped.",
                 "bundle/RISKS.md": "ttft is TODO.",
                 "bundle/PUBLISH_COMMANDS.txt": "tt-model push example/hemmingway-1-p300\n"},
}

# A weights-only stage 2 result the gate refuses: the chip agrees with the reference on too few tokens.
SWAP_LOW = {"result.json": {**FILES[(2, "finish")]["result.json"], "top1_agreement": 0.1,
                            "evidence": ["stages/2/evidence/hw-test-output.txt"]}}

# Stage 2's finish when the supervisor names the functional-decoder skill (a full port, or a path
# the supervisor could not read).
DECODER_FINISH = {"result.json": {"pcc": 0.998, "argmax_match": True, "evidence": done(2)}}

# Stage 4's files when the supervisor names the mesh-shrink skill (a full port): one hw_test.json.
MESH_SHRINK = {"prepare": hw(4),
               "finish": {"result.json": {"configs": [{"chips": 2, "pass": True, "evidence": done(4)},
                                                      {"chips": 1, "pass": True, "evidence": done(4)}]}}}


def skill_named(request) -> str:
    return re.search(r"^## Skill: (\S+) ", request["messages"][0]["content"], re.M).group(1)


def where(request) -> tuple[int, str]:
    system = request["messages"][0]["content"]
    n = int(re.search(r"agent for stage (\d+) ", system).group(1))
    # The phase opens the user message (issue 888: the system message is the same in every phase, so a prefix cache can reuse it).
    user = next(m["content"] for m in request["messages"] if m["role"] == "user")
    return n, re.search(r"^Phase: (\w+)$", user, re.M).group(1)


def bringup(request, overrides=None):
    """The scripted model. A request without tools is a canary, answered with CANARY_ANSWER."""
    if "tools" not in request:
        return final(CANARY_ANSWER)
    key = where(request)
    default = FILES[key]
    if key == (2, "finish") and skill_named(request) == "functional-decoder":
        default = DECODER_FINISH
    elif key[0] == 4 and skill_named(request) == "mesh-shrink":
        default = MESH_SHRINK[key[1]]
    files = (overrides or {}).get(key, default)
    turns = [call("write_file", path=p, content=c if isinstance(c, str) else json.dumps(c))
             for p, c in files.items()] + [final(f"stage {key[0]} {key[1]} done")]
    return turns[min(turn(request), len(turns) - 1)]


FEEDBACK_HEAD = "The supervisor checked your stage's output and it does not pass yet."


def feedback_aware(stage, phase, bad_files):
    """A script that writes `bad_files` for (stage, phase) until the conversation holds the gate
    feedback; after the feedback it writes the stage's real files, counting turns from there."""
    def script(request):
        if "tools" in request and where(request) == (stage, phase):
            msgs = request["messages"]
            fb = [i for i, m in enumerate(msgs) if m["role"] == "user"
                  and (m.get("content") or "").startswith(FEEDBACK_HEAD)]
            if not fb:
                return bringup(request, overrides={(stage, phase): bad_files})
            return bringup(dict(request, messages=msgs[:2] + msgs[fb[-1]:]))
        return bringup(request)
    return script


# A hardware test that does not succeed. "exit" ends with code 4. "hang" sleeps past its one-second
# deadline, so the supervisor kills it and records timed_out true with no exit code.
FAILING_TEST_SCRIPTS = {"exit": "import sys\nprint('device init failed')\nsys.exit(4)\n",
                        "hang": "import time\ntime.sleep(60)\n"}


def hw_failing(n, mode):
    return {"evidence/notes.txt": f"stage {n} plan", "fail_test.py": FAILING_TEST_SCRIPTS[mode],
            "hw_test.json": {"command": f"python3 stages/{n}/fail_test.py",
                             "deadline_s": 60 if mode == "exit" else 1},
            "handoff.json": note(n)}


# The honest weights-swap result after a failed hardware test: serves false, the failure text, and
# no measured numbers. The gate refuses it, as it should.
SWAP_FAILED = {"result.json": {"serves": False, "failure": "device init failed (exit code 4)",
                               "coherent": None, "n_tokens": None, "top1_agreement": None,
                               "server_ready_s": None,
                               "evidence": ["stages/2/evidence/hw-test-output.txt"]}}


def test_fails_until_escalated(stage, mode, finish=None):
    """A script whose hardware test for `stage` fails (see FAILING_TEST_SCRIPTS) and whose finish
    step writes `finish` (SWAP_FAILED by default), until the context shows the stage was escalated.
    The escalated attempt runs the normal bring-up. An escalate entry shows in the context as
    "stage N escalate" and a stage_end as "stage N: escalate"; either one counts, so an attempt
    resumed after a kill between the two is also treated as escalated."""
    def script(request):
        if "tools" in request and where(request)[0] == stage:
            ctx = request["messages"][1]["content"]
            if f"stage {stage} escalate" not in ctx and f"stage {stage}: escalate" not in ctx:
                return bringup(request, overrides={(stage, "prepare"): hw_failing(stage, mode),
                                                   (stage, "finish"): finish or SWAP_FAILED})
        return bringup(request)
    return script


test_fails_until_escalated.__test__ = False      # a helper whose name pytest would collect


def closed_port() -> int:
    """A local port with nothing listening on it."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def write_tiers(path, chips_endpoint: str, cpu_endpoint: str):
    """The operator's tier layout: large and small are the same model on 4 and 2 chips, and only
    the large one is serving (the small endpoint has nothing listening). The CPU tier is separate."""
    text = "\n".join([
        '[tiers.large]', 'role = "plan"', f'endpoint = "{chips_endpoint}"', 'model = "qwen-27b"',
        'placement = "chips"',
        '[tiers.small]', 'role = "run"', f'endpoint = "http://127.0.0.1:{closed_port()}/v1"',
        'model = "qwen-27b"', 'placement = "chips"',
        '[tiers.cpu]', 'role = "stand-in"', f'endpoint = "{cpu_endpoint}"', 'model = "cpu-model"',
        'placement = "cpu"',
        '[stages.0]', 'run = "large"', '[stages.1]', 'run = "small"',
        '[stages.2]', 'run = "small"', 'diagnose = "large"', '[stages.3]', 'run = "small"',
        'diagnose = "large"', '[stages.4]', 'run = "small"', 'plan = "large"', 'diagnose = "large"',
        '[stages.5]', 'run = "small"', '[stages.6]', 'run = "small"', '[stages.7]', 'run = "none"',
        '[stages.8]', 'run = "small"', '[escalation]', 'default = "large"', ""])
    path.write_text(text)
    return path


EXISTING = ("model-bringup", "functional-decoder", "full-model", "mesh-shrink", "multichip",
            "tt-device-usage", "vllm-integration", "qualitative-check", "benchmark-model")


def stub_skills(root):
    """Stand-ins for the installed tt-model-bringup skills, in the plugin's folder layout."""
    for name in EXISTING:
        (root / name).mkdir(parents=True, exist_ok=True)
        (root / name / "SKILL.md").write_text(f"# {name}\nStub for tests.\n")
    return root


def argv(tmp_path, tiers, chips_endpoint: str, chips=4):
    port = chips_endpoint.rsplit(":", 1)[1].split("/")[0]
    return ["run", "--model", "Altworld/Hemmingway-1", "--run-dir", str(tmp_path / "run"),
            "--tiers", str(tiers), "--coder-target", "fake/qwen-coder", "--coder-port", port,
            "--coder-chips", str(chips), "--input", "base=/models/base",
            "--skills-dir", str(stub_skills(tmp_path / "plugin-skills"))]


def plenty(path):
    from collections import namedtuple
    return namedtuple("U", "total used free")(0, 0, 10 ** 15)


class StuckClock(FakeClock):
    """A FakeClock that fails the test once the run has waited more than a simulated day. A run
    that waits for an operator nobody plays, or for a lease that never comes, fails here instead
    of hanging."""

    def sleep(self, s):
        super().sleep(s)
        if sum(self.sleeps) > 86400:
            raise AssertionError("the run waited more than a simulated day; it is stuck")


def clock():
    return StuckClock(time.time())


# A step that uses up its whole turn budget (the second-model run's stage 0): it writes one evidence
# file on its first turn (unless evidence=False), then a new note outside evidence/ on every turn,
# and never ends. When the conversation holds the supervisor's wrap-up message it writes `wrapup`
# (by default the stage's real files without the evidence) and finishes, counting turns from that
# message. wrapup="keep-going" keeps writing notes through the wrap-up too. An escalated attempt
# runs the normal bring-up.
WRAPUP_HEAD = "Your turn budget for this step is used up."


def exhausting(stage, phase, *, evidence=True, wrapup=None):
    def script(request):
        if "tools" in request and where(request) == (stage, phase):
            ctx = request["messages"][1]["content"]
            if f"stage {stage} escalate" in ctx or f"stage {stage}: escalate" in ctx:
                return bringup(request)
            msgs = request["messages"]
            wu = [i for i, m in enumerate(msgs) if m["role"] == "user"
                  and (m.get("content") or "").startswith(WRAPUP_HEAD)]
            if wu and wrapup != "keep-going":
                files = wrapup if wrapup is not None else {
                    k: v for k, v in FILES[(stage, phase)].items() if not k.startswith("evidence/")}
                return bringup(dict(request, messages=msgs[:2] + msgs[wu[-1]:]),
                               overrides={(stage, phase): files})
            k = turn(request)
            if k == 0 and evidence:
                return call("write_file", path="evidence/notes.txt", content="configs compared")
            return call("write_file", path=f"notes/{k}.txt", content=f"turn {k}")
        return bringup(request)
    return script
