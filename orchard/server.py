# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Start, stop, check and question the model server that holds a board.

This module owns the server side of a park (spec section 6, steps 3 and 5): starting the coder,
stopping it, confirming with the server's own tooling that it has stopped before any reset, and
asking it the canary. It never calls tt-smi. tt-model has no command that lists running servers,
so a stop is confirmed with docker, ps, pgrep, ss and curl, as the gozer-park skill describes
(checked on this box on 2026-10-02 against the Audio8 container).

Three kinds of server:
- "container": a v5.1 container package. `tt-model serve --detach` starts it, pinned to the leased
  chips with --device-id; docker shows it; it is never the supervisor's descendant, so gozer shows
  its chips HELD-FOREIGN while it runs.
- "bundle": a v5/v6 bundle. `tt-model serve` runs in the foreground, so it is started as a child in
  its own session. Its pid is then its process group id, and pgrep -g covers the vLLM workers it
  starts. It stays the supervisor's descendant, which gozer counts as the owner's own work.
- "process": any other command, started the same way and stopped with SIGTERM to its group. The
  CPU stand-in, the park check and the tests use it.

tt-model requires the --device-id count to match the profile's chip count. gozer grants whole
boards, so a 1-chip profile on a board lease fails to start; plan 4 picks profiles that use the
whole lease.
"""
from __future__ import annotations

import os
import re
import signal
import subprocess
import time
from dataclasses import dataclass, field
from typing import Protocol

from orchard.adapters import Lease
from orchard.canary import ask as canary_ask
from orchard.canary import post_json
from orchard.commands import run_command
from orchard.defaults import (BOOT_STALL_S, CMD_TIMEOUT_S, READY_POLL_S, STANDIN_READY_S, START_TIMEOUT_S,
                              STOP_TIMEOUT_S)

KINDS = ("container", "bundle", "process")
CURL_COULD_NOT_CONNECT = 7     # curl's exit code when nothing accepts the connection
READ_PIDS_BYTES = 65536        # /proc/driver/tenstorrent/N/pids lists one pid per line; this bounds a hostile one
# `tt-model stop` says so when docker had to SIGKILL and it reset the mesh itself, from a
# throwaway container (`tt-model stop --help`). Its clean output has no such word.
MESH_RESET_TEXT = re.compile(r"\breset", re.IGNORECASE)
# `tt-model serve` refuses with "<container> is already running" when that container exists.
ALREADY_RUNNING = re.compile(r"already running", re.IGNORECASE)
# `tt-model serve` refuses with "chip(s) 0, 1 already in use by another container" when a container holds those chips. tt-model counts a
# stopped container too, so a coder container left as `Exited` by an earlier boot produces this text with the chips healthy (issue 417).
IN_USE = re.compile(r"already in use by another container", re.IGNORECASE)


# The refusal's own words, which the block classifier reads to tell a container that holds the chips from a chip that is at fault
# (orchard/blocked.py `CONTAINER_HOLDS_MARK`; tests/test_coder_cache_round3.py checks that the two agree). The message starts with them, so
# the diagnostic that follows can be cut or can miss the line without losing the classification.
IN_USE_MARK = "in use by another container"
CHIPS_HELD_WINDOW = 200       # characters kept on each side of the refusal in the output that held it


def chips_held_message(returncode: int, stderr: str, stdout: str) -> str:
    """The text of a `ServerChipsHeld`: the fixed marker first, then the stretch of output around the refusal (found in either stream, in any
    case), so a long warning in the other stream, or a refusal late in a long line, still gives an exact and bounded diagnostic."""
    both = f"{stderr}\n{stdout}"
    found = IN_USE.search(both)
    around = both[max(0, found.start() - CHIPS_HELD_WINDOW):found.end() + CHIPS_HELD_WINDOW] if found else both[:CHIPS_HELD_WINDOW]
    return f"chips already {IN_USE_MARK} (tt-model serve exited {returncode}): {' '.join(around.split())}"


class ServerError(Exception):
    """The server could not be started, or exited."""


class ServerStarting(ServerError):
    """The start timed out, and the stop checks show something coming up. Start nothing else."""


class ServerNotOwned(ServerError):
    """The start was refused because a container of the same name already runs. Another process
    owns it, so this run must not stop it."""


class ServerChipsHeld(ServerNotOwned):
    """`tt-model serve` refused because a container (running or stopped) holds the chips it was asked to use. It is a kind of not-owned
    refusal, so every handler that records a refusal (the park and restore path as well as the supervisor's start) persists it."""


class ServerWrongChips(ServerError):
    """A bare-metal server answered /health but holds a different set of chips than its lease (issue 887). The engine of a bundle that
    reads TT_LAB_DEVICES opens the first chips it finds when the variable is missing, so a start that carries only the lease's address
    list can land on chips another agent leased. `check` is the evidence (see ServerControl._check_chips)."""
    def __init__(self, message: str, check: dict):
        super().__init__(message)
        self.check = check


class NotReady(ServerError):
    """The absolute deadline of the boot passed. `log_tail` is the end of the container log (a container server only, else empty)."""
    def __init__(self, waited_s: float, detail: str = "", log_tail: str = ""):
        super().__init__(f"not ready after {waited_s} s {detail}".strip())
        self.waited_s = waited_s
        self.log_tail = log_tail


class BootStalled(ServerError):
    """The container log has not grown for `stalled_s` seconds and /health still does not answer (issue 578)."""
    def __init__(self, waited_s: float, stalled_s: float, log_tail: str = ""):
        super().__init__(f"the container log did not grow for {round(stalled_s)} s and /health did not answer "
                         f"(waited {round(waited_s)} s)")
        self.waited_s, self.stalled_s, self.log_tail = waited_s, stalled_s, log_tail


class CoderExited(ServerError):
    """The container is no longer running while the boot waits for it (issue 487). `exit_code` is docker's, None when it could not be read."""
    def __init__(self, waited_s: float, status: str, exit_code: int | None, log_tail: str = ""):
        super().__init__(f"the container is {status} (exit code {exit_code}) {round(waited_s)} s into the boot")
        self.waited_s, self.status, self.exit_code, self.log_tail = waited_s, status, exit_code, log_tail


def container_name_for(target: str, profile: str) -> str:
    """The name tt-model gives the container of a package: tt-model-<name>-<profile> (gozer-park skill). The preflight uses it to look
    for a leftover container before a start."""
    return f"tt-model-{target.rsplit('/', 1)[-1]}-{profile}"


@dataclass(frozen=True)
class ServerSpec:
    target: str                    # tt-model package or bundle id (org/name); a label for "process"
    kind: str
    port: int
    model: str                     # the model name the OpenAI API expects, for the canary
    profile: str = "default"
    image_id: str | None = None    # what `tt-model list` prints as `image <id>`
    argv: tuple[str, ...] = ()     # "process" only
    # How many of the leased chips the server uses (the first ones of the lease), or None for all of them. A board lease can hold more chips
    # than the server uses: `acquire(1)` grants the whole board. A bare-metal server gets this many device numbers in TT_LAB_DEVICES and the
    # chip check expects it to hold exactly these (issue 887, review of PR 894).
    chips: int | None = None

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"server kind must be one of {KINDS}, got {self.kind!r}")
        if not 0 < self.port < 65536:
            raise ValueError(f"bad port {self.port}")
        if self.kind == "process" and not self.argv:
            raise ValueError("a process server needs argv")
        if self.chips is not None and (not isinstance(self.chips, int) or isinstance(self.chips, bool) or self.chips < 1):
            raise ValueError(f"chips must be a positive whole number or None, got {self.chips!r}")

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def container_name(self) -> str:
        return container_name_for(self.target, self.profile)


@dataclass(frozen=True)
class StopCheck:
    stopped: bool
    checks: dict[str, bool] = field(hash=False)        # True means "shows nothing running"
    evidence: dict[str, dict] = field(hash=False)


def proc_identity(pid: int, proc_root: str = "/proc") -> tuple[str | None, int] | None:
    """(boot id, start time) of a process, or None when it does not exist.

    The start time is field 22 of /proc/<pid>/stat, in clock ticks since boot. A pid can be reused
    by an unrelated process, but not with the same start time on the same boot, so the pair says
    whether a recorded pid is still the process orchard started.
    """
    try:
        with open(f"{proc_root}/{pid}/stat") as f:
            stat = f.read()
        # The command name is field 2, in parentheses, and may hold spaces and parentheses itself.
        # Count fields from the last ")": field 3 is the first one after it.
        start = int(stat[stat.rindex(")") + 1:].split()[19])
    except (OSError, ValueError, IndexError):
        return None
    try:
        with open(f"{proc_root}/sys/kernel/random/boot_id") as f:
            boot = f.read().strip() or None
    except OSError:
        boot = None
    return boot, start


def proc_pgrp(pid: int, proc_root: str = "/proc") -> int | None:
    """The process group of a pid (field 5 of /proc/<pid>/stat), or None when it cannot be read."""
    try:
        with open(f"{proc_root}/{pid}/stat") as f:          # hardening: ok a /proc stat file, a few hundred bytes; safeio cannot size one
            stat = f.read()
        return int(stat[stat.rindex(")") + 1:].split()[2])
    except (OSError, ValueError, IndexError):
        return None


def spawn_session(argv, env, log_path=None) -> subprocess.Popen:
    out = open(log_path, "ab") if log_path else subprocess.DEVNULL
    try:
        return subprocess.Popen(list(argv), env=env, stdin=subprocess.DEVNULL, stdout=out,
                                stderr=subprocess.STDOUT, start_new_session=True)
    finally:
        if log_path:
            out.close()


class ServerControl:
    def __init__(self, spec: ServerSpec, *, run=run_command, spawn=spawn_session,
                 killpg=os.killpg, http=post_json, clock=time.monotonic, sleep=time.sleep,
                 tt_model: str = "tt-model", docker: str = "docker",
                 timeout: float = CMD_TIMEOUT_S, stop_timeout: float = STOP_TIMEOUT_S,
                 start_timeout: float = START_TIMEOUT_S, ready_poll_s: float = READY_POLL_S,
                 log_path: str | None = None, proc_root: str = "/proc", identity=None,
                 stall_s: float | None = BOOT_STALL_S):
        self.spec = spec
        # How long a container's log may stay silent while /health is down before wait_ready gives up; None or 0 turns the check off.
        self.stall_s = stall_s
        self.proc_root = proc_root
        # identity(pid) -> (boot id, start time) or None; tests replace it.
        self.identity = identity or (lambda pid: proc_identity(pid, self.proc_root))
        self.run, self.spawn, self.killpg, self.http = run, spawn, killpg, http
        self.clock, self.sleep = clock, sleep
        self.tt_model, self.docker = tt_model, docker
        self.timeout, self.stop_timeout, self.ready_poll_s = timeout, stop_timeout, ready_poll_s
        self.start_timeout = start_timeout
        self.log_path = log_path
        self.proc = None                                  # our child, when we started it
        self.pid: int | None = None
        self.pgid: int | None = None
        self.dev_indices: tuple[int, ...] | None = None   # None: unknown, so any device counts
        # What the chip check found after the last wait_ready of a process or bundle server (None: no check applied).
        self.chip_check: dict | None = None
        self.start_time: int | None = None                # of the process we started or adopted
        self.boot_id: str | None = None
        # What adopt() found out about a "process" server: "unknown" (we started it, or it is not
        # a process server), "match", "unverified" (the record has no start time) or "gone".
        self.adopted_identity = "unknown"
        # Who owns the container: True once our `tt-model serve` exited 0, False once it was refused
        # because the container already ran, None before either (and for records written before
        # this field existed). stop() does nothing when it is False.
        self.owned: bool | None = None

    # ---- ledger form --------------------------------------------------------------------------

    def record(self) -> dict:
        return {"kind": self.spec.kind, "target": self.spec.target, "port": self.spec.port,
                "pid": self.pid, "pgid": self.pgid,
                "start_time": self.start_time, "boot_id": self.boot_id,
                "dev_indices": None if self.dev_indices is None else list(self.dev_indices),
                "owned": self.owned}

    def adopt(self, record: dict) -> str | None:
        """Take over a server a previous supervisor started, from its ledger record.

        Returns a notice for the ledger when the recorded process cannot be confirmed as the one
        orchard started, and None otherwise. A "process" server is stopped with a signal to its
        group, so it is signalled only when the pid still has the recorded start time on the same
        boot. When it does not, the process counts as gone: the pid may belong to an unrelated
        process now. The port checks still run. A group whose leader is gone but whose members
        linger is not found by this; that is the price of never signalling a stranger.
        """
        self.proc = None
        self.pid, self.pgid = record.get("pid"), record.get("pgid")
        self.start_time, self.boot_id = record.get("start_time"), record.get("boot_id")
        devs = record.get("dev_indices")
        self.dev_indices = None if devs is None else tuple(int(i) for i in devs)
        self.adopted_identity = "unknown"
        # A refusal this process saw is newer than any ledger record, so it is kept.
        self.owned = False if self.owned is False else record.get("owned")
        if self.spec.kind != "process" or self.pid is None:
            return None
        if self.start_time is None:
            self.adopted_identity = "unverified"
            return (f"the recorded {self.spec.target} pid {self.pid} has no start time, so it is "
                    "not signalled")
        return None if self._identity_matches() else (
            f"the recorded {self.spec.target} pid {self.pid} is not the process orchard started "
            f"(start time {self.start_time}, now {self.identity(self.pid)}); treated as gone and "
            "not signalled")

    def _identity_matches(self) -> bool:
        """Does the recorded pid still have the recorded start time? Sets adopted_identity."""
        ok = self.identity(self.pid) == (self.boot_id, self.start_time)
        self.adopted_identity = "match" if ok else "gone"
        return ok

    # ---- start and stop -----------------------------------------------------------------------

    def _env(self, lease: Lease | None) -> dict:
        env = dict(os.environ)
        env.pop("TT_VISIBLE_DEVICES", None)      # a server without a lease sees no chip list
        env.pop("TT_LAB_DEVICES", None)          # nor a number list left in the operator's shell
        if lease is not None:
            env.update(lease.env)
            if self.spec.kind == "container":
                env.pop("TT_LAB_DEVICES", None)      # a grant's env may carry it (the gozer adapter keeps every key); a container is pinned by --device-id
            elif lease.dev_indices:
                # A bare-metal engine reads TT_LAB_DEVICES and ignores TT_VISIBLE_DEVICES (issue 887), so the lease decides here whatever
                # the adapter put in env. A container is pinned by `--device-id` instead.
                env["TT_LAB_DEVICES"] = ",".join(str(i) for i in self._execution_set(lease.dev_indices))
        return env

    def _execution_set(self, devices) -> tuple[int, ...]:
        """The chips the server uses: the first `spec.chips` of the lease's chips, or all of them."""
        devices = tuple(int(i) for i in devices)
        n = self.spec.chips
        return devices[:n] if n else devices

    def start(self, lease: Lease | None) -> None:
        s = self.spec
        self.owned = None             # a new attempt: nothing is known about who owns the container yet
        self.chip_check = None
        if s.kind == "container":
            if lease is None:
                raise ServerError("a container server needs a lease")
            # --device-id pins the container to the leased chips. Without it tt-model picks free
            # chips itself, which may be on a board this lease does not hold.
            argv = [self.tt_model, "serve", s.target, "--detach", "--local-only",
                    "--no-update-check", "--port", str(s.port), "--profile", s.profile,
                    "--device-id", ",".join(str(i) for i in lease.dev_indices)]
            # The start has its own budget and is never killed: a killed `tt-model serve` can leave
            # docker bringing the container up while the caller believes it failed.
            self.dev_indices = tuple(lease.dev_indices)
            res = self.run(argv, self.start_timeout, env=self._env(lease), kill_on_timeout=False)
            if res.timed_out:
                check = self.confirm_stopped()
                if not check.stopped:
                    raise ServerStarting(f"tt-model serve still running after {self.start_timeout} s "
                                         f"and the server is coming up ({check.checks}); "
                                         "not starting another")
                raise ServerError(f"tt-model serve still running after {self.start_timeout} s and "
                                  "nothing came up")
            if res.returncode != 0:
                text = (res.stderr.strip() or res.stdout.strip())[:500]
                if ALREADY_RUNNING.search(res.stderr + res.stdout):
                    # A container of this name belongs to someone else: leave it alone.
                    self.owned = False
                    raise ServerNotOwned(
                        f"{s.container_name} already runs and another process owns it; this run did "
                        f"not start it and will not stop it ({text})")
                if IN_USE.search(res.stderr + "\n" + res.stdout):
                    # Someone's container holds the chips, so this start launched nothing. Not ours to stop or to reset under.
                    self.owned = False
                    raise ServerChipsHeld(chips_held_message(res.returncode, res.stderr, res.stdout))
                raise ServerError(f"tt-model serve exited {res.returncode}: "
                                  f"{(res.stderr.strip() or res.stdout.strip())[:500]}")
        else:
            argv = (list(s.argv) if s.kind == "process" else
                    [self.tt_model, "serve", s.target, "--local-only", "--no-update-check",
                     "--port", str(s.port)])
            self.proc = self.spawn(argv, self._env(lease), self.log_path)
            # start_new_session made the child a process group leader: its pid is its group id.
            self.pid = self.pgid = self.proc.pid
            ident = self.identity(self.pid)
            self.boot_id, self.start_time = ident if ident else (None, None)
        self.dev_indices = tuple(lease.dev_indices) if lease is not None else ()
        self.owned = True

    def limit_devices(self, dev_indices) -> None:
        """Make the stop check's device test cover only these chips.

        A resume on a smaller coder profile relaunches the coder on fewer chips than the earlier
        lease held. The adopted record lists every chip of that lease, so a container that another
        session runs on one of the extra chips would count as holding our device. The caller names
        the chips the relaunched coder will hold. The check for our own container (docker ps by
        name, image and port) is not affected."""
        self.dev_indices = tuple(int(i) for i in dev_indices)

    def stop(self) -> dict:
        s = self.spec
        if self.owned is False:
            # The start was refused because someone else's container runs. No stop call is made.
            return {"how": "not stopped: another process owns the container", "skipped": True}
        if s.kind == "process":
            return self._signal_group()
        argv = [self.tt_model, "stop", s.target] + (["--profile", s.profile]
                                                     if s.kind == "container" else [])
        res = self.run(argv, self.stop_timeout)
        if self.proc is not None:
            self.proc.poll()          # reap a bundle's `tt-model serve`
        # A mesh reset by tt-model runs outside gozer, so the caller waits longer for quiet chips.
        out = {**res.record(), "mesh_reset": bool(MESH_RESET_TEXT.search(res.stdout + res.stderr))}
        if s.kind == "bundle" and res.returncode != 0:
            # tt-model 0.1.0 stops container packages only and refuses a bundle, which left the
            # bundle serving on its lease (2026-10-07). We started its `tt-model serve` as a group
            # leader, so stop the group the way a process server is stopped.
            out["signalled"] = self._signal_group()
        return out

    def _signal_group(self) -> dict:
        if self.pgid is None:
            return {"how": "not started"}
        if self.proc is None:
            # Adopted from the ledger: the pid may have been reused since. Check again now.
            if self.start_time is None or not self._identity_matches():
                return {"how": "not signalled: the recorded pid is not the process orchard started"}
        try:
            self.killpg(self.pgid, signal.SIGTERM)
        except ProcessLookupError:
            return {"how": "already gone"}
        if self.proc is None:
            return {"how": "SIGTERM (adopted; the stop checks decide)"}
        deadline = self.clock() + self.stop_timeout
        while self.clock() < deadline:
            if self.proc.poll() is not None:
                return {"how": "SIGTERM"}
            self.sleep(0.2)
        try:
            self.killpg(self.pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        return {"how": "SIGKILL"}

    # ---- confirming the stop ------------------------------------------------------------------

    def confirm_stopped(self) -> StopCheck:
        checks: dict[str, bool] = {}
        ev: dict[str, dict] = {}
        if self.proc is not None:
            # An exited child stays a zombie until it is waited for, and ps lists zombies.
            self.proc.poll()
        if self.spec.kind == "container":
            self._check_docker(checks, ev)
        else:
            self._check_process(checks, ev)
        self._check_port(checks, ev)
        return StopCheck(all(checks.values()), checks, ev)

    def find_container_rows(self) -> list[tuple[str, str, str]] | None:
        """(name, state, id) of each container whose name is exactly this server's container name, from `docker ps -a`; None when docker
        did not answer. Read only."""
        name = self.spec.container_name
        ls = self.run([self.docker, "ps", "-a", "--filter", f"name={name}", "--format", "{{.Names}} {{.State}} {{.ID}}"], self.timeout)
        if ls.returncode != 0:
            return None
        rows = [ln.split() for ln in ls.stdout.splitlines()]
        return [(p[0], p[1] if len(p) > 1 else "", p[2] if len(p) > 2 else "") for p in rows if p[:1] == [name]]

    def find_container(self) -> list[tuple[str, str]] | None:
        """(name, state) of each container whose name is exactly this server's container name; None when docker did not answer."""
        rows = self.find_container_rows()
        return None if rows is None else [(n, st) for n, st, _ in rows]

    def remove_container(self, *, even_if_unowned: bool = False, only_id: str | None = None) -> dict | None:
        """Remove the stopped container of this server, once the caller has confirmed the stop (issue 417). A container that docker killed
        without an exit event, or that died during a boot, stays on disk under its name, and `tt-model serve` refuses to start while that
        name exists. Only a container package is touched, only a container whose name is exactly ours, never one that is running (the
        listing is checked here and `docker rm` runs without `-f`), and not after a refusal that said another process owns the container
        (`owned` is False) unless the caller knows the container is this run's own (`even_if_unowned`). An unknown owner (a start that
        failed for another reason, or a ledger record without the field) counts as ours: tt-model made the container under our name.
        `only_id` makes the removal conditional on the listed container having that id (the id this run recorded when it created the container), so a
        container that took the name since is left alone. Returns what was found and done, or None when there was nothing to do."""
        name = self.spec.container_name
        if self.spec.kind != "container" or (self.owned is False and not even_if_unowned):
            return None
        found = self.find_container_rows()
        if found is None:
            return {"container": name, "listed": False}
        states = [st for _, st, _ in found]
        if not states:
            return None
        if "running" in states:
            return {"container": name, "removed": False, "why": "it is running"}
        verified = [i for _, _, i in found if i and (only_id is None or i.startswith(only_id) or only_id.startswith(i))]
        if only_id is not None and not verified:
            return {"container": name, "removed": False, "why": "it is not the container this run created"}
        # `docker rm` runs on the id that was listed and checked: the name can move to another container between the listing and the
        # removal. A listing without ids (an older docker format) falls back to the exact name.
        rm = self.run([self.docker, "rm", verified[0] if verified else name], self.timeout)
        return {"container": name, "state": states[0], "removed": rm.returncode == 0, "stderr": rm.stderr.strip()[-200:]}

    def _is_mine(self, line: str) -> bool:
        parts = line.split(None, 3)
        if len(parts) < 3:
            return False
        image, name = parts[1], parts[2]
        ports = parts[3] if len(parts) > 3 else ""
        return (name == self.spec.container_name
                or (self.spec.image_id is not None and self.spec.image_id in image)
                or f":{self.spec.port}->" in ports)

    def _maps_our_device(self, paths: list[str], mine: bool) -> bool:
        # tt-model maps the whole directory in some cases. Another agent's container can do the
        # same (common for inference-server style runs). Such a container can open our chips, and
        # if it runs as root gozer cannot see it. The check accepts that risk: only our own
        # container's whole-directory mapping blocks. The notice that names the other container
        # (handoff.py, _wait_stopped) is the only signal an operator gets.
        if "/dev/tenstorrent" in paths:
            return mine
        if self.dev_indices is None:               # unknown chips: any device counts
            return any(p.startswith("/dev/tenstorrent/") for p in paths)
        return any(p == f"/dev/tenstorrent/{i}" for i in self.dev_indices for p in paths)

    def _check_docker(self, checks: dict, ev: dict) -> None:
        ps = self.run([self.docker, "ps", "--format", "{{.ID}} {{.Image}} {{.Names}} {{.Ports}}"],
                      self.timeout)
        mine = [ln for ln in ps.stdout.splitlines() if self._is_mine(ln)]
        mine_ids = [ln.split()[0] for ln in mine]
        checks["docker_ps"] = ps.returncode == 0 and not mine
        ev["docker_ps"] = {**ps.record(), "matching": mine}
        ids = self.run([self.docker, "ps", "-q"], self.timeout)
        id_list = ids.stdout.split()
        held, others, inspect_ok = [], [], True
        if ids.returncode == 0 and id_list:
            # A privileged container or one with a mounted /dev may list no device, so this check
            # runs in addition to the one above. Each line: full id, name, mapped device paths.
            ins = self.run([self.docker, "inspect", "--format",
                            "{{.Id}} {{.Name}} {{range .HostConfig.Devices}}{{.PathOnHost}} {{end}}",
                            *id_list], self.timeout)
            inspect_ok = ins.returncode == 0
            for ln in ins.stdout.splitlines():
                parts = ln.split()
                if len(parts) < 2:
                    continue
                is_mine = any(parts[0].startswith(i) for i in mine_ids)
                if self._maps_our_device(parts[2:], is_mine):
                    held.append(ln)
                elif "/dev/tenstorrent" in parts[2:]:
                    others.append(parts[1].lstrip("/"))
            ev["docker_inspect"] = {**ins.record(), "holding": held,
                                    "others_with_all_devices": others}
        checks["docker_devices"] = ids.returncode == 0 and inspect_ok and not held

    def _check_process(self, checks: dict, ev: dict) -> None:
        if self.pid is None or self.pgid is None:
            checks["process"] = False
            ev["process"] = {"error": "no pid recorded for this server"}
            return
        if self.spec.kind == "process" and self.adopted_identity == "gone":
            # The recorded process is not running any more (its pid is free or reused). ps and
            # pgrep would describe a stranger, so they are not asked.
            checks["process"] = checks["process_group"] = True
            ev["process"] = {"note": "the recorded process is gone; its pid has another start time"}
            return
        ps = self.run(["ps", "-p", str(self.pid), "-o", "pid="], self.timeout)
        checks["process"] = ps.returncode == 1 and not ps.stdout.strip()
        # pgrep -g matches process group ids, not command lines, so it cannot match itself.
        pg = self.run(["pgrep", "-g", str(self.pgid)], self.timeout)
        checks["process_group"] = pg.returncode == 1 and not pg.stdout.strip()
        ev["ps"], ev["pgrep"] = ps.record(), pg.record()

    def _check_port(self, checks: dict, ev: dict) -> None:
        ss = self.run(["ss", "-ltn", f"( sport = :{self.spec.port} )"], self.timeout)
        # ss exits 0 whether or not it finds a listener, so read the rows after the header.
        listening = [ln for ln in ss.stdout.splitlines()[1:] if ln.strip()]
        checks["port_closed"] = ss.returncode == 0 and not listening
        curl = self.run(["curl", "-sS", "--max-time", "3", f"{self.spec.endpoint}/health"],
                        self.timeout)
        # 0 means a server answered. 28 means something accepted and did not answer in time.
        # Only "could not connect" confirms that nothing listens.
        checks["health_refused"] = curl.returncode == CURL_COULD_NOT_CONNECT
        ev["ss"], ev["curl"] = ss.record(), curl.record()

    # ---- readiness and the canary -------------------------------------------------------------

    # ---- what a container boot shows while it waits (issues 487 and 578) ---------------------------------------------------------

    def container_state(self) -> tuple[str, int | None] | None:
        """(docker state, exit code) of this server's container from `docker inspect`; None when docker did not answer or the container
        is not found. Read only."""
        res = self.run([self.docker, "inspect", "--format", "{{.State.Status}} {{.State.ExitCode}}", self.spec.container_name], self.timeout)
        parts = res.stdout.split() if res.returncode == 0 else []
        if not parts:
            return None
        try:
            code = int(parts[1]) if len(parts) > 1 else None
        except ValueError:
            code = None
        return parts[0], code

    def log_marker(self) -> str | None:
        """The last container log line with its timestamp: it changes whenever the log grows. None when docker could not read the log, which
        is no evidence either way."""
        res = self.run([self.docker, "logs", "--tail", "1", "--timestamps", self.spec.container_name], self.timeout)
        return f"{res.stdout}\n{res.stderr}".strip() if res.returncode == 0 else None

    def log_tail(self, lines: int = 40, limit: int = 400_000) -> str:
        """The last lines of the container log (both streams), bounded to the last `limit` characters. Empty when docker could not read it.
        The bound is a memory guard, large enough to keep whole lines: the caller redacts the whole text first and cuts it to the size it
        wants afterwards, because a cut made first can remove the prefix a credential is recognised by (review of PR 580)."""
        res = self.run([self.docker, "logs", "--tail", str(lines), self.spec.container_name], self.timeout)
        if res.returncode != 0:
            return ""
        return f"{res.stdout}\n{res.stderr}".strip()[-limit:]

    def wait_ready(self, budget_s: float) -> float:
        """Wait for /health to answer 200. A container server also gives up early in two cases: its container is no longer running
        (CoderExited), or its log has not grown for `stall_s` seconds (BootStalled). `budget_s` is the absolute deadline (NotReady)."""
        t0 = self.clock()
        watch = self.spec.kind == "container"
        marker, last_change = None, t0
        while True:
            if self.proc is not None and self.proc.poll() is not None:
                raise ServerError(f"the server exited with code {self.proc.returncode} "
                                  "before it was ready")
            r = self.run(["curl", "-sS", "-o", "/dev/null", "-w", "%{http_code}", "--max-time", "3",
                          f"{self.spec.endpoint}/health"], self.timeout)
            if r.returncode == 0 and r.stdout.strip() == "200":
                self._check_chips()
                return round(self.clock() - t0, 3)
            waited = self.clock() - t0
            if watch:
                state = self.container_state()
                if state is not None and state[0] in ("exited", "dead"):
                    raise CoderExited(waited, state[0], state[1], self.log_tail())
                if self.stall_s:
                    now_marker = self.log_marker()
                    if now_marker is None or now_marker != marker:
                        marker, last_change = now_marker, self.clock()
                    elif self.clock() - last_change >= self.stall_s:
                        raise BootStalled(waited, self.clock() - last_change, self.log_tail())
            if waited >= budget_s:
                raise NotReady(round(waited, 3), r.stderr.strip()[:300], self.log_tail() if watch else "")
            self.sleep(self.ready_poll_s)

    def _check_chips(self) -> None:
        """After /health answers, compare the chips this server holds with its lease (issue 887).

        Applies to a process or bundle server started with a lease. Reads /proc/driver/tenstorrent/N/pids, which lists the pids that hold
        chip N, and counts the pids that are the server (the pid orchard started or any process in its group: `tt-model serve` forks the
        engine into the same group). Another process's hold on a chip is not this server's and is ignored. A box without the driver
        directory, and a chip whose list cannot be read, are reported as not checked and never fail the start. Sets `chip_check`; raises
        ServerWrongChips when the held set differs from the lease."""
        self.chip_check = None
        if self.spec.kind == "container" or not self.dev_indices or self.pid is None:
            return
        if self.proc is None and (self.start_time is None or not self._identity_matches()):
            # Adopted from the ledger: the recorded pid may belong to another process now (the pid was reused, or the box rebooted), and its
            # holds would be counted as this server's. `stop` makes the same check before it signals. A server this process started has a
            # child handle, so an unreadable stat file at its start does not stop the check.
            self.chip_check = {"checked": False, "why": "the recorded identity (boot id and start time) of the adopted server does not match"}
            raise ServerError(f"the recorded {self.spec.target} pid {self.pid} is not the process orchard started (start time "
                              f"{self.start_time}, now {self.identity(self.pid)}), so the chips it holds are not checked")
        base = os.path.join(self.proc_root, "driver", "tenstorrent")
        try:
            chips = sorted(int(n) for n in os.listdir(base) if n.isdigit())
        except OSError:
            self.chip_check = {"checked": False, "why": f"no {base}"}
            return
        held, unreadable, truncated = [], [], []
        for chip in chips:
            try:
                with open(os.path.join(base, str(chip), "pids"), "rb") as f:        # hardening: ok a bounded read of a /proc file
                    raw = f.read(READ_PIDS_BYTES + 1)
            except OSError:
                unreadable.append(chip)
                continue
            if len(raw) > READ_PIDS_BYTES:
                # A list longer than the bound would be read without its tail, and the server's pid may be in the tail: a hold would be hidden.
                # The chip is named as truncated and counted as unreadable, so it is neither taken as held nor as free.
                truncated.append(chip)
                unreadable.append(chip)
                continue
            pids = [int(w) for w in raw.decode("utf-8", "replace").split() if w.isdigit()]
            if any(self._is_this_server(p) for p in pids):
                held.append(chip)
        leased = sorted(int(i) for i in self.dev_indices)
        want = sorted(self._execution_set(self.dev_indices))        # the chips the server was told to open, in the lease's own order; a hold anywhere outside the lease fails
        outside = [c for c in held if c not in leased]
        if not outside and all(c in unreadable for c in want):
            # No list of a leased chip could be read, so nothing says which chips the server holds: not a verdict either way.
            self.chip_check = {"checked": False, "why": "no list of an expected chip could be read", "lease": leased, "expected": want,
                               "held": held, "unreadable": unreadable, "truncated": truncated, "outside": [], "absent": [], "holds_no_chip": not held, "ok": None}
            return
        absent = [c for c in want if c not in held and c not in unreadable]
        # A bundle is a chip server, so holding no chip is a failure. A generic process server (a stand-in, a CPU server) may use no chip at all;
        # for it only a chip outside the lease, or fewer chips than the lease while it holds some, fails the start.
        if not held and self.spec.kind != "bundle":
            absent = []
        self.chip_check = {"checked": True, "lease": leased, "expected": want, "held": held, "unreadable": unreadable, "truncated": truncated,
                           "outside": outside, "absent": absent, "holds_no_chip": not held, "ok": not outside and not absent}
        if self.chip_check["ok"]:
            return
        parts = []
        if outside:
            parts.append(f"holds chip(s) {', '.join(map(str, outside))} outside the lease")
        if absent:
            parts.append(f"does not hold leased chip(s) {', '.join(map(str, absent))}")
        raise ServerWrongChips(f"the {self.spec.target} server (pid {self.pid}) {' and '.join(parts)}: it holds "
                               f"{held or 'no chip'}, the lease is {want}", self.chip_check)

    def _is_this_server(self, pid: int) -> bool:
        """The pid orchard started, or a process in the group it leads."""
        if pid == self.pid:
            return True
        ident = proc_pgrp(pid, self.proc_root)
        return ident is not None and ident == self.pgid

    def abort_stop(self, grace_s: float) -> dict:
        """Stop an abandoned boot with `tt-model stop` (SIGTERM, then docker's own grace), waiting up to `grace_s` seconds for it: a coder stop
        takes minutes. Only when that wait expires and the container still runs is it killed with `docker kill`, and the record says so. A
        container that is not running is left alone. Other kinds of server stop as stop() does."""
        s = self.spec
        if s.kind != "container":
            return self.stop()
        if self.owned is False:
            return {"how": "not stopped: another process owns the container", "skipped": True}
        state = self.container_state()
        if state is not None and state[0] in ("exited", "dead", "created"):
            return {"how": f"not stopped: the container is already {state[0]}", "container_state": state[0], "exit_code": state[1]}
        res = self.run([self.tt_model, "stop", s.target, "--profile", s.profile], grace_s)
        out = {"how": f"tt-model stop (SIGTERM first), waited up to {round(grace_s)} s", **res.record(),
               "mesh_reset": bool(MESH_RESET_TEXT.search(res.stdout + res.stderr)), "killed": False}
        if res.timed_out:
            # Decided on this container's own state, read again now (review of PR 580, issue 588). confirm_stopped() also fails for an
            # unrelated listener on the port, another container on the devices or a docker listing that did not answer, none of which
            # says this container runs.
            after = self.container_state()
            if after is None:
                out["kill_skipped"] = "docker did not report this container's state, so it was not killed"
            elif after[0] in ("exited", "dead", "created"):
                out["kill_skipped"] = f"the container is already {after[0]}"
            else:
                kill = self.run([self.docker, "kill", s.container_name], self.timeout)
                ok = kill.returncode == 0
                out.update(killed=ok, kill=kill.record(),
                           kill_reason=f"tt-model stop did not finish within {round(grace_s)} s and the container still ran")
                if not ok:
                    out["kill_failed"] = True       # docker refused: the container may still run, so the record does not say it was killed
        return out

    def ask(self, prompt: str) -> str:
        return canary_ask(self.spec.endpoint, self.spec.model, prompt, http=self.http)


class StandIn(Protocol):
    """Starting is two calls, so the caller can record the pid between them: `spawn` returns as
    soon as the process exists, and `wait_ready` can then take minutes (a CPU model load)."""

    def spawn(self) -> None: ...

    def wait_ready(self) -> None: ...

    def ask(self, prompt: str) -> str: ...

    def stop(self) -> None: ...

    def record(self) -> dict: ...

    def adopt(self, record: dict) -> str | None: ...

    def confirm_stopped(self) -> StopCheck: ...


class ServerStandIn:
    """The CPU stand-in: a local server process. It gets no lease and no chip list.

    The spec requires that the stand-in never touch the coder's weight or tensor caches (a cleared
    cache turns a 2-3 min warm restart into a 30 min cold boot). This class cannot check that; the
    stand-in's command line, set in plan 4, must point at its own cache.
    """

    def __init__(self, server: ServerControl, ready_budget_s: float = STANDIN_READY_S):
        if server.spec.kind == "container":
            raise ValueError("the CPU stand-in runs as a process or bundle, never a container")
        self.server, self.ready_budget_s = server, ready_budget_s

    def spawn(self) -> None:
        self.server.start(None)

    def wait_ready(self) -> None:
        self.server.wait_ready(self.ready_budget_s)

    def ask(self, prompt: str) -> str:
        return self.server.ask(prompt)

    def stop(self) -> None:
        self.server.stop()

    def record(self) -> dict:
        return self.server.record()

    def adopt(self, record: dict) -> str | None:
        return self.server.adopt(record)

    def confirm_stopped(self) -> StopCheck:
        return self.server.confirm_stopped()
