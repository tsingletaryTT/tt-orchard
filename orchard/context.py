# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The fresh, short context each agent step starts from (spec section 5).

A step gets only: the stage skill, the rules of the run, a ledger excerpt (how earlier stages
ended and what happened to this stage so far), the result files of earlier stages, and, for a
resumed or finishing step, the files this stage already wrote. Nothing from an earlier step's
conversation is carried over, so a long run never pays for a long context. The supervisor's
gate-feedback continuation is an exception: it adds a message to the step that just ended
(orchard/supervisor.py, `gate_feedback_text`).
"""
from __future__ import annotations

from pathlib import Path

from orchard.defaults import CONTEXT_FILE_CHARS, SKILL_CHARS
from orchard.paths import RunPaths, render
from orchard.stages import STAGES, StageSpec, evidence_record

PHASE_TASKS = {
    "run": ("Do this stage's work as the skill describes. Write {gate} in your stage directory. "
            "Then reply with a short summary and no tool call."),
    "prepare": ("Prepare this stage's hardware test. Do not run it yourself. Write hw_test.json in "
                "your stage directory as {{\"command\": \"<one shell command, run from the run "
                "directory>\", \"deadline_s\": <seconds>}} and handoff.json with the keys goal, "
                "stage, evidence, next_action and check_on_return. The command cannot be a shell "
                "script path; write a Python script and give `python3 stages/{n}/<script>.py`. The "
                "supervisor runs the command on a leased board with TT_VISIBLE_DEVICES set, saves "
                "its output to evidence/hw-test-output.txt and writes test-result.json. Then reply "
                "with a short summary and no tool call."),
    # A stage whose spec has `tests` (stage 4 on the weights-only path) prepares a list of tests.
    "prepare-tests": ("Prepare this stage's hardware tests, one per chip configuration. Do not run "
                      "them yourself. Put each configuration's files in configs/<chips>/ of your "
                      "stage directory as the skill describes. If the supervisor has not written "
                      "hw_tests.json, write it in your "
                      "stage directory as {{\"tests\": [{{\"chips\": <n>, \"script\": "
                      "\"serve_and_compare.py\" or \"serve_and_compare_container.py\", "
                      "\"deadline_s\": <seconds>}}, ...]}}; if it has, do not change it. Write "
                      "handoff.json with the keys goal, "
                      "stage, evidence, next_action and check_on_return. The supervisor runs each "
                      "test as `python3 stages/{n}/configs/<chips>/<script>`, in order of chip "
                      "count, on leased chips with TT_VISIBLE_DEVICES, ORCHARD_DEVICE_IDS and "
                      "ORCHARD_TEST_LABEL set. It saves each test's output to "
                      "tests/<chips>/output.txt, writes tests/<chips>/test-result.json, and writes "
                      "test-result.json for the whole list. Then reply with a short summary and no "
                      "tool call."),
    "finish": ("The supervisor ran your hardware test; its record and output are below and in "
               "your stage directory. Write {gate} from that evidence. Do not invent a result. "
               "If the test failed (returncode not 0, or timed_out true), write {gate} with the "
               "failure recorded honestly: copy the failure text from "
               "stages/{n}/evidence/hw-test-output.txt into a `failure` field, mark what did not "
               "happen as false (for the weights swap, `serves` false), and set every number you "
               "did not measure to null. Then stop. Do not investigate the failure and do not try "
               "to make the result pass. The next attempt runs a fresh test. Reply with a short "
               "summary and no tool call."),
    # The finish step of a stage whose spec has `tests`.
    "finish-tests": ("The supervisor ran your hardware tests, one per chip configuration. The list "
                     "and every record are below, and each test's output is in "
                     "stages/{n}/tests/<chips>/output.txt. Write {gate} from that evidence. Do not "
                     "invent a result. For a configuration whose test failed (returncode not 0, or "
                     "timed_out true), write its entry with pass false, copy the failure text from "
                     "its output.txt into `reason`, and set every number you did not measure to "
                     "null. Do not investigate a failure and do not try to make it pass. Reply with "
                     "a short summary and no tool call."),
    # A full-port stage 2 whose port check failed on the port itself (issue 420). The supervisor's message below this task carries the round, the
    # limit and the end of the check's output.
    "repair": ("The supervisor ran the port check and it failed on your port. The failure and the round number are in the supervisor's "
               "message below, and the record and output are in your stage directory. Read the failure, find the cause in the port, and "
               "fix it by editing only the files under stages/{n}/port/ (the port module is stages/{n}/port/port_model.py). Do not write "
               "any other file: the check, its config, the test record and the output belong to the supervisor, and a change to the record "
               "or the output fails the attempt. Do not run the check or any code that opens a device; the supervisor runs the same check "
               "again after this step. If no edit to the port can fix the failure, make no change and say why. Then reply with a short "
               "summary and no tool call."),
}

RULES = """Rules of this run:
- Your tools are shell, read_file and write_file. shell starts in the run directory {run_dir}. read_file
  reads a text file inside the run directory. write_file writes only inside your stage directory,
  stages/{n}.
- Put every file that backs a claim under stages/{n}/evidence/. The supervisor records each one in the
  ledger with its sha256. Evidence paths you cite are relative to the run directory.
- Label every number "measured" (you measured it and the evidence file shows it) or "TODO".
- Never publish, push or upload anything. Never reset chips, never take, release or reset a lease,
  and never stop or start a container, a model server or another process you did not start. The
  supervisor refuses the common spellings of these commands and says how to rewrite them. It
  cannot catch every spelling, so these rules apply to everything you run.
  Your environment holds no tokens. Do not read credential files anywhere on the machine, such
  as SSH keys or token files.
- Do not open Tenstorrent devices from your shell, and do not run code that does (ttnn, tt-metal,
  vLLM, a test that opens a mesh). Your shell's TT_VISIBLE_DEVICES names no chip. Nothing stops a
  device open from your shell, so this rule is yours to keep. Hardware work happens only in the
  hardware test that the supervisor runs for you under a lease.
- When you are finished, reply with a short summary and no tool call."""


def clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n[cut at {limit} characters]"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def ledger_excerpt(entries: list[dict], stage: int) -> list[str]:
    lines = []
    for e in entries:
        d = e["data"]
        if e["event"] == "stage_end":
            why = "; ".join(d.get("reasons") or []) if d.get("result") != "pass" else ""
            lines.append(f"stage {e['stage']}: {d.get('result')}" + (f" ({why})" if why else ""))
        elif e["stage"] == stage and e["event"] in ("escalate", "notice"):
            lines.append(f"stage {stage} {e['event']}: " + str(d.get("reason") or d.get("what")
                                                              or d.get("findings") or "")[:300])
    return lines[-30:]


def build_messages(*, spec: StageSpec, phase: str, run_dir, stage_dir, skill_path: Path | None,
                   refs: dict, facts: dict, entries: list[dict], resumed: bool,
                   paths: RunPaths | None = None) -> tuple[str, str]:
    """(system, user) for one agent step.

    The skill's placeholders ({{CACHE_ROOT}} and the rest, orchard/paths.py) are replaced with
    this run's paths. An unknown placeholder raises UnknownPlaceholder, as does any placeholder
    when `paths` is None."""
    run_dir, stage_dir = Path(run_dir), Path(stage_dir)
    n = spec.number
    skill = render(_read(skill_path), paths, source=str(skill_path)) if skill_path else ""
    # Prompt order is cache order (issue 888). A server with a prefix cache reuses a request only up to the first token that differs from an
    # earlier one, so what is the same in every step of a stage comes first and what changes comes last. The qwen-tt engine saves the
    # model state at the end of the system message, so the system message must be byte for byte the same in every step of a stage: the phase,
    # which differs between the steps, is named at the head of the user message. Measured on that engine (docs/run-logs/2026-12-01-prompt-prefix.md):
    # with the phase in the system message the first request of a finish step reused none of its prompt; without it, about half.
    system = [f"You are the agent for stage {n} ({spec.name}) of a model bring-up run by tt-orchard.",
              "", RULES.format(run_dir=run_dir, n=n), "",
              f"## Skill: {spec.skill} ({skill_path})", clip(skill, SKILL_CHARS)]
    if refs:
        system += ["", "## Related skills (read one with shell if you need it)"]
        system += [f"- {name}: {path or 'not installed on this machine'}" for name, path in refs.items()]

    task = PHASE_TASKS[f"{phase}-tests" if spec.tests and phase in ("prepare", "finish") else phase]
    user = [f"Phase: {phase}", "", "## Task", task.format(gate=spec.gate_file, n=n), "", "## Run"]
    user += [f"- {k}: {v}" for k, v in facts.items()]
    try:
        shown_dir = stage_dir.relative_to(run_dir).as_posix()       # stage 4 of a full port runs its steps in stages/4/configs/<N>/ (issue 454)
    except ValueError:
        shown_dir = f"stages/{n}"
    user += [f"- stage directory: {shown_dir}"]
    if n == 4 and facts.get("required chip configurations") and spec.skill != "full-port-shrink":
        user += ["", "## Chip configurations", MESH_NOTE.format(counts=facts["required chip configurations"])]
    user += ["", "## Results of earlier stages"]
    shown = False
    for s in STAGES:
        if s.number >= n or not s.gate_file:
            continue
        f = run_dir / "stages" / str(s.number) / s.gate_file
        if f.is_file():
            rec = evidence_record(run_dir, f)
            user += [f"### {rec['path']} (sha256 {rec['sha256'][:12]})",
                     clip(_read(f), CONTEXT_FILE_CHARS)]
            shown = True
    if not shown:
        user.append("none")
    # The ledger excerpt grows with every notice and stage end, so it follows the long, stable results above it (issue 888).
    user += ["", "## Ledger so far"]
    user += [f"- {line}" for line in ledger_excerpt(entries, n)] or ["- nothing yet"]
    own = []
    if resumed and spec.marker and (stage_dir / spec.marker).is_file():
        own.append(spec.marker)
    if phase == "finish":
        own += ["hw_tests.json" if spec.tests else "hw_test.json", "test-result.json"]
    elif phase == "repair":
        own += ["test-result.json"]
    for name in own:
        f = stage_dir / name
        if f.is_file():
            user += ["", f"## stages/{n}/{name}", clip(_read(f), CONTEXT_FILE_CHARS)]
    return "\n".join(system), "\n".join(user)


MESH_NOTE = ("Required chip counts for this run: {counts}. Each one needs an entry in configs with "
             "pass true and evidence. Any other chip count is optional: try it, and if it does not "
             "work, record it with pass false and a reason. Do not leave it out and do not mark it "
             "as passing.")


def facts_from(run_start: dict, run_dir) -> dict:
    """The run facts every context lists, from the run_start entry."""
    facts = {"model": run_start.get("model"), "run directory": str(run_dir)}
    for name, path in (run_start.get("inputs") or {}).items():
        facts[f"input {name}"] = path
    if run_start.get("required_chips"):
        facts["required chip configurations"] = ", ".join(str(c) for c in run_start["required_chips"])
    if run_start.get("fidelity_tokens"):
        facts["fidelity reference tokens"] = run_start["fidelity_tokens"]      # issue 789: the stage 1 agent copies it into reference_config.json
    if run_start.get("agreement_reference"):
        facts["agreement reference"] = "on"      # issue 15: the stage 1 agent sets agreement_set in reference_config.json and copies the prompt file
    return facts
