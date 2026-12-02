# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Consecutive steps of a stage share the start of their prompt (issue 888).

A prefix cache serves a request from the first token where it differs from an earlier one. The long, stable parts of a step's
messages (the rules, the skill, the results of earlier stages) must therefore come before the parts that change from step to step (the
phase, the ledger excerpt, the stage's own files, the supervisor's note). A round counter or a time moved to the head turns these tests red.
"""
import json

from orchard.context import build_messages
from orchard.stages import STAGES

SKILL = "Port the model to ttnn. " * 400                 # a long skill (about 9,600 characters)
BIG = json.dumps({"rows": ["x" * 80] * 40})              # an earlier result of about 3,300 characters


def setup(tmp_path):
    run = tmp_path / "run"
    for n, gate in ((0, "delta.json"), (1, "reference.json")):
        (run / "stages" / str(n)).mkdir(parents=True)
        (run / "stages" / str(n) / gate).write_text(BIG)
    (run / "stages" / "2").mkdir(parents=True)
    sp = tmp_path / "skill.md"
    sp.write_text(SKILL)
    return run, sp


def stage_end(n):
    return {"event": "stage_end", "stage": n, "data": {"result": "pass"}}


def notice(k):
    return {"event": "notice", "stage": 2, "data": {"what": f"reply cut off at max_tokens, round {k}"}}


def msgs(run, sp, phase, entries, resumed=False):
    return build_messages(spec=STAGES[2], phase=phase, run_dir=run, stage_dir=run / "stages" / "2", skill_path=sp, refs={"model-bringup": None},
                          entries=entries, facts={"model": "org/model", "run directory": str(run)}, resumed=resumed)


def common(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def test_the_same_inputs_give_the_same_bytes(tmp_path):
    # Nothing in the messages may depend on the clock, a counter or an id.
    run, sp = setup(tmp_path)
    entries = [stage_end(0), stage_end(1)]
    assert msgs(run, sp, "repair", entries) == msgs(run, sp, "repair", entries)


def test_repair_rounds_share_everything_up_to_the_ledger_excerpt(tmp_path):
    run, sp = setup(tmp_path)
    one = msgs(run, sp, "repair", [stage_end(0), stage_end(1), notice(1)])
    (run / "stages" / "2" / "test-result.json").write_text('{"returncode": 1, "round": 2}')     # the check ran again between the steps
    two = msgs(run, sp, "repair", [stage_end(0), stage_end(1), notice(1), notice(2)])
    assert one[0] == two[0], "the system message is the same in every repair round"
    stable = one[1].index("## Ledger so far")
    assert common(one[1], two[1]) >= stable, "the task, the run facts and the earlier results must come before anything that changes"
    assert stable > len(BIG) * 2, "the earlier results (two files here) are inside the shared part"


def test_the_ledger_excerpt_comes_after_the_results_of_earlier_stages(tmp_path):
    run, sp = setup(tmp_path)
    _, user = msgs(run, sp, "run", [stage_end(0), stage_end(1)])
    assert user.index("## Results of earlier stages") < user.index("## Ledger so far")


def test_the_stage_own_files_come_last(tmp_path):
    run, sp = setup(tmp_path)
    (run / "stages" / "2" / "test-result.json").write_text('{"returncode": 1}')
    _, user = msgs(run, sp, "repair", [stage_end(0), stage_end(1)])
    assert user.index("## Ledger so far") < user.index("## stages/2/test-result.json")


def test_the_system_message_is_the_same_in_every_phase_of_a_stage(tmp_path):
    # The qwen-tt engine saves its state at the end of the system message, so a system message that differs by one word between phases is
    # reused by none of them (measured: 0 of 6,902 tokens, against 3,412 with the phase moved out).
    run, sp = setup(tmp_path)
    systems = {phase: msgs(run, sp, phase, [stage_end(0), stage_end(1), notice(1)])[0]
               for phase in ("run", "prepare", "finish", "repair")}
    assert len(set(systems.values())) == 1


def test_the_phase_is_named_at_the_head_of_the_user_message(tmp_path):
    run, sp = setup(tmp_path)
    assert msgs(run, sp, "finish", [])[1].startswith("Phase: finish\n")
    assert "Phase:" not in msgs(run, sp, "finish", [])[0]
