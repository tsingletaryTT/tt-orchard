# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""A bare-metal server must open the leased chips and no others (issue 887).

The engine of moconnor/qwen3.8-27b-qb2-regen picks its chips from TT_LAB_DEVICES (device numbers) and ignores TT_VISIBLE_DEVICES. With
the variable unset it opens the first chips it finds. So `ServerControl` sets the variable from the lease for a process or bundle
server, and after /health answers it reads the kernel driver's per-chip pid lists and fails the start when the server holds a chip
outside the lease or fewer chips than the lease.
"""
import pytest

from fakes import FakeRun, FakeClock, FakeProc
from orchard.adapters import Lease
from orchard.server import ServerControl, ServerError, ServerSpec, ServerWrongChips

BUNDLE = ServerSpec("org/qwen-bundle", "bundle", 20000, "qwen")
PROCESS = ServerSpec("t/engine", "process", 20990, "fake", argv=("engine", "--serve"))
CONTAINER = ServerSpec("episod/audio8-asr-infinite-p150", "container", 20000, "audio8", image_id="f0ed6056d85f")

# Chips 2 and 3 of a four-chip box. The adapter's env carries only the PCI list, as the single_tenant adapter does.
LEASE_23 = Lease("l23", ("0000:03:00.0", "0000:04:00.0"), (2, 3), {"TT_VISIBLE_DEVICES": "0000:03:00.0,0000:04:00.0"}, ())
HEALTHY = {"curl -sS": [(0, "200", "")], "tt-model serve": [(0, "", "")]}


def key(argv):
    return " ".join(argv[:2])


def control(spec, tmp_path, *, holders=None, pgrp=None, run_over=None, driver=True):
    """A ServerControl on a fake /proc. `holders` maps chip number to the pids listed in /proc/driver/tenstorrent/N/pids. `pgrp` maps a
    pid to its process group (default: its own pid), so a worker can sit in the server's group."""
    root = tmp_path / "proc"
    pgrp = pgrp or {}
    for chip, pids in (holders or {}).items():
        d = root / "driver/tenstorrent" / str(chip)
        d.mkdir(parents=True, exist_ok=True)
        (d / "pids").write_text("".join(f"{p}\n" for p in pids))
    if driver and not holders:
        (root / "driver/tenstorrent").mkdir(parents=True, exist_ok=True)
    for pid in {p for ps in (holders or {}).values() for p in ps} | {4321}:
        (root / str(pid)).mkdir(parents=True, exist_ok=True)
        g = pgrp.get(pid, pid)
        (root / str(pid) / "stat").write_text(f"{pid} (engine) S 1 {g} {g} 0 -1 4194560 0 0 0 0 5 1 0 0 20 0 1 0 77 1000 100\n")
    (root / "sys/kernel/random").mkdir(parents=True, exist_ok=True)
    (root / "sys/kernel/random/boot_id").write_text("boot-A\n")
    run = FakeRun({**HEALTHY, **(run_over or {})}, key=key)
    clock, spawned = FakeClock(), []

    def spawn(argv, env, log_path=None):
        spawned.append((argv, env))
        return FakeProc()          # pid 4321

    ctl = ServerControl(spec, run=run, spawn=spawn, killpg=lambda *a: None, clock=clock, sleep=clock.sleep, proc_root=str(root))
    return ctl, spawned


# ---- the environment ----------------------------------------------------------------------------

@pytest.mark.parametrize("spec", [BUNDLE, PROCESS])
def test_a_process_or_bundle_server_gets_the_leased_device_numbers(spec, tmp_path):
    ctl, spawned = control(spec, tmp_path)
    ctl.start(LEASE_23)
    assert spawned[0][1]["TT_LAB_DEVICES"] == "2,3"


def test_the_lease_decides_over_a_value_the_adapter_put_in_env(tmp_path):
    ctl, spawned = control(BUNDLE, tmp_path)
    ctl.start(Lease("l23", LEASE_23.chips, (2, 3), {**LEASE_23.env, "TT_LAB_DEVICES": "0,1"}, ()))
    assert spawned[0][1]["TT_LAB_DEVICES"] == "2,3"


def test_a_value_inherited_from_the_operators_shell_does_not_reach_a_server_without_a_lease(tmp_path, monkeypatch):
    monkeypatch.setenv("TT_LAB_DEVICES", "0,1,2,3")
    ctl, spawned = control(PROCESS, tmp_path)
    ctl.start(None)
    assert "TT_LAB_DEVICES" not in spawned[0][1]


def test_a_container_start_is_pinned_by_device_id_and_is_not_given_the_variable(tmp_path, monkeypatch):
    monkeypatch.setenv("TT_LAB_DEVICES", "0,1,2,3")
    ctl, _ = control(CONTAINER, tmp_path)
    ctl.start(LEASE_23)
    # FakeRun records the env of each call.
    assert all("TT_LAB_DEVICES" not in (call.get("env") or {}) for call in ctl.run.calls if call.get("env"))


# ---- the check after the start --------------------------------------------------------------------

def started(spec, tmp_path, **kw):
    ctl, spawned = control(spec, tmp_path, **kw)
    ctl.start(LEASE_23)
    return ctl


def test_a_server_that_holds_exactly_the_leased_chips_passes(tmp_path):
    ctl = started(BUNDLE, tmp_path, holders={2: [4321], 3: [4321]})
    ctl.wait_ready(60)
    assert ctl.chip_check["held"] == [2, 3] and ctl.chip_check["ok"] is True


def test_a_server_that_also_holds_a_chip_outside_the_lease_fails_the_start(tmp_path):
    ctl = started(BUNDLE, tmp_path, holders={0: [4321], 2: [4321], 3: [4321]})
    with pytest.raises(ServerWrongChips, match=r"outside the lease.*\b0\b"):
        ctl.wait_ready(60)


def test_a_server_that_holds_fewer_chips_than_the_lease_fails_the_start(tmp_path):
    ctl = started(BUNDLE, tmp_path, holders={2: [4321], 3: []})
    with pytest.raises(ServerWrongChips, match=r"does not hold.*\b3\b"):
        ctl.wait_ready(60)


def test_a_server_that_holds_no_chip_fails_the_start(tmp_path):
    ctl = started(BUNDLE, tmp_path, holders={2: [], 3: []})
    with pytest.raises(ServerWrongChips):
        ctl.wait_ready(60)


def test_the_failure_is_a_server_error_so_every_caller_already_blocks_on_it(tmp_path):
    assert issubclass(ServerWrongChips, ServerError)


def test_another_processs_hold_on_a_chip_is_not_ours_to_judge(tmp_path):
    ctl = started(BUNDLE, tmp_path, holders={0: [999], 2: [4321], 3: [4321]})
    ctl.wait_ready(60)
    assert ctl.chip_check["held"] == [2, 3]


def test_a_worker_in_the_servers_process_group_counts_as_the_server(tmp_path):
    ctl = started(BUNDLE, tmp_path, holders={2: [4400], 3: [4400]}, pgrp={4400: 4321})
    ctl.wait_ready(60)
    assert ctl.chip_check["held"] == [2, 3]


def test_a_worker_in_the_group_that_opens_a_wrong_chip_fails_the_start(tmp_path):
    ctl = started(BUNDLE, tmp_path, holders={1: [4400], 2: [4400], 3: [4400]}, pgrp={4400: 4321})
    with pytest.raises(ServerWrongChips):
        ctl.wait_ready(60)


def test_a_box_with_no_driver_directory_is_not_checked(tmp_path):
    ctl = started(BUNDLE, tmp_path, driver=False)
    ctl.wait_ready(60)
    assert ctl.chip_check["checked"] is False


def test_a_chip_whose_list_cannot_be_read_is_not_counted_either_way(tmp_path):
    ctl = started(BUNDLE, tmp_path, holders={2: [4321], 3: [4321]})
    (tmp_path / "proc/driver/tenstorrent/3/pids").unlink()
    (tmp_path / "proc/driver/tenstorrent/3/pids").mkdir()          # reading a directory fails
    ctl.wait_ready(60)
    assert ctl.chip_check["unreadable"] == [3] and ctl.chip_check["ok"] is True


def test_a_container_server_is_not_checked_here(tmp_path):
    ctl = started(CONTAINER, tmp_path, holders={0: [4321]})
    ctl.wait_ready(60)
    assert ctl.chip_check is None


def test_a_server_started_without_a_lease_is_not_checked(tmp_path):
    ctl, _ = control(PROCESS, tmp_path, holders={0: [4321]})
    ctl.start(None)
    ctl.wait_ready(60)
    assert ctl.chip_check is None


def test_the_started_pid_counts_even_when_its_stat_file_cannot_be_read(tmp_path):
    ctl = started(BUNDLE, tmp_path, holders={2: [4321], 3: [4321]})
    (tmp_path / "proc/4321/stat").unlink()                   # the process raced away from /proc, or hides it
    ctl.wait_ready(60)
    assert ctl.chip_check["held"] == [2, 3]


def test_a_container_server_is_skipped_by_kind_even_when_a_pid_is_known(tmp_path):
    ctl = started(CONTAINER, tmp_path, holders={0: [4321]})
    ctl.pid = ctl.pgid = 4321                                # an adopted record could carry one
    ctl.wait_ready(60)
    assert ctl.chip_check is None


# ---- a process server that opens no chip (a stand-in, a CPU server) ---------------------------------

def test_a_generic_process_server_that_holds_no_chip_is_not_failed(tmp_path):
    ctl, _ = control(PROCESS, tmp_path, holders={2: [], 3: []})
    ctl.start(LEASE_23)
    ctl.wait_ready(60)
    assert ctl.chip_check["ok"] is True and ctl.chip_check["holds_no_chip"] is True and ctl.chip_check["held"] == []


def test_a_process_server_that_holds_only_some_of_its_chips_is_failed(tmp_path):
    ctl, _ = control(PROCESS, tmp_path, holders={2: [4321], 3: []})
    ctl.start(LEASE_23)
    with pytest.raises(ServerWrongChips, match=r"does not hold.*\b3\b"):
        ctl.wait_ready(60)


def test_a_process_server_on_a_chip_outside_the_lease_is_failed(tmp_path):
    ctl, _ = control(PROCESS, tmp_path, holders={0: [4321], 2: [], 3: []})
    ctl.start(LEASE_23)
    with pytest.raises(ServerWrongChips, match=r"outside the lease"):
        ctl.wait_ready(60)


# ---- review of PR 894 -------------------------------------------------------------------------------------------

def test_a_container_lease_whose_env_already_carries_the_variable_does_not_pass_it_on(tmp_path):
    # GozerAdapter._lease_from keeps every key of the grant's env, so a grant can carry TT_LAB_DEVICES; a container is pinned by --device-id.
    ctl, _ = control(CONTAINER, tmp_path)
    ctl.start(Lease("l23", LEASE_23.chips, (2, 3), {**LEASE_23.env, "TT_LAB_DEVICES": "2,3"}, ()))
    sent = [c["env"] for c in ctl.run.calls if c.get("env")]
    assert sent and all("TT_LAB_DEVICES" not in e for e in sent)


def test_a_bundle_whose_leased_chip_lists_all_fail_to_read_is_recorded_as_not_checked(tmp_path):
    ctl = started(BUNDLE, tmp_path, holders={2: [4321], 3: [4321]})
    for n in (2, 3):
        (tmp_path / f"proc/driver/tenstorrent/{n}/pids").unlink()
        (tmp_path / f"proc/driver/tenstorrent/{n}/pids").mkdir()
    ctl.wait_ready(60)
    assert ctl.chip_check["checked"] is False and ctl.chip_check["ok"] is None
    assert ctl.chip_check["unreadable"] == [2, 3] and "why" in ctl.chip_check


def test_unreadable_leased_chips_do_not_hide_a_hold_on_a_readable_chip_outside_the_lease(tmp_path):
    ctl = started(BUNDLE, tmp_path, holders={0: [4321], 2: [4321], 3: [4321]})
    for n in (2, 3):
        (tmp_path / f"proc/driver/tenstorrent/{n}/pids").unlink()
        (tmp_path / f"proc/driver/tenstorrent/{n}/pids").mkdir()
    with pytest.raises(ServerWrongChips, match=r"outside the lease"):
        ctl.wait_ready(60)


def test_one_readable_leased_chip_is_enough_to_check(tmp_path):
    ctl = started(BUNDLE, tmp_path, holders={2: [4321], 3: [4321]})
    (tmp_path / "proc/driver/tenstorrent/3/pids").unlink()
    (tmp_path / "proc/driver/tenstorrent/3/pids").mkdir()
    ctl.wait_ready(60)
    assert ctl.chip_check["checked"] is True and ctl.chip_check["ok"] is True


# ---- review of PR 894, round 2: an adopted server may have a recycled pid --------------------------------------------

def adopted(tmp_path, *, start_time=77, boot_id="boot-A", spec=BUNDLE, holders=None):
    """A ServerControl that took over a server from a ledger record, on a fake /proc whose pid 4321 started at 77 on boot-A."""
    ctl, _ = control(spec, tmp_path, holders=holders if holders is not None else {2: [4321], 3: [4321]})
    ctl.adopt({"kind": spec.kind, "target": spec.target, "port": spec.port, "pid": 4321, "pgid": 4321, "start_time": start_time,
               "boot_id": boot_id, "dev_indices": [2, 3], "owned": True})
    return ctl


def test_an_adopted_server_whose_recorded_identity_matches_is_checked(tmp_path):
    ctl = adopted(tmp_path)
    ctl.wait_ready(60)
    assert ctl.chip_check["checked"] is True and ctl.chip_check["held"] == [2, 3]


@pytest.mark.parametrize("start_time,boot_id", [(99, "boot-A"), (77, "boot-B"), (None, "boot-A")])
def test_an_adopted_server_whose_pid_may_belong_to_another_process_is_refused_not_checked(tmp_path, start_time, boot_id):
    # The pid was reused (another start time), the box rebooted (another boot id), or no start time was recorded.
    ctl = adopted(tmp_path, start_time=start_time, boot_id=boot_id)
    with pytest.raises(ServerError, match="not the process orchard started") as exc:
        ctl.wait_ready(60)
    assert not isinstance(exc.value, ServerWrongChips), "no verdict about chips is made for a process that may be a stranger"
    assert ctl.chip_check["checked"] is False and "identity" in ctl.chip_check["why"]


def test_a_stranger_holding_the_chips_under_a_recycled_pid_is_not_taken_for_the_server(tmp_path):
    # Another process now has pid 4321 and holds chip 0; without the identity check it would be counted as ours and fail the start for it.
    ctl = adopted(tmp_path, start_time=99, holders={0: [4321], 2: [4321], 3: [4321]})
    with pytest.raises(ServerError) as exc:
        ctl.wait_ready(60)
    assert not isinstance(exc.value, ServerWrongChips)


def test_a_server_this_process_started_is_still_checked_when_its_start_time_could_not_be_read(tmp_path):
    ctl = started(BUNDLE, tmp_path, holders={2: [4321], 3: [4321]})
    ctl.start_time = ctl.boot_id = None              # the fresh child's /proc/<pid>/stat was unreadable at start
    ctl.wait_ready(60)
    assert ctl.chip_check["checked"] is True


# ---- review of PR 894, round 3: a server that uses fewer chips than its lease holds --------------------------------------

ONE_CHIP = ServerSpec("org/qwen-bundle", "bundle", 20000, "qwen", chips=1)       # --coder-chips 1: a board lease holds two chips, the server uses one


def test_a_server_that_uses_one_chip_of_a_two_chip_lease_gets_one_device_number(tmp_path):
    ctl, spawned = control(ONE_CHIP, tmp_path)
    ctl.start(LEASE_23)
    assert spawned[0][1]["TT_LAB_DEVICES"] == "2"


def test_a_healthy_one_chip_server_on_a_two_chip_lease_passes_the_check(tmp_path):
    ctl, _ = control(ONE_CHIP, tmp_path, holders={2: [4321], 3: []})
    ctl.start(LEASE_23)
    ctl.wait_ready(60)
    assert ctl.chip_check["ok"] is True and ctl.chip_check["held"] == [2] and ctl.chip_check["expected"] == [2]
    assert ctl.chip_check["lease"] == [2, 3]


def test_a_one_chip_server_on_the_wrong_chip_of_its_lease_fails(tmp_path):
    # TT_LAB_DEVICES says chip 2, so a server that opened chip 3 instead did not follow it.
    ctl, _ = control(ONE_CHIP, tmp_path, holders={2: [], 3: [4321]})
    ctl.start(LEASE_23)
    with pytest.raises(ServerWrongChips, match=r"does not hold.*\b2\b"):
        ctl.wait_ready(60)


def test_a_one_chip_server_that_also_holds_a_chip_outside_the_lease_fails(tmp_path):
    ctl, _ = control(ONE_CHIP, tmp_path, holders={0: [4321], 2: [4321], 3: []})
    ctl.start(LEASE_23)
    with pytest.raises(ServerWrongChips, match=r"outside the lease"):
        ctl.wait_ready(60)


def test_a_server_that_names_more_chips_than_the_lease_holds_uses_the_whole_lease(tmp_path):
    ctl, spawned = control(ServerSpec("org/qwen-bundle", "bundle", 20000, "qwen", chips=4), tmp_path)
    ctl.start(LEASE_23)
    assert spawned[0][1]["TT_LAB_DEVICES"] == "2,3"


def test_a_spec_that_names_no_chip_count_uses_the_whole_lease(tmp_path):
    ctl, spawned = control(BUNDLE, tmp_path)
    ctl.start(LEASE_23)
    assert spawned[0][1]["TT_LAB_DEVICES"] == "2,3" and BUNDLE.chips is None


@pytest.mark.parametrize("bad", [0, -1, True, 2.5, "1"])
def test_a_chip_count_that_is_not_a_positive_whole_number_is_refused(bad):
    with pytest.raises(ValueError, match="chips"):
        ServerSpec("org/qwen-bundle", "bundle", 20000, "qwen", chips=bad)


def test_an_adopted_one_chip_server_is_checked_against_its_own_chip(tmp_path):
    ctl = adopted(tmp_path, spec=ONE_CHIP, holders={2: [4321], 3: []})
    ctl.wait_ready(60)
    assert ctl.chip_check["ok"] is True and ctl.chip_check["expected"] == [2]


def test_the_coder_spec_the_supervisor_builds_carries_the_coder_chip_count():
    import argparse
    from orchard.supervisor import coder_spec
    args = argparse.Namespace(coder_target="org/qwen-bundle", coder_kind="bundle", coder_port=20000, coder_profile="default",
                              coder_image_id=None, coder_chips=1)
    assert coder_spec(args, "qwen").chips == 1


def test_a_one_chip_server_that_also_holds_the_other_chip_of_its_lease_is_inside_the_lease(tmp_path):
    ctl, _ = control(ONE_CHIP, tmp_path, holders={2: [4321], 3: [4321]})
    ctl.start(LEASE_23)
    ctl.wait_ready(60)
    assert ctl.chip_check["ok"] is True and ctl.chip_check["held"] == [2, 3] and ctl.chip_check["outside"] == []


# ---- review of PR 894, round 4: the execution set follows the lease's own order -----------------------------------------

LEASE_32 = Lease("l32", ("0000:04:00.0", "0000:03:00.0"), (3, 2), {"TT_VISIBLE_DEVICES": "0000:04:00.0,0000:03:00.0"}, ())     # listed chip 3 first


def test_the_device_numbers_follow_the_order_the_lease_lists_its_chips(tmp_path):
    ctl, spawned = control(ONE_CHIP, tmp_path)
    ctl.start(LEASE_32)
    assert spawned[0][1]["TT_LAB_DEVICES"] == "3"
    ctl2, spawned2 = control(BUNDLE, tmp_path / "all")
    ctl2.start(LEASE_32)
    assert spawned2[0][1]["TT_LAB_DEVICES"] == "3,2", "the engine opens the chips in the order it is given"


def test_a_one_chip_server_on_the_first_listed_chip_of_a_lease_passes_the_check(tmp_path):
    ctl, _ = control(ONE_CHIP, tmp_path, holders={2: [], 3: [4321]})
    ctl.start(LEASE_32)
    ctl.wait_ready(60)
    assert ctl.chip_check["ok"] is True and ctl.chip_check["expected"] == [3] and ctl.chip_check["lease"] == [2, 3]


def test_a_one_chip_server_on_the_other_chip_of_such_a_lease_fails_the_check(tmp_path):
    ctl, _ = control(ONE_CHIP, tmp_path, holders={2: [4321], 3: []})
    ctl.start(LEASE_32)
    with pytest.raises(ServerWrongChips, match=r"does not hold.*\b3\b"):
        ctl.wait_ready(60)


def test_an_adopted_one_chip_server_follows_the_recorded_order_too(tmp_path):
    ctl, _ = control(ONE_CHIP, tmp_path, holders={2: [], 3: [4321]})
    ctl.adopt({"kind": "bundle", "target": ONE_CHIP.target, "port": 20000, "pid": 4321, "pgid": 4321, "start_time": 77, "boot_id": "boot-A",
               "dev_indices": [3, 2], "owned": True})
    ctl.wait_ready(60)
    assert ctl.chip_check["ok"] is True and ctl.chip_check["expected"] == [3]


# ---- review of PR 894, round 5: a pid list longer than the read bound -----------------------------------------------------

def long_list(tmp_path, chip, pids, monkeypatch):
    """Make chip `chip`'s pid list longer than the read bound: filler pids first, then `pids`."""
    from orchard import server as server_mod
    monkeypatch.setattr(server_mod, "READ_PIDS_BYTES", 64)
    (tmp_path / f"proc/driver/tenstorrent/{chip}/pids").write_text("".join(f"{900000 + i}\n" for i in range(30)) + "".join(f"{p}\n" for p in pids))


def test_a_pid_list_longer_than_the_read_bound_is_not_read_as_a_list_without_the_server(tmp_path, monkeypatch):
    # The server's pid sits after the bound. A truncated read would say the chip is not held, or hide a hold on a chip outside the lease.
    ctl = started(BUNDLE, tmp_path, holders={0: [4321], 2: [4321], 3: [4321]})
    long_list(tmp_path, 0, [4321], monkeypatch)
    ctl.wait_ready(60)
    assert ctl.chip_check["truncated"] == [0] and 0 in ctl.chip_check["unreadable"], "the chip is named, so the hold is not hidden silently"
    assert 0 not in ctl.chip_check["held"]


def test_a_truncated_list_of_a_leased_chip_is_not_counted_as_absent(tmp_path, monkeypatch):
    ctl = started(BUNDLE, tmp_path, holders={2: [4321], 3: [4321]})
    long_list(tmp_path, 3, [4321], monkeypatch)
    ctl.wait_ready(60)
    assert ctl.chip_check["truncated"] == [3] and ctl.chip_check["absent"] == [] and ctl.chip_check["ok"] is True


def test_a_list_exactly_at_the_bound_is_read_whole(tmp_path, monkeypatch):
    from orchard import server as server_mod
    monkeypatch.setattr(server_mod, "READ_PIDS_BYTES", 12)
    ctl = started(BUNDLE, tmp_path, holders={2: [4321], 3: [4321]})
    (tmp_path / "proc/driver/tenstorrent/2/pids").write_text("4321\n99999\n")       # 11 bytes, under the bound of 12
    (tmp_path / "proc/driver/tenstorrent/3/pids").write_text("4321\n999999\n")      # 12 bytes: at the bound, still whole
    ctl.wait_ready(60)
    assert ctl.chip_check["truncated"] == [] and ctl.chip_check["held"] == [2, 3]


def test_the_truncation_evidence_is_present_and_empty_when_nothing_was_cut(tmp_path):
    ctl = started(BUNDLE, tmp_path, holders={2: [4321], 3: [4321]})
    ctl.wait_ready(60)
    assert ctl.chip_check["truncated"] == []
