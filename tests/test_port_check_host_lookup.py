# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Host lookup tables and the stage 2 host-share gate (issue 917).

The stage 2 load gate fails a port that keeps more than half of its weight elements on the host (`HOST_SHARE_MAX`), so that a port cannot pass by computing on
the CPU. The released Qwen4-35B-A3B checkpoint has a hashed n-gram table of 128 shards, 20.5 billion elements, that the generated port keeps on the host on purpose:
it is read by row (`_ple_ngram_embeddings`), never multiplied. Together with the routed experts on the chips (20.2 billion elements per mesh) the table put the host share
at 50.3 percent and the first stacked-experts run failed the gate after a 17 minute load.

The supervisor now writes `host_lookup_tables` into `port_check_config.json`: the exact name and shape of every checkpoint tensor that the residency policy files as an
n-gram table (`ngram_ple`) and that is a table of rows (a 2-D tensor under `ngram_embedding`). The check leaves a host tensor out of the host share only when both its
name and its shape equal one of those entries, so a port cannot hide a weight matrix there: it would have to hold the checkpoint's own table. The scan reports what it left out
as `lookup_elements` and `lookup_tensors`. Fakes only: classes whose module name is `torch`, `numpy` or `ttnn`."""
import json

import pytest
import torch
from safetensors.torch import save_file

from orchard import full_port
from test_gate_lists_host_weights import PC, device_t, scan, torch_t

SHARD = "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
SHARD_9 = "model.layers.1.ple.ple_embedding.ngram_embedding.shard_9.weight"
TABLES = {SHARD: [40, 8], SHARD_9: [40, 8]}


def table_scan(model, tables=TABLES):
    return PC.scan_weights(model, labels=["model"], lookup=tables)


# ---- the scan -----------------------------------------------------------------------------------------------------------------------------

def test_a_host_tensor_with_a_listed_name_and_shape_is_left_out_of_the_host_share_and_counted_as_a_lookup():
    r = table_scan({"host": {SHARD: torch_t(40, 8), "other": torch_t(4, 4)}, "dev": {"w": device_t(64, 64)}})
    assert r["host_elements"] == 16 and r["lookup_elements"] == 320 and r["lookup_tensors"] == 1
    assert [row["path"] for row in r["top_host"]] == ["model['host']['other']"]


def test_the_same_name_with_another_shape_stays_on_the_host_count():
    r = table_scan({"host": {SHARD: torch_t(41, 8)}})
    assert r["host_elements"] == 328 and r["lookup_elements"] == 0 and r["lookup_tensors"] == 0


def test_a_listed_shape_under_another_name_stays_on_the_host_count():
    r = table_scan({"host": {"some.big.matrix": torch_t(40, 8)}})
    assert r["host_elements"] == 320 and r["lookup_elements"] == 0


def test_a_scan_with_no_table_list_counts_everything_as_before():
    r = scan({"host": {SHARD: torch_t(40, 8)}})
    assert r["host_elements"] == 320 and r["lookup_elements"] == 0 and r["lookup_tensors"] == 0


def test_a_device_tensor_under_a_listed_name_is_a_device_tensor():
    r = table_scan({"dev": {SHARD: device_t(40, 8)}})
    assert r["device_elements"] == 320 and r["lookup_elements"] == 0


def test_the_same_table_reached_by_two_paths_is_counted_once():
    t = torch_t(40, 8)
    r = table_scan({"host": {SHARD: t}, "again": {SHARD: t}})
    assert r["lookup_elements"] == 320 and r["lookup_tensors"] == 1


def test_a_long_name_that_the_path_cuts_is_still_matched():
    """A key is cut at PATH_KEY_MAX characters in a path; the list is cut the same way, so a name over the limit still matches."""
    name = "model.language_model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_100.weight"
    assert len(name) > PC.PATH_KEY_MAX
    r = table_scan({"host": {name: torch_t(40, 8)}}, {name: [40, 8]})
    assert r["lookup_elements"] == 320 and r["host_elements"] == 0


# ---- the gate -----------------------------------------------------------------------------------------------------------------------------

def over_half_on_host():
    return {"host": {SHARD: torch_t(40, 8), SHARD_9: torch_t(40, 8)}, "dev": {"w": device_t(30, 20)}}          # 640 host, 600 device: 51.6 percent on the host


def test_the_gate_fails_the_port_whose_host_share_is_over_the_cap_without_a_table_list():
    with pytest.raises(PC.PortFailed, match="at most 50%"):
        PC.DeviceOps(1, 1).check_weights(scan(over_half_on_host()))


def test_the_gate_passes_the_same_port_when_the_tables_are_listed():
    PC.DeviceOps(1, 1).check_weights(table_scan(over_half_on_host()))


def test_the_gate_still_fails_a_port_whose_other_host_weights_are_over_the_cap_even_with_tables_listed():
    model = {"host": {SHARD: torch_t(40, 8), "w": torch_t(40, 20)}, "dev": {"w": device_t(30, 20)}}
    with pytest.raises(PC.PortFailed, match="at most 50%"):
        PC.DeviceOps(1, 1).check_weights(table_scan(model))


def test_the_recorded_weights_say_how_much_was_left_out():
    check = PC.DeviceOps(1, 1)
    check.check_weights(table_scan(over_half_on_host()))
    assert check.weights["lookup_elements"] == 640 and check.weights["lookup_tensors"] == 2


# ---- the config the supervisor writes ----------------------------------------------------------------------------------------------------------

def test_the_check_reads_a_valid_list_and_treats_a_missing_key_as_no_tables():
    assert PC.host_lookup_from_config({"model_snapshot": "x"}) == {}
    assert PC.host_lookup_from_config({"host_lookup_tables": {SHARD: [40, 8]}}) == {SHARD: [40, 8]}


@pytest.mark.parametrize("bad", [[SHARD], "x", 5, {SHARD: 5}, {SHARD: []}, {SHARD: [0, 8]}, {SHARD: [-1, 8]}, {SHARD: [True, 8]}, {SHARD: ["a", 8]}, {5: [1, 2]},
                                 {"x" * 301: [1, 2]}, {SHARD: [1] * 9}])
def test_a_malformed_list_is_refused_as_a_setup_failure(bad):
    with pytest.raises(PC.PortFailed) as err:
        PC.host_lookup_from_config({"host_lookup_tables": bad})
    assert "host_lookup_tables" in str(err.value) and err.value.kind == "setup"


def test_a_list_longer_than_the_cap_is_refused():
    with pytest.raises(PC.PortFailed):
        PC.host_lookup_from_config({"host_lookup_tables": {f"t{i}": [1, 1] for i in range(PC.LOOKUP_MAX + 1)}})


# ---- what the supervisor puts in the list --------------------------------------------------------------------------------------------------------

def snapshot(tmp_path, names):
    snap = tmp_path / "snap"
    snap.mkdir()
    save_file({n: torch.zeros(*shape, dtype=torch.bfloat16) for n, shape in names.items()}, str(snap / "model.safetensors"))
    return snap


def test_the_list_holds_the_ngram_row_tables_and_nothing_else(tmp_path):
    snap = snapshot(tmp_path, {
        SHARD: (40, 8), SHARD_9: (40, 8),
        "model.layers.1.ple.key_proj.weight": (8, 8),                          # a projection of the same block: a weight, stays on the device
        "model.layers.1.ple.conv1d.weight": (8, 1, 4),
        "model.layers.1.ple.ple_embedding.layer_multipliers": (3,),            # small host-side integers of the table
        # each of the next three passes two of the helper's three tests and fails the third, so each test is needed on its own
        "mtp.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight": (40, 8),          # a 2-D ngram_embedding tensor that the residency policy files under mtp
        "model.layers.1.ple.ple_embedding.other_table.weight": (40, 8),                    # filed as an n-gram table, 2-D, but not under ngram_embedding
        "model.layers.1.ple.ple_embedding.ngram_embedding.extra.weight": (40, 8, 2),       # under ngram_embedding and filed as one, but 3-D: not a table of rows
        "model.layers.0.mlp.experts.gate_up_proj": (4, 16, 8),
        "model.embed_tokens.weight": (50, 8)})
    assert full_port.host_lookup_tables(snap) == {SHARD: [40, 8], SHARD_9: [40, 8]}


def test_a_snapshot_without_tables_gives_an_empty_list(tmp_path):
    assert full_port.host_lookup_tables(snapshot(tmp_path, {"model.embed_tokens.weight": (50, 8)})) == {}


def test_an_unreadable_snapshot_gives_an_empty_list_and_no_error(tmp_path):
    (tmp_path / "empty").mkdir()
    assert full_port.host_lookup_tables(tmp_path / "empty") == {}
    assert full_port.host_lookup_tables(tmp_path / "missing") == {}


def test_a_list_over_the_cap_is_not_written_at_all(tmp_path, monkeypatch):
    monkeypatch.setattr(full_port, "HOST_LOOKUP_MAX", 1)
    assert full_port.host_lookup_tables(snapshot(tmp_path, {SHARD: (40, 8), SHARD_9: (40, 8)})) == {}


# ---- the wiring: the supervisor writes the list, the check reads it ----------------------------------------------------------------------------------

from test_port_check_positions_option import config as written_config, run_to_the_end_of_stage_2          # noqa: E402
from test_supervisor import Rig                                                                      # noqa: E402
from test_supervisor_full_port import with_snapshot                                                  # noqa: E402


@pytest.fixture
def rig(tmp_path):
    r = Rig(tmp_path)
    with_snapshot(r, tmp_path)
    r.args.full_port = True
    yield r
    r.close()


wiring = pytest.mark.usefixtures("stub_tools", "unbuilt_stages_5_6")


@wiring
def test_a_snapshot_with_ngram_tables_has_them_in_the_check_config(rig, tmp_path):
    save_file({SHARD: torch.zeros(40, 8, dtype=torch.bfloat16)}, str(tmp_path / "snapshot" / "model.safetensors"))
    run_to_the_end_of_stage_2(rig)
    assert written_config(rig)["host_lookup_tables"] == {SHARD: [40, 8]}


@wiring
def test_a_snapshot_without_tables_leaves_the_config_as_it_was(rig):
    run_to_the_end_of_stage_2(rig)
    assert "host_lookup_tables" not in written_config(rig)


# ---- the real check, in its subprocess, with a port that keeps a table on the host -----------------------------------------------------------------------

from port_check_fakes import make_run, run_template                                                  # noqa: E402

TABLE_NAME = "model.ple.ple_embedding.ngram_embedding.shard_0.weight"
TABLE_PORT = '''
import ttnn
class Tensor:
    pass
Tensor.__module__ = "torch"
def _t(*shape):
    t = Tensor(); t.shape = shape; n = 1
    for d in shape:
        n *= d
    t.numel = lambda: n; t.dtype = "f"
    return t
def _peak(i):
    for _ in range(64):
        ttnn.linear(None, None)
    v = [0.0] * 200
    v[i] = 1.0
    return v
def load(model_dir, mesh_device):
    return {"host": {"%s": _t(50, 40)}, "dev": {"w": ttnn.from_torch(_t(4, 4), device=mesh_device)}}
def prefill(model, ids):
    return _peak(100)
def decode_step(model, token_id, position):
    return _peak(token_id + 1)
def close(model):
    pass
''' % TABLE_NAME


def test_the_real_check_fails_a_port_that_keeps_a_table_on_the_host_when_no_table_is_listed(tmp_path):
    run, stage, _snap = make_run(tmp_path, TABLE_PORT)
    done = run_template(tmp_path, run, stage)
    assert done.returncode == 2 and "at most 50%" in done.stdout, done.stdout[-800:]


def test_the_real_check_passes_it_when_the_supervisors_list_names_the_table_and_its_shape(tmp_path):
    run, stage, snap = make_run(tmp_path, TABLE_PORT)
    (stage / full_port.CONFIG_NAME).write_text(json.dumps({"model_snapshot": str(snap), "host_lookup_tables": {TABLE_NAME: [50, 40]}}))
    done = run_template(tmp_path, run, stage)
    assert done.returncode == 0, done.stdout[-800:]
    weights = json.loads((stage / "evidence" / "port-check.json").read_text())["device_ops"]["weights"]
    assert weights["lookup_elements"] == 2000 and weights["lookup_tensors"] == 1 and weights["host_elements"] == 0


def test_the_real_check_still_fails_it_when_the_listed_shape_is_not_the_ports(tmp_path):
    run, stage, snap = make_run(tmp_path, TABLE_PORT)
    (stage / full_port.CONFIG_NAME).write_text(json.dumps({"model_snapshot": str(snap), "host_lookup_tables": {TABLE_NAME: [50, 41]}}))
    done = run_template(tmp_path, run, stage)
    assert done.returncode == 2 and "at most 50%" in done.stdout


def test_the_real_check_refuses_a_malformed_list_as_a_setup_failure(tmp_path):
    run, stage, snap = make_run(tmp_path, TABLE_PORT)
    (stage / full_port.CONFIG_NAME).write_text(json.dumps({"model_snapshot": str(snap), "host_lookup_tables": [TABLE_NAME]}))
    done = run_template(tmp_path, run, stage)
    assert done.returncode == 2 and "host_lookup_tables" in done.stdout
