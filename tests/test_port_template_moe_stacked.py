# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Stacked expert tensors in the generated sparse MoE block (issue 917).

The released Qwen4-35B-A3B checkpoint stores the routed experts of each layer as two stacked tensors, `experts.gate_up_proj` [E, 2 * inter, hidden] (gate first, then up)
and `experts.down_proj` [E, hidden, inter]. Before issue 917 the generator accepted only one tensor per expert and refused the stacked form, so the whole block fell back
to one bf16 tensor per stacked name, replicated on every chip: a DRAM out-of-memory at load on the real checkpoint (`TT_FATAL ... 1073741824 B`, one layer's
`gate_up_proj`). The stacked form is written only in the expert-parallel form, because only that loader reads a stacked tensor and cuts it into slots.

These tests run the generated block through the torch-backed fake ttnn against the real transformers `Qwen4ExpTextSparseMoeBlock` on a mesh of 2 and 4 chips, as
tests/test_port_template_moe_parallel.py does for the per-expert layout, and check that a stacked checkpoint and the same weights stored per expert end up as the same
tensors on the chips."""
from __future__ import annotations

import collections

import pytest
import torch

from orchard import port_template as pt
import fake_ttnn_compute as fake
from test_port_template import import_port
from test_port_template_moe import SEQ, _checkpoint, _generate, _hf_block

E, INTER, HIDDEN = 8, 64, 64                          # the tiny fixture's expert count and widths
PER_LAYER = E * 3 * INTER * HIDDEN * 2                # one layer's experts, bf16
TOTAL = PER_LAYER * 4                                 # four layers hold experts
_PORTS = iter(range(10 ** 6))


def stack_all(tensors):
    """Describe the fixture's experts the way the released checkpoint stores them: two stacked tensors in every layer, no per-expert tensor."""
    out = [t for t in tensors if ".mlp.experts." not in t["name"]]
    for layer in range(4):
        out.append({"name": f"model.layers.{layer}.mlp.experts.gate_up_proj", "dtype": "BF16", "shape": [E, 2 * INTER, HIDDEN]})
        out.append({"name": f"model.layers.{layer}.mlp.experts.down_proj", "dtype": "BF16", "shape": [E, HIDDEN, INTER]})
    tensors[:] = out


def stacked_text(monkeypatch, budget=TOTAL // 2):
    monkeypatch.setattr(pt, "MOE_EXPERT_BYTES_MAX", budget)
    text, p = _generate(mutate_tensors=stack_all)
    assert p.stubs == [], [s.reason for s in p.stubs]
    return text


def load_model(monkeypatch, tmp_path, text, chips, stacked=True, seed=11):
    mod = import_port(monkeypatch, text, tmp_path, name=f"generated_port_{next(_PORTS)}")
    _config, block = _hf_block(seed)
    model = mod.load(str(_checkpoint(tmp_path, block, stacked=stacked)), fake.MeshDevice(chips))
    return mod, model, block


def run_block(monkeypatch, tmp_path, text, chips):
    mod, model, block = load_model(monkeypatch, tmp_path, text, chips)
    x_host = (torch.randn(1, SEQ, 64, generator=torch.Generator().manual_seed(5)) * 0.8).to(torch.bfloat16)
    x = fake.Tensor(x_host.reshape(1, 1, SEQ, 64).float(), replicated=True, layout="TILE")
    with torch.no_grad():
        want = block(x_host.float()).float()
    return mod._A_mlp(model, 0, x, list(range(SEQ))), want


def check(out, want):
    scale = want.abs().max().item()
    assert scale > 0.2
    for c in range(out.t.shape[0]):
        err = (out.t[c].float().reshape(want.shape) - want).abs().max().item()
        assert err <= 0.05 * scale, f"chip {c}: max abs error {err} against scale {scale}"


# ---- the plan ---------------------------------------------------------------------------------------------------------------------------------

def test_stacked_experts_in_every_layer_are_recognised_and_placed_for_sharding(monkeypatch):
    text = stacked_text(monkeypatch)
    _t, p = _generate(mutate_tensors=stack_all)
    for n in ("gate_up_proj", "down_proj"):
        assert p.placements[f"model.layers.{{i}}.mlp.experts.{n}"] == "expert_shard", n
    assert "per-expert" not in "".join(s.reason for s in p.stubs)
    assert "parallel=True" in text and "_moe_experts_parallel" in text


def test_stacked_experts_are_written_in_the_parallel_form_even_when_they_fit_one_chip(monkeypatch):
    """Only the sharded loader cuts a stacked tensor into slots, so a small stacked checkpoint takes the parallel form too (one chip holds all the slots)."""
    monkeypatch.setattr(pt, "MOE_EXPERT_BYTES_MAX", 10 * TOTAL)
    text, p = _generate(mutate_tensors=stack_all)
    assert p.stubs == [] and "parallel=True" in text


def test_the_stacked_names_are_not_left_as_replicated_tile_weights(monkeypatch):
    """The failure of the first Qwen4-35B-A3B run: the stacked tensors were placed as plain tile tensors and uploaded whole, replicated on every chip."""
    stacked_text(monkeypatch)
    _t, p = _generate(mutate_tensors=stack_all)
    assert not [n for n, role in p.placements.items() if "experts.gate_up_proj" in n and role == "tile"]


def test_a_stacked_checkpoint_whose_shapes_disagree_is_refused_with_the_shapes_named():
    def wrong_down(tensors):
        stack_all(tensors)
        for t in tensors:
            if t["name"].endswith("experts.down_proj"):
                t["shape"] = [E, HIDDEN, INTER // 2]

    _text, p = _generate(mutate_tensors=wrong_down)
    reasons = " ".join(s.reason for s in p.stubs if s.function.endswith("_mlp"))
    assert "stacked" in reasons and "shape" in reasons, reasons


def test_a_checkpoint_that_mixes_both_layouts_is_refused_with_a_reason_that_says_so():
    def mixed(tensors):
        stack_all(tensors)
        tensors[:] = [t for t in tensors if not t["name"].startswith("model.layers.1.mlp.experts.")]
        for e in range(E):
            for n, shape in (("gate_proj", [INTER, HIDDEN]), ("up_proj", [INTER, HIDDEN]), ("down_proj", [HIDDEN, INTER])):
                tensors.append({"name": f"model.layers.1.mlp.experts.{e}.{n}.weight", "dtype": "BF16", "shape": shape})

    _text, p = _generate(mutate_tensors=mixed)
    reasons = " ".join(s.reason for s in p.stubs if s.function.endswith("_mlp"))
    assert "both layouts" in reasons or "mix" in reasons, reasons


# ---- the comparison with the transformers module -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("chips", [2, 4])
def test_the_block_reading_a_stacked_checkpoint_matches_the_transformers_module(monkeypatch, tmp_path, chips):
    out, want = run_block(monkeypatch, tmp_path, stacked_text(monkeypatch), chips)
    check(out, want)


def test_a_stacked_checkpoint_and_the_same_weights_per_expert_end_up_as_the_same_tensors_on_the_chips(monkeypatch, tmp_path):
    """The equivalence the first test cannot show alone: both layouts of one block give byte-identical sharded weights."""
    monkeypatch.setattr(pt, "MOE_EXPERT_BYTES_MAX", TOTAL // 2)
    per_text, p = _generate()
    assert p.stubs == [] and "parallel=True" in per_text
    st_text = stacked_text(monkeypatch)
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    _m1, per_model, _b = load_model(monkeypatch, tmp_path / "a", per_text, 4, stacked=False)
    _m2, st_model, _b = load_model(monkeypatch, tmp_path / "b", st_text, 4, stacked=True)
    slots = [n for n in per_model["dev"] if ".experts.slot" in n and n.startswith("model.layers.0.")]
    assert len(slots) == 4
    for n in slots:
        assert torch.equal(per_model["dev"][n].t, st_model["dev"][n].t), n


def test_slot_j_of_chip_c_holds_expert_c_times_per_plus_j_in_the_stacked_layout(monkeypatch, tmp_path):
    _mod, model, block = load_model(monkeypatch, tmp_path, stacked_text(monkeypatch), 4)
    gate_up = block.state_dict()["experts.gate_up_proj"].to(torch.bfloat16)
    down = block.state_dict()["experts.down_proj"].to(torch.bfloat16)
    w = model["dev"]["model.layers.0.mlp.experts.slot1.gate_up.weight"].t          # [chips, 1, in, 2 * inter]: gate then up
    d = model["dev"]["model.layers.0.mlp.experts.slot1.down_proj.weight"].t        # [chips, 1, inter, hidden]
    for c in range(4):
        e = c * 2 + 1
        assert torch.equal(w[c, 0, :, :INTER].to(torch.bfloat16), gate_up[e][:INTER].t())
        assert torch.equal(w[c, 0, :, INTER:].to(torch.bfloat16), gate_up[e][INTER:].t())
        assert torch.equal(d[c, 0].to(torch.bfloat16), down[e].t())


def test_no_stacked_tensor_is_uploaded_whole(monkeypatch, tmp_path):
    _mod, model, _block = load_model(monkeypatch, tmp_path, stacked_text(monkeypatch), 4)
    assert not [n for n in model["dev"] if n.endswith(".experts.gate_up_proj") or n.endswith(".experts.down_proj")]
    assert not [n for n in model["host"] if ".experts." in n]


# ---- what load refuses --------------------------------------------------------------------------------------------------------------------------

def test_a_mesh_too_small_for_the_stacked_experts_is_refused_and_the_message_names_the_chips_needed(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match=r"at least 2 chips"):
        load_model(monkeypatch, tmp_path, stacked_text(monkeypatch), 1)


def test_a_chip_count_the_stacked_experts_do_not_divide_is_refused(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match=r"8 experts do not split evenly over 3 chips"):
        load_model(monkeypatch, tmp_path, stacked_text(monkeypatch, TOTAL // 3), 3)


# ---- the loader reads each stacked tensor once ---------------------------------------------------------------------------------------------------

def test_each_stacked_tensor_is_read_from_disk_once_not_once_per_expert(monkeypatch, tmp_path):
    """A stacked tensor of the real checkpoint is 1 GiB. Reading it again for every slot (256 experts over 4 chips = 64 slots) would read 64 GiB per layer."""
    text = stacked_text(monkeypatch)
    mod = import_port(monkeypatch, text, tmp_path, name=f"generated_port_{next(_PORTS)}")
    _config, block = _hf_block(11)
    snap = _checkpoint(tmp_path, block, stacked=True)
    reads = collections.Counter()
    real = mod.safe_open

    class Counting:
        def __init__(self, path, framework="pt"):
            self.f = real(path, framework=framework)

        def __enter__(self):
            self.f.__enter__()
            return self

        def __exit__(self, *a):
            return self.f.__exit__(*a)

        def keys(self):
            return self.f.keys()

        def get_tensor(self, name):
            reads[name] += 1
            return self.f.get_tensor(name)

        def get_slice(self, name):
            return self.f.get_slice(name)

    monkeypatch.setattr(mod, "safe_open", Counting)
    mod.load(str(snap), fake.MeshDevice(4))
    stacked = {n: c for n, c in reads.items() if n.endswith(".experts.gate_up_proj") or n.endswith(".experts.down_proj")}
    assert len(stacked) == 4 * 2                          # four layers, two stacked tensors each
    assert set(stacked.values()) == {1}, stacked


# ---- mutations of the emitted loader: each must turn a comparison red ---------------------------------------------------------------------------------

MUTATIONS = {
    "gate and up halves are swapped": ("gu[e, :inter]", "gu[e, inter:]"),
    "the down weight is not transposed": ("down[e].to(torch.bfloat16).t().contiguous()", "down[e].to(torch.bfloat16).contiguous()"),
    "slot j of chip c is expert j*chips + c": ("ids = [c * per + j for c in range(chips)]", "ids = [j * chips + c for c in range(chips)]"),
}


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_each_mutation_of_the_stacked_loader_turns_the_comparison_red(monkeypatch, tmp_path, name):
    text = stacked_text(monkeypatch)
    old, new = MUTATIONS[name]
    assert old in text, f"the emitted text no longer contains {old!r}: update the mutation"
    try:
        out, want = run_block(monkeypatch, tmp_path, text.replace(old, new, 1), 4)
    except (ValueError, RuntimeError, IndexError, AssertionError):
        return                                          # a loader that cannot run is red too
    with pytest.raises(AssertionError):
        check(out, want)
