# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Which chip owns which routed expert, which experts stay on the chips and which go to host memory, and CPU models of both (issues 723 and 739).

A mixture-of-experts layer with hundreds of experts does not fit one chip. Expert parallelism gives each chip a subset of the experts of
every layer. A token's router picks `top_k` experts; each chip computes the picked experts it owns for that token, and the partial outputs
are summed across the chips (an all-reduce, or a gather to one chip).

This module holds the parts that need no chip:

  place_experts   the owner of each expert, from the expert count, the chip count, the bytes one expert takes on its chip (all layers of
                  that expert index together) and the per-chip budget. Without load figures the experts are cut into contiguous blocks.
                  With load figures (how often each expert was picked on sample text) the hottest experts go to different chips, so
                  one chip does not serve most of the picks. Every chip holds the same number of experts, give or take one, so the
                  memory is even.
  sharded_moe     the computation as the chips would do it, in torch on the CPU. A test compares it with the unsplit computation; the
                  chip emitter has to produce the same numbers.
  chips_touched   which chips each token needs, which sizes the cross-chip traffic.

For a model whose experts do not fit the chips at all (issue 739) some experts stay in host memory and the host computes them:

  choose_hot      the busiest experts of one layer from its pick counts.
  HotSet          which experts of each layer are resident on the chips, as a record (`orchard-hot-experts/1`) that the plan, a run and a port can
                  share. It is per layer. The experts that are busy differ from layer to layer, and one set of expert ids shared by all layers keeps
                  about half the picks a per-layer set keeps (Qwen3-Coder-Next, 25 percent of the experts: 81 percent against 40 percent;
                  docs/run-logs/2026-12-02-hot-set-per-layer-vs-shared.md). The memory cost is the same.
  hit_share       the share of picks a hot set keeps on the chips, from pick counts.
  tiered_moe      the layer as it would run with some experts on the chips and the rest on the host, in torch on the CPU. A test requires the
                  numbers of the all-resident layer.

Nothing here measures speed. The generator writes the split over the chips (`orchard/port_template.py`, `_moe_experts_parallel`) and not a host path;
`orchard/plan.py` and `orchard/tier_plan.py` price the layouts.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


class PlacementError(ValueError):
    """The experts cannot be placed as asked; the message says what would work."""


@dataclass
class Placement:
    owner: list[int]                                   # owner[e] is the chip that holds expert e
    chips: int
    bytes_per_expert: float
    experts_per_chip: list[int] = field(default_factory=list)
    bytes_per_chip: list[float] = field(default_factory=list)
    load_per_chip: list[float] = field(default_factory=list)

    def experts_of(self, chip: int) -> list[int]:
        return [e for e, c in enumerate(self.owner) if c == chip]


def _counts(n_experts: int, chips: int) -> list[int]:
    return [n_experts // chips + (1 if i < n_experts % chips else 0) for i in range(chips)]


def place_experts(n_experts: int, chips: int, bytes_per_expert: float, budget_bytes_per_chip: float, load: list[float] | None = None) -> Placement:
    for name, v in (("n_experts", n_experts), ("chips", chips), ("bytes_per_expert", bytes_per_expert), ("budget_bytes_per_chip", budget_bytes_per_chip)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
            raise PlacementError(f"{name} must be a positive number, got {v!r}")
    n_experts, chips = int(n_experts), int(chips)
    if load is not None and len(load) != n_experts:
        raise PlacementError(f"load has {len(load)} entries for {n_experts} experts")
    fit = int(budget_bytes_per_chip // bytes_per_expert)               # experts one chip can hold
    if fit < 1:
        raise PlacementError(f"one expert takes {bytes_per_expert:.0f} bytes and a chip's budget is {budget_bytes_per_chip:.0f}")
    counts = _counts(n_experts, chips)
    if max(counts) > fit:
        need = -(-n_experts // fit)
        raise PlacementError(f"{n_experts} experts of {bytes_per_expert:.0f} bytes do not fit {chips} chips of {budget_bytes_per_chip:.0f} bytes; "
                             f"at least {need} chips are needed, or a smaller format")
    owner = [0] * n_experts
    if load is None:
        e = 0
        for chip, c in enumerate(counts):
            for _ in range(c):
                owner[e] = chip
                e += 1
    else:
        room = list(counts)
        total = [0.0] * chips
        for e in sorted(range(n_experts), key=lambda i: -load[i]):       # hottest first, onto the least loaded chip that has room
            chip = min((c for c in range(chips) if room[c] > 0), key=lambda c: (total[c], c))
            owner[e] = chip
            room[chip] -= 1
            total[chip] += load[e]
    per = [sum(1 for c in owner if c == i) for i in range(chips)]
    loads = [sum((load[e] if load else 1.0) for e in range(n_experts) if owner[e] == i) for i in range(chips)]
    return Placement(owner=owner, chips=chips, bytes_per_expert=bytes_per_expert, experts_per_chip=per,
                     bytes_per_chip=[c * bytes_per_expert for c in per], load_per_chip=loads)


def chips_touched(chosen, placement: Placement) -> list[set[int]]:
    """For each token, the set of chips that own at least one of its chosen experts. `chosen` is a [tokens, top_k] integer tensor."""
    return [{placement.owner[int(e)] for e in row} for row in chosen]


def sharded_moe(x, router, experts, top_k: int, placement: Placement, on_expert=None):
    """The MoE layer computed chip by chip. x [tokens, dim]; router [dim, n_experts]; experts[e] = (gate, up, down) with gate and up [dim, ff] and
    down [ff, dim]. Softmax router, top_k picks with weights renormalised over the picks, silu-gated expert MLP, weighted sum.
    `on_expert(chip, expert)` is called for each expert a chip runs (a test uses it to check that no chip touches another chip's expert)."""
    import torch
    import torch.nn.functional as F

    probs = (x @ router).softmax(-1)
    w, idx = probs.topk(top_k, dim=-1)
    w = w / w.sum(-1, keepdim=True)
    total = torch.zeros_like(x)
    for chip in range(placement.chips):
        partial = torch.zeros_like(x)
        for e in placement.experts_of(chip):
            hit = (idx == e)
            rows = hit.any(-1).nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                continue
            if on_expert is not None:
                on_expert(chip, e)
            g, u, d = experts[e]
            xe = x[rows]
            out = (F.silu(xe @ g) * (xe @ u)) @ d
            partial[rows] += (w[rows] * hit[rows]).sum(-1, keepdim=True) * out
        total += partial                                            # the cross-chip reduction
    return total


# ---- hot experts on the chips, the rest in host memory (issue 739) -------------------------------------------------------------

HOT_SCHEMA = "orchard-hot-experts/1"
MAX_EXPERTS = 65536                # the most experts one layer may have in a record
MAX_LAYERS = 1024
MAX_SOURCE = 200


def _whole(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _load_ok(v) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
        return False
    return not isinstance(v, float) or math.isfinite(v)      # finite: ok a float here, so no integer too large for one


def choose_hot(load, n_hot: int) -> list[int]:
    """The indices of the `n_hot` busiest experts of one layer, in index order; a tie goes to the lower index. `load[e]` is how often expert e was picked."""
    if isinstance(load, (str, bytes)) or not isinstance(load, (list, tuple)) or not load:
        raise PlacementError("load must be a non-empty list of pick counts")
    if len(load) > MAX_EXPERTS:
        raise PlacementError(f"a layer has at most {MAX_EXPERTS} experts, got {len(load)}")
    if not all(_load_ok(v) for v in load):
        raise PlacementError("every load must be a finite number that is not negative")
    if not _whole(n_hot) or not 0 <= n_hot <= len(load):
        raise PlacementError(f"the number of hot experts must be a whole number from 0 to {len(load)}, got {n_hot!r}")
    return sorted(sorted(range(len(load)), key=lambda e: (-load[e], e))[:n_hot])


def _counts_shape(counts) -> tuple[int, int]:
    """(layers, experts) of `counts[layer][expert]`, refusing anything that is not a rectangle of whole, non-negative pick counts."""
    if isinstance(counts, (str, bytes)) or not isinstance(counts, (list, tuple)) or not counts:
        raise PlacementError("counts must be a non-empty list with one list of pick counts per layer")
    if len(counts) > MAX_LAYERS:                       # the limits come first: nothing below sorts, sums or scans an input that is over one
        raise PlacementError(f"counts may cover at most {MAX_LAYERS} layers, got {len(counts)}")
    width = None
    for layer in counts:
        if isinstance(layer, (str, bytes)) or not isinstance(layer, (list, tuple)) or not layer:
            raise PlacementError("each layer's counts must be a non-empty list")
        if len(layer) > MAX_EXPERTS:
            raise PlacementError(f"a layer may count at most {MAX_EXPERTS} experts, got {len(layer)}")
        if width is None:
            width = len(layer)
        elif len(layer) != width:
            raise PlacementError("every layer must count the same number of experts")
        if not all(_whole(v) and v >= 0 for v in layer):
            raise PlacementError("every pick count must be a whole number that is not negative")
    return len(counts), width


@dataclass(frozen=True)
class HotSet:
    """The experts of each layer that stay on the chips. `layers[l]` holds the expert indices of layer l, in index order."""
    n_experts: int
    layers: tuple
    source: str = ""

    def __post_init__(self):
        if not _whole(self.n_experts) or not 1 <= self.n_experts <= MAX_EXPERTS:
            raise PlacementError(f"n_experts must be a whole number from 1 to {MAX_EXPERTS}, got {self.n_experts!r}")
        if isinstance(self.layers, (str, bytes)) or not isinstance(self.layers, (list, tuple)) or not 1 <= len(self.layers) <= MAX_LAYERS:
            raise PlacementError(f"layers must be a list of 1 to {MAX_LAYERS} lists of expert indices")
        fixed = []
        for layer in self.layers:
            if isinstance(layer, (str, bytes)) or not isinstance(layer, (list, tuple)):
                raise PlacementError("each layer must be a list of expert indices")
            if len(layer) > self.n_experts:          # refused for its length before any element is read: a layer cannot hold more distinct ids than there are experts
                raise PlacementError(f"a layer names more experts than the model has ({self.n_experts})")
            if not all(_whole(e) and 0 <= e < self.n_experts for e in layer):
                raise PlacementError(f"every expert index must be a whole number from 0 to {self.n_experts - 1}")
            if len(set(layer)) != len(layer):
                raise PlacementError("a layer names an expert twice")
            fixed.append(tuple(sorted(layer)))
        if not isinstance(self.source, str) or len(self.source) > MAX_SOURCE or any(ord(c) < 32 or ord(c) == 127 for c in self.source):
            raise PlacementError(f"source must be a line of text of at most {MAX_SOURCE} characters")
        object.__setattr__(self, "layers", tuple(fixed))

    def layer(self, index: int) -> tuple:
        return self.layers[index]

    @property
    def uniform(self) -> bool:
        """Whether every layer has the same hot experts (one set shared by all layers)."""
        return all(layer == self.layers[0] for layer in self.layers)

    def record(self) -> dict:
        return {"schema": HOT_SCHEMA, "n_experts": self.n_experts, "n_layers": len(self.layers), "layers": [list(layer) for layer in self.layers],
                "source": self.source}

    @staticmethod
    def from_record(rec) -> "HotSet":
        if not isinstance(rec, dict) or set(rec) != {"schema", "n_experts", "n_layers", "layers", "source"}:
            raise PlacementError("a hot-expert record is an object with schema, n_experts, n_layers, layers and source")
        if rec["schema"] != HOT_SCHEMA:
            raise PlacementError(f"the record's schema is {rec['schema']!r}, not {HOT_SCHEMA}")
        layers = rec["layers"]
        if not _whole(rec["n_layers"]) or not isinstance(layers, list) or rec["n_layers"] != len(layers):
            raise PlacementError("n_layers must be a whole number equal to the number of layers listed")
        return HotSet(rec["n_experts"], layers, rec["source"])

    @staticmethod
    def from_counts(counts, n_hot: int, *, shared: bool = False, source: str = "") -> "HotSet":
        """The `n_hot` busiest experts of each layer from `counts[layer][expert]`; with `shared`, one set chosen on the counts summed over the layers
        and used for every layer."""
        n_layers, n_experts = _counts_shape(counts)
        if shared:
            total = [sum(counts[layer][e] for layer in range(n_layers)) for e in range(n_experts)]
            one = tuple(choose_hot(total, n_hot))
            return HotSet(n_experts, (one,) * n_layers, source)
        return HotSet(n_experts, tuple(tuple(choose_hot(list(counts[layer]), n_hot)) for layer in range(n_layers)), source)


def hit_share(hot: HotSet, counts):
    """The share of the picks in `counts[layer][expert]` that fall on experts the hot set keeps on the chips, or None when there are no picks."""
    n_layers, n_experts = _counts_shape(counts)
    if n_layers != len(hot.layers):
        raise PlacementError(f"the counts cover {n_layers} layers and the hot set names {len(hot.layers)} layers")
    if n_experts != hot.n_experts:
        raise PlacementError(f"the counts cover {n_experts} experts and the hot set {hot.n_experts} experts")
    total = sum(sum(layer) for layer in counts)
    if total == 0:
        return None
    return sum(counts[layer][e] for layer in range(n_layers) for e in hot.layers[layer]) / total


def tiered_moe(x, router, experts, top_k: int, hot, on_expert=None):
    """One MoE layer with the experts of `hot` on the chips and the others on the host, computed on the CPU. Same arguments and numbers as the
    all-resident layer (`sharded_moe` with one chip): softmax router, top_k picks with weights renormalised over the picks, silu-gated expert MLP,
    weighted sum. `on_expert(tier, expert)` is called for each expert that some token picked, with tier "chip" or "host"."""
    import torch
    import torch.nn.functional as F

    n = len(experts)
    if router.shape[-1] != n:
        raise PlacementError(f"the router scores {router.shape[-1]} experts and {n} experts were given")
    if not _whole(top_k) or not 1 <= top_k <= n:
        raise PlacementError(f"top_k must be a whole number from 1 to {n}, got {top_k!r}")
    if isinstance(hot, (str, bytes)):
        raise PlacementError("the hot experts must be an iterable of expert indices, not text")
    try:
        hot = list(hot)               # read once: an iterator or a generator is used up by the first pass over it
    except TypeError as exc:
        raise PlacementError("the hot experts must be an iterable of expert indices") from exc
    except Exception as exc:          # an iterator that fails while it is read
        raise PlacementError(f"the hot experts could not be read: {type(exc).__name__}") from exc
    if not all(_whole(e) and 0 <= e < n for e in hot) or len(set(hot)) != len(hot):
        raise PlacementError(f"the hot experts must be distinct whole numbers from 0 to {n - 1}")
    resident = set(hot)
    probs = (x @ router).softmax(-1)
    w, idx = probs.topk(top_k, dim=-1)
    w = w / w.sum(-1, keepdim=True)
    out = torch.zeros_like(x)
    for e in range(n):
        hit = (idx == e)
        rows = hit.any(-1).nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            continue
        if on_expert is not None:
            on_expert("chip" if e in resident else "host", e)
        g, u, d = experts[e]
        xe = x[rows]
        out[rows] += (w[rows] * hit[rows]).sum(-1, keepdim=True) * ((F.silu(xe @ g) * (xe @ u)) @ d)
    return out
