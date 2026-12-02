# The tt-lang pair on two tt-metal trees (issue 95), and where upstream stands (2026-12-02)

One box, one run of each kernel, one lease of a two-chip board, no other process on the chips. These are probes and make no benchmark.

## Question

Orchard pins a simulator and a chip compiler built from one tt-lang commit (`ttlang_pin.py`): `tt-lang-sim 1.1.10+gfec38c6` and `tt-lang 1.1.10.dev20261026+light`
(build_info: tt-lang `fec38c6de`, tt-metal `0e9d200`, tag `v0.79.0-dev20260917`). On 2026-10-29 that pair ran 12 kernels on a chip at PCC 0.99999 or better, with
the host tt-metal at v0.80.0 (`2026-10-29-ttlang-pair-chip-check.md`). The host tree is now `v0.82.0-dev20261023-70`. Does the pair still run, and on which tree?

## Result

The kernels are the smoke `eltwise_add` (256 x 256), the library `rmsnorm` (64 x 128 and 3072 x 128) and the reduction kernel `readout_r1_a6` (64 x 128 and 3072 x 128),
which tt-lang 1.1.6 cannot compile (issue 205). The pair's venv ran each on both trees under the same lease, with the exports of
`tt-lang-setup-external-tt-metal --tt-metal-dir TREE`.

| Tree | Kernel and shape | Result |
|---|---|---|
| v0.82.0-dev20261023-70 (the host tree) | all 5 rows | fail: `Failed to generate binaries for ttlang_kernel_write_<hash>` in tt-metal's JIT build (`jit_build/build.cpp`, brisc) |
| v0.78.0 | smoke `eltwise_add` 256 x 256 | runs, PCC 0.99999 |
| v0.78.0 | `rmsnorm` 64 x 128 / 3072 x 128 | runs, PCC 0.99999 / 1.0 |
| v0.78.0 | `readout_r1_a6` 64 x 128 / 3072 x 128 | runs, PCC 0.99999 / 0.99999 |

The pair's compiler wrote its kernel source in every case; the difference is tt-metal's build of that source. The first line of the v0.82 failure is the JIT build for the
brisc target. I did not read the compiler's own error behind it, so the cause named in issue 95 (tt-metal v0.81 removed `binary_op_init_common` and `pack_tile_block`
and moved `kernel_profiler.hpp`) is an inference here. Two facts support it: the v0.82 tree has the new header layout (`tt_metal/hw/inc/api/debug/`), and tt-lang main
(`3ef576bf5`, 2026-11-23) still defines both old ops (`TTKernel_PackTileBlockOp`, `TTKernel_BinaryOpInitCommonOp`).

A simulator and compiler pair that works on a chip therefore exists today, and its runtime must be a tt-metal tree at v0.80 or older. The tree built here is v0.78.0, one
minor release below the compiler's own v0.79 base.

## Where upstream stands

- tt-lang main is `3ef576bf5` (2026-11-23). The pin (`fec38c6de`, 2026-10-22) is 4 commits behind it: simulator emulator CI and tooling, no compiler change.
- The operator's local tree was 97 commits behind (`a3c86d502`, 2026-08-18). It now sits at main. It already lacked `Accept shape argument for reductions (#938)`, the change that
  makes the pair compile the reduction kernels of issue 205; the pin has it.
- No tt-metal uplift has landed in tt-lang since `[uplift-B] Uplift tt-metal to v0.79.0-dev20260917 (#1032)`, 2026-09-17. No open uplift work was found.
- Public PyPI still stops at tt-lang 1.1.6 (2026-07-18). The engineering index has monthly folders up to `2026-10` and none for November or December.
- `tt-emule`, the compiler-backed emulator in upstream main (`scripts/install-tt-lang-emule.sh`), builds its emulator from a private repository with a credential. It
  was not available here, so no emulated run of compiled kernels was made.

## What changed in orchard

- `ttlang_pin.RUNTIME_TREE_LAST_MINOR = 80` records the limit.
- `ttlang-consistency` has a row `runtime tree`: ok at v0.80 or older, a non-blocking mismatch above it (the simulator phase needs no tree), unknown when no version can be read. It judges the tree that the pair venv's exports name, because the hardware phase runs on that tree; a tree passed with `--tt-metal-dir` is only inspected, and the row says so when the two differ. The way out it names is `tt-orchard kernel-env --pair --apply --tt-metal-dir DIR`, which records DIR in the exports.
- By default the check looks at the tree that the pair venv's exports name (`TT_METAL_HOME` in `orchard-pair-exports.sh`), and then at `~/tt-metal`. The flag and
  `ORCHARD_TT_METAL_DIR` still win.
- On this box the pair venv's exports were rewritten for the v0.78.0 tree (old file kept beside it as `orchard-pair-exports.sh.v082-host-tree.bak`). With them,
  `ttl.build_info()` recorded under a lease gave the pinned pair and the `hardware tree` row of `ttlang-consistency` reads ok (it was a to-do).

## Limits

Three kernels and five rows per tree, one run each. The v0.78.0 tree was built for other work (its directory name says `pre-fabricfix`), and the pair's compiler targets v0.79, so a
run on v0.78.0 shows that these kernels build and run there. It says nothing about kernels that use features added in v0.79. The v0.82 result is one tree at one commit. A
mixed process cannot use both: a port that calls `ttnn` on the v0.82 tree cannot also run tt-lang kernels from this pair in the same process.
