# Documentation index

| Page | What it is |
|---|---|
| [releases.md](releases.md) | How the version number is computed from `changes/` fragments, how a release is cut, and how to move an open pull request to fragments |
| [canning.md](canning.md) | The canning step: how a brought-up model becomes a v6 thin bundle that `tt-model` can install and serve (spec, adapter, gate, boot check) |
| [qwen4-faux.md](qwen4-faux.md) | The Qwen4-shaped test checkpoints: what they are, the layer equations, the config keys, the tensor map, what is verified or assumed, and a CPU quick start |
| [proofs.md](proofs.md) | Each claim in the README, the evidence for it and what has not been shown |
| [project-log.md](project-log.md) | The dated project log: what was done, found and left open, with each run's numbers |
| [test-tiers.md](test-tiers.md) | Test markers, the repository-wide guards and the diff selector for a fast loop; the full suite is still the gate before a merge |
| [pr-hardening-checklist.md](pr-hardening-checklist.md) | The twelve items a pull request answers before a review is requested |
| [safe-reading.md](safe-reading.md) | `orchard/safeio.py`: guards for reading files other programs wrote, and how to review a new reader |
| [runtime-hazards.md](runtime-hazards.md) | Runtime hazards that published model cards and bundles report, each marked as a claim this repository has not reproduced |
| [bundle-capabilities.md](bundle-capabilities.md) | The `orchard-capabilities.json` file: what stage 0 compares a new model with |
| [text-runtime.md](text-runtime.md) | The route for a text model whose port is a set of scripts in this repository |
| [can-cards.md](can-cards.md) | The tt-model card conventions applied to canned models |
| [benchmark-rules.md](benchmark-rules.md) | Rules for benchmarking a new-architecture bring-up (the resident-runtime contract) |
| [coder-sampling.md](coder-sampling.md) | A paired test of greedy decoding against sampling on the coder, and the tier keys that set sampling |
| [weights-source.md](weights-source.md) | Which installed packages can serve swapped weights |
| [tool-result-dedupe.md](tool-result-dedupe.md) | How a repeat read of an unchanged file is answered with a short note in the agent loop |
| [issue-triage.md](issue-triage.md) | The open-issue triage of 2026-10-30 (a dated snapshot) |
| [runbooks/qwen4-drop-day.md](runbooks/qwen4-drop-day.md) | The release-day runbook for a new Qwen release |
| [pr-bodies/](pr-bodies/) | Pull request descriptions kept as files |
| [run-logs/](run-logs/) | Write-ups of real runs, benchmarks and publishing (one file per event) |
| [runbooks/hardware-validation.md](runbooks/hardware-validation.md) | How the hardware checks, the park check and the first run were done |
| [classify-bench/](classify-bench/README.md) | The classification bench: stage 0 against blind labels on 42 models |
| [restricted-head-parity.md](restricted-head-parity.md) | The parity report for a model whose head reads rows of the nearest model's `lm_head` |
| [analysis/](analysis/) | Analyses of other models and of speed |
| [design/](design/) | Design notes that were not built |
| [superpowers/specs/](superpowers/specs/) | Design specs, one per feature |
| [superpowers/plans/](superpowers/plans/) | Implementation plans |

The decisions and standing rules are in [../CLAUDE.md](../CLAUDE.md). The setup and operating guide is [../README.md](../README.md).
