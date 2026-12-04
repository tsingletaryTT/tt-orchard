# tt-orchard

[Watch a real run replayed on the project site](https://tsingletaryTT.github.io/tt-orchard/) (source in `site/`).

A new model lands on Hugging Face. You own a QuietBox 2. You want to know whether it runs on your
Blackhole chips, and you want a package other people can serve with one command.

tt-orchard does that work on the box itself. You give it a model id:

```bash
tt-orchard bringup Cloudflare/clef
```

It downloads the model, works out how it differs from a model that already runs on Tenstorrent
hardware, writes and runs the tests, brings it up on the chips, checks its output against a CPU
reference, and tries it on 1, 2 and 4 chips. It stops at a review bundle: results, risks, a model card
and the publish commands as text, for you to read first.

> **Requires [tt-gozer](https://github.com/tsingletaryTT/tt-gozer).** tt-gozer leases the chips, so
> several agents can share one QuietBox 2 without opening a device at the same time. tt-orchard will not
> start a hardware step without a gozer lease. `scripts/setup.sh` installs it for you (see
> [the recommended setup](#recommended-setup-for-a-quietbox-2)), or follow
> [section 3.2](#32-install-tt-gozer).

## The mission

Bring up a model for a QuietBox 2, on a QuietBox 2, with only the compute the QuietBox 2 has.

- **No remote model service.** The agents that write and run the tests are open-source models served on
  the same machine. One p300 board serves the coder (Qwen3-Coder-Next). The CPU serves a fallback
  (`qwen3-coder:30b` through ollama). The other board stays free for the new model's hardware tests.
  Only the opt-in outside helper (section 5.9g, off by default) calls a hosted model, and the results below that used it say so.
- **One box, shared fairly.** Every chip is leased through [tt-gozer](https://github.com/tsingletaryTT/tt-gozer).
  The supervisor never touches a chip it does not hold, and it never clears another agent's lease.
- **A model tells you what it needs.** Each model is sorted into a class: weights only, weights plus a
  sidecar, a trimmed vocabulary, a restricted head, a full port, or unknown. A weights-only model can finish in hours. A model that needs new code
  stops with a reason, and does not guess.
- **It can be left alone.** Every step, decision and evidence file goes into an append-only ledger. A run
  can be paused, resumed, and recovered after a crash. When it cannot go on, it stops as `blocked`,
  says why, and releases the hardware.
- **A person publishes.** The harness never publishes, pushes or uploads anything. The packages published on 2026-11-08 were published by a person running the publish commands, with the operator's yes for each model.

### How the tool got here

Every run below happened on one QuietBox 2 (four Blackhole chips, two p300c boards). The models are in the order of what each one
taught the tool. The first ones needed large pieces of new harness work for each stop. The later ones needed small changes, and the
last weights-only run was a supervised unattended run. The stories, with what stopped each model and what it cost to get
past, are on the [project site](https://tsingletaryTT.github.io/tt-orchard/#stories). The numbers, settings and limits are in the
run logs linked here and in `docs/project-log.md`. The community models in the catalog that stage 0 was tried on are not listed:
stage 0 sorts a model by its headers into the classes above, and the project log has the table.

| # | Model | What it needed | How far it got | Log |
|---|---|---|---|---|
| 1 | `Altworld/Hemmingway-1` (Qwen3.8-27B fine-tune) | The supervisor's working form: a known-answer first-boot check, retries for cut-off and empty replies, thinking off for agents, tested swap templates, two watchdog detectors, one test per chip count | `ready for operator review` after about 13 hours from the third launch; 1, 2 and 4 chips agree with the CPU on 31, 30 and 29 of 32 tokens; 2-chip and 1-chip packages published | [run log](docs/run-logs/2026-10-hemmingway-1.md), [second model](docs/run-logs/2026-10-openthai-run1.md) |
| 2 | `Cloudflare/clef` (post-train with a separate task head) | A class for sidecar models; a runner that refuses `pip install` into the shared environment; drafter and sampling settings for a model with no `mtp.*` tensors | Ready after 11,092 s of ledger time and two blocks; `episod/clef-p300` is public and was pulled and booted from the Hub | [project log](docs/project-log.md) |
| 3 | `ThakiCloud/RAG-Gate-27B` (retrieval gate) | Base-model research, then preflight rows for the CPU stand-in and the SFPI compiler, automatic retries, cache pruning | Gate accuracy 0.930 on 200 items; 25 of 25 labels equal to the CPU; `episod/rag-gate-27b-p300` is public | [project log](docs/project-log.md) |
| 4 | `bytkim/Qwen3.8-27B-pi` | A snapshot check that counts a model as local only if its weights are there; a fast retry after a failed multi-board start; benchmark tooling | First unattended run (six launches of one command); benchmarked at full size against its base; `episod/qwen3.8-27b-pi-p300` is public | [benchmark](docs/run-logs/2026-10-20-bytkim-pi-benchmark-full.md), [packaging](docs/run-logs/2026-10-19-bytkim-pi-packaging.md) |
| 5 | `BAAI/AREX-2` (no `mtp.*` tensors, no generation config) | Copying the nearest model's generation config; grafting its `mtp.*` head, chosen by a measured trial | By hand, the graft decodes 2.95 times as fast (50.05 against 16.95 tok/s) with the same agreement; the supervisor's automatic trial has not run on hardware | [graft log](docs/run-logs/2026-10-26-arex-2-graft-acceptance.md) |
| 6 | `ProprietaryLegal/Qwen3.8-27B-CJK-Trim` (66,533 vocabulary rows removed) | A `vocab-trim` class: stage 0 checks every kept row byte for byte against the nearest model | Supervised run to `ready for operator review` in 2,804 s of ledger time; benchmarked against its base | [benchmark](docs/run-logs/2026-10-27-cjk-trim-benchmark.md) |
| 7 | `Qwen3-Coder-Next` fused package (the coder) | No supervisor change; a role-fit test and a corrected throughput check | Decode median 79.3 tok/s over 28 samples, against 38.5 recorded for the earlier package | [run log](docs/run-logs/2026-10-28-coder-fused-decode.md) |
| 8 | `stabilityai/stable-audio-3-small-music`, `small-sfx`, `medium` | An audio path: chip transformer, audio stages, a resident runtime with benchmark rules, a decoder on the chip | 10 s clip in 0.82 s with `small-music` (CPU 3.9 to 8.0 s); 3.8 s with `medium` (CPU 38.0 s); nobody listened to the clips | [chip runs](docs/run-logs/2026-10-28-stable-audio-chip-first-runs.md), [decoder](docs/run-logs/2026-10-29-overnight-stable-audio-decoder.md) |
| 9 | `ibm-granite/granite-4.0-h-1b` (Mamba-2 hybrid) | Kernels written by the local coder, a pinned tt-lang pair, a traced decode step | 37.5 tok/s composed and 39.3 with the coder's kernels once traced; slower than composed before that | [port](docs/run-logs/2026-10-28-granite-mamba2-real-port.md), [traced](docs/run-logs/2026-10-29-granite-repeat-trace.md) |
| 10 | `openbmb/MiniCPM3-4B` (multi-latent attention) | A port script set on an existing attention op, no new kernel; two small harness changes | 33.7 tok/s in bfloat16 on one chip; 16 of 16 teacher-forced tokens match the CPU. Packaged by hand and published on 2026-11-08 as a thin bundle (`episod/minicpm3-4b-blackhole`): decode 33.5 tok/s median over 12 runs at a 2,048-token context, with prefill at 30 to 33 tok/s because the prompt goes through the decode step | [run log](docs/run-logs/2026-10-29-overnight-minicpm3-4b.md), [can and benchmark](docs/run-logs/2026-11-08-minicpm3-can-catalog.md) |
| 11 | `Qwen/Qwen3.5-35B-A3B` | A 35-line loader patch for the Coder-Next bundle's code, chosen by `fusion-candidates` | 126.8 tok/s median on two dies, 29.6 percent of the estimated floor; first 8 tokens equal to the CPU | [run log](docs/run-logs/2026-10-29-fusion-port.md) |
| 12 | `allenai/Olmo-Hybrid-7B` (gated-delta-net hybrid, no existing port) | The full-port path with the outside helper writing the stage 2 repair rounds (one repair fixed a `rope_theta` that the config leaves unset); stage 0 had to call a model with no shared tensor names a full port (PR 595); packaged by hand with `tt-orchard can`, because stage 7 skips full-port runs | Stages 0 to 6 and 8 passed (stage 7 skipped). Stage 2 top-1 agreement 1.0 over 32 tokens. Helper spend $8.60 over 7 calls. Served decode 7.3 tok/s median (2.2 to 12.3 depending on host load) and 13.9 tok/s in the stage 6 harness, on four chips, one request at a time. Published 2026-11-08 as `episod/olmo-hybrid-7b-blackhole`; the four-chip boot check of the adapter as republished after review passed (9 checks, 12.34 tok/s warm; record in PR 642, open) | [can and benchmark](docs/run-logs/2026-11-08-olmo-hybrid-7b-can.md) |
| 13 | A tiny Qwen4-shaped rehearsal model (random weights, four layers, `scripts/tiny_qwen4/make_checkpoint.py`) | Rehearses the full-port path before real Qwen4 weights exist: stage tools, verified cheat sheets, the load and ttnn-call gates, helper-driven repair rounds | Run 23 (with the helper) passed stages 0 to 6 and 8 in about 69 minutes of ledger time; stage 3 escalated once; the coherence and word-count checks are waived by the rehearsal flag because the weights are random; top-1 agreement 1.0 over 32 tokens. Runs 18, 20 and 24, where the coder wrote the ports alone, did not pass stage 2 | [first run](docs/run-logs/2026-11-03-tiny-qwen4-rehearsal-first-run.md), [2026-11-08 project log entry](docs/project-log.md) |
| 14 | `Mhaquehaque/berkelium-qwen3-32b-cadquery-v1-merged` (a LoRA merged into Qwen3-32B, for CadQuery) | A weights-only run that passed stage 2 on four chips and stopped at stage 4 because the base bundle has no two-chip profile; the two-chip package profile was built by hand | Two-chip package published 2026-11-08 as `episod/berkelium-qwen3-32b-cadquery-p300`: decode 14.4 tok/s median on one board; 21 of 24 sample replies make a valid CadQuery solid in a sandboxed check (8 prompts, 3 repeats each, so too few to call an evaluation) | [package log](docs/run-logs/2026-11-08-berkelium-2chip-package.md) |

Models 8 to 11 were driven by hand with the harness's tools. The supervisor's stages were not used on them. Rows 12 and 13 went through the
supervisor's full-port stages. Row 14 went through stage 2 of the weights-only path.

Stopped on purpose: `perplexity-ai/pplx-decider-v1.2` is a `restricted-head` model, so the run stops after stage 0 and a
person can ask for the parity report (14 of 14 answers agree on the chips). `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB` stopped at the
preflight (no installed bundle serves its base). `Plurato123/OctLLM` needs CUDA decoders. A container-package run of
`huihui-ai/Huihui-Qwen3-Coder-30B-A3B-Instruct-abliterated` is not valid evidence: the package downloads its own hard-coded repository from the
Hub and serves that base model, so the harness now runs such a container with the Hub switched off and fails the test (issue 60 stays open).
Models that need new code have gone through the `full-port` stages with the outside helper (rows 12 and 13). A person started and restarted those runs, so none of them was unattended.

The early runs were not hands-off. They blocked, and each cause was a bug in tt-orchard, fixed before the same command was run again.
The later ones needed a person for disk space and for a restart after a power event, and each of those is now a preflight check or a
block message. The harness has never run end to end with nobody touching the machine.

### Since 2026-11-13

What landed on `main` from 2026-11-13 to 2026-12-02 (pull requests 766 to 897; the dated entries in `docs/project-log.md` and the files in `docs/run-logs/` hold the
details and numbers). Each item names the record that backs it.

- **A cached decode for generated ports, run on a chip (issues 759 and 805, PRs 806 and 831).** A generated port of a standard decoder (Qwen3 style, Aion with its
  sliding windows) keeps its keys and values and decodes one row at a time, as the composed Qwen4 plans already did. On a two-chip mesh, with a port regenerated from `main`
  for Aion-1.0-Instruct-2.3B, the 24 greedy tokens were identical to the whole-sequence port on a 10-token and a 238-token prompt. On the 238-token prompt decode went from 0.77 to
  6.40 tok/s; the 10-token prompt measured 4.75 and 3.15 tok/s (one run per cell, and the first cached step compiled inside the timed window) (`docs/run-logs/2026-11-24-aion-cached-decode-chip-run.md`).
  The first cached run hung 32 minutes in the loader on a memory-mapped checkpoint tensor (issue 813); generated loaders now copy each tensor out of the map (PR 874). The published
  Aion package is the whole-sequence port, so its card numbers do not describe the cached one.
- **Aion-1.0-Instruct-2.3B was packaged and published (PR 814, 2026-11-23, with the operator's yes).** It is on the Hub as `episod/aion-1.0-instruct-2.3b-blackhole`. Teacher-forced top-1
  agreement with the CPU reference was 0.9857 (757 of 768 positions, 6 prompts); warm decode median 11.34 tok/s over 15 runs, whole-sequence port; passkey found at 343, 2,303 and
  7,583 prompt tokens. One bar missed by the letter (the water formula came back as `H₂O`, 4 of 5 questions by substring); the operator waived it and the card says so. The port replicates
  every weight on every chip, so stages 3 and 4 show that a four-chip mesh opens and gives the same answers, and the stage records and the card now say that and nothing more (issue 793;
  `docs/run-logs/2026-11-22-aion-can.md`). A person uploaded the package; `SHA256SUMS` went up last and a second fresh download verified 10 of 10.
- **`tt-orchard tier-plan` (issue 739, PRs 817, 829, 830, 857, 875).** It reads a mixture-of-experts model's `config.json` and weight index only and prints, for 1, 2 and 4 chips and each
  weight-format mix, whether the model fits replicated, with the experts split over the chips, tensor-parallel (a layout the plan assumes, taken from a published bundle's description), or with the
  experts in host memory. A host-experts row gives the experts per layer that stay on the chips, the host memory needed and the share of picks that land on a resident expert. The share is an
  estimate from OLMoE-1B-7B unless `--skew-file` supplies a measured one: for Qwen3-Coder-Next (512 experts, top 10) the busiest quarter of the experts took 81 percent of the picks on project
  documents and 75 percent on Python code, over 16,384 tokens each (`docs/run-logs/2026-11-25-expert-skew-qwen3-coder-next.md`). A row that misses only through the reserve and key-value allowance
  names `--reserve-gib` and `--kv-gib`. `tencent/Hy4-flash` is a known family (its sparse-attention layers count as multi-latent attention and its experts at their working width, 148.6B expert
  parameters). Section 4.0 describes the command. Not built: the host expert path inside a port, and any speed measurement of it.
- **Host memory in the estimate and a first-start check (issues 844 and 843, PRs 869 and 870).** The residency estimate counts the Engram tables of Hy4-flash as host memory, as the published bundle does.
  `tt-orchard first-start PACKAGE_DIR` reads a package's card and manifest and prints disk (download, caches, margin), host RAM, pinned memory, download time and ready timeout before a download
  begins. Observed on the first start of Hy4-flash: a 107 min 43 s download (440 GB) and 24 min 41 s to ready. Its card states no first-start time and its manifest sets a ready timeout of 21,600 s, so `first-start` reports the declared timeout and the figures the card gives (it checks the declared requirements, not the observed durations).
- **Speech models (PRs 818, 827, 834, 835, 842).** The preflight knows Voxtral Mini 3B and Voxtral 4B TTS as speech models, `tt-orchard speech-check` checks a running speech server (it ran against both
  bundles on chips), and `bringup --speech-clips DIR` is a speech route that serves the published bundle and never packages or uploads weights. Sections 4.0 and 4.2 describe them; the route itself
  has not run on a chip.
- **Reading profiles and the host stack.** `tt-orchard profile-read REPORT_DIR` asks the report viewer's server a fixed list of questions and writes a bounded `profile-read.json`, with no board and no
  lease (issues 551 and 113, PR 863). `tt-orchard updates` also reports the host stack: SFPI, the kernel driver, tt-flash, tt-smi, the firmware bundle and the reference venv's packages (issue 809, PR 810); it was
  called current while the host SFPI sat below the version the host tt-metal tree pins. The reference venv moved to `transformers==5.24.0` (PR 816; bf16 CPU references were identical on four models).
- **Hazards and fidelity limits from the Lottolabs and Inkling-2-Mini cards (PRs 824 to 826, 833, 854, 873).** the runtime table in `orchard/hazards.py` (`RUNTIME_HAZARD_TABLE`, printed by `python3 -m orchard.hazards` with its runtime option) lists runtime hazards that no config predicts (a trace replay that
  overwrites a late-allocated tensor, a rare decode hang, a host read during trace capture, a tensor cache keyed by name and shape), each marked as a card claim this repository has not reproduced
  (`docs/runtime-hazards.md`). The decode floor counts looped layers, KL and top-1 limits sit beside the perplexity bar, and two served probes cover concurrency and isolation.
- **A bare-metal coder is placed on its leased chips, and its prompt is laid out for the cache (issues 887 and 888, PRs 894 and 895).** The server gets `TT_LAB_DEVICES` from the lease and is checked after the start
  against the kernel's record of which chips it holds. Step prompts put what changes last, so a prefix cache can reuse the rest: on a recorded stage 2, 95.2 percent of prompt tokens were cached inside a prepare step.
  `orchard.rolefit` rebuilds whole prompts from the rows of a log and leaves out turns whose prompt is incomplete (`docs/run-logs/2026-12-01-prompt-prefix.md`).
- **Hardening.** The command runner refuses a recursive search of a tree that starts outside the run directory and the read-only places the run names: the checkout, the model caches, the tt-model install and tensor-cache roots, each input directory, and any directory in `ORCHARD_AGENT_READ_ROOTS` (section 5.7) (issue 864, PR 866); a shell command that changes a port file counts as a write for the watchdog (issue 867, PR 868);
  `rolefit` reads only regular log files and says what it did not check, for example that no failure turn was replayed (issues 855 to 859, PR 881); the tt-lang consistency check has a runtime-tree row (issue 95,
  PR 897). The hardening ratchet and the twelve-item checklist (`docs/pr-hardening-checklist.md`) apply to every pull request.
- **Test tiers and a diff selector (PR 872).** `python3 -m pytest $(python3 scripts/tests_for_diff.py)` runs the tests a change can reach plus the repository-wide guards; the full suite still runs once on
  the integration state before a merge (`docs/test-tiers.md`).
- **Qwen4 in transformers (2026-12-03).** transformers merged "Add qwen4" (huggingface/transformers PR 51678). The classes are in `main` (5.26.0.dev0) and in no release (the latest release is 5.25.1). The config
  comments mark the checkpoint as not public, so the facts so far are code defaults and no published `config.json` exists (issue 904). Pull request 905, open when this was written, teaches `drop-check` and the stack
  pins the `qwen4_moe` types; on `main` today `drop-check` knows `qwen4` and `qwen4_text` (as types a reference interpreter with transformers 5.19.0 lacks) and the pins know only `qwen4_exp`. The earlier statement that no dense reference exists upstream, and the 5.19.0 minimum for
  `qwen4_exp`, describe the state before 2026-12-03: `qwen4_exp` still needs 5.19.0 or later, and a reference run of native `qwen4` needs a transformers build from `main`.
- **Which coder.** The setup script and the config templates still default to `raahemnabeel/qwen3-coder-next`. Issue 889 records the operator's coder choice as Hy4-flash (2026-11-30); no config template
  names it. The role-fit run of 2026-12-01 used the Qwen3.8-27B bundle `moconnor/qwen3.8-27b-qb2-regen`, which was loaded at the time, at the operator's request: format 50 of 50, nine failure turns replayed five times
  each with no repeat. That run was not repeated after a review found some failure turns had been replayed without their prompt, so its failure figures stand for the turns of complete logs only (issue 889 proposes the comparison with Hy4-flash).
- **The community coder bundle and the printed tool calls (issues 889 to 891 and 901 to 903).** Printed tool calls from that bundle were first blamed on the model. The cause was in the engine: prefill wrote the key-value cache
  with a rounding fault (a truncating pack to bfp4) and the tokenizer path split a history into spans that broke byte-pair merges. Both were fixed upstream in the bundle, per the issues. Four checks that would have
  caught this are open issues and have no code yet: format-token probability (901), token boundaries of a served chat rendering (902), prefill against decode consistency at long context (903), and what a third-party bundle's
  prebuilt binary can show (891). The bundle changes upstream, so run `tt-model pull <package>` to update an installed bundle. `tt-orchard updates` tracks only the packages in `coder_packages` of `config/updates.toml`, or Coder-Next and its fallback when none is set, so the regen bundle (`moconnor/qwen3.8-27b-qb2-regen`) is not tracked by default: add it there and run `tt-orchard updates --refresh` before relying on the report.
- **Open and not built.** `vllm-tt-plugin` PR 360 (merged 2026-11-26, per issue 878) added a structured decisions API, `POST /v1/systemone`; supporting it for the models orchard has brought up is issue 878 and has not started. Hot experts on the chips (issue 739,
  PR 898) and measured-miss repair rounds (issue 865, PR 871) were open pull requests.

### Since 2026-11-10

What landed on `main` from 2026-11-10 to 2026-11-13 (pull requests 689 to 765; the project log entries of those days hold the details and numbers).

- **The port generator writes a Qwen4-shaped port with no stub left (issue 696, PRs 708 to 725; arm E, PR 689).** With `--thin-port` the generator writes the
  hyper-connection blocks, the gated delta net, the PLE block, the sparse attention with its indexer (also at the real Flash-Next widths) and the layer
  functions. The tiny Qwen4 MoE rehearsal with a fully generated port passes stages 0 to 6 and 8 on chips (PR 751). Before this the coder wrote the port
  and never passed (runs 18, 20 and 24).
- **Experts split over chips (issue 723, PRs 745, 747, 752 to 755).** When the routed experts do not fit one chip, the generated MoE block places expert
  c*per + j of every layer on chip c, runs the experts each chip holds and adds the partial outputs with an all-reduce. The expert weights can go up in bf16,
  bfp8 or bfp4 (`ORCHARD_MOE_EXPERT_DTYPE`), and the loader reads one tensor at a time, because the real checkpoint (360 GB) cannot sit in host memory. The
  rehearsal with bfp4 experts passes on 2 and 4 chips. Not done: the real Flash-Next size, and trained-weight fidelity.
- **`tt-orchard plan` (issue 739, PRs 742 and 749).** From the safetensors headers it says how many chips a checkpoint needs in each weight format and
  which format the dtype rule allows: bfp8 by default, bfp4 only with a measured fidelity score of at least 9.9 on at least 4,000 tokens (provisional).
- **Stage 2 reports more evidence, report-only (issues 731 and 740, PRs 732, 738, 741, 743, 748).** A fidelity score taken from the Compression-Bench paper
  (10 times exp(-KL), `scripts/fidelity_score.py`), the near-tie disagreements, whether prefill and prefill-then-decode agree at short and tile-boundary lengths,
  and a count of the device matmuls so that a port that runs on the host cannot pass as a device port. A rehearsal pass says it is a rehearsal in the ledger.
- **Board probes.** Probes 6 to 9 (rotary broadcast, top-k ties, masked attention), the QSA ops at Flash widths, probe 15 (experts over two chips with an
  all-reduce) and probe 16 (the 128-expert loop on one chip: 0.9 ms per layer at one token, 25 ms at 256). An expert-use measurement on OLMoE-1B-7B (the
  busiest 25 percent of experts take 61 percent of the picks).
- **Process.** The coder stays up when a run blocks as agent-stuck (PR 712). A helper draft is tested before the coder's repair step (PR 692). The
  seven telegraph four-process failures that were called flaky had one cause, a test that removed the repository from `sys.path` (PR 744). The supervisor
  test rig no longer reads the real device holders of the machine, which made one test fail whenever a real coder was running (PR 765, issue 761).
- **In review at the time of writing:** a faster expert loop in the generator (one gather and one scatter for all slots, fused silu, LoFi matmuls), a
  cached decode for the generated Qwen4 port (issue 759: the composed Qwen4 plans got a cached decode in PRs 762 and 780; standard decoders got one in issue 805, PR 806, which has not run on a board; every other generated port, and Aion's run 3, runs the whole sequence again for each token), probes 16 to 18 (trace
  replay, five loop variants, DRAM-sharded matmuls) and a CPU op count of the generated layers.
- **Counts.** The full parallel run on 2026-11-13 on the head of PR 765 passed 29,722 tests (see Tests below). As of 2026-11-13 the repository has 354
  merged pull requests and 106 open issues; the issue list was consolidated from 157 to about 104 on 2026-11-12.

### Since 2026-11-09

What landed on `main` on 2026-11-09 (pull requests 639 to 675; the project log entries dated 2026-11-09 hold the details). Each item says which
record holds its numbers.

- **Release-day tooling for a new Qwen release.** Seven pull requests by Eric Zietlow (`ezietlowTT`) were reviewed and merged: 655 (the Qwen4-shaped
  franken checkpoint writes `layer_types`, drops the extra `seed` key and carries an Apache-2.0 model card), 656 (`--weights-only-rehearsal`), 657
  (`drop-check`, `drop-watch` and a builder for the reference interpreter), 659 (bundle capabilities in stage 0 and the release's own config in
  stage 2), 660 (`--base <bundle>` keeps that bundle through the run), 661 (a DFlash2 drafter switches off for another architecture) and 674
  (`drop-check` uses stage 0's capability reader). The review of 659 found that a run with no bundle input accepted a capabilities record the stage 0
  agent could write; that is closed before the merge. No Qwen4 weights exist yet, so these checks have run on a Qwen4-shaped test checkpoint and on
  fakes. They have not run on a release. Sections 4.0 and 4.2 describe the commands.
- **A down outside helper no longer stops a run (PR 651, issue 650).** On 2026-11-09 the network behind the helper endpoint went away, and each call waited
  about 7 minutes for the connection to fail. The TCP connect now has its own 10 second timeout, two failures in a row stop the run from asking, one probe
  goes out every 300 seconds, and the run goes on without help. Blocking the run on a missing helper is an option (section 5.9g).
- **Thinking models in the stage 5 passkey check, and the sparse-attention facts (PR 652, issues 641 and 638).** The Qwen3.8-27B-QSA passkey check
  failed because a thinking model's reply was cut at the answer limit. The check now reads the chat template, asks with thinking off when the template has
  a switch, and otherwise reads the answer after the last `</think>`. Stage 2 records whether a sparse-attention budget was exercised
  (`indexer_exercised`, `indexer_basis`). Not done: an agreement prompt longer than the indexer's budget, run against a CPU reference that applies the indexer.
- **Sidecars and the hub-wide blob store (PRs 648 and 644).** Spark-X2.6-4B-Loop-mHC keeps its loop, hyper-connection and n-gram tensors in a file
  outside the shard index. A full-port class may now list sidecars, and snapshot links into the hub-wide blob store are accepted when the layout and the
  target are right (PR 622 had refused them).
- **The Qwen4-shaped franken checkpoint** (PR 639, merged). On 2026-11-09 the 20-layer bf16 checkpoint was generated again with PR 655's generator: 20
  `layer_types` entries, no `seed` key, an Apache-2.0 card, a reference decode with 14 distinct token ids, and the CPU proofs held (project log, 2026-11-09).
- **The TTNN cheat sheet lists pitfalls reported by another project (PR 658).** Five items from Kohaku-TT's issues list, each labelled as not
  reproduced on our pin. The list for failures seen in our own runs is unchanged.
- **Counts.** The full parallel run on 2026-11-09 on the head of PR 675 passed 28,129 tests (see Tests below). As of 2026-11-09 (22:29Z) the repository has 305
  merged pull requests, 159 open issues and 206 closed issues. Five issues were closed on 2026-11-09 after checking main and the run ledgers: 61 (the
  full-port stages have run on real models), 232, 326, 329 and 456. An earlier run on the head of PR 661 found one failing test, the hostile-readers registry
  (two new modules were not listed); PR 675 fixed it and issue 676 tracks registering real readers for them.

In progress, with no numbers claimed: the audition of the community `mando2222` Qwen3.8-27B DFlash2 bundle (four chips) as the coder, against
Qwen3-Coder-Next on two chips with two sampling settings (issue 510; the tiny Qwen4 rehearsal, coder alone, helper off). The results are not recorded in
the repository yet. A generator that writes the standard blocks of a stage 2 port, so the first version already makes `ttnn.linear` calls, is a plan
(issue 677); nothing of it is built.

### Since 2026-11-07

What landed on `main` on 2026-11-07 and 2026-11-08 (pull requests 575 to 633, each reviewed by Copilot before it merged; the project log
entry for 2026-11-08 has the list). Each item says which record holds its numbers.

- **The full-port path has run.** Run 23 of the tiny Qwen4 rehearsal and the Olmo-Hybrid-7B run went through stages 0 to 6 and 8 with the outside
  helper writing the stage 2 repair rounds (table rows 12 and 13). The coder alone (Qwen3-Coder-Next) has not written a passing port: runs 18, 20
  and 24 failed stage 2. What the helper's passing port did that the coder's ports did not is in the decoder idioms file the coder now reads
  (PR 575).
- **Stage 1 loads a model that ships its own code.** When transformers refuses without `trust_remote_code`, the reference gate removes environment
  variables whose names look like secrets, turns the Hub and transformers offline, moves HOME to an empty directory, writes the sha256 of every `.py`
  file to `evidence/remote-code-audit.json`, and loads again (PRs 597, 607, 608). This is not a sandbox. The code runs with the user's file
  permissions and can use the network. Spark-X2.6-4B-Loop-mHC showed the case: the load worked and then failed inside the model's own code under
  transformers 5.19.
- **Stage 0 and the load gate.** A model that shares no tensor name with its nearest model, and differs in the text config, is a full port (PR 595).
  The stage 2 load gate names the eight largest host-held weight tensors with their paths (PRs 582 and 598).
- **The coder's start has a watchdog.** A boot whose log stops growing, or that passes its deadline, is stopped with a long grace, the chips are reset
  through the lease, and the log tail goes to the ledger with credentials removed (PRs 580 and 599). The wide test runs again once after a fabric
  handshake timeout (PRs 542 and 619).
- **Tools for the coder.** `last-check`, `gate-check` (the board check's device-ops test on the port, run in seconds with no board; the supervisor runs the same analysis before it leases a board or parks the coder, so a port with no `ttnn.linear` or `ttnn.matmul` call is refused without a park), `layer-diff`, `facts`, `show`, `cheat` and `edit` stage tools, verified TTNN and TT-Lang cheat sheets and
  the effective-construction facts (PRs 506, 528, 529, 543, 564, 611, 627 and 601 for the sheet verifier).
- **Packaging a full-port model is manual.** Stage 7 builds a package only on the weights-only path. Three models were packaged by hand with
  `tt-orchard can` and published on 2026-11-08 (table rows 10, 12 and 14). `tt-model publish` rewrites the card on the Hub, so the card never
  matches a `SHA256SUMS` made from the staged bundle: upload `SHA256SUMS` last and check the catalog tag after every card upload
  ([docs/canning.md](docs/canning.md)).
- **Counts.** The full parallel run on 2026-11-08 passed 27,022 tests; the run of 2026-11-09 is in the section above.

The Qwen3.8-27B-QSA bring-up ended blocked at stage 5 (stage-failed after escalation, 2026-11-08 23:40Z). Stages 0 to 4 passed on four chips. Stage 5 serving matched the reference on all 80 corpus positions. The passkey check failed at both lengths (256 and 8,192 tokens) because a thinking model's reply was cut at the answer limit before a key appeared (issue 641). Separately, QSA was not shown working: the stage 2 port does not use the `_qsa_indexer` tensors and every agreement prompt is shorter than the 2,048-token budget, so the indexer was not exercised (issue 638).

In progress and not claimed as done: the Qwen4 frankenmodel generator and its CPU proofs are done (PR 639, merged 2026-11-09): the first K layers of real Qwen3.8-27B weights in the `qwen4_exp_text` skeleton with identity-initialised hyper-connections. With K=4 in float32 the logits equal the base exactly (maximum difference 0.0 on three prompts). With K=8 in bf16 the maximum difference is 0.119 and the top-1 token is equal. A seeded perturbation of the hyper-connections changes the logits by 5.23 and the top-1 token differs. An indexer budget of 2,048 equals the base, and a budget of 8 moves the logits by about 1. The checkpoint does not carry the visual tower, the MTP head, per-layer embeddings or the n-gram table, and the truncated weights give incoherent text, so the result shows equivalence only and says nothing about quality. Generator and CPU proofs done, chip run pending. <!-- UPDATE WHEN THE CHIP RUN ENDS -->

### Since 2026-10-27

Short list of what landed on `main`. Each item links to its run log, which holds the numbers, the settings and the limits.

- **New default coder.** `raahemnabeel/qwen3-coder-next` (fused decode step) replaced the earlier package on 2026-10-28. The kernel probe's
  speed check had a median of 79.3 tok/s over 28 samples, against 38.5 tok/s recorded for the earlier package, which was not measured
  in the same hour. `scripts/setup.sh --coder coder-next-v1` selects the earlier package.
  [Run log](docs/run-logs/2026-10-28-coder-fused-decode.md).
- **Telegraph ledger in SQLite.** The ledger moved from `telegraph.jsonl` to a table in `project.db`. A notice tells a person with an
  old ledger what to do, and `tt-orchard db migrate telegraph --dry-run-first` runs the dry run, asks once, then migrates
  (see "The ledger database" under section 5.9g).
- **ACE-Step 1.5 turbo package on the Hugging Face Hub.** A weights-free local server for the text-to-music model, at [`episod/ace-step-1.5-turbo-blackhole`](https://huggingface.co/episod/ace-step-1.5-turbo-blackhole) (a personal namespace). The transformer, the VAE decoder, the text and lyric encoders and the cross-attention projection run on one chip. A 30 s clip takes 0.93 s and a 480 s clip 12.3 s (medians of three runs after a warm-up; the first version took 3.0 s and 14.6 s). The per-step check passes on both prompts; end-to-end agreement with the CPU float32 run is lower than before and the card says why. Nobody has judged the music beyond length and level checks. `tt-orchard verify-package` passed 7 of 7 checks on the private and the public repository. [Run log](docs/run-logs/2026-10-30-acestep-package-fast.md).
- **Stable Audio 3 on the chip.** The autoencoder decoder runs on the chip for `small-music`, `small-sfx` and `medium`, and the medium
  diffusion transformer runs there too. A 10 s clip takes 0.82 s with `small-music` (CPU 3.9 to 8.0 s) and 3.8 s with `medium` (CPU 38.0 s, one
  sample). A resident runtime keeps the model loaded between clips, and `tt-orchard audio-package` stages a package behind a license gate.
  Nobody listened to the clips; agreement is measured against a CPU reference. [Run log](docs/run-logs/2026-10-29-overnight-stable-audio-decoder.md).
- **MiniCPM3-4B (multi-latent attention) on one chip.** Decode 33.7 tok/s in bfloat16 (54 percent of the DRAM floor) and 39.9 tok/s with an
  8-bit MLP, on the existing flash multi-latent attention op with no new kernel. 16 of 16 teacher-forced tokens match the CPU reference.
  [Run log](docs/run-logs/2026-10-29-overnight-minicpm3-4b.md).
- **Granite-4.0-H-1B (Mamba-2 hybrid) with kernels written by the local coder.** The model runs on one chip at the bf16 floor of agreement
  (22.6 tok/s with the Mamba-2 state update from stock ops). The coder's state-update kernel runs on the chip and in the model, but is slower
  (16.7 and 18.0 tok/s). Its readout kernels pass the simulator and none compiled on tt-lang 1.1.6, because the pinned simulator and that
  compiler disagree on `reduce_sum`. [Run log](docs/run-logs/2026-10-28-granite-mamba2-real-port.md).
- **A recipe package for Qwen3.5-35B-A3B on one p300 board.** `orchard/qwen35_package.py` stages a package that reproduces the measured setup (126.8 tok/s, 29.6 percent of the estimated floor): the Coder-Next bundle's image, a 41-line loader patch mounted at run time, a script that fetches the text weights at a pinned revision, and a card with the measured numbers and limits. Cold first boot 727 s. Staged locally and boot-checked; not uploaded. [Run log](docs/run-logs/2026-10-29-qwen35-package.md).
- **Qwen3.5-35B-A3B package on the Hugging Face Hub.** The recipe package (a launcher and a 35-line weights patch over the published Coder-Next image, no weights) is at [`episod/qwen3.5-35b-a3b-blackhole-p300`](https://huggingface.co/episod/qwen3.5-35b-a3b-blackhole-p300), a personal namespace. It booted cold on chips 2 and 3 in 471 s and answered a chat request; decode was 126.8 tok/s in the earlier package run. `tt-orchard verify-package` passed 7 of 7 checks on the private and the public repository. [Run log](docs/run-logs/2026-10-29-qwen35-package.md).
- **MiniCPM3-4B package on the Hugging Face Hub.** `tt-orchard text-package` staged a weights-free package from the text-route run, and it is published at [`episod/minicpm3-4b-blackhole`](https://huggingface.co/episod/minicpm3-4b-blackhole) (a personal namespace; it is not under the Tenstorrent organisation). The package booted on one chip and answered five requests; `tt-orchard verify-package` passed 7 of 7 checks on the private and on the public repository. The authors' link to the MiniCPM Model License returned 404 on 2026-10-30, so the card quotes their statement and leaves the weights' terms to them. [Run log](docs/run-logs/2026-10-29-minicpm3-route-and-package.md).
- **Fusion port candidates.** `tt-orchard fusion-candidates MODEL_CONFIG BUNDLE_DIR` reads a fused decode bundle's Python code (read only, never run), lists its fused ops (router, MoE decode, mixers, layer boundary, sampler) with the model dimensions each depends on, and marks each one as applies as is, applies with a changed constant, or needs new code (a gap, never attempted). For Qwen3.5-35B-A3B against the Qwen3-Coder-Next bundle on two dies: 4 as is, 2 with a changed constant, 1 needs new code. No chip was used; the hardware port was not run. [Run log](docs/run-logs/2026-10-29-fusion-port.md).
- **Fusion port candidates.** `tt-orchard fusion-candidates MODEL_CONFIG BUNDLE_DIR` reads a fused decode bundle's Python code (read only, never run), lists its fused ops (router, MoE decode, mixers, layer boundary, sampler) with the model dimensions each depends on, and marks each one as applies as is, applies with a changed constant, or needs new code (a gap, never attempted). For Qwen3.5-35B-A3B against the Qwen3-Coder-Next bundle on two dies: 4 as is, 2 with a changed constant, 1 needs new code. The hardware port was then run: the full 40-layer model served on two dies on the bundle's code with a 35-line loader patch, 126.8 tok/s median (29.6 percent of the estimated floor), and neither changed constant was worth keeping (both within 0.1 percent of baseline). [Run log](docs/run-logs/2026-10-29-fusion-port.md).
- **A tt-lang pair verified on the chip.** The pinned simulator and the compiler wheel `tt-lang-light 1.1.10.dev20261026` (from the Tenstorrent S3
  index) agree on the chip for 17 of 20 kernels, including every reduction kernel that failed on 1.1.6. One form does not compile: `-(-x // g)`
  after a thread's `grid_size`; `(x + g - 1) // g` does. The pair is pinned in `orchard/ttlang_pin.py` and section 5.9a shows how to make its venv.
  In the Granite model the coder's readout kernel is slower than composed ops (26.9 tok/s composed, 13.9 with the state kernel, 8.45 with both,
  same session, untraced decode). [Chip check](docs/run-logs/2026-10-29-ttlang-pair-chip-check.md),
  [readout in the model](docs/run-logs/2026-10-29-granite-readout-on-pair.md).
- **One pinned tt-lang, a capability ladder and staged construction.** `tt-orchard ttlang-consistency` checks that the simulator, the coder's
  reference files and the hardware build agree. The kernel probe's ladder on the new coder passed `row_sum` 6 of 9, `center` 1 of 6 and
  `rmsnorm` 0 of 3 before the operator stopped it. The staged-construction experiment was not run; the log records two capability checks of an outside helper.
  [Ladder](docs/run-logs/2026-10-28-kernel-probe-ladder.md),
  [staged construction](docs/run-logs/2026-10-28-staged-construction.md),
  [pin](docs/run-logs/2026-10-28-ttlang-pin-consistency.md).
- **Pure analysis modules.** `orchard/decode_floor.py` (share of the memory-bandwidth floor), `orchard/hazards.py` (model dimensions that trip known op
  limits), `orchard/first_divergence.py` (the first layer that leaves the noise) and `orchard/noise_floor.py` (bars from measured CPU floors and a known-bad control).
  None of them touches a device. [Floor and hazards](docs/run-logs/2026-10-28-decode-floor-break-even-hazards.md),
  [runtime hazards that the Lottolabs cards and the Inkling-2-Mini bundle report](docs/runtime-hazards.md),
  [divergence and noise floor](docs/run-logs/2026-10-28-first-divergence-and-noise-floor.md).

Limits that apply to all of it: single prompts for most agreement and speed checks, a shared host, and speed numbers that vary with its load.
Nothing from the three new-code models is published.

## Contents

0. [Recommended setup for a QuietBox 2](#recommended-setup-for-a-quietbox-2)
1. [Status](#1-status)
2. [What you need](#2-what-you-need)
3. [Install](#3-install)
4. [Run a bring-up](#4-run-a-bring-up)
5. [Operate a run](#5-operate-a-run)
6. [Lessons that will bite you](#6-lessons-that-will-bite-you)
7. [Where things are](#7-where-things-are)
8. [Safety and license notes](#8-safety-and-license-notes)
9. [License](#9-license)

## Recommended setup for a QuietBox 2

On a QuietBox 2 (two p300 boards, four chips), run the setup script first. It checks each prerequisite,
installs [tt-gozer](https://github.com/tsingletaryTT/tt-gozer) (the chip lease manager tt-orchard needs) when it is missing, and writes the machine config. It never resets a chip, never takes or
releases a lease and never publishes anything. It never overwrites a config file that already exists.

```bash
git clone https://github.com/tsingletaryTT/tt-orchard.git
cd tt-orchard
scripts/setup.sh --check      # report only; runs nothing
scripts/setup.sh              # asks before each step that changes the machine
scripts/setup.sh --yes        # does every step without asking
```

Options: `--coder {coder-next,coder-next-v1,27b}` (default `coder-next`), `--yes`, `--check`, `--start-ollama` (starts
`ollama serve` in the background when it is down), `--runs-root`, `--venv-dir` and `--gozer-dir`.

What it covers, in the order it prints the steps: Python 3.12 or newer; tt-gozer 0.3.2 or newer with `acquire --owner-pid` and `reset`
(cloned and installed from [tt-gozer](https://github.com/tsingletaryTT/tt-gozer) when absent; stale leases and busy
chips are reported as warnings and left alone); a read-only report of the firmware, kernel driver and SFPI versions (`hardware`); `tt-model`; docker; the `hf` CLI; ollama and its CPU-tier
model; 1 GB hugepages; a reference Python environment with CPU torch and `transformers==5.24.0` for stage 1; the coder's tt-model
package; the config files `config/tiers.toml` and `config/bringup.toml`, written from the
`config/*.qb2-*.toml` templates; and a link that puts `tt-orchard` on `PATH` (it warns and leaves a link that points at another checkout). On other hardware it prints a warning and writes no config.
On the development machine, `scripts/setup.sh --check` on 2026-12-03 reported python, hardware, tt-model 0.1.0, docker, hf, hugepages and the coder package as ok, gozer 0.5.0 as a warning (all four chips in use by other leases),
ollama as a warning (the server was down), and the reference venv and the config as not yet done.

**The coder bundle changes upstream.** The published coder packages are updated by their authors, and a bundle that was current when you installed it can be behind. `tt-model pull <package>`
downloads a bundle and installs it into its own venv (`tt-model pull --help`); `tt-orchard updates` (the section "Keeping tt-orchard's tools current" below) compares the installed revision with the newest commit on the Hub and prints the upgrade command as text.
After a pull, serve the package once by hand under a gozer lease and check that it answers, as in section 3.3, before a run depends on it. The printed-tool-call investigation of the community regen coder bundle (issues 889 to 891 and 901 to 903)
is an example of what changes inside a bundle: the fix was in the bundle's engine.

### Why Coder-Next is the default on a QuietBox 2

`raahemnabeel/qwen3-coder-next` on one board (the `p300` profile) is the suggested agent model. It is the
Qwen3-Coder-Next checkpoint with a fused decode step, and it has been the default since 2026-10-28. It leaves
the other board free for the bring-up's hardware tests, so most stages need no park and restore of the coder.
The earlier choice, Qwen3.8-27B on all four chips, holds both boards, so every hardware stage parks it.

Evidence, from [the fused-decode run](docs/run-logs/2026-10-28-coder-fused-decode.md): it passed the same
role-fit test as the earlier package (50 of 50 replayed agent turns well formed, none of the 35 replays of the
27B's failure turns repeated a failure). The kernel probe's decode-speed check measured a median of
79 tok/s (28 samples, 43 to 108) on it, against 38.5 to 38.6 tok/s recorded for the earlier package. The new numbers vary with how busy the host is, and
the run log gives the samples and the conditions. The earlier package ran the first full Clef bring-up to
`ready for operator review` (see the log in docs/project-log.md). The new bundle has not yet run a whole
bring-up.

Limits: the new bundle's numbers come from one session on a shared host, and the earlier package's numbers come
from recorded reports and were not taken in the same hour. The `p300` profile uses bfp4 routed experts, and whether that
affects tool-call reliability over many runs is not measured. Check it on your own machine with
`python3 -m orchard.rolefit` (section 5.3b) before relying on it.

The fallback is the earlier package, `raahemnabeel/qwen3-coder-next-blackhole`: run
`scripts/setup.sh --coder coder-next-v1`. Its config templates are `config/*.qb2-coder-next-v1.toml`. To use
the 27B instead, run `scripts/setup.sh --coder 27b`; its templates are `config/*.qb2-27b.toml`.

Setup never overwrites a config file that exists. A machine that already has `config/bringup.toml` keeps its
`[coder] target`, so after the default changed it still runs the package it had. To switch it, install the other
package (`tt-model pull <package>`; `scripts/setup.sh --coder <name>` does that and reports what it left alone) and
edit `target` under `[coder]` in `config/bringup.toml` to `raahemnabeel/qwen3-coder-next` (the default) or
`raahemnabeel/qwen3-coder-next-blackhole` (the fallback). `config/tiers.toml` needs no edit: both packages answer
to `Qwen/Qwen3-Coder-Next`. Stop the old coder first; the two packages use different container names.

## 1. Status

tt-orchard is early. It has brought up eight models through the harness's weights-only routes, all on one machine: a Tenstorrent QuietBox 2 with
two p300c boards (four Blackhole chips). Seven are Qwen3.8-27B-family models and one is a Qwen3-Coder-30B-A3B fine-tune. Four more, which need new
code, were brought up by hand with the harness's tools. Since 2026-11-03 the supervisor's full-port path has run: a rehearsal model with random
weights and Olmo-Hybrid-7B went through stages 0 to 6 and 8 with an outside helper writing the stage 2 repair rounds. The coder alone has not yet
written a passing port. With `--thin-port` the generator writes the whole port, and Aion-1.0-Instruct-2.3B (run 3 on `main`, 2026-11-22) passed
stages 0 to 6 and 8 that way; it was published on 2026-11-23 (see [Since 2026-11-13](#since-2026-11-13)). The table under [How the tool got here](#how-the-tool-got-here) lists the models in the order of what each one taught.
Nothing has been run on any other machine.

What is shown, and by what:

- **Weights-only, weights+sidecar and vocab-trim models reach `ready for operator review`.** Stages 0, 1, 2, 4 and 8 (and 7 when
  `--package-format v6` is given) passed on real chips for Hemmingway-1, openthai, Clef, RAG-Gate-27B, bytkim, AREX-2 and CJK-Trim. Stages 3, 5
  and 6 are skipped on that path by design.
- **A package a run produced can be pulled and booted from the Hub.** Six published packages were checked from a clean install
  (Hemmingway-1, openthai, RAG-Gate-27B, AREX-2, Clef and bytkim). The Clef and bytkim checks (2026-10-26, 2 chips, no token, empty caches) were ready after 2,540 s and 3,181 s and answered a short question correctly (issue 24).
- **A model that needs new code reaches `ready for operator review` with the helper.** Olmo-Hybrid-7B (a gated-delta-net hybrid with no existing port)
  passed stages 0 to 6 and 8: stage 2 top-1 agreement 1.0 over 32 tokens, an acceptance corpus matched at 80 of 80 positions through the served port, and a
  passkey answered at 256 and 8,192 tokens. It then served from a published thin bundle. These are single runs. A person started and restarted the
  run, the helper wrote the repairs, the served decode rate ran from 2.2 to 12.3 tok/s depending on host load, and the bundle accepts one request at a
  time. The four-chip boot check of the adapter as republished after review passed (9 checks, 12.34 tok/s warm; the record is in PR 642, which is open) ([run log](docs/run-logs/2026-11-08-olmo-hybrid-7b-can.md)).
- **The coder alone has not written a passing port.** Qwen3-Coder-Next failed stage 2 in runs 18, 20 and 24 of the tiny Qwen4 rehearsal. The
  helper-written ports passed the hardware test in runs 21 and 23 (run 21's stage 2 still failed on a word-count check that PR 569 now waives for rehearsals)
  and failed in run 22 at its call limit. The stage tools were already available in run 20, where the coder did not use `edit` or `layer-diff`, and the
  decoder idioms file (PR 575) merged before run 24's recorded failure. No controlled comparison of the coder alone with and without them has been run.
- **The fidelity evidence is still thin.** Each configuration is compared with the CPU reference on 32 tokens of one prompt, and since
  2026-10-23 on eight fixed prompts that are read for failure shapes. The prompt suite has run on real chips without a control, so its
  bars are choices and not measurements (issue 15). Full benchmarks exist for bytkim only (HumanEval, MBPP, GSM8K, IFEval and BFCL against its base, with the
  cut-off replies asked again at a larger token limit).
- **An unattended run still stops for causes outside the model.** The ones seen: disk space (issue 27), a 4-chip fabric timeout that
  a reset does not always clear (issue 26), a board that dropped off the bus (issue 25) and an agent that loops when the harness drafts nothing (issue 68).
- **The container path (a v5.1 package as the nearest model) has not yet shown a swapped model served.** The one real run used `raahemnabeel/qwen3-coder-30b-a3b`, whose generator downloads its own hard-coded repository, so the test measured the base model. The 4-chip container tests of the Qwen3.8-27B runs did not fetch anything (their isolated Hugging Face directory stayed empty), so those results stand. The harness now runs a test container with the Hub switched off and fails a test that fetched a model (issue 60 stays open).

The suite has about 32,000 tests in 758 files (`docs/test-tiers.md`: 31,910 tests in 753 files in the full run of 2026-11-23, 19 minutes with `pytest -n 6`). The most recent run recorded in a pull request is a selected run that covers part of the suite: on 2026-12-03 `python3 -m pytest $(python3 scripts/tests_for_diff.py)` on the branch of PR 905 passed 27,897 tests with 70 skipped (53 minutes, serial); the full suite had not run on that integration state. Earlier full runs: 2026-11-13 on the head of PR 765 passed 29,722 tests (91 skipped, 1 expected failure and 1 failure, a load-dependent test, issue 679, that passes alone); 2026-11-09 on the head of PR 675 passed 28,129; 2026-11-08 on the head of PR 633 passed 27,022. The skipped and expected-failure counts differ between those runs and the difference was not investigated.

### Stages

| # | Stage | On real hardware |
|---|---|---|
| 0 | Intake and delta triage against the nearest supported model | A template script (`delta_triage.py`) measures from safetensors headers and drafts `delta.json`; the agent reviews it. Ran on every model in the table above except Hemmingway-1 (whose run used the earlier open-ended skill, with the agent writing its own comparison scripts) and decided the class each time: `weights-only` (most), `weights+sidecar` (Clef), `vocab-trim` (CJK-Trim) and `restricted-head` (pplx-decider). The vocabulary check takes about 8 seconds on a 27B model. A classification bench ran it on 42 models without downloading weights and matched the majority of three blind model labelers on 39 of 40 |
| 1 | Environment and CPU reference | A template script (`reference_gate.py`) loads the model on CPU, runs four checks and drafts `reference.json`. The gate compares the agent's file with the script's own evidence, so a reference whose weights did not load fails. Passed on the runs since Hemmingway-1 (which used the earlier open-ended skill), in 4 to 11 minutes |
| 2 | Functional decoder on one chip; on the weights-only path, a weights swap on one board | Passed for every weights-only, sidecar and vocab-trim model: the chips agreed with the CPU reference on 29 to 32 of 32 tokens (and, on runs since 2026-10-23, the eight-prompt suite found nothing blocking). For a model whose nearest model has only a container package, it serves through the container on the package's own chip count (4 chips in the one real run) |
| 3 | Full model | Skipped by design on the weights-only path. On the full-port path the supervisor runs the whole model on four chips against the stage 1 reference: passed for run 23 of the tiny Qwen4 rehearsal (after one escalation), for Olmo-Hybrid-7B and for Aion-1.0-Instruct-2.3B (run 3). The pass shows that the port opens a four-chip mesh and returns the reference's answers. A generated port that replicates every weight on every chip, as Aion's does (two `ReplicateTensorToMesh` uploads, no sharding), gives the same record on 2 and 4 chips (stage 2 and stage 3 `port-check.json` held top-1 0.96875 and fidelity 9.804 in both), so for such a port the pass does not show that work is split or that more chips run faster (issue 793) |
| 4 | Multichip, then shrink to fewer chips; on the weights-only path, one test per chip configuration | On the full-port path, a required chip count that an earlier stage already tested is recorded as covered by that stage and no new test runs (`orchard/full_port_stage4.py`): for Aion run 3 both counts were covered by stages 2 and 3 and stage 4 passed in under a second, with no comparison between the counts. Passed on 2 and 4 chips (1 chip optional) for Clef, RAG-Gate-27B, bytkim, AREX-2 and CJK-Trim. The 4-chip test has hit fabric timeouts that a reset does not always clear; the order of the two boards' resets is one cause (issue 26). Did not pass for a container-only package with no 2-chip configuration (issue 68) |
| 5 | Serving integration | Skipped by design on the weights-only path, because stage 4's tests boot each configuration and compare the output with the CPU reference. On the full-port path with `--full-port` (issue 329) the supervisor boots the port that passed stage 2 or 3 behind its own chat server (`orchard/skills/full-port-templates/port_serve.py`, skill `full-port-serving`, no agent step), replays an acceptance corpus recorded from the stage 1 reference and the accepted port-check record, refuses the server when any position differs, then asks a passkey question at two or more lengths and a canary. `--full-port-rehearsal` waives its `coherent` field (the passkey was answered) and nothing else. Passed on four chips for run 23 of the tiny Qwen4 rehearsal and for Olmo-Hybrid-7B (acceptance corpus matched at every position, passkey answered at 256 and 8,192 tokens) |
| 6 | Qualitative check and benchmark | Skipped on the weights-only path. The full benchmark that exists (bytkim) was run by hand with `orchard.bench_session` and is described in `docs/run-logs`. On the full-port path the supervisor measures quality against the reference and a benchmark: passed for run 23 and for Olmo-Hybrid-7B (13.9 tok/s decode at batch size one in the harness, 10 percent of the estimated floor; one prompt, one length) |
| 7 | Package and container build | Supervisor code, opt-in with `--package-format v6`, or run on a finished run with `tt-orchard package`. Staged and boot-checked packages for Hemmingway-1, openthai, Clef, RAG-Gate-27B, bytkim, AREX-2 and CJK-Trim, with a gate that checks the card against the package's files (drafter state, borrowed generation config, grafted head, reported scores kept apart from measured ones). A v5.1 container package is refused at start. A full-port run skips this stage; Olmo-Hybrid-7B was packaged by hand with `tt-orchard can`, as were the two-chip Berkelium package and the MiniCPM3 bundle |
| 8 | Operator bundle | A template script (`build_bundle.py`) builds `RESULTS.md`, `RISKS.md`, `card.md`, the packages and the publish commands as text from the run's files, and the supervisor runs the stage's gate on the result (scrub, hazards, files). Every run in the table that reached the end passed it. Nothing is published by the harness |

The full-port path (a model that needs new model code) has run for two models since 2026-11-03 (table rows 12 and 13). When stage 0 chooses it, the
supervisor pauses before stage 2 for the operator unless the run was started with `--full-port` and the class is `full-port`. A class `unknown` still stops for a person.

**What the coder starts stage 2 of a full port from (issue 427).** Before the prepare step the supervisor writes
`stages/2/port_facts.json` from the checkpoint and copies a port skeleton to `stages/2/port/port_model.py`, and the prepare task
says to write a first version within 12 turns. The facts file holds the config's small fields, the layer schedule by type, every
tensor's dtype and shape from the safetensors headers (one file or shards, read through `residency.read_headers`, so links are
followed once, only regular files are read and headers are size-capped), and for each config field that holds layer ids the index
convention in the reference's configuration class (found with `find_spec`, without importing `transformers`; a `_text`, `_vision` or
`_audio` model type is also looked up under its family). It is kept under 10,500 characters so one `read_file` returns all of it, and
it says what it left out: `tensors_left_out` (groups cut to fit; the lines are cut in one pass over their encoded lengths, so a checkpoint
with a million groups costs one pass and not one encoding of the whole file per line), `config_left_out` and `text_config_left_out` (config
fields dropped for size or because they are not a short scalar or list, named; at most 100 names, and `*_left_out_more` counts the rest),
`config_keys_not_listed` and `text_config_keys_not_listed` (keys that are not a plain identifier of at most 80 characters: they come from
the model's own config and are counted and never copied), `conventions_left_out` (convention notes over the
cap of 12), `layer_schedule_note` (why a `layer_types` the config holds was not summarised) and `tensors_with_long_names` (tensors whose
names are over 200 characters; they are counted and never listed). A convention note names the reference class it comes from, and for a
config field the class of that section wins (the `*TextConfig` class for `text_config`, the top-level class for the top level); another class
that states a different numbering is named in the same text. A note longer than 300 characters keeps the sentence that states the
convention (`cut` says the description was shortened, `convention_cut` that the sentence itself was). A list of three or more 0s and 1s is
one flag per layer and goes to `layer_flag_fields`, so it stays out of `index_fields`, which holds at most 24 fields (`index_fields_left_out` counts the
rest). A `model_type` that is not a short identifier is not copied (`model_type_not_listed`). A numeric name component of more than six digits is no layer number
and stays in the name pattern as it is. If building the file fails for a reason nobody listed, the ledger says `port facts not written`
with the exception's class and no text, and the stage goes on. The skeleton's four functions raise `NotImplementedError`, so a port left as it is fails
the check at `load`. A port already in the stage directory is kept on a resume. When the checkpoint or its config cannot be read, no
facts file is written, the ledger says why (`port facts not written`) and the coder works from its skill as before. In three
rehearsal runs the first attempt read the stage 1 reference in pages and probed for a weight index a single-file checkpoint does not
have, wrote nothing for 20 turns and was stopped by the watchdog; see issue 427.

**Matching a model to its nearest one.** Stage 0 pairs the two models' tensors the way a person would. Names the
`model.language_model.` rule leaves over are paired by what they share (`language_model.layers.5...` and
`model.language_model.layers.5...`), and the pairs and prefix rewrites are recorded in `delta.json` under
`alignment`. `evidence/value-compare.json` samples the paired tensors' values (identical, near, changed or unrelated;
a fine-tune is near), and `evidence/head-compare.json` says whether a sidecar is the nearest model's `lm_head` cut down
to some rows. When the backbone lines up and every row of a sidecar matrix is a copy of an `lm_head` row (the first such
model was `perplexity-ai/pplx-decider-v1.2`: 255 answer-code rows), the class is `restricted-head`. The harness does not
serve those models: the run stops after stage 0 with the block code `restricted-head` and says what it found, because
how the rows are read (at marker tokens, under a different attention mask) is in the model's own code. The stage 1
gate now compares the stage agent's `reference.json` with the reference template's own evidence, and fails a reference
whose weights did not load. It also compares a stage's copy of `delta_triage.py` and `reference_gate.py` with the shipped file and fails the stage if
they differ: on the pplx-decider run the stage agent edited its copy of the reference script, and that, not the template, is why no weights loaded.
After a restricted-head stop an operator can ask for a measured report of whether the chips give the model's own readout the CPU's answers
([docs/restricted-head-parity.md](docs/restricted-head-parity.md); first result: 14 of 14 answers agree, largest probability difference 0.048,
against 0.47 for a runtime that applied a causal mask).

### Parts

| Part | Files | State |
|---|---|---|
| Run ledger | `orchard/ledger.py` | Built and tested. Used on the real run |
| Command runner (the shell guard for agents) | `orchard/runner.py` | Built and tested. Best effort; see [Safety](#8-safety-and-license-notes) |
| Tier config loader | `orchard/tiers.py` | Built and tested. Used on the real run |
| Lease adapters (gozer, single tenant) | `orchard/adapters/` | Built and tested. The gozer adapter was used on the real run. The single-tenant adapter is tested with fakes only and the command line does not offer it |
| Server control and canary | `orchard/server.py`, `orchard/canary.py` | Built and tested. Used on the real run |
| Park and restore | `orchard/handoff.py` | Built and tested. The park check ran on one real board with fake model servers, and real runs park and restore the coder for every 4-chip test (the first was Clef's) |
| Watchdog | `orchard/watchdog.py`, `orchard/transcripts.py` | Built and tested. Fired on a real agent during the run. The near-duplicate command check (command shapes, 4 turns) was added after the second-model run and has not fired on a real agent yet |
| Stage machine, agent loop, supervisor | `orchard/stages.py`, `orchard/agent.py`, `orchard/context.py`, `orchard/supervisor.py` | Built and tested. Ran stages 0 to 2 on the real run |
| Crash recovery | `orchard/supervisor.py`, `orchard/handoff.py` | Tested with fakes by killing the supervisor after every ledger event. On hardware: `kill -9`, restart, resume worked at least four times on the real run |
| Stage skills | `orchard/skills/` | The skills for stages 0, 1, 2, 4, 7 and 8 and the template scripts they copy have run on real runs. `serving-check` (stage 5) has never run, because stage 5 is skipped on the weights-only path. The full-port stage 5 uses `full-port-serving`, which has run on two models. Stage 8 and stage 7 are supervisor code that runs `operator-bundle-templates/build_bundle.py` and `package.py` |
| Packaging (stage 7) | `orchard/package.py`, `orchard/package_card.py`, `orchard/package_cmd.py`, `orchard/package_templates/` | Built and tested with fakes, then run once on hardware (Hemmingway-1; see stage 7 above). Wired into the stage table as opt-in supervisor code. `tt-orchard package` and `package-card` run the same steps on a finished run and record them in its ledger. `tt-orchard reported` (`orchard/reported_cmd.py`) accepts the author-reported scores that stage 0 drafts from the model card. A v5.1 container package is refused at start |
| Bundle and package scrub | `orchard/scrub.py` | Built and tested with fakes. The stage 8 gate calls it; it ran once on the real run |
| CPU sizing tool | `orchard/sizing.py` | Built and tested against a fake server. It has not been run against a real ollama. The CPU numbers in this README come from the run log |
| `tt-orchard` command | `orchard/cli.py`, `orchard/bringup_config.py`, `orchard/preflight.py`, `orchard/fetch.py`, `bin/tt-orchard` | Built and tested with fakes, then used for the Clef run on the development machine (the preflight, the download check, the unattended end states and the retry path all ran for real) |
| Outcome classes, blocked end state | `orchard/classes.py`, `orchard/blocked.py` | Built and tested with fakes. Both were used by the Clef run: the class `weights+sidecar` through stages 0, 2, 4 and 8, and the blocked end state twice, with a retry each time |
| Sidecar parity | `orchard/skills/sidecar-parity-templates/` | Built by a forked agent and run on one leased board with Clef (15 of 16 questions agree), then run inside the supervisor's stage 2 after a swap check in the same lease with the same numbers |
| Role-fit test | `orchard/rolefit.py` | Built and tested with fakes, then run against Qwen3-Coder-Next on one board (result in `docs/run-logs`) |
| Container package as the nearest model | `orchard/swap_draft.py`, `orchard/supervisor.py`, `orchard/nearest.py` | Built and tested with fakes. The one real run found the package served the base model it downloaded; the hub-fetch check (Hub off, fetch fails the test) came from that. Stage 4 for such a package is issue 68 |
| Stage 2 prepare in supervisor code | `orchard/swap_prepare.py`, `orchard/supervisor.py` (`_prepare_in_code`), `orchard/skills/weights-swap-check.md` | Built and tested with fakes. With a drafted `swap_config.json` the supervisor runs `prepare_swap.py` and writes `hw_test.json` and `handoff.json`; the agent is called only when the script exits nonzero (it gets the exit code and output) or no config was drafted. After the prepare phase, any `result.json`, `test-result.json`, `evidence/swap-check.json` or `evidence/hw-test-output.txt` is moved to `<name>.rejected-from-prepare`, so the finish step is the only writer of the result. Not run against hardware |
| Vocabulary trim and dtype tolerance | `orchard/skills/delta-triage-templates/`, `orchard/skills/weights-swap-templates/prepare_swap.py` | Ran on real chips: CJK-Trim (supervised unattended run) and `sabi-noema` (a hand swap) |
| Graft trial (a drafter for a model with no `mtp.*` tensors) | `orchard/graft_trial.py`, `orchard/skills/weights-swap-templates/` | Built and tested with fakes. The by-hand version of the same graft ran on AREX-2 and its package is public; the supervisor's trial has not run on hardware |
| Prompt suite and fidelity gates | `orchard/prompt_suite.py`, `orchard/skills/weights-swap-templates/prompt_suite.json` | Built and tested. Run on real chips for CJK-Trim, `sabi-noema` and the container run, with no control; no bar is measured (issue 15) |
| Benchmark tooling | `orchard/bench_session.py`, `orchard/bench_proxy.py`, `orchard/bench_control.py`, `orchard/bench_rerun.py`, `orchard/toolcall_bench.py`, `orchard/lm_eval_tasks/` | Ran for the bytkim and AREX-2 benchmarks (9.8 hours of chip time for bytkim). Run by hand, not by the supervisor |
| Package cards and gates | `orchard/package_card.py`, `orchard/card_use.py`, `orchard/package_cmd.py` | Used for the published cards. The gate checks the card against the files the package ships |
| Classification bench | `orchard/classify_bench.py`, `docs/classify-bench/` | Ran on 42 models without downloading weights; the tool agrees with the majority of three blind model labelers (opus, sonnet and fable; no person labeled) on 39 of 40 |
| Preflight checks | `orchard/preflight.py`, `orchard/bus.py`, `orchard/sfpi.py`, `orchard/skillsfresh.py`, `orchard/dlprogress.py` | Tests with fakes; the disk, base and cpu rows blocked real runs correctly; the sfpi row is fitted to three observations. The bus row has run only on a healthy box |
| Browser UI | `orchard/webui.py`, `orchard/web/` | Used against real runs in a browser; the browser tests run where `playwright` and Chrome exist |
| Kernel probe (can the local coder write a tt-lang kernel) | `orchard/kernelprobe.py`, `orchard/opinventory.py`, `orchard/ttlang_env.py` | Four ops were tried. `add` and `silu_mul` passed the simulator and then ran on a chip. `rmsnorm` and `linear_scan` never passed the simulator, so they were not run on a chip. Not part of a bring-up |
| Hardware-check driver | `orchard/hardware_check.py` | Ran on both boards of the development machine, 22 to 24 checks passed per run |
| Park-check driver | `orchard/park_check.py` | Ran once, on one board, with fake model servers. Exit 0, two resets of 41.7 s each (measured) |

### Tests

The suite has about 32,000 tests in 758 files (31,910 tests in 753 files in the full run of 2026-11-23, 19 minutes with `pytest -n 6`; `docs/test-tiers.md`).
A selected run on 2026-12-03 (`python3 -m pytest $(python3 scripts/tests_for_diff.py)`, the tests a diff can reach plus the repository-wide guards) passed 27,897 tests
with 70 skipped (on the branch of PR 905, which was open; the figure is from that PR's description). Earlier full runs: 29,722 passed on 2026-11-13 (the head of PR 765, with one load-dependent failure, issue 679, that passes alone), 28,129 on 2026-11-09 and
27,022 on 2026-11-08. The skipped and expected-failure counts differ between those runs and the difference was not investigated. The loop while developing is the selected run; the full suite
runs once on the integration state before a merge. It needs no hardware and
no network. Some skipped tests are opt-in, for example: one replays local agent transcripts (`ORCHARD_REPLAY=1`), one asks the real Hugging Face hub and GitHub
(`ORCHARD_LIVE_RESEARCH=1`), and the browser tests of the web page run only where the `playwright` package and Chrome are present (issue 31).

### Development notes

Code that reads a file or a record that something else wrote (a model's output, an earlier run, a download) uses `orchard/safeio.py`, which holds the
guards for the failures that reviews keep finding: a link swapped in after a check, a read with no size limit, NaN, repeated keys, deep nesting, a safetensors
header that does not add up, an atomic write that can be raced. [docs/safe-reading.md](docs/safe-reading.md) says when to use each function and what it does not cover,
and gives a checklist for reviewing a new reader. `tests/hostile_inputs.py` holds a corpus of hostile inputs and a registry of the readers tested
against it. `tests/hostile_fs.py` does the same for the layout of the tree (links, special files, a root swapped after it was pinned, a lock file that is a link,
a Hugging Face cache link that leaves the cache) and `tests/test_hostile_fs_readers.py` runs each registered reader against it. `hypothesis` drives the property tests in `tests/test_safeio.py`, with a fixed seed so that a failure reproduces.

## 2. What you need

Everything below was checked on the development machine only. Items marked
**not verified outside the development machine** have no evidence from any other host.

### Hardware

- Tenstorrent Blackhole boards. Development used a QuietBox 2 with two p300c boards, which is four
  chips. Other Blackhole systems are **not verified outside the development machine**.
- The chip counts the harness tests (1, 2 and 4) come from the packages that exist for the
  development machine. A machine with a different board count needs a different
  `--required-chips` value and packages for its own chip counts.

### Host software

| Software | What it is for |
|---|---|
| Linux | The only operating system used |
| Python 3.12 or newer, pytest and hypothesis | Runs tt-orchard and its tests. tt-orchard has no runtime pip dependencies; pytest and hypothesis are for the tests only (`pip install pytest hypothesis`). `tests/test_lm_eval_code_tasks.py` also needs PyYAML (`pip install pyyaml`) |
| [tt-gozer](https://github.com/tsingletaryTT/tt-gozer) with the `reset` command (version 0.3.2 or newer) | Chip leases. The supervisor holds every board under a gozer lease |
| `tt-model` ([tt-model-manager](https://github.com/tenstorrent/tt-model-manager)) | Serves the models the agents use and the models under test |
| `tt-smi`, the Tenstorrent kernel driver and firmware | Device access. The supervisor reads `tt-smi -s` once at the start of a run to record firmware versions |
| docker | Runs container packages |
| ollama | Serves the CPU tier |
| git | Getting the code |
| Hugging Face access | Downloading the new model's weights before the run. After the download the stages need no Hugging Face access; the harness does not isolate the network |

### Disk

All numbers are for a Qwen3.8-27B-sized model.

| Item | Size |
|---|---|
| The new model's weights | About 51 GB (measured, Hemmingway-1, 13 safetensors files) |
| One converted tensor cache, 2-chip bundle | 34 GB (measured) |
| One converted tensor cache, 4-chip container | 31 GB (measured) |
| One converted tensor cache, 1 chip | Not measured |
| Free space the supervisor requires before stages 2, 3, 5 and 6 | 40 GB each (choice) |
| Free space before stage 4 on the weights-only path | 110 GB (choice), plus 40 GB again before each configuration's test (choice) |
| Free space before stage 7 (packaging) | 80 GB (choice): an installed copy of the package, its venv and a fresh tensor cache |

The preflight adds up the model, the nearest model's snapshot when it must be fetched, and a 40 GB margin for the hub disk and another for
the tensor-cache disk (the two margins add when they share a disk). It blocks as `disk-full` when the disk is short; for a 30B-class model whose base
was also missing, the sum was 202 GB. The preflight does not include stage 4's own requirement of 110 GB free at entry, so a run can pass it and
still block at stage 4 (the container validation run did, with 23.7 GB free). The block message lists the largest hub models and tensor caches
on the short disk so you can see what to remove; the harness removes none of the hub models. `bringup --prune-caches` removes only the oldest
tensor caches that no unfinished run uses, and only enough to fit (issue 27 tracks deleting a configuration's cache after its test passes).

The coder container has its own cache. `tt-model serve` mounts the Hugging Face cache named by `$HF_HOME` in the environment it runs in
(`~/.cache/huggingface` when unset), and a coder whose base model is missing there downloads it during its boot, writing nothing to its log.
A scratch `HF_HOME` made a boot write 94 GB and fill a root disk on 2026-11-03 (issue 417). The `coder-cache` preflight row checks for the
model, and the live narration of a coder boot adds the cache's partial downloads and the fall in its disk's free space to its once-a-minute
line when either passes 2 GB. When the supervisor confirms that it stopped its own coder, it removes the stopped container, because a
container that docker killed without an exit event, or that died during a boot (`Exited (1)`), stays on disk, and `tt-model serve` counts it as holding
the chips and refuses to start (the `container` row looks for one). That includes a start whose `tt-model serve` failed after it made the container: the supervisor lists the containers under the coder's name
before each start, records the id of one that was not there before (`coder container created`), and removes only a container with a
recorded id, by that id. A start that failed before it created anything leaves an existing container alone, and so does a start refused
because another process owns the container.

Each chip configuration needs its own tensor cache. The supervisor checks free space only on the
filesystem that holds the run directory. On the development machine the root disk was 99% full, so
the run directory, the tensor caches and the model weights all lived on a second, larger disk. Put
them on a disk with room before you start.

### Memory

The CPU tier on the development machine is `qwen3-coder:30b` on ollama (a mixture-of-experts model,
about 3 billion active parameters, 4-bit). Measured with the chips idle: 14.1 tokens/s decode and
93 tokens/s prefill on a 1,605-token prompt. Its speed while a chip model is serving, and how
reliably it makes tool calls, are not measured. The host had 249 GB of RAM, and 133 GB was
available with that day's workload. The model needs about 18 GB at 4-bit (an estimate from its
size). A dense 27B model on the same CPU measured 0.70 tokens/s decode, which is too slow for agent
steps. These numbers are **not verified outside the development machine**.

## 3. Install

### 3.1 Get the code and run the tests

On a QuietBox 2, use `scripts/setup.sh` instead of sections 3.2 to 3.7 (see the recommended setup above).
To set up by hand:

```bash
git clone https://github.com/tsingletaryTT/tt-orchard.git tt-orchard
cd tt-orchard
python3 -m pip install pytest hypothesis pytest-xdist    # the test tools (`pyproject.toml` declares no extras)
python3 -m pytest -q
```

Expect every test to pass except the skipped ones (opt-in tests; see Tests above). The whole suite takes about 19 minutes with
`python3 -m pytest -q -n 6` (the `-n` option comes from `pytest-xdist`; the 2026-11-23 measurement in `docs/test-tiers.md`) and much longer in one process
(a selected run took 53 minutes serially on 2026-12-03). For a quick check of a change, run `python3 -m pytest $(python3 scripts/tests_for_diff.py)`. The tests use fake hardware,
fake model servers and fake gozer state. They touch no device and no network. If a test fails
here, stop and find out why before going further.

### 3.2 Install tt-gozer

[tt-gozer](https://github.com/tsingletaryTT/tt-gozer) is required. It is the only thing that decides which
agent may open which chip, and the supervisor holds every board under a gozer lease for the whole run.
`scripts/setup.sh` does this step. By hand:

```bash
git clone https://github.com/tsingletaryTT/tt-gozer.git
cd tt-gozer && ./install.sh
```

Then check that `gozer status` lists your boards and that `gozer reset --help` works. You need version
0.3.2 or newer. Read the tt-gozer README before you share the box with other agents.

### 3.3 Install tt-model and a bundle for the nearest supported model

Install `tt-model` by following the
[tt-model-manager README](https://github.com/tenstorrent/tt-model-manager). It is not on PyPI.

The harness does not write new model code on the weights-only path. It loads the new model's
weights into an existing tt-model package of a model with the same architecture (the "nearest
supported model"). So you need an installed bundle or container package for that architecture,
for each chip count you want to test. You also need one to serve the agents' own model (the
"coder").

Examples from the development machine. These are examples only; pick the packages that match your
model and your hardware:

- 2 chips: the bundle `episod/qwen3.8-27b-dflash2-p300`.
- 4 chips: the container package `changh95/qwen3.8-27b-p300x2` with profile `batch32`.

A container (v5.1) package can also be the nearest model for stage 2. Most catalog container packages report 4 chips (2 boards, as
their `p300x2` names say), and stage 2 then serves the new weights on 4 chips (the coder's board is parked for the test). The
preflight only warns that a container base is used when exactly one installed package serves the base on the stage's chip count and has a
default profile; it does not check that. The check happens when stage 2 drafts its config, after the coder has started, so a base with no
fitting package leaves the stage to the agent (see issue 67). Stage 4 does not yet handle a package that has no
smaller configuration (issue 68). A v6 bundle that fits is always preferred.

```bash
tt-model pull <PACKAGE_ID>
tt-model list
```

Serve each package once by hand under a gozer lease, and check that it answers sensibly, before a
run depends on it. See [lessons](#6-lessons-that-will-bite-you) for why.

### 3.4 Install ollama and pull the CPU-tier model

The CPU tier keeps a model answering while the chips are busy with a hardware test. Install ollama
from its own instructions, start it, and pull the model:

```bash
ollama pull qwen3-coder:30b
curl -s http://127.0.0.1:11434/v1/models
```

The second command must list `qwen3-coder:30b`. The supervisor never starts or stops ollama. The preflight has a `cpu` row that
blocks a run when ollama does not answer or does not list the tier's model (a machine that has been suspended often has ollama
down). If the models live outside `~/.ollama`, start it with `OLLAMA_MODELS=<DIR> ollama serve`.

### 3.4a Build the demo interpreter (stock-runtime runs)

A run that tt-transformers already supports (class `stock-runtime`) runs tt-transformers' own demo from the host tt-metal tree. The
shared TT venv cannot run it: numpy 2.5.3 against ttnn's `numpy<2`, a `cv2` that does not import and a `datasets` that does not import.
Build a dedicated interpreter once and name it in `bringup.toml`:

```bash
tt-orchard demo-env --dry-run      # say what it would do
tt-orchard demo-env                # build ~/orchard-venvs/tt-demo (about 5 to 10 GB, needs the network)
tt-orchard demo-env --check        # check it; imports no ttnn and opens no device
# then in config/bringup.toml:  demo_python = "<HOME>/orchard-venvs/tt-demo/bin/python"
```

Section 5.9f describes what it installs and checks. The host tree must be built and at a release tag (for example v0.80.0).

### 3.5 Download the new model's weights

`tt-orchard bringup <MODEL_ID>` downloads the weights itself (and the nearest model's, when that snapshot is missing), shows a
progress bar, and records the revision it fetched. The agents' environment carries no Hugging Face token or other credential. It is not network-isolated: the command runner refuses most network writes and allows read-only fetches. A gated model is a block, because
the harness never uses your token. `bringup` blocks a gated model even when its weights are already cached, so download it yourself and use the lower-level `run` command with `--input model=<SNAPSHOT_DIR>` (section 4.2).

To use the lower-level `run` command, or to fetch ahead of time, download by hand:

```bash
hf download <MODEL_ID> --cache-dir <HF_HOME_DIR>/hub
```

Note the snapshot directory it prints. You pass it to `run` as `--input model=...`.

### 3.6 Write the tier config

```bash
cp config/tiers.example.toml config/tiers.toml
```

`config/tiers.toml` is ignored by git. Edit it. It has three parts.

**`[tiers.<name>]`**, one table per model. Each needs:

| Key | Meaning |
|---|---|
| `role` | A short description, for people |
| `endpoint` | The model server's OpenAI-compatible URL, for example `http://127.0.0.1:8000/v1` |
| `model` | The model id the server lists at `/v1/models` |
| `placement` | `chips` or `cpu` |
| `context_tokens` | Optional. The context length, a positive integer |
| `max_tokens` | Optional. The cap on one reply of this tier's model, 256 to 131072. Default 16384. The largest reply that ended normally in 389 measured replies was 5,463 tokens, so a coder tier with thinking off can use 8192 |
| `temperature`, `frequency_penalty`, `repetition_penalty`, `top_p`, `top_k` | Optional values sent on every request of an agent step (ranges 0 to 2, -2 to 2, 0.5 to 2, 0 to 1, and a whole number 0 to 200). Not sent when unset: a tier that sets none of them sends greedy decoding, as before. The shipped Coder-Next examples set `temperature = 0.7` and `repetition_penalty = 1.05`, because one paired run wrote files with them and none under greedy decoding ([docs/coder-sampling.md](docs/coder-sampling.md)) |
| `unstick_max_tokens`, `unstick_temperature`, `unstick_frequency_penalty`, `unstick_repetition_penalty` | Optional. The request that follows a reply cut off at `max_tokens` is not greedy and is capped lower, because the same request would repeat the same loop (issue 458). Defaults: temperature 0.5, cap 8192, frequency penalty 0.2, no repetition penalty. A server that refuses these parameters gets the plain request instead, and the ledger says so |

**`[stages.<n>]`**, one table for each stage 0 to 8. Each names tiers by name:

| Key | Meaning |
|---|---|
| `run` | The tier that does the stage's work. Stage 7 must say `"none"` |
| `diagnose` | The tier that takes over when the stage escalates. Required for stages 2, 3 and 4 |
| `plan` | The tier that plans. Required for stage 4 and refused on every other stage |

**`[escalation]`** with one key, `default`: the tier that takes over when a stage without a
`diagnose` tier (0, 1, 5, 6 and 8) escalates.

The loader refuses, with a message, any of the following:

- a value that still contains `CHANGE-ME`;
- an endpoint whose host is not `127.0.0.1`, `localhost` or `::1`, or whose scheme is not http or
  https;
- an unknown key or table anywhere (it suggests the closest known key);
- a missing stage, a stage that names an undefined tier, or a stage 7 with a model;
- a config with no `cpu` tier (the CPU tier stands in while a chip model is stopped);
- a tier named `none`.

The development machine used three tiers. Its tier tables were:

```toml
[tiers.large]
role = "plan and diagnose"
endpoint = "http://127.0.0.1:8000/v1"
model = "Qwen/Qwen3.8-27B"
placement = "chips"
context_tokens = 262144

[tiers.small]
role = "routine steps while one board is free"
endpoint = "http://127.0.0.1:8001/v1"
model = "Qwen/Qwen3.8-27B"
placement = "chips"
context_tokens = 262144

[tiers.cpu]
role = "stand-in while the large model is parked, and short steps"
endpoint = "http://127.0.0.1:11434/v1"
model = "qwen3-coder:30b"
placement = "cpu"
```

Its `[stages]` and `[escalation]` tables were the same as in `config/tiers.example.toml`. When a
stage's tier is not serving and another chip tier with the same model id is, that tier serves the
step and the ledger records the substitution. On that machine only one chip server ran at a time
(the coder on port 8000), so it served every step.

### 3.7 Machine paths

You do not edit any skill for your machine. Where a skill needs a path on the machine, it holds a
placeholder, and the supervisor fills it in before the agent reads the skill:

| Placeholder | Value | Override |
|---|---|---|
| `{{ORCHARD_DIR}}` | The tt-orchard checkout the supervisor runs from | none |
| `{{HF_HOME}}` | `$HF_HOME`, else `<operator home>/.cache/huggingface` | `--hf-home` |
| `{{OPERATOR_HOME}}` | Your home directory from the passwd entry | `--operator-home` |
| `{{TT_MODEL_ROOT}}` | `<operator home>/.cache/tt-model/models`, where tt-model installs bundles | follows `--operator-home` |
| `{{CACHE_ROOT}}` | `<parent of the run directory>/cache`. Each chip configuration's tensor cache goes in `<CACHE_ROOT>/<model slug>/<N>chip-<package>/tt_cache` | `--cache-root` |

Put the run directory on a disk with room for the tensor caches (see [Disk](#disk)), or pass
`--cache-root`. The ledger's `run_start` entry records all five values. A resumed run uses the
recorded values, and a resume that passes a different `--cache-root`, `--hf-home` or
`--operator-home` is refused. A skill that holds an unknown placeholder blocks its stage with a
message that names the placeholder and the file. The free-space check looks only at the run directory's disk. A
`--cache-root` on another disk is not checked, so check its free space yourself.

`orchard/hardware_check.py` has no built-in machine paths. Pass `--gozer` (a gozer that has
`reset`), and, unless you give `--child-cmd`, `--env-script` and `--python`. The environment
variables `ORCHARD_GOZER`, `ORCHARD_ENV_SCRIPT` and `ORCHARD_CHILD_PYTHON` work in their place.

## 4. Run a bring-up

### 4.0 The `tt-orchard` command

`tt-orchard` is the front door. It reads `config/bringup.toml`, checks everything that can be checked
without a lease, downloads the model if it is not on disk, and starts the supervisor with the flags the
config implies. A run it starts is an ordinary supervisor run. Run the same command again to resume.

```bash
ln -s <ORCHARD_DIR>/bin/tt-orchard ~/.local/bin/tt-orchard     # a link, so it follows the checkout
cp config/bringup.example.toml config/bringup.toml            # then edit it; CHANGE-ME values are refused
tt-orchard bringup org/name --dry-run                         # the checks and the command; starts nothing
tt-orchard bringup org/name --classify [--json]               # stage 0's class, route, nearest model and reasons from snapshots already on disk, and the command; machine-state blocks (disk, port, chips, coder, lease, tiers) print as 'would block a real run' lines and do not stop it; starts nothing; not with --dry-run
tt-orchard bringup org/name                                   # check, fetch, run
tt-orchard bringup org/name --base <bundle or model id>       # base the run on this model
tt-orchard bringup org/name --base <model id> --nearest-why TEXT  # pin a nearest model that no installed bundle serves; stage 0 compares against it (issue 559)
tt-orchard bringup org/name --offline                         # skip the base-model research (the hub lookup and downloads still run)
tt-orchard bringup org/name --no-github                       # research without the GitHub issue and code searches
tt-orchard bringup org/name --refresh-research                # ignore answers cached by an earlier attempt
tt-orchard bringup org/name --accept-inferred-base            # use (and download) a base the research inferred
tt-orchard watch org/name                                     # follow a run from another terminal
tt-orchard ui                                                 # watch and control every run in a browser
tt-orchard status org/name                                    # also pause, resume, abort
tt-orchard --version
```

The name is `tt-orchard`, never `tt`: `tt` is the official Tenstorrent CLI.

#### What it prints while it runs

`bringup` prints a line for each thing that starts, ends or is tried, with the role that did it and the
time. A run that stops tells you what was attempted:

```
05:20:31  orchardist    stage 2 (graft): starting
05:20:31  grafter       Qwen/Qwen3-Coder-Next starts the prepare step (weights-swap-check)
05:21:02  grafter       reads stages/2/evidence/swap-check.json
05:21:02  grafter         got 5621 characters
05:33:12  orchardist    hardware test failed (exit 4)
05:37:42  orchardist    not asking the agent to retry: the hardware test exited with code 4
05:41:10  sheepdog      stage 2 handed to the next tier. watchdog repeated_tool_call: the same tool call ...
```

The roles are the orchard names from [the lexicon](orchard/lexicon.py): `orchardist` (the supervisor),
`grafter` (the coder), `head grower` (the large tier), `seasonal hand` (the CPU tier) and `sheepdog` (the
watchdog). After a quiet minute it says what it is waiting for, and during a hardware test it shows the last
line of the test's output. `--quiet` turns this off. A resumed run starts by showing its last six entries.

Before the run starts, `bringup` also says what it is doing while the preflight runs: asking the hub, the research
steps (the lineage, the published bundles, each model's weight headers with the number of shards, existing ports)
and the machine checks. The research is the slow part. It took 65 to 81 seconds for a 27B model, nearly all of it
reading weight headers one shard at a time, and nothing printed until it finished. `--quiet` turns these lines off too.

`tt-orchard watch org/name` prints the same lines from another terminal. It reads the ledger and the agent
logs and writes nothing. It starts from the last 15 entries (`--all` starts from the first), follows the run
until it ends, and `--once` prints the recent history and stops.

#### In a browser: `tt-orchard ui`

`tt-orchard ui` serves one page for the whole machine, in two styles (Operator, the default, and Playful, dressed as a farm game): the chips and who holds them,
every run under `runs_root` (runs that need you first), and for the run you pick an animated orchard, its stages,
the same live lines as `watch`, the ledger, its files (gate results, evidence, the operator bundle,
`BLOCKED.md`, the coder log) and what to do next. The new-run dialog runs the base-model research with the
preflight (read-only requests, no cache, no file; one answer per model, base and setting is kept for five
minutes, at most 32 of them) and lists the ranked
bundles, the existing work and anything that could not be read; its research setting maps to `--no-github` and
`--offline`. A run's Details tab shows the report that run wrote and how stage 0's measured class compared with
the estimate. The Machine view shows
[tt-toplike](https://github.com/tenstorrent/tt-toplike) itself on a TV: its own terminal UI, run on this
machine and drawn in the page, with a button for each of its views. Below the TV are the setup checks
(**Check machines**) and the tensor caches. The Models view holds the chip layout, the CPU stand-in, where hardware
tests run and who uses which model, and ends with **Save**.

The **Style** switch in the top bar sets the page style. It is a small labelled pair, apart from the view tabs, because it
changes how the whole page looks and no view. Beside it a chip says how many chips are free (and whether the coder is
up) and opens the Machine view, so the machine's state is on screen without scrolling the run list. **Operator** is the default; **Playful** is the farm look described above. **Operator**
is the same page, plain: system type, no orchard scene, the run list as a table (state, model, stage, age; arrow keys move the selection), and the run in two panes. On the left, a colour band that
states the run's state in its real name (the only large block of colour on the page, pulsing while the run
works), then what it is doing now and what to do next. On the right, the stages and the live feed, ledger, files
and details. Orchard names and icons give way to the real stage and state names (the first tab reads **Runs**). A small fixed set of emoji
stays as decoration beside the real words: one for each run state, stage mark, verdict tone and primary button (Pause, Resume,
Retry, Abort). They are hidden from screen readers, and Playful never shows them. A command or path selects with one click. Between "Next" and the rest sits a **Verdict**: one sentence for each finding with its yardstick, worst
news first. A swap or configuration result is set against the bar from the code and the other runs on the machine; a
boot time is ranked only against earlier runs of the same package on the same chip count. The reference line reads the
evidence the reference template wrote and says so when the agent's `reference.json` disagrees with it. A run with no
timing says "not measured" instead of leaving the gap. The browser remembers the choice; a link ending in `?mode=operator` or `?mode=playful` sets it; with neither, the page opens in Operator.

![Operator style, a finished run: the state band, what is happening now and what to do next, a verdict for each finding with its yardstick, and the stages on the right](docs/ui/operator-finished-run.png)

The same run in Playful style. The machine chip and the Style switch sit in the same places in both.

![Playful style, a finished run shown as a farm](docs/ui/playful-finished-run.png)

A blocked run lists what was tried and how to unblock, and ends with **Retry run**. The header has the same button.

![A blocked run: the Blocked panel with what was tried, how to unblock and Retry run](docs/ui/operator-blocked-run.png)

In Playful style the same panel sits under the farm, which is in frost while the run is blocked.

![Playful style, a blocked run: the frozen farm, then the Blocked panel ending in Retry run](docs/ui/playful-blocked-run.png)

In the New bring-up dialog **Run checks** is the main button until the checks pass. The base, the where-tests-run choice and
the research setting are under **Options**, and the line says what they are now.

![New bring-up: the model field, the closed Options line, Run checks as the main button](docs/ui/operator-new-bringup.png)

The Telegraph view (section 5.9g) shows what the outside helper has cost: spend against each cap, every call, and the totals by model
and by problem. Under the caps, a "Local (virtual)" block prices the tokens the local models used in the run folders at a hosted model's
list rate, and the top bar shows the two figures side by side ("Helper" is real money, "Local" is virtual and is never added to it).
This one reads the ledger of 40 real helper calls ($1.21 in all) and 19,720 local agent turns across 21 run and probe directories
(about $14.10 at the Haiku 5.5 list rate; six runs are marked "not fully read", so their figures are low). The meter is amber because one
problem has used 5 of the 6 calls the configuration allows it. The configuration is a placeholder with an example host and a dummy key
variable. The page only reads the ledger and the logs, so nothing was sent or spent for the picture.

![Operator style, the Telegraph view: spend and caps, recent calls, totals by model and by problem](docs/ui/operator-telegraph.png)

![Playful style, the Telegraph view](docs/ui/playful-telegraph.png)

The screenshots are of this repository's page on its development machine, with the host name and home directory blanked out.

```bash
tt-orchard ui                                  # http://127.0.0.1:8780/ on this machine
ssh -L 8780:localhost:8780 <the box>           # from your own computer, then open http://localhost:8780/
tt-orchard ui --lan                            # or open it to the local network (no login; see below)
```

By default it listens on a loopback address only, and `--host` must be `127.0.0.1`, `localhost` or `::1`.
`--lan` listens on every interface (or the `--host` you give) **with no login**: anyone who can reach the
port can pause, abort and start runs. Use it only on a network you trust, and open the port in the firewall
yourself (for ufw: `sudo ufw allow from <your LAN>/24 to any port 8780 proto tcp`). `--port` picks the port
(default 8780). `--toplike` names the tt-toplike binary (a path); by default `tt-toplike` or `tt-toplike-tui` on
`PATH` is used, and without one the Machine view says how to install it.

The page can pause, resume and abort a run (each behind a confirmation that says what happens; abort needs
a second click), retry a run that ended blocked or stopped (the Blocked panel ends its steps with a **Retry run** button, and the header has
one too), resume one that was aborted (**Resume run**, which starts the same detached `tt-orchard bringup` with `--resume-aborted`:
an abort is terminal unless that flag is given, and the ledger then records a resume after the abort and the run carries on), and start a new bring-up after showing the preflight as a checklist. In the New bring-up dialog the
button you can press is the main one (**Run checks**, then **Start bring-up** once the checks pass), and the base, the
where-tests-run choice and the research setting sit under one **Options** line. Start stays disabled while a check blocks, and when no installed bundle serves the
base it lists the candidates to choose from. A run it starts is the same detached `tt-orchard bringup`, so it
outlives the page, and Ctrl-C on `tt-orchard ui` never stops a run.

The Machine view's live display is view-only. Nothing typed in the browser reaches the machine: the terminal takes no
input and the server has no route for it. Each view button starts tt-toplike with that `--mode` (or
`--rotate`) from a fixed list; `hivemind`, its opt-in sniffer of other processes, is not on it.

The orchard is the machine and the run at a glance. The weather is the chips' health, read from the same kernel
files tt-toplike's sysfs backend reads (hwmon and tt-kmd's class attributes; no device is opened): clear when
every chip is well, a heatwave when one runs at 70 °C or more, overcast when a lease is stale or a chip is in use
outside a lease, and a storm when a chip's ARC heartbeat stops or it comes within 8 °C of its limit. The farmer
(the supervisor) works the running stage's plot as hard as the chips the run holds are working (power above
idle and the AI clock), rests on the bench by the shed when they are idle, and walks to the shed for tools when
chips change leases. The nine plots grow into fruit trees as stages pass; the run's state is on the ground
(frost when it is blocked, autumn when it was aborted, a basket when it is ripe). The caption says all of it in
words, and the scene is still under reduced motion. Each viewer
gets their own tt-toplike, at most four at once, stopped when the page goes away. It always runs with
tt-toplike's `sysfs` backend, which reads the kernel's sensor files and never opens a chip, so watching cannot
get in the way of a run's chip reset.

What it will not do: publish, upload, push, reset chips or release leases. It reads runs the way `status`
and `watch` do, without the ledger lock. Every change needs the page's per-process token and must come from
the page's own origin; on loopback it also refuses a request that names another host (DNS rebinding).
Files are shown from an allow-list (never the ledger, the agent transcripts or the control file), and they,
the ledger summaries and the live feed have tokens, the home path and the host name taken out. The code is
[`orchard/webui.py`](orchard/webui.py) and [`orchard/web/`](orchard/web/); the pixel font (Pixelify Sans,
OFL) and xterm.js (MIT) are vendored unmodified under `orchard/web/vendor/` with their licences.

When a run ends blocked, the command prints what was tried in the stage that stopped (the watchdog's
findings, the hardware test's last output, the agent's last actions) and what to do for that block code.
`BLOCKED.md` in the run directory holds the same two sections.

The preflight prints one row per check. A `BLOCK` stops the run before anything starts (exit 2) and names
its reason; a `warn` is information.

| Check | Blocks when | Reason it names |
|---|---|---|
| hub | the model is not found, is gated or private, or has no license | `model-unavailable`, `credentials-needed`, `license-needs-review` |
| disk | the download plus 40 GB (or `min_free_gb`) does not fit on the `hf_home` disk, or 40 GB does not fit on the `cache_root` disk | `disk-full` |
| credentials | credential files are visible to agent shells and `--refuse-credentials-visible` was given. By default they are accepted, shown as a warning, and recorded in the ledger | `credentials-needed` |
| tiers | the tier config is invalid, or not exactly one chips tier uses `coder.port` | `config-invalid` |
| port | something already listens on `coder.port` (a warning when resuming) | `coder-unusable` |
| coder-cache | the coder's base model (the `model` of the chips tier on `coder.port`) is not in the cache the coder container mounts, and either the disk cannot hold the download plus 10 GB (`disk-full`) or `--no-fetch` forbids it (`coder-unusable`). A missing model with room is a warning that says how large the download is and where it goes. `tt-model serve` mounts `$HF_HOME` from its own environment and ignores `--hf-home`, and the row says when the two differ. The size is the hub's, or 160 GB when the hub cannot be asked. The target and base downloads the run makes onto the same disk before the coder boots are taken from the free space first (a coder model that is the target or the base adds none of its own when the coder mounts the cache the run downloads into and the disk row budgets a download of it, which it does for a target that is not local and a base that needs one; a local target that the coder's stricter snapshot check rejects, a cached base, or another cache needs a download of its own). A snapshot counts as present only when its config, every shard of each sharded weight file (`.safetensors` or PyTorch `.bin`) and that format's weight index are there (a repository with both formats passes when either is complete); the row does not compare with the hub's file list. The default cache is under this process's home, because `tt-model serve` runs in it; `operator_home` has no effect on it. It looks for the model's id and does not know the revision the package pins. Left out for a text-runtime run and for a kept coder (issue 417) | `disk-full`, `coder-unusable` |
| container | a container already has the coder's name (`tt-model-<package>-<profile>`): `tt-model serve` refuses to start while it does. A stopped one is a leftover of an aborted run and the row names `docker rm <name>`; a running one blocks as well, and both are warnings on a resume. Left out for a bundle coder (issue 417) | `coder-unusable` |
| cpu | the CPU tier's server (ollama) does not answer, or does not list the tier's model. Stage 4's 4-chip test parks the coder behind it, so a run without it would stop hours in | `coder-unusable` |
| gozer | gozer gives no usable status. Stale leases and chips in use are warnings, and nothing is cleared | `hardware-unhealthy` |
| bus | a chip the configuration needs is not on the PCIe bus, is not awake (`power_state` other than D0, for example D3cold, the state both chips of one board fell into on 2026-10-22), has no readable serial (gozer refuses every lease while one cannot be read), has no driver or no `/dev/tenstorrent/N` node, finds `/dev/tenstorrent` itself missing or unlistable, or is listed by gozer but missing from the bus. The configuration needs the coder's chips plus a test board, or the whole box when the coder holds four chips (a lab run needs only the coder's chips here). Extra device nodes, a power state the kernel does not report, a gozer that lists fewer chips than the bus shows and a board listing fewer chips than another are warnings. The row reads files only (sysfs and `/dev/tenstorrent`): no lease, no device open, no reset. A board that has left the bus needs a power cycle or reboot. After the run starts, a failed test, coder boot or benchmark phase gets the same check on the chips it holds (section 5.5a) | `hardware-unhealthy` |
| boards | the tools that list the boards disagree with the configuration. `gozer topology` lists fewer chips than the configuration needs (two chips make a board), or `tt-smi -s` cannot see a chip gozer lists. The message says that a board is missing and names the board serial and the PCI addresses of its chips when a tool can still name them. A board that one tool lists and another does not, or a `gozer status` that lacks a topology board, is a warning. The row reads `gozer topology` and `gozer status`. It runs `tt-smi -s` only when `ORCHARD_TT_SMI` names the binary, because `tt-smi -s` opens every device on the box. It never resets or leases (`orchard/boards_seen.py`) | `hardware-unhealthy` |
| base | no installed tt-model bundle serves the model this one is based on (the card's `base_model`, or the model named with `--base`). It then runs `tt model search` for the model's family and lists what it finds. When research found code for the base in tt-metal or tt-transformers, the message names that code first and says whether it ships a vLLM generator and whether its README names a Blackhole board. Code is not a bundle, so a bundle still has to be built or installed. At a terminal it asks which bundle to base the run on and installs the pick with `tt-model pull`. In a script it stops and prints the `--base` commands. A base snapshot that is not on disk is downloaded. An installed package that cannot serve swapped weights does not count as serving the base: a container package that `orchard/data/weights_source.json` records as hard-coding its model repository, and a v6 bundle whose `run.sh` the stage 2 swap cannot rewrite (a dry run of prepare_swap.py's own edit). When every package that serves the base is refused, the row blocks with each reason and says the way out is a patched generator (a new package, or a bundle). A container package with no probe on record (`unprobed`) still passes and the warning says so; `docs/weights-source.md` says how to probe one. An audio model needs no bundle (see "Audio models in the preflight" below). `--base <model id> --nearest-why <reason>` pins a nearest model that no installed bundle serves: the row is then a warning that names the reason, the snapshot is downloaded, the run records the inputs `nearest_pin` and `nearest_pin_why`, and stage 0's gate refuses a `delta.json` whose `nearest_model` names another repository. A stage that serves through a bundle still needs one. When `--base` names a bundle, the run uses that bundle: the preflight keeps it, the run records its directory as the `bundle` input (stage 0 reads its `orchard-capabilities.json` there, `docs/bundle-capabilities.md`), and stages 2 and 4 choose by chip count only among its family, the v6 bundles that serve the same weights repository and ship the same capabilities file (or, like it, none). When no bundle is named and the installed bundles that serve the base belong to different families, or two of them serve the same chip count, the row blocks and lists the `--base <bundle>` commands. A card with no `base_model` is a warning. If an installed v6 bundle has the model's architecture, it becomes an inferred base. An inferred base blocks until the operator confirms it: the bundle picked at a terminal or in the new-run dialog, `--base <bundle>`, or `--accept-inferred-base` (then it is a warning and its snapshot is downloaded). See "How the base model is found" | `nearest-model-missing`, `inferred-base-unconfirmed` |
| sfpi | the box's SFPI compiler (`dpkg-query -W sfpi`) is older than the version the chosen bundle pins in its ttnn wheel (`ttnn/tt_metal/sfpi-version`). Kernel compiles then fail with `'vLut8si' is not a member of 'sfpi'` (7.67.0 against a pin of 7.73.0, 2026-10-13). tt-orchard does not install system packages; the row names the release to install. A version it cannot read is a warning | `hardware-unhealthy` |
| reference | `reference_python` is set and cannot import torch, transformers, tokenizers and safetensors. Not set is a warning: the stage 1 agent then looks for an interpreter itself | `config-invalid` |
| demo-env | a stock-runtime run (or any run with `demo_python` set) when `demo_python` fails `tt-orchard demo-env --check`: numpy 2 or newer, `cv2` or `datasets` that do not import, no `ttnn` or `ttml` distribution, a missing interpreter, or a venv directory the command refuses. The detail names each failed rule and the exact `tt-orchard demo-env --venv-dir ... --tt-metal-dir ...` command. A venv built for another tag of the host tree than the tree is at, a missing record, no `demo_python` at all, or a `demo_python` that is not `<venv>/bin/python` is a warning. Nothing is imported on a chip. A lab run has no row | `config-invalid` |
| skills | never. Each tenstorrent/skills clone that `skills_dirs` points into is compared with upstream main (read only: `git ls-remote`, nothing is pulled). A clone that is behind, differs, could not be compared, has uncommitted changes or is on a branch other than main is a warning that says how to update. No `skills_dirs` is a warning. A check of the same commit from the last 10 minutes is reused | none |

The model is downloaded with `hf download`, pinned to the revision the preflight saw. The harness never
uses your Hugging Face token: the download runs with every token variable removed, so a gated model is a
block and not a login. Files the model repo ships (for example a `.py` file) are downloaded and recorded.
The harness does not run them outside the agent sandbox. `--no-fetch` skips the download and requires the
snapshot to be in `hf_home` already.
`--revision SHA` pins the run to a 40-character commit: when the Hub's latest commit of the model is another one, `bringup` refuses before any download and names both commits. The drop watcher passes the commit its check read, so a commit pushed between the check and the start cannot change what the run decides on; if a run still starts on another commit (the ledger's `run_start` names the snapshot), the watcher stops with a needs-operator event.

While the weights download, a progress line shows the bytes that have arrived, a bar, the speed, an ETA (after the
first ten seconds) and the files complete. `hf download` prints no byte counts of its own, so the line measures the
cache: growth of the repo's `blobs` directory since the start. With Xet those files grow in bursts, so on a single
large file the bar can sit still and then jump; the elapsed time keeps counting, and "waiting for data" appears when
nothing has arrived for 15 seconds. On a terminal the line is redrawn in place. In a pipe or a log, and with
`--style plain`, it prints a line at each 10% and at least once a minute. `--quiet` turns it off. A download that is
resuming starts the bar a little low, because a partly downloaded file left by the earlier attempt is not counted.

`config/bringup.toml` holds the runs root (each model gets `<runs_root>/<org>--<name>`), the coder
(`target`, `port`, `chips`, and optionally `kind`, `profile`, `image_id`), and optional `tiers`,
`cache_root`, `hf_home`, `operator_home`, `gozer`, `required_chips`, `skills_dirs`, `package_format`,
`package_namespace`, `package_models_root`, `min_free_gb` and an `[env]` table. Unknown keys are refused
with a suggestion. The file is found from `--config`, then `$ORCHARD_BRINGUP_CONFIG`, then
`<checkout>/config/bringup.toml`, then `~/.config/tt-orchard/bringup.toml`. The tier config stays in
`tiers.toml`, because the tier loader refuses tables it does not know.

#### Audio models in the preflight

The preflight decides that a model is audio from evidence, before anything is downloaded (the rule is written in `orchard/audio_facts.py`).
Both of these must hold:

- The Hub's `pipeline_tag` is `text-to-audio` or `audio-to-audio`. When the Hub gives no pipeline tag, a tag with one of those names counts.
  A pipeline tag that says anything else (for example `text-to-speech`) decides alone, and the model is not audio for this rule.
- The top level of the file list shows `model_config.json`, no `config.json` and a `.safetensors` file. The Hub's list is checked, and so is
  the top level of the local snapshot when there is one. If the two disagree, the model is not audio.

A cached snapshot must also hold a `model_config.json` that stage 0's detector accepts (a bounded read: an object under 1 MiB with a string `model_type` and an object `model`) and the text encoder's `config.json`; otherwise it is not complete and the old path applies. Anything unclear keeps the old behaviour: an unknown tag, a failed Hub lookup, both config files present. The layout half of the rule is
also what stage 0's template uses (`detect_audio`), and a test pins the two copies to the same snapshots.

For an audio model the `base` row needs no installed bundle. Stage 0 compares the two repositories directly, and nothing serves an audio model on
a chip yet, so the row is a warning that names the base, says the run will stop after stage 0 as `audio-path-unbuilt`, and points to the run's
`BLOCKED.md`. The base is the card's `base_model` or `--base <model id>`; a base that research inferred still waits for `--accept-inferred-base`.
The base snapshot is still needed. It is used from the cache when it is complete there, downloaded when the Hub lets it be downloaded without a
token, and the `disk` row counts it. A gated or private base blocks with `credentials-needed` unless a complete copy is already on disk, which
is the rule the `hub` row applies to the model. `--base` with the name of a bundle is refused for an audio model before anything is installed.
The row's block codes are the existing ones: `credentials-needed`, `model-unavailable` (the base cannot be looked up and is not on disk) and
`inferred-base-unconfirmed`.

#### How the base model is found

Stage 0 compares the new model with a model that already runs on the chips, and later stages serve the new
weights through that model's bundle. `bringup` researches which model that should be before it downloads
anything large. It reads, with no Hugging Face token:

- the Hugging Face hub: the card's `base_model` and its relation (fine-tune, quantized, adapter, merge), the
  chain of bases above it, and other fine-tunes of the same base;
- each candidate's `config.json`, to compare the architecture (model type and the layer, width, head and
  vocabulary sizes);
- the safetensors headers of the new model and a candidate, by two byte-range requests per file (a
  header larger than 8 MiB is not read, and the estimate is then `unknown`; up to six shards are read at once), to estimate the class (`weights-only`, `full-port` or `unknown`) and the download size. A sidecar's
  tensors would need a download, so the estimate only says one is possible;
- the tt-model community catalog (`tt model search --catalog`, or `tt-model search --catalog` where there
  is no `tt` command), published bundles (their manifest says which model they serve, and a
  container bundle may ship its own port under `code/models/`), tt-metal's `models/` directories and
  models README, and GitHub issues and pull requests for the architecture name. GitHub code search needs
  `gh auth login`; without it that one search is skipped and the report says so.

The result is `<run dir>/research/base-candidates.md` and `.json`. Each row says where it came from and how
sure it is: `stated` (`--base` names it, or the card or the model's tags name it and its config does not
disagree; a card base whose decisive config values differ is `weak`, and a base of the base is judged by its
own config like any other candidate), `inferred` (same architecture family and the same
decisive config values) or `weak` (same family only; a sibling fine-tune of the base is judged by its own config in the same way). Only a stated or inferred candidate with an installed v6
bundle is chosen on its own, and an inferred one is used only after the operator confirms it (see the base row
of the preflight table). The model itself is never its own candidate. Stage 0 gets a shorter file, `base-candidates.stage0.json`, as the input
`base_candidates`. It lists each candidate's model id, confidence, group, estimated class and bundle names, and
none of the text fetched from the internet; the full report stays in `base-candidates.json` for you. Stage 0
measures the class and records in `delta.json` whether the estimate agreed. The estimate is recorded next to the
measurement and changes neither the class nor the path.

Research sends no token, so for a gated or private new model it cannot read the model's config or headers: the
report says so (`new_model_gated` in the JSON, a line in the Markdown and in the UI), and its short candidate
list is not evidence that there is no base. A source that cannot be reached is listed as unavailable in the report. After one connection failure to a host
(no route, a timeout), the remaining requests to that host fail at once. One research run makes at most 600
requests in at most 240 seconds (answers from the cache do not count; the count stays exact when several shards are read at once); after that the remaining requests fail
at once, are listed as unavailable, and an estimate that misses a header is `unknown`. `--offline` skips the research and makes
no request for it. The preflight's own hub lookup, `tt model search` and the download still run.
`--no-github` skips the GitHub issue and pull request search and the GitHub code search. The listings of tt-metal's
`models/` directories and its models README are still read. `--refresh-research` ignores answers cached by an
earlier attempt. `--dry-run` does the same lookups as a real run (unless `--offline`) and prints what it finds. It
keeps no cache and writes no report file. A real run writes its cache to `<run dir>/research/cache/` while the
preflight runs, so a run that the preflight then blocks can leave that directory behind. It writes no report and
starts nothing.

#### Release day: `tt-orchard drop-check`

`tt-orchard drop-check Qwen/Qwen4-27B` says which route a bring-up of a new Qwen release takes, from the release's
config alone. It reads `config.json`, `generation_config.json`, the tokenizer files, the chat template and the weight
index, and no weight file. It sends no Hugging Face token, and it refuses any organisation other than `Qwen` before it
makes a request (look-alike repositories under other names appeared on 2026-11-09).

| Verdict | Route | Meaning |
|---|---|---|
| `covered` | `qwen3.8-bundle` | The release has Qwen3.8-27B's architecture and widths; `bringup --base` the Qwen3.8 bundle serves it as a weights swap. |
| `covered` or `covered-with-notes` | `qwen4-package` | The Qwen4 package's capabilities file covers every value the config sets. Notes name what is served differently, for example a QSA indexer served with `max_model_len` 2048. |
| `not-covered` | `full-port` | Each reason is named: experts, an n-gram embedding, a missing or malformed key, a width that does not split over 2 and 4 chips, a value outside a capability rule, or no capabilities file yet. |
| `needs-operator` | | The release needs a reference interpreter whose transformers has its architecture class. |
| `refused` | | The repository id or revision is not acceptable; nothing was read. |
| `unreachable` | | The Hub did not answer (a connection error, a timeout, a cut-off answer or an HTTP status other than 401, 403 and 404). Nothing was decided; run the check again. |

The config side of the capabilities check is stage 0's own code (`orchard.bundle_capabilities.config_reasons`,
`docs/bundle-capabilities.md`), so `drop-check` and stage 0 judge a release's config the same way, including stage 0's rule
that every config key that differs from the package's own weights must be declared. Tensor rules need the weight headers and
are applied only at stage 0. The exit code is 0 for covered, 2 refused, 3 not covered, 4 needs the operator, 5 not found and 6 unreachable.
Flags: `--revision` (a 40-character commit; default the current one), `--bundle-dir` (the installed package's directory; by
default the package `--bundle` names under tt-model's models directory), `--hf-home` (the Hugging Face cache that holds the
package's own weights; default from `bringup.toml`), `--capabilities` and `--dev-config` (the capabilities file and the
package's weights config, when they are not to be found through `--bundle-dir`),
`--bundle` and `--qwen38-bundle` (the bundles the printed `bringup` command names), `--reference-python` (the
interpreter asked for a new architecture class; default `reference_python` from `bringup.toml`), `--from-dir` (read a
release laid out in a directory, `info.json` plus the files, for tests and rehearsals), `--json` and `--out`.

#### Release day without anyone at the keyboard: `tt-orchard drop-watch`

`drop-watch` starts the bring-up of a release when it appears. `tt-orchard drop-watch init --watch-dir DIR --target
Qwen/Qwen4-27B --run-dir RUN` writes `DIR/watch.toml` (options: `--capabilities` the Qwen4 package's capabilities file,
`--bringup-arg=VALUE` an extra bringup argument, repeatable (use the `=` form: a value that starts with two dashes, such as `--bringup-arg=--accept-credentials-visible`, is refused after a space), `--quiet-minutes` how long the last commit must be quiet, default
30, `--reference-python`, and `--bundle-dir` and `--hf-home` with the meaning they have for `drop-check`). A scheduler runs `tt-orchard drop-watch tick --watch-dir DIR --json` every 30 minutes.
Each tick does at most one step and records it in `DIR/state.json`:

| State | Meaning |
|---|---|
| `waiting` | The target repository does not exist yet, or is private or gated. |
| `seen` | It exists, but the upload is not finished: `config.json`, the weight index or a shard it lists is missing, or the last commit is younger than the quiet time. |
| `waiting-for-chips` | `drop-check` ran and fixed the route. gozer shows a chip held, so nothing starts. The watcher never stops a process that holds a chip. |
| `running` | Every chip was free, so `tt-orchard bringup <target> --run-dir RUN` was started, once. |
| `ready`, `blocked`, `failed` | The run ended. Nothing more happens. |
| `needs-operator` | The check needs a reference interpreter, or the state cannot be trusted (a corrupt state file, a state file that lacks what its state needs, such as a revision for `check` or a `tt-orchard bringup` command for `waiting-for-chips`, or a tick that died after "starting" and before it recorded the process). Nothing starts until you fix the cause and edit or remove `state.json`. |

When the Hub does not answer, the tick records one `hub-unreachable` event at the start of the outage, keeps its state and
tries again on the next tick; a check that the outage interrupted runs again from the start.

A covered release starts `bringup --base` the Qwen4 package (or the Qwen3.8 bundle); a release that is not covered starts
the full-port fallback. Each step is appended to `DIR/events.jsonl`; `tick --json` prints the events of that tick for the
notifier. `drop-watch show --watch-dir DIR` prints the state. `tick --hub-dir RELEASE` reads a release laid out in a
directory, for rehearsals. A lock file keeps two ticks apart. The watcher never publishes or pushes anything and never
sends a Hugging Face token.

#### Before a download: `tt-orchard plan`

`tt-orchard plan SNAPSHOT` reads the safetensors headers of a checkpoint directory (no weights are loaded) and prices it for the
chips you have. It lists the bytes of the whole checkpoint and of its routed experts in bf16, bfp8 and bfp4, and recommends the
largest format mix whose weights fit in a share of the DRAM. `--chips N` sets the chip count (default 4), `--chip-gib` (a number of GiB) the
DRAM per chip, `--weight-share` (a fraction) the share the weights may take, and `--json` prints the result as JSON. bfp8 is the default format below bf16. A row that uses bfp4 is recommended only with a score measured on the model's own port: pass it with
`--fidelity-bfp4` (the score, 0 to 10) and `--fidelity-tokens` (the scored tokens, at least 4000). The bar is 9.9, a provisional figure between the
two measured points (bfp8 9.991, bfp4 9.821 on one 7B port; docs/project-log.md, issue 731). A score below the bar removes the row. Without a score,
a bfp4 row is shown as `unscored` and recommended only when nothing else fits. Measure with `scripts/fidelity_score.py`, which prints the options to paste.
The ratio bar reads one number. A port can pass it with a large KL, so the same run's `--fidelity-kl` (KL against the reference), `--fidelity-top1`
(argmax agreement, 0 to 1) and `--fidelity-dppl-percent` (perplexity change on other text; without it the change is worked out from the score) can be
given, and `--fidelity-rule lfm3-card` also requires a KL of at most 0.03 and a perplexity change within 1 percent (the rule the Lottolabs LFM3-1.7B card
states for its own choice; the limits are one author's, so it is never the default). `--fidelity-kl-max` and `--fidelity-top1-min` set a limit of the caller's own. Without
`--fidelity-rule` the bar is the only rule, as before. `tier-plan` takes the same options.

#### Before a download, for a mixture-of-experts model: `tt-orchard tier-plan`

`tt-orchard tier-plan SOURCE` answers the question the plan command answers, but from the model's `config.json` alone, so it can run before the
checkpoint is on disk. SOURCE is a Hugging Face repository id (only `config.json` and `model.safetensors.index.json` are fetched, with no token and
no weight file), a `config.json`, or a directory that holds one. It prints, for 1, 2 and 4 chips (`--chips 1,2,4`) and each weight format mix, a
verdict: **fits on chips** (replicated, with the experts split over the chips, or tensor-parallel, a layout the plan assumes in which the attention heads, the expert width and the output head are divided over the dies and the head counts must divide by the die count), **fits with host experts** (the always-resident weights and as many
experts as fit stay on the chips, the rest are in host memory), or **does not fit**. A host-experts row says how many experts per layer stay on the
chips, the host memory needed with every expert pinned plus a margin (`--host-margin-gib`, default 10), and the share of expert picks that would land
on a resident expert. That share is an estimate from the busiest-expert shares measured on OLMoE-1B-7B (issue 739); pass figures for the model itself
with `--skew` (points written `FRACTION:SHARE`, comma separated, for example `0.10:0.41,0.25:0.61`) and say where they came from with `--skew-source`. With `--skew-file` the figures come from a measurement file instead: the JSON that
`scripts/expert_skew.py --json` or `scripts/expert_skew_stream.py` writes (the second runs the model one layer at a time, for a model too large for host
memory). The file is refused unless it was measured on a model with the same expert count and top-k, and the plan names the model and text that were measured.
A file with several texts needs `--skew-text`, which names one of them. A second table gives the layout of
the published hybrid bundles, whole layers on the chips and only the other layers' experts in host memory. `--host-free-gib` marks a row that needs more
host memory than is free, `--chip-gib`, `--reserve-gib` and `--kv-gib` change the chip memory, the per-chip reserve and the KV cache allowance, and
`--json` prints every number with its source (config-derived, assumed constant, estimate or the caller's flag). The command measures neither speed nor
quality, and the host path for experts is not written yet (issue 739, step 3). A dense model is refused with a pointer to `tt-orchard plan`, and a
model whose layers the parameter count does not know is reported as an unknown family. When the config names hyper-connections, a sparse-attention indexer,
a hashed n-gram embedding, a multi-token-prediction layer or a vision tower, the count leaves them out, the command says so, and the always-resident
figure is printed as a lower bound. For a model with multi-latent attention (DeepSeek-style, Hy4-flash), `--context` (tokens held across all users) and `--users` (how many share them)
replace the flat KV allowance with an estimate from the config: the latent rows of the full-attention layers plus a ring per user for each sliding-window
layer, the same on every die and not divided by the chip count. `--context` and `--kv-gib` together are refused; any other model keeps the flat allowance
and a note says so. A latent mixture of experts (`routed_expert_hidden_size` below the hidden size) is counted with its experts at the latent width.
The comparison with three published hybrid bundles is in `docs/run-logs/2026-11-23-tier-plan-vs-published-cards.md`, and the one with Hy4-flash is in `docs/run-logs/2026-11-25-tier-plan-vs-hy4-flash.md`.

#### Structured decisions: `tt-orchard systemone-check`

`tt-orchard systemone-check URL [--model NAME] [--cases FILE] [--reference FILE] [--repeats N] [--expect-501] [--tokenizer DIR] [--json]` sends decision
requests to `POST /v1/systemone` on a server that is already running on this machine (vLLM 0.33.0 with the plugin of vllm-tt-plugin PR 360). It checks the
answer against the contract in `orchard/systemone_contract.py` (probabilities sum to 1, one per label, `label_mass` in (0, 1], `choice` is the largest
probability), that repeats at temperature 0 agree, that the answer depends on the state, and, with a reference file, that label probabilities and label mass are
close to a CPU run. HTTP 501 (architecture outside vLLM's table) and the plugin's refusal under speculative decoding each fail under their own name; `--expect-501`
records a 501 as the expected result. It opens no device and needs no lease. `tt-orchard plan SNAPSHOT_DIR` now also says whether the checkpoint's architecture
is in vLLM's table. The limits can be changed: `--min-mass` (smallest accepted label mass, default 0.5), `--repeat-tol` (how far repeated answers may differ, default 1e-6), and, with `--reference`, `--max-prob-diff` and `--max-mass-diff` (largest accepted differences from the CPU run, both default 0.30 and provisional). Nothing has run on a board yet; the draft handoff is `docs/run-logs/2026-12-03-systemone-chip-run-handoff-DRAFT.md` (issue 878).

#### Speech models: `tt-orchard speech-check`

A speech model takes speech in and gives text, or takes text and gives speech. Without `--speech-clips` (next section) a preflight for one ends with a
block (`speech-model`) that names the model's task, the published bundle that serves it (known for the two Voxtral bundles on 2026-11-23) and the
command below. `tt-orchard speech-check URL --task speech-to-text --clip FILE --expect TEXT` transcribes each clip on a running server and passes it
when the word error rate against the expected text is at most `--max-wer` (default 0.10); `--language` sends a language code with each clip (none is sent by default). `--task text-to-speech` requests speech and checks that
the answer is a WAV at the expected sample rate (24000), 16-bit, mono, audible, and between 0.02 and 0.4 seconds long for each character of the
text; `--text` sets the sentence (default: a pangram, which is what the Voxtral card uses), `--voice` (repeatable) tries voices, `--sample-rate` sets the expected rate, `--stream` checks the raw PCM stream, and `--asr-url` sends the speech to a speech-to-text server on this
machine and compares the words (default limit 0.15). Both tasks also check `/health`, `/v1/models` and that a malformed request gets a 4xx answer.
`--repeat` (N, 2 to 200) sends the first clip, or the first voice's request, N more times and records each request's seconds and start offset, the median and any stall (over twice the median and 2 s more); a stall is recorded and does not fail, and `--max-seconds` fails the series when a request takes longer than the given seconds.
The server must be on this machine, the port is required (nothing is assumed), and ports 8000 and 8100 to 8103 are refused. The command opens no
device and takes no lease; start the bundle with `tt-model serve` under a gozer lease first. `--json` prints every check with its measured values and
the rule it applied. The note on the two bundles is `docs/run-logs/2026-11-23-voxtral-speech-models.md`; on 2026-11-24 it ran against the published
Voxtral Mini 3B and Voxtral 4B TTS bundles on two boards (`docs/run-logs/2026-11-24-voxtral-chip-run.md`: the Mini transcribed the card's two clips and a 3.4-minute clip
with word error 0.00 in 0.76, 0.82 and 20.4 s; the TTS bundle answered in 1.65 to 1.75 s with first audio after 0.5 to 0.6 s). Only the Mini's English route was checked;
the other seven languages and audio through the chat route were not run. Behaviour under simultaneous requests is in `docs/run-logs/2026-11-25-voxtral-load-run.md`.

#### The speech route: `tt-orchard bringup MODEL --speech-clips DIR`

For a speech model that a published bundle serves (`mistralai/Voxtral-Mini-3B-2507`, `mistralai/Voxtral-4B-TTS-2603`), `--speech-clips DIR` turns the block into a
run. `DIR` holds at most 8 audio clips (`.wav`, `.flac`, `.mp3`, `.ogg`), each with a `NAME.txt` that holds what it says (optional for speech to text, required for
text to speech). `--speech-prompts` FILE gives a text-to-speech run its prompts, one per line (default: three short sentences), and `--speech-language` CODE
sets the language the speech-to-text reference is asked for (default `en`). The run does not boot the coder. Stage 0 reads the bundle table, stage 1 records a CPU
reference in the reference interpreter (the upstream model's transcripts of your clips, or for text to speech a check that a Whisper scorer hears your clips),
stage 2 serves the bundle with `tt-model serve` on one board under a lease, runs the `speech-check` checks, saves every answer and stops the bundle, and stage 8
builds the operator bundle. Stages 3 to 7 are skipped. The gate recomputes every number from the saved clips, audio and transcripts. The run never copies or
republishes the model's weights, and its results and RISKS.md carry the bundle's licence as the card states it. The design is
`docs/superpowers/specs/2026-11-23-speech-route-design.md`. The `speech-check` command has run on chips (above); no log records the supervisor's speech route
running on a chip, so treat the route as tested with fakes only.

### 4.1 Before you start

- `gozer status` shows every chip `FREE` and no other lease.
- ollama is serving the CPU tier (see 3.4).
- Nothing listens on the coder's port: `ss -ltn "( sport = :8000 )"` prints only its header.
- The run directory's disk has the free space listed in [Disk](#disk).
- Decide what to do about credential files (see [5.6](#56-the-credentials-preflight)).

### 4.2 The `run` command and its flags

```text
python3 -m orchard.supervisor run --model MODEL --run-dir RUN_DIR --tiers TIERS
    --coder-target CODER_TARGET [--coder-kind {container,bundle}] [--coder-profile CODER_PROFILE]
    --coder-port CODER_PORT --coder-chips CODER_CHIPS [--coder-image-id CODER_IMAGE_ID] [--coder-keep-up] [--coder-keep-on-stall]
    [--coder-stall-minutes MIN] [--coder-deadline-minutes MIN] [--coder-busy-retry-s SECONDS]
    [--skills-dir SKILLS_DIR] [--input NAME=PATH] [--env NAME=VALUE]
    [--required-chips N,N] [--four-chip-package ORG/NAME] [--cache-root DIR] [--hf-home DIR] [--operator-home DIR]
    [--package-format {v6,v5.1}] [--package-namespace NS] [--package-models-root DIR]
    [--gozer GOZER] [--accept-credentials-visible]
```

| Flag | Required | Meaning |
|---|---|---|
| `--model` | yes | The Hugging Face id of the model to bring up |
| `--run-dir` | yes | The run directory. A new directory starts a run. An existing one resumes that run |
| `--tiers` | yes | The tier config, normally `config/tiers.toml` |
| `--coder-target` | yes | The tt-model package or bundle that serves the agents' model on the chips |
| `--coder-kind` | no | `container` (default) for a v5.1 container package, or `bundle` for a v5 or v6 bundle |
| `--coder-profile` | no | The package's serve profile. Default `default` |
| `--coder-port` | yes | The port the coder serves on. Exactly one `chips` tier in the config must use this port, and the coder must list that tier's `model` at `/v1/models` |
| `--coder-chips` | yes | How many chips the coder uses. gozer leases whole boards of two chips |
| `--coder-image-id` | no | The container image id `tt-model list` prints. It helps the supervisor recognise the coder's container in `docker ps` when it confirms a stop |
| `--coder-keep-up` | no | Lab mode only: leave the coder serving at the end of the run and use a coder an earlier run left up (`[coder] keep_up`, section 5.9) |
| `--classify` | no | Run only stage 0's measurement of `--input model=` against `--input base=` and print the class, the route, the reasons and the command, then exit. No run directory, coder, lease or container is touched (`orchard/dry_classify.py`). `tt-orchard bringup --classify` does the same from the snapshots already on disk and also lists the machine-state preflight blocks as `would block a real run` lines. |
| `--json` | no | With `--classify`: print the classification (and, from `bringup`, the `would_block` list) as one JSON object. |
| `--coder-keep-on-stall` | no | Any mode: when the run ends blocked as `agent-stuck`, leave the coder serving, and when the run is started again (the automatic retry) check it with the canary and reuse it. The coder is stopped and booted again only when the check fails. Any other block code stops the coder. A coder left up and never retried stays up until `tt-orchard coder stop`. |
| `--coder-stall-minutes` | no | Abandon the coder boot when its container log has not grown for this many minutes and `/health` still does not answer. Default 10. 0 turns the check off. Config: `[coder] boot_stall_minutes` |
| `--coder-deadline-minutes` | no | Abandon the coder boot when `/health` has not answered after this many minutes in all. Default 45. Config: `[coder] boot_deadline_minutes` |
| `--coder-busy-retry-s` | no | When `tt-model serve` refuses with "chips already in use by another container" and no container of the coder's name exists and no holder of the device is a container, wait this many seconds and start once more. Default 60. 0 turns the retry off. Config: `[coder] busy_retry_s` |
| `--skills-dir` | no, repeatable | More skill directories, searched after `orchard/skills`. Stages on the full-port path use skills from the `tt-model-bringup` plugin (for example `functional-decoder`, `full-model`, `mesh-shrink`), so pass that plugin's `skills` directory. A stage whose skill cannot be found blocks |
| `--input` | no, repeatable | `NAME=PATH` facts every agent prompt lists, for example `model=<MODEL_SNAPSHOT_DIR>`. Anything you pass here, every agent sees |
| `--env` | no, repeatable | `NAME=VALUE` variables for agent shells, for example `HF_HOME` and `HF_HUB_OFFLINE=1`. Names that look like credentials are refused |
| `--required-chips` | no | The chip counts stage 4 must pass, such as `2,4`. Other counts are optional. Without it, every configuration stage 4 lists must pass. The ledger records it, and a resume with a different value is refused: move the run's directory aside and start a new run |
| `--four-chip-package` | no | The container package stage 4 drafts its 4-chip configuration with, when several installed ones serve the nearest model (bringup.toml `four_chip_package`). Without it, the only such package is used, and with several the agent chooses |
| `--cache-root` | no | Where the per-model tensor caches go (`{{CACHE_ROOT}}` in the skills). Default `<parent of --run-dir>/cache`. The ledger records it, and a resume with a different value is refused |
| `--hf-home` | no | Your Hugging Face cache (`{{HF_HOME}}`). Default `$HF_HOME`, else `<operator home>/.cache/huggingface`. Recorded and kept like `--cache-root`. The coder container does not use it: `tt-model serve` mounts `$HF_HOME` from the environment, and the `coder-cache` preflight row says when the two differ |
| `--operator-home` | no | Your home directory (`{{OPERATOR_HOME}}`), where tt-model keeps its packages. Default your home from the passwd entry. Recorded and kept like `--cache-root` |
| `--package-format` | no | `v6` makes stage 7 build a v6 thin package on the weights-only path (see [5.3](#53-what-each-stage-does)). `v5.1` is refused at start, because it needs a container image build. Without this flag stage 7 is skipped. The ledger records it, and a resume with different options is refused. A run that started without it can be given it on a resume, as long as stage 7 has not started |
| `--package-namespace` | with `--package-format` | Your Hugging Face namespace. Stage 7 writes it into the package card and the publish commands. The run never publishes |
| `--package-models-root` | no | Where tt-model installs bundles. Stage 7 looks here for other chip counts of the nearest model. Default `{{TT_MODEL_ROOT}}`, which is `<operator home>/.cache/tt-model/models` |
| `--unattended` | no | Never wait for an operator. When the run would pause, it names the reason (`needs-new-model-code`, `full-port-stages-unbuilt`, `scoring-route`, `retry-budget-spent`, `stage-failed`, `agent-stuck`, `replies-capped`, `disk-full`, `hardware-unhealthy`, `coder-unusable`, `package-missing`, `blocked` or `unclassified`), writes `BLOCKED.md` and `blocked.json` in the run directory, releases the hardware and exits 5. Running the same command again retries from the ledger. A pause the operator asked for with `control pause` still waits. `tt-orchard bringup` always passes it |
| `--full-port` | no | Let a model that stage 0 classed `full-port` go on into the full-port stages 2 and 3 (see the class table). The ledger records it, and a resume keeps it. It can be added on a resume only before stage 2 has started, so a run that ended blocked with `needs-new-model-code` can be continued. It changes nothing for another class, and `unknown` and `restricted-head` still stop. `tt-orchard bringup` takes the same flag |
| `--full-port-rehearsal` | no | For a rehearsal model with random weights (`scripts/tiny_qwen4`): stage 2 of a full port waives its `coherent` field and no other check, and the ledger records a decision that says so. Needs `--full-port`, is given when the run starts, and is kept on a resume. A resume cannot add it. `tt-orchard bringup` takes the same flag. The checkpoint comes from `scripts/tiny_qwen4/make_checkpoint.py` (run it with the reference interpreter into a new directory outside the checkout). Its default is the 64-wide model. `--width 27b` keeps four layers and random weights at 27B-class widths (hidden size 5120, vocabulary 248320; 8.2 GB for the dense variant, 37 GB for `mixed` and 47 GB for `moe`) so sharding, tiling and speed on 2 and 4 chips can be seen at a real size. `--set KEY=VALUE` changes one width after the preset, and the script refuses widths that do not tile on 2 and 4 dies and any estimate over `--max-gb` (default 12) or over the free space minus 40 GB. The design note describes the presets |
| `--weights-only-rehearsal` | no | For a rehearsal model on the weights-only route whose text is not readable on purpose, such as the Qwen4 frankenmodel with perturbed hyper-connection weights (`scripts/tiny_qwen4/make_franken.py`) served through the Qwen4 bundle. Three gates waive a `coherent` field that is exactly `false`: stage 2's swap check (both the `weights-only` and the `weights+sidecar` class), each stage 4 configuration, and stage 7's boot check. A missing or malformed `coherent` still fails, and top-1 agreement, the token count, the ready time, the 32-token recompute, the prompt suite and every other check still apply. The ledger records `weights-only rehearsal: coherence waived` for each stage that passed with the waiver. Given when the run starts and recorded in `run_start`; a resume keeps it and cannot add it. With `--full-port` it needs `--full-port-rehearsal` too (refused otherwise, because the full-port stages would still need readable text). `tt-orchard bringup` takes the same flag |
| `--thin-port` | no | Stage 2 of a full port fills the stubs of a generated port with one chat request each (`orchard/thin_port.py`, issue 677) in place of the agent's prepare step. The port generator writes a first port that already makes `ttnn.linear` calls and leaves each block it cannot write as a named stub; the coder tier gets one request per stub (the verified calls, the construction lines and the reference excerpt of that class, the stub last), a refused reply is retried once with the reason, and a stub that is still refused is left for the repair rounds. At most two requests per stub plus two and a total size cap bound it, and the ledger gets one decision per request with sizes and an outcome (never the reply). Each stub request names the arguments of a port function (`model` is a plain dict with the keys `load` sets, plus the module constants of the port) and is capped at 4,096 tokens; a retry samples cooler (temperature at most 0.3, and a repetition penalty of 1.1 after a reply that ran to the cap). With the option, a failed board test is repaired in the repair rounds by one request for the function that holds the failing line (`orchard/thin_repair.py`, up to six rounds an attempt and two requests a round, with a hint for the error shapes the arms showed); each spliced round is recorded in `thin_repair_history.json` in the stage directory, and a request after the first carries the last four rounds (the error each was asked to fix, the failing line and the diff it spliced, capped); when two rounds in a row changed one function and the error changed between them (issue 783), a third request for that function is not sent and the agent's repair step gets a note naming the function and the functions that call it; a failure it cannot place, two refused replies or a failing endpoint hand that round to the agent's repair step. The CPU device-ops pre-check, the board test and the result derivation are unchanged. Needs `--full-port`, is given when the run starts, is recorded in `run_start`; a resume keeps it and cannot add it. When the generator cannot run (no reference interpreter, an unreadable snapshot) the ledger says why and the agent's prepare step runs as without the option. |
| `--port-repair-rounds` | no | A whole number from 0 to 10, default 3. A full-port stage 2 whose port check failed on the port itself gets up to this many repair rounds in the same attempt (section 5.5e). 0 is no rounds. The ledger records the value in `run_start`, and a resume keeps it and refuses another value. `tt-orchard bringup` takes the same flag |
| `--port-check-positions` | no | A whole number from 16 to 8192, default 64. A full-port stage 2 check scores the smaller of this cap and the length of the stage 1 reference (stage 1 decodes 32 tokens today, so a cap above 32 changes nothing until the reference is longer). The check's record has a `positions` block with the cap, the positions scored and the reference's length, the gate recomputes it, and the fidelity note says which of the two limited the count. The cap goes into `port_check_config.json` as `max_positions`. The ledger records the value in `run_start` when it is not the default, and a resume keeps it and refuses another value. `tt-orchard bringup` takes the same flag |
| `--fidelity-tokens` | no | 0 or a whole number from 16 to 8192, default 0 (none). Stage 1 also samples that many tokens at temperature 1 from its main prompt, with the model's log-probability of each, and writes `evidence/reference/fidelity-ids.json` (the greedy 32-token reference stays as it is). The stage 2 check then makes a second teacher-forced pass over the smaller of this and `--port-check-positions` and records a report-only `sampled_fidelity` block in `port-check.json`: the fidelity score on text the reference sampled, which needs about 4,000 tokens to tell bfp8 from bfp4 (issues 731 and 789). The value is a run fact the stage 1 agent copies into `reference_config.json`; the ledger records it when it is not 0, a resume keeps it and refuses another. Stage 1 takes minutes more for a 7B model (not yet measured). |
| `--agreement-reference` | no | Stage 1 also decodes the CPU reference of the agreement set (six fixed prompts of different kinds, 32 greedy tokens each, with the model's log-probability of each token) and writes `evidence/reference/agreement-reference.json` (issue 15). The stage 2 and 4 check uses the set only when that file exists, and scores the chip's ids against it. A run that asks for the reference fails stage 1 when the file is missing or incomplete. The 2,000-token prompt is decoded with the key-value cache and the others without it, as the main reference is. The choice is a run fact the stage 1 agent copies into `reference_config.json`; the ledger records it, a resume keeps it and refuses a resume that names it for a run that started without it. |
| `--no-tool-dedupe` | no | Send the agent every repeat read in full. By default, within one agent step, a repeat read of a file that has not changed since the agent read it (same file, same page, same size and time, same text), and a repeat of a read-only shell command (`ls`, `cat`, `head`, `tail`, `wc`, `stat`, `sed -n`, `grep` without `-r`, `find` with `-name`, `-type` and `-maxdepth` only) that printed the same, is answered with a short note that names the turn holding the text, and three such notes among the last six tool results send the agent one nudge to write. The ledger records the choice when it is off; a resume keeps the recorded choice and refuses to turn it off for a run that started with it on. See [`docs/tool-result-dedupe.md`](docs/tool-result-dedupe.md). |
| `--telegraph-config` | no | A TOML file with the `[telegraph]` table; `bringup` passes the config it was started with when the table is enabled. A full-port stage 2 whose first attempt failed then asks the outside helper once for a draft port at the start of the next attempt (section 5.9g, "Phone a friend"). Without it, or with the helper off, nothing is sent. A file that cannot be read refuses the start |
| `--helper-drives-port` | no | Stage 2's repair rounds of a full-port run are driven by the outside helper (orchard/repair_help.py): each round asks it for the whole corrected port, tells it what the last round changed, places the reply and runs the supervisor's check on the chips, with no coder step, until the check passes, the helper's caps are reached (`HELPER_ROUNDS` 10 rounds, `HELPER_TOTAL` 16 asks in the stage, the configured telegraph caps) or two rounds in a row fail at the same request with the same message (the coder then repairs that round). The furthest port an attempt reached (a failure further along the request chain, or a check that ran to the end) is kept with its supporting files in `stages/2.best/<snapshot>/`, a directory named by the digest of its file list that is never replaced, and put back at the start of the next attempt. On by default when the helper is configured and the run is a rehearsal (`--full-port-rehearsal`). A check that RUNS on the chips but whose top-1 agreement with the CPU reference is below the gate's bar (`full_port.TOP1_MIN`) is a failed round too (`numerics`): the supervisor recomputes the agreement from the check's record (never from its own `top1_agreement` field), tells the helper the agreement, where the mismatches begin and a table of the first 16 mismatching positions (reference id and the id the port produced), and the best port ranks by the request reached and then by agreement. An answer counts as helped only when the agreement rises or the check passes. |
| `--no-helper-drives-port` | no | The coder repairs the port in stage 2 as before, in a rehearsal too |
| `--no-repair-help` | no | Do not ask the outside helper inside the port repair rounds of a full-port stage 2 (orchard/repair_help.py); it is still asked at the start of an attempt. By default a configured helper is asked in a round whose check failed on the port and the coder has not moved it on. |
| `--model-kind` | no | What the model produces: `generative`, `reranker` or `embedding` (issue 378). Without it stage 0 reads the model card's `pipeline_tag` (`text-ranking` is a reranker; `feature-extraction` and `sentence-similarity` are embedding models), then the architecture names (a name with `Embedding`), and records in its `stage_end` which one decided. A reranker or embedding model of class `weights-only`, or of class `full-port` with `--full-port`, takes the scoring route (see Scoring models below). A resume keeps the ledger's answer. `tt-orchard bringup` takes the same flag |
| `--no-graft-trial` | no | Skip stage 2's graft trial (section 5.5c). The run records the choice, and a resume keeps it. `tt-orchard bringup` takes the same flag |
| `--sampling` | no | `auto` (default), `needed` or `not-needed`: whether the model's purpose needs sampling (section 5.5d). With `auto`, stage 2 reads the model's files; with a drafter that ignores sampling and a model that needs it, stage 2 serves a drafter-off variant once and chooses by measurement. The run records the setting and a resume keeps it (a different value on a resume is refused). `tt-orchard bringup` takes the same flag |
| `--resume-aborted` | no | Carry on with a run that an operator or a signal aborted. An abort is terminal otherwise: running the command again returns exit 4 and starts nothing. The ledger records `resume` with `after: abort`, then the run starts its coder again and continues from the ledger. A finished run and an abort of any other kind are left as they are. `tt-orchard bringup` takes the same flag, and the web page's `Resume run` passes it |
| `--gozer` | no | The gozer executable. Default `gozer` from `PATH` |
| `--tt-model-root` | no | Where tt-model installs bundles (`{{TT_MODEL_ROOT}}`). Default `<operator home>/.cache/tt-model/models`. Recorded and kept like `--cache-root` |
| `--lab` | no | An ssh host to run every hardware test on (a lab box). The coder stays on this box and is never parked. See [5.9](#59-run-the-hardware-tests-on-a-lab-box). Recorded; a resume with another lab is refused |
| `--lab-root` | with `--lab` | The directory with the same absolute path on both boxes (such as `/srv/orchard`). The run directory, `--cache-root`, `--hf-home`, `--tt-model-root` and every `--input` path must be under it |
| `--lab-gozer` | no | The gozer command on the lab. Default `gozer` |
| `--lab-path` | no, repeatable | A directory to put first on `PATH` on the lab, such as `~/.local/bin` |
| `--lab-python` | no | The Python on the lab that runs the lab helper. Default `python3` |
| `--lab-test-python` | no | The interpreter hardware tests use on the lab (its directory goes first on `PATH`), such as the reference venv under the lab root |
| `--accept-credentials-visible` | no | Start even though credential files exist in your home directory. **Warning:** agent shells run as your user, so code an agent runs can read those files. The ledger records that you accepted this |

Stage 7 runs only when `--package-format v6` and `--package-namespace` are given and stage 0 chose
the weights-only path. Otherwise it is recorded as skipped.

To show the scores a model's authors report on its package card, put `reported-results.json` in the run
directory before stage 7: `{"source": "the model's card on Hugging Face", "rows": [{"name": "MLE-Lite",
"value": "81.8", "note": "Any Medal, mean of 3 seeds"}]}`. The card shows the rows in a "Reported by the authors"
section that says they were not measured here, apart from the numbers the run measured, and `gate_package` refuses a
card that drops the section, changes a value, or lists a reported score as measured.

Stage 0 drafts that file for you from the model card, and a person confirms it:

    tt-orchard reported show RUN_DIR
    tt-orchard reported accept RUN_DIR (--all | --rows NAME,NAME | --row NAME) [--replace]

Stage 0 reads the card's front matter `model-index` block and its markdown and HTML tables. It never reads prose. A row
counts only when the table row or column is the model's own (a comparison table's other models are ignored), the cell is
a plain number (an optional sign and `%`; notes, ranges, footnote marks and confidence intervals are not read), the
columns line up with the header, and the heading and name do not say the number was measured on Tenstorrent hardware.
Each row quotes the card's line. The result is `stages/0/evidence/reported-results.draft.json`, which also lists every
entry it left out with the reason, and one stage 0 hazard that says nobody has confirmed the rows. No package card shows
a drafted row. `reported accept` reads the card again, accepts a row only when the card gives exactly that name, value
and line, copies the chosen rows into `reported-results.json` after the same checks `package` applies, and writes who
accepted what in the ledger. `package` and `package-card` accept nothing by themselves. The stage 8 bundle's RESULTS.md
lists the accepted rows in a section marked as the authors' scores, not measured here, and says when a draft exists
that nobody accepted.

**Packaging a run that has already finished.** A run started without `--package-format` skips stage 7. When it
has ended `ready-for-operator-review` you can package it afterwards:

    tt-orchard package RUN_DIR --namespace ORG [--exact CHIP] [--restage] [--graft-mtp | --no-graft-mtp]
    tt-orchard package-card RUN_DIR --benchmark benchmark.json --model-key KEY [--base-key KEY] [--reported reported-results.json] [--accept-unverified-identity]

`package` stages and scrubs every profile, boots the required one under `gozer run` (it takes the lease itself;
`--exact CHIP` pins it to the board that holds that chip), writes the cards and the publish text, runs
`gate_package` and prints the publish commands. It exits 0 when the gate is ok, 1 when a step failed or the gate
is not ok, 2 when it refused (a run that has not finished, a supervisor that still holds the ledger, an existing
`stages/7` without `--restage`), and 3 when gozer queued the lease because the boards were busy. Each step is
written in the ledger (`package command`, `package staged`, `package boot check`, `package gate`), and the run
still reports as ready for review. `--step stage|boot|finish` runs one part. `boot` opens the chips, so it refuses
to run without a lease. The command never uploads or publishes. The publish commands are text for you to run.
The stage 8 bundle was built before the package existed; build it again if it should list the package.

Flags of `package`:

- `--namespace` ORG: the Hugging Face organisation the package is for. Needed to stage.
- `--step`: `all` (default), `stage`, `boot` (needs a lease) or `finish`.
- `--restage`: move an earlier `stages/7` aside and stage again.
- `--graft-mtp`: for a model that ships no `mtp.*` tensors. The package adds the nearest model's `mtp.*` tensors (the drafter's head) to the served model directory at each start, from that model's pinned snapshot (only that file is downloaded; the package ships no weights, and `graft.json` names the file and the sha256 of the shard it must build), and keeps the speculative drafter and on-device sampling on. The boot check serves the package that way. A package is grafted without the flag when stage 2's graft trial chose the graft (section 5.5c), or when stage 2's own swap grafted (`"graft_mtp": true` in its `swap_config.json`); the flag forces a graft the trial did not choose, and the card then says stage 2 and 4 were measured without it. The trial records the drafter's acceptance rate (see section 5.5c); a package whose run has no trial does not show one.
- `--no-graft-mtp`: stage the package without the graft. It is refused when stage 2's graft trial chose the graft, because stage 4's bundle tests were built with it, and when stage 2 itself served with the graft. To decide against the graft from the start, run `--no-graft-trial`. The card of a package built from a trial shows the trial's rows (decode speed and time to first token of both configurations, and the grafted variant's agreement with the CPU reference).
- `--exact` CHIP: pin the lease to the board that holds this chip.
- `--models-root` DIR: where installed tt-model bundles live. Default: the path the run recorded.
- `--cache-root` DIR: the cache root, with the kernel cache under it. Default: the path the run recorded.
- `--gozer` CMD: the gozer command. Default `gozer`.
- `--handoff` TOKEN: set by `package` for the boot step its lease command runs. It proves that the parent command holds the run's
  ledger, so the child does not take it. Leave it out. A bare `--step boot` checks that the run has finished and takes the ledger
  itself, so it is refused while a supervisor holds the run or while another `package` step is running.

`package-card` takes a benchmark file, `{"tasks": {"gsm8k": {"KEY": {"score": 0.93, "n": 1319, "cut_off": 3},
"BASE": {...}, "paired": {"sign_test_p": 0.001}}}}` (the shape the `bench_rerun` compile scripts write), and
puts a measured row for each score, cut-off count and paired test in the package card. The file is copied into
the run (`stages/7/benchmark/benchmark.json`) and the card cites it. With `--reported` it also installs the
authors' reported scores (checked the same way as above; `--replace-reported` replaces a different file the run
already holds). It writes the cards again, scrubs them and gates them, and records `package card` in the ledger.
It does not run a benchmark.

Before anything is written it checks that the results are this package's. The file's `models` object says what each
key is (`{"arex": "BAAI/AREX-2@<revision>", "base": "Qwen/Qwen3.8-27B@<revision>"}`). The key given as `--model-key`
must be the model the run packaged, and `--base-key`, when given, the nearest model the swap checks compared with: the
repository is compared without regard to case, and the revision must be the same commit (an abbreviation of at least
7 hex digits that starts the recorded one counts). A file that names another repository or another revision is
refused, and `--accept-unverified-identity` does not change that. A file that does not say enough to tell (no `models`
entry for a key, no revision, a revision that cannot be compared) is refused unless you pass
`--accept-unverified-identity`; the command then prints what it could not verify and records it in the ledger
(`identity_unverified`).

Exit codes: 0 ready for operator review, 2 refused (nothing was started), 3 stopped on an error
(the hardware was released; run the same command again to resume), 4 aborted, 5 blocked (an unattended
run that named why it could not go on; see `--unattended`).

### 4.3 An example

```bash
python3 -m orchard.supervisor run \
  --model <MODEL_ID> \
  --run-dir <RUN_DIR> \
  --tiers config/tiers.toml \
  --coder-target <CODER_PACKAGE> --coder-kind bundle \
  --coder-port 8000 --coder-chips 2 \
  --required-chips 2,4 \
  --skills-dir <TT_MODEL_BRINGUP_SKILLS_DIR> \
  --input model=<MODEL_SNAPSHOT_DIR> \
  --env HF_HOME=<HF_HOME_DIR> --env HF_HUB_OFFLINE=1
```

Leave the run in a terminal you can come back to, or under `nohup`. It runs for hours. On the
development machine stages 0 to 2 took about 7 hours of wall time including the pauses for fixes.
A clean run's total time is not measured.

Do not pass the nearest supported model as an `--input` if you want to check that stage 0 finds it
on its own.

### 4.4 What the supervisor does

1. Records the run in the ledger, with the versions it can read (`tt-model --version` and the
   firmware from `tt-smi -s`).
2. Takes a gozer lease under its own process id and starts the coder.
3. On the coder's first start, asks "What is 7 times 6?" and blocks the run unless the answer
   contains 42. This catches a server that boots but returns noise.
4. Runs each stage: a fresh, short agent context, the stage's skill, the agent's commands through
   the command runner, and the stage's exit gate. A hardware stage has a prepare step that writes
   the test command, the hardware test itself (run by the supervisor under a lease), and a finish
   step that writes the result.
5. When a test needs the coder's board and no other board is free, it parks the coder: the CPU
   tier answers a canary question, the coder stops, the board is reset in place, the test runs,
   the board is reset again, the coder restarts and must give the same canary answer as before.
6. An agent step that uses up its turns with evidence files on disk and its output file not
   written gets one wrap-up: the same conversation is told which file is missing and which
   evidence exists, and has 12 turns to write it with no new investigation.
7. A failed stage is escalated once to its `diagnose` tier (or the `[escalation]` default). A
   second failure pauses the run for you.
8. At the end it stops the coder, releases every lease, and prints `ready for operator review`.

### 4.5 The run directory

| Path | What it holds |
|---|---|
| `ledger.jsonl` | The append-only record of the run. The state of the run is computed from it, and no other state file exists |
| `ledger.jsonl.lock` | The single-writer lock. A second supervisor on the same run is refused |
| `supervisor.pid` | The pid of the supervisor that last started on this run. `status` reads it. Runs from before this file existed do not have one |
| `*.torn-<time>` | A partial last line cut off by a crash, kept beside the ledger |
| `control`, `control.done-<k>` | The operator command file and the commands already acted on |
| `coder.log` | The coder server's output |
| `evidence/` | Evidence the supervisor writes, for example the coder's first-boot answer |
| `handoff/` | Evidence from parks and restores |
| `home/` | The agent shells' home directory |
| `stages/<n>/` | One directory per stage: the agent's result file (`delta.json`, `reference.json`, `result.json`), `evidence/`, `log/` (each agent step's transcript), and for hardware stages `hw_test.json`, `handoff.json` and `test-result.json` |
| `stages/<n>.partial-<k>/` | An earlier attempt at the stage, moved aside. Nothing is deleted |
| `stages/4/configs/<N>/`, `stages/4/tests/<N>/` | Stage 4 on the weights-only path: each chip configuration's files and the supervisor's record of its test |
| `stages/8/bundle/` | The operator bundle: `RESULTS.md`, `RISKS.md`, `card.md`, `PUBLISH_COMMANDS.txt`, `package/` (stage 7's packages and cards) and a copy of the ledger. `stages/8/evidence/bundle-build.json` lists each bundle file with its sha256 |

## 5. Operate a run

### 5.0 Operating a run

To see where a run stands, run this from the checkout. It reads the run directory and changes
nothing. It takes no lock, so it is safe while the supervisor runs.

```bash
python3 -m orchard.supervisor status --run-dir <RUN_DIR>
python3 -m orchard.supervisor status --run-dir <RUN_DIR> --json
```

It prints about 30 lines: the state of the run (`running`, `paused`, `ready-for-operator-review`,
`aborted`, `stopped-or-crashed` or `not-started`) and how that was decided, each stage's status and
wall time, counts of retries, escalations, nudges, pauses and operator commands, the reason for a
pause, the last five ledger events, free disk, the chip leases, and a final `next:` line with the
usual action for that situation. It exits 0 when it produced a status, and 2 for a bad run
directory or a ledger that fails its hash check. The JSON keys are listed in the docstring of
[`orchard/status.py`](orchard/status.py).

On a terminal, `status` draws a page with colour and emoji. The page uses the Tenstorrent palette and
the orchard names below. It prints the real state and stage names next to the orchard names, and it
has a left bar and a bottom bar only, so a narrow terminal cannot break it. A pipe, a file, a dumb
terminal, `NO_COLOR` (colour only) and `ORCHARD_PLAIN=1` (colour and emoji) all select plainer output.
`--style pretty` decorates whatever the output is, and `--style plain` never decorates. `--json` is never
styled.

```bash
python3 -m orchard.supervisor status --run-dir <RUN_DIR> --style pretty
```

Who is who in the orchard (the table is `orchard/lexicon.py`, and a test keeps it in step with the
code):

| Orchard name | What it is in the harness |
|---|---|
| orchardist | the supervisor. It tends every row and answers for the whole run |
| grafter | the coder model. It does the hands-on work in each stage |
| head grower | the large tier. It is called in for plans and hard diagnoses |
| seasonal hand | the CPU tier. It fills in while the chips are busy |
| sheepdog | the watchdog. It watches the rows and acts only on what it launched |
| almanac | the ledger. It is append-only, and every step and decision is written in it |
| gate | the gozer lease. One party at a time goes through |
| shed | park and restore. The coder is put away so the chips can be used, then brought back |
| harvest basket | the operator bundle. The operator decides what goes to market. The harness never publishes |

A bring-up is a graft. The nearest supported model is the rootstock and the new model's weights are
the scion. The stages are `survey` (0), `soil test` (1), `graft` (2), `trunk` (3), `rows` (4),
`farm gate` (5), `taste test` (6), `crate` (7) and `harvest` (8). A finished run is `ripe`
(`ready-for-operator-review`) or `fallen` (`aborted`). A run that could not finish ends in `frost`
with the reason named.

A small local model can act as the operator. [`orchard/skills/operator-runbook.md`](orchard/skills/operator-runbook.md)
tells it to run `status`, pick one action from a table, log it, wait five minutes and repeat. To use
it with qwen-code, add one line to the `QWEN.md` or `AGENTS.md` in the directory where the operator
model starts: "Read `<ORCHARD_DIR>/orchard/skills/operator-runbook.md` before you touch a run." The
runbook never publishes, never aborts and never changes the run script. When the run is ready,
`python3 -m orchard.operator_checks --run-dir <RUN_DIR>` runs the read-only post-run checks (publish-like
tool calls, repos that already exist on the hub, secrets and home paths in the bundle).

### 5.1 Pause, resume, abort

From another shell, in the tt-orchard checkout:

```bash
python3 -m orchard.supervisor control --run-dir <RUN_DIR> pause
python3 -m orchard.supervisor control --run-dir <RUN_DIR> resume
python3 -m orchard.supervisor control --run-dir <RUN_DIR> abort
```

- `pause` stops at the next check. The supervisor keeps its leases and the coder, and waits.
- `resume` continues a paused run. Read the last `notice` and `decision` entries in the ledger
  first, so you know why it paused.
- `abort` stops the coder, releases every lease, and ends the run. **An aborted run cannot be
  resumed.** Running the same command again on that run directory only finishes the release.
- Ctrl-C (SIGINT) and `kill <pid>` (SIGTERM) take the abort path too. The shutdown can take a few
  minutes, and a second Ctrl-C during it is ignored.

### 5.2 Read the ledger

Each line is one JSON object with `seq`, `ts` (UTC), `prev` (the hash of the previous line),
`event`, `stage` and `data`. Events include `run_start`, `stage_start`, `stage_end`, `park`,
`restore`, `retry`, `escalate`, `notice`, `measurement`, `decision` and `evidence`.

```python
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    for line in f:
        e = json.loads(line)
        print(e["seq"], e["ts"], e["event"], e["stage"], json.dumps(e["data"])[:160])
```

Save it as `ledger_view.py` and run `python3 ledger_view.py <RUN_DIR>/ledger.jsonl | tail -n 20`.
A pause is a `decision` entry with `"decision": "pause"` and a `reason`. A block is a `notice` with
`"blocked": true`. Do not edit the ledger. Each line carries the previous line's hash, and the
supervisor refuses a ledger whose chain is broken.

### 5.3 What each stage does

| # | Stage | Skill | What it does |
|---|---|---|---|
| 0 | Delta triage | `delta-triage` | The agent writes `triage_config.json` and runs `delta_triage.py`, which compares configs, safetensors headers, tokenizers (with an encode test of 206 strings), files, generation config, license and free disk, and drafts `delta.json` with every difference and the path: `weights-only` or `full-port`. The agent reviews the findings and adds hazards |
| 1 | CPU reference | `reference-gate` | The agent writes `reference_config.json` and runs `reference_gate.py`, which loads the model on CPU in bf16, reports missing and unexpected keys, round-trips 14 strings, decodes 32 greedy tokens with the first-token and append-at-end checks, and drafts `reference.json`. The card check is a form check only. The agent reviews the notes |
| 2 | Weights swap check (weights-only) or functional decoder (full-port) | `weights-swap-check` or `functional-decoder` | Serves the new weights on one board through the existing implementation and compares the chip's tokens with the CPU reference |
| 3 | Full model | `full-model` | Full-port path only. Skipped on the weights-only path |
| 4 | Each chip configuration (weights-only) or multichip and shrink (full-port) | `weights-swap-configs` or `mesh-shrink` | Runs one serve-and-compare test per chip configuration, each under its own lease |
| 5 | Serving integration | `serving-check` | Full-port path only. Checks a served model from outside: boot, a passkey test at two lengths, a repeated canary. Skipped on the weights-only path |
| 6 | Qualitative check and benchmark | `serving-check` | Full-port path only. Five prompts read by the agent, and decode speed and time to first token, each labelled measured or TODO. Skipped on the weights-only path |
| 7 | Package and container build | none (supervisor code) | Weights-only path with `--package-format v6` only. First checks that stage 2 served the weights stage 0 names: the label must name stage 0's repo, and the weight files in the served `model-dir` must link to stage 0's revision in the Hugging Face cache. Then runs `tt-model package-thin --out` from the nearest model's installed v6 bundle, points every weights setting in `run.sh` at a `model-dir` built from the new weights, scrubs each package, installs a copy of the required profile and boots it on a leased board against the stage 1 reference, then writes a card and the publish commands as text. A failure pauses the run and is not escalated. Every other run records it as skipped |
| 8 | Operator bundle | supervisor code | The supervisor writes `bundle_config.json` and runs `build_bundle.py`, which builds the bundle from the ledger and each stage's files: a summary, results with labelled numbers and evidence paths, risks with a computed `Dealt with:` line for the tensor-cache hazard, the model card, stage 7's packages and publish commands, and a copy of the ledger. It records each file's sha256 in `stages/8/evidence/bundle-build.json`. No agent runs: on lab run 2 the agent looped after the bundle was built, then rewrote `RESULTS.md` with facts the run did not have. The gate checks each file against that record, then the supervisor copies the ledger in again and scrubs the bundle |

### 5.3a Outcome classes

Stage 0 gives the model one class (`orchard/classes.py`), written to `delta.json` and to stage 0's entry in
the ledger. Each class takes one of the two paths above, so a stage that does not care about the class
does not change.

| Class | Meaning | Path | What differs |
|---|---|---|---|
| `weights-only` | The nearest supported model's architecture; only the weights differ | `weights-only` | Nothing: the stages above |
| `weights+sidecar` | `weights-only` for the backbone, plus a weights file outside the backbone shards that the nearest model lacks (a task head, for example) | `weights-only` | Stage 2 also measures the sidecar's parity (below) |
| `vocab-trim` | The nearest model with vocabulary rows removed: a smaller `vocab_size`, embedding and `lm_head` whose rows are rows of the nearest model's, and nothing else different | `weights-only` | Stages 2 and 4 serve it with the model's own `vocab_size` in the served `config.json` and the speculative drafter off; the gates check both |
| `restricted-head` | The backbone lines up and a sidecar matrix is a copy of rows of the nearest model's `lm_head` (the answer rows of a classifier-style model) | `full-port` | The run stops after stage 0 (block code `restricted-head`), because how the rows are read is in the model's own code. A person can ask for the parity report in [docs/restricted-head-parity.md](docs/restricted-head-parity.md) |
| `stock-runtime` | tt-transformers already supports the model: research found an exact `models/tt_transformers/model_params/<name>` for it (or its base) on this box, and no installed bundle serves the base. Chosen with no flag: the `base` preflight row warns, `bringup` passes `--input stock_params=<dir>`, and stage 0 is supervisor code that compares the config and the tensor layout with tt-transformers' own | `stock-runtime` | Stage 2 serves the model through tt-transformers on one board from a scratch copy of the host tt-metal tree's `models/` (`<run>/tt-metal-scratch`, the only place beyond the stage directory the `write_file` tool reaches; the template never writes the host tree, and shell commands are not confined by any mount) and checks teacher-forced top-1 and top-5 against the bars in `orchard/defaults.py` (`STOCK_*`, choices). Stages 3 to 7 are skipped (stage 4's 2-chip and 4-chip checks are not built). No package, no push, no publish |
| `full-port` | The model needs new model code | `full-port` | An unattended run ends blocked (`needs-new-model-code`); an attended run pauses before stage 2. With `--full-port` the run goes on: stage 2 has the coder write the port under `stages/2/port/` and one hardware test compares the chip's tokens with the stage 1 reference (skill `full-port-check`, gate in `orchard/full_port.py`, design in [docs/superpowers/specs/2026-11-02-full-port-supervisor-design.md](docs/superpowers/specs/2026-11-02-full-port-supervisor-design.md)). Stage 3 (issue 326, skill `full-port-mesh`) runs the same port, seeded from stage 2's passed port, through the same supervisor-owned check on the largest of `--required-chips` (the coder is parked and a further board leased, as for a wider container package; the gate requires exactly that many chips; no repair rounds). When no count above one board is configured, stage 3 is skipped and the ledger says why. Stage 4 (issue 454, skill `full-port-shrink`) runs the port on each other count in `--required-chips`: the supervisor writes `stages/4/tests/plan.json`, and each count has its own directory `stages/4/configs/<N>/` with its template copy, port (seeded from the port that passed before), record and marker. A count that stage 2 or 3 already ran on is recorded as covered (`covered.json`) and runs no test; the default counts of four and two are both covered. The gate checks each entry as stages 2 and 3 do (`orchard/full_port_entries.py`) and an entry that fails ends the stage. Stage 5 (issue 329, skill `full-port-serving`, `orchard/full_port_serve.py`) has no agent step: the supervisor boots the port that passed stage 3 (else stage 2) behind its own chat server, replays an acceptance corpus recorded from the stage 1 reference and the accepted port-check record, refuses the server when any position differs, then asks a passkey question at two different measured prompt lengths and a canary. Stage 6 (issue 329, skill `full-port-quality`, `orchard/full_port_quality.py`) has no agent step: the supervisor copies the port that passed (stage 3's, else stage 2's), runs the shipped template `port_quality.py` under a lease, and writes `result.json` from its record. The record holds teacher-forced perplexity and top-5 logit gaps against the stage 1 reference, a free run, and a benchmark with one warm-up and three measured runs and the share of the decode floor; every figure is labelled `measured` or `TODO` in the operator bundle. `--full-port-rehearsal` waives `coherent` in stages 5 and 6 and nothing else. Stages 3 to 6 are all built, so the run no longer pauses before stage 5; the run goes on to stage 7 and the review bundle. Not run on a chip |
| `unknown` | Stage 0 could not decide: an unreadable or overlapping safetensors sidecar, or headers that would not parse. A `.gguf` file does not count: it is listed in `delta.json` under `ignored_files` | `full-port` | Nothing unproven runs as weights-only. The pause says the class is unknown and quotes the first reasons from `delta.json` |

**Scoring models (a reranker or an embedding model).** These models give a score or a vector, so the generated-token comparison of stages 1 and 2 has
nothing to compare. Stage 0 records a model kind (`generative`, `reranker` or `embedding`: `--model-kind`, else the model card's `pipeline_tag`, else the
architecture names) in its `stage_end` and in `stages/0/hazard-scan.json` (`facts.model_kind`). For a scoring kind the hazard scan leaves out the two
vocabulary hazards of a full output head, because a reranker reads two rows of the head and an embedding model has none, and says so in its notes. Stage 0's tensor
comparison does not count the nearest model's `lm_head` as missing from a model whose architecture is a bare backbone (`head.not_used` in `delta.json`). Class
`weights-only`, or class `full-port` with `--full-port`, takes the scoring route: stage 1 (skill `scoring-reference`, `python3 -m orchard.scoring_reference
rerank|embed`) records a fixed input set and the Hugging Face scores or vectors, and stage 2 (skill `scoring-check`, gate `orchard/scoring_check.py`) has the
coder write a port module and runs the supervisor's own check on one leased board: Pearson, absolute differences, top document, order, NDCG@10 and Hit@1 for a
reranker; the cosine to the Hugging Face vector, mean and minimum for each input kind, for an embedding model. A pair file may name image or video files that the
check hands to the port with their sha256. The record says where the scores were computed (`computed_on`, issue 407): in the check's worker process (the
default), or by a model server on a loopback address that the port declares with `COMPUTES_ON = "server"` and `server_address(model)`. For a server the record
holds the address and the check's own probe of `/health` and `/v1/models`, and the gate asks for a loopback address and a server that answers, and does not ask a
server-backed port to mention `ttnn`. A pass for a server-backed port says the scores are consistent with the reference and that something answers at the address. `chips` stays the chips the
check opened and `load_s` the time of the port's `load` call, and the record says so. Stages 3 to 6 are not built for this route, so the run pauses after stage 2 (block code `scoring-route`). Design:
[docs/superpowers/specs/2026-11-02-scoring-model-check-design.md](docs/superpowers/specs/2026-11-02-scoring-model-check-design.md). No port has run through the check on a chip.

**Audio models.** A model in the stable-audio-tools layout (`model_config.json`, one combined `model.safetensors`, no `config.json`) is read by an
audio branch of the stage 0 template. Stage 0 records three facts in its ledger entry: `form` (`adapter` or `full`), `serving` (`thin-bundle`,
`container` or `none`, from the installed bundles and container packages) and `modality` (`text` or `audio`); a ledger without them means a text run on
a thin bundle. The class is `weights-only`, `full-port` or `unknown`: each difference in `model_config.json` is sorted by an allow-list table into serving settings (the longest audio asked for, the default sampler), structural keys or unknown keys, and only serving differences leave the path `weights-only` (with a hazard that names the keys and both values, because no stage yet checks that the serving configuration carries the model's own settings). `audio_strict` in `triage_config.json` keeps the stricter rule, and `audio.decision` in `delta.json` records the evidence for each difference and any override from a later inference step. An audio run stops before stage 1 with the block code
`audio-path-unbuilt`, because the audio stages are not built (plan [docs/superpowers/plans/2026-10-28-audio-bringup.md](docs/superpowers/plans/2026-10-28-audio-bringup.md)).
A run for an audio model runs stage 0 as supervisor code and starts no coder for it (issue 143): when the preflight finds the model to be audio, the command records the run inputs `audio_model=1` and `audio_base=<the base model id>`, and the supervisor copies the shipped `delta_triage.py` into the stage, writes its configuration and runs it. The template still decides whether the model is audio, and a text model fails the stage. A run started before this change keeps the agent stage 0. `stabilityai/stable-audio-3-small-music` is the first target. There is no runtime for Stable Audio 3 on a Tenstorrent chip (no bundle, container package or
tt-metal pipeline), so even a `weights-only` result leaves nothing to serve it with; the facts note is
[docs/run-logs/2026-10-28-stable-audio-3-facts.md](docs/run-logs/2026-10-28-stable-audio-3-facts.md).

A sidecar is found by name: the backbone is the shards the model's `model.safetensors.index.json` lists (or
`model*.safetensors` without an index; an index that cannot be read, or that lists a shard the repository does not have, is reported and the class estimate is `unknown`), and any other weights file the nearest model does not have is a
sidecar, except a `.gguf` file: that is llama.cpp's format (a quantized copy of the weights or a vision projector), the TT runtime does not read it, and `delta.json` lists it under `ignored_files` with its size and the reason, without hashing it. `delta.json` lists each sidecar with its size, sha256, tensor count and tensor names, and each
top-level `.py` file in the repo with its sha256 (`code_files`). The triage script reads headers and
hashes files. It never imports or runs a code file.

**GGUF headers as evidence** (issue 440, a slice of 439). A GGUF header describes the model without the weights, so stage 0 reads the
header of each ignored `.gguf` file into `evidence/gguf-header.json`. The read is bounded: one descriptor, at most 64 MiB of header, array and
string lengths checked against the file size and a cap before they are used, and never the tensor data. A link is followed only when it leads inside the snapshot or the cache's own `blobs`
directory (checked on the opened descriptor, so a link swapped after a path check cannot lead outside), and the opened file must be a regular
file. One header may take 8 seconds and all headers of a run share 20; a slower file is recorded as too slow. The record lists at most 64 tensor
kinds (the rest are summed under `by_kind_other`, with `by_kind_cut` giving the counts), and the whole evidence file stays under 3 MiB, dropping
detail in a fixed order that `detail_dropped` names. For each file the record holds the architecture's
hyperparameters, whether the output projection is tied, the multi-token-prediction count, a hash of the embedded chat template and the
quantization of each kind of tensor (the layer number folded into `N`), with the kinds left at full precision listed. It also holds an
`agreement` table against `config.json`: each row (block count, sizes, heads, rope settings, layer pattern, the linear-attention
dimensions, tied embeddings, the multi-token-prediction count, vocabulary size, the chat template) says agree, differ or not comparable,
with both values. Every physical read of the file asks for exactly the bytes of one validated field, so no byte past the header or past the
cap is read. Integer rows compare exactly (a tolerance is kept for floats only), and a number too large for a float makes a row not comparable
and never stops stage 0. A file of a split GGUF lists one shard's tensors: its record says `tensor_inventory_complete: false` and tying is
reported as unknown unless that shard holds an `output.weight`. A header that cannot be read is listed as unreadable with its reason. Nothing
here changes the class or the path, and a
difference is a finding for the agent and the operator to read, never a gate failure. `delta.json` gets one finding that points at the
file, and RISKS.md gets a section, "What the GGUF files show", which says no stage records using the full-precision list. That list is
llama.cpp's choice for that file. It is a hint about which tensors are sensitive to precision, and it was not measured on this hardware. The TT
stack and vLLM load safetensors; no stage loads or dequantizes a GGUF.

**The sidecar parity check** (stage 2, class `weights+sidecar`; skill `weights-sidecar-check`). The sidecar
head reads the backbone's final hidden state for every token, which the TT serving stack does not return.
`hidden_parity.py` (in `orchard/skills/sidecar-parity-templates/`) loads the backbone on the leased board
through the nearest model's own model code, runs its layer loop over all rows, applies the model's final
norm, and runs the sidecar head on the host from those states and from the CPU reference's. It imports the
sidecar's code file only after its sha256 matches the one stage 0 recorded, and it checks its own loop
against the model's `prefill_tp` on the last row before it trusts anything (exit 6 when they differ).
`gate_weights_swap_sidecar` needs the measured fields, and it needs the head file and code file hashes to
equal the ones in `delta.json`. On Clef (6 records, 16 questions, one board) the head agreed with the CPU
reference on 15 of 16 questions, with a hidden-state correlation of at least 0.954 and a largest probability
difference of 0.123. The bars (`SIDECAR_*` in `orchard/defaults.py`) rest on that one model.

### 5.3b Choosing the coder: the role-fit test

A model takes an agent role in `tiers.toml` only after `python3 -m orchard.rolefit` passes for it. The test
replays up to 50 recorded agent turns from earlier runs' logs against the candidate server, with the loop's
own tool definitions. A reply passes when it is a well-formed tool call or non-empty text and was not cut off.
The bar is 95 percent. It also replays every recorded turn that failed live (cut off, or empty with no tool
call) several times at a higher temperature, and any repeat fails the test. It checks the "7 times 6" canary
and records prefill and decode speed at 8K and 32K prompt tokens. That speed comes from the difference of two timed requests, which is noisy on a busy host (six runs on one server gave decode from 19 to 391 tok/s), so treat it as a rough check and use a streamed measurement for a speed you will quote. The endpoint must be on this machine.

```bash
python3 -m orchard.rolefit --endpoint http://127.0.0.1:8001/v1 --model <MODEL> --logs <RUNS_DIR> --out result.json
```

Options: `--turns` (default 50), `--repeats` (default 5; 1 or more, because with none no failure turn would be replayed), `--sizes` (default `8192,32768`),
`--thinking-off` (sends `enable_thinking=false`, as the loop does for the Qwen3.8 coder; that switch belongs to Qwen chat
templates), `--request-extra JSON` (fields added to every chat request, for example `'{"reasoning_effort": "no_think"}'` for
Hy4-flash; the fields the replay depends on are refused) and `--require-failure-replay` (fail when no recorded failure turn
was found). Exit 0 passed, 1 failed, 2 refused (a remote endpoint or a bad `--request-extra`).

What the result says it did not check (issues 855, 856, 858): the log scan opens regular `*.jsonl` files under a `log` folder
and nothing else. A link, named pipe or device with such a name is skipped and counted, and the first few names are printed
(`logs.skipped_count`; the printed names have control characters escaped, and the JSON result keeps the raw names); a walk that passes its limits or a folder that is missing is named in `logs.stopped`. A PASS with no
failure turn replayed prints `PASS (not checked: failures)`, and `verdict.not_checked` lists it. After a `--thinking-off` run
the replies are inspected: when a reply still holds reasoning text (a reasoning field with text, or think tags around text; an empty `<think></think>` wrapper does not count), the summary says `thinking-off not honoured: K of N replies
still hold reasoning` and `thinking-off` joins `not_checked`. The result records what was sent in `request`.

A run-log row holds the messages added at that turn and the reply, so the test rebuilds each turn's whole prompt from the rows before it
(issue 892; before that it sent the added messages alone). The prompt size limit counts the rebuilt prompt. A continuation or wrap-up log starts with only the new user message, so its turns have no whole prompt: they are left out of the replay and counted (`logs.partial_turns_skipped`, and a line in the summary), and `cache_replay` marks its rows as skipped.

How much of a coder step's prompt a server took from its prefix cache (issue 888): each coder step's `transcript` ledger entry carries
`prompt_tokens` and `cached_tokens` (the server's `usage.prompt_tokens_details.cached_tokens` summed over the step, null when the server
reports none), and each response event carries `cached_tokens`. To measure a recorded stage against a server:

```bash
python3 -m orchard.cache_replay --endpoint http://127.0.0.1:8001/v1 --model <MODEL> \
    --logs <RUNS_DIR>/stages/2/log/prepare-00126.jsonl <RUNS_DIR>/stages/2/log/finish-00140.jsonl --out cache.json
```

It rebuilds each request from the log, sends the requests of each file in order with one output token at temperature 0, and prints the cached
share per file and in total. Options: `--request-extra JSON` (fields added to every request). The files are replayed in the order given, so the
first request of a later file shows whether it reused the earlier file's prompt. Exit 0 done, 2 a bad option or an unreadable log. The figures
are probes: the tool definitions are this checkout's, and the replay does not cache the recorded replies (see
`docs/run-logs/2026-12-01-prompt-prefix.md`).

### 5.3c The prompt suite in stages 2 and 4

The 32-token check compares one prompt with the CPU reference. It reads each generated token back from the text the server
returns. A reference token that the text cannot give back is left out of both the matches and the count, and the record lists
it under `positions_skipped` (and as `skipped` in each agreement-set entry): half of a character, a token that does not
re-encode to itself, and a stop token (a special token, or an id in the `eos_token_id` of `generation_config.json` or `config.json`) that the
server leaves out of the response. The gate rebuilds each non-empty `skipped` list of the agreement set (and of its control) from stage 1's reference ids and the
served tokenizer, with `orchard/skip_mask_helper.py` run under the reference interpreter (the run's `reference_python` input, else
`$ORCHARD_REFERENCE_PYTHON`; the supervisor itself imports no `tokenizers`). It refuses a list that differs, and a list it cannot check
(no interpreter, a refused file, a timeout, output over a cap). The helper runs through `orchard/bounded_run.py`: its own process group, a deadline, a cap on each output stream, and the group is stopped (SIGTERM, then SIGKILL) and reaped on every way out. A mask is rebuilt only from files the hardware test used: when each hardware test ends, the supervisor writes the sha256 of the `tokenizer.json`, `generation_config.json` and `config.json` of every `model-dir` under the stage directory to the ledger (`agreement mask inputs recorded`), and the helper reports the sha256 of the bytes it read; a file that changed, appeared or went missing after the test, or a directory with no record, is a reason. An empty list is not rebuilt, because it can only lower the agreement. The agreement set refuses a prompt that leaves out more than a quarter of its positions, and the
32-token check keeps its floor of 16 compared tokens. After it, the swap tests send eight fixed prompts
The 32-token check compares one prompt with the CPU reference. The template records the server's first token at each of the 32 positions
(`teacher_forced` in `evidence/swap-check.json`). The stage 2 and stage 4 gates recompute `matches`, `top1_agreement`, `n_tokens` and the mismatch
positions from those replies and from stage 1's `generated-ids.json`, whose sha256 the supervisor writes into the ledger before the test, and
refuse a `swap-check.json`, `result_draft` or result that gives other numbers (issue 433). A record that lists `positions_skipped` is refused
until the gate can rebuild the skip mask (PR 422). When the ledger holds the reference ids' hash, the gate also needs a readable swap-check.json that is a JSON object: a deleted file, `null`, a list or a number is refused, because those are what an edit would leave behind. It also needs all 32 positions the template records (`token_check.TEMPLATE_POSITIONS`, pinned to the template's `N_TOKENS` by a test): a `teacher_forced` list of any other length is refused, because a deleted failing suffix with the summaries rewritten to match gives the same file as a shorter run. A run with no ledger record is judged as before. After the 32-token check, the swap tests send eight fixed prompts
(`orchard/skills/weights-swap-templates/prompt_suite.json`: a chat question, code, arithmetic, a multi-turn exchange, a
Russian question, a tool call, a summary and a list format) and record the raw replies in `evidence/swap-check.json`.
The prompt format follows the model's tokenizer: a chat template means the chat endpoint, none means plain
continuation text. The supervisor writes `"prompt_suite": true` into the swap configs it drafts.

The gate reads the replies (`orchard/prompt_suite.py`); the test script only records them. It looks for the failure shapes the
tenstorrent `qualitative-check` skill lists: a leaked control token, a loop, unreadable text, a repeated or corrupt
first token, a word from another prompt, the wrong language, a doubled word piece, an echoed question and an empty
reply. The first five are blocking. A blocking finding fails the stage unless the control shows the same kind on the same
prompt. The last four are written down and do not fail anything. The stage 1 free run is read the same way, with the CPU
reference's text as its control.

A control is an earlier run of the same suite on the nearest model: set `"suite_control"` in `swap_config.json` to its
`swap-check.json`. With a control, the gate also fails a run whose replies are identical to the control's on every prompt
both answered (on at least five), because that run has probably not served the new weights. Without a control only the
reading above applies, so a run with no control cannot show that the weights are the new model's. The prompt format
and the control's prompt-suite hash have to match, or the control is refused.

`python3 -m orchard.prompt_suite evidence/swap-check.json` prints what the gate reads, including the findings that
do not fail anything. Every number in it is a provisional choice (`SUITE_*` in `orchard/defaults.py`): the suite has run on real chips
(CJK-Trim, `sabi-noema` and the container run, each with no control and no blocking finding), and the bars have not been set from
measured controls (issue 15).

### 5.4 Recover after a crash

If the supervisor dies without running its handlers (SIGKILL, a reboot, a Python crash), the coder
keeps its chips under a lease whose owner is dead. To recover, run the same `run` command again
with the same flags. You can leave out `--required-chips` (the recorded value is kept). The
supervisor replays the ledger, stops the old coder, takes a new lease, starts the coder again and
goes on. If the run was paused, send `resume`.

`kill -9`, then restart with the same command, then `resume` is the tested path. The run log
records it working four times on the development machine. The 2-chip coder came back in 110 to 130
seconds (measured, warm) and gave the same canary answer each time. After a restart the coder can land on the other board if the
old lease has not been cleared yet; that is expected.

`kill -9` is also how to load new code into a paused run. `abort`, Ctrl-C and `kill` all end the
run for good.

A stage that was interrupted restarts from its beginning, or from its resume marker if it has one.
Its old directory is moved aside to `stages/<n>.partial-<k>`.

### 5.5 Exit 3 and blocks

Exit 3 (`error:`) means the supervisor stopped on an error it did not expect. It stops the coder and
releases the leases first. Fix the cause and run the same command to resume. A block (`blocked` in a
`notice`) pauses the run and keeps the hardware. Read the reason, fix the cause, then `resume`.
If the supervisor says releasing the hardware failed, read the last `notice` and `gozer status`
before doing anything. Never run `tt-smi -r` by hand and never pass `--force` to gozer.

### 5.5aa The `replies-capped` block

An agent step counts the replies of the coder that were cut off at `max_tokens`, over the whole stage and not only in a row (the count starts
again at a resume). After four (`AGENT_STAGE_CAPS_RESTART`) the step drops its conversation and starts again from the task, once per stage. At
eight (`AGENT_STAGE_CAPS_BLOCK`) the run ends blocked as `replies-capped`: the reason says how many replies were cut off, how many of them
were repetition loops, and that the port may be fine. Change the coder's sampling (a lower temperature or a `repetition_penalty` in its tier),
lower `max_tokens`, or use another tier, then run the command again. `bringup` does not retry this block by itself: the same sampling runs away
the same way. The counts and the choice of both are in `orchard/defaults.py` (issue 458).

### 5.5a Automatic retries

`tt-orchard bringup` retries a run that ends blocked for a reason a retry can clear: `coder-unusable`,
`hardware-unhealthy` and `agent-stuck`. It waits 60 seconds first (a released board shows as busy for about a
minute), then runs the same command again, which resumes from the ledger with a fresh coder context. It makes at most
`--auto-retries` retries (default 2, and 0 turns it off) and says each one on the screen. A block that names a missing
model, a full disk, a credential or a rule, a failed stage after escalation, or a spent retry budget is never retried
automatically. After the last retry the run ends blocked as before.

A `coder-unusable` block that says `in use by another container` is the other exception: `tt-model serve` refused to start because a
container, running or stopped, holds the chips it was asked to use. A coder container left as `Exited` by an earlier boot does this with
the chips healthy (issue 417), so the block is classed as a coder problem and not a hardware one. Its text names the container and the
command that removes it (`docker rm <name>`), or says to list containers when none has the coder's name. It is not retried by itself,
because the container stays until someone removes it. A retry within the same run removes a stopped container of the coder's exact name
once and starts again when the run launched a coder before; a container that was there before the run, or that runs, is never removed.

A `hardware-unhealthy` block that says `a chip this run uses is off the PCIe bus or unreadable` is the exception: it is never
retried, because the board needs a power cycle or a reboot and a retry would meet the same board. The supervisor makes that
call when a hardware test fails (a non-zero exit or a timeout) or the coder does not come up, and `bench_session` makes it when
a phase fails or the server never becomes healthy (exit 7; `summary.json` has `off_bus`). It reads the same sysfs files as the
`bus` preflight row, restricted to the chips the run holds, and only after the failure, so a passing test costs nothing. It
reads again every 5 seconds for up to 90 seconds before it calls a chip dead, because gozer's reset after a lease release
leaves a board's serial unreadable for part of a minute (both numbers are choices). A failure with a healthy bus stays a model
failure. The block text names each chip and the cause, and BLOCKED.md carries it. `bench_session` takes the chips from
`TT_VISIBLE_DEVICES`; with none named it cannot judge and reports the failure as it did before.

Before a multi-board hardware test (stage 4's 4-chip test) the supervisor also resets the chips it leased, in place and
through gozer. The 4-chip test failed twice with fabric router timeouts on chips that earlier tests had used and passed
after all four were reset. This costs about 42 seconds per board.

When the chips are leased as two separate leases (the coder's lease and a further lease), the order of the two resets matters
(issue 26). On 2026-11-03, with a 1x4 mesh opened on the 1-D fabric with strict init after a fresh lease, resetting the lease
whose chips have the lowest PCI address last failed 0 of 12 trials, one lease on all four chips with one reset failed 0 of 11,
and resetting that lease first failed 6 of 12 with `Fabric Router Sync: Timeout after 10000 ms on Device 0`. The supervisor
therefore resets the lease whose chips have the lowest PCI address last: on the retry after a startup failure, and once more
after the park when the further lease has the lower address. The ledger records which key ordered the resets
(`test chips reset order`: `pci_address`, or `device_index` when a lease carries no usable address).

On this box the trials fit three keys equally: the lowest device index, the lowest PCI address, and the higher board serial
first. The rule uses the PCI address because it follows the physical slot, and a device index is a position the driver assigns
in probe order. No reboot and no second box has been tried. Stable names for boards and chips are the longer-term fix
([tt-gozer issue 4](https://github.com/tsingletaryTT/tt-gozer/issues/4)). A hang while loading a warm tensor cache after a
passing fabric start (seen on 2026-10-18) is a separate finding that this does not address.

### 5.5b Freeing disk with `--prune-caches`

A full disk is the stop that most often needed a person. `tt-orchard bringup MODEL --prune-caches` clears it when the
disk check is the only block and removing tensor caches can cover the shortfall: it removes the oldest caches that no
unfinished run uses (the same ones `tt-orchard caches --prune` would offer), just enough to fit, says each one, and
checks again. It never removes the shared kernel cache, a cache an unfinished run names, or anything outside the cache
root. When the unused caches together cannot cover the shortfall it removes nothing. A shortfall on a hub disk that the
caches do not share is not touched. With `--dry-run` it only says what it would remove. Deleting is opt-in: without the
flag the run is refused as before. A removed cache is rebuilt by the next test that needs it (about 20 minutes).

### 5.5c The graft trial (a drafter for a model that ships none)

The nearest bundle's speculative drafter needs an `mtp.*` head in the served weights. A fine-tune that ships none is served
with the drafter off and sampling on the host. When stage 0 finds that the model has no `mtp.*` tensors and the nearest model has
a head that fits (`graft_candidate` in `delta.json`: the tensors are BF16, in one shard, and their width matches the model's
hidden size), stage 2 tries the graft once, after the safe configuration has passed its gate. One more hardware test, under the same
lease rules, times the safe configuration, serves the nearest model's head grafted onto the model (`graft_mtp`, in
`stages/2/graft-trial/variant/`, with its own tensor cache) and times that. Both are timed with the same four prompts, three repetitions each,
greedy, one request at a time.

The graft is kept when the variant served, was coherent, agreed with the CPU reference at least as well as stage 2's bar, lost no
more than 0.05 of top-1 agreement against the safe run, and decoded at least 1.25 times as fast (the three values are provisional,
`orchard/defaults.py`). Otherwise the safe configuration stays. A trial that fails, times out or leaves no result does not fail the
stage: the safe result stands and the reason is recorded. The decision is `stages/2/graft-decision.json` and a `graft decision` ledger
entry. Stage 4's configurations, stage 7's package, the card and the stage 8 bundle follow it.

The extra test adds a warm boot of the safe configuration (2 to 4 minutes), a cold boot of the variant (4 to 25 minutes measured for the
Qwen3.8 bundle) and a warm boot of the variant, plus 12 timed requests each. `--no-graft-trial` (on `tt-orchard bringup` and on
`supervisor run`) leaves it out. The variant converts a second tensor cache, so the trial is skipped, with the reason recorded, when the run directory's disk has less than 40 GB free. It is also skipped on a lab run, whose tests do not run on this box's chips. The trial also records the drafter's acceptance rate for each configuration (accepted over drafted tokens), read from the `[dflash2-serve]` session lines the server writes to its log while the timed prompts run. It is shown on the card and in the stage 8 bundle and does not enter the choice. A configuration with the drafter off, or a server that writes no such line, has no number and the card and bundle say it was not measured.

### 5.5d The sampling choice (issue 107)

A fast decoding path can be greedy only. The Qwen3.8 DFlash2 bundle with its drafter on accepts a request with temperature above 0 and
samples only its first token (60 tokens/s on 2 chips). With the drafter off and host sampling it samples correctly (18 tokens/s). Which is
right depends on what the model is for, so stage 2 decides from files and a measurement. The design is
`docs/superpowers/specs/2026-10-27-sampling-choice-design.md`.

Whether sampling is needed comes from, in order: `--sampling needed` or `--sampling not-needed`; a warning against greedy decoding in the
model card (stage 0 records the quoted line); the model's own `generation_config.json` setting `do_sample`, a temperature above 0, a top-p
below 1 or a top-k above 0 (the nearest model's copy that staging adds does not count); the card's recommended settings. With none of
these, sampling is not needed and the record says no evidence was found.

When sampling is needed, the served configuration has the drafter on and its sampling probe does not show sampling applied, stage 2
runs one more hardware test (`sampling_trial.py`, in `stages/2/sampling-trial/`, with its own tensor cache). It serves the drafter-off
variant and runs the stage 2 check on it, probe included. The variant is chosen when it applies sampling and decodes at least
10 tokens/s (`SAMPLING_MIN_TOKS_PER_S`, a choice taken from one measurement). When no configuration both applies sampling and clears the
floor, the operator's rule applies: a configuration that cannot do what the model is for has no value, however fast it is. The configuration
that applies sampling is chosen even when it is slow and even when a faster one ignores sampling, and the decision is flagged
`sampling-applied-below-floor`. Only when neither applies sampling (or applying is not shown for either) does the faster measured one win, with the
flag `no-variant-serves-purpose`. The probe's `sampled-matches-greedy` verdict is suspected, not confirmed, and is treated like `sampled-ignored`
for the choice; only `sampled-ignored` is worded as ignored sampling. The decision file, the card and the stage 8 bundle say all of this in plain
sentences. A failed trial is not a stage failure.

The graft trial comes first. A grafted drafter is chosen for a model that needs sampling only when its own probe shows sampling applied.
The sampling decision then judges the configuration that is served. The decision is `stages/2/sampling-decision.json` and a
`sampling decision` ledger entry; stage 4's configurations and stage 7's package follow it, and the stage 2 gate recomputes it from the files.

### 5.5f Runaway coder replies, and the stage 2 result the supervisor writes (issues 458 and 456)

On 2026-11-03 two full-port bring-ups on a new model ended in stage 2 on replies that were cut off at `max_tokens`. Each capped reply was one
paragraph repeated about 60 times (15 different lines in 757), in a context of 35,000 tokens and more, under greedy decoding. The retry sent the
same context with the same sampling, so it produced the same loop. What the harness does now:

- **A reply that is cut off is its own record.** The ledger notice `reply cut off at max_tokens` carries `reply_capped`, whether the text was a
  repetition loop (`repetition`, with the measurement), `capped_in_step`, `capped_in_stage` and the retry sampling that was used. The narrator
  says "a repetition loop" and counts the stage's capped replies. A loop is text of at least 8,000 characters that compresses (zlib) to under
  0.06 of its size, or that has 100 or more lines of which at most 20% differ (`orchard/runaway.py`; measured on 389 replies and 750 repository files).
- **The request after a capped reply is different.** It uses the tier's retry profile (above): not greedy, a lower cap, a small frequency penalty.
  A loop gets a nudge that says so ("do not analyse further, run one command"). Normal requests are unchanged.
- **After two capped replies in a row the step starts again** from the task and the list of files on disk, once per step
  (`AGENT_RESTARTS_ON_CAPS`). The ledger decision `context restarted after capped replies` records it. A further two end the step, and the error
  detail says how many capped replies were repetition loops and that the coder's replies are the likely cause. The fresh context also carries the
  supervisor's own instructions to the step (gate feedback, a wrap-up request, watchdog nudges: at most four, each cut to 8,000 characters, the oldest
  nudge dropped first), so the step is not sent back to a task it was told to change. The log row after a restart holds the replacement conversation,
  and every row records the sampling of the request that was served (`request`).
- **A reply cut off inside a tool call's arguments goes through the same recovery.** The call does not run and does not stay in the conversation
  without an answer; a complete call in the same reply still runs. The cap is counted, the next request uses the retry profile, and the narrator
  says the call was cut off and not run (it used to print `writes ? (0 characters)`).
- **A file the agent writes is bounded.** `write_file` refuses a file over 400,000 bytes or 6,000 lines, or over 20,000 characters that compress
  to under 0.04 (stricter than for a reply, because refusing a file costs a rewrite), and leaves the old file as it was. A shell command that makes a
  file under `stages/<n>/port/` fail the same test has it put back to the last version the guard accepted (or removed, when it is new), and the
  command's output says so. The guard works only through directory descriptors beneath the real port directory (`orchard/port_guard.py`): a `port`
  that is a link is reported and nothing under it is read or changed, a link inside it is never followed, a file or directory swapped after the scan is
  not followed or trusted, and the scan is bounded (2,000 entries, 200 files, four levels). The guard's memory is bounded across the commands of a
  step: after a complete scan it forgets files that are gone, the backups together stay under 32 MiB (the oldest are evicted first), and the stamp
  table holds at most 10,000 entries. A file whose backup was evicted is never put back to a wrong version and never removed: if it becomes
  unacceptable the agent is told its previous version was not kept.
- **Stage 2 of a full port: the supervisor writes `result.json`** when the hardware test passed and the check's record is complete
  (`orchard/full_port_result.py`). Every field is the record's or computed from its ids exactly as the gate does (`top1_agreement` is recomputed, not
  copied). `coherent` is the only judgement: the supervisor answers it with a stated floor that checks form (printable text, mostly words, no word holding more
  than a quarter of the text) and the file says so. The supervisor then runs the gate's own check on what it wrote. A failed test, a missing record, text
  below the floor, or a result the check refuses leaves the finish step to the agent, as before (the derived file is deleted first). In a rehearsal
  run (`--full-port-rehearsal`) unreadable text is written as `coherent: false`, which the gate waives. Ledger: `result derived by the supervisor`
  or `result not derived by the supervisor` with the reason.
### 5.5e Port repair rounds (issue 420)

The port check of a full-port stage 2 can fail in seconds on a mistake that its failure text names: a weight key the checkpoint does not
have, a missing import, an id counted from zero that the config counts from one. Before this option the stage ended at the first failed test,
and the next attempt started again from a fresh prepare step. With it the coder gets up to `--port-repair-rounds` rounds (default 3) in the same attempt.

A failed test earns a round when the supervisor's own record of it shows a failure of the port. The check prints a structured line after
its `FAILED:` text (`PORT_CHECK_FAILURE {"kind": ..., "op": ...}`); kind `port` is a port that raised an error, did not answer, returned a bad id or
has the wrong files, and kind `setup` is the run around the port (no leased chip, a stage 1 file that does not read). The test must have exited with
code 2 without timing out, and its output file must match the sha256 in the test record. Only a line that starts with the token counts: the port's own
output carries the prefix `port| `.

A device that cannot be opened is kind `setup` too: the worker's `init` reply carries `"kind": "setup"` when `open_device` or `open_mesh_device` raises, and no
edit to the port can fix that. An import error in the port module at `init` stays kind `port`.

Each round, in order:

1. The decision `port repair round` (`round`, `of`, `op`, `failure`) goes into the ledger, before anything runs. A restart counts the round.
2. A repair step runs on the coder's tier with the round number and the end of the check's output. The coder may edit only `stages/2/port/`.
3. The supervisor checks that `test-result.json` and `evidence/hw-test-output.txt` are the files it wrote. A change to either fails the attempt (the
   ledger decision `port repair refused`). The check's template, config and `hw_test.json` are put back as shipped, and results written during the
   step are set aside.
4. A port directory that is the same as before ends the rounds (`port repair rounds ended`, reason `unchanged`): the same files would fail the same
   way, so no test runs.
5. The failed output is kept as `evidence/port-repair-round-<k>-output.txt` (its hash is in the ledger), and the same check runs again under a lease,
   as any hardware test does. The supervisor writes the new record, and the ledger holds a hash for each.

The failure text that reaches the ledger and the repair prompt is cleaned as a whole before any cut: home paths, URL user information and token-shaped
words are removed, then the failure line is cut to 300 characters. After each hardware test the supervisor records the digest of the port directory it ran
against (the decision `port repair tested`). A kill after a repair edit and before its rerun leaves the edited port beside the old failed record; the
resumed attempt sees that the directory differs from the tested digest and runs the test for that edit before it starts another repair or calls the port
unchanged. This holds on the last round too: an escalated attempt that was killed after its last round's edit keeps its stage directory and tests the edit.
Just before a rerun the supervisor writes the decision `port repair rerun started` (`round`, and `record`, the seal of the failed test's record). The test
opens its output file fresh, so from then until the new record is written the old record's hash no longer matches the output. A resume that finds a started
rerun with no `port repair tested` after it trusts the ledger: if the record is still the sealed one it tests the edit again, and if a new record was written
it only writes the missing `tested` entry. A resume does not copy a rerun's cut-short output over the copy of what the repair step was shown. The round loop
has a bound of `2 * rounds + 2` passes and ends with the reason `did not settle` and a failed attempt if it ever reaches it.

After the last round (reason `spent`) or when a round passes, the stage goes on as before: the finish step, the gate, and on a failure a fresh attempt. A
count of rounds belongs to one attempt. A resume of the same attempt keeps it, an escalated attempt starts its own, and a resume of an escalated
attempt that still has rounds goes on in its stage directory. The stage's wall time and its budget run through every round. Each round takes the
lease again, so a board that the coder holds is parked and restored around each test, as it is for any hardware test.
### 5.5f Runaway coder replies, and the stage 2 result the supervisor writes (issues 458 and 456)

On 2026-11-03 two full-port bring-ups on a new model ended in stage 2 on replies that were cut off at `max_tokens`. Each capped reply was one
paragraph repeated about 60 times (15 different lines in 757), in a context of 35,000 tokens and more, under greedy decoding. The retry sent the
same context with the same sampling, so it produced the same loop. What the harness does now:

- **A reply that is cut off is its own record.** The ledger notice `reply cut off at max_tokens` carries `reply_capped`, whether the text was a
  repetition loop (`repetition`, with the measurement), `capped_in_step`, `capped_in_stage` and the retry sampling that was used. The narrator
  says "a repetition loop" and counts the stage's capped replies. A loop is text of at least 8,000 characters that compresses (zlib) to under
  0.06 of its size, or that has 100 or more lines of which at most 20% differ (`orchard/runaway.py`; measured on 389 replies and 750 repository files).
- **The request after a capped reply is different.** It uses the tier's retry profile (above): not greedy, a lower cap, a small frequency penalty.
  A loop gets a nudge that says so ("do not analyse further, run one command"). Normal requests are unchanged.
- **After two capped replies in a row the step starts again** from the task and the list of files on disk, once per step
  (`AGENT_RESTARTS_ON_CAPS`). The ledger decision `context restarted after capped replies` records it. A further two end the step, and the error
  detail says how many capped replies were repetition loops and that the coder's replies are the likely cause. The fresh context also carries the
  supervisor's own instructions to the step (gate feedback, a wrap-up request, watchdog nudges: at most four, each cut to 8,000 characters, the oldest
  nudge dropped first), so the step is not sent back to a task it was told to change. The log row after a restart holds the replacement conversation,
  and every row records the sampling of the request that was served (`request`).
- **A reply cut off inside a tool call's arguments goes through the same recovery.** The call does not run and does not stay in the conversation
  without an answer; a complete call in the same reply still runs. The cap is counted, the next request uses the retry profile, and the narrator
  says the call was cut off and not run (it used to print `writes ? (0 characters)`).
- **A file the agent writes is bounded.** `write_file` refuses a file over 400,000 bytes or 6,000 lines, or over 20,000 characters that compress
  to under 0.04 (stricter than for a reply, because refusing a file costs a rewrite), and leaves the old file as it was. A shell command that makes a
  file under `stages/<n>/port/` fail the same test has it put back to the last version the guard accepted (or removed, when it is new), and the
  command's output says so. The guard works only through directory descriptors beneath the real port directory (`orchard/port_guard.py`): a `port`
  that is a link is reported and nothing under it is read or changed, a link inside it is never followed, a file or directory swapped after the scan is
  not followed or trusted, and the scan is bounded (2,000 entries, 200 files, four levels). The guard's memory is bounded across the commands of a
  step: after a complete scan it forgets files that are gone, the backups together stay under 32 MiB (the oldest are evicted first), and the stamp
  table holds at most 10,000 entries. A file whose backup was evicted is never put back to a wrong version and never removed: if it becomes
  unacceptable the agent is told its previous version was not kept.
- **Stage 2 of a full port: the supervisor writes `result.json`** when the hardware test passed and the check's record is complete
  (`orchard/full_port_result.py`). Every field is the record's or computed from its ids exactly as the gate does (`top1_agreement` is recomputed, not
  copied). `coherent` is the only judgement: the supervisor answers it with a stated floor that checks form (printable text, mostly words, no word holding more
  than a quarter of the text) and the file says so. The supervisor then runs the gate's own check on what it wrote. A failed test, a missing record, text
  below the floor, or a result the check refuses leaves the finish step to the agent, as before (the derived file is deleted first). In a rehearsal
  run (`--full-port-rehearsal`) unreadable text is written as `coherent: false`, which the gate waives. Ledger: `result derived by the supervisor`
  or `result not derived by the supervisor` with the reason.

### 5.6 The credentials preflight

Agent shells run as your user. The supervisor gives them an environment with no tokens and a home
directory inside the run, but code an agent runs can still read any file your user can read. So
before it starts, the supervisor looks for these files in your home directory:
`.cache/huggingface/token`, `.config/gh/hosts.yml`, `.netrc`, `.docker/config.json`, and SSH
private keys (`.ssh/id_*` without `.pub`). It checks only that they exist. If any exist, it
refuses to start (exit 2) and names them.

`tt-orchard bringup` accepts them by default: the preflight shows a warning that names the files, and
the ledger records that the risk was accepted. Agent shells run as your user, so code an agent runs can
read those files. To block the run instead, pass `--refuse-credentials-visible`, or move the files aside
for the run and put them back afterwards. The supervisor's own `run` command still refuses until you pass
`--accept-credentials-visible`. The check does not look inside `HF_HOME` or other places, so check those
yourself.

### 5.7 What the command runner does not stop

Every agent command goes through `orchard/runner.py`. It reads a small subset of shell and refuses
the rest. It refuses publish, push and upload commands, chip resets, gozer commands that take or
release leases, docker and tt-model commands that start or stop servers, `kill`, `ssh`, curl and
wget requests that send data, changes to the device mask, deletion outside the run directory, and a
search of a whole tree (a recursive `grep`, `rg`, `ag`, `ack`, `fd`, `find`, `ls -R`, `tree`, `du`)
that starts outside the run directory and the read-only places the run names. Those places are the
tt-orchard checkout, the Hugging Face model cache (`<hf home>/hub`, which leaves out the token that
sits in the Hugging Face home), the tt-model install root, the tensor-cache root, each directory the
run names as an input, and the directories listed in `ORCHARD_AGENT_READ_ROOTS` (absolute paths
joined with `:`). The refusal names the path and says where to search. A shell command that holds such a
search ends after 120 seconds, or after `ORCHARD_SEARCH_TIMEOUT_S` seconds when the operator sets it
to a positive number; the step's ledger record lists each search that was ended, with its elapsed time.

It is a best-effort guard. It does **not** stop:

- a single named file outside the run directory (`cat`, `head`, `grep x file`), so a credential file can
  still be read by its path;
- `python3 -c`, `perl -e`, or any script, which can delete files, open a device, upload or signal a
  process;
- `mv`, `cp`, `tee`, `truncate` or `rsync --delete`, which can overwrite any file your user can
  write, the ledger included;
- a direct open of `/dev/tenstorrent/*`. Agent shells get a device mask that matches no chip, but
  that is a request to the runtime, and code can clear it;
- wrappers it does not list, git aliases or hooks in config files, or a denied command run from
  inside a script.

No adversarial search for ways around the runner has been done. The real limits are the user
account the run uses, the lease tool, and not giving the agents credentials.

### 5.8 Review the bundle

When the run prints `ready for operator review`, read `stages/8/bundle/`:

1. `RISKS.md` first: every `TODO` number (including what the package cards list under Not
   measured), every stage 0 hazard with a `Dealt with:` line, the numbers that rest on thin
   evidence, and the license. `Dealt with: Not shown` means the run's files cannot show it.
2. `RESULTS.md`: each number has a label (`measured` or `TODO`) and an evidence path. Open the
   evidence for the numbers you rely on. A gate checks that the files exist and have the right
   shape. It cannot tell whether a claim is true.
3. The agent transcripts under `stages/<n>/log/`. On the first run an agent wrote that its findings
   matched a reference file it had never opened. Check that each claim of a check matches a
   command that ran.
4. `PUBLISH_COMMANDS.txt`: the commands you would run to package and publish, as text. The harness
   never runs them. You decide whether to run them, whether the result is private or public, and
   whether it is listed anywhere.
5. `package/`, when stage 7 staged a package: a copy of each package folder, its record
   (`package.json`), its publish commands and each package's card (`<name>-README.md`). Read each
   card before you run a publish command. The gate checks the card's license and that each number
   names its evidence. It cannot tell whether the prose is true. A publish line for a package
   whose boot check did not run is commented out. `card.md` collects the package cards in one
   file.

`bundle/ledger.jsonl` holds absolute paths from your machine. It is your record and is not for
publishing. The supervisor scrubs the other bundle files for the hostname, tokens and home paths,
and a hit blocks the bundle. The scrub does not find a hostname written another way, a token
format it does not know, or anything inside a binary file.

### 5.9 Run the hardware tests on a lab box

With `--lab HOST`, the supervisor and the coder stay on this box (the brain) and every hardware test
runs on the lab box over ssh. The coder is never parked for a test, so there is no stop, reset and
restart around each one, and the agents keep their chip-tier model. The lab only needs its chips free.

**Choosing the mode.** A run is either `local` (everything on this box; the coder is parked when a test
needs its boards) or `lab`. `config/bringup.toml` says which, and `tt-orchard bringup` passes the lab flags
only in lab mode:

```toml
mode = "lab"                 # or "local" (the default)

[lab]
host = "node4"               # an ssh host with key login
root = "/srv/orchard"        # the same absolute path on both boxes
path = ["~/.local/bin", "~/.tenstorrent-venv/bin"]
test_python = "/srv/orchard/venvs/reference/bin/python"
```

`tt-orchard bringup ORG/NAME --mode local` (or `--mode lab`) overrides the config for one run, and the
command prints the mode it uses. A config with a `[lab]` table must say `mode`, so a lab config never turns
into a one-box run unnoticed; `mode = "local"` keeps the table for `tt-orchard lab setup`. The ledger
records the mode, and a resume in the other mode is refused. Check the lab with
`tt-orchard lab setup --check` before the first run.

How it works: the supervisor copies this checkout to `<lab root>/orchard` on the lab and starts a small
helper there (`python3 -m orchard.lab serve`, in [`orchard/lab.py`](orchard/lab.py)). The helper takes
the lab's gozer leases under its own pid and runs each test as its child, so gozer counts the test as
the lease's work. Before a test, and before its lease is taken, the run directory and the Hugging Face
repos the test reads (the new model and its drafter, never the base model) go to the lab with rsync (to
the same paths; incremental after the first copy). The test's output streams back as it runs, and the
stage directory comes back afterwards, so the finish step, the gates and the ledger read it here. In both
modes every hardware test shares one tt-metal kernel cache, `<cache_root>/kernels` (`TT_METAL_CACHE`), so
a configuration's kernels are compiled once, not once per run.
A test is killed on the lab at its deadline. If the supervisor dies or the connection drops, the helper
stops its tests and gives back every lease the run held. Agents never reach the lab: the command
runner still refuses ssh, scp and rsync in anything an agent runs.

Every path a test touches must have one absolute path on both boxes, so the run lives under a lab
root that exists on each, for example `/srv/orchard`:

```bash
sudo mkdir -p /srv/orchard && sudo chown "$USER" /srv/orchard      # once on the brain and once on the lab
```

and the run's `runs_root`, `cache_root`, `hf_home` and `tt_model_root` sit under it. Stage 7
(`--package-format`) is refused with `--lab` for now: its boot check and install would have to run on
the lab. A stage 4 configuration needs the lab to have that many chips.

**Keep the coder up between lab runs.** Booting the coder is the largest fixed cost of a warm lab run
(about 6.5 minutes of 31). With `keep_up = true` under `[coder]` (lab mode only), a run that ends ready
or blocked with a healthy coder leaves it serving: the supervisor gives up its own lease without a
reset and has gozer adopt the coder's board, so the lease is judged by the container's processes
and outlives the run (`gozer status` shows `orchard:coder-kept`). It writes
`<cache_root>/coder/kept.json`. The next run uses that coder with no boot when it is the same coder
(target, kind, port, profile, image, model and chips), the port lists the model, gozer shows the board
held by it, and its canary answer equals the one it gave when first started. Otherwise the run records
`kept coder not used` with the reason and never stops it. An abort or a signal still stops the coder.
In local mode the setting is ignored, because tests park the coder for its board anyway.

```bash
tt-orchard coder status        # the kept coder, its lease, and whether it serves
tt-orchard coder stop          # stop it and free its chips (asks first; --yes to skip)
```

### 5.9a Kernel environment

```bash
tt-orchard kernel-env --check     # report each step; change nothing; exit 2 if one is missing or failed
tt-orchard kernel-env             # build whatever is missing
```

This builds the tt-lang simulator environment that the kernel probe uses: a tt-lang checkout and a Python
venv with the simulator wheel. It needs no `bringup.toml`, so it can run on a machine that is not set up yet.
The simulator wheel does not ship `diagnostics.py`, so a diagnosed kernel error ends as a
`FileNotFoundError`. The command copies the checkout's file into the venv. This is a local patch of a
vendor package and is labelled as a patch wherever the probe reports tt-lang versions.
An interrupted clone (a `.git` with no HEAD and the right origin) is completed. A clone at another commit is
reported and never reset.

Flags:

With `--check` it also checks what the kernel probe gives the coder (section 5.9d): every reference file must be
readable, and the tt-lang checkout and the installed tt-lang skill must be the latest upstream has. A stale one fails
the check and the line says what to run to update. `--check` keeps its comparison results in memory and writes
nothing.

- `--check`: change nothing. Report each step and exit 2 if one is missing or failed.
- `--src-dir`: where the tt-lang checkout lives (default `~/orchard-src/tt-lang`, or `$ORCHARD_TTLANG_SRC`).
- `--venv-dir`: where the simulator venv lives (default `~/orchard-venvs/ttlang`, or `$ORCHARD_TTLANG_VENV`).
- `--tt-lang-skill-dir`: the installed tt-lang skill (default `~/.claude/skills/ttm-tt-lang`, or `$ORCHARD_TTLANG_SKILL`).
- `--allow-stale-skills`: with `--check`, a stale tt-lang checkout or skill does not fail the check.

#### The hardware venv: the tt-lang pair

The kernel probe's hardware phase and `tt-orchard ttlang-consistency` expect a venv made from the pair that was run on the chip
(`docs/run-logs/2026-10-29-ttlang-pair-chip-check.md`): tt-lang `fec38c6de` (the pin) and tt-metal `0e9d200` (`TT_METAL_REF` in
`orchard/ttlang_pin.py`, which also holds the two wheel sha256 values). Public PyPI stops at 1.1.6, so the wheel comes from the
Tenstorrent S3 index. These steps need no chip until the check at the end:

```
uv venv --python 3.12 <pair-venv>
uv pip install --python <pair-venv>/bin/python \
    --extra-index-url https://pypi.eng.aws.tenstorrent.com/tt-lang/2026-10/ "tt-lang-light==1.1.10.dev20261026"
<pair-venv>/bin/tt-lang-setup-external-tt-metal --tt-metal-dir <host-tt-metal-tree>    # prints exports; apply them
```

`tt-orchard kernel-env --pair` prints these commands from the constants in `orchard/ttlang_pin.py` and then reports what the venv holds, read
through the venv's own python with `importlib.metadata` (no import of `ttl` or `ttnn`, no device). It runs nothing that changes anything unless
`--apply` is given; `--apply` downloads the two wheels, compares their sha256 with the pin before it installs anything, makes the venv with
`uv venv`, installs the checked wheel files and records the setup tool's exports in `<venv>/orchard-pair-exports.sh`. `--check` only reports
the venv and exits 2 when it is missing or is not the pair. `--pair-venv-dir` moves the venv (default `$ORCHARD_PAIR_VENV`, else
`<cache root>/ttlang-pair/venv` with the cache root `$ORCHARD_CACHE_ROOT` or `~/.cache/tt-orchard`), `--pair-download-dir` moves the wheels and
`--tt-metal-dir` names the host tree.

The kernel probe's hardware phase runs in that venv when it exists and has its exports file, with those exports put in front of its python
(`env TT_METAL_HOME=... PYTHONPATH=... LD_LIBRARY_PATH=... python`). `--shared-python` still wins. When the venv is missing the probe warns and runs
on the old shared venv (tt-lang 1.1.6).

`scripts/ttlang_build_info.py` writes `ttl.build_info()` as the JSON that `tt-orchard ttlang-consistency --build-info-file FILE` reads
(`tt_lang_commit`, `tt_metal_commit`, optionally `version` and `tt_metal_tag`). Run it inside the pair venv under a gozer lease, since the call
opens the runtime. With the file the `hardware tree` row compares the two commits with the pin; without it the row is a todo.

Compare the downloaded wheels' sha256 with `WHEEL_SHA256` in `orchard/ttlang_pin.py`. The setup command points the venv at the host
tree's `ttnn` (v0.80.0 was used) through `TT_METAL_HOME`, `PYTHONPATH` and `LD_LIBRARY_PATH`. The light wheel does not ship `safetensors`,
which the Granite port needs: put a directory that links to another venv's `safetensors` at the end of `PYTHONPATH`, so the pair venv stays
unchanged. Under a gozer lease, `ttl.build_info()` should print tt-lang `fec38c6de...` and tt-metal `0e9d200db976...`; the consistency check's
`hardware tree` row compares those two commits with the pin when a caller passes the build info in (`build_info=` of
`ttlang_consistency.check`), and is a todo without it, because `ttl.build_info()` opens the runtime.

Known limits of the pair:

- Inside a thread, `ttl.grid_size` returns a symbolic value. `-(-x // g)` as a loop bound fails to compile with
  `'UnaryMinusOp' object has no attribute 'type'`; `(x + g - 1) // g` compiles. The simulator accepts both. The kernel-writing guidance the coder
  reads states this rule.
- The light wheel's own `tt-lang-sim` cannot find `atom_rules.py` (`could not locate atom_rules.py`). Run kernels in the simulator with the pinned
  simulator venv from `tt-orchard kernel-env`.
- One board, one seed and 20 kernels were tried. The probe's softmax, center, silu_mul and tile-scan specs were not.

### 5.9a Residency estimate

```bash
tt-orchard residency /path/to/model-snapshot --chips 2 4        # a local snapshot directory
tt-orchard residency owner/name --revision main --json          # a repo id: headers only, over the network
tt-orchard residency DIR --dram-gib 32 --kv-gib 4 --policy routed_experts=bfp8
```

The command reads the header of each `.safetensors` file (an 8-byte length and a JSON list of tensor dtypes, shapes and byte
ranges; for a repo id, `huggingface_hub.get_safetensors_metadata`). It never reads tensor data. It groups tensors into embedding,
attention, gdn, dense_mlp, routed_experts, shared_experts, ngram_ple, vision, mtp and norms_other, applies a quantization policy per
category (bf16, bfp8, bfp4, or `host` for a category that stays in host memory, the n-gram table in the default policy), and
prints the weights per chip for 1, 2, 4 and 8 chips (and any count given with `--chips`), the smallest chip count that fits, and
the free disk and host RAM a first boot needs. The exit status is 1 when none of the `--chips` counts holds the model. The inputs are `--dram-gib`, `--reserve-gib` (per chip), `--kv-gib` (whole model), `--policy CATEGORY=DTYPE`, `--revision` and `--json`.

Every figure is labeled. `measured` figures come from the headers. `estimated` figures are arithmetic on them. DRAM per chip, the
per-chip reserve, the KV budget and the default policy are choices in `orchard/defaults.py` and `orchard/residency.py`, and the output
lists each with its source (`caller` or `default (choice)`). No allocator reading backs them. The record's `not_measured` list says what
a live reading would replace.

Next to the policy it uses, the record lists the whole model at each of bf16, bfp8 and bfp4 (`estimated.precision_options`): the bytes on
the chips and the chips that needs. A refusal names these, so it says which precision would fit ("the highest listed precision that fits is
bfp8, which needs 3 chips") or that none does ("the model does not fit this box at any listed precision"). A model with routed experts is
marked (`estimated.mixture_of_experts`): under the default policy every expert stays resident on the chips, so the chip count follows all the
experts, and under `--policy routed_experts=host` the mark says `placement: host`, the experts take no chip memory and the text puts them in host
memory. Only a few run for a token. The number of experts per token is in `config.json`, which the estimate does not read, because the headers do not hold it.

For a repository too large to read header by header, `tt-orchard residency owner/name --totals-only --chips 4` makes one Hub call for the
parameter counts by dtype and prints a lower bound for each precision. It never reads a header, a tensor name or a shape, so it counts every
floating-point parameter at the smaller of the bytes it is stored with and the bytes the precision gives (a weight is converted to the
precision and a vector keeps its stored bytes, so an FP8 vector stays at one byte under bf16), and every integer dtype (a packed MXFP4, NVFP4 or
GPTQ repository) at the bytes it stores. The real total is at least the bound. The device figure is lower for a model whose default policy keeps an n-gram or
per-layer table in host memory, and totals cannot show a table. `deep-principle/Hydrogen-1.0` (753.3 billion parameters, 1,506.7 GB in
bf16) needs at least 49 chips at bf16, 26 at bfp8 and 14 at bfp4 under the default assumptions, so it does not fit a four-chip box at any
listed precision, provided no host-resident table is among the counts. Preflight reads the same counts from the Hub answer it already fetches and adds a `fit` row after the gozer row. To learn whether a host-resident table is among the counts it also reads the model's
`config.json` (at most 1 MiB) and the tensor names of its weight index `model.safetensors.index.json` (at most 16 MiB), each in one request at
the revision the counts describe, with no token. The config is searched for keys that name such a table (`ngram_*`, `ple_*`, `per_layer`) and the
names are checked with the rule stage 0 uses for the `ngram_ple` category. The row blocks with code `model-does-not-fit` only when placement is
established: both files were read and name no table, even bfp4 needs more chips than the box has, and the run does not use a local snapshot of
another revision than the counts describe. Otherwise the row is a warning that carries the same numbers, and stage 0 reads the tensor
names of the snapshot it has and decides. That covers a table named by either file, a config or an index that could not be read (a gated
repository answers 401 to a request with no token, and a single-file model has no index), and a local snapshot of an older revision. So the row
for `deep-principle/Hydrogen-1.0`, a gated repository, is a warning, and `tt-orchard residency deep-principle/Hydrogen-1.0 --totals-only` is
what prints the refusal numbers. A lab run skips the row, because its tests run on another box.

Before a full-port stage 2 the supervisor also compares the record's first-boot figures with this machine. Two of them block: the download of
the checkpoint against the free disk under the cache root (block code `disk-full`), because a download needs the disk whatever the port does,
and the host RAM available (`model-does-not-fit`; the conversion's in-flight part is the largest numbered block of the checkpoint, found from the tensor names (`layers.N`, or the first numbered path component that repeats, such as `h.N` or `blocks.N`), and a tensor with no numbered block is a unit on its own: the record says which in `first_boot.conversion_grouping`, and the block text repeats it). The third, the converted-weight cache, is a ledger notice (`the converted-weight cache may
not fit`): a port's `load(model_dir, mesh_device)` may convert straight onto the chips and write no cache (`scripts/minicpm3/chip_model.py`
does), and the check runs before stage 2 has written the port. `residency.machine_check(..., cache_declared=True)` gives the block back for a
caller that knows the port writes a cache. Each figure is the record's estimate against a reading of `/proc/meminfo` and the filesystem. A reading that cannot be taken is no claim (a MemAvailable of zero is a reading, and a cache root that does
not exist yet is measured at its nearest existing parent), and a lab run skips the check because the first boot happens on the lab. The check
applies to the full-port stage 2 only: a scoring port loads a tokenizer and checks a server that is already running, so it converts nothing. It
applies to an attempt that runs the hardware test (a first attempt, a resume before the test ended, a retry that reruns a failed test). A resume
after the test ended only reads its result, converts and downloads nothing, and is not held to it, because the converted cache may already fill
the disk; it counts as such only when the supervisor recorded the `test-result.json` marker (`stages.marker_state`, the check `open_stage_dir`
uses), because a marker the supervisor did not record is moved aside and the hardware phase runs again. The chip counts are checked on every attempt.

When the weights per chip fit one chip with the stated reserve and KV budget (the one-chip row), the output adds a data-parallel line and the
record gets `estimated.data_parallel`: the number of copies the configured chips can hold (one per chip), the chips that gives a copy each, and
a note that this is replication with no collective operations. The configured chips are the box's when stage 0 knows it, else the largest
`--chips` value. Each copy carries the whole KV budget on its own chip. The line promises no throughput: it says measured scaling is needed and
cites the one measured example, which is the author's figure for `raahemnabeel/qwen3-reranker-4b` (21.7, 42.0 and 83.0 pairs/s on a p150, a p300
and a p300x2 with four clients, measured on p300c dies). A model that does not fit one chip reports `data parallel: not available`. The host RAM
and disk figures stay those of one copy.

Stage 0 of a run writes the same record to `stages/0/residency.json` and adds a `residency estimate` evidence entry to the ledger.
When a model fits one chip and the run's required chip counts (`--required-chips`) ask for more than one chip, the record gets a
`fits_one_chip_but_sharded` hazard. The required counts do not prove tensor parallel (a data-parallel run needs them too), so the note says "if the port shards the model" and the record names its `basis`. It is a note: nothing is blocked.
A model that needs more chips than the box has gets a `model_does_not_fit_box` hazard in that record. Before a full-port stage 2 the
supervisor reads the record and, when the box (or stage 2's one-board lease, which is where the port check runs) has fewer chips
than the estimate needs, blocks with the numbers (block code `model-does-not-fit`) and starts no prepare step. The generic stage 2
only records the estimate. A checkpoint whose `model.safetensors.index.json` names a shard or tensor that is missing is refused as
incomplete.

#### Stack freshness at stage 0

Stage 0 writes `stages/0/stack-pins.json` before its agent starts (`orchard/stack_pins.py`, from tenstorrent/skills PR 44). It compares
four parts with upstream and uses the states of the skills check (`current`, `behind` with a count, `ahead`, `differs`, `unknown`). A
checkout is compared only when its origin is the project it should be (case-insensitive); another origin (a fork, an unrelated clone) makes the
part `unknown`.

- the tt-metal checkout (`tenstorrent/tt-metal`) against upstream main (`$ORCHARD_TT_METAL_DIR`, else `tt-metal` under the run's operator home, `--operator-home`);
- the TT vLLM plugin checkout (`tenstorrent/vllm-tt-plugin`) against its upstream branch (`$ORCHARD_TT_VLLM_DIR`, branch `$ORCHARD_TT_VLLM_BRANCH`, default `main`);
- each tenstorrent/skills clone named with `--skills-dir`, against upstream main;
- the `transformers` installed in the reference interpreter (the run's `reference_python` input, else `$ORCHARD_REFERENCE_PYTHON`, as an absolute
  path) against the checkpoint's `transformers_version` (the run's `model` input, its `config.json`) and the table `KNOWN_MINIMUMS` in
  `orchard/stack_pins.py`, and whether that `transformers` has each class the checkpoint's `architectures` names (up to 64; an entry that is not
  a plain class name, or more than 64, is an unchecked finding and never `ok`), looked up the way the stage 1 reference loader does (the top
  level, then `transformers.models.<model_type>.modeling_<model_type>`). Versions are compared in PEP 440 order (dev, a, b, rc, the release,
  post); a form the check does not know is reported as not compared. A checkpoint whose config names `model_type` `qwen4_exp` (or the flat `qwen4_exp_text`) needs
  `transformers` 5.19.0 or later for `Qwen4ExpForCausalLM`. Transformers 5.26.0.dev0 (the `main` branch, 2026-12-03) has native `qwen4` and `qwen4_moe` classes (PR 51678); no release has them yet. Pull request 905 (open when this was written) adds minimums for the four native Qwen4 types at 5.26.0.dev0.

The interpreter is asked with a fixed script that imports `transformers` only. The probe does not load files an agent can write: it sets
`PYTHONNOUSERSITE=1`, starts in an empty temporary directory, and drops relative, current-directory and run-directory `PYTHONPATH` entries. It
therefore can differ from the reference step; every record lists what it cannot match under `probe_limits` (a user-site install, `LD_LIBRARY_PATH`
and other import settings, the interpreter stage 1 or a text-runtime reference selects, and the inputs of a resumed stage).

The record is always written. A checkout more than 7 days behind, a `transformers` below the minimum, a `transformers` that cannot be imported
and a missing architecture class are critical findings with a named reason. By default they are recorded as `would_block` advisories, with
the reasons, in the file, in the ledger entry and in the run narration. With `ORCHARD_STACK_PINS_BLOCK=1`, a critical finding of a new run
blocks stage 0 with those reasons (block code `stack-stale`, which `bringup` does not retry by itself, because a retry would be a resume).
Running the command again is a resume (as is a second attempt at stage 0): the same findings are advisories and the stage goes on. An upstream
that cannot be reached, a part nobody named, a `differs` result and a gap whose age could not be told are advisories in every mode. Nothing in
the record counts an unmade comparison as current. `ORCHARD_STACK_PINS_OFFLINE=1` makes no network call (every upstream part is then
`unknown`). The supervisor adds a `stack pins` evidence entry with the file's sha256, and the stage 0 gate reads the file through `safeio` and
accepts only the file that hash names. The supervisor removes an earlier attempt's record before it writes a new one, and a record that cannot be
written blocks the stage. No URL, user information or token is copied into the record, and home directories are shown as `~` or `<home>` (an
update hint that names `<home>` says what to replace). The check changes nothing: it does not pull, install or upgrade.

### 5.9b Op inventory

```bash
tt-orchard inventory /path/to/model-dir      # trace the model's reference code, write ops-inventory/
tt-orchard inventory refresh-ttnn            # record ttnn's op names; takes a one-chip gozer lease
tt-orchard inventory verify-candidates --inventory ops-inventory/   # test the proposed ttnn names on the ttsim simulator, no chip
```

`inventory DIR` traces the model's reference code on the meta device with torch (2 layers by default) and
lists the ops it uses. Each op gets a status. `mapped` means the mapping table names a ttnn op and the
recorded dump for the installed ttnn contains that name. It is a name match and does not say the op
supports the model's shape, dtype or layout. `composable` means a decomposition exists whose leaves are all
`mapped`. `unmapped` means neither. `ignored` marks metadata-only ops. `unchecked` means no dump exists for the
installed ttnn version, so nothing is claimed.

`host` marks an op that runs on the host by design, such as a constant built once, the preparation of an input, or a
lookup in a table too big for the device. It makes no ttnn claim, so it holds with or without a dump. The table is
`orchard/data/op_notes.json`: each entry has a `reason` and the `evidence` for it, and `"host": true` makes the op `host`.
An entry without `host` adds a note to an op of any status (why an op is `composable`, or why an expert-loop op stays
`unmapped`). The loader (`load_notes`) refuses an entry that lacks a reason or evidence, has an unknown key, or has a
`host` that is not true or false. A table row, a decomposition, a verified mapping and `ignored` all take precedence
over `host`. The report lists the notes under the op table. Nothing times the host path.

Two more statuses are guesses and never count as `mapped`. `candidate` means the table has no row for the op, but
`orchard/opvariants.py` found up to three ttnn names in the dump that might do the job, each with the reason it was
proposed (`normalised-equal`, `synonym`, `token-subset`, `near` or `affix`; tables in `orchard/data/op_variants.json`).
`verified` means `verify-candidates` ran the ttnn op on the ttsim simulator against a torch reference and it agreed
(`orchard/data/verified_mappings.json`). A person still adds the table row that makes an op `mapped`.

A trace also carries an ordered op list. `orchard/oppatterns.py` finds groups that one ttnn op does at once (RMSNorm,
LayerNorm, SiLU gate multiply, an unfused attention, the Hugging Face rotary embedding, and the reference expert loop
of a routed-expert module, `moe_experts`, which maps to `experimental.moe_compute`). They are listed apart under
`patterns` with the status `pattern` (`pattern-verified` after the simulator check), and only when the ttnn op is in
the dump. The ops inside a group keep their own statuses. A group can carry a note: `moe_experts` says that the
probe did not run `moe_compute` and that a check needs 4 dies and routing at 512 experts, top 10.

`refresh-ttnn` imports ttnn, which opens the device, so it runs under a one-chip gozer lease and writes
`orchard/data/ttnn_ops-<version>.json`. Run it once per ttnn version. The supervisor never runs it.

- `verify-candidates` starts the operator's simulator image (`ttsim-blackhole-space:local`) with no network and no chip,
  builds one small tile-aligned tensor per candidate from the traced shape, and compares the ttnn op with torch by PCC
  (at least 0.99), relative L2 (at most 0.05) and slope (0.95 to 1.05); integer and mask ops must be equal. Three controls
  run every time (one right op, two wrong ops); if one misbehaves no result of the run is believed. The check is one shape,
  one seed and the image's own ttnn wheel (named in the output). It is not a run on hardware. It writes
  `verify-candidates.json`, `verify-candidates.md` (with rows to paste into `aten_to_ttnn.json`) and
  `verified-mappings.json`. Pairs the script has no torch reference for are reported `not-tested`.
- The words `refresh-ttnn` and `verify-candidates` are reserved. To trace a directory with such a name, pass it as `./refresh-ttnn`.
- The dump is written into the package's own `orchard/data` directory, which must be writable (an editable checkout is).
- Counts are per static node of the traced graph, so a loop body that runs many times counts once. The report
  scales in-layer ops by the layers in the config over the layers traced, and says when it cannot scale.
- The trace follows higher-order-op bodies. Python-level nodes such as `getitem` stay out of the op list and appear under
  `python_nodes`; wrappers appear under `higher_order_nodes` (they count nodes).
- The mapping table is a name match. `rsub` is exact only for alpha=1, and `conv1d` takes prepared weights.
- If gozer queues the lease (exit 10), the command says so and exits 2. Run `gozer wait <ticket>` or retry.
- Names that raised when ttnn was inspected are listed under `skipped` in the dump file.

Flags:

- `--python`: interpreter with torch and transformers (default `$ORCHARD_REFERENCE_PYTHON`, then `reference_python` in `bringup.toml`).
- `--ttnn-python`: interpreter whose installed ttnn version is read, and that `refresh-ttnn` runs (default `~/.tenstorrent-venv/bin/python`).
- `--against`: an `ops-inventory.json` of a nearest model, to mark the ops both models use.
- `--layers`: layers to trace (default 2).
- `--seq`: sequence length to trace (default 8).
- `--class`: the transformers class to trace, when it is not the first architecture in `config.json`.
- `--stub-data-dependent`: replace a module `torch.export` cannot trace (the Qwen4-style sparse attention indexer) with a static stand-in that keeps its ops. The result lists each replaced module under `stubbed`. The stand-in ignores which positions each query can see, so its ops are a guide and its graph is not the real graph.
- `--out`: output directory (default `./ops-inventory`; `./verify-candidates` for `verify-candidates`).
- `--simulator`: for `refresh-ttnn`, the ttsim library (for example `libttsim_bh.so` from the simulator image, with its
  `soc_descriptor.yaml` beside it). The names are listed against it and no gozer lease is taken, because the script
  opens no device. The dump for ttnn 0.80.0 was made this way.
- `--inventory`: for `verify-candidates`, an `ops-inventory.json` or the directory that holds it.
- `--image`: for `verify-candidates`, the simulator image (default `ttsim-blackhole-space:local`).
- `--max-ops`: for `verify-candidates`, the most candidate pairs to run (default 40).
- `--timeout`: for `verify-candidates`, seconds before the container is stopped (default 900).
- `--record`: for `verify-candidates`, also merge the verified entries into `orchard/data/verified_mappings.json`.

### 5.9c Kernel probe

```bash
tt-orchard kernel-probe --op add --endpoint http://127.0.0.1:8011/v1 --model <coder model id>
tt-orchard kernel-probe --op rmsnorm --attempts 5 --phase hw      # coder from the tier config; then one chip
```

The kernel probe measures whether the local coder can write a working tt-lang kernel for one op. Each attempt is a
fresh conversation in `<out>/<op>/attempt-<n>/`. The agent writes `kernel.py` and may run the kernel check as often as
it likes. The ops are `add` (a calibration op whose working kernel is upstream's example), `silu_mul`, `rmsnorm`,
`linear_scan`, `center`, `softmax`, `tile_scan` and the ladder ops `mul`, `scale_shift`, `add_row`, `rsqrt` and `row_sum`.

The capability ladder (issue 175) asks for the ops from easy to hard to find where the coder's simulator passes stop:

```bash
tt-orchard kernel-probe --ladder --attempts 10 --temperature 0.7 --seed 2026110100 --phase sim --library none --no-agent-hw
tt-orchard kernel-probe --ladder --report-only --out kernel-probe     # rewrite ladder-report.md from the rung directories
```

The rungs are `add`, `mul`, `scale_shift`, `add_row`, `rsqrt`, `row_sum`, `center`, `rmsnorm` and `linear_scan`
(`--rungs a,b` runs some of them). Each rung is an ordinary probe run in `<out>/<op>/` with the same sampling rules (attempt k
sends the same seed in every rung). After the last rung, `<out>/ladder-report.md` and `.json` hold one row per rung: attempts,
simulator passes, counts of failure classes (`deadlock`, `dataflow_step`, `shape_mismatch`, `numeric`, `tt_lang_error`,
`import_error`, `forbidden_code`, `no_kernel`, `wall_clock`, `other`), the median wall time of a pass, the wall budget and the
seeds, with the settings above the table and the first rung where passes fall to zero. `--wall-s` sets the per-attempt wall
budget (default 1800 s). The rule for sizing a rung's budget, so that an easy rung does not use 1800 s per attempt, is
`size_wall_budget` in `orchard/kernelladder.py`: 4 times the slowest passing pilot attempt, at least 300 s and at most 1800 s;
`--rung-wall op=S,...` sets it per rung. `--max-hours H` with `--rung-expect-s op=S,...` stops the ladder after a rung when the
elapsed time plus the projection for the rungs left is above H hours. A new experiment names a rung and a pass count from this
table in its pre-registration. The ladder flags are `--ladder`, `--rungs`, `--rung-wall`, `--rung-expect-s`, `--max-hours`,
`--report-only` and `--wall-s`.

- It starts no model server. The coder must already answer at its endpoint; starting it is `tt-orchard bringup`'s
  job. For a flag you leave out it uses the tier stage 2 runs on, from the tier config that `bringup.toml`
  names. With a flag missing and no config it refuses and names the two flags. A URL is printed without any
  `user:password@` part.
- It refuses (exit 2) when the simulator environment does not pass `tt-orchard kernel-env --check`, when a
  reference file is missing or the tt-lang sources are not the latest (section 5.9d), and when
  another probe is using the same `--out` directory (it holds a lock on `probe.lock`). The lock goes away when its
  probe ends, however it ends; a `probe.lock` file left after a SIGKILL is harmless.
- The verdict is the probe's own re-check: after the agent ends, the probe runs the shipped check on a copy of
  `kernel.py` made as a regular file of at most 256 KiB, under `<out>/.verdict/<op>-<n>/`. The agent's own `check.json`
  is never believed; when it disagrees, the report marks it `agent_check_untrusted`. Before that re-check, the probe
  stops every process the agent left running (found by the `ORCHARD_RUN_DIR` value each agent process carries), and
  the report counts them. This boundary is best effort against shortcuts and accidents.
- The check needs more than PCC. A static gate on `kernel.py` runs first and reports every violation with a remedy.
  Imports are limited to `ttl`, `ttnn` and `math` (aliases of the three accepted), plus a listed set of names from
  `typing` (such as `Any` and `Optional`) and from `__future__` (such as `annotations`). Forbidden names such as
  `open`, `os` and `sys` are refused as a name, an attribute or an import, also under an alias. There is no
  `import torch` or host code, and the operation is the one top-level `def` decorated with `@ttl.operation`, under any name the gate does not refuse (two such functions are refused). The numeric check then needs PCC, a relative L2 error, a least-squares slope and a max-abs-error bar on
  every input set. A failure is sorted into a category such as `forbidden_code` (the gate refused the file) or
  `harness_error` (a fault in the templates or the environment, including the setup phase).
- The bars and the budget are provisional, and the inputs are synthetic (seeded random values plus a heavy-tailed
  set). The report gives counts and no rates. Temperature 0 (the default) asks the server for greedy decoding.
  Attempts then often repeat each other but are not guaranteed to be identical, so for each op and temperature the
  report counts the distinct kernels and warns when every attempt that wrote a kernel wrote the same one.
- `--phase hw` takes one chip at a time: each hardware run is a `gozer run` that leases exactly one chip. It first
  runs a smoke test (upstream's `eltwise_add.py`). When that passes, it runs each attempt that passed the simulator, and each
  attempt that ended `sim_gap` (see the next item).
  The lease's release resets the chip; the probe never resets one itself. A hardware run that stops making progress
  is stopped by the stall watcher (SIGTERM to the whole process group first, then SIGKILL after a grace period of
  120 s), the probe stops, and the command exits 5 with the report written for what ran. The grace covers gozer's
  lease release, whose chip reset takes about 42 s, so a watcher stop normally ends with the lease released. Only
  when gozer itself had to be killed can the lease be left under a dead process: after the grace, or at once when a
  second interrupt (another Ctrl-C or SIGTERM) arrives during the grace. Then look with `gozer status` and use the
  gozer-gatekeeper skill. The watcher's limits on hardware (60 s with no output and no
  CPU use, 20 repeats of one line) are not measured. For the smoke test and each hardware run the report gives the
  longest quiet stretch and the longest repeat the watcher saw, and a stopped run's first line names the rule
  that stopped it (`backstop`, `stalled` or `repeating`).
- `sim_gap`: the pinned simulator lacks `ttl.raw_element_read` and `ttl.raw_element_write`, which the specification documents
  (the compiler has them). A kernel whose simulator run fails with `AttributeError: '_TTLNamespace' object has no attribute` and
  one of those two names ends `FAIL: sim_gap`, and the check line says it can be judged only on hardware. The list of names is closed:
  a misspelled name stays a `tt_lang_error`. With `--phase hw` the probe runs such a kernel on hardware like any other, from the same
  checked copy and under the same lease and stall watcher, and the report marks its result `hardware only` and says the simulator did not
  check it. A hardware-only pass is never counted as a simulator pass. With `--phase sim` these attempts are listed as not judged.
- Exit 0 means a report was written (`kernel-probe-report.md` and `.json` in the output directory), whatever the
  attempts' results.
- A run that stops early still writes its report from the attempts that finished, with the reason. An exception
  exits 3, Ctrl-C or SIGTERM exits 4, and no hardware run starts after either.
- When a kernel fails the numeric bars, the check prints a `numbers:` line under the `FAIL` line: the first input set that
  fails, how far off the scale is (the least-squares slope, for example "got is about 964x expected"), the PCC, the
  relative L2 error, the largest error beside the size of the expected values, and the two worst places with their
  expected and got values. The first line, and `check.json`, are unchanged. The coder sees the same text.
- Before each attempt the probe measures the coder's decode speed (section 5.9e) and records it in the attempt's
  `attempt.json` as `coder_speed`. The report lists the speed before each attempt. If the coder is slow (three samples in a
  row below half of the best speed seen), the probe stops before that attempt, writes its report and exits 6, and no hardware
  run starts. `--allow-slow-coder` runs anyway. A coder that is busy with another client (`busy`), and a server that
  cannot be measured, do not stop the probe. The attempts that ran while the coder was busy or below its best speed are
  marked in the report as not comparable in turns, wall time and request timeouts.

Flags:

- `--op`: the op to write a kernel for (`add`, `silu_mul`, `rmsnorm`, `linear_scan`, `center`, `softmax`, `tile_scan`). Required.
  `tile_scan` is `linear_scan` taken across tile rows, with elementwise math inside each tile. It can be written and checked in the
  simulator. `linear_scan` scans down all rows inside a tile, which needs single-element access that the simulator does not have.
- `--attempts`: attempts per temperature, each a fresh conversation (default 5).
- `--temperature`: the sampling temperature, 0 to 2 (default 0). Temperature 0 asks the server for greedy decoding.
  Attempts then often repeat each other but are not guaranteed to be identical (the live probe at temperature 0
  gave 1 distinct kernel in 5 attempts of `linear_scan` and 5 in 5 of `silu_mul`). Raise it to explore wild or
  ingenious kernels.
- `--temperatures`: several temperatures, comma-separated (for example `0,0.5,1.0`); `--attempts` runs at each, so
  `--attempts 3 --temperatures 0,0.7` runs 6. Not with `--temperature`.
- `--top-p`: nucleus sampling, above 0 and at most 1 (default: not sent).
- `--seed`: a base seed. Above temperature 0, attempt k sends the base plus k; without `--seed` the base comes from
  the probe id and the report records it. A seed makes the request the same on a rerun; whether the server honours
  it is not verified, and no kernel is promised to come out the same.
- `--phase`: `sim` (default) for the simulator only; `hw` to add the smoke test and the one-chip runs.
- `--staged`: build the kernel in stages (`orchard/kernelstaged.py`, issue 176). For `center`: copy, scale by 1/256, row mean, the
  whole op. For `rmsnorm`: copy, square, row sum of squares, scale the rows, the whole op. Each stage is a separate agent
  conversation that ends at a simulator check against a reference for that step; the bytes that passed are the next stage's
  `kernel.py`; a stage that fails its check or spends its turns or time ends the attempt, and the record names the stage
  (`staged` in `attempt.json`, `kernel-probe-staged-report.md`). The last stage is judged by the unmodified op check. Needs
  `--no-agent-hw` and `--phase sim`. A stage table is data: add an entry to `kernelstaged.STAGES` for another op.
  `--stage-turns` and `--stage-wall-s` replace every stage's budget (default: the whole-kernel probe's 40 turns and 1800 s divided evenly over the op's stages).
- `--out`: output directory (default `./kernel-probe`).
- `--endpoint`: the coder's OpenAI-compatible URL, ending in `/v1` (default: from the tier config).
- `--model`: the model id the coder serves (default: from the tier config).
- `--src-dir`: the tt-lang checkout (default `~/orchard-src/tt-lang`, or `$ORCHARD_TTLANG_SRC`).
- `--venv-dir`: the simulator venv (default `~/orchard-venvs/ttlang`, or `$ORCHARD_TTLANG_VENV`).
- `--shared-python`: the interpreter with ttnn and tt-lang that the hardware phase runs (default
  `~/.tenstorrent-venv/bin/python`).
- `--tt-lang-skill-dir`: the installed tt-lang skill whose `guide.md` and `examples.md` the coder gets (default
  `~/.claude/skills/ttm-tt-lang`, or `$ORCHARD_TTLANG_SKILL`).
- `--library`: one of `all`, `others`, `none`. The worked kernels (`orchard/skills/kernel-loop-templates/library/`) copied into each attempt's
  `reference/` as `library_<op>.py`. `all` is the default; `others` leaves out the kernel for the op under test, so a pass is not
  a copy of a worked solution; `none` is the earlier behaviour. The report records the mode and says when the op's own kernel was offered.
- `--cheat-sheet-recipes`: `on`, `off`, `auto` or `control` (default `off`). `on` adds recipes by kind of op after the TT-Lang cheat sheet in
  each attempt's directory (`orchard/skills/kernel-loop-templates/ttlang_recipes.json`): a plan and a skeleton for a row-wise reduction, a
  column reduction with an accumulator, an elementwise chain with a constant and a reused row operand, and a value carried down the rows.
  Each skeleton passed the unedited simulator check on a worked op that is not a probe op, and every wrong variant failed it. Each recipe is
  also tagged for the chip package the run's hardware phase would use (the managed pair venv, else the shared venv): `compiles with tt-lang
  X, no chip` when that package's own compiler accepted the skeleton, `refused by the compiler of tt-lang X` with the compiler's message
  when it did not, and `not compiled` when there is no result for that package. The compile is made with no device
  (`orchard/ttlang_hwcompile.py`: `/dev/tenstorrent` is shut out with Landlock and `ttnn` is a stand-in), so the tag says the compiler
  accepts the skeleton. It does not say the kernel runs on a chip; no recipe has run on one. `python3 scripts/verify_ttlang_recipes.py`
  writes the records. `auto` turns the recipes on only when every recipe compiles with the run's chip package and that compiler refused
  every wrong form listed with the recipe; otherwise the run uses the plain sheet and the report says why. `control` adds a section of the
  same form and length with four elementwise kernels and none of the recipes' content, as the control arm of an A/B. `off` leaves the sheet
  byte for byte as it was. The report and each attempt's provenance record the setting, the chip package and each recipe's level. A recipe
  whose simulator record does not match its skeleton stops the run before any attempt. Not with `--staged`.
- `--allow-stale-skills`: run even when the tt-lang checkout or the tt-lang skill is not the latest upstream has, or
  could not be compared. The report records it, with each source's local and upstream shas.
- `--allow-slow-coder`: run even when the coder is decoding far below its best speed. The report records each
  measurement.
- `--reference-source` (`checkout` or `skill`): `checkout` (default) is the pinned reference set. `skill` is the set as it was before the
  pin (the installed skill's guide.md and examples.md, no extra example kernels), for measuring whether the pinned set helps. The report records the choice.
- `--hw-checks` (N), `--no-agent-hw`, `--hw-lease-s` (S), `--hw-call-timeout-s` (S), `--hw-wait-s` (S): the limits of the agent's
  `hardware_check` tool (next paragraph). Defaults: 6 calls, 600 lease seconds (120 of them reserved for the stop and the chip reset), 240 s per call, 120 s of waiting for a
  busy board. `--hw-checks 0` and `--no-agent-hw` offer no tool, which measures the coder alone.

Every attempt can call a tool, `hardware_check`, that runs its current `kernel.py` on one chip. The agent's shell cannot
run gozer, so the probe does it: each call copies the file into a probe-owned directory (`DIR/.hwcheck/`), runs the static
gate and the sha256 check on the copy, and runs the shipped harness through `gozer run --chips 1` under the stall watcher,
the way the probe's own hardware phase does. The tool takes at most a short `note`; the agent supplies no command and no
path, and the probe judges the result. The answer gives PASS or FAIL, the first error, the numbers, the seconds in all
and the device seconds, and the calls and lease seconds left. A whole call took about 47 s when measured (the device was open for about
0.5 s; the rest is the lease and the reset the release makes), so the simulator stays the cheap path. The lease is held by a short-lived wrapper process (`orchard/hwtool.py run`), not by the probe. The wrapper
asks for it with `gozer acquire --owner-pid` (its own pid), so gozer reaps the lease if the wrapper dies by any signal. When no
board is free gozer queues one ticket and the wrapper waits on it once, with `gozer wait`, for at most `--hw-wait-s` seconds; a wait
that ends without a grant cancels the ticket and the agent is told to go on with the simulator. A grant runs the harness under the
lease's environment (after checking again that the copy still has its recorded sha256) with its own call-timeout clock, started at
the grant, and the wrapper releases the lease and exits. The probe's outer timeout is the sum of the acquire, the wait, the call
timeout and the release grace.
The probe starts the wrapper, waits for it with a hard timeout, kills the wrapper's process group on any exception, and then reads
`gozer status` once. It never tries to repair anything: if a chip or a queue ticket is still shown under this probe's tag, or the
status cannot be read, the tool is stopped for the rest of the attempt, the answer says so, and the probe ends with exit 5. A hang
stops the call (the wrapper's release resets the chip) and turns the tool off for the rest of the attempt. Calls are recorded in
each `attempt.json` under `agent_hw` and listed in the report with the chip time they cost, taken from the wrapper's own stamps (an
upper bound, the call timeout plus the release grace or the time so far, when the wrapper was killed or the call was interrupted). The lease is taken for each call and released after it; there is no mode that holds a
board for a whole attempt. The device seconds are the harness's
time with the device open, for every input set, not a benchmark of the kernel.

### 5.9d The latest skills

The operator's rule (2026-10-16): "WE USE THE LATEST tenstorrent/skills and tt-lang skills available. We check in
preflight whether we have the latest even." Three sources are checked, read only. Orchard never updates one; each
result says what to run.

| Source | Where | Compared with | Where it is checked |
|---|---|---|---|
| tenstorrent/skills | the clone(s) `skills_dirs` in `bringup.toml` point into | upstream `main` (`git ls-remote origin refs/heads/main`) | `tt-orchard bringup` preflight: a warning, never a block |
| tt-lang checkout | `--src-dir` (default `~/orchard-src/tt-lang`), pinned in `orchard/defaults.py` | upstream `main` | `kernel-probe` (refuses) and `kernel-env --check` (fails) |
| tt-lang skill | `--tt-lang-skill-dir` (default `~/.claude/skills/ttm-tt-lang`) | each file's git blob sha in tenstorrent/tt-metal, branch `agentic-research/fast-models-fast`, `.agents/skills/tt-lang` | `kernel-probe` (refuses) and `kernel-env --check` (fails) |

- tenstorrent/skills has no tt-lang skill. The installed one was copied by `tt-warp fastmodels sync` from that
  tt-metal branch; tt-metal's `main` removed the path, so the branch is the only upstream copy. Its `SKILL.md` is
  compared after tt-warp's two edits are undone (the `ttm-` name prefix and the provenance block).
- The tt-lang checkout is pinned, so "behind" means upstream `main` has moved past the pin. Moving the pin is a code
  change (edit `orchard/ttlang_pin.py`; `TTLANG_PIN` and `TTLANG_DIAGNOSTICS_SHA256` in `orchard/defaults.py` alias it) followed by `tt-orchard kernel-env`
  with the old checkout moved aside. Until then the probe needs `--allow-stale-skills`.
- A comparison that cannot be made (no network, an origin off github.com, a malformed answer) is `unknown`, never
  current. A check from the last 24 hours that found the same local state current covers it; otherwise the probe
  refuses. Results are cached in `~/.cache/tt-orchard/skills-freshness.json`; `kernel-env --check`, a bringup dry
  run and the UI's preflight keep them in memory and write no file. An `unknown` result names no update; it says to
  compare again when GitHub answers.
- The checker runs only read-only git commands (`git status` without taking the index lock) and `gh api` GET
  requests to github.com, each with a 15 s timeout and 45 s for all of them. git follows no HTTP redirect and runs no
  fsmonitor command or hook, and a call that times out is killed with its whole process group.
- The tt-lang skill documents tt-lang specification 0.12; the pinned checkout documents 0.20. The check warns when
  the skill's version is older. The probe gives the coder both: the skill's `guide.md` and `examples.md`, and the
  checkout's `TTLangSpecification.md`, `eltwise_add.py` and `eltwise_broadcast_reduce.py`, in each attempt's
  `reference/` directory. Its skill (`orchard/skills/kernel-probe.md`) says which file to read for each kind of op
  and which names changed since 0.12. Each file's sha256 is in the report and in every attempt's provenance. The
  skill files are read once: the freshness check hashes the same bytes the coder gets. A reference file reached
  through a linked directory is refused. `eltwise_broadcast_reduce.py` passes in the simulator and is tagged
  `TTLANG_HARDWARE_CI: xfail-compiler` by tt-lang's CI, and the skill says so.

### 5.9e Decode speed of a model server

```bash
tt-orchard coder-speed                                   # the coder tier of the tier config
tt-orchard coder-speed --tiers --samples 3               # every server the tier config names
tt-orchard coder-speed --endpoint http://127.0.0.1:8011/v1 --model <model id> --watch 300
```

`coder-speed` asks a server for one fixed greedy answer (about 300 tokens, thinking off) and divides the tokens the server
says it generated by the seconds the request took. It compares the result with the best speed it has seen before for
that model at that endpoint. It reports a slow server. It never restarts one, because a restart interrupts everything
that uses the server.

| State | Meaning |
|---|---|
| `unknown` | No best speed is stored yet. This sample becomes the baseline. |
| `ok` | At or above half of the best speed. |
| `suspect` | Below half, but fewer than three samples in a row. |
| `slow` | The last three samples were all below half of the best speed. |
| `busy` | Another client's request was running, so the sample says nothing about the server. It is not counted. |

The best speed is kept per model and endpoint in `~/.cache/tt-orchard/speed-baseline.json`. A slow sample never
lowers it, so a server that has gone slow is still compared with its healthy speed. Exit codes: 0 for `ok`, `suspect`, `busy` or
`unknown`; 2 when a server could not be measured; 3 when one is `slow`.

Other clients lower the number. A decode step serves every request that is running, so one long conversation slows all of
them: on 2026-10-17 a fresh request next to an agent's long conversation measured 7.3 tok/s, and the same request on the
idle coder 38.7. Two short requests together got about 77% of the single-client speed each and three about 60%. Before
and after its own request the check reads `vllm:num_requests_running` from the server's `/metrics`. If another request
was running the sample is `busy` and does not count towards `slow`. A server that does not report the count (not vLLM,
or no answer) is measured anyway, and a `suspect` or `slow` message says it could not tell. A server changed on purpose (another profile or model
build) needs `--reset-baseline`, because the old best no longer applies. A long conversation decodes more slowly than the
short prompt this check uses, so a slow agent does not always mean a slow server.

Do not read the speed from the server's log. vLLM's "Avg generation throughput" is tokens over the whole 10 s window. An
agent's turns are short tool calls with idle time between them, so a healthy server reads 5 to 8 tok/s there. On
2026-10-17 that reading was taken for a slowdown twice, and the coder was restarted for it once. Measured idle, the same
server decoded at 38.7 tok/s.

- `--endpoint`, `--model`: the server to measure (give both, or neither to use the tier config).
- `--tiers`: check every distinct server the tier config names (a server two tiers share is checked once).
- `--samples`: samples per server in one run (default 1). `--interval`: seconds between them (default 20).
- `--watch`: keep sampling, every SECONDS, until a server is slow (exit 3) or there are three errors in a row (exit 2).
- `--baseline`: compare with this speed (tokens per second) instead of the stored best; the stored best is not changed.
- `--reset-baseline`: forget the stored best for these servers first.
- `--baseline-file`: where the best speeds are kept.
- `--json`: print one JSON list instead of lines.

### 5.9ea Profile a hardware run (a bounded summary of the profiler's output)

```bash
export TT_METAL_HOME=~/tt-metal                                                    # or pass --tt-metal-home DIR
tt-orchard profile --out prof -- ~/.tenstorrent-venv/bin/python3 my_workload.py      # lease a free board, profile, summarise
tt-orchard profile --out prof --top 15 -- ~/.tenstorrent-venv/bin/python3 -m pytest tests/test_x.py
tt-orchard profile --from prof/tracy --out prof2                                     # summarise a profile that exists; no board, no lease
```

`profile` picks a board whose chips are all free (the same choice as the benchmark launcher), runs
`gozer run --exact N -- PYTHON -m tracy -r --no-web-server -o OUT/tracy ARGS`, runs `tt-perf-report` on the ops CSV the profiler
exported, and writes `OUT/profile-summary.json`. The words after `--` are what `python -m tracy` takes: a Python, then a script
or `-m module`, then its arguments. The Python must be one that can import `tracy` (tt-metal's `tools/tracy`, built with
`ENABLE_TRACY` on), and `TT_METAL_HOME` (or `--tt-metal-home`) must name the checkout whose `build/tools/profiler/bin` holds `tracy-capture` and
`tracy-csvexport`: without it `python -m tracy` looks in the current directory and stops with "Tracy tools were not found" after the lease is
taken. Both checks run before any lease and open no device (the Python check uses `find_spec`). A model never receives the CSV; it reads the summary,
which is at most 48 KB whatever the CSV holds (`limits.cut` names any list that was cut to fit).
The output directory must be new or have an empty `OUT/tracy`: a used one is refused before anything runs, so a run that exports nothing cannot be
summarised from an earlier run's CSV. `--timeout`, `--report-timeout` and `--wait-s` must be finite numbers (`nan` and `inf` are refused). When the
command ends, every process left in its process group is killed, since a leftover child still holds the chips; Ctrl+C or SIGTERM to `tt-orchard profile` sends the group SIGTERM and waits for gozer to release the lease before that kill. When `tt-perf-report` is not available, the top ops come from the raw CSV ranked by device time alone. A run with no free board prints the board detail on the console and keeps it out of the summary.
The ops CSV is copied once to `OUT/ops-snapshot.csv` (at most 256 MB), and the totals and `tt-perf-report` both read that copy. With more than one device in the profile, the top ops are the rows of the device the summary describes; each carries its `device`, and a report with no `Device` column is replaced by the raw rows.

The summary holds the total device time and gap time of the busiest device; the top N ops by device time with the report's
utilization columns and its advice; time per op code; time per op group; and `could_not_measure`. A figure the exported files do not
hold is `null`, never 0, and is named there. A gap between ops over 1 ms is host idle time (a sync, a compile, the first op after a device open): it
is counted in `long_gap_ops` and `long_gap_us` and left out of `gap_us`, so one long stall does not hide the microsecond gaps. A layer number that repeats
(one signpost per decode step) is summed, so divide a layer's figures by the number of steps.

Op groups come from signposts the workload emits (`tracy_signpost`). A signpost named `layer<N>/boundary`, `layer<N>/mixer`,
`layer<N>/moe` or `layer<N>/mlp` starts that group of layer N (the separator can be `/`, `:` or `.`); `outside_layers` starts the
group outside the layers; ops before the first signpost are outside the layers. Each group gives its op count, time in ops, time in
gaps between ops, and the floor of the rule of thumb (3 to 5 microseconds per op including its gap, from published Blackhole
fused-decode work; an estimate to compare with the measured time). With no matching signpost there are no groups, and the summary says
so. Per-DRAM-controller use and network congestion are read from the CSV's `DRAM BW UTIL PER CTRL (%)` and `NPE CONG IMPACT (%)` columns, as a percent
of peak; the CSV holds no peak, so the summary does not turn them into GB/s. Those columns are empty unless the profiler captured NoC events
(`--noc-traces` passes the profiler's `--collect-noc-traces`; that path has not been run on hardware by this command). The first real run
(`docs/run-logs/2026-11-03-profile-first-run.md`) left them empty, and the summary said so.

Exit codes: 0 summary written from measured data; 1 the profiled command failed or timed out (the summary covers what it exported);
2 refused (usage, a bad `--from`); 3 nothing measured (no profiler in the Python given, no free board, no ops CSV, an unreadable CSV).
A summary is written for 0, 1 and 3.

- `--out`: output directory (default `./profile`): `profile-summary.json`, the profiler's files under `tracy/`, `perf-report.csv`, `profile-run.log`.
- `--top`: ops listed (1 to 50, default 10). `--from DIR`: summarise the newest `ops_perf_results*.csv` under DIR; no command is given.
- `--chips`: chips to lease (default 1). `--exclude`: a board id not to use (repeat). `--wait-s`: wait up to this long for a free board.
- `--timeout`: seconds the command may run (default 1800); after that its process group is stopped. `--report-timeout`: seconds for `tt-perf-report` (default 300).
- `--tt-metal-home`: the tt-metal checkout with the Tracy tools (default `$TT_METAL_HOME`); it is passed to the profiled command as `TT_METAL_HOME`.
- `--noc-traces`: capture NoC events too (slower; fills the DRAM-controller and congestion columns).
- `--gozer`, `--perf-report`: the commands to run (defaults `gozer` and the `tt-perf-report` on PATH). `--who`, `--reason`: what the lease records.

### 5.9eb Read a report folder through the report viewer's server (no board)

```bash
python3 -m venv ~/.cache/tt-orchard/ttnn-visualizer/venv                                  # once
~/.cache/tt-orchard/ttnn-visualizer/venv/bin/pip install ttnn-visualizer==0.112.0         # the tested version
tt-orchard profile-read ~/reports/run-1 --out profile-read.json                          # a bounded summary of one report folder
tt-orchard profile-read ~/reports/run-2 --baseline ~/reports/run-1 --out change.json     # adds the change from the baseline
```

`profile-read` starts the report viewer's MCP server (`ttnn-visualizer-mcp`, newline-delimited JSON-RPC over stdio), loads the folder (`db.sqlite`
and/or `ops_perf_results*.csv`), asks a fixed list of questions (slowest ops with kernel sources and advice, time per op and per category, memory
profile, errors, distinct argument combinations per op, and with `--baseline` the change between the two) and writes one JSON file, cut to fixed sizes:
96 KiB for the file and 16 KiB for one answer. The server's own list of tools that can answer for the folder decides what is asked, and the summary says
which questions it could not answer and why. It needs no board and no lease, never imports ttnn and opens no network connection.

It refuses a server version it has not been tested with (0.112.0 so far) and a server whose `agent` files differ from the tested files, unless
`--accept-untested-version` is given; the summary then says the run was untested. The server runs with usage recording off, a private empty home and no
secrets, and it is stopped on every exit path.

Exit codes: 0 every question answered; 1 some could not be answered; 2 refused (usage, a bad folder, a missing or untested server);
3 the server could not be run or stopped answering. A summary is written for 0, 1 and 3.

- `--out`: the file to write (default `./profile-read.json`, mode 0600). `--baseline`: a second report folder; it is the "before" of the comparison.
- `--venv`: the environment with ttnn-visualizer installed (default `~/.cache/tt-orchard/ttnn-visualizer/venv`).
- `--wheel`: the wheel it was installed from; its sha256 is compared with the tested wheel's and recorded.
- `--accept-untested-version`: run a version or files that were not tested.
- `--call-timeout`: seconds one server call may take (default 60). `--total-timeout`: seconds the whole session may take (default 300).

### 5.9ec Check a package's first start before it begins (no board, no download)

```bash
tt-orchard first-start ~/.cache/tt-model/pulled/raahemnabeel__hy4-flash --link-mbps 68       # the card and the manifest of a pulled package
tt-orchard first-start --card README.md --manifest tt_kernel_manifest.json --ready-timeout-s 7200
```

A package with a long first start states most of what it needs in its card and manifest: the disk (the checkpoint and the caches a first start builds), the host RAM to start and for full speed, a pinned-memory option and the ready timeout. `first-start` reads them and prints five rows: `first-start disk`, `host ram`, `memlock`, `download` and `ready timeout`. Each row names the card line a figure came from, or says `not stated`. It blocks (exit code 5) only when a stated figure is violated: the disk needed for the checkpoint, the caches and the margin (reason `disk-full`), the host RAM the server needs to start (`model-does-not-fit`), or a ready timeout shorter than a first-start time the card states (`blocked`). It warns when RAM is below the full-speed figure, when the card advises `--ulimit memlock=-1:-1`, and when MemAvailable cannot be read. A card or manifest that cannot be read safely (a pipe, a link, a file over the size cap, a manifest that is not JSON) is a refusal (exit code 2). The card is free text, and only a few fixed wordings are read; a figure in another wording is `not stated`.

- `--card`, `--manifest`: the files (default `PACKAGE/README.md` and `PACKAGE/tt_kernel_manifest.json`; a missing manifest is not an error). `--hf-home`: where the checkpoint is stored (default `$HF_HOME` or `~/.cache/huggingface`); a snapshot of the manifest's pinned revision already there is not counted again. `--cache-root`: where the first start builds its caches (default `~/.cache/tt-model`).
- `--link-mbps`: the download rate in MB/s that you measured; without it no download time is estimated. `--ready-timeout-s`: the timeout the serve step will use (default: the manifest's `VLLM_ENGINE_READY_TIMEOUT_S`). `--min-free-gb`: the margin kept free after the first start (default 40).

### 5.9fa The audio reference environment and the CPU reference

```bash
tt-orchard audio-reference-env --dry-run   # say what it would do
tt-orchard audio-reference-env             # build ~/orchard-venvs/stable-audio and ~/orchard-src/stable-audio-3 (needs the network)
tt-orchard audio-reference-env --check     # check it; no device, no token
~/orchard-venvs/stable-audio/bin/python orchard/skills/audio-reference-templates/make_reference.py \
    --model small-music --out RUN_DIR --prompt "..." --duration 10 --steps 8 --cfg-scale 1.0 --seed 42 \
    --expect-src ~/orchard-src/stable-audio-3     # refuse a library imported from anywhere else; RUN_DIR must not exist yet
python3 -m orchard.audio_reference check REFERENCE_RUN CANDIDATE_RUN    # PCC, relative L2 error and slope per saved array
python3 -m orchard.audio_reference check REFERENCE_RUN BF16_RUN --cross-precision   # let the dtype setting differ (the noise floor)
python3 -m orchard.audio_reference control FINE_TUNE_RUN BASE_RUN       # the base model's waveform must differ
python3 -m orchard.audio_reference control FINE_TUNE_RUN BASE_RUN --unmatched   # allow runs whose settings differ (the report says so)
```

This is step 0 of the Stable Audio runtime design (`docs/superpowers/specs/2026-10-28-stable-audio-runtime-design.md`). The environment is a venv with
CPU-only torch 2.7.1 and a checkout of Stability AI's `stable-audio-3` library at one pinned commit, both outside the repository; the shared Tenstorrent
venv is refused. `make_reference.py` runs the library's own `generate` on the CPU with the Hugging Face Hub set to offline mode and every token variable
removed, so the model files must already be in the local cache. It saves the encoder output, the noise draws, the output of each transformer layer for the first
network pass, every step's latent and denoised estimate, the final latent and the waveform, each as a float32 `.npy` file with its sha256 in `manifest.json`.
`python3 -m orchard.audio_reference check` compares two such directories and needs all three numbers: PCC alone passes an output that is scaled. The bars in it
are provisional until the reference's own bfloat16 noise floor has been measured (`bars_from_floor`).
The `control` command requires the two runs to share the prompt, duration, steps, guidance scale, sampler, seed, dtype and sample size, so a difference in the
waveform comes from the weights. `--unmatched` allows runs that differ in those settings; the report then says `matched: false` and carries a note.

### 5.9fa The canning step (a v6 thin bundle that tt-model can install and serve)

```
tt-orchard can stage SPEC --out DIR [--base DIR] [--run-dir RUN]   # package-thin --out, the edits it leaves wrong, SHA256SUMS, the gate
tt-orchard can gate BUNDLE SPEC                                    # the gate alone (scrub, manifest, pins, checksums); exit 1 on a problem
tt-orchard can boot BUNDLE SPEC --work DIR [--hf-home DIR] [--health-timeout S]   # install a copy, serve its run.sh, send requests; run under a gozer lease
tt-orchard can commands SPEC --namespace ORG                       # the publish commands, as text only
```

`config/can.granite.toml` is the first spec. The pattern, the two kinds (`vllm`, `tt-dit-server`) and the ASGI adapter are in [docs/canning.md](docs/canning.md). The web page's Cans view (5.9i) shows each can's state.

### 5.9fb The audio package builder (stage a Stable Audio 3 small-music package, locally)

```
tt-orchard audio-package RUN_DIR --namespace ORG --bench FILE --demo-repo DIR [--snapshot DIR]   # stage the package and run the gate
tt-orchard audio-package RUN_DIR --namespace ORG --check                                          # run the gate on the package already staged
tt-orchard text-package RUN_DIR --namespace ORG --revision SHA --license-file FILE --out DIR [--config-sha256-at-revision HEX] [--weights-terms TEXT] [--context FILE]   # stage a text-runtime run's package and run the gate (see docs/text-runtime.md)
tt-orchard audio-package RUN_DIR --namespace ORG --bench FILE --demo-repo DIR --out DIR --result FILE \
    --probe FILE --agreement-report FILE --listening-note "YYYY-MM-DD: ..."                         # stage a rebuild into a new directory
python -m orchard.audio_result_derive RUN_DIR CHIP_RUN_DIR OUT_JSON                                 # make the --result file for a later chip run
```

Rebuild for the decoder on the chip (2026-10-29, [run log](docs/run-logs/2026-10-29-audio-package-rebuild.md)): `--out` stages into a new directory and
writes the commands text beside it. `--result` reads an audio result in place of the run's `stages/2/audio_result.json`; `audio_result_derive` makes
that file from a later chip run and the run's own result without editing either. It reads `stages/1/noise_floor.json` as stage 2 does, compares the later run with those bars, and refuses when the file is not the floor the base result recorded. `--probe` and `--agreement-report` copy two optional JSON files into
`evidence/`, and `--listening-note` prints the operator's dated listening judgment on the card. The packaged generate command runs the decoder's
transformer on the chip by default; `AUDIO_HOST_DECODER=1` or `--host-decoder` keeps the decoder on the host.

For a finished `stabilityai/stable-audio-3-small-music` run. It stages `stages/7/package/stable-audio-3-small-music-blackhole/` with a card
(`README.md`), a copy of the model's license agreement (`LICENSE.md`), a `NOTICE` file, a draft v5.1 `tt-model.yaml` of kind `http-server`, `run.sh`,
the chip runtime files (`runtime/`, copied unmodified), the job server, client and Gradio page (`demo/`, copied from the separate demo repository given
with `--demo-repo`, which is only read), a how-to (`docs/running.md`), and the run's evidence (`evidence/`). `run.sh` first builds a Hugging Face cache directory that holds only the pinned revision (links to the user's
download; the user's cache is not written to) and points the runtime and every clip's process at it, because the runtime finds the model through the cache's `main` reference and
the server starts a new process for each clip. It stops if the pinned revision is not in the user's cache. It ships no weights. The weights are gated, and each
user downloads them with their own Hugging Face account. It uploads nothing, publishes nothing and starts no process; the commands that would publish the
package are written as text to `stages/7/AUDIO_PUBLISH_COMMANDS.txt`.

The card is rendered from the run's measured numbers only. Timings come from an `audio_bench.py` sweep file (`--bench`; one warm-up run, then 3 or more
measured runs per size, one loaded process). The builder recomputes every label and spread from the runs: 3 or more measured runs after a warm-up run is a
`benchmark`, fewer is a `single sample`, and a file that says otherwise is refused. A run whose ledger has no `ready for operator review` decision or records an abort
(an audio result exists as soon as stage 2 has run), whose benchmark file has no size that earns `benchmark`,
whose chip run has no 40-character model revision and library commit, whose chip run did not agree with the CPU reference, or whose control did not tell the
fine-tune from the base model, is refused. Agreement rows carry the label `measured (provisional bars)`. The card makes no claim about sound quality.

The gate (`package_problems`) reads the directory as it is on disk and refuses a card or package that:

- lacks any license element: the license named and linked, research and non-commercial use permitted, the registration and USD $1,000,000 revenue terms quoted
  as the agreement writes them (looked up in the package's own `LICENSE.md`), "Powered by Stability AI" on the card, the page and each document, the weights stated as
  not included and gated, the Gemma Terms of Use named with its link, the runtime code stated as Tenstorrent's, and the reader told to read the license;
- has a `NOTICE` that does not contain the attribution sentence exactly as the agreement writes it, or no copy of the agreement;
- claims an open or commercial license (front matter other than `license: other`, or wording such as "commercial use is permitted" or "open-source model");
- claims anything about sound quality, uses a name or mark in a way the license does not allow ("official", "endorsed", a logo image), or puts a number
  outside the Numbers table;
- holds a weights file (by suffix or by size), a home path, a host name or a token;
- labels a row `benchmark` when its runs do not earn it, or shows a value that is not in its evidence file.

What the gate does not decide: whether prose is true, whether naming the model identifies it or crosses the license's trademark clause, and whether Tenstorrent may
publish under a Community License at all. Those are the operator's questions (see the run log). Details of one dry run:
[docs/run-logs/2026-10-28-audio-package-dry-run.md](docs/run-logs/2026-10-28-audio-package-dry-run.md).

### 5.9fc Verify a published package (pull it from the Hub and check it)

```
tt-orchard verify-package REPO_ID [--scratch DIR] [--staged DIR] [--revision SHA] [--plan] [--check]
```

`verify-package` checks what a reader gets: the repository as the Hub serves it. It reads the commit and file list, pulls that commit into a new
scratch directory (`--scratch`, or a temporary one that stays in place), and runs these checks: the pulled bytes match the Hub's sha256 for the large files;
the scrub finds no weights, caches, symbolic links, tokens, home paths or host names; a license file or a `license:` line is present; the package's own
`package-record.json` or `SHA256SUMS` matches every file and lists every file; JSON manifests parse and `tt-model.yaml` names this repository; the weights
revision in the card matches the package record, `tt-model.yaml` and the launchers, and the weights repository has that revision. A card that pins more than one
commit (the weights and a code bundle) names each on one line with its repository, `owner/name @ <40-character commit>`, one line per repository (the older
`owner/name (revision <commit>)` also works; the `@` needs a space before it, so a Git URL such as `git+https://host/org/lib.git@<commit>` is not a pin). A repository named on a different line is never attached to a commit. A commit without its repository on its line
is a warning that names this form, and a card that pins the weights repository at two commits is a warning too. `--staged DIR` also compares
the pulled files and hashes with a local staged directory. A `tt_kernel_manifest.json` whose `container.built` section records the tt-metal or the plugin commit with `"pushed": false` (a commit that exists only in one person's checkout) makes the manifests check a warning that names the commit, because nobody else can rebuild the image from public sources (Hy4-flash study, 2026-11-25). `--plan` prints the commit, file count and the largest files and pulls nothing. `--revision` pulls a
commit or branch other than main. A private repository is pulled with `HF_TOKEN` from the environment, which is never printed. A failing check
makes the exit status 1 only with `--check`; a Hub that cannot be read is a refusal (exit 2).

The last lines are the boot command as text: `gozer run --chips N --who "claude:verify-package" ... -- bash run.sh`, with `bash install.sh` first when the
package ships one and N from the package's `mesh_device` or card tag. The command never boots the package, opens a device or takes a lease. A hardware agent runs the printed
command.
On 2026-10-29 it ran read-only on `episod/granite-4.0-h-1b-blackhole`, `episod/qwen3.8-27b-cjk-trim-p300` and the private
`episod/stable-audio-3-small-music-blackhole`: every check passed, except that the Qwen package ships no sha256 record (a warning).

### 5.9f The demo environment

```bash
tt-orchard demo-env --check     # report each rule; change nothing; exit 2 if one is missing or failed
tt-orchard demo-env --dry-run   # say what the build would do; change nothing
tt-orchard demo-env             # build whatever is missing
```

This builds the interpreter that runs tt-metal demos and tt-train (issue 92). It needs no `bringup.toml`. It makes a venv outside the
repository (default `~/orchard-venvs/tt-demo`) with Python 3.12, CPU torch, numpy 1.26.4 (ttnn declares `numpy<2`), huggingface_hub 1.33.0
with datasets 4.8.5 (the datasets 2.x line imports `HfFolder`, which huggingface_hub 1.x dropped), transformers 5.19.0,
opencv-python-headless and the packages tt-transformers' demo and tt-metal's root `conftest.py` import. Every package is pinned in
`orchard/demo_env.py` and installed from an explicit index. The pins were resolved together on 2026-10-26 on this box; a later pin change
shows up in `orchard-demo-env.json`'s requirements hash. Every build runs the pin install again (uv leaves a right package alone and puts back one that was upgraded or removed since, such as numpy 2), so `tt-orchard demo-env` repairs a venv that `--check` fails.

The host tree's `ttnn` and `ttml` are put on the venv's path by a `tt-host-tree.pth` file and a small dist-info for each at the tree's tag,
the same shape the shared venv has. `pip install -e` on tt-metal runs its `setup.py`, which can start a CMake build and writes into the tree, so
the command does not use it. The tree must be built (`ttnn/ttnn/_ttnn.so`) and at a release tag; nothing in it is changed. The venv records the
tree's path, tag and sha in `<venv>/orchard-demo-env.json`.

`--check` reports these rules: `numpy` below 2, every pinned package at its pinned version (`pins`), `cv2` imports, `datasets` imports, `torch` (with transformers, tokenizers and safetensors)
imports, `ttnn` and `ttml` installed as distributions, the `ttnn` version equals the host tree's tag, the `.pth` lists directories the tree has,
and the recorded tag equals the tree's tag. It imports `ttnn` and `ttml` never, because that opens a device. The import checks run with the
venv's python in isolated mode.

It refuses a `--venv-dir` that is, or is inside, the shared venv (`~/.tenstorrent-venv`, links resolved) or the tt-orchard checkout, and a
directory that holds other files and no interpreter.

- `--check`: change nothing, exit 2 if a rule fails or a step is still to do.
- `--dry-run`: say what the build would do and change nothing.
- `--venv-dir`: where the venv lives (default `~/orchard-venvs/tt-demo`, or `$ORCHARD_DEMO_VENV`).
- `--tt-metal-dir`: the host tt-metal tree (default `~/tt-metal`, or `$ORCHARD_TT_METAL_DIR`).

Set `demo_python` in `bringup.toml` to the venv's `bin/python`. `bringup` hands it to the run as the input `demo_python`; the stock-runtime
stage writes it into `stock_config.json`, and `stock_check.py` runs its import check, the reference generator and the demo under it. The
preflight `demo-env` row (the preflight table in section 4.0) appears for a stock-runtime run, or when `demo_python` is set. A lab run (`mode = "lab"`) is passed no `demo_python` input and has no row, because the lab-root rule would reject a home-directory interpreter and the stock-runtime route is off there.

### 5.10 Tensor caches and disk

Each chip configuration keeps a tensor cache under `cache_root`, named by model and package
(`<cache_root>/<model>/<N>chip-<org>--<name>/tt_cache`), so a later run of the same model reuses it, and
every hardware test shares one tt-metal kernel cache, `<cache_root>/kernels`. `tt-orchard caches` lists them
with their model, size, age and the unfinished runs that use them (`--lab` adds the lab's).
`tt-orchard caches --prune --older-than DAYS` removes the ones no unfinished run uses and that have not been
written for that long, after asking; it never removes the kernel cache or anything outside the cache root.

### 5.11 A control for the prompt suite

Stage 2 and stage 4 send the prompt suite (`orchard/skills/weights-swap-templates/prompt_suite.json`) to the new model and the
gate reads the replies. A control is the same suite served by the nearest model on the same bundle, with the same `SUITE_MAX_TOKENS` (a control made with another token limit is refused by the template and the gate; regenerate it). With a control the gate can
tell a reply shape that the base also shows from one the new model introduced, and it can fail a run whose replies are identical
to the base's on every prompt (the base weights served by mistake). A control costs one boot of the nearest model, so nothing
makes one by itself.

```bash
tt-orchard suite-control prepare --stage-dir ~/orchard-runs/<run>/stages/2    # builds stages/2/suite-control/, opens no chip
tt-orchard suite-control run     --stage-dir ~/orchard-runs/<run>/stages/2    # the same, then takes a lease, serves, releases
tt-orchard suite-control run     --stage-dir ~/orchard-runs/<run>/stages/2 --ticket <ticket>   # after a queued run
```

`prepare` copies the shipped scripts into `suite-control/` (a container stage also gets `serve_and_compare.py`, which its script
imports), writes a config that names the nearest model as the model to serve, and runs the shipped `prepare_swap.py` there. The
config has its own tensor cache (`<tt_cache>-control`), absolute paths (a relative path in the stage's config is read against the run
directory), the chip count of the bundle's or package's own metadata (`--chips` must agree with it) and the drafter off when the stage
was served with it off (its `run.sh`, or for a container its `evidence/swap-check.json`). It prints the launcher command
(`python -m orchard.suite_control launch --control-dir ...`) and the `run` command. Use `run`: a `gozer run` line would release the lease even when the launcher reports that a container survived the cleanup.

`run` takes a lease with `gozer acquire`, runs the launcher under it and releases the lease. If gozer queues the request, `run` exits 3,
prints the ticket and its position, starts nothing and cancels nothing. Run it again with `--ticket <ticket>`: that waits for the
ticket with `gozer wait`, which takes the lease when it is granted, and then runs and releases it. `run` never starts a `gozer run`,
because a new `gozer run` made while its own lease is held would queue behind that lease. The launcher reads the leased chips from
`TT_VISIBLE_DEVICES`, sets `ORCHARD_DEVICE_IDS` and a control-specific `ORCHARD_TEST_LABEL` for the container template, and when the
serve script ends for any reason, SIGTERM included, it stops the servers it started and removes its labelled containers and checks
that they are gone (exit 4 when it cannot confirm). When the launcher cannot confirm that (exit 4, or it had to be killed), `run` does not
release the lease: it prints the lease id and leaves the chips leased for a person to check and release. gozer grants whole boards, so a lease
with more chips than the control needs is accepted; the launcher narrows the visible chips and the device ids to the first ones it needs. One
control runs per stage at a time: `prepare`, `run` and `launch` take a lock file beside the control directory (`suite-control.lock`) and a
second one is refused. A `--gozer` executable other than the default is passed on to the launcher. The result is
`suite-control/evidence/swap-check.json`. To use it, put `"suite_control": "stages/2/suite-control/evidence/swap-check.json"` in
the stage's `swap_config.json` before the stage's test runs. `--port` overrides the stage's port.
Not built: a supervisor step that makes the control before stage 2's test.

### 5.9g Telegraph: an outside helper for when the local models keep failing

Off by default. When a `[telegraph]` table enables it, the harness can ask one model outside this box (a cloud model, another
machine on your network, a hosted proxy) for help after the local models have failed the same way more than once. Everything
works without it: if the key is missing, a cap is reached or the network is down, the call returns a reason and the run goes on.

```toml
[telegraph]
enabled = true
endpoint = "https://llm.example.org/v1"      # https; plain http only for this machine or a private address
api = "openai"                               # or "anthropic" (POST /v1/messages)
models = ["cheap-model", "strong-model"]     # cheapest first
key_env = "MY_HELPER_KEY"                    # or key_file = "/path/outside/any/repo"; neither for a keyless endpoint
after_failures = 2                           # ask after this many repeated failures
max_calls = 5                                # caps across the whole ledger, so they hold across processes
max_total_tokens = 40000
max_output_tokens = 1500
max_prompt_chars = 12000
# extra_body = { chat_template_kwargs = { enable_thinking = false } }   # added to every request; here, thinking off for a Qwen3 server
max_calls_per_problem = 3                    # one problem (the id passed to ask) may use at most this many calls
# max_tokens_per_problem = 60000             # and at most this many tokens
# max_cost_per_problem_usd = 0.50            # and at most this much money (needs prices; the next call's worst case counts)
# max_cost_usd = 2.0                         # needs prices for the models it may call
# prices = { "cheap-model" = [0.25, 1.25], "strong-model" = [5.0, 25.0] }   # dollars per million tokens, input and output
connect_timeout_s = 10                       # the TCP connect gets this long, apart from timeout_s (the wait for the reply)
unreachable_after = 2                        # this many connection failures in a row stop the run from asking (the breaker opens)
unreachable_action = "continue"              # the run goes on without help and keeps probing; "block" stops an unattended run (code helper-unreachable)
unreachable_probe_s = 300                    # an open breaker lets one ask through after this long, to see whether the endpoint is back
required = false                             # true: the preflight row blocks the start when the endpoint cannot be reached (false: it warns)
```

The key is read when a call is made and is never written to a prompt, ledger, cache, reply file or error. A `key_file` inside the
checkout is refused. Requests hold only the task and the failure, with home paths, host names and token shapes removed, cut to
`max_prompt_chars`. The same question to the same model is answered from the cache. A stronger model is used only after an answer
was reported as not helping. Before a request is sent, its worst-case cost is reserved in the ledger in one database transaction (the check and the reservation together), so two processes cannot spend the same allowance and a process that dies mid-request still counts. A request whose usage is unknown (a timeout, a server error, an answer with no usage) counts at that worst case. If the ledger cannot be written, no outside call is made. Keep the problem id the same across rounds of one problem, so the per-problem caps see the whole spend. On ops where a stronger
model does not help (earlier runs on `linear_scan` spent $0.83 on one model without a fix), these caps stop the spending. A reply's `<think>` block is removed before it is stored, and an answer cut off inside its reasoning is a failed call (its tokens still
count against the caps and it is not cached); `extra_body` is how to turn thinking off for a model that thinks by default. The reply is advice from another model and is shown marked as untrusted text; nothing runs it.

**An unreachable endpoint (issue 650).** On 2026-11-09 the network behind the helper's endpoint went away. Each call then waited about seven
minutes for the TCP connect to give up, the run kept asking, and hardware time went on repair rounds with no help. Now the connection to the
endpoint (or to the proxy, when one is configured) gets `connect_timeout_s` (10 s), and the reply gets `timeout_s` once the connection is made.
Only a failure to connect is an `Unreachable` answer, and only that one is recorded as costing nothing. A timeout after the request began to
go out keeps its cost unknown, because the provider may have billed it. After `unreachable_after` connect failures in a row the breaker opens:
the run makes no more requests and writes one ledger decision (`helper unreachable, not asking`) and one notice. By default
(`unreachable_action = "continue"`) the run then goes on without help. A helper that is down never stops a run. The run keeps probing: an open
breaker lets one ask through every `unreachable_probe_s` seconds, and a reply closes it, so help resumes by itself when the endpoint returns.
Setting `unreachable_action = "block"` is an opt-in: an unattended run then stops with the block code `helper-unreachable`, which
`bringup --auto-retries` retries like the other recoverable ones. An attended run always gets the notice and goes on.

An ask that could not connect is not counted against the attempt or stage ask limits (its answer is recorded with `unreachable`), and while
the breaker is open and its probe interval has not passed, a due ask is left unwritten. An outage therefore cannot use up the quota, and the
first ask after the probe interval goes out. A proxy URL's own scheme decides the proxy leg: `https://` proxies get TLS to the proxy (port 443
unless named) for an http endpoint, and an https endpoint behind an https proxy, or any proxy scheme other than http and https, is refused
before anything is sent. The message names the proxy's host only, never its credentials.

A restart does not forget the outage. The ledger holds it until a `helper reachable again` decision follows, so the first helper ask of a new
process probes the models route first (status line only, no key, the short timeout). While the probe fails, the new process opens its breaker
without spending a call cap and goes on without help (with `block`, it stops again with the same code). With `block`, when the stop came at
the start of a repair round, the round is written as withdrawn (`port repair round interrupted`): the resume takes that round again and asks in it, and the failed ask does not count
against the stage's asks.

A preflight row (`helper`) makes the same status-line probe and says whether the endpoint answers. It only warns unless `required = true`, which blocks the start.
A server that answers its status line and then stalls does not fail the row. Error text never holds the key or a header.

Every call, refusal and cache hit is one record in the ledger (model, tokens, seconds, cost when a price is known, outcome). The ledger
and the answer cache are in one SQLite database, `project.db`, in the telegraph state directory (see "The ledger database" below); before
the database existed the ledger was a `telegraph.jsonl` file. `telegraph report` records whether the answer helped, and `telegraph usage` shows
what the help cost and how often it worked.

**Phone a friend (full-port stage 2).** When `bringup` is started with a config whose `[telegraph]` table is enabled, it hands that file to the
supervisor (`--telegraph-config`). A full-port stage 2 whose first attempt failed then asks the helper once, at the start of the next
attempt, for a complete `port_model.py` (orchard/phone_a_friend.py). That attempt is the last one the stage machine gives before it
pauses the run, and by then the supervisor's own steps have run: nudges, a retry, the escalation and the port repair rounds. The request holds
the brief the coder gets, the facts file, the reference excerpts when the run has them, the files in the port directory and the failure: the
reasons the attempt ended with, what the watchdog saw and the end of the port check's output. Every part has home paths, URL user information
and token-shaped words removed from the whole text and is then cut to a size cap. Set `max_prompt_chars` to at least 170000 (the example above
is for short advice); a lower cap makes the helper cut the middle out of the request, and the `telegraph asked` entry says `over_cap: true`.
The reply is saved as `stages/2/telegraph/draft-<k>.py` with a header that marks it as advice from another model, and its sha256 goes in the
ledger. The supervisor never runs it; the coder is told where it is, to treat it as untrusted and to follow the facts file where the two
disagree. There is at most one call per attempt and two per stage, counted from the ledger, and every cap above still applies. A refusal (the helper off, a cap
reached, no key, a network error, a reply with no code) is a ledger decision and the stage goes on as before. When the attempt ends, the
supervisor reports the answer to the helper's ledger: helped if the stage passed, not helped for any other end except an operator pause or
abort. `tt-orchard telegraph usage` shows the counts. The ledger entries are `telegraph asked`, `telegraph answered`, `telegraph not asked`,
`telegraph draft not written` and `telegraph reported`. The first attempt of a stage never asks.

**Phone a friend inside the repair rounds (full-port stage 2).** Run11 of the tiny Qwen4 rehearsal showed that two asks at attempt starts were not
enough: a helper draft was placed and failed at prefill, the coder fixed it, the check then failed at load, and the coder looped on `read_file`
while no help was left. `orchard/repair_help.py` asks the helper where the port fails. In a repair round whose check failed on the port, the
supervisor asks at the start of the round when it is the attempt's first round or the failure is no further along the request chain (init, load,
prefill, decode) than the round before; after the coder's repair step it asks when that step ended in a watchdog pause or escalation or on capped
replies. At most one ask per round and six per stage 2 counting the asks at attempt starts. The request holds the whole current `port_model.py` (a
port over 90,000 characters is not sent), the facts file, the excerpts and the failure. The reply is read with `ast` and run by nothing here; a
reply with a required function missing, with the wrong arguments, empty, raising `NotImplementedError` or using a name nothing defines is a stub
and is not placed. A whole port replaces `port_model.py` only when the file is still the one that was sent (its sha256 is on the ask) or the
coder's step failed, and both hashes go in the ledger (`telegraph repair asked`, `answered`, `placed`, `not placed`, `reply is a stub`). After
the check runs again each answer gets a verdict: helped when it passed or now fails later in the request chain, and not helped for a different
message at the same request (`telegraph repair progress`). A draft placed at the start of a round is tested before the coder's step (issue 596: the check runs on it first, its CPU pre-check refuses a draft with no projection call before any board is leased, and one `helper draft tested` decision says passed, failed with the check's failed line, or not tested and why). A draft that passes ends the rounds, and a draft that fails is the coder's starting point in the next round. The furthest port is kept across attempts whenever the helper is on in stage 2, not only when it drives. The helper's problem id is now one per run (`full-port-stage-2:<run name>`), because
the helper counts a problem's calls across its whole ledger and one id for every run used up the per-problem cap in three runs. `--no-repair-help`
turns the round asks off.

- `tt-orchard telegraph check`: the setting and whether the key is present (never the key). Exit 2 on a problem.
  - `--ping`: also ask the endpoint for its model list, which spends no tokens, and mark each configured model listed or not.
- `tt-orchard telegraph ask`: one question by hand. Exit 3 when there is no answer.
  - `--problem`: a short id for the problem; the model ladder and the summary group by it.
  - `--task-file`: a file saying what was being attempted.
  - `--failure-file`: a file saying what went wrong.
- `tt-orchard telegraph report CALL_ID`: record whether an answer helped, with `--helped` or `--not-helped`.
- `tt-orchard telegraph usage`: calls, tokens, cost and how often the help worked (`--json` for the raw summary).
- `--telegraph-config`: read the table from another TOML file (default: the bringup config). `--dir`: the state directory, which holds the
  database, the reply files and the old cache (default `~/.cache/tt-orchard/telegraph`).
- `dir` in the `[telegraph]` table sets that folder for the commands and for the web page (a relative path is against the
  config file's folder). `--dir` on a command still wins. The order is `--dir`, then `dir` in the table, then the environment variable
  `ORCHARD_TELEGRAPH_DIR` (an absolute path), then the default under the caller's home. A shell that an agent runs has a `HOME` inside the
  run directory, so it never takes the last choice: the supervisor passes `ORCHARD_TELEGRAPH_DIR` on to agent shells, and an agent shell
  that has no configured directory stops with a message and does not open a second ledger. All callers therefore share one set of caps.
- In the web page (`tt-orchard ui`) a spend meter sits in the top bar in every view and both styles (pinned along the bottom edge on screens up to 900 px wide): the dollars spent, the number
  of calls and the cap that is closest to its limit. It is grey when telegraph is off, amber when any cap is at 80 percent or more, and
  red when a cap is used up or the latest call was refused, with the reason. A call with no known price shows as unknown cost, and
  the meter says "spend unknown" when the page cannot read it. Clicking the meter opens the Telegraph view: the settings (the endpoint's
  host only, the models with prices, the caps and how much of each is used, whether the key is present but never the key), the recent
  calls with their outcome and whether they helped, and the totals by model and by problem. The view only reads the ledger
  (`GET /api/telegraph`). It sends nothing to the helper and spends nothing, and it reads the whole ledger in one database transaction, so
  the totals and the list of calls describe the same moment. A run directory that holds its own ledger (`project.db`) shows that run's
  spend under its title. When the ledger is unconfirmed after a restore (see below) the meter is red and says so.

#### The ledger database

The ledger is the `telegraph_events` table of `project.db`, with one row per record in the order the records were made. The cache of
answers is the `telegraph_cache` table. Both have the ledger's scope as the first column of their key, so a cached answer is never
served to another scope (a scope is `default` unless a caller names one). Totals are computed from the records in ledger order, the same
way the jsonl ledger computed them, so the dollar figures are equal to the last digit. The directory is created with mode 0700 and the
files in it are 0600; a directory that is a link or belongs to another user is refused. The database must be on a local disk (it uses
WAL). The reply files stay files in `replies/`.

- `tt-orchard db status`: the directory, the schema version, the number of records, the migration phase, whether the ledger is
  unconfirmed, and the backups.
- `tt-orchard db export telegraph`: writes the ledger as jsonl on standard output, one line per record, the lines the old file held.
  `--from-archive` reads `telegraph.jsonl.archived` instead (see the migration below). `--scope` names a scope other than `default`.
- `tt-orchard db backup`: an online backup into `backups/` (the newest 14 are kept). A backup is also taken when the newest is older than
  an hour and the database holds records, and always before a schema migration.

Moving an existing `telegraph.jsonl` into the database is one command, run with the harness stopped:

```
tt-orchard db migrate telegraph --dir ~/.cache/tt-orchard/telegraph --dry-run     # check; changes nothing
tt-orchard db migrate telegraph --dir ~/.cache/tt-orchard/telegraph
```

After an update with an old `telegraph.jsonl` in place, you do not have to find this section. Each place that needs the ledger says what to
type, once, near the top of its output (see "The notice" below). `--dir` can be left out when the directory comes from the config's
`[telegraph] dir` or `$ORCHARD_TELEGRAPH_DIR`, or is the home default.

`tt-orchard db migrate telegraph --dry-run-first` does both steps with one confirmation. It runs the dry run and prints the checks. It stops
there, with nothing changed, when any check is different, when the ledger cannot be checked, when the directory is not an unmigrated one
(already moved, half moved, or no `telegraph.jsonl`), or when another process holds `telegraph.lock`. When every check is equal it asks
once, `[y/N]`, at a terminal. A no, no terminal, a lock taken while the question was open, or any migration input (`telegraph.jsonl`, a `telegraph.jsonl.torn-*` sidecar, an entry of `cache/`) or the directory state that changed while the question was open (including a new migration marker) (the checks no longer describe it) also stops it with nothing changed. The file is compared once more under `telegraph.lock`, after the migration takes it. A yes runs the
real migration described below. `--accept-malformed N` is passed to both steps. `--dry-run` and `--dry-run-first` cannot be combined. The
existing commands are unchanged.

#### The notice

`orchard/telegraph_notice.py` looks at the state directory and returns a short message with the exact next commands, or nothing. It checks
only what each file name is (`lstat`): it opens no database, creates no file and follows no link, so it is safe on a page that refreshes and
it cannot disturb a migration that is running. The states:

| State | What the directory holds | What the message says |
| --- | --- | --- |
| unmigrated | `telegraph.jsonl` is a live file and no migration marker | run `tt-orchard db migrate telegraph --dry-run`, then `tt-orchard db migrate telegraph`; nothing is deleted (the file is kept as `telegraph.jsonl.archived`) and a backup is taken |
| half-finished | `MIGRATING-TO-SQLITE` | run `tt-orchard db migrate telegraph` again; it resumes |
| lost database | `MIGRATED-TO-SQLITE` or `INITIALIZED` and no `project.db` | `tt-orchard db status`, then `tt-orchard db restore` and `confirm-restore` |
| old writer | `MIGRATED-TO-SQLITE` and a `telegraph.jsonl` file again | stop the old process, then `tt-orchard db status`; do not migrate again |

A directory that needs nothing gives no notice, and so does a machine that never used Telegraph (every state above needs a file that only a
used ledger leaves). Telegraph switched off still gets the notice when its directory holds an old ledger. The directory is chosen as for
`tt-orchard telegraph`. The commands act on the ledger the notice is about: in the terminal they carry `--dir` when the directory did not come from the
home default or the caller passed it (the web page always carries `--dir`), and `--config` and `--telegraph-config` when the caller passed them. A config that was not named is found again by the pasted command in the same way, and the
`--dir` rule above keeps the commands on the same ledger whichever config they find. The guided command's refusals and
its no-terminal fallback also carry `--scope` and, on `db migrate` commands only, `--accept-malformed`. The web page also names the config it
was started with (the path only, redacted and shell-quoted, never its contents), because recovery counts a torn record at that config's
`max_output_tokens`. It shows the paths redacted and leaves a leading `~` outside the quotes so that a shell expands it. The top-bar meter says
the ledger needs moving only for the unmigrated and half-finished states; for the other two its title carries the restore or reconcile steps.
A table test (`tests/test_telegraph_notice_table.py`) checks every command of every state on every surface. Each option that changes what the
command does is carried (`--dir`, `--config`, `--telegraph-config`, `--scope`, and `--accept-malformed` on `db migrate` only). A moved ledger is
never told to migrate, and a half-finished migration is never told to start with a dry run.

Where it is shown:

- `tt-orchard bringup`, once before the preflight page (a dry run too). It warns and never stops a run; a helper question during the run is
  refused until the ledger is moved.
- `tt-orchard ui`, in the startup log after the address, and in the Telegraph panel as a banner with the commands. The top-bar meter says
  `Helper: ledger needs moving · spend unknown` for the first two states (the title and the banner carry the commands). `GET /api/telegraph` carries a `migration` object (`kind`, `summary`, `lines`,
  `commands`), or `null`, with the directory path redacted like the rest of the page.
- `tt-orchard spend`, first in the text output. With `--json` the same object is `real_helper_spend.migration`; the two top-level keys are
  unchanged.
- `tt-orchard telegraph ask`, `report` and `usage`. Each refuses before it opens the ledger, so it creates no `project.db` in a directory that
  is not ready. `ask` sends nothing and spends nothing. The first line says what to do: `telegraph: Run` the dry run, then the real command,
  `: the Telegraph ledger is still the old telegraph.jsonl file.` `Telegraph.ask` itself refuses too, so the supervisor and agent shells send
  nothing either; its reason starts with the same sentence. Before this change `ask` also created `project.db` and helper files in the
  unmigrated directory before it refused.
- `scripts/setup.sh` (`tt-orchard setup`), as a `telegraph ledger` step with status `todo` and no action: setup never migrates for you. Setup
  then exits 1 until the move is done.

The dry run reads the ledger and the cache entries, imports them into a throw-away in-memory database and prints the totals and the checks.
The real run takes the old `telegraph.lock` and holds it to the end, writes `MIGRATING-TO-SQLITE`, recovers the ledger (a cut-off last
line moves to a `telegraph.jsonl.torn-*` sidecar file, and every sidecar that has no note gets one that counts as a call of the
configured size), imports every record and `cache/*.json` in one transaction and compares the totals, the per-problem rows, the lines
and the sidecar count with the file (a difference rolls everything back and changes nothing), renames `telegraph.jsonl` to
`telegraph.jsonl.archived`, makes a directory named `telegraph.jsonl` that an old writer cannot append to, and writes
`MIGRATED-TO-SQLITE`. Nothing is deleted. A line that is not a record and is not the last line cannot be recovered; the command prints the
line numbers and stops, and `--accept-malformed` (with the count) goes on when that count is the number of lines a person inspected (those lines were never counted by the
old code either). If the command is killed at any step, run it again: it resumes from the recorded phase, and a regular
`telegraph.jsonl` that an old process recreated next to the archive stops it with a message. A migrated directory refuses a second
migration, and an old writer that finds the directory refuses to run and sends nothing.

Recovery after a damaged or lost database. A file that fails SQLite's integrity check (or that SQLite calls malformed or not a
database) is moved aside with its `-wal` and `-shm` files as `project.db.corrupt-*`, and the newest backup that passes its own check
becomes the new `project.db`. Any other error (a busy file, a full disk, an input or output error) is a retry and moves nothing.
A restored, replaced or recreated database may lack calls made after its backup, so it is unconfirmed: `RECOVERY-REQUIRED` is written
first, every reservation is refused, and a `telegraph ask` says so. To recover by hand:

1. `tt-orchard db status` shows the state. Stop the supervisor, the web page and any telegraph command first: a restore refuses while another
   process has the database open.
2. `tt-orchard db restore backups/project-....db` puts a chosen backup in place. The old file and its `-wal` are kept as
   `project.db.replaced-*`. The ledger is then unconfirmed.
3. Find what is missing. Compare with the archive (`tt-orchard db export telegraph --from-archive`) and with the provider's usage page. Calls
   that failed or timed out leave no reply file, so only the provider can show them.
4. `tt-orchard db confirm-restore --note "how I checked"` ends the unconfirmed state. It first opens the database with its full recovery, refuses
   when the integrity check fails or a migration did not finish, adds a reservation at the worst case for every `replies/<id>.txt` that has no
   ledger record (`--no-replies` skips that), then clears the row and removes `RECOVERY-REQUIRED`. Only this command lets calls go out again. If it
   is killed between the two clears, the marker keeps refusing and running it again finishes.

### 5.9h Virtual spend: what the local models would cost at a hosted price

The outside helper (5.9g) has a real bill. The local models have none, so their work is hard to compare with it. `tt-orchard spend`
prices the local token use at a reference hosted model's rates so the two can be read side by side. The local figure is virtual:
nobody was charged, and it is never added to the real spend.

The agent logs hold one object per turn with `usage` (`prompt_tokens`, `completion_tokens`). Every turn re-sends the whole
conversation, so the prompt count is large. A hosted provider with prompt caching would bill most of those repeated tokens for much
less, so the figure is a comparison figure only. The reader counts these sources: `log/*.jsonl` agent logs (a kernel-probe attempt,
a bring-up stage) and the benchmark proxy's `requests.jsonl`. A turn that names a helper (a `call_id`, or `origin`, `source` or
`helper` set to telegraph or helper) is left out and counted, and the helper's ledger is never read. A malformed line, bytes that
are not UTF-8, a line over 2 MiB (its usage is read from the end of the line when it is there), a turn with no token counts, a link
and a file over the read caps are counted and shown as "Left out". The reader never raises and never follows links.

- `tt-orchard spend [DIR ...]`: the real helper spend (from the telegraph ledger) and the virtual local spend (turns, tokens, agent
  time from a kernel-probe `attempt.json`, and the dollars at each reference price) on separate lines. With no DIR it reads every
  run under `runs_root` of the bringup config. Reads only. Chip lease time is not recorded in these logs, so it is not shown.
  - `--json`: the same figures as JSON, in two keys (`real_helper_spend` and `local_virtual_spend`) with no combined total.
  - `--dir`: the telegraph ledger folder (default: `dir` in `[telegraph]`, else `~/.cache/tt-orchard/telegraph`).
  - `--telegraph-config`: read the tables from another TOML file (default: the bringup config).
- The `[virtual_spend]` table of the bringup config sets the prices. With no table the defaults apply. Keys: `reference` (the name
  in labels, default `claude-haiku-5-5`), `price_in` and `price_out` (dollars per million tokens, default 0.10 and 0.50), and
  `extra`, a list of further references, each with `name`, `price_in` and `price_out` (for example `claude-sonnet-5-5` at 2.0
  and 10.0). A misspelled key, a negative or non-finite price and a repeated name are refused.

  ```toml
  [virtual_spend]
  reference = "claude-haiku-5-5"
  price_in = 0.10
  price_out = 0.50
  [[virtual_spend.extra]]
  name = "claude-sonnet-5-5"
  price_in = 2.0
  price_out = 10.0
  ```
- In the web page a second figure sits beside the helper's spend meter, for example `Local ≈ $0.38 (virtual, at claude-haiku-5-5)`.
  It has a dashed outline and no state colour: amber and red on the helper meter mean real money only. It shows for the selected
  run, or for every listed log when no run is selected, and only when local logs with token counts exist. The Telegraph view has a
  "Local (virtual)" table with a row for each run and each kernel-probe output under `<runs>/kprobe`: turns, tokens, agent time and
  the cost at each reference. `GET /api/virtual-spend` (with `?run=NAME`) serves both, reads only, and returns no path.
- Checked against the kernel-probe round `rms5` (5 attempts, no kernel passed): 137 turns, 3,373,905 prompt and 78,468 completion
  tokens, which is $0.3766 at `claude-haiku-5-5` and $7.53 at `claude-sonnet-5-5`.

### 5.9i The Cans view: what each can has and what it lacks (read only)

`tt-orchard ui` has a Cans view (the "Cans" button next to Telegraph, address `#cans`). It lists one row per `config/can.*.toml` and shows, for each can:
name, kind, mesh and device count, the weights repository (a link) and its pinned revision, the card profile, whether a staged bundle is on disk, the
SHA256SUMS check, the gate result, the last boot result (decode tokens per second, start time, cache state), and the card's Expected performance and
Limitations rows. A row opens its details with the button in the Can column (Enter or Space).

The view only reads. It sends no request to the Hub, so it shows "not checked here" where a Hub revision or a published copy would be. It does not run
`can gate`, because the gate walks and hashes without a total limit and compiles every Python file in the bundle. It recomputes SHA256SUMS with limits (at
most 1 GiB hashed, 5,000 files, no link followed) and reads the card, and it shows the gate and boot results from an optional record.

```
tt-orchard can gate  OUT/NAME SPEC --state-dir DIR                     # also writes DIR/NAME.can-state.json
tt-orchard can boot  OUT/NAME SPEC --work WORK --state-dir DIR --cache-state empty   # under a gozer lease, as before
```

The page looks for bundles in `<runs folder>/cans/NAME` (or in `ORCHARD_CANS_DIR` when that variable is set before `tt-orchard ui` starts) and for the
record in `<that folder>/NAME.can-state.json`. A record names the SHA256SUMS digest it was written for. If the bundle has changed since, the page says the
record is for an earlier bundle and does not count it as passed. A can with a missing or broken piece shows that piece in words (no staged bundle, SHA256SUMS
missing, no gate recorded, spec refused with the loader's message). The design note is `docs/superpowers/specs/2026-11-02-canning-tab-design.md`.

### Keeping tt-orchard's tools current

`tt-orchard updates [--json] [--offline] [--refresh]` reports whether orchard is running on old tools. It is read only: it
installs, upgrades, pulls and restarts nothing, takes no lease and opens no chip. Each upgrade appears as text for a person to run.

For each tracked item the table shows what is installed or pinned here, the newest known upstream, the age of each, and a status:
`current`, `behind`, `newer-candidate` or `unknown (why)`. A failed or offline call gives an `unknown` row. Answers are cached for
6 hours (`--refresh` ignores the cache, `--offline` makes no network call and shows the last cache). The network calls go to Hugging
Face (with `HF_TOKEN` from the environment, sent to that host only), GitHub, public PyPI and the Tenstorrent S3 index, each with a
timeout and a shared 60-second budget.

| Item | Installed | Upstream |
| --- | --- | --- |
| Coder bundle (`raahemnabeel/qwen3-coder-next` and the fallback) | revision in `~/.cache/tt-model/installed.json` | latest Hugging Face commit |
| Coder candidates | the configured packages | repos by the same authors, and search hits, whose id contains a name in `family` (default `qwen3-coder`, `qwen3.5-coder`, `coder-next`) and that are not configured |
| tt-lang | the pin in `orchard/ttlang_pin.py` | newest tag, newest S3 dev wheel, public PyPI |
| tt-metal | `git describe` of the host tree | latest release |
| tt-model-manager, tt-cli, tt-gozer | `--version` | latest release, else newest tag, else the `[project] version` in `pyproject.toml` on the default branch (the row says so) |
| Skills checkout | `orchard.skillsfresh` | upstream main |
| SFPI | `dpkg-query` version of `sfpi` | apt candidate, plus the pin in the host tt-metal tree (`tt_metal/sfpi-version`) and the floor each installed tt-model bundle's ttnn declares |
| tt-kmd (kernel driver) | `modinfo -F version tenstorrent` | apt candidate for `tenstorrent-dkms` |
| tt-flash, tt-smi | the `.dist-info` folder of the venv that holds the script (no process is started) | public PyPI |
| Firmware bundle on the chips | the driver's sysfs file `tt_fw_bundle_ver` (does not open the device; read in a thread with a 3-second wait) | newest release in the public Atom feed of tt-system-firmware (the older tt-firmware repository is archived) |
| Reference venv: torch, transformers, tokenizers, safetensors, huggingface-hub | the `.dist-info` folders of the venv named by `reference_python` in the bringup config (or `--reference-python`) | public PyPI; a major-version jump is labelled `major: do not auto-upgrade` |

The host rows never run tt-smi and never open a chip. On 2026-11-22 tt-smi calls queued behind the kernel driver's mutex while another process
started a mesh, and a call stuck in the driver cannot be killed. The firmware version comes from the driver's sysfs file instead, in a daemon thread,
so a driver that does not answer gives `unknown (not read: ...)` and the command goes on. The only commands the report runs are `dpkg-query -W -f=${Version}`
and `apt-cache policy` for `sfpi` and `tenstorrent-dkms`, and `modinfo -F version tenstorrent`; any other argument raises `NotReadOnly`. The proposals for these rows
are text: `sudo apt install ...`, `uv pip install ...` and a pointer to the firmware release notes. Their "ready to farm" line is always `unverified`, because no verification
record covers host packages.

To follow a different coder family, set `family` (and `coder_packages` or `authors` if needed) in `config/updates.toml`. The flag `--updates-config` reads a different file.

Some items must move together. The rule table is `RULES` in `orchard/updates.py`; a row that is behind names the other members
and cites the rule.

| Rule | Members | Meaning |
| --- | --- | --- |
| R1 | tt-lang, tt-metal | A tt-lang commit builds against one tt-metal ref. A new tt-metal tag needs a tt-lang commit that builds on it (find it with `find-compatible-ttlang.sh` in the tt-lang repository). The verified pair is recorded in `orchard/ttlang_pin.py`. |
| R2 | tt-metal, tt-model-manager, coder | Bundles carry a tt-metal build; host ttnn and the bundle must agree on the release. |
| R3 | tt-model-manager, tt-cli | Upgrade together and rerun `tt doctor`. |
| R4 | sfpi, tt-metal, tt-model-manager | The host tt-metal tree pins one SFPI version and a bundle's ttnn declares a floor that its `install.sh` enforces; the host SFPI must meet both. |
| R5 | tt-kmd, firmware, tt-flash, tt-smi | No vendor table pairs these for newer releases (tt-metal's `INSTALLING.md` names floors only, read 2026-11-22). The report compares each with its newest release and invents no pairing. After a change, open a 1x4 mesh and run one port check. |
| R6 | the reference venv's packages | A change to torch or transformers can move reference logits: pin a reference, upgrade a copy of the venv and compare first. |

The "ready to farm" line says `verified` only when `config/verifications.json` (or `$ORCHARD_VERIFICATIONS`) holds a passing record
whose versions equal the new combination. Otherwise it says `unverified` and points at the smoke and probe kernel run. The file is
written by a person or a verification run after a real run, never by `updates`. Preflight prints one informational line when the
cache shows something behind or a candidate; it reads the cache only and never blocks.

The Models view of `tt-orchard ui` shows the same rows under "Updates", read from the cache file (`GET /api/updates`). Showing the rows reads the
file and runs nothing. A "Check now" button next to them runs `tt-orchard updates --refresh` on the machine that serves the page, which makes
network requests to public repositories on GitHub and to the Hugging Face Hub (the button's tooltip says so). The button is a POST that needs the
page's token and origin; it runs a fixed command with a scrubbed environment, a timeout of 4 minutes, one run at a time and at most one start a
minute; it shows only `ok`, `failed` with the exit code, `timed-out` or `could-not-start`, never the command's output; and it is off while the UI
listens on the network (`--lan`), where the text is the way to check (`tt-orchard updates --refresh` in a terminal).

To check once a day, run `tt-orchard updates --print-timer`. It prints a systemd user service and timer and a cron line as text and installs nothing.
The scheduled command is `updates --refresh --fail-when-unknown --json`: it needs the network and no lease, and it exits 3 when every row is unknown,
so a failed run shows in the status of the `tt-orchard-updates` service (the printed text names the command) and in the journal.

## 6. Lessons that will bite you

Each of these happened on the development machine. Details are in the
[run log](docs/run-logs/2026-10-hemmingway-1.md).

- **A server boots and returns gibberish.** Symptom: the first-boot check fails, and the answers
  are repeated nonsense tokens. Cause seen: a stale tensor cache built from an older snapshot of
  the weights. Fix: stop the server, move the package's tensor cache directory aside (do not delete
  it until you are sure), and boot again so it rebuilds. Converting weights into an empty cache
  took about 5 minutes on 2 chips (measured, with a warm kernel compile cache).
- **Never share a tensor cache between models or chip configurations.** The cache is keyed only by
  layer name and mesh, so another model's cache serves that model's weights with no error. The
  templates refuse a cache that is not empty and lacks a marker naming the model, and the
  supervisor refuses two configurations that share one.
- **A weights swap must set both `MODEL_WEIGHTS_DIR` and `HF_MODEL`.** The TT runtime takes its
  weights directory from `MODEL_WEIGHTS_DIR`, then `HF_MODEL`, then the path given to `--model`.
  With only `--model` changed, the chip loaded the base model's weights and still agreed with the
  new model's CPU reference on 25 of 32 tokens. With both set, it agreed on 30 of 32.
- **A cold first boot takes about 30 minutes.** Most of it is kernel compilation. A warm restart
  takes about 2 minutes. The harness's hardware tests run with the run's own home directory, so
  their compile cache starts cold. A 1,500-second health timeout was too short; the templates now
  wait 3,300 seconds.
- **Agents run with thinking off.** In thinking mode the Qwen3.8 model spent its whole token
  budget reasoning and never issued a command, with greedy decoding and with sampling. With
  thinking off, the same turn produced a correct command in a few hundred tokens. This was checked
  on one replayed turn, so it is an indication. `AGENT_THINKING` in `orchard/defaults.py` controls
  it.
- **Leases are per board.** gozer leases whole boards of two chips on a p300c, because the runtime
  expands `TT_VISIBLE_DEVICES` to the whole board. Asking for 1 chip gets 2. A 1-chip profile on a
  board lease can fail to start, because tt-model wants the device count to match the profile.
- **`gozer status` can be unreadable for about a minute while chips reset.** A reset opens every
  device on the box for about 42 seconds (measured), so the other board shows `BUSY-UNTRACKED`
  meanwhile. Wait, then read it again. Do not start another reset during that time.
- **One lease holder per board.** Only the supervisor should hold the boards it uses. Do not serve
  another model on those chips by hand during a run. If you need the chips, pause or abort the run
  first.
- **A stage skill that describes a script is too much for a local model.** Asked to write a
  400-line script, the agent explored for 60 turns and wrote nothing. Given tested template scripts
  and one small config file, the same step took 3.5 minutes. Write skills as close to scripts as
  you can.

## 7. Where things are

| Path | What |
|---|---|
| [`orchard/`](orchard/) | The supervisor package. Each module's docstring says what it owns and what it does not do |
| [`orchard/defaults.py`](orchard/defaults.py) | Every timing, budget and threshold, each labelled measured or choice |
| [`orchard/skills/`](orchard/skills/) | The stage skills and the template scripts they copy (delta triage, reference gate, weights swap, operator bundle). These skills live in this repository. It also holds [`operator-runbook.md`](orchard/skills/operator-runbook.md), which is for whoever watches a run and is not a stage skill |
| [`orchard/status.py`](orchard/status.py), [`orchard/operator_checks.py`](orchard/operator_checks.py) | The read-only `status` command and the post-run checks |
| [`orchard/webui.py`](orchard/webui.py), [`orchard/web/`](orchard/web/) | `tt-orchard ui`: the browser page and its server |
| [`orchard/package_templates/`](orchard/package_templates/) | The script each stage 7 package carries (`prepare_model_dir.py`) and stage 7's boot check (`verify_bundle.py`) |
| [`config/tiers.example.toml`](config/tiers.example.toml) | The example tier config |
| [`tests/`](tests/) | The test suite and its fakes |
| [`docs/superpowers/specs/2026-10-01-orchard-design.md`](docs/superpowers/specs/2026-10-01-orchard-design.md) | The design spec |
| [`docs/superpowers/plans/`](docs/superpowers/plans/) | The implementation plans |
| [`docs/runbooks/hardware-validation.md`](docs/runbooks/hardware-validation.md) | Runbook for the hardware checks, the park check, the first run and stage 4 |
| [`docs/runbooks/driver-build-report.md`](docs/runbooks/driver-build-report.md), [`docs/runbooks/driver-review-findings.md`](docs/runbooks/driver-review-findings.md) | How the hardware-check driver was built and what its safety review found |
| [`docs/README.md`](docs/README.md), [`docs/proofs.md`](docs/proofs.md) | The documentation index, and each claim in this README with its evidence and what has not been shown |
| [`docs/test-tiers.md`](docs/test-tiers.md) | The test markers, the guards and the diff selector (`scripts/tests_for_diff.py`) |
| [`docs/pr-hardening-checklist.md`](docs/pr-hardening-checklist.md), [`docs/safe-reading.md`](docs/safe-reading.md) | The twelve items every pull request answers, and the guards for reading files that other programs wrote |
| [`docs/runtime-hazards.md`](docs/runtime-hazards.md), [`docs/bundle-capabilities.md`](docs/bundle-capabilities.md), [`docs/text-runtime.md`](docs/text-runtime.md) | Runtime hazards reported by published cards, the bundle capabilities file stage 0 reads, and the text-model runtime route |
| [`docs/runbooks/qwen4-drop-day.md`](docs/runbooks/qwen4-drop-day.md) | The release-day runbook for a new Qwen release |
| [`docs/run-logs/2026-10-hemmingway-1.md`](docs/run-logs/2026-10-hemmingway-1.md) | The log of the first real run |
| [`docs/analysis/qwen3-5-122b-analysis.md`](docs/analysis/qwen3-5-122b-analysis.md) | Analysis: Using Qwen3.5-122B-A10B with tt-orchard |
| [`docs/analysis/qwen3-5-122b-comparison.html`](docs/analysis/qwen3-5-122b-comparison.html) | Visual comparison: 27B vs 122B model requirements |
| [`docs/canning.md`](docs/canning.md), [`docs/can-cards.md`](docs/can-cards.md), [`config/can.*.toml`](config/), [`pkgsrc/`](pkgsrc/) | Packaging a brought-up model as a thin bundle by hand: the spec, the ASGI adapter, the card and the commands (used for Olmo-Hybrid-7B, MiniCPM3-4B and the other cans) |
| [`scripts/can_cad/`](scripts/can_cad/), [`scripts/olmo_hybrid/`](scripts/olmo_hybrid/) | The scripts behind the Berkelium two-chip package and the Olmo-Hybrid-7B can: benchmark clients, the CadQuery checker, card generators |
| [`docs/qwen4-faux.md`](docs/qwen4-faux.md), [`examples/qwen4_faux_quickstart.py`](examples/qwen4_faux_quickstart.py) | The Qwen4-shaped test checkpoints (tiny random-weight and franken): the layer, its equations, the config keys, the tensor map, what is verified and what is assumed, and a CPU quick start |
| [`docs/releases.md`](docs/releases.md), [`changes/`](changes/) | How the version number is computed from change fragments, and how a release is cut |
| [`CLAUDE.md`](CLAUDE.md) | The decisions and standing rules |
| [`docs/project-log.md`](docs/project-log.md) | The dated project log: what was done, found and left open |

### Add or change a stage skill

A skill is a Markdown file found by name: `<dir>/<name>.md` or `<dir>/<name>/SKILL.md`. The
supervisor searches `orchard/skills/` first, then each `--skills-dir` in order. The stage table in
`orchard/stages.py` names the skill each stage uses. To change what a stage asks of the agent, edit
its skill. To change what passes, edit the stage's gate function in `orchard/stages.py` and its
tests.

Keep skills short and concrete. Give the agent tested scripts to copy and a small config file to
fill in. A skill longer than 40,000 characters is cut (`SKILL_CHARS`). A running supervisor keeps
the code and skills it loaded at start; to load a change into a paused run, use `kill -9` and
restart (see [5.4](#54-recover-after-a-crash)).

### Versions and releases

A pull request does not edit a version field. It adds one file, `changes/<branch-slug>.toml`, that names the
version the feature claims and says in one sentence what it does:

```bash
python3 scripts/version.py new my-feature      # writes changes/my-feature.toml; edit its summary
python3 scripts/version.py check
```

The version that `tt-orchard --version` and the web page report is the highest target in `changes/`, or `RELEASE`
(the last released version, one line in `orchard/__init__.py`) when there is none. Two features may claim the same
number. A release is cut with `python3 scripts/version.py release`, which writes the release notes and prints the
tag commands for a person to run. See [`docs/releases.md`](docs/releases.md) for the steps and for moving an open
pull request to fragments.

### Run the tests

```bash
python3 -m pytest -q
```

Run one file with `python3 -m pytest -q tests/test_stages.py`. New guards in this repository are
checked by mutation: remove the guard, watch a test fail, then restore it.

## 8. Safety and license notes

- The harness never pushes, uploads or publishes. A run ends at "ready for operator review". The
  packaging code runs `tt-model package-thin` only with `--out` and writes publish commands as
  text. Agents may not run `tt-model package` or `package-thin` at all, because given a repo id
  both upload.
- Every model endpoint must be on the same machine. The tier loader refuses any other host.
- The license of a packaged model comes from the new model's own Hugging Face card and is carried
  into the package card. A license the code cannot name counts as non-commercial. A fine-tune can
  carry a different license from its base model: Hemmingway-1 is CC BY-NC 4.0 and its base is
  Apache 2.0.
- The command runner is a best-effort guard (see [5.7](#57-what-the-command-runner-does-not-stop)).
  No adversarial search for ways around it has been done.
- gozer cannot see device handles held by another user's processes, such as a root-owned
  container. The supervisor confirms with docker, ps and the server's port that a server has
  stopped before it resets a board.

## 9. License

This project is licensed under the **Apache License 2.0**. See the [LICENSE](LICENSE) file for details.
Source files carry an SPDX header (`Apache-2.0`, copyright Tenstorrent USA, Inc.).

### License understanding

This software assists in programming Tenstorrent products. However, making, using, or selling hardware,
models, or IP may require the license of rights (such as patent rights) from Tenstorrent or others. See
[LICENSE_understanding.txt](LICENSE_understanding.txt) for details.

### Other licenses

The supervisor uses only the Python standard library. The models and tools it drives (tt-gozer, tt-model,
ollama, the coder and the model being brought up) have their own licenses. A packaged model keeps the
license of its own Hugging Face card (section 8).
