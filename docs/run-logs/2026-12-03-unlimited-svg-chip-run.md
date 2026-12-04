# Unlimited-SVG decoder port: first chip run, 2026-12-03

The port (`scripts/unlimited_svg/ttnn_port.py`) ran on one board under a gozer lease with `scripts/unlimited_svg/hw_test.py`, against the Hugging Face CPU captures described in `2026-12-03-unlimited-svg-mirror.md`. The lead ran the ladder (layers 1, layers 2, full) and then the other captures, and kept the raw JSON, output and error files outside the repository (`~/orchard-runs/unlimited-svg/hw-results/`). The next section says exactly which file validates which code and options; every statement below about "the chip run" is limited by it.
Rung times of the ladder were 67, 75 and 66 s wall.

## What each result file is, and what it validates
One row per saved result file. "Code" is tied to a commit by the start time of the run (`ladder.log` and `more.log` hold the epoch seconds), the commit times of this branch and the `thresholds` recorded inside each JSON, which show which version of the verdict judged it. The working tree of the run was not hashed, so an uncommitted edit cannot be excluded; the evidence for the code version is the timing and the recorded thresholds.

| file | started | `hw_test.py` that ran it | `ttnn_port.py` that ran it | options | judged at the time against | verdict at the time | verdict re-judged now (`compute_verdict`, this branch) | host load |
|---|---|---|---|---|---|---|---|---|
| `r1.json` | 15:01:40 | `289cb60c` (first commit, 14:57:41) | `289cb60c` | layers 1, router host, `decode_attn` sdpa, bf16 experts, `max_len` 2048, 8 decode steps, shapes capture | prefill layer 0.995, logits 0.995, decode logits 0.99 (no decode-layer or finiteness check) | pass | pass | not recorded |
| `r2.json` | 15:02:47 | `289cb60c` | `289cb60c` | layers 2, otherwise as `r1` | as `r1` | pass | pass | not recorded |
| `full.json` (shapes) | 15:04:02 | `289cb60c` | `289cb60c` | layers 12, otherwise as `r1` | as `r1` | pass | pass | not recorded |
| `full-chart.json` | 15:06:20 | `289cb60c` | `289cb60c` | layers 12, chart capture | as `r1` | pass | pass | not recorded |
| `full-icon.json` | 15:07:55 | `289cb60c` | `289cb60c` | layers 12, icon capture | as `r1` | pass | pass | not recorded |
| `full-flow.json` | 15:09:30 | `289cb60c` | `289cb60c` | layers 12, flow capture | as `r1` | pass | pass | not recorded |
| `full-shapes-bfp8.json` | 15:10:37 | `2e2da67d` (committed 15:10:26) | `2e2da67d` | layers 12, shapes capture, **bfp8 experts**, otherwise as `r1` | the four thresholds including decode layer 0.99, and the finiteness and completeness checks | **fail**: prefill logits cosine 0.98853 < 0.995 | **fail**, same reason | not recorded |

Notes on the table:
- `ttnn_port.py` is identical in `289cb60c` and `2e2da67d` except two lines that refuse an `n_layers` outside 1 to 12, and it is unchanged since on this branch. So the six host-router results validate the `ttnn_port.py` on this branch. The `hw_test.py` code that reads, compares and times (prefill, taps, decode loop) is unchanged since `289cb60c`; the changes since are the verdict function (`2e2da67d`) and command-line and result-file handling (`cb4058dd`, `c2810522`, `7e47439a`). Those later changes were exercised through the stand-in and the verdict tests only, not on a chip.
- The first six results were judged by the original verdict, which did not check decode layers or non-finite values. Their "re-judged now" column is an offline re-reading of the saved numbers with the current `compute_verdict` (decode layers at 0.99, finite metrics, complete layers and steps). It is not a new run. The bfp8 run was judged by the stricter verdict at the time.
- Host load is not recorded by `hw_test.py` and not in the result files. The lead reported a load average of 50 to 100 for these runs, in a message and not in a file. The times in the files (`prefill_seconds`, `decode_seconds_per_step_with_readback`) include a host read back of every layer and the first-run kernel compilation and are not speeds.
- Worst numbers per file, from the JSON: prefill layer cosine 0.99999 (`r1`), 0.99998 (`r2`), 0.99858 (shapes), 0.9984 (chart), 0.99864 (icon), 0.99863 (flow), 0.99815 (bfp8); decode layer cosine 0.99977, 0.9989, 0.99262, 0.99728, 0.99545, 0.99801, 0.9913; prefill logits cosine 0.99772, 0.99506, 0.99845, 0.99712, 0.98853 (full runs in the same order, shapes first); decode logits cosine (worst of 8) 0.99355, 0.99746, 0.99676, 0.99858, 0.99339; decode top-1 8 of 8 on every full run.

What these results validate, and what they do not:
- Validated on a chip, on the code now on this branch: the host-router path of `ttnn_port.py` (host router in float32, per-expert gather with float32 accumulation, SDPA decode attention, bf16 expert weights, `max_len` 2048) for the full 12-layer model on four captures (shapes, chart, icon, flow) and for one and two layers on shapes, each with 8 teacher-forced decode steps, each at or above the thresholds in the table. Nothing else.
- Not validated on a chip by these files: `router="device"`, `decode_attn="matmul"` (neither was needed; both ran through the stand-in only), any `max_len` other than 2048, more than 8 decode steps, and any path that is not the legacy host-router one. The bfp8-expert variant ran and failed the prefill logits threshold (0.98853), so it is not validated; its decode top-1 matched 8 of 8.
- The traced, sparse and static decode paths of PR 911 and the encoder and server of PR 913 are not covered by these files. PR 911's paths were validated by their own runs (`bench-sparse.json`, `bench-dense-quiet.json`, the layer sweep `bench-L1.json`, `bench-L4.json`, `bench-L8.json` and the prefill timings, all in the same results directory; numbers in `2026-12-03-unlimited-svg-decode-trace.md` on that branch). PR 913's server and encoder results are in its own run log.

## Result, shapes capture, full model

| quantity | chip | CPU bf16 mirror, free-running (for scale) |
|---|---|---|
| prefill layer cosine, layer 0 | 0.99999 | 1.0 |
| prefill layer cosine, layer 11 (worst) | 0.99858 | 0.99899 |
| prefill layer relative error, layer 0 to layer 11 | 0.5 percent to 5.4 percent | 0.0 to 4.5 percent |
| prefill logits cosine, top-1 | 0.99772, 127993 (equals the reference) | 0.99964, 127993 |
| decode top-1 against the reference's next id (teacher-forced ids), 8 steps | 8 of 8 (126942, 6900, 2272, 4771, 8396, 21, 3964, 17) | 8 of 8 |
| decode logits cosine, steps 0 to 7 | 0.9936 to 0.99997 | 0.9953 to 0.99999 |
| decode layer cosine, worst (step 1, layer 11) | 0.9926 | 0.9996 (fp32 mirror: 0.9942) |
| router expert-set match, prefill, layer 1 to layer 11 | 0.959 falling to 0.652 | 0.976 falling to 0.715 |
| weight load | 4.7 s | |
| prefill, as `hw_test.py` times it | 52 s, including a read-back of every layer, the first-run kernel compilation and a host load average of 50 to 100 | |
| decode | 0.28 to 0.48 s per step including a read-back of every layer | |

The decode and prefill times are not speeds: the test reads back the hidden state after every layer, the first prefill compiles kernels, and the host was busy. A later run on a quiet host without the read backs measured the same prefill at 0.3 s warm and 0.5 s cold (`2026-12-03-unlimited-svg-decode-trace.md`). `prefill_seconds` in the result files is the duration of the parity test, not of a prefill.
The chip's layer cosines sit a little below the bf16 mirror's, within the noise the mirror shows between its bf16 and fp32 runs. The router match falls with depth for the reason it does on the CPU (near-ties flip and the hidden states drift).

## Other captures (full model, same settings)

| capture | prefill layer cosine, worst | prefill logits cosine, top-1 | decode top-1 | decode logits cosine, worst | decode layer cosine, worst | router match layer 1 to 11 | prefill |
|---|---|---|---|---|---|---|---|
| shapes | 0.99858 | 0.99772, equal | 8 of 8 | 0.99355 | 0.99262 | 0.959 to 0.652 | 52 s |
| chart | 0.9984 | 0.99506, equal | 8 of 8 | 0.99746 | 0.99728 | 0.968 to 0.65 | 74 s |
| icon | 0.99864 | 0.99845, equal | 8 of 8 | 0.99676 | 0.99545 | 0.96 to 0.706 | 78 s |
| flow | 0.99863 | 0.99712, equal | 8 of 8 | 0.99858 | 0.99801 | 0.956 to 0.688 | 49 s |
| shapes, bfp8 experts (failed the verdict) | 0.99815 | 0.98853, equal | 8 of 8 | 0.99339 | 0.9913 | 0.959 to 0.584 | 90 s |

The chart prefill logits cosine, 0.99506, is 0.00006 above the 0.995 threshold. The flow capture and the bfp8 variant (further down) finished after this table was first written.

## Review of the verdict logic (PR 909)

Copilot found that the verdict in `hw_test.py` (1) passed a NaN metric, because `NaN < threshold` is false, (2) never checked decode layers in a partial-layer run, and (3) let `--layers 0` build an empty decoder. All three held and are fixed with tests
(`tests/test_unlimited_svg_hw_verdict.py`, `tests/test_unlimited_svg_port.py::test_port_refuses_bad_settings`); each guard was removed in turn and a test went red. The verdict is now a function of the result dictionary (`compute_verdict`), so a saved result can be judged again offline.
It also fails a missing prefill layer, decode step or decode layer.

Re-judging the saved chip results with the fixed verdict (table above): `r1.json`, `r2.json` and the shapes, chart, icon and flow full runs pass; the bfp8 run fails on its prefill logits cosine. Decode layers were recorded in every file.
One threshold needed a decision. Holding decode layers to the prefill floor of 0.995 fails the shapes run (layer 9 at step 0 is 0.99495, layer 11 at step 0 is 0.99365, layer 11 at step 1 is 0.99262) although all 8 tokens match. A decode layer is a single 1,280-vector, so one routing flip moves it more than it moves a prefill layer, and the CPU fp32 mirror also reaches 0.9942 there. Decode layers therefore have their own floor, `DECODE_LAYER_COS_MIN` = 0.99, the same as the decode logits. A NaN or a cosine of -1 still fails.

## Fixes after the second Copilot review
- `--decode-steps` below 1 is refused before the device opens (with none, the decode loop and its checks do not run, so matching prefill alone had passed); `compute_verdict` also fails a count that is below 1 or not a whole number, so a saved result cannot be re-judged as a decode pass either. Fractional values were already refused by argument parsing.
- A failure to close the device no longer loses the result: the teardown traceback is kept as `teardown_crash` next to the run's own `crash`, the verdict fails with the reason "teardown failed", the result is still written and the exit status is 2. A stale file at `--out` is moved aside at the start of the run (see the fourth-review section: it was first deleted, which also destroyed evidence on a help request), so an older pass cannot be mistaken for this run's result.
- The teacher-forced mirror numbers for the chart, icon and flow images were added to `2026-12-03-unlimited-svg-mirror.md`.

## Fixes after the third Copilot review
- A saved result that records a `crash` or a `teardown_crash` always fails when it is judged again offline (`compute_verdict`), however clean its comparisons are. Before, only a run's own exit path set the verdict, so re-judging a stored JSON could pass it.
- `tests/test_unlimited_svg_hw_verdict.py` imports `hw_test`, which imports torch, and torch is not a project dependency. The file now skips itself without torch (`pytest.importorskip` before the import) instead of failing collection and stopping the run. `tests/test_unlimited_svg_collect_without_torch.py` collects every `tests/test_*unlimited_svg*.py` file in a child process in which `import torch` fails and requires that nothing errors. It was checked in a bare virtual environment with only pytest installed.

## Fix after the fourth Copilot review
The stale `--out` removal added after the second review ran before argument parsing, so `hw_test.py --out result.json --help`, a usage error or a mistyped flag deleted an existing `result.json`: saved hardware evidence lost to a help request. The pre-parser is gone. Now `--help` and usage errors exit in argparse before anything on disk is touched. Once the arguments have parsed, an existing `--out` is renamed to `<out>.previous` (replacing an older `.previous`), so no older pass stands for this run and the evidence is kept. The rename happens before the value checks, so a refusal such as `--decode-steps` below 1 has already moved the old result and leaves nothing at `--out`; a test pins that order.
