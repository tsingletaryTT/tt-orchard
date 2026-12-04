# Unlimited-SVG decoder port: first chip run, 2026-12-03

The port (`scripts/unlimited_svg/ttnn_port.py`) ran on one board under a gozer lease with `scripts/unlimited_svg/hw_test.py`, against the Hugging Face CPU captures described in `2026-12-03-unlimited-svg-mirror.md`.
Settings: `decode_attn` sdpa, `router` host, bf16 experts, `max_len` 2048. No fallback was needed. The lead ran the ladder (layers 1, layers 2, full) and kept the raw JSON, output and error files outside the repository.
Rung times were 67, 75 and 66 s wall.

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

The chart prefill logits cosine, 0.99506, is 0.00006 above the 0.995 threshold. The flow capture and the bfp8-expert variant were still running when this log was written.

## Review of the verdict logic (PR 909)

Copilot found that the verdict in `hw_test.py` (1) passed a NaN metric, because `NaN < threshold` is false, (2) never checked decode layers in a partial-layer run, and (3) let `--layers 0` build an empty decoder. All three held and are fixed with tests
(`tests/test_unlimited_svg_hw_verdict.py`, `tests/test_unlimited_svg_port.py::test_port_refuses_bad_settings`); each guard was removed in turn and a test went red. The verdict is now a function of the result dictionary (`compute_verdict`), so a saved result can be judged again offline.
It also fails a missing prefill layer, decode step or decode layer.

Re-judging the saved chip results with the fixed verdict: `r1.json` (layers 1), `r2.json` (layers 2), the shapes, chart and icon full runs all still pass. Decode layers were recorded in every file.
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
