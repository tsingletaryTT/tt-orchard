# Unlimited-SVG: static and traced decode on a chip, 2026-12-03

Code: branch `unlimited-svg-trace` (`moe_decode="dense"`, `decode_static`, `enable_trace`, `scripts/unlimited_svg/bench_decode.py`). One board under a gozer lease held by the lead, `bench_decode.py --moe-decode dense --steps 48 --warmup 8`, shapes capture only, trace region 256 MB, `max_len` 2048.
All three variants worked on the first run with no op failures. The `dense_loop` form was not run.

## Conditions of the first run (load 52 to 62; superseded by the quiet-host section below)
The host was busy during the run: load average 61.98 before and 59.78 after the `legacy` variant, 55.24 and 55.52 for `static`, 54.14 and 51.80 for `traced`. Treat the times as upper bounds for a quiet host and rerun on one before quoting them outside this log.
Each variant started from its own prefill of the capture's embeddings and decoded the capture's greedy ids as given (identical work at identical positions). Time per step is wall time around the whole call: input copies, device work and the read back of the logits. The median is over steps 9 to 48 (40 measured steps).

## Result

| variant | median step | tokens per second | min to max step | top-1 equals the capture's next id | first-8 logits cosine, worst |
|---|---|---|---|---|---|
| `legacy` (host router, untraced) | 0.275 s | 3.6 | 0.162 to 0.453 s | 48 of 48 | 0.9936 |
| `static` (device router, untraced) | 0.092 s | 10.9 | 0.064 to 0.230 s | 48 of 48 | 0.9946 |
| `traced` | 0.051 s | 19.6 | 0.048 to 0.066 s | 48 of 48 | 0.9946 |

Traced logits equal untraced static logits on the first 8 steps (cosine 1.0, `torch.equal` true). The first static step took 25 s (kernel compilation); the first traced steps took 0.05 to 0.07 s. Weight load took 65 s (stacked experts included).
The static form is 3.0 times faster than the host-router decode and the trace adds 1.8 times on top, 5.4 times in all. The traced run also has the narrowest spread (0.048 to 0.066 s), which fits host-side work being the source of the step-to-step variation (the host was also loaded).

## Reading the number
The dense step reads about 4.8 GB of expert weights per token plus about 0.5 GB of the rest. At 0.051 s that is roughly 100 GB/s, well under what the DRAM can deliver, so the traced step is limited by something other than weight traffic. Candidates, none tested: the default program configuration of the 64-batch matmuls (MiniCPM3's per-head batched matmuls were about ten times faster with an explicit one-batch-per-core configuration), the fp32 elementwise and reduction ops on the 64 expert outputs, and the lm head (330 MB). A step profile would say which.

## Quiet-host results (load 3 to 6): these are the numbers to quote
Same code, same shapes capture, one board, 48 steps with the first 8 left out (40 measured), host load average read before and after each variant. Raw files: `bench-sparse.json` (legacy, static, traced with `--moe-decode sparse`) and `bench-dense-quiet.json` (static and traced with `--moe-decode dense`); both under `~/orchard-runs/unlimited-svg/hw-results/` and not committed.

| variant | median step | tokens per second | min to max step | load before / after | top-1 equals capture | first-8 logits cosine, worst |
|---|---|---|---|---|---|---|
| host-router decode (`legacy`) | 0.0377 s | 26.5 | 0.033 to 0.045 s | 3.24 / 4.42 | 48 of 48 | 0.9936 |
| dense, static | 0.0485 s | 20.6 | 0.048 to 0.050 s | 6.24 / 6.24 | 48 of 48 | 0.9946 |
| dense, traced | 0.0476 s | 21.0 | 0.047 to 0.049 s | 6.24 / 5.90 | 48 of 48 | 0.9946 |
| sparse, static | 0.0157 s | 63.5 | 0.0154 to 0.0193 s | 4.42 / 4.42 | 48 of 48 | 0.9946 |
| sparse, traced | 0.0153 s | 65.4 | 0.0152 to 0.0157 s | 4.71 / 4.71 | 48 of 48 | 0.9946 |

Traced logits equal untraced logits on the first 8 steps (`torch.equal` true for both the dense and the sparse run). `sparse_matmul` ran with the program configuration written from the op's own tests, with no change, on the first run. The first sparse static step took 1.8 s (compile). Weight load took 5.3 s.

Correction to the table of the first run. The 3.6, 10.9 and 19.6 tokens per second above (legacy, static, traced) were taken at load 52 to 62 and are inflated by that load. The host-router decode is 7 times faster on a quiet host (0.275 s then, 0.0377 s now) and the dense static step is 1.9 times faster (0.092 s then, 0.0485 s now). The dense traced step barely moved (0.051 s then, 0.0476 s now), so it was already limited by the device and not by the host.

What the quiet numbers say:
- The gain over the host-router decode comes from reading six experts per layer where the dense step reads 64. The sparse step is 2.4 times faster than the host-router decode (0.0153 s against 0.0377 s) and 3.1 times faster than the dense step (0.0476 s).
- Tracing gains little once the step has no host traffic. Sparse traced is 0.0153 s and sparse untraced is 0.0157 s, a gain of 0.4 ms (2.5 percent). Dense traced against dense static is 0.8 ms. With tracing the spread between steps narrows (0.0152 to 0.0157 s). That is the clearest effect of tracing here.
- The dense static step, which routes on the device and runs all 64 experts, is slower than the host-router decode on a quiet host (0.0485 s against 0.0377 s). The host-router decode runs only the six chosen experts and pays for eleven read backs, and the dense step reads about 4.8 GB of expert weights per token. The 11 ms difference is the weight traffic of the dense form over the host round trips on a quiet machine. The device router itself is not shown to be slow here; the sparse step uses the same router and runs in 15.3 ms.
- The dense step moves about 5.5 GB per token in 47.6 ms, about 116 GB/s. The sparse step moves about 1.2 GB in 15.3 ms (0.45 GB of experts plus about 0.7 GB of the rest, computed from the weight sizes), about 75 GB/s. Neither is near the DRAM rate, so both are limited by something other than bytes moved.

## Sparse step (CPU only, written after the chip run above)
`moe_decode="sparse"` runs only the six experts the router picks. The router returns exactly six probabilities and six expert ids (`ttnn.topk` with `stable=True`, ids as `uint16` in row-major layout). `ttnn.sparse_matmul` in its indexed (gather) mode then multiplies the one token row with those six experts of the stacked `[1, 64, K, N]` weights. Gate and up give a compact `[1, 1, 1, 6, 1, 896]` output, and the down projection takes that compact input (`is_input_a_sparse=True`). The six rows are weighted by the bf16 router probabilities (not renormalised) and summed in float32. The expert weight read per token falls from about 4.8 GB to about 0.4 GB (6 of 64 experts in each of 11 layers, bf16). That figure is arithmetic on the weight sizes, not a measurement.

Evidence at the time of writing was the stand-in; the quiet-host chip run above has since run it. `tests/test_unlimited_svg_trace.py` runs the sparse step against the host-router decode, the mirror, an eager-versus-replay trace comparison and the no-host-traffic capture check. Two sparse-only tests check which experts were read (the stand-in records the ids of every `sparse_matmul` call) and that the router returns the host router's ids and weights. The stand-in's `sparse_matmul` raises when the indices are not an on-device `uint16` row-major tensor, when the `sparsity` operand is missing or not bf16 row-major, and when the program config is not a one-dimensional multicast one. These are the conditions listed in the op's own tests and docs in tt-metal; the real op may impose more.
Mutations that each turned a test red: indices left in tile layout, indices not converted to `uint16`, the router picking seven experts, routing weights left out, routing weights in reversed order, down projection given the dense layout, shared MLP left out, the up projection reading the gate weights, `sparsity` operand missing, program config without multicast, and a stand-in that ignores the indices. The first pass of this mutation run was invalid: an edit to an older test had also changed one sparse test to use a bad mode name, so that test failed on the unmutated code and the runs stopped at the first failure. The suite was rerun green (18 of 18), and the eleven mutations were rerun without stopping at the first failure; each one turns three to six sparse tests red, and the result is the one stated here.

## Prefill: measured, and a correction to the 49 to 78 s figures
Measured on a quiet host (load 2.4 to 3.6; shapes capture, 1,060 tokens padded to 1,088 rows, no per-layer read back, `bench_decode.py --layers 12 --moe-decode sparse --variants traced --prefill-timing`; files `bench-prefill-loop.json` and `bench-prefill-dense.json`). The first number is the first prefill in the process (cold program cache), the second is the next one in the same process.

| prefill MoE | first prefill | second prefill | load | decode median step after it | top-1 equals capture | first-8 logits cosine, worst |
|---|---|---|---|---|---|---|
| expert loop (`loop`, the port's prefill) | 0.517 s | 0.305 s | 2.39 | 15.7 ms | 48 of 48 | 0.9946 |
| dense-masked (tried, removed) | 2.72 s | 0.422 s | 3.55 | 15.2 ms | 48 of 48 | 0.9946 |

A prefill of 1,060 tokens takes about 0.3 s warm and about 0.5 s cold with the loop form.
The 49 to 78 s figures that earlier versions of this log, the PR 909 and 911 text and the proposal that stood here described as slow prefill are not prefill speeds. They are `prefill_seconds` from `hw_test.py`, which times the prefill together with a host read back of the hidden state after every layer (for the per-layer parity check), on a host with load average 50 to 100 and with the kernel cache cold. They say how long the parity test takes, which is its own cost. Prefill is not a main cost of this model on a chip.
The analysis that stood here ("device work under a second, the cost is the expert loop and compile") was right about the device work and wrong about the loop: the loop form takes 0.3 s once warm, so about 6,300 ops and 1,900 uploads cost well under a second on a quiet host. The earlier numbers were load and read backs.

The dense-masked prefill MoE (one routing-weight upload and about ten ops per MoE layer, all 64 experts as batched matmuls over the stacked weights) was built on the stand-in as `prefill_moe="dense"` (commit 0a2b9ca7) and then measured. It is slower: 0.422 s against 0.305 s warm, and 2.72 s against 0.517 s cold. It also needs the stacked weights loaded for the prefill. It was removed afterwards, with its four tests and the `--prefill-moe` flag, because it has no use. The default was always the loop. `bench_decode.py --prefill-timing` stays, since it is how the numbers above were taken.

## Where the 15 ms of the sparse step goes
Measured layer sweep (sparse traced, one board, quiet host, load 2.5 to 3.0 for the three short runs; `bench-L1.json`, `bench-L4.json`, `bench-L8.json`, and the 12-layer run `bench-sparse.json` at load 4.7). Only the step time means anything here, since the logits of a short decoder are not the model's.

| layers | median step | step per added layer from the row above |
|---|---|---|
| 1 (the dense layer, lm head, fixed ops) | 4.16 ms | |
| 4 | 7.72 ms | 1.19 ms |
| 8 | 11.3 ms | 0.90 ms |
| 12 | 15.3 ms | 1.00 ms |

A straight line through the four points gives 1.0 ms per layer and a fixed cost of about 3.4 ms (the 4 to 8 segment alone gives 0.9 ms and 3.3 ms; the segments scatter between 0.9 and 1.2 ms). The 12 layers account for about 11 to 12 ms of the 15.3. The fixed part, about 3.4 ms, is the lm head (331 MB), the embedding lookup, the final norm and the input copies.

What the per-layer figure says:
- A MoE layer reads about 68 MB (41 MB routed experts, 13 MB attention, 14 MB shared MLP). At the DRAM rate (floor of about 3 ms for 1.15 GB per step, 400 GB/s) that is 0.17 ms; at the 136 GB/s the dense batched matmuls reached it is 0.5 ms. The layer takes 1.0 ms. So weight reads at the batched-matmul rate account for about half a layer, and the rest, about 0.5 ms for 53 ops, is about 10 microseconds an op. Weight reads at the DRAM rate would leave 0.8 ms for the ops, about 16 microseconds each. The measurement does not say where between those two the truth is. It does say that neither the ops nor the weight reads alone explain the layer.
- The fixed 3.4 ms is more than the lm head needs at the DRAM rate (0.8 ms) and about what it needs at 136 GB/s (2.4 ms). The lm head matmul is a candidate of its own: one op, about 2 ms at stake.

Op-count cuts, ranked by the saving I expect per layer (ops removed times about 10 to 16 microseconds, times 11 layers), with the caveat that typecasts, reshapes and permutes are cheaper than a matmul and the per-op figure is an average:
1. Weight and sum the six expert rows with one matmul (`[1,1,1,6]` weights against `[1,1,6,1280]` rows) in place of typecast, transpose, permute, typecast, multiply and sum (6 ops become 2 with the reshape). About 4 ops a layer, 0.5 to 0.7 ms in all. Same bf16 inputs as now, float32 accumulation through the HiFi4 config, so the numbers should not move. Checkable on the stand-in.
2. Rotary embedding on q and k together (concatenate the heads, one rope, slice) in place of two ropes of four ops each. Net about 2 to 3 ops a layer, 0.3 to 0.5 ms in all. Checkable on the stand-in. The dedicated fused rotary op would replace all eight ops with one (about 1 ms in all) but needs a different weight layout and a sharded input, which the stand-in cannot check.
3. Fused gate and up for the shared MLP (one linear and a split, saves 0 to 1 op) and for the routed experts (one `sparse_matmul` over a stack with the two weights joined, saves one op of 41 MB): 0.1 to 0.3 ms in all. Low value.
4. Fused q, k, v linear: removes two linears and adds two slices, so no change in op count; worth it only together with a head-splitting op. Not recommended on its own.
Together items 1 and 2 are worth about 1 ms of 15.3 (6 percent). Op-count cuts cannot bring the step near the 3 ms floor. A 2x gain needs the matmuls to run closer to the DRAM rate.

Cuts that are not op-count, and likely larger:
- A better matmul configuration for the lm head (`[1, 1280] x [1280, 129280]`): up to about 2 ms if it reaches the DRAM rate. The DRAM-sharded matmul is the usual choice for M=1.
- A larger `in0_block_w` in the `sparse_matmul` program configuration (1 now, as in the op's own tests): the routed experts are 41 MB a layer, 0.45 GB a step, 3.3 ms at 136 GB/s.
- Lower precision for weights: bfp8 halves the bytes. The earlier bfp8-expert prefill run failed the logits threshold (prefill logits cosine 0.98853 against 0.995 on the shapes capture), so this needs its own accuracy check against the capture's 48 tokens and is the operator's call.
One profile of the traced step with per-op device times (`tt-perf-report` on the profiler output) would rank these directly and replace the averages above.

## Decision and next step
65 tok/s traced is enough for the package, and the op-count cuts above are worth about 6 percent, so none of them (the weighted-sum matmul, the joint rope, the lm head configuration, `in0_block_w`) is being built now. The next step, if more speed is wanted later, is one per-op profile of the traced sparse step (device time per op, for example with `tt-perf-report` on the profiler output). It would replace the per-op averages above with measured costs and rank the candidates directly.

## Review fixes after the first Copilot review of PR 911
- `reset` replaced the KV cache buffers while a captured trace kept the old ones, so after `reset` and a new `prefill` a traced replay read the previous prompt's cache (stand-in: logits cosine 0.52 against the host-router decode on the second prompt). `reset` now refills the existing buffers with zeros in place. That alone was not enough, see the second-review section below: a prefill with a trace live is unsafe, so one trace does not serve every prompt.
- `enable_trace` released nothing when called again, so each capture left the earlier trace allocated. It now releases the previous trace first, and refuses a full cache before it compiles or captures (the compile run writes a cache row at the current position).
- `bench_decode.py` refuses a negative `--warmup` before it opens the device.
Effect on the numbers: none expected. The captured graph, the ops in a step and the buffers' sizes are the same, so the step times, the layer sweep and the prefill timings above stand; they were not re-measured. In the benchmark each variant already called `reset` and then `enable_trace` once, so it never ran a trace across a reset.

## Review fixes after the second Copilot review of PR 911
- Release the trace before allocating. A device buffer allocated while a trace is live can land on memory the trace's captured buffers need, and the next replay then reads or writes the wrong data. The server runs `reset`, `prefill` and decode for every request with a trace live after the first, so this applies to it. The earlier fix (refill the cache in place) kept the cache addresses right but did not cover the buffers a prefill allocates. Decision: `prefill`, the host-router `decode` and the eager `decode_static` release the live trace first, and the caller captures again with `enable_trace` after each prefill. The alternative, preallocating every prefill buffer before the first capture, is not practical (the prefill's intermediates depend on the prompt length and routing). Cost of the chosen order: one eager step plus one capture per request on warm kernels. That is an estimate from the eager static step (15.7 ms) and not a measurement; the first capture in a process also pays kernel compilation (1.8 s on the first static step). `reset` allocates nothing and is safe with a trace live.
- The stand-in now refuses a device allocation while a trace is live (as it refuses host traffic during capture). It is tested to fail (a bare `_up` and `to_device` raise), every allocating call is tested to drop the trace, and the server's sequence (enable_trace, decode, reset, prefill a different prompt, enable_trace, decode) is compared with the host-router decode. The earlier replay test interleaved reference decodes with a live trace; it now computes the reference first.
- A capture that fails part-way leaves no trace: the id is recorded only after the capture ended, the open capture is closed and the trace released on any exception, and `decode_static(traced=True)` raises "no complete trace: call enable_trace()" when there is none.
- Collection without torch: every test file in the diff already skipped itself (checked in `~/orchard-runs/bare-venv`, pytest only); none was unguarded. The guard now finds test files by content as well as by name (a file that mentions `scripts/unlimited_svg` or imports one of its modules), and it is tested on a temporary unguarded file with an ordinary name.
- New chip check, `scripts/unlimited_svg/check_reuse.py`: one port, several different prompts in a row (reset, prefill, enable_trace timed, 8 traced teacher-forced steps), each compared with its own capture. It is what confirms on a chip that the order above is safe, and it measures the recapture time. Command (one chip, a lease from the lead, quiet host, about 11 GB of device memory): `cd scripts/unlimited_svg && python3 check_reuse.py --weights <weights.safetensors> --caps shapes.pt chart.pt icon.pt flow.pt shapes.pt --out reuse.json --moe-decode sparse --steps 8`. A pass is 8 of 8 top-1 and decode logits cosine at least 0.99 in every round, including the last round that serves the first prompt again. A stand-in pass does not show that the real device is safe: that needs this run.


## Review fixes after the third Copilot review of PR 911
- Trace capture, the case the second fix still missed. The port closed the capture and released the trace when a capture failed, but did nothing when that cleanup failed too. Then the chip may still be in capture mode, or hold a trace this object cannot name, and the next call (a prefill, an eager step, a new capture) could be recorded into it or land on its memory. The port now has an `unusable` reason and `_check_usable()`, called at the top of `reset`, `prefill`, `decode`, `decode_static` and `enable_trace`; once set, each raises `RuntimeError: the chip is unusable until the server is restarted: <reason>`. It is set when `begin_trace_capture` raises (no id to close it with), when closing the capture raises, when releasing the trace raises (after a failed capture, and when `_release_trace` drops a live trace before a prefill, a legacy decode or an eager step). A capture failure whose cleanup works leaves the port usable, as before. The first reason is kept and nothing clears it in-process; this follows `pkgsrc/runtime/granite_trace.py` (`mark_unusable`, `check_usable`).
- `bench_decode.py` writes its result when `close_device` raises. The measurements and the run's own `crash` stay in the file, the teardown error is added as `teardown_crash`, the verdict fails with "teardown failed", and the exit status is 2. A stale `--out` is moved to `<out>.previous` once the arguments parse (`--help` and usage errors touch nothing), as in `hw_test.py` and `check_reuse.py`. It now has a verdict (`compute_verdict`): crash, teardown failure, no variant measured, or a non-finite cosine against the capture or between traced and untraced logits fail it (exit 1). The bench verdict does not judge accuracy; the bench is a speed measurement, and its cosine numbers with `--layers` below 12 are not the model's.
- `check_reuse.py` had `min(coss) < 0.99`, which is False for a NaN, so a NaN cosine passed the round. It now has a pure `compute_verdict(res)` that is used by the run and can judge a saved result: a cosine passes only when it is a finite number at or above the floor, the list must have one entry per step (a truncated list also fails), top-1 must match every step, and a crash or teardown failure fails. It already kept its result on a failing `close_device` (exit 2); that now has a test.
- `hw_test.py` already checks that a metric is finite before every comparison (prefill layers, decode layers, both logits). No change; its tests already cover a NaN in each of those fields.
- Tests first (red), then mutations. Port: begin not marked, cleanup end not marked, cleanup release not marked, `_release_trace` not marked, no check in each of five entry points, a check that never raises, and marking on every failure (which breaks the recoverable case). Bench: unprotected close, teardown missing from the verdict and from the exit status, stale file not moved, old file deleted before parsing, NaN passing (both lists). check_reuse: the old `min` comparison, the finite check removed, the length check removed, teardown missing from the verdict and from the exit status. One mutation survived first (the traced-against-untraced NaN check in the bench) and a test was added. All 23 now turn tests red.
