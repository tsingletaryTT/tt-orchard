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
Mutations that each turned a test red: indices left in tile layout, indices not converted to `uint16`, the router picking seven experts, routing weights left out, routing weights in reversed order, down projection given the dense layout, shared MLP left out, the up projection reading the gate weights, `sparsity` operand missing, program config without multicast, and a stand-in that ignores the indices. Nothing about the op's speed or its behaviour on a chip is known yet.

## Where the prefill time goes (analysis, nothing built)
Prefill takes 49 to 78 s for 1,060 tokens (1,088 padded rows): 52 s for `shapes`, 74 s for `chart`, 78 s for `icon`, 49 s for `flow`, 90 s for `shapes` with bfp8 experts. The runs with 1 layer (the dense layer only) and 2 layers (dense plus one MoE layer) took 43 s and 61 s.

What the timings say:
- The device work is small. The active parameters per token are about 0.41 billion (attention 79 M, dense layer 26 M, eleven MoE layers about 300 M), so a 1,060-token prefill is about 0.9 TFLOP. That is a second or less at any realistic matmul rate.
- The one-layer run took 43 s with no MoE layer in it, and the extra MoE layer added 18 s. Those two runs were the first on a cold kernel cache, so a large part of both is kernel compilation. The 12-layer run that followed took 52 s, so the MoE layers cost about 4 s each once the cache was warm. The existing timings cannot split compile time from dispatch time further.
- The expert loop in `_moe` is the part that grows with the routing. From the captured routing, one prompt calls 623 to 634 experts across the eleven MoE layers (about 57 per layer), each with its own padded row count (13 to 15 distinct row counts per prompt). Each call is about ten device ops and three host-to-device uploads: the row ids, the routing weights and a dense `[1088, rows]` scatter matrix (up to 2.4 MB). That is about 6,300 ops and 1,900 uploads per prefill. Every new row count is a new set of program shapes for the ops.
- The four prompts differ by 49 to 78 s with nearly the same count of experts and distinct shapes, so routing shape count alone does not explain the spread. The host load was 50 to 100 during these runs, and a host-bound dispatch loop takes the hit from that. This is an inference; nothing here measured it.
- The per-layer read back for the layer taps is 12 reads of 2.8 MB. It is small. The per-layer host router read back is one read per MoE layer. Also small.

Cheapest fix (not built): run the prefill MoE in the same dense-masked form the static decode already uses. The batched `[1, 64, S, K]` matmuls over the stacked expert weights need one upload per layer (the `[1, 64, S, 1]` routing-weight tensor, built on the host from the ids and weights the router read-back already has), and about ten ops per layer with the same shapes for every prompt. It does 64 experts of work for each token, about 10 TFLOP over the eleven layers, which is a few seconds on the device at a realistic rate (an estimate). The stacked weights already exist when `moe_decode` is `dense` or `sparse` (4.8 GB in bf16 over the eleven layers; the per-expert copies used by the current prefill and the stack together take about twice that on the chip, which fits). Before building it, one chip run of about two minutes would settle how much of the 50 to 78 s is compile: call `prefill` twice in one process and time the second call (program cache warm), under a quiet host.

## Where the remaining 15 ms of the sparse step goes (analysis from existing numbers; no new chip run)
Facts in hand:
- Weights read per step, from the checkpoint sizes: attention 157 MB, dense layer 53 MB, shared experts 151 MB, router gates 4 MB, lm head 331 MB, six routed experts per layer 454 MB; about 1.15 GB, plus the KV cache reads (under 0.1 GB at 1,100 positions). At the DRAM rate that gives the floor of about 3 ms.
- The traced step takes 15.3 ms, so the effective rate is about 75 GB/s.
- The step has about 620 ops. A count on the stand-in (the same graph as on the chip; sizes do not change the op list) gives 38 ops for the dense layer with the embedding and head, and 53 ops for each of the eleven MoE layers: 8 linears, 7 multiplies, 7 reshapes, 6 typecasts, 5 adds, 3 sparse matmuls, 2 rms norms, 2 cache updates, 2 matmuls, 2 memory-config moves, 2 silus, and one each of sum, softmax, layout change, topk, permute, transpose and the SDPA decode. The dense step has about 610 ops, so the op count is the same in both forms.
- The dense step spends 32 ms more than the sparse step to read 4.4 GB more, which is 136 GB/s for the batched matmuls.

What that adds up to (estimates, not measurements): 15.3 ms over 620 ops is about 25 microseconds an op. If the weight reads ran at the DRAM rate (3 ms), the other 12 ms over 620 ops is about 20 microseconds an op, which is the usual cost of a small decode op from a trace. So the step looks bound by the number of small ops, with the weight reads below that at 136 GB/s or less. The unsupported part is the split between the two. These numbers cannot tell it.

Cheapest ways to cut it, in the order I would try them:
1. Measure first. `bench_decode.py --layers N` (added in this commit) gives the step time against the number of layers: the slope is the cost of one MoE layer and the intercept is the lm head plus the fixed ops. If one MoE layer costs about 1.1 ms for 53 ops, the step is bound by op count. If the intercept is more than 3 ms, the lm head needs a better matmul configuration.
2. Fewer ops per MoE layer, all checkable on the stand-in: weight and sum the six expert rows with one matmul instead of typecast, transpose, permute, typecast, multiply and sum (saves 5 ops a layer); one fused q, k, v linear instead of three (2 ops a layer); gate and up of the shared MLP as one linear (1 op); gate and up of the routed experts as one `sparse_matmul` over a stack with the two weights joined (1 op and one reshape). Together about 10 of 53 ops per layer, about 20 percent of the step (about 3 ms at 25 microseconds an op).
3. A larger `in0_block_w` in the `sparse_matmul` program configuration. It is 1 now, as in the op's own tests, which makes each core stream the weights in one-tile pieces. The 454 MB of routed experts at 136 GB/s is 3.3 ms; a better configuration might halve that. This needs the chip.
4. The decode linears with the DRAM-sharded matmul, the form the other decode models use for M=1. This is the largest rewrite and the one most likely to move toward the floor. Not started.

Chip command for step 1 (one board, lease from the lead, quiet host; three short runs, each loads in under 10 s):
`cd scripts/unlimited_svg && python3 bench_decode.py --weights W --cap shapes.pt --moe-decode sparse --variants traced --steps 48 --warmup 8 --layers 1 --out bench-L1.json`, and the same with `--layers 4` and `--layers 8` (the 12-layer result is `bench-sparse.json`). The top-1 and cosine numbers in these files are not the model's, only `median_step_s` and the load averages matter.
For the prefill compile share, once: the same command with `--layers 12 --variants traced --prefill-timing --out bench-prefill.json`; `prefill_seconds_first_then_second` holds the cold and the warm prefill times.
