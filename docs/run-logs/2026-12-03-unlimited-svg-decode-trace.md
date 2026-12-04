# Unlimited-SVG: static and traced decode on a chip, 2026-12-03

Code: branch `unlimited-svg-trace` (`moe_decode="dense"`, `decode_static`, `enable_trace`, `scripts/unlimited_svg/bench_decode.py`). One board under a gozer lease held by the lead, `bench_decode.py --moe-decode dense --steps 48 --warmup 8`, shapes capture only, trace region 256 MB, `max_len` 2048.
All three variants worked on the first run with no op failures. The `dense_loop` form was not run.

## Conditions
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

## Sparse step (CPU only, written after the chip run above)
`moe_decode="sparse"` runs only the six experts the router picks. The router returns exactly six probabilities and six expert ids (`ttnn.topk` with `stable=True`, ids as `uint16` in row-major layout). `ttnn.sparse_matmul` in its indexed (gather) mode then multiplies the one token row with those six experts of the stacked `[1, 64, K, N]` weights. Gate and up give a compact `[1, 1, 1, 6, 1, 896]` output, and the down projection takes that compact input (`is_input_a_sparse=True`). The six rows are weighted by the bf16 router probabilities (not renormalised) and summed in float32. The expert weight read per token falls from about 4.8 GB to about 0.4 GB (6 of 64 experts in each of 11 layers, bf16). That figure is arithmetic on the weight sizes, not a measurement.

Evidence so far is the stand-in. `tests/test_unlimited_svg_trace.py` runs the sparse step against the host-router decode, the mirror, an eager-versus-replay trace comparison and the no-host-traffic capture check. Two sparse-only tests check which experts were read (the stand-in records the ids of every `sparse_matmul` call) and that the router returns the host router's ids and weights. The stand-in's `sparse_matmul` raises when the indices are not an on-device `uint16` row-major tensor, when the `sparsity` operand is missing or not bf16 row-major, and when the program config is not a one-dimensional multicast one. These are the conditions listed in the op's own tests and docs in tt-metal; the real op may impose more.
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
