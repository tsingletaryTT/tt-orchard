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
