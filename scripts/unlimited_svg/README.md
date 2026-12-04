# Unlimited-SVG decoder port (baidu/Unlimited-SVG), 2026-12-03

Status: the host-router path of the port (host router, SDPA decode, bf16 experts, `max_len` 2048) ran on one chip on 2026-12-03 and passed `hw_test.py` for the full model on four captures; the table of result files, the code versions and the options they cover is in `docs/run-logs/2026-12-03-unlimited-svg-chip-run.md`. `router="device"`, `decode_attn="matmul"` and bfp8 experts were not validated on a chip (bfp8 ran and failed the prefill logits threshold). The CPU proofs are in `docs/run-logs/2026-12-03-unlimited-svg-mirror.md`; the packaging plan is `docs/design/2026-12-03-unlimited-svg-packaging-plan.md`. The static, traced and sparse decode paths (below) were validated by their own `bench_decode.py` runs on a chip (`2026-12-03-unlimited-svg-decode-trace.md`), not by the `hw_test.py` results.

| file | what it does | needs a chip |
|---|---|---|
| `mirror.py` | pure-torch decoder in the op decomposition the port uses (separate q/k/v, rotate-half RoPE, softmax router with top-6 and no renormalisation, expert loop or dense, shared MLP, KV cache) | no |
| `check_mirror.py` | compares the mirror with a Hugging Face capture layer by layer (free-running, teacher-forced, routing agreement, logits, 8 decode steps) | no |
| `ttnn_port.py` | the ttnn port, `UnlimitedSVGPort` (one chip; the encoder stays on the host and `prefill` takes the merged embeddings) | yes |
| `fake_ttnn.py` | a torch stand-in for the ttnn calls the port makes, so its logic runs on the CPU | no |
| `hw_test.py` | prefill on a capture, per-layer comparison, 8 teacher-forced decode steps, one JSON result and a verdict | yes |

The captures come from `hf_capture.py` (kept outside the repository with the weights and the images). The CPU tests are `tests/test_unlimited_svg_port.py`.
Take a gozer lease before running `hw_test.py`; it opens the chip.

## Static decode and the decode benchmark (branch `unlimited-svg-trace`)

`UnlimitedSVGPort(..., moe_decode="dense")` (or `"dense_loop"` or `"sparse"`) adds `decode_static(token, traced=False)` and `enable_trace()`. The step takes the token, the position and the cache index from three device tensors, routes on the device, and has no host read back,
so a ttnn trace can replay it. `moe_decode="host"` (the default) keeps the first port's decode unchanged for parity. `fake_ttnn.py` can record a "trace" and refuses a host read or upload while recording; `tests/test_unlimited_svg_trace.py` uses that.
The MoE of the static step is dense-masked: every expert runs and the router's weights select, so the weight traffic per token is about 4.8 GB. `bench_decode.py` measures the host-router decode, the static decode and the traced decode side by side (needs a chip and a lease).
Nothing in this section has run on a chip.
`moe_decode="sparse"` reads only the six chosen experts per token: the router returns six ids (`uint16`, row-major) and `ttnn.sparse_matmul` in indexed mode multiplies the token row with those six slices of the stacked weights (about 0.4 GB per token, against 4.8 GB for the dense step). It has run on the stand-in only. If the real op refuses an argument, `moe_decode="dense"` is the fallback that has run on a chip. `bench_decode.py --moe-decode sparse` measures it.
`bench_decode.py` takes `--layers N` (step time against the number of layers gives the cost of one MoE layer and the fixed cost) and `--prefill-timing` (a first and a second prefill in one process). `hw_test.py`'s `prefill_seconds` is the duration of the parity test with its per-layer read backs, not a prefill speed; a prefill of the shapes capture takes about 0.3 s warm.
`reset` refills the KV cache buffers in place (it allocates nothing, so it is safe with a trace live). Anything that allocates on the device releases the live trace first: `prefill`, the host-router `decode` and the eager `decode_static`. A server therefore runs `reset`, `prefill`, `enable_trace`, then traced `decode_static` for each request; the recapture costs one eager step plus one capture on warm kernels (an estimate of tens to about a hundred milliseconds that has not been measured; `check_reuse.py` measures it). `enable_trace` can be called again (it releases the previous trace first), refuses a full cache, records the trace only after the capture ended and releases it on any failure; `decode_static(traced=True)` raises when there is no complete trace. `check_reuse.py` runs that sequence on a chip with several different prompts in a row and compares each with its own capture.
