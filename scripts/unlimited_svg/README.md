# Unlimited-SVG decoder port (baidu/Unlimited-SVG), 2026-12-03

Status: the host-router path of the port (host router, SDPA decode, bf16 experts, `max_len` 2048) ran on one chip on 2026-12-03 and passed `hw_test.py` for the full model on four captures; the table of result files, the code versions and the options they cover is in `docs/run-logs/2026-12-03-unlimited-svg-chip-run.md`. `router="device"`, `decode_attn="matmul"` and bfp8 experts were not validated on a chip (bfp8 ran and failed the prefill logits threshold). The CPU proofs are in `docs/run-logs/2026-12-03-unlimited-svg-mirror.md`; the packaging plan is `docs/design/2026-12-03-unlimited-svg-packaging-plan.md`.

| file | what it does | needs a chip |
|---|---|---|
| `mirror.py` | pure-torch decoder in the op decomposition the port uses (separate q/k/v, rotate-half RoPE, softmax router with top-6 and no renormalisation, expert loop or dense, shared MLP, KV cache) | no |
| `check_mirror.py` | compares the mirror with a Hugging Face capture layer by layer (free-running, teacher-forced, routing agreement, logits, 8 decode steps) | no |
| `ttnn_port.py` | the ttnn port, `UnlimitedSVGPort` (one chip; the encoder stays on the host and `prefill` takes the merged embeddings) | yes |
| `fake_ttnn.py` | a torch stand-in for the ttnn calls the port makes, so its logic runs on the CPU | no |
| `measure_memory.py` | host memory of the image path and the encoder for one image (resident peak per stage, peak tensor memory), float32 against bfloat16-first pixels; CPU only | no |
| `hw_test.py` | prefill on a capture, per-layer comparison, 8 teacher-forced decode steps, one JSON result and a verdict | yes |

The captures come from `hf_capture.py` (kept outside the repository with the weights and the images). The CPU tests are `tests/test_unlimited_svg_port.py`.
Take a gozer lease before running `hw_test.py`; it opens the chip.
