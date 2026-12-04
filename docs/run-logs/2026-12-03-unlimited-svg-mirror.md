# Unlimited-SVG: CPU mirror of the decoder and the ttnn port (no chip), 2026-12-03

Model: `baidu/Unlimited-SVG` (3.3B, DeepSeek-OCR derivative). Reference of record: the Hugging Face CPU run (bf16, torch 2.6.0, eager attention, the card's flow), captured by `hf_capture.py` for four generated images
(shapes, chart, icon, flow; the capture files and weights stay outside the repository). Nothing in this log ran on a chip.

## Facts checked against the config and the captures

| fact from the brief | result |
|---|---|
| 12 layers, hidden 1280, 10 heads of 128, plain MHA (no MLA, no GQA), layer 0 dense, layers 1 to 11 MoE | matches `config.json` (`use_mla` false, `num_key_value_heads` 10, `first_k_dense_replace` 1) and the tensor names and shapes in the checkpoint |
| 64 routed experts of width 896, top-6, 2 shared experts as one MLP of width 1792, dense MLP width 6848 | matches the tensor shapes |
| softmax router, no renormalisation, `routed_scaling_factor` 1.0 | matches: the six captured weights per token sum to 0.14 to 0.9999 (mean 0.47) across all tokens and layers of the shapes capture, so they are not renormalised to 1; the mirror reproduces the captured MoE layers with these weights |
| plain RoPE, base 10000, no scaling, rotate-half form | matches; layer 0 (dense MLP, so no router noise) is bit-identical to the capture in bf16 (maximum difference 0.0) |
| attention is `LlamaAttention` from transformers (rotate-half RoPE, 1/sqrt(128) scale), causal over the whole prompt including image tokens | matches (same layer 0 result) |
| RMSNorm eps 1e-6, float32 variance | matches |
| **prefill is 1,024 vision tokens plus 36 text tokens** | **does not match.** Captured `embeds` [1060, 1280]: row 0 is BOS (id 0); rows 1 to 1,056 are 32 lines of 32 projector vectors, each line followed by the `image_newline` vector (1,024 projector rows and 32 newline rows); row 1,057 is `view_seperator`; rows 1,058 and 1,059 are the text tokens ` SVG` (125430) and `:` (28). The prompt is the ids `[0, <image> x 1057, 125430, 28]`. The decoder port is unaffected; an encoder that builds the embeddings must reproduce this layout (`docs/design/2026-12-03-unlimited-svg-packaging-plan.md`). |

## The mirror (`scripts/unlimited_svg/mirror.py`, `check_mirror.py`)

Each op is the form the port uses: separate q, k, v and o linears, RoPE as `x*cos + rotate_half(x)*sin` with tables built in float32 and stored in bf16 (as Hugging Face does), causal attention with scores rounded to bf16 then a float32 softmax, a float32 router (`softmax` of `x @ W^T`, `topk` of 6, no renormalisation), the 64 experts as a loop over the tokens each one received
("loop") or as every expert on every token masked by a [tokens, 64] weight matrix ("dense"; it gave the same prefill logits cosine and top-1 as "loop" on the shapes image), the shared MLP added after the routed sum, and a per-layer KV cache for decode.

Tolerance, and why. A bf16 run on the CPU is not bit-reproducible against another bf16 run once a router sits between them: a one-ulp difference in the hidden state flips the chosen experts at a near-tie
(on the shapes image, layer 1: expert 54 in the reference's top six and expert 51 in the mirror's, with probabilities 0.03722 and 0.03721). So three comparisons are recorded, and each answers a different question:

1. Teacher-forced with the captured routing (each layer fed the captured input, the captured expert ids and weights used). This isolates the arithmetic of everything except the router. It is the check that the op decomposition is right.
2. Teacher-forced with the mirror's own routing (each layer fed the captured input). This is the per-layer error a bf16 implementation has with routing included.
3. Free-running (each layer fed the previous layer's output). A whole-model run sees these numbers.

Results on the shapes image:

| comparison | bf16 mirror | fp32 mirror |
|---|---|---|
| 1. captured routing, prefill, worst layer, relative error | 6.1e-06 | 0.0053 |
| 1. captured routing, 8 decode steps, worst relative error | 4.9e-05 | 0.0084 |
| 2. own routing, prefill, relative error per layer | 0.0 (layer 0), then 0.0023 to 0.0070 | 0.0031 to 0.0089 |
| 2. own routing, 8 decode steps, worst relative error | 0.037 (steps where the set differs at one near-tie) | 0.038 |
| 3. free-running prefill, layer cosine, worst (layer 11) | 0.99899 | 0.99908 |
| 3. free-running prefill, layer relative error at layers 1, 5, 11 | 0.003, 0.008, 0.045 | not recorded |
| prefill logits, cosine, top-1 | 0.99964, 127993 (equals the reference) | 0.99975, 127993 |
| decode logits cosine, steps 0 to 7 | 0.9997, 0.9953, 0.99999, 0.99965, 0.99989, 0.99996, 0.99996, 0.99994 | 0.9963, 0.9943, 0.9999 and above after step 1 |
| decode top-1 against the reference's next id (teacher-forced), 8 steps | 8 of 8 | 8 of 8 |

The fp32 mirror is further from the capture than the bf16 mirror in comparison 1 because the capture itself carries bf16 rounding; the capture is the reference of record, so the bf16 mirror measures the op decomposition.
Free-running, all four images give worst layer cosine 0.9989 to 0.9994 (bf16) and logits cosine 0.9995 to 0.9997, with top-1 equal and 8 of 8 decode matches on every image. The three comparisons were then run for the other images too (bf16 mirror, expert loop, same method as the shapes column):

| comparison (bf16 mirror) | shapes | chart | icon | flow |
|---|---|---|---|---|
| 1. captured routing, prefill, worst layer, relative error | 6.1e-06 | 6.5e-06 | 9.8e-06 | 1.0e-05 |
| 1. captured routing, 8 decode steps, worst relative error | 4.9e-05 | 0.0 | 0.0 | 6.2e-05 |
| 2. own routing, prefill, relative error, layers 1 to 11 (layer 0 is 0.0) | 0.0023 to 0.0070 | 0.0025 to 0.0062 | 0.0026 to 0.0066 | 0.0020 to 0.0065 |
| 2. own routing, 8 decode steps, worst relative error | 0.037 | 0.0071 | 0.0075 | 0.011 |
| 3. free-running prefill, layer cosine, worst | 0.99899 | 0.99893 | 0.99942 | 0.99928 |
| 3. free-running prefill, relative error at layers 1, 5, 11 | 0.0030, 0.0083, 0.045 | 0.0030, 0.0090, 0.046 | 0.0031, 0.0082, 0.034 | 0.0036, 0.0080, 0.038 |
| prefill logits cosine, top-1 | 0.99964, equal | 0.99950, equal | 0.99974, equal | 0.99959, equal |
| decode logits cosine, worst of steps 0 to 7 | 0.9953 | 0.9979 | 0.9995 | 0.9994 |
| decode top-1, teacher-forced, 8 steps | 8 of 8 | 8 of 8 | 8 of 8 | 8 of 8 |
| router agreement, free-running, layer 1 and layer 11 | 0.976, 0.715 | 0.984, 0.713 | 0.984, 0.781 | 0.974, 0.755 |

In comparison 1 a decode relative error of 0.0 means every decode layer matched the capture bit for bit on those 8 steps. The summaries were computed from the per-image JSON files by the same script on all four images (it reproduces the shapes column above). The worst case across the four images for the arithmetic is 1.0e-05 (comparison 1), and for routing included 0.037 on one decode step of the shapes image where the two top-six sets differ at a near-tie.

Router agreement (share of the 1,060 prefill tokens whose six chosen experts are the reference's): free-running, 0.976 at layer 1 falling to 0.715 at layer 11; teacher-forced on the reference input, 0.945 to 0.99 (1.4 to 5.5 percent of tokens differ), with the largest weight difference on matching rows 0.004.
Rounding the routing weights to bf16 (what a bf16 multiply on a chip does) changes a layer's output by 0.06 to 0.13 percent relative.

Judged by: comparison 1 for correctness of structure (a wrong op would not give 6e-06), comparison 2 for what an implementation can be held to (0.7 percent per layer), comparison 3 and the logits for the whole model. The thresholds in `hw_test.py` (layer cosine 0.995, logits cosine 0.995, decode logits cosine 0.99, 8 of 8 top-1) sit well below the mirror's own free-running numbers and well above what a structural fault gives. They are a first guess for a chip.

## The port (`scripts/unlimited_svg/ttnn_port.py`) on the CPU

`fake_ttnn.py` supplies the ttnn calls the port makes in torch (float32 compute, bf16 rounding after each op, no tile padding, no program or memory configs, no fidelity). Through it, with the real weights and the shapes capture: prefill layer cosine 1.0 at layer 0 down to 0.99904 at layer 11, logits cosine 0.99963 with top-1 equal, decode top-1 8 of 8 (logits cosine 0.9960 to 0.99999),
and the same with `decode_attn="matmul"` and `router="device"`. `hw_test.py` ran end to end through the fake with verdict `pass`. This checks the port's shapes, padding rows (1,060 tokens in 1,088 rows), cache positions, routing and gather indices. It says nothing about whether the real ttnn ops accept these calls.

`tests/test_unlimited_svg_port.py` runs the port through the fake on a tiny random model (hidden 64, 2 heads, 8 experts, top-3, 3 layers, a prompt of 37 tokens so there are padding rows) and compares it with the mirror, giving the mirror the port's routing, at cosine above 0.999 for every layer, the logits, and three decode steps, for host routing with SDPA decode and device routing with matmul decode. Mutations that turned it red: the cache write position (pos + 1), the RoPE sine term (`x` in place of `x @ R`),
routing weights replaced by 1, `is_causal=False`, and a sign flip in the rotate-half matrix (caught by the unit test of the matrix; the model test caught it only after the test model's q and k were made large enough for the attention to be peaked).

## What a chip will probably break first

(Written before the chip run. The first chip run, in `2026-12-03-unlimited-svg-chip-run.md`, needed none of the fallbacks below for the host-router path.)

In order of likelihood (also in `HANDOFF.md`): the decode `reshape` of one token to `[1, 1, 10, 128]` (heads placed in the tile row dimension); the non-paged `scaled_dot_product_attention_decode` with these shapes; the prefill SDPA at 1,088 rows (may need a multiple of 256); `matmul(..., dtype=float32)` for the one-hot add-back; `ttnn.embedding` with a tile-layout table as the gather source.
