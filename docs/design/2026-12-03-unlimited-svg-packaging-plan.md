# Unlimited-SVG: packaging plan (docs only, 2026-12-03)

Model: `baidu/Unlimited-SVG`, revision `b639846504cd82058351bd2db65da17c4a848b6c` (the commit the local download recorded), MIT licence (`LICENSE` in the repository, `license: mit` in its card).
A 3.3B image-to-SVG model derived from DeepSeek-OCR: a SAM and CLIP encoder, a linear projector, and a 12-layer mixture-of-experts decoder. The prompt is fixed (`<image> SVG:`) and
decoding is greedy. Status of the decoder port and the CPU proofs: `docs/run-logs/2026-12-03-unlimited-svg-mirror.md`. The host-router path of the port has run on a chip and passed the hardware test (options and limits: `docs/run-logs/2026-12-03-unlimited-svg-chip-run.md`).

## What shape the package takes

A v6 thin bundle of kind `tt-dit-server`, built with `tt-orchard can` from a spec like `config/can.granite.toml`, the same shape as the installed `episod/aion-1.0-instruct-2.3b-blackhole`
(its manifest: schema 6, `deps.kind = "tt-dit-server"`, `deps.app = "aion_asgi:app"`, `extra_code_dir = "extra_code"`, no container) and the other hand-packaged full ports
(`episod/minicpm3-4b-blackhole`, `episod/olmo-hybrid-7b-blackhole`). The orchard supervisor's stage machine does not apply: stages 1 to 5 compare text logits and answers, and this model takes an image.
`docs/bundle-capabilities.md` lists `vision` as a feature the stage 0 file can only mark `off`. So the route is the same as for MiniCPM3 and Olmo: scripts outside the supervisor, then `tt-orchard can`.

Bundle contents:

| file | source |
|---|---|
| `tt_kernel_manifest.json`, `install.sh`, `run.sh`, `requirements.txt` | written by `tt-model package-thin` inside `can stage` |
| `unlimited_svg_model.py` (runner file named by `model_py`) and `extra_code/unlimited_svg_asgi.py` | new: the server |
| `extra_code/unlimited_svg_port.py` | `scripts/unlimited_svg/ttnn_port.py` (it passed the chip test with the host router, SDPA decode and bf16 experts; see the chip-run log) |
| `extra_code/unlimited_svg_encoder.py` | new: SAM, CLIP and projector on the host, plus the embedding merge (below) |
| `LICENSE` (MIT, Baidu), `NOTICE`, card | copied; card needs `## Expected performance` and `## Limitations` for `card_profile = "catalog"` |

Weights are not in the bundle. The app resolves them at start with `snapshot_download` at the pinned revision (docs/canning.md, "Resolve the weights in the app").
The checkpoint is one 6.7 GB safetensors file with the encoder and decoder together (2,710 tensors), so one download serves both.
Spec facts: `kind = "tt-dit-server"`, `mesh = "P150"`, `device_count = 1`, a port outside 8000, 8011, 8012, 8780 and 8100 to 8103 (and, for this box, 20000 and 20100), pinned requirements
(`ttnn` at the version the chip test ran with, CPU `torch`, `torchvision`, `einops`, `easydict`, `addict`, `Pillow`, `tokenizers`, `safetensors`).

## What the server has to expose

`/health`, `/v1/models`, and `/v1/chat/completions` (plus `/v1/completions` if cheap), as `aion_asgi.py` does (it also watches for client disconnects and frees its single slot).
The image arrives the way the existing vision packages take it: an OpenAI chat message whose `content` is a list with a part `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`.
Evidence for that convention on this box: the container `mando2222/qwen3.8-27b-dflash2-vision-p300x2-q4kv` (`tt-model info`: kind `vllm-plugin`, `QWEN36_ENABLE_VISION=1`, `QWEN36_MAX_IMAGES=4`),
the Flash-Next study row "image_url data URLs only" (`docs/run-logs/2026-11-01-flash-next-graft-study.md`), and `latest-tt-inference-server/vllm-tt-metal/src/example_requests_client_vision.py`.
None of those is a thin bundle, so the exact request fields of a thin vision server have to be decided here, because there is nothing to copy. Proposed behaviour:

- one image part is required; the text part is ignored (the prompt is fixed), and a request with no image, more than one image, a URL that is not a `data:` URL, or an image over a stated size gets a 400 that says why;
- the server never fetches a URL and never calls the repository's `infer()` (it passes model output to `eval()`);
- preprocessing is the card flow: flatten alpha to white, EXIF transpose, `ImageOps.pad` to 2048 by 2048 with grey (127, 127, 127), then the encoder's own normalisation (to be copied from `modeling_unlimitedsvg.py` and checked against `ref/cap/*.pt` projector output);
- greedy only; `temperature` and sampling fields are accepted and ignored with the same note the other packages carry; `max_tokens` default and cap need a decision (below);
- the reply is the generated SVG as `choices[0].message.content`, a streamed form as in Aion, and `finish_reason` `length` when the cap is hit (an SVG cut at the cap is not valid XML; say so in the card).

## The encoder and the merge (host, first version)

Prefill is the sequence `[BOS, <image> x 1057, " SVG", ":"]` = 1060 positions, with the image block laid out as 32 rows of (32 projector vectors, then the `image_newline` vector), then the `view_seperator` vector.
(The brief said 1024 vision plus 36 text; the captured embeds show 1024 projector rows, 32 newline rows, 1 separator, 3 text rows. See `docs/run-logs/2026-12-03-unlimited-svg-mirror.md`.)
The encoder module has to produce exactly `embeds` of `ref/cap/*.pt` from an image. It can be checked on the CPU with no chip: projector output against `projector`, merged rows against `embeds`.
SAM ViT-B at a 2048 input and CLIP-L run in torch on the CPU. Their cost on this host is not measured (the whole Hugging Face CPU run took 24.6 s for 273 tokens). Moving the encoder to the chip is a second project.

## What is missing, in order

1. Chip parity of `ttnn_port.py` (`HANDOFF.md` ladder). Done for the host-router path on 2026-12-03 (chip-run log); anything that packages a different option (`router="device"`, `decode_attn="matmul"`, bfp8) needs its own chip result.
2. The encoder module and merge, checked against the captures (CPU, can start now).
3. The ASGI server and a request validator (CPU, can start now; test with the torch stand-in port).
4. Decode length. KV cache is 61 KB per token (12 layers x 2 x 10 heads x 128 x 2 bytes), so 32,768 tokens would be 2 GB and fits; the decode op and the per-step cost at that length are untested. The sample run produced 273 tokens, and the model's card should be read for how long its SVGs get before the cap is set.
5. Decode speed. The first port does not use a trace (the cache position is a Python integer and the router reads the hidden state back to the host every MoE layer). The weight traffic per token is about 1.1 GB, so a floor near 3 ms per token is possible, and an untraced run will be well above it. Nothing is measured.
6. A boot check with an image. `can boot` sends `{"messages": [{"role": "user", "content": PROMPT}], ...**request_extra}` (`orchard/can.py`, around line 1313), and `request_extra` is spread after `messages`, so a spec can probably replace `messages` with an image message. Not tried. The `expect` regular expression could be `<svg` plus a count of a known shape.
7. A quality check that is not a token match: render the generated SVG (with a renderer that does not execute scripts) and compare with the input image, since greedy SVG text diverging from the reference after the first few hundred tokens is expected.
8. `tt-model-manager` branches: the memory note says to read its open branches before touching packaging, manifests, cards or custom ops. Not done in this round.

## What was checked and what was not

Checked: `tt-model list` (the installed bundles and their kinds; episod bundles are `bundle`, vision ones `container`), `tt-model info` of the single vision container, the installed Aion bundle's manifest and server file names,
`docs/canning.md`, `docs/bundle-capabilities.md`, the `orchard/can.py` spec loader and boot request, the local download's recorded revision and licence file.
Not checked: whether any listed bundle serves images through a thin `tt-dit-server` (none of the installed ones is a vision model; the vision containers are not installed here), the `tt-model-manager` branches, whether `tt-model package-thin`
accepts an extra code tree this size, the encoder's CPU time, anything on a chip.
