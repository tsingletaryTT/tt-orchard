---
tags:
- blackhole
- p150
- tt-dit-server
- thin
- tt-model-cache
- image-to-text
- svg
license: mit
pipeline_tag: image-text-to-text
base_model:
- baidu/Unlimited-SVG
---

# unlimited-svg-blackhole on Tenstorrent Blackhole (one chip)

> Derived from [baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) by Baidu (revision `b639846504cd82058351bd2db65da17c4a848b6c`), weights unmodified and not part of this repository. The ttnn decoder port, the host image encoder and the server in this bundle are Tenstorrent's, under the Apache License 2.0.

Unlimited-SVG redraws an image as an SVG document. It is a 3.3 billion parameter model derived from DeepSeek-OCR: a SAM and CLIP image encoder, a linear projector, and a 12-layer mixture-of-experts decoder (about 0.5 billion parameters active per token) with plain multi-head attention. This bundle serves it through an OpenAI-style chat endpoint: you send one image as a data URL and get the SVG text back. The image encoder runs on the host CPU and the decoder runs on one Blackhole chip.

Runs on one Blackhole chip (p150, or one chip of a p300). Mesh 1x1.

## At a glance

| | |
| --- | --- |
| Architecture | image encoder (SAM ViT-B, CLIP-L, linear projector) and a 12-layer decoder: layer 0 dense (width 6,848), layers 1 to 11 with 64 routed experts (top 6, softmax router, no renormalisation) and two shared experts, hidden size 1,280, 10 attention heads of width 128, vocabulary 129,280 |
| Parameters | 3.3 billion in total |
| Input | one image per request, sent as a `data:` URL (PNG, JPEG, WebP, GIF or BMP); padded to 2,048 by 2,048 on a grey canvas, no tiling |
| Prefill | 1,060 positions for every image: the start token, 1,024 image vectors in 32 rows with 32 row-end vectors, one separator vector, and the two tokens of ` SVG:` |
| Context | 32,768 tokens in the model; this server accepts up to 8,192 (prompt plus answer) by default |
| Hardware | one Blackhole chip; the encoder needs host memory (see Prerequisites) |
| Precision | bfloat16 on the chip and on the host |
| Decoding | greedy; `temperature`, `top_p` and `seed` are checked and ignored |
| License | MIT (model), Apache-2.0 (port, encoder and server) |
| Boot check | not passed, issue 915: `tt-orchard can boot` of this bundle failed at start-up with the pinned `ttnn==0.80.0` wheel (see Limitations) |

## Intended use

Turning a logo, icon, chart, diagram or similar flat image into an editable SVG, on one Blackhole chip, for one user at a time. Natural photographs are outside what the model's own card recommends greedy decoding for (it suggests raising the temperature for photos); this server has no sampling, so it is a poor fit for them. This package is a bring-up port: see Limitations for what was and was not measured.

## Prerequisites

- The [Tenstorrent CLI](https://github.com/tenstorrent/tt-cli/blob/main/docs/prerequisites.md), `tt`: `uv tool install tenstorrent` (or use tt-model alone, see the Quickstart)
- Tenstorrent hardware: one free Blackhole chip
- 1 GB hugepages mounted at `/dev/hugepages-1G`
- SFPI 7.85.0 or newer on the host (the version `ttnn` 0.80.0 declares)
- Host memory: the image encoder at 2,048 by 2,048 builds attention bias in chunks of at most 1.5 GB (`bias_budget`, counted in the dtype the encoder runs in; the server runs bfloat16). The image path before the encoder is held to the same 1.5 GB (`IMAGE_STAGE_BUDGET`). Measured on a CPU host (16 cores) under a load average of 10 to 26, so timings are loose and sizes are not; one image per process, encoder weights loaded; sizes in MiB (2^20 bytes). A 6,324 by 6,324 RGBA PNG, the largest the default limits allow (40,000,000 pixels), peaked at 2,193 MiB resident, and the encoder's tensors peaked at 1,184 MiB. A 10,000 by 10,000 RGBA PNG, the largest the settings can allow (`UNLIMITED_SVG_MAX_PIXELS=100000000`), peaked at 2,360 MiB, and its image stage before the encoder peaked at 797 MiB above the process with the weights loaded. The pixel tensor the encoder receives is 2,048 by 2,048 whatever the upload. The float32 pixel step holds 144 MiB of tensors at its peak, the same as the bfloat16-first code it replaced. Budget about 3 GiB of free host memory for the encoder and one image, beyond what the decoder and the 6.7 GB checkpoint read use (the decoder's host memory was not measured).
- About 7 GB of free disk for the checkpoint, and the Python environment `install.sh` builds

## Quickstart

```bash
tt serve <owner>/unlimited-svg-blackhole
```

`tt serve` installs the bundle into its own Python 3.12 environment from pinned requirements (`ttnn==0.80.0` from PyPI) and downloads the [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) weights at `b639846504cd82058351bd2db65da17c4a848b6c` into your Hugging Face cache (6.7 GB, one safetensors file; they are not in this repository). The server is ready when `/health` answers and its log shows `"event": "ready"`. With the pinned `ttnn==0.80.0` wheel the server does not reach that point on the host it was tried on (issue 915, see Limitations).

Without tt-cli: `tt-model serve <owner>/unlimited-svg-blackhole`. Without tt-model: run `bash install.sh`, then `bash run.sh` (it serves on 127.0.0.1, port 20190; `PORT` and `HOST` change that). The server needs one free chip: on a shared machine, lease it first.

## Capabilities

`GET /health`, `GET /v1/models` and `POST /v1/chat/completions` (also with `"stream": true`).

- A request holds exactly one `image_url` part, in a `user` message, whose URL is a `data:image/...;base64,...` URL. The server never fetches a URL and never runs code from the model repository (the repository's own `infer()` passes model output to `eval()`; this bundle does not use it).
- Text parts and system messages are accepted and ignored: the model's prompt is fixed (`<image> SVG:`). The reply lists this in `notes` (a streamed reply carries `notes` in its first event). `temperature`, `top_p` and `seed` are checked and ignored (greedy decoding), also listed in `notes`. A key the server does not read is refused with a `400` that names it: an extra key on a message, on a part or on the `image_url` object, and a `detail` other than `auto` (the image is always processed the same way). `model` is not checked against this server's name: another name is served anyway, and `notes` says so.
- Fields: `messages`, `max_tokens` (default 4,096) or `max_completion_tokens`, `stream`, `model`, `stream_options` (only with `"stream": true`, and only `include_usage`: with it a streamed reply ends with a chunk that has no choices and a `usage` object, before `[DONE]`), `return_token_ids` (adds the generated token ids: `choices[0].token_ids` in a plain reply, and in a stream a `token_ids` list in each chunk that carries text and in the finish chunk, naming the tokens chosen since the previous chunk, so the lists add up to the plain reply's) and `n` (must be 1). Any other field is refused with a `400`, so that an ignored `tools` or `response_format` cannot answer a different question. A response carries `usage` and a `timings` object: `encode_s` (decoding the image and the host encoder), `prefill_s` (the chip's prefill), `trace_s` (capturing the decode trace, once per request that needs a decode step), `decode_s` (it includes `trace_s`) and `decode_tok_s`. `GET /health` answers `503` with `"status": "unusable"` once the decoder has reported an unrecoverable trace failure, and every chat request then gets `503` with the same message until the server is restarted.
- `finish_reason` is `stop` when the model ended the text, and `length` when `max_tokens` or the context limit cut it. An SVG cut at the limit is not valid SVG.
- The image is limited in file size (16 MiB), in pixels (40 million) and in each side (12,000). The size is read from the file header before any pixel is decoded, and the base64 text is checked for length before it is decoded. A body over the limit gets `413`; any other refused request gets `400` with a sentence that says what to change.
- A client that stops reading holds the request slot, so a second request still gets `503`, until it reads again, leaves, or 120 seconds pass; the slot is released only after the response has gone out and the decode job has ended. A stream is buffered in at most 10 events (8 queued, one being sent, one in the decode job's hand), about 2.3 KB for ordinary tokens; the decoder waits while the queue is full.
- Shutdown waits up to 600 seconds for a running request, then closes the device. If a request is still running when the wait ends, the server does not close the device: it writes `shutdown timeout` to its log, reports a failed shutdown to uvicorn, and the process exits with the chip still open. The chip lease and any reset are then the operator's to deal with (`gozer` owns both); do not start another server on that chip before the reset.
- One request runs at a time. The slot is taken before the body is read, so a second request gets `503` with `Retry-After: 5` at once and the server reads none of its body, and a request that is still uploading holds the slot. A `Content-Length` above the body limit gets `413` without a read, an unusable one gets `400`, and a body that has not arrived after 120 seconds gets `408`. A client that leaves stops its request at the next token.

```bash
IMG=$(base64 -w0 drawing.png)
curl -s http://127.0.0.1:20190/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,'"$IMG"'"}}]}],"max_tokens":2048}'
```

| variable | default | meaning |
| --- | --- | --- |
| `UNLIMITED_SVG_MODEL_DIR` | the pinned revision from the Hugging Face cache | a directory with the model files |
| `UNLIMITED_SVG_MAX_LEN` | 8192 | context limit in tokens, prompt plus answer; a multiple of 128, at most 32,768 |
| `UNLIMITED_SVG_MAX_TOKENS` | 4096 | `max_tokens` when a request gives none |
| `UNLIMITED_SVG_MAX_IMAGE_BYTES` | 16 MiB | largest image file; at most 64 MiB |
| `UNLIMITED_SVG_MAX_PIXELS` | 40,000,000 | most pixels (width times height); at most 100,000,000 |
| `UNLIMITED_SVG_MAX_SIDE` | 12,000 | longest side in pixels; at most 30,000 |
| `UNLIMITED_SVG_TRACE_REGION_MB` | 256 | the device's trace region in MB, from 64 to 4,096. 256 is the size the chip runs used; no other size was run |

A value above its maximum stops the server at start-up.

## Expected performance

What was measured, and on what. The bundle itself has not booted: the boot check of the staged bundle failed at start-up with the pinned wheel (issue 915, see Limitations), so nothing here was measured through the bundle's own `run.sh` or its virtual environment. The one run through the server (section "Through the server" below) used this bundle's server, port and encoder files under the host's source build of ttnn.

The first chip test of the decoder port (the host-router decode of the first version of the port; the decoder in this bundle is the sparse traced one described below) was run on one Blackhole chip with a test that compares it with Hugging Face CPU captures of the same images (bf16, greedy; settings: host router, bf16 experts, SDPA decode attention, context 2,048, `ttnn` 0.80.0). The test feeds the decoder the captured input embeddings, compares every layer's hidden state after prefill, and then runs 8 decode steps fed with the reference's own tokens.

| capture | prefill logits cosine | prefill top-1 | decode top-1 over 8 steps | worst prefill layer cosine | reference |
| --- | ---: | --- | ---: | ---: | --- |
| shapes (800 by 600) | 0.99772 | equals the reference (127993) | 8 of 8 | 0.99858 | Hugging Face, CPU, bf16 |
| chart (900 by 600) | 0.99506 | equals the reference | 8 of 8 | 0.9984 | same |
| icon (640 by 640) | 0.99845 | equals the reference | 8 of 8 | 0.99864 | same |
| flow (700 by 800) | 0.99712 | equals the reference | 8 of 8 | 0.99863 | same |

The reference is the model's own code run on the CPU in bf16 on the same padded 2,048 by 2,048 images. Four generated images (shapes, a chart, an icon, a flow diagram) are the whole test set: these rows show agreement with the reference on four images. They do not show accuracy on drawings in general, and the cosines are of hidden states and logits, so they do not measure SVG text. Free-running greedy text can differ from the reference after the first few hundred tokens, because near-tied choices (the router's expert choice and the logits) flip under rounding; on the CPU, the same bf16 decomposition shows the same effect.

The host image encoder (`extra_code/unlimited_svg_encoder.py`, plain torch) was compared with all four captures. The comparison ran on the CPU in bf16 with the same pinned stack the bundle installs (`torch` 2.7.0, `pillow` 10.4.0), 8 threads, on a host with a load average of 50 to 80:

| image | projector cosine to the capture | projector relative difference | encoder time | image pixels equal the capture's | rows that are table lookups equal the capture's |
| --- | ---: | ---: | ---: | --- | --- |
| shapes (800 by 600) | 0.99968 | 2.5 percent | 52 s | yes | yes |
| chart (900 by 600) | 0.99938 | 3.5 percent | 61 s | yes | yes |
| icon (640 by 640) | 0.99896 | 4.5 percent | 59 s | yes | yes |
| flow (700 by 800) | 0.99835 | 5.7 percent | 62 s | yes | yes |

Both sides are bf16, so the difference is rounding. The module run against its own float32 run differs by a cosine of 0.9974 (7.2 percent relative) at 1,280 by 1,280 pixels (an earlier run of that comparison gave 0.9982 and 6.0 percent; the gap between the two was not traced), which is the same size of difference. The check passes at a cosine of 0.995, a relative error of at most 0.10 and a norm ratio (module over capture) within 1 plus or minus 0.02. The last two are there because a cosine accepts any positive scale factor: a projector output doubled or halved still has a cosine of 1.0. The four images gave relative errors of 0.025 to 0.057 and norm ratios of 0.9989 to 1.0007, and the bounds were chosen after those measurements. A gain error of less than 2 percent in norm is not detected. The cosine floor was first 0.999, set after the shapes run, and the icon and flow runs fell below it with no fault in the code, so it was moved to 0.995 after all four results were known. A floor at that level catches a wrong layer and cannot see a position table resized with the wrong kernel (cosine 0.9989 for the CLIP table and 0.9967 for the SAM table in a test with those mutations); unit tests pin those kernels. With the real weights in float32 at 1,280 by 1,280 pixels, the module's SAM and CLIP outputs equal the model repository's own layers bit for bit (`scripts/unlimited_svg/cross_check_encoder.py`, which imports the repository's `deepencoder.py` from a local copy to compare; the bundle never does).

The decoder as shipped. The server builds the port with `moe_decode="sparse"` and drives it from a ttnn trace: per request `reset()`, `prefill(embeds)`, `enable_trace()`, then `decode_static(token, traced=True)` for each token (the sequence and the port are the ones merged in PR 911; the port is unchanged by this package). The router runs on the device and only the six chosen experts of a layer are read, with no host traffic inside a step. What the PR 911 chip runs measured, on one Blackhole chip, one board, 12 layers, bf16, context 2,048, trace region 256 MB, the shapes capture, run by the author of that port and not through this server:

| measurement | value | host load average | file kept outside the repository |
|---|---|---|---|
| traced decode step, median of 40 steps | 15.3 ms (65.4 tokens per second), 15.3 to 15.7 ms across runs | 2.4 to 7.3 | `bench-sparse.json`, `bench-prefill-loop.json` |
| untraced static step | 15.7 ms (63.5 tokens per second) | 4.4 | `bench-sparse.json` |
| host-router step of the first version | 37.7 ms (26.5 tokens per second) | 3.2 to 4.4 | `bench-sparse.json` |
| prefill of 1,060 positions | 0.31 to 0.52 s | 2.4 | `bench-prefill-loop.json`, `reuse.json` |
| `enable_trace` (the capture) | 29 to 32 ms on warm kernels, 86 ms the first time | 7.3 | `reuse.json` |

In that run, five prompts in a row through one port (four different images, the first repeated) each matched the capture's next token on 8 of 8 steps with a logits cosine of at least 0.992 (worst of each round 0.9923 to 0.9969), and the repeated prompt gave the same tokens as its first round. The traced and untraced steps agreed to a cosine of 1.0 on the first 8 logits.

Caveats that decide how far to trust those numbers. They are decoder step times. A request through this server also pays the host image encoder first (tens of seconds on 8 threads; the figures taken so far, 52 to 62 s, were at a load average of 50 to 80), then the prefill and one capture. The first request after start-up also compiles kernels (the first static step took 1.8 s). The step time is for a short context; it was not measured near 8,192 positions. The lifecycle of the trace (`reset` with a trace live, `prefill` releasing it, a new capture after each prefill) ran on the chip in `reuse.json` on an earlier commit of the port than the commit in this bundle. The failure paths (a capture that raises, a release that raises, the port marking itself unusable) have not run on a chip. A trace region other than 256 MB, `max_len` other than 2,048 and bfp8 experts with the static step were not run. Expect about 15 to 16 ms per step for the decoder on a quiet host. The figures from the server itself are in the next section.

## Through the server

One run, 2026-12-03, on board 0 with one chip. It ran this bundle's own server, port and encoder files under the host's source build of tt-metal (which reports ttnn 0.80.0). The bundle's virtual environment and `run.sh` were not used, because the bundle's start-up does not complete with the pinned wheel (issue 915). Host load average about 3. One request per image, four bring-up images (shapes, chart, icon, flow), in that order.

The ready line reported: encoder load 0.7 s, decoder load 5.1 s, `max_len` 8,192, sparse, traced, trace region 256 MB.

| measurement (server `timings`) | value |
|---|---|
| host image encoder (`encode_s`) | 11.0 to 11.5 s |
| prefill (`prefill_s`) | 0.31 to 0.68 s (0.68 s on the first request) |
| trace capture (`trace_s`) | 0.028 s on three requests; 1.30 s on the first, which compiled kernels |
| decode rate | 63.6 to 64.0 tokens per second on three requests; 48.9 on the first (272 tokens, with the first-run costs inside it) |
| total time per request | 16 to 20 s |
| completion tokens | 272, 294, 358 and 535, in the order of the images; `finish_reason` was `stop` on all four |

All four replies are well-formed XML and render with ImageMagick. The host encoder time here (11 s at a load of about 3) is much lower than the 52 to 62 s of the encoder comparison above, which ran at a load average of 50 to 80; the two figures come from different hosts' loads and are not a repeat of one measurement.

Comparison with the Hugging Face CPU capture (greedy, bf16). The server's token ids agree with the capture's for 66, 81, 114 and 73 tokens (shapes, chart, icon, flow), and then diverge. The host encoder is a different computation from the model's own (its check floor is a cosine of 0.995), so an early greedy flip is expected. It does not show a wrong port: the PR 911 bench, which feeds the decoder the capture's own embeddings, matched 48 of 48 decode steps on the shapes capture. Rendered at 512 pixels, the mean absolute grey difference between the server's picture and the reference picture, on a scale of 0 to 255, is 4.9 (shapes), 2.2 (chart), 25.7 (icon) and 5.1 (flow). By eye, shapes, chart and flow have the same structure and layout as the reference. In the icon, the star and the outer rings match and the inner red ring is drawn as a different shape than in the reference. The output is not equal to the reference. Four images, one request each, is the whole sample.

## Limitations

- Decoding is greedy only. The model's card suggests a higher temperature for photographs and natural scenes; this server ignores `temperature`.
- One image per request, one request at a time. A request that arrives while one runs gets `503`.
- Boot check: not passed (issue 915). With the pinned `ttnn==0.80.0` wheel from PyPI, `tt-orchard can boot` of the bundle failed at start-up: the start-up thread stayed at 100 percent of one core for more than 7 minutes inside `ttnn.from_torch` of the embedding table (129,280 by 1,280 in bfloat16, 331 MB), with the device already open. In an isolated probe, an upload of 12,000 rows (30.7 MB) took 0.002 s, and an upload of 16,000 rows (41 MB) did not finish in 100 s; that held for ttnn 0.80.0 (numpy 1.26.4 and 2.5.3) and for ttnn 0.82.0 (numpy 1.26.4). The host's source build of tt-metal (also 0.80.0) uploaded the whole table in 0.02 s, in the main thread and in a worker thread. Until issue 915 is understood, this bundle's pinned ttnn cannot serve the port on that host.
- A start-up that is stuck needs SIGKILL and a chip reset. While the start-up thread is stuck, SIGTERM sent to the server is ignored (uvicorn waits for the lifespan start-up to end). This is a known limit and is not fixed here.
- Decode speed through the server was measured once, with the source-build ttnn and not the bundle's environment (section "Through the server"): 63.6 to 64.0 tokens per second on three of four requests, with replies of 272 to 535 tokens. The PR 911 runs used a cache of 2,048 positions. The server run allowed 8,192 positions and used at most about 1,600 (1,060 prompt positions and at most 535 generated), so no step time near 8,192 positions has been measured.
- If a trace capture or release fails in a way the port cannot undo, the port refuses all work and so does the server (`503`) until it is restarted. That path has been tested on a stand-in for ttnn and has not run on a chip.
- The chip port was checked for 1,068 positions (a 1,060 position prefill and 8 decode steps) with a cache of 2,048 positions. Longer generations (the model card speaks of SVG documents past 10,000 tokens) were not run on the chip. The server's default limit of 8,192 positions and its ceiling of 32,768 are settings. No generation that long was measured. An SVG cut at the token limit is not valid SVG.
- Quality of the generated SVG was checked on four images only. The four replies from the server run render, and the mean grey difference to the reference picture is 2.2 to 5.1 for three of them and 25.7 for the icon, whose inner red ring is a different shape (section "Through the server"). The output is not equal to the reference, and four images do not show visual fidelity in general.
- The image encoder runs on the host CPU in bf16 and can take many seconds per request, more on a loaded host. Only the SAM-plus-CLIP flow at 2,048 by 2,048 (the model card's untiled flow) is implemented; the model's tiled flow for local views is not.
- The image types accepted are PNG, JPEG, WebP, GIF and BMP (the first frame of an animation). An image over the limits above is refused.
- The server has no sign-in, no TLS and no rate limit. It binds 127.0.0.1 by default; `HOST=0.0.0.0` listens on every interface, which is only for a network you trust. It decodes images that clients send (an image more than 4,096 times longer than it is wide, such as 5,000 by 1, is accepted and becomes a one pixel line on the grey canvas); the limits above bound the memory a request can take, and they are not a substitute for keeping the port private.
- The generated SVG is model output. Treat it as untrusted: it can hold scripts and links. Render it with a renderer that does not run scripts, and do not embed it in a web page without sanitising it.
- Tested on one machine with Blackhole chips, with `ttnn` 0.80.0 as built from the tt-metal source on that host, Python 3.12. The pinned PyPI wheel of the same version did not start the server there (issue 915). Other board types were not tested.

## Licensing

The model is released by Baidu under the MIT License (`LICENSE` in the upstream repository). The decoder port, the host image encoder, the server and the tools in this bundle are Copyright 2026 Tenstorrent USA, Inc., under the Apache License 2.0 (`LICENSE`, `NOTICE` in this bundle). The encoder layers re-state those of the model repository (MIT), which adapt Meta's segment-anything (Apache License 2.0) and the DeepSeek-OCR CLIP tower (MIT); see `NOTICE`.

## Related packages

- Upstream model: [baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG).

## Feedback

Questions and reports: the Discussions tab of this repository, or support@tenstorrent.com.

## Provenance

| component | built from |
| --- | --- |
| weights | `baidu/Unlimited-SVG` at `b639846504cd82058351bd2db65da17c4a848b6c`, downloaded at first start; the bundle does not hold them |
| decoder port | `extra_code/unlimited_svg_port.py`, written for this model and compared with the Hugging Face CPU captures as above; the sparse traced decode was checked on the chip by the PR 911 runs, not through this server |
| image encoder | `extra_code/unlimited_svg_encoder.py`: the SAM, CLIP and projector layers re-stated in plain torch. It reads only tensors from the safetensors file; no code from the model repository is imported or run |
| server | `extra_code/unlimited_svg_asgi.py` (ASGI app served by uvicorn) |
| runner | `unlimited_svg_model.py` at the bundle root, which re-exports the app for tt-model's packager |
| bring-up and measurement records | `docs/run-logs/2026-12-03-unlimited-svg-mirror.md`, `docs/run-logs/2026-12-03-unlimited-svg-chip-run.md` and `docs/run-logs/2026-12-03-unlimited-svg-package.md` in the tt-orchard repository |
| integrity | `SHA256SUMS` lists the hash of every file |
