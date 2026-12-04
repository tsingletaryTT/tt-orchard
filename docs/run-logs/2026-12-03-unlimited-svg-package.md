# Unlimited-SVG package: host encoder, server and dry build, 2026-12-03

This round took the chip-checked decoder port (`2026-12-03-unlimited-svg-chip-run.md`) to a bundle built with `tt-orchard can`. No chip was used and no lease was taken. Nothing was uploaded.
What was built: the host image encoder (`pkgsrc/runtime/unlimited_svg_encoder.py`), the ASGI server (`pkgsrc/server/unlimited_svg_asgi.py`), the can spec (`config/can.unlimited-svg.toml`), the card, and the checks in `scripts/unlimited_svg/`.
The decoder (`scripts/unlimited_svg/ttnn_port.py`) was not changed. The bundle ships whatever version of that file is on the branch when it is built.

## Encoder against the Hugging Face captures

`scripts/unlimited_svg/check_encoder.py`, CPU, bf16, `torch` 2.7.0, 8 threads, a host with a load average of 50 to 80. Raw JSON is kept outside the repository with the weights.

| image | image pixels equal the capture's | projector cosine | projector relative difference | rows from tables equal | encoder time |
|---|---|---:|---:|---|---:|
| shapes | yes | 0.99968 | 0.025 | yes | 52 s |
| chart | yes | 0.99938 | 0.035 | yes | 61 s |
| icon | yes | 0.99896 | 0.045 | yes | 59 s |
| flow | yes | 0.99835 | 0.057 | yes | 62 s |

The first floor for the cosine was 0.999, set after the shapes run. The icon and flow runs fell below it. The code was not at fault: the module against its own float32 run gives a cosine of 0.9974 at 1,280 pixels (an earlier run of the same comparison gave 0.9982; the gap was not traced).
The floor is now 0.995, chosen after all four results were known. It is a check against gross errors. It does not decide whether the layers are the same.

Evidence that the layers are the same (`scripts/unlimited_svg/cross_check_encoder.py`, shapes image at 1,280 by 1,280 pixels, real weights, float32): SAM and CLIP outputs differ from the model repository's own `deepencoder.py` by exactly 0.0. The full 2,048 pixel size was not compared in float32.

### Mutations of the encoder on real weights

Each mutation was applied to the encoder file, `check_encoder.py` was run on the shapes capture, and the file was restored. The table says whether the verdict at the final floor (0.995) catches it.

| mutation | projector cosine | caught by |
|---|---:|---|
| CLIP position table resized without antialiasing | 0.9989 | not by the verdict; a unit test (`antialiased`) catches it |
| SAM position table resized without antialiasing | 0.9967 | not by the verdict; a unit test catches it |
| row-end vector replaced by the separator vector | 0.99968 | the row check |
| pad colour 128 | 0.99945 | the image hash |
| CLIP MLP uses GELU instead of quick-GELU | 0.9686 | the cosine |
| SAM relative-position bias set to zero | 0.346 | the cosine |
| projector input order swapped (SAM rows first) | 0.085 | the cosine |
| CLIP pre-layer-norm skipped | 0.482 | the cosine |

At the first floor of 0.999 the two resize mutations were caught by the cosine as well. At 0.995 they are not, so unit tests were added; both turn red when the mutation is applied.

## Server against the torch stand-in, over HTTP

`scripts/unlimited_svg/check_server.py`: uvicorn on the loopback address, the real validator, the real encoder, the real weights, and `cpu_decoder.CpuDecoder` (the torch mirror) in place of the chip. The shapes image was sent as a data URL with `max_tokens` 64.
Result: HTTP 200, finish reason `length`, 64 completion tokens, 1,060 prompt tokens, and all 64 token ids equal the Hugging Face capture's. Timings on the busy host: encoder 42 s, prefill 12.9 s, decode 9.0 tokens per second (CPU mirror). These are not chip numbers.

## Dry build

`tt-orchard can stage config/can.unlimited-svg.toml --out <new directory>` staged 11 files (144 KB, no weights) and `can gate` passed. The staged encoder is byte-identical to the file in the repository. `run.sh` binds 127.0.0.1 and defaults to port 20190, and starts uvicorn with `--lifespan on`.
`tt-orchard can commands` printed the publish commands and ran none of them.
`can boot` was not run: it opens the chip and needs a lease.

## Tests and mutations

- `tests/test_unlimited_svg_asgi.py` (150 tests), `tests/test_unlimited_svg_encoder.py` (31), `tests/test_unlimited_svg_check_encoder.py` (28), `tests/test_can_unlimited_svg.py` (14).
- Server and scan mutations: 27 applied, all red. Two were green on the first try (the decoded-bytes limit, and decoding the image before the size check); a test was written for each and both are now red. A mutation that records `encode_s` as 0 was first run against a test that does not read it, then against the right one (red).
- Encoder unit mutations: 14 earlier, 4 added (two resize kernels, `embeds` without the merge, `embeds` without preprocessing). All red.
- Can test mutations: seven changes to the spec (loosened answer pattern, duplicate port, wrong revision, unpinned requirement, empty ready line, 100-token limit, added text part) all red.

## Findings worth keeping

- Image preprocessing gives the same pixels as the card flow on PIL 13 and on the pinned PIL 10.4.0 (sha256 equal for all four captures).
- With and without `antialias`, PyTorch uses different cubic coefficients even when enlarging a table. A table resized the wrong way moves the projector cosine from about 0.9997 to 0.9989 (CLIP) or 0.9967 (SAM), inside the bf16 noise. Only a unit test or a float32 comparison sees it.
- The attention bias of a SAM global block (16,384 by 16,384 per head) is 537 MB in bf16. The encoder runs a global block two heads at a time under a byte budget and runs windowed blocks in one call. The first version chunked heads at a fixed count and took about 20 minutes for one image on the loaded host. After the change an image takes about a minute. The host load differed between the two runs, so the speed-up was not isolated.
- The encoder takes about 1 minute per image on a loaded 8-thread host, ahead of the first token. An idle host was not measured.

## Not done

- Boot of the bundle on a chip (`can boot`), and any speed through the server on a chip.
- Generation past 1,068 positions on the chip. The server's default limit is 8,192 positions.
- Rendering of the SVG the model writes, so no measure of visual quality.
- A fresh install of the pinned wheels (`ttnn` 0.80.0 and the rest): the pins are copied from the other full-port cans and were not installed here.
- A review of the server by someone else.
