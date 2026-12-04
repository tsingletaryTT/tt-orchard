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

## Review round 1 (PR 913, Copilot, seven findings, all real)

Each fix started from a failing test, and each guard has a mutation that turns a test red (15 mutations, all red).

| finding | change | test |
|---|---|---|
| The busy check ran after the whole body was read, so concurrent uploads each held a body in memory | The single slot is taken first. A busy server answers 503 and reads none of the body. The slot is held while the body is read and released on every refusal, a disconnect and a timeout. A declared `Content-Length` over the limit gets 413 and an unusable one 400, both without a read. A body that has not arrived in 120 s gets 408. | `test_a_busy_server_refuses_before_it_reads_any_of_the_body`, `test_a_declared_length_over_the_limit_...`, `test_an_unusable_content_length_...`, `test_the_slot_is_free_after_every_way_a_body_can_be_refused`, `test_a_body_that_stops_arriving_...`, `test_a_slow_upload_holds_the_slot_...` |
| The boot answer pattern accepted an SVG with no drawing | The pattern needs a drawing element (path, rect, circle, ellipse, line, polyline, polygon, text) inside the svg. It reads structure only and does not parse the XML. | `test_the_answer_pattern_passes_a_whole_svg_...` (empty with a `viewBox`, empty group, defs only) |
| Two attention masks were alive at once in a global block | The mask is deleted after each chunk's attention call. | `test_only_one_attention_bias_is_alive_at_a_time` (weak references checked at each build) |
| Pixels were rounded to bfloat16 before the encoder's own cast | `to_tensor` returns float32 and `Encoder.project` casts once. A bfloat16 encoder gets the same values as before. | `test_to_tensor_normalises_...`, `test_a_float32_encoder_gets_unrounded_pixels_...` |
| `stream_options.include_usage` was accepted and dropped | It is validated (an object, only `include_usage`, a boolean, and only with `"stream": true`) and a streamed reply ends with a chunk that has no choices and a `usage` object, before `[DONE]`. | `test_a_stream_gives_usage_...`, `test_stream_options_are_checked`, `test_stream_options_without_a_stream_are_refused` |
| A streamed reply carried no `notes` | The first event carries `notes` when there are any. | `test_the_first_stream_event_carries_the_notes_...` |
| The start-up test left a stand-in `ttnn` in `sys.modules` | The original entry is captured before the stand-in is installed. | `test_the_start_up_test_puts_the_original_ttnn_module_back` |

Order of refusals changed: a busy server now answers 503 before it validates anything, so a malformed request sent while another runs gets 503 (it used to get 400).
After the float32 change the shapes capture was run through `check_encoder.py` again: the projector cosine is 0.9996784 and the largest absolute difference 0.2285, both equal to the earlier run, so the bfloat16 path is unchanged. The other three images were not re-run.

## Run without the optional packages (coordinator check on a bare virtual environment, pytest only)

The four test files of this PR collected on that environment, and `tests/test_can_unlimited_svg.py` then had one failure (the validator test needs PIL, which the server imports when it opens the image) and three errors (the gate tests need `tt_kernel`, tt-model's own module, and were guarded only by finding the `tt-model` program). The same run showed that two encoder loader tests needed `tokenizers` and `safetensors` without skipping.

- The PIL test skips with `pytest.importorskip("PIL", reason=...)`. The staging tests skip unless the `tt-model` program and `tt_kernel` are both available, and the skip reason says so. The two loader tests skip when `safetensors` or `tokenizers` is missing.
- `tests/test_unlimited_svg_run_without_extras.py` runs the Unlimited-SVG test files in a child process in which one of PIL, `tt_kernel`, torch, `tokenizers` or `safetensors` (or PIL and `tt_kernel` together) cannot be imported, and requires that nothing fails or errors and that each skip names what is missing. It was red before the fixes (four cases) and four mutations that remove one guard each turn it red. `tests/test_unlimited_svg_collect_without_torch.py` from PR 909 checks collection only, and its file pattern already includes the four files here.
- On the bare environment after the fixes: 21 passed, 7 skipped, nothing failed.

## Review round 2 (PR 913, Copilot, three findings, all real)

| finding | change | test |
|---|---|---|
| The request body was built with `body += chunk`, which copies everything read so far for every chunk | The chunks are collected in a list and joined once. The size cap is still checked for every chunk, so an upload costs no more than the limit plus one chunk. | `test_the_body_is_not_built_by_repeated_concatenation` (chunks that count when they are added to another bytes object), `test_the_body_cap_is_still_checked_for_every_chunk` (the cap, one byte under, at and over it, empty chunks) |
| `return_token_ids` was honoured for a plain reply and silently dropped for a stream | Honoured for a stream. Each chunk that carries text, and the finish chunk, has a `token_ids` list naming the tokens chosen since the previous chunk. A token that gave no text yet (the first bytes of a multi-byte character) is carried into the next chunk, so the lists add up to the plain reply's. Without the field, no chunk has the key. | `test_a_stream_carries_the_token_ids_in_its_chunks_when_asked`, `test_stream_token_ids_cover_tokens_that_gave_no_text_yet`, `test_a_stream_has_no_token_ids_unless_asked` |
| `check_server.py` waited for `server.started` with no exit and no bound, so a server thread that died at start-up hung it | `ServerThread` runs the server, and its wait fails at once with the thread's own error (a `SystemExit` from uvicorn's failed bind included) when the thread is no longer alive, and fails after 120 s when the server never starts. The server is stopped in a `finally`. | `tests/test_unlimited_svg_check_server.py` (five cases) |

I chose to honour the field for a stream. Refusing the combination was the other option. The server already declared `return_token_ids` as an accepted field, the card says it adds the generated token ids, and the port check needs ids from a streamed run too. Refusing would have been a narrower contract, and the per-chunk form costs one list per chunk.

Twelve mutations, each applied and each turning a test red (the body built by concatenation, the cap removed and off by one, ids missing from content chunks and from the finish chunk, the live list not recorded or left in the plain reply, ids sent unasked, a dead thread not detected, no bound, the error not chained, `SystemExit` not caught). After the change `check_server.py` ran against the real weights over real HTTP (16 tokens, all equal to the capture's).

## Review round 3 (PR 913, Copilot, two findings, both real)

| finding | change | test |
|---|---|---|
| Cancelling a request whose executor job was still queued left the slot locked for ever | `_run_in_thread` returns a shielded future, so cancelling the awaiting task no longer cancels a job that has not started (a job cancelled before it starts never runs `call()`, so `done` never resolved and the cleanup waited on it with the single slot held). A queued job for a request that is gone also does no work: `prepare` and `generate` look at a cancellation flag before they start, and the task's own cancellation sets that flag. | `test_cancelling_a_request_whose_worker_is_still_queued_frees_the_slot` (an executor with one busy thread; red as a hang bounded to 25 s before the fix), and cancellation during the body read, during the image preparation, during generation, and during a stream, each followed by a second request that must be served |
| The encoder check could not see a constant gain | Two bounds on the projector and on the merged embeddings: relative error at most 0.10 and norm ratio within 1 plus or minus 0.02. Measured on the four captures: relative error 0.0254, 0.0353, 0.0455, 0.0574; norm ratio 1.0007, 0.9989, 0.9999, 0.9999. Tolerances chosen after those measurements, with wide room. | gains of 2, 0.5, 1.1, 0.9, 1.03 and 0.97 fail while their cosine is 1.0; the review's case (the 1,024 image rows doubled in the merged tensor) fails; gains of 1.0, 1.01, 0.99, 1.019 and 0.981 with about 3 percent noise pass; the four measured results pass |

Nothing but a constant gain beyond 2 percent in norm is newly caught. The relative-error bound adds only a corner (cosine at the floor with the norm ratio at the edge of its band gives about 0.103); a test builds that case.
Mutations, all red: the executor job not shielded, `generate` and `prepare` ignoring a cancellation before they start, the task's cancellation not setting the flag, the slot not released on cancellation, generation continuing after cancellation (plain and streamed), and for the check the relative bound removed, the norm bound removed, each bound widened, the norm ratio not required and not computed.
The four captures were run through `check_encoder.py` again to get the norm ratios; all four pass the verdict.

## Review round 4: host memory of the float32 pixel path (PR 913)

Question from Copilot's fourth summary: can the float32 path exceed the memory budget? Answered by measuring, with `scripts/unlimited_svg/measure_memory.py` (one image per process; VmHWM reset between stages through /proc/self/clear_refs; torch profiler memory events for the peak of tensor allocations). CPU only, no lease. Host: 16 cores, 255 GB, load average 10 to 26 while the runs went (other agents were running; the host was not idle, so seconds are loose and sizes are what to read). Torch 2.7.0 CPU, Pillow 10.4, 8 threads. Sizes below are MiB (2^20 bytes), as the script reports them.

What the budget is. There is no setting that bounds the whole encoder path. The only memory setting is `bias_budget` (`DEFAULT_BIAS_BUDGET`, 1.5 GB, that is 1,431 MiB), which bounds the attention bias built at once. The card said to budget "several GB". This round adds `IMAGE_STAGE_BUDGET` (the same 1.5 GB) for the image path before the encoder, and the card now states measured figures.

Float32 pixels against bfloat16 first (rgba = RGBA PNG, the mode with the most copies; encoder bfloat16, weights loaded, image held through the encode as the server holds it):

| image | pipeline | pixel step, peak tensors (MiB) | encode, peak tensors (MiB) | process peak resident (MiB) |
|---|---|---|---|---|
| 6,324 x 6,324 (40 M pixels, the default limit) | float32 (now) | 144 | 1,184 | 2,193 |
| 6,324 x 6,324 | bfloat16 first (before round 1) | 144 | 1,184 | 2,199 |
| 10,000 x 10,000 (100 M pixels, the settings' ceiling) | float32 (now) | 144 | 1,184 | 2,360 |
| 10,000 x 10,000 | bfloat16 first | 144 | 1,184 | 2,427 |

The float32 step does not raise the peak. `to_tensor` always works on the padded 2,048 x 2,048 image, so its float32 tensors (48 MiB each, three alive at the peak) do not depend on the size of the upload, and the encoder still receives bfloat16 (the cast happens before the tower). The differences in resident peak (6 and 67 MiB) are allocator noise: the tensor peaks are equal.

Two real findings that the question led to:
1. A float32 encoder (`Encoder.load(..., dtype=torch.float32)`; the server does not use it) exceeded the bias budget. `slices_per_call` counted two bytes an element, so two heads of 1.07 GB each (2.15 GB) were built at once against 1.5 GB. Measured, 6,324 pixel image: encode peak tensors 2,368 MiB before the change, 1,332 MiB after (one head at a time). The count now takes the element size from the tensor.
2. The image path before the encoder was the largest transient at the ceiling. For a 10,000 x 10,000 RGBA image it peaked at 1,828 MiB resident (1,624 MiB above an idle process, no weights loaded) because `ImageOps.exif_transpose` and `convert("RGBA")` each copied the 400 MB image for no reason, and `convert("RGB")` copies an RGB one. `prepare_image` now skips those copies when there is nothing to turn and the mode already fits (the output is byte-equal to the old output on RGB, RGBA, L, LA, P with transparency and three EXIF turns of PNG and JPEG). The peak fell to 1,065 MiB resident (861 MiB above idle), and to 371 MiB above idle for 6,324 x 6,324 (651 MiB before).

The pixel limits stay as they are. At the settings' ceiling the image path now takes 861 MiB of the 1,431 MiB budget (measured), and the whole process peaks at 2,360 MiB.

Encoder check, four captures, re-run after the change (cosine, relative error, norm ratio; projector, embeds equal to four digits): shapes 0.9997, 0.0254, 1.0007; chart 0.9994, 0.0353, 0.9989; icon 0.9990, 0.0455, 0.9999; flow 0.9984, 0.0574, 0.9999. All four pass the verdict at 0.995, 0.10 and 1 plus or minus 0.02. The numbers equal the round 3 numbers.

Tests: `test_every_bias_the_attention_builds_fits_the_budget_in_the_dtype_it_runs_in` (the bias tensors the attention builds, both dtypes; red before the fix for float32), `test_slices_per_call_counts_the_element_size`, `test_the_largest_allowed_image_keeps_the_image_path_inside_its_budget` (a real measurement in a child process: the 6,324 x 6,324 RGBA image against `IMAGE_STAGE_BUDGET`, and the same bytes per pixel scaled to the ceiling's 100 M pixels; the scaling errs high, 0.97e9 bytes against the measured 861 MiB, which is 0.90e9 bytes), `test_the_prepared_image_is_the_same_whether_or_not_the_copies_are_skipped`, `test_prepare_image_does_not_change_the_image_it_is_given`. The measured test takes about 4 s.
Mutations: slices_per_call ignoring the element size (red); the exif copy and the RGBA copy both put back (red, 1.70 GB at the ceiling against 1.5 GB); orientation ignored (red); only one of the two copies put back stays green (each alone stays under the budget).
Not measured: the decoder's host memory, JPEG, WebP, GIF and BMP decoding (PNG only), and a host with nothing else running.

## Review round 5 (PR 913, Copilot, one finding, real)

The memory test of round 4 skips when its child cannot write /proc/self/clear_refs. Its skip reasons ("can only be reset on Linux", "does not let a process reset its resident peak") matched none of the words the run-without-extras guard accepts, so on a container or a read-only /proc the guard would have failed. Reproduced by pointing the child, through `UNLIMITED_SVG_TEST_CLEAR_REFS`, at an unwritable path (the guard test was red first: the override did not exist, so nothing skipped). Fix: one skip reason, "resident-peak reset not available here (...)", which contains "not available"; the child exits 77 on any OSError from the write, and the parent skips on 77. The guard's pattern is `SKIP_REASON` with `unknown_skips()`, and `test_the_skip_check_accepts_the_known_reasons_and_rejects_an_unknown_one` keeps it strict. Mutations, all red: old reason text; the whitelist accepting everything; the override ignored; exit 1 instead of 77; "not available" removed from the whitelist.

## Review round 6 (PR 913, Copilot, two findings)

1. Extreme aspect ratios. Reproduced first: 5,000 by 1 and 1 by 5,000 (accepted by the server's checks) raised `ValueError: height and width must be > 0` in `ImageOps.pad` and the server answered 500 "image preparation failed". The failure starts at 4,097 by 1 (2048/4097 rounds to 0). Decision: serve the image, not refuse it; a thin line is a valid, if useless, input and the model gets the same grey canvas with the line in the middle. 9 tests red before the fix. No change for any image whose scaled short edge rounds to 1 or more (4,095 by 1 equals `ImageOps.pad` byte for byte). Mutations red: no clamp (9 failed, the server tests give 500), line not centred, orientation swapped. Equivalent mutant: `int` in place of `round` for the short edge (the fallback gives the pixels Pillow gives for a one pixel edge).
2. Platform skip reasons: the round 5 change (9bc446d0) had already replaced both reasons with "resident-peak reset not available here (...)", which the whitelist accepts. This round adds a test that a skip that only mentions the resident peak still fails, and that the exact new wording passes.

## Traced decode in the server (after PR 911 merged into main at 615bb88d)

`origin/main` merged into the branch (project-log conflicts kept on both sides; the PR 911 text is unchanged). Read `scripts/unlimited_svg/ttnn_port.py` as merged: `UnlimitedSVGPort(..., moe_decode="sparse")`, `reset()` (allocates nothing, safe with a trace live), `prefill` (releases the live trace), `enable_trace()` (needs a trace region on the device; a failed capture leaves no trace; an unrecoverable failure sets `unusable` and every later call raises), `decode_static(token, traced=True)` (raises `no complete trace` without a capture). The decoder file is unchanged.

Server changes. `startup` opens the device with `trace_region_size` (setting `UNLIMITED_SVG_TRACE_REGION_MB`, default 256, the only size the chip runs used) and builds the port with `moe_decode="sparse"`. `generate` runs `reset`, `prefill`, then `enable_trace` when the first token that needs a step comes, then one `decode_static(token, traced=True)` per token; `timings.trace_s` is the capture time and sits inside `decode_s`. Greedy decoding, the shielded executor job, the cancellation flags and the single slot are unchanged. A port whose `unusable` attribute is set makes `/health` and every chat request answer 503 (the reason goes to the log once; the client gets a fixed sentence). `cpu_decoder.py` gives the same calls (`enable_trace`, `decode_static`, `unusable`) so `check_server.py` still runs the whole server on a CPU.

Tests first: the scripted decoder of the server tests lost its `decode` and gained the port's rules (a traced step without a capture raises; a prefill drops the capture), so the server could not pass while it still called `decode`; 41 tests were red before the change. New: the exact call sequence for two requests in a row, no capture when the prefill's token ends the text or `max_tokens` is 1, the stream uses the same sequence, no eager or legacy call, refusal and `/health` when `unusable` is set before and during a request, the reason logged once, the start-up arguments (`trace_region_size`, `moe_decode`), the setting's bounds. The start-up test with the real port on `fake_ttnn` now runs a second request with the trace live from the first (the prefill releases it and the server captures it again) and checks the tokens against the host-router decode.
Mutations, all red: no `enable_trace` (the port's own refusal reaches the server as 500s); no `reset`; no admission refusal; no `/health` refusal; an eager step in place of the traced one; no `moe_decode`; no trace region; `enable_trace` every step; the reason logged every time; capture before the loop even when no step is needed. For the CPU stand-in: the prefill not dropping the capture; the traced step not refused.

Card and notes: `docs/canning.md` interface note rewritten for the merged sequence; the card's performance section states the PR 911 decoder figures (traced step 15.3 ms, 15.3 to 15.7 across runs, load 2.4 to 7.3; prefill 0.31 to 0.52 s; capture 29 to 86 ms) with their conditions and says that no rate through the server has been measured. `can stage` and `can gate` run again on the branch (dry): 11 files, gate passed, the staged port and server are byte-identical to the repository files.
Not done: no chip, no lease, no run of the server on a chip. The failure paths of the trace (a capture or release that raises, `unusable`) and any trace region other than 256 MB or `max_len` other than 2,048 have not run on a chip.

## Review round 8 (PR 913, Copilot, two findings, both real)

1. The stream queue had no limit and the slot went at the end of generation. A client that stops reading let the whole answer pile up in the queue, and the next request ran while the first one's upload (`r`, `embeds`) and output were still held by a blocked send. Now: the queue holds at most 8 events (`STREAM_QUEUE_MAX`); the decode thread waits when it is full and gives up (`_Abandoned`) as soon as the client has left; every send (stream and plain reply) is watched for a client that left and ends after `SEND_TIMEOUT_S` (120 s); and the slot is released in one place, the route's `finally`, after the worker job has ended and the response has gone out (the plain reply too). Bound on buffered output: 10 events (8 queued, one in the blocked send, one in the worker's hand); an event measured 229 bytes for one ordinary token with a token id, 997 bytes for a 128-character token of escaped non-ASCII text (the longest token in the vocabulary is 128 bytes), so about 2.3 KB typical and about 10 KB worst. Tests with a client that stops reading: the decoder stops after at most 11 steps of a 400-step answer and does not creep on; a second request gets 503 while the stream is stalled, also after generation ended; the slot stays taken while the worker job runs after the client left, and is free after it; a stalled client that leaves stops the held decoder; a client that never reads is dropped after the timeout; a stalled plain reply holds the slot. Mutations, all red: unbounded queue, slot released at generation end (stream and plain reply), slot released before the worker ended, no send timeout, send ignoring a client that left, the decode thread's wait not noticing a client that left (the test hangs and is cut at 25 s).
2. A JSON body with 100,000 opening brackets (100 KB, under the body limit) raised RecursionError and became an unhandled error. Now a 400 "the body is not JSON the server can read: it nests too deeply". Tested for nested arrays, nested objects, an open `messages` value, and a body with `"stream": true` and a deep unknown field; mutation (catch removed) red. MemoryError: the costliest body under the limit is made of empty containers; at the default limit (22.4 MB) the parse peaked 515 MB above the process before it, in a fresh process; a test builds that body and checks the growth stays under 1.5 GB. The single slot means one parse at a time. No catch for MemoryError was added.

## Review round 9 (PR 913, Copilot, two findings, both real, plus the round 8 thread)

1. Shutdown closed the device after a failed wait. `_close_when_idle` called `close()` whether or not `LOCK.acquire(timeout)` had succeeded; a request thread can still be using the decoder (cancelling the task does not stop the thread). Now the device is closed only when the slot was acquired (the slot is held until the worker thread ends, which round 8 made true for stream and plain replies). On a timeout: nothing is closed, "shutdown timeout ... the device was not closed and is still open" goes to stderr, and the lifespan answers `lifespan.shutdown.failed` (the process exits with the chip open; the lease and any reset are the operator's, said on the card). Tests: the helper alone (free slot closes once and returns True; a held slot with a 0.3 s wait returns False and closes nothing), the stderr line, a lifespan test with a request whose decoder call is held (closed stays empty, `shutdown.failed` sent, the request then finishes), and the normal lifespan (closed once, `shutdown.complete`). Mutations red: close after the failed acquire; always answer complete.
2. `_Pieces` kept every invalid byte in `pending`, because a complete U+FFFD also ends in U+FFFD, and decoded the whole run again at each token (quadratic; a 3,000-byte run was 4.5 million ids decoded; one huge piece at the end). Now each token's bytes go through `codecs.getincrementaldecoder("utf-8")(errors="replace")`, which holds at most 3 bytes and returns complete replacement characters at once. A token's bytes: the text of its single-id decode when that has no U+FFFD, otherwise the byte-level alphabet's byte for the token (a part of a character or an invalid byte). Tests: a run of 3,000 invalid bytes keeps at most 3 bytes pending, each byte comes out at once, and the tokenizer decodes at most 3 x n ids (it is n); output equals the tokenizer's decode of all ids for valid text (ASCII, accents, CJK, an emoji), and equals `bytes.decode("utf-8", "replace")` for a stream with invalid and cut sequences; a split character comes out whole at its last byte; a piece is at most one token plus three held bytes, so the 10-event bound of round 8 stands. Mutations red: invalid bytes kept in pending (old behaviour), a strict decoder, the raw byte of a partial token not used.
3. The round 8 thread (comment 4796210034, on c44dc636). All three asks hold in d603aa11: see the report for the lines.

## Review of PR 913, round 10 (Copilot summary: unsupported image options accepted silently; the check can pass with empty or short captures)

Read first, then fixed.

1. Options accepted and ignored. Real. Before this round `detail` on the `image_url` object, any extra key on a message, a text part, an image part or the `image_url` object, and a `model` other than the served one were all accepted and ignored with no note. Multiple images, non-image parts, images outside a user message and unknown top-level fields were already refused. Now `_only_keys` refuses an unknown key on a message (`role`, `content`), a text part (`type`, `text`), an image part (`type`, `image_url`) and the `image_url` object (`url`, `detail`) with a 400 that names the keys; `detail` must be `auto` or absent. A different `model` is served and `notes` says so. Requests with text and one `image_url` (with or without `detail: "auto"`) work as before. The card, the server docstring and `docs/canning.md` say all of this.
2. The check could pass with no evidence. Real, in `scripts/unlimited_svg/check_server.py`: `n >= min(8, len(ref))` passed an empty capture (bar 0) and an empty or short reply, and nothing looked at the text, `completion_tokens` or `finish_reason`. The verdict is now `build_result` (pure): at least 8 capture ids, at least 8 reply ids, the first 8 equal, non-empty text, `usage.completion_tokens == len(ids)`, the expected prompt length, `finish_reason` `stop` or `length`, status 200; a reply of the wrong shape fails with a reason and does not raise; `why` lists every reason. `check_encoder.py`, `hw_test.py`, `bench_decode.py` and `check_reuse.py` verdicts were read and need no change.
3. Tests first (10 red for the server; the check tests run against the new function), mutations red: each `_only_keys` call removed (4), the `detail` test removed, `detail` allowing `low`, the model note removed, the model note always on; each clause of `build_result` removed (8), `pass` forced true, the shape handler narrowed. One mutant stayed green: the old prefix bar `min(min_tokens, len(ref))` is equivalent now that the capture length is checked on its own.

## Review of PR 913, round 11 (Copilot summary: start-up device-clean-up failures; health-check errors that can leave stale passing results)

Read first, then fixed.

1. Start-up and shutdown clean-up in `pkgsrc/server/unlimited_svg_asgi.py`. The device was closed only when the port build raised. Three gaps: (a) an error from `close_device` inside that except block replaced the port error, so the log and `lifespan.startup.failed` named the close error and hid the cause; (b) the `ready` line and `STATE["decoder"]` came after the try, so a closed stdout (BrokenPipeError) left the chip open; (c) at shutdown an error from `close_device` escaped the lifespan task, so uvicorn saw an exception and no `shutdown.failed`. Now the port build, the state update and the ready line sit in one try; on failure the decoder is removed from STATE, the device is closed, and a failed close is written to stderr (it does not replace the cause, which is re-raised); at shutdown a raising close writes stderr and sends `lifespan.shutdown.failed` with the error. A device that fails to open has nothing to close, and the encoder load, which runs before the device opens, cannot leave it open (tests added for both). On a failed start-up uvicorn exits non-zero; the process exit then releases the chip, and the lease and any reset remain the operator's. `hw_test.py`, `bench_decode.py` and `check_reuse.py` open the device inside the try, close it in the finally, write the result on every path (older result moved to `.previous` first) and exit non-zero: nothing missing.
2. Stale results. Real in four places. `check_server.py`, `check_encoder.py` and `measure_memory.py` wrote `--out` only after success, so an error left the previous file. `check_server.py` also let an HTTP error status raise before the verdict saw it. `orchard/can.py` `boot_check` left an older `boot-check.json` in place when anything other than an `OSError` was raised (for example `http.client.IncompleteRead`, or a failure before the server started), and a protocol error from the health probe aborted the whole check. Now `scripts/unlimited_svg/results.py` moves the old file aside, runs the body and writes a result on every way out (`crash`, `interrupted`, or a normal end), exit 2, 130, 143 or the verdict; `check_encoder.py` does the same for `--save-embeds`; `post_json` returns an HTTP error status and body to the verdict; `boot_check` moves `boot-check.json` to `.previous` first, records any exception as a failed `crash` check, and retries on `HTTPException` in the health wait. `check_mirror.py` is a development script with no verdict and is left for an issue.
3. Tests. The server tests (3 red on the old code, 2 more that pin behaviour that was already right) and the `boot_check` tests (4 red) were written first. The 15 tests of `tests/test_unlimited_svg_stale_results.py` were written after `results.py`, so they were not seen red on the old code; the mutations show them red instead: every `move_aside` call removed (three scripts and the `--save-embeds` path), the `except Exception` and `except SystemExit` clauses narrowed, the crash exit code forced to 0, the interrupt code forced to 0, the write removed, `unlink` in place of the move, and the HTTP error handler narrowed. Server mutations red: the ready line moved out of the try is covered by the close-removed mutant (3 red), the decoder removal from STATE, the narrowed except in `_close_after_failure`, and the narrowed shutdown except. `boot_check` mutations red: the move removed, `except OSError` only, the health-loop `HTTPException` removed, a crash recorded as ok.

## Review of PR 913, round 12 (Copilot summary: start-up cancellation can leave a loaded device unclosed; optional-dependency import failures can preserve stale passing results)

1. Start-up cancellation. Real. The start-up runs through `run_in_executor`. Cancelling the lifespan task (uvicorn's loop teardown does that) ends the await but not the thread, so the thread could finish opening the chip and return a close function that nobody held; asyncio then waits for the thread at exit and the device was never closed by us. Now the thread's job is `_startup_thread`, which hands its close function over under a lock (`_StartupHandoff`). The cancel marks the hand-off as cancelled and closes a device that was already delivered; a thread that finishes after the cancel sees the mark and closes its own device. Exactly one side closes it; the lifespan task re-raises `CancelledError` and never holds the close function, so the shutdown path has nothing to close a second time. Tests with the fake ttnn: cancel during a blocked port build, release the build, `close_device` called once (and not before the build ended); both orders of the hand-off on their own; a normal start-up still hands the close function to the shutdown path (closes once). Mutations red: no `_abandon_startup` on cancel, delivery ignoring the cancel, the delivered closer not cleared (second cancel closes twice), no close by the late thread, the plain `startup` as the job.
2. Import failures. Real in all six scripts with `--out`. `check_server.py`, `check_encoder.py`, `measure_memory.py`, `hw_test.py`, `bench_decode.py` and `check_reuse.py` imported torch at the top of the file (and `measure_memory.py` the encoder), so a machine without it died before the old `--out` was moved aside and before a result was written. Now no heavy module is imported at the top; each is imported inside the recorded run (or inside the small function that uses it), so an ImportError becomes a `crash` result with exit 2 and the old file at `.previous`. `tests/test_unlimited_svg_import_failures.py` runs each script in a child process with a module blocked (torch, PIL, tokenizers and safetensors for the CPU scripts; torch and ttnn for the chip scripts) and an older passing `--out` present: 18 cases. On the old scripts the 6 torch cases were red (the other 12 already passed, because those imports were inside the run); with the new scripts all 18 pass. `cross_check_encoder.py` writes no result file, and `check_mirror.py` is issue 914.

