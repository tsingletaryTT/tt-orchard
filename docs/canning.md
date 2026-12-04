# Canning: ship a brought-up model as a v6 thin bundle

Another person cannot install a model just because it runs on the chip. The canning step (`orchard/can.py`, `tt-orchard can`) turns the pieces of a brought-up model into a **v6 thin bundle**: a directory with `tt_kernel_manifest.json`, `install.sh`, `run.sh`, pinned `requirements.txt`, the model's code and a card. `tt-model` installs such a bundle into its own venv and serves it. `tt-model serve ORG/NAME` refuses a package that has no `tt_kernel_manifest.json`, which is why the recipe packages (a `run.sh` plus a draft container `tt-model.yaml`) could not be served by it.

The first can is Granite-4.0-H-1B (`config/can.granite.toml`). It was staged, installed in a copy and served on one chip. The numbers are in `docs/run-logs/2026-10-30-granite-thin-bundle.md`.

## What you write

One spec file (TOML), and for a model whose server is not an ASGI app, a thin ASGI adapter.

```toml
[can]
name = "granite-4.0-h-1b-blackhole"
kind = "tt-dit-server"            # or "vllm"
app = "granite_asgi:app"          # kind tt-dit-server: module:attribute that uvicorn serves
model_py = "pkgsrc/can/granite_model.py"     # the runner file; copied to the bundle root. Nothing imports it for this kind
readme = "pkgsrc/can/granite-README.md"      # the card, copied as it is
mesh = "P150"
device_count = 1
port = 20110                      # the default port in run.sh; never 8000, 8011, 8012, 8780, 8100-8103
requirements = ["ttnn==0.80.0", "numpy==1.26.4", ...]   # every line name==version
verify = ["import granite_asgi"]  # run at the end of install.sh; must not open a device

[weights]
repo = "ibm-granite/granite-4.0-h-1b"
revision = "<40-character commit>"

[[extra_code]]                    # code that goes to extra_code/, which run.sh puts on PYTHONPATH
src = "pkgsrc/runtime/granite_chip.py"
dst = "granite_chip.py"

[[bundle_file]]                   # files at the bundle root (LICENSE, NOTICE, tools)
src = "LICENSE"
dst = "LICENSE"

[check]                           # what the boot check asks of the served bundle
expect = "Paris"
min_decode_tok_s = 30.0
ready_contains = ['"chunked_prefill": true']
```

Paths are relative to the directory the command runs in (`--base` changes that). A source must be a regular file inside it.

Optional `[can] card_profile = "catalog"` (2026-11-01) makes the gate read the card in the bundle. It requires a `## Expected performance` section that holds a table row with a number, and a `## Limitations` section with text. These are the two sections tt-model's `card_publish_gaps()` names as required, and a graduated tt-inference-server entry carries the same two things (measured targets and stated known issues). Without the key the gate does not read the card. The Qwen3.5 can sets it. A heading inside a fenced code block does not count. `card_profile = "catalog-measured"` (issue 365) adds three checks: the section says whether the kernel cache was warm or cold, how many runs stand behind the numbers, and the host load during the measurement (`docs/can-cards.md`, "Review questions for a performance claim").

A bundle file under a directory named `vllm`, `vllm_tt_plugin`, `tt_vllm_plugin`, `vllm-tt-plugin` or `vllm_tt` changes the vLLM plugin or vLLM (issue 362, tenstorrent/skills PR 40). The spec needs a `[plugin_edits."PATH"]` table with `reason` and `checked` for each such file, and the gate lists the files and refuses one with no entry. See `orchard/skills/canning.md`.

## The commands

```
tt-orchard can stage config/can.granite.toml --out OUT/granite-4.0-h-1b-blackhole
tt-orchard can gate  OUT/granite-4.0-h-1b-blackhole config/can.granite.toml
tt-orchard can boot  OUT/granite-4.0-h-1b-blackhole config/can.granite.toml --work WORK [--hf-home DIR]
tt-orchard can commands config/can.granite.toml --namespace ORG     # the publish commands, as text
```

Add `--run-dir RUN` to `stage` or `boot` to write `RUN/stages/7/can.json` and an `evidence` entry (`can staged`) in the run's ledger.

Add `--state-dir DIR` to `stage`, `gate` or `boot` to write `DIR/NAME.can-state.json`, a small record of the gate result and the boot result (decode rate, start time, and with `--cache-state empty|warm` the cache state). The Cans view of `tt-orchard ui` (README 5.9i) reads it from `<runs folder>/cans` or `ORCHARD_CANS_DIR`, and shows each can's spec, bundle, SHA256SUMS check and card rows beside it. The format is in `docs/superpowers/specs/2026-11-02-canning-tab-design.md`. The file is optional, and the view makes no request to the Hub.

`stage` runs `tt-model package-thin --out` (never with a repo id; stage 7's `assert_no_publish` refuses any upload-capable call), then:

- replaces `producer.hostname` in the manifest and makes `run.sh` and `install.sh` executable;
- changes `run.sh` to bind uvicorn to 127.0.0.1 (package-thin writes 0.0.0.0) and to default to the spec's port (package-thin writes 8000); `HOST` and `PORT` still override;
- writes `SHA256SUMS`;
- runs the gate.

Stage 7 gives every package a run stages the same hardening (issue 318). `can.harden` makes the scripts executable and writes `SHA256SUMS`, once when staging and again after the card and evidence are written. Stage 7's gate runs `can.hardening_problems` on each profile: the sums match, the scripts are executable, every requirement is an exact pin and a pin for a shipped wheel names that wheel's version. This is the spec-free part of the can gate; the checks that compare the bundle with a spec stay with `can gate`.

The gate (`can gate`) reuses stage 7's package scrub. It reports any weights file, cache, venv, link, home path, host name, token or namespace outside the card; a hash in `SHA256SUMS` that no longer matches; a manifest that `tt_kernel.manifest.Manifest.from_json` refuses or that disagrees with the spec; a `requirements.txt` line that is not an exact pin; a missing server module; a Python file that does not compile.

`boot` copies the bundle, runs the copy's `install.sh`, starts the copy's `run.sh` in its own session, waits for `/health`, sends one chat request and one streamed request, checks the answer against `[check] expect`, the decode rate against `min_decode_tok_s` and the start-up log against `ready_contains`, and stops the server by process group. The staged directory is never installed into or served. **A boot check opens the device, so run it under a lease:**

```
gozer run --chips 1 --who "claude:can" --reason "boot check of a can" --expect 20m -- \
  python bin/tt-orchard can boot OUT/NAME config/can.NAME.toml --work WORK
```

The install step does not need a lease. Run `install.sh` in the work copy first if you want it done before the lease (the boot check skips an install that is already there).

## Which kind

- **`vllm`**: the model runs behind vLLM through the tt-vllm plugin (a model class that the plugin loads, a `vllm_metadata.json`, a plugin wheel). Qwen3.5-35B is this case (`orchard/qwen35_package.py` already stages a plugin-based package, and stage 7's `orchard/package.py` shows the same `package-thin` call for a weights-swap model). The spec gives `metadata`, `plugin_wheel`, `ops_wheels`, `models_wheels`, `vllm_version`, `max_num_seqs` and `max_model_len`, and `model_py` is the file with the model class. The gate checks that every shipped wheel is byte-identical to the file the spec names. The spec also gives `extra_args`, `tt_config`, `trace_region_bytes`, `[env]` and a `[model_dir]` table, and the can does the vLLM edits stage 7 does (see the Qwen3.5-35B section at the end). Qwen3.5-35B is the first can of this kind built on hardware.
- **`tt-dit-server`**: `run.sh` serves an ASGI app with uvicorn. Use it for every model with its own server: Granite, MiniCPM3 (`scripts/minicpm3/serve.py`, a standard-library server), ACE-Step (`scripts/acestep/acestep_serve.py`), and the Gradio demo of minimax-music3-fiona-crapple (a Gradio app is an ASGI app: mount it with `gradio.mount_gradio_app` on a FastAPI app and name that app in `[can] app`).

The kind is not a statement about the model. It says which front end `tt-model` starts.

## Writing the ASGI adapter

Keep one copy of the request and generation code. `pkgsrc/server/granite_asgi.py` imports `parse_request`, `encode_prompt`, `generate`, the lock and the state from `serve.py` (shipped as `extra_code/granite_serve.py`). It adds only what the standard-library server did with `http.server`: routes, status codes, the event stream, and the settings.

Put the adapter in `extra_code/` (a `[[extra_code]]` entry) and keep the bundle root free of it. Make `model_py` a small stub that re-exports the app (`pkgsrc/can/granite_model.py`). `install.sh` runs each `verify` statement with only `extra_code/` on the path, so a module at the bundle root cannot be imported there. The first install of the Granite bundle passed when run from inside the bundle directory and failed under tt-model's own installer for this reason; the gate now reports it.

Points that were easy to get wrong:

- The device opens in the ASGI lifespan startup and closes in the shutdown. uvicorn does not accept connections until startup returns, so `/health` answers only after the model is loaded.
- Chip work runs in a worker thread, so `/health` answers while a request generates. Take the one-request lock without waiting and answer 503 at once when it is held. Release it in the worker, in a `finally`.
- A streaming client that leaves shows up as `http.disconnect` on `receive()`. Watch for it and stop the generation, or the slot stays taken.
- uvicorn passes no flags. Read the settings from environment variables, one per flag, and list them on the card.
- Resolve the weights in the app: `HF_MODEL` and `TT_MODEL_WEIGHTS_REVISION` are set by `run.sh`; use `snapshot_download(HF_MODEL, revision=...)`. For `tt-dit-server`, tt-model does not prefetch weights.

## Pins

`install.sh` runs `uv pip install -r requirements.txt` with the PyTorch CPU index added. Pin every line (`name==version`); the gate refuses anything else. ttnn 0.80.0 from PyPI requires `numpy<2`, so a model that ran on a source build with numpy 2 needs a numpy 1.x pin and a check that its code runs with it. The base HTTP stack (`fastapi`, `uvicorn`, `pydantic`, `pillow`) is added by package-thin when missing, without pins; list all four with pins yourself so the gate passes.

## What the can does not do

It does not publish. `can commands` prints text; the supervisor and the stage agents never run it. It does not make `tt-model serve ORG/NAME` work before the bundle is on the Hub, because tt-model installs a v6 bundle only from the Hub. The boot check serves the bundle's own `run.sh`, which is what `tt-model serve` runs after the install.

## Full-port models are canned by hand

Stage 7 builds a package only on the weights-only path (`--package-format v6`). A full-port run skips it, and its operator bundle lists the package as not built. A model that went through the full-port stages is
therefore packaged after the run with the commands on this page. Olmo-Hybrid-7B was the first (`config/can.olmo-hybrid-7b.toml`, adapter `pkgsrc/server/olmo_asgi.py`, the port from stage 3 copied as
`pkgsrc/runtime/olmo_hybrid_port.py`, card written by `scripts/olmo_hybrid/make_card.py` from the benchmark and divergence records under `docs/run-logs/evidence/olmo-hybrid-7b/`).
What the first one taught, each item recorded in `docs/run-logs/2026-11-08-olmo-hybrid-7b-can.md`:

- The port needs all four chips (a 1x4 mesh), so the boot check and the benchmark each take a four-chip lease from gozer. Queue for it; while four chips are leased, no other job on the box can use a board.
- The server takes one request at a time and answers a second one with 503. The adapter validates request fields and refuses what it cannot honour with a 400, holds back text that could begin a stop string, bounds stop strings (256 characters, four of them), watches for a client that left and keeps the model open until the inference thread finishes.
- The served decode rate depends on host load because the port does part of its work on the host (7.3 tok/s median, 2.2 to 12.3 across runs and boot checks). The card states the load and shows the stage 6 harness figure (13.9 tok/s) as a separate row. The spec's decode floor is a liveness check, set low on purpose.
- `tt-model serve` listens on port 20000 whatever the bundle's own default says. A check that waits on the bundle's port holds its lease until it times out.

The same page's other cans were written for models that did not come from a full-port run. The Berkelium CadQuery model has a different shape: a container (v5.1) package that reuses its base bundle's image and adds a two-chip profile (`scripts/can_cad/`, `docs/run-logs/2026-11-08-berkelium-2chip-package.md`).

## Publishing a can, and what `tt-model publish` does to the card

A person runs the publish commands; the supervisor never does. These steps apply every time:

1. Upload the staged bundle to the Hub (`hf upload`; add `--private` first and serve from the private repository if you want a check before it is public).
2. Run `tt-model publish`. It rewrites the card's front matter on the Hub (it adds the `tt-model-catalog` tag and reorders tags), so the README on the Hub no longer matches the hash in the `SHA256SUMS` you staged.
3. Regenerate `SHA256SUMS` from the files as published (a fresh download), upload it last, and verify a second fresh download against it.
4. After any later card upload, run `tt-model publish` again and check that the `tt-model-catalog` tag is still on the card. A card upload drops it.
5. A later card upload changes `README.md`, and `tt-model publish` can change it again. Repeat step 3 after the final publish of every later card update: regenerate `SHA256SUMS` from a fresh download, upload it last, and verify a second fresh download. The Olmo republish record (`docs/run-logs/2026-11-08-olmo-hybrid-7b-can.md`) follows this order.

The card must carry its own limits. For a model whose rate varies with host load, state the load and the range. State which agreement checks ran traced and which did not, and leave out a figure that the records measure differently than the heading says (a time to first token that is the whole request, for example).

## Moving a vllm can to a new vLLM release (issue 507)

A kind `vllm` can has two things that name a vLLM release: `vllm_version` in the spec (it goes to package-thin's `--vllm-version` and selects the boot check's `quirks` notes) and the plugin wheel, which `scripts/qwen35/build_wheels.py` cuts from a container image. The spec's version must describe the wheel. `scripts/qwen35/build_wheels.py` records the vLLM release of its default image as `IMAGE_VLLM_VERSION`, and `tests/test_can_vllm_pin_matches_wheel_image.py` fails when it differs from `vllm_version` in `config/can.qwen35.toml`.

To move the Qwen3.5-35B can to vLLM 0.31.0:

1. Build a container image on the plugin's 0.31.0 line (the plugin `main` since PR 254; there is no `compat/vllm-0.31` tag, so pin by commit). `tt-model package --container` builds it; the tt-metal tree and the base image must be present on the host.
2. Check what the image's plugin carries. The current image (plugin `e37ccd87`) holds local commits that are not on plugin `main`: the prefix-state index for recurrent-state hybrids, `kv_heads_replicated`, `supports_standard_dp` and the Qwen3.5-MoE registration. A can built on a `main` plugin loses them unless they are ported. Until then the can's `[env]` must set `QWEN35_PREFIX_STATE_SLOTS = "0"` so that the model does not declare prefix caching.
3. Run `build_wheels.py --image <new image>`, then change `IMAGE`, `IMAGE_VLLM_VERSION` and `vllm_version` in one commit. Re-run `can boot` on a leased board; a quirk note keyed to `0.26.0` stops matching and is re-checked.

Until step 3 the can stays at 0.26.0.

## Qwen3.5-35B-A3B (kind `vllm`, `config/can.qwen35.toml`)

The recipe package ran a published container image with a patched weight loader mounted over the image's own. A thin bundle has no image, so the can ships the same three things as wheels. What this model needed that Granite did not:

- **Wheels from the image.** The model's MoE ops (`moe_sorted_dispatch`, `moe_gather_add_rows`) are in the tt-metal build inside the image and in neither PyPI `ttnn` 0.80.0 nor the ttnn of the 27B bundles. `scripts/qwen35/build_wheels.py wheelhouse` builds three wheels from the image: ttnn (the image's own `setup.py` with `TT_FROM_PRECOMPILED_DIR`), `tt_metal_models` (the image's `models` tree with the recipe's loader patch applied, both loader hashes checked against `package_src/pins.env`) and the vLLM plugin. The output is byte-identical on a second run. The spec names the wheels, and the gate checks each shipped wheel against the file the spec names and each `requirements.txt` pin of a shipped wheel against the wheel's version.
- **Serving arguments in the spec.** `extra_args`, `tt_config`, `trace_region_bytes` and the limits go to package-thin's own flags (`--extra-arg`, `--tt-config-json`, `--trace-region-bytes`, ...); stage 7's splice is not needed. `[env]` carries the `QWEN35_*` settings. The can adds `--host "${HOST:-127.0.0.1}" --port "${PORT:-N}"` before the operator's arguments (package-thin writes neither, so vLLM would listen on every interface). The gate checks the limits, the argument run, the `additional-config` keys, the environment and the host and port words.
- **A model directory.** The checkpoint's architecture name is not the one the model class registers, so `[model_dir] base_config` ships an edited `config.json`. The can reuses stage 7's `wire_weights`, `weights_wiring_problems` and `prepare_model_dir.py`: `model-dir/` is built at start-up from the pinned snapshot and `base_config/`. The weights stay a pointer.
- **A boot check that fits vLLM.** It sends the model name `/v1/models` lists, merges `[check] request_extra` into each chat request (`enable_thinking` false for this thinking model), and times the decode rate from a streamed request when the server reports no `timings`. `tt-orchard can boot --port N` picks the port.
- **More served-model probes (issues 360, 369 to 373, 385).** After the chat and rate requests the boot check also: parses a generated function with `ast` and never runs it (`code_parse`); sends a prompt of about 2,000 measured tokens (`long_prefill`); sends a burst of `min(max_num_seqs, 8)` requests and compares the aggregate rate with the single-stream rate (`batching`, only when the can declares `max_num_seqs` above 1 and a decode rate was measured); reads the layers loaded and the KV-cache size from the server log against `num_hidden_layers` of the bundle's `base_config/config.json` and against `max_model_len` (`layers_loaded`, `kv_cache`; the numbers behind both verdicts, such as the layers completed, the cache capacity and whether it follows the plugin's own block count, the override and the concurrency line of the same cache report, and how many full-length sequences fit, are kept under `engine_facts` in `boot-check.json`); and records the log lines that look like warnings under `log_warnings` (read, never judged). `[check] prefix_caching = true` adds a timed repeated long prefix (`prefix_reuse`, a fail when the repeat is not served faster). `[check] reasoning = true` adds the reasoning probes (`reasoning_field`, `reasoning_parser`, `thinking_switch`, `budget_sweep`). `[check] quirks = [{ model, server_release, note }]` lists notes that the evidence repeats when the model and `vllm_version` match. A `--served-model-name` alias in `extra_args` is the name the listing is judged against and the name the requests carry. A probe the server does not support, or a log line a release does not print, is listed under `not_checked` with its reason and never fails the boot. Probe code is in `orchard/served_probes.py` and `orchard/served_verify.py`; stage 2 and stage 4 record the listing, two raw completions and the token counter in `swap-check.json` (`live_probe`) and `orchard/served_chat.py` judges them.
- **A shared prefix with a new suffix, warm against cold (issue 482, first slice).** When the can declares prefix caching, the boot check also resets the server's prefix cache, sends a prefix with question 1, sends the same prefix with question 2 (a cache hit with a new suffix), resets again and sends question 2 cold (`prefix_shared_suffix`). The two replies to question 2 must be equal, and the reply to question 1 must differ from the cold reply, or the probe cannot tell a stale answer from a right one and does not decide. The row is advisory: it is listed under `advisory` in `boot-check.json` and never fails the boot. It needs `/reset_prefix_cache`, which vLLM serves only when started with `VLLM_SERVER_DEV_MODE=1`; without it the row is listed with the not-checked probes and says so. The method comes from tenstorrent/skills PR 42 (tt-model-bringup 0.1.21).
- **Concurrency and isolation probes (Lottolabs study, 2026-11-24; the first chip run is owed).** When the can declares `max_num_seqs` above 1, the boot check also runs three advisory probes (`orchard/served_probes.py`). They are listed under `advisory` in `boot-check.json` (or with the not-checked probes) and never fail the boot. `concurrent_equals_alone` asks up to 16 different prompts one at a time, the first four again (the control: a server that does not repeat itself alone gets no verdict), then all at once, and each concurrent reply must equal its alone reply. `aba_isolation` asks one prompt alone, again while other, longer streams run, and again alone afterwards. `cancel_mid_decode` cuts a streamed request after three events, then asks the same prompt at once and again after a second, and checks that the server still answers `/v1/models`. A fail names the requests that changed. Some batched kernels round differently by batch composition (the Lottolabs Qwen3.6 batched card says so), so a fail says what changed and does not say the server is wrong. Three more probes exist for a caller that knows what to send and are not part of the boot check: `probe_spec_equals_plain` (the caller supplies the request options that turn speculation on and off), `probe_streamed_tool_call` (a forced tool call streamed and not streamed must carry the same arguments, and never `{}` when the tool requires some) and `probe_sampling_params_under_speculation` (vLLM answers HTTP 400 to `min_p`, `logit_bias` and `min_tokens` when speculative decoding is on, according to the Lottolabs cards; a claim of the cards that was not measured here).
- **SFPI.** The image's kernels do not compile with the newer SFPI a host may have (7.89.0; `sfpi::reinterpret` is gone), and the first boot died in kernel compilation. The ttnn wheel now carries the image's SFPI 7.74.0 in `runtime/sfpi` (`BUNDLE_SFPI`), which `run.sh` prefers to the host's. A model built for an older SFPI needs this.
- **Booted.** `can boot` passed on board 0 (decode 125.3 tok/s, start 2,334 s with an empty kernel cache on a loaded host), and the bundle also installed through tt-model's installer function and served with `tt-model serve local/... --local-only`: decode 125.75 tok/s median against the recipe's 126.83, and the six fixed prompts gave identical tokens in all 32 positions. The numbers and conditions are in `docs/run-logs/2026-10-30-qwen35-thin-bundle.md`. `scripts/qwen35/fetch_snapshot.py` downloads a snapshot with parallel range reads (about 45 MB/s against 4 to 10 MB/s for `hf download` on this host). Pins `torch==2.11.0+cpu` and `torchvision==0.26.0+cpu` keep vLLM's requirements from pulling the CUDA build of PyTorch.

## MiniCPM3-4B (`config/can.minicpm3.toml`)

Another can after Granite. It needed four things that Granite did not.

- **The standard-library server did its request checks inline.** `scripts/minicpm3/serve.py` read the body, checked the messages and built the prompt inside `Handler.do_POST`. The adapter needs the same checks without an HTTP handler, so `serve.py` now has `parse_request`, `encode_prompt` and `generate_ids`, and its handler calls them. `import ttnn` moved into `main()`, so the install check `import minicpm3_asgi` loads no device library. `generate_ids` takes a `should_stop` callable that it checks before every chip step. The prompt goes through the chip one token per step (about 30 ms each), so a client that leaves during a long prompt would otherwise hold the slot for the whole prompt.
- **The weights are a PyTorch pickle** (`pytorch_model.bin`, 8 GB) and the chip model reads one safetensors file. The adapter downloads the pinned revision, then converts once with `convert_weights.convert` into `tt-orchard-minicpm3` inside `HF_HOME` (or `MINICPM3_CACHE`). The cache file name holds a hash of the snapshot path. The pickle is read with `weights_only=True`.
- **The server reported no timings.** The boot check reads `timings.decode_tok_s`, so the adapter adds `timings` (seconds to the first piece, decode tokens per second) to the non-streaming answer.
- **A failed chip step is not recoverable.** The recipe's own boot check found that a chip that timed out once failed every later request. The adapter marks the server unusable after a failure inside a chip step: `/health` and every later request answer 503 until restart.

The adapter, `chip_model.py`, `ref_model.py`, `convert_weights.py` and `serve.py` (as `minicpm3_serve.py`) go to `extra_code/`. The pins are Granite's plus `transformers==5.19.0`; the PyPI wheel `ttnn==0.80.0` with numpy 1.26.4 ran the model unchanged (the recipe ran on a source build with numpy 2.5). Settings are `MINICPM3_*` environment variables. Greedy decoding only, default context 2048, no batched prefill and no two-chip variant, as in the recipe package. Numbers and the comparison with the recipe package are in `docs/run-logs/2026-10-30-minicpm3-thin-bundle.md`.


## ACE-Step 1.5 turbo (`config/can.acestep.toml`, `pkgsrc/server/acestep_asgi.py`)

The second can, for a model that returns audio. What it needed that Granite did not:

- **An audio boot check.** `[check] mode = "audio"` sends `path` and `body` twice (the first request compiles kernels, the second is timed) and checks the WAV: sample rate, channels, length (within 5 percent), share of 100 ms windows above -40 dBFS (`min_loud_fraction`), full-scale samples, finite samples, optionally the warm time (`max_warm_s`) and that the repeat has the same samples (`repeat_identical`). The WAV is read with the standard library (`can.wav_facts`). Compare the samples: ACE-Step's WAV files differ byte for byte between identical requests while every sample is equal. `can boot --port N` picks the port.
- **Code and weights fetched at start-up, at pinned revisions.** The model code is a 1,307-file Hugging Face repository (`sunandbean/acestep-1.5-turbo-p100a`), not shipped in the bundle. The adapter downloads it with `local_dir` (real files; links into the cache make ACE-Step run other code without an error, issue 270), compares a tree hash with `acestep_pins.json` and refuses a mismatch. The weights come from the pinned revision of the weights repository. `acestep_run.Session` keeps its private checkpoint tree under the work directory (issue 264), so nothing writes into the Hugging Face cache.
- **No stop for a request in flight.** ACE-Step cannot stop a clip half way, so a client that leaves frees the slot only when the clip ends. The worker thread releases the slot in a `finally`; a test covers the disconnect.
- **Pins that the PyTorch index can break.** install.sh gives uv the PyTorch CPU index as an extra index without `--index-strategy unsafe-best-match`, so uv takes a package from the PyTorch index when that index lists it at all. A pin that is not on that index fails the install. `torchmetrics` (1.0.3 only) and `setuptools` (70.0.0, 70.2.0, 78.1.0) hit this; `numpy`, `pillow` and `networkx` happened to be there at the pinned versions. Check each pin against `https://download.pytorch.org/whl/cpu/<name>/` before staging, or run install.sh in a copy first. Dependencies also have lower bounds that a pin set can miss: `transformers` 4.57.6 needs `peft` 0.17 or newer (the first boot failed on `peft==0.15.1`, after the chip had opened, so the failure shows up in the boot check and not in install.sh).
- **A failed start-up leaves the chip open.** If `Session.__init__` raises after the chip opened, the process aborts at exit with a UMD exception and the board needs a reset. Take the lease with `gozer run` or reset the lease afterwards.
## Second can: minimax-music3-fiona-crapple (`config/can.fiona.toml`), a music model with a Gradio page

What it needed that Granite did not:

- **No adapter for the model, one small one for the page.** The model's server is already a FastAPI app (`models.autoports.minimaxai_minimax_music3.server.app:app`). `pkgsrc/music3/fiona_asgi.py` imports it and mounts the Gradio page at `/ui` with `gradio.mount_gradio_app` (the page's `app.py` and `music_client.py` are copied unchanged from the companion repository). The mount keeps the server's lifespan, so the chip still opens in startup; `tests/test_fiona_asgi.py` checks that. The adapter also refuses to start without `HF_MODEL` (the model code falls back to the base MiniMax-Music3 weights), passes `TT_MODEL_WEIGHTS_REVISION` on as `MUSIC3_WEIGHTS_REVISION`, and puts the weight cache next to the tensor cache that `run.sh` chose.
- **A tree of code from a Hub package.** The code was not in this repository, so the spec gained `[[extra_tree]]` (a directory copied into `extra_code/`, no links, `__pycache__` skipped). The 63 files the server imports are in `pkgsrc/music3/code/` with their source and revision in `pkgsrc/music3/PROVENANCE.md`.
- **A boot check for audio.** `[check] mode = "music"` sends one `POST /v1/audio/speech` for a short WAV clip and tests the sample rate, the length and the level (peak and the share of 100 ms windows above -40 dBFS), and `[check] health_path` names a health route other than `/health`. Chat specs are unchanged.
- **Caches inside the bundle.** `run.sh` points every cache at the bundle's directory, so a boot copy grows by about 22 GB. Pass `--hf-home` to `can boot` to reuse weights already on disk (27 GB).
- **ttnn 0.80.0 from PyPI ran the code unchanged.** The Hub package ran a source build of tt-metal `v0.79.0-dev`. No code change was needed; the output is not the same samples as the container's for the same seed, and the speed under a loaded host was lower (card and `docs/run-logs/2026-10-30-fiona-thin-bundle.md`).
- **UI tests need a current gradio.** The host's gradio 4.44.1 does not import with huggingface_hub 1.33, so six UI tests skip there and run in the bundle's own venv (`gradio==6.20.0`).

## Stable Audio 3 small music (`config/can.stable-audio-3.toml`)

A can for a model that makes audio behind a job API (it has no chat endpoint). What it needed that Granite did not:

- **A front end around a job server.** The stand-alone job server (`serve/serve_audio.py` of the tt-stable-audio-3-small-music repository, copied unchanged to `pkgsrc/server/stable_audio_jobs.py`) starts a new process for each clip and loads the model every time. `pkgsrc/server/stable_audio_asgi.py` imports its `JobServer`, `Generator`, `host_allowed` and `openapi_document` and serves the same routes under uvicorn. It keeps one resident chip runtime (`ResidentChipGenerator`, which uses `audio_runtimes.ChipRuntime`) loaded between clips. The device opens in the lifespan startup; shutdown waits for a running clip before it closes the device. The job server already has a queue, so there is no separate lock: a full queue answers 429 at once. A job does not belong to the connection that submitted it, so a client that leaves does not stop its clip.
- **A boot check for jobs.** `[check] mode = "audio-job"` (orchard/can_audio.py) submits two jobs with the same settings, downloads each clip, reads its length from its own header and records both times. The first job runs against a kernel cache that the boot check's copy has never filled; the second is warm. `max_rtf` bounds the warm job's generation time divided by the clip length.
- **Files that are not in the repository.** The model library (`stable_audio_3`, MIT, not on PyPI), the model's license files and the weights are outside the repository. `[[extra_tree]]` copies a directory into `extra_code/`, and `scripts/can_stable_audio_base.py` builds the base directory the spec is staged from: it checks the library checkout's commit and that it is clean, checks that the snapshot directory is named for the pinned revision, copies the license files from it and renders the card with the license paragraphs cut from that copy. Stage with `--base BASE`.
- **Pins that fit the PyTorch index.** `install.sh` adds the PyTorch CPU index as an extra index and uv takes a package from the first index that has it, so a pin of a package that index also carries (tqdm, packaging, numpy, pillow, networkx) must be a version that index has. The first install failed on `tqdm==4.70.1` for this reason (the index stops at 4.66.5).
- **A gated model.** The weights are downloaded by the app at start (`resolve_weights`): it downloads the pinned revision, builds a cache directory that holds only that revision (the library resolves the checkpoint and the text encoder through the cache's `main` reference) and requires the download to land on the pinned revision. The account behind `HF_TOKEN` must have accepted the model's terms.
- **A card in the tt-model vernacular.** See `docs/can-cards.md`.

Run log: `docs/run-logs/2026-10-30-stable-audio-3-thin-bundle.md`.

## Unlimited-SVG (image in, text out; `config/can.unlimited-svg.toml`)

A can for a model whose input is an image. What it needed that the text models did not (record: `docs/run-logs/2026-12-03-unlimited-svg-package.md`):

- **The image side runs on the host.** `pkgsrc/runtime/unlimited_svg_encoder.py` re-states the SAM, CLIP and projector layers in plain torch and reads only tensors from the safetensors file. The model repository's own code needs `trust_remote_code`, and its `infer()` passes model output to `eval()`, so the bundle imports none of it and the app downloads only `config.json`, `tokenizer.json`, the checkpoint and the licence (`allow_patterns`). `scripts/unlimited_svg/check_encoder.py` compares the module with a Hugging Face CPU capture and judges the result in a function that a test exercises with a NaN, a missing row and a wrong image hash.
- **A request with an image.** `pkgsrc/server/unlimited_svg_asgi.py` takes one `image_url` part whose URL is a `data:` URL. It never fetches a URL, refuses any field it does not know, and any key it would ignore on a message, a part or the `image_url` object (a `detail` other than `auto` too; `model` is not checked, a different name gets a note in the reply), reads the image size from the header before it decodes a pixel, checks the base64 length before it decodes it, and bounds the body, the image bytes, the pixels and each side (the environment can lower these limits and cannot raise them past a ceiling in the code).
- **Evidence from an earlier run never stands for a run that failed.** `can boot` moves an existing `boot-check.json` to `boot-check.json.previous` before it starts, writes a failed `crash` check when any exception stops the check (a dropped connection that is not an `OSError`, a port that cannot be found), and treats a protocol error from the health probe as not ready yet. The check scripts for this can (`check_server.py`, `check_encoder.py`, `measure_memory.py`) follow the same rule through `scripts/unlimited_svg/results.py`.
- **The boot check sends its own message.** `can boot` builds `{"messages": [{"role": "user", "content": PROMPT}], ..., **request_extra}`, so `[check.request_extra]` can replace `messages`. The spec holds the five-shape test image as a data URL there, the `[check] prompt` is unused, and `expect` is a regular expression that needs a whole SVG document (`<svg ... viewBox=... </svg>`), so a reply cut at the token cap fails. `can boot` also sends `model` (taken from `/v1/models`) and, for the rate request, `rate_max_tokens`; the server accepts both.
- **Boot check: not passed (issue 915); one run through the server.** Record of the chip window of 2026-12-03 (board 0, one chip; `docs/run-logs/2026-12-03-unlimited-svg-package.md`). `tt-orchard can boot` of the bundle staged from c583d544 failed at start-up with the pinned wheel (`ttnn==0.80.0` from PyPI): the start-up thread stayed at 100 percent of one core for more than 7 minutes inside `ttnn.from_torch` of the embedding table (129,280 by 1,280 bf16, 331 MB) with the device open. A probe isolated it: 12,000 rows (30.7 MB) upload in 0.002 s, 16,000 rows (41 MB) do not finish in 100 s, with ttnn 0.80.0 (numpy 1.26.4 and 2.5.3) and ttnn 0.82.0 (numpy 1.26.4); the host's source build (reports 0.80.0) uploads the whole table in 0.02 s, in the main thread and in a worker thread. So the can's ttnn pin cannot serve this port on that host until issue 915 is understood, and the card says so and does not say the bundle booted. Through the server, with the staged bundle's own server, port and encoder files under the host's source-build ttnn (the bundle's venv and `run.sh` were not used), host load about 3: ready line encoder 0.7 s, decoder 5.1 s, `max_len` 8,192, sparse, traced, 256 MB trace region; four bring-up images, one request each: `encode_s` 11.0 to 11.5 s, `prefill_s` 0.31 to 0.68 s, `trace_s` 0.028 s (1.30 s on the first), decode 63.6 to 64.0 tokens per second on three requests and 48.9 on the first (272 tokens, first-run costs inside), 16 to 20 s per request, completion tokens 272, 294, 358, 535, `finish_reason` stop on all four, all four replies well-formed XML that renders with ImageMagick. The token ids agree with the Hugging Face CPU capture for 66, 81, 114 and 73 tokens and then diverge; the host encoder is a different computation (check floor cosine 0.995), so an early flip is expected, and the PR 911 bench matched 48 of 48 steps on the shapes capture's own embeddings. The mean absolute grey difference of 512-pixel renders against the reference's is 4.9, 2.2, 25.7 and 5.1 (shapes, chart, icon, flow); the icon's inner red ring is a different shape. The output is not equal to the reference. Known limit, left as it is: while the start-up thread is stuck, SIGTERM to the server is ignored (uvicorn waits for the lifespan start-up) and it needs SIGKILL and a chip reset.
- **`boot_check` stops its server on SIGTERM.** `tt-orchard can boot` told to stop (SIGTERM, or Ctrl-C) used to leave the server it started, and its chip, running; SIGTERM killed it at once because Python has no handler for it. `boot_check` now turns SIGTERM into an interrupt (once, so a second SIGTERM during the clean-up is ignored) that runs the `finally` that stops the server's process group (SIGTERM, then SIGKILL after 60 s, so a server that ignores SIGTERM is still killed), then ends the process with status 143. No evidence file is written on an interrupt, and the older one is already at `boot-check.json.previous`. A second interrupt while the server is being stopped kills its process group with SIGKILL at once (`_stop_surely`). The evidence is written before the server is stopped, so a server that is still running after SIGTERM and SIGKILL (`_stop` returns False) adds a failed `server_stopped` check and the evidence is written again as not passed. The server's lifespan task closes the device when it is cancelled after start-up (it waits for a shutdown message that will not come), and does not close it a second time when it is cancelled during the shutdown. The wait for the slot and the close run in an executor thread, shielded, so the event loop keeps running while a request still holds the slot (that request needs the loop to run its own clean-up and release it), and a second cancel does not end the wait.
- **The decoder port is shipped from `scripts/`.** The spec's `[[extra_code]]` entry points at `scripts/unlimited_svg/ttnn_port.py` and renames it `unlimited_svg_port.py`, so whatever version is on the branch when the can is built goes into the bundle.
- **A CPU stand-in for the decoder.** `scripts/unlimited_svg/cpu_decoder.py` (the torch mirror behind `reset`, `prefill`, `enable_trace` and `decode_static`) lets `scripts/unlimited_svg/check_server.py` run the whole server over real HTTP with real weights and no chip.
- **The decoder interface the server depends on.** The server loads `unlimited_svg_port.UnlimitedSVGPort(device, weights_path, max_len=..., moe_decode="sparse", log=...)` (the device is opened with `trace_region_size`, 256 MB by default, the size the chip runs used; `UNLIMITED_SVG_TRACE_REGION_MB` sets it) and drives it from a trace, per request in this order: `reset()` (so a request starts from an empty cache), `prefill(embeds)` with the `[1060, 1280]` bf16 prefill rows, returning the last position's logits as a host float32 tensor of 129,280 values (the server takes its argmax and refuses non-finite values), `enable_trace()`, then `decode_static(token_id, traced=True)` for each token, returning the next logits the same way. `prefill` raises `ValueError` for a prompt over `max_len`; the server checks that first. The server never calls the port's `decode` (the host-router path) or an eager `decode_static`, because both release the trace. It reads one attribute besides: `unusable`, which the port sets to a reason string when a failed trace capture or release could not be undone; from then on the server answers `503` to every chat request and to `/health` (the reason goes to the server log and the client gets a fixed sentence) until it is restarted. The server closes the device through `ttnn.close_device`; the port has no close method that it calls. A decoder that changes the call order, what `reset()` clears or the `unusable` rule is the case to re-check with `scripts/unlimited_svg/check_server.py` (CPU stand-in, `cpu_decoder.py`, which gives the same calls) and the chip test.

  The traced call sequence (PR 911, merged; the server uses it since PR 913's decode change). A traced decoder must be driven in a fixed order, because a prefill that allocates device buffers while a trace is live can corrupt the trace's memory, so `prefill` and the eager and host-router decode paths release the trace first. `reset()` allocates nothing and is safe with a trace live. `decode_static(traced=True)` raises `no complete trace: call enable_trace()` when no trace exists. The server calls `enable_trace()` only when the first token needs a decode step, so a prompt whose first token ends the text pays for no capture. Measured by the PR 911 author in `hw-results/reuse.json` (five prompts in a row, each equal to its own capture on 8 of 8 decode steps, the repeated first prompt equal to its first round; `enable_trace` 29 to 86 ms; prefill 0.31 to 0.50 s for the 1,060 positions; traced step 15.3 ms) and `hw-results/bench-sparse.json` (48 steps on the shapes capture, all 48 equal to the capture: legacy eager 26.5 tokens per second, static 63.5, traced 65.4; the traced and untraced first 8 logits agree to a cosine of 1.0). Those result files are kept outside the repository with the other chip results, and this branch did not run them. The first run through the server on a chip is below. The failure paths (a capture that raises, a release that raises, the `unusable` state) have only run on the stand-in (`scripts/unlimited_svg/fake_ttnn.py`), and a trace region other than 256 MB has not run at all.
