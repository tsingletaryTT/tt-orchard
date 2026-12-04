# /v1/systemone on RAG-Gate-27B: chip-run handoff (draft, 2026-12-03, issue 878)

Status: draft. Nothing here has run on a board. No package has been sent a `/v1/systemone` request. Every number below that describes the
machine was read from files on 2026-12-03; every statement about how the server behaves is a plan or a question, and is marked so.

## Which model, and why

Model: `ThakiCloud/RAG-Gate-27B`, served by the thin bundle `episod/rag-gate-27b-p300` (2 chips, mesh P150x2).

- Architecture: `Qwen3_5ForCausalLM`, read from the model's own `config.json` on the Hub on 2026-12-03. The bundle builds its `model-dir` from the
  Qwen3.8-27B base configuration, whose architecture is `Qwen3_5ForConditionalGeneration`. Both names match the pattern `Qwen3_5*` in the table the plugin
  announcement gives for vLLM 0.33.0. Which of the two vLLM reads for this launch is not known: the launch uses the base configuration, so the second is likely.
- It is a decision model. It reads a question, retrieved passages and whether retrieval is possible, and picks Answer, Retrieve or Stop. The bundle
  card reports a measured gate accuracy of 0.930 on 200 items, and a label agreement of 25 of 25 with the CPU model, both on `/v1/completions` logprobs.
- Speculative decoding is off in this bundle (`QWEN36_DRAFTER` is empty), so the plugin's refusal does not apply.
- It is already published and has been brought up on 2 chips (project log, 2026-10-14). The weights are not on this machine (the Hub cache holds the
  manifest and card only). They are 53.8 GB. The bundle is not installed (`tt-model list` shows it missing).

Other candidates read on the same day:

| Candidate | Result |
|---|---|
| `perplexity-ai/pplx-decider-v1.2` | Blocked at stage 2 in the run of 2026-10-19: it reads answers from a readout head at marker tokens with a non-causal mask, and no port exists. Not servable by the plugin. |
| `denis-pplx/autojev-27b` | A decision model with its own `/v1/systemone` server and custom code (a decision head). It is not an orchard package, and the plugin route would read plain next-token logits, which is not how it answers. Not a fit. |
| Hemmingway-1, openthai, Clef, AREX-2, pi, CJK-Trim | Same architecture family and also in the table, but they are chat or agent models. RAG-Gate is the closest fit to a decision API. |
| `Qwen/Qwen3-Reranker-4B` (`raahemnabeel/qwen3-reranker-4b`, 1 chip) | `Qwen3ForCausalLM`, in the table, small, and its yes/no label read is the same read. It is the cheapest first board test if the 27B setup is too costly. Its container is not loaded on this machine; the weights are in the Hub cache (7.6 GB). Its output is a yes/no relevance score, which tests the plumbing and says little about a gate. |
| `moconnor/qwen3.8-27b-qb2-regen` (the coder) | A custom C++ server, not vLLM. See the section on the coder below. Not eligible. |
| DFlash2 and MTP bundles, Olmo-Hybrid-7B, MiniCPM3-4B, Aion | Drafter on (refused with HTTP 400), or an architecture outside the table (HTTP 501). |

## What blocks serving it today

1. The bundle pins vLLM 0.26.0 and ships an older `vllm_tt_plugin` wheel (manifest `deps.vllm.version` is `0.26.0`). `/v1/systemone` arrived in vLLM 0.32 and
   the plugin honours `logprob_token_ids` only from plugin commit 65c5421 (PR 360, which targets vLLM 0.33.0). The plugin's installer script builds vLLM
   0.33.0 from source. So this bundle cannot serve the endpoint as installed. A new environment is needed. Per the memory rule of 2026-11-03, the plugin change
   must travel with the container or bundle and must not be edited in place on the host.
2. Whether the Qwen3.8 model code in the bundle (tt-metal wheels dated 2026-09-29) works under the plugin at 65c5421 and vLLM 0.33.0 is not known. Treat the first
   start as an experiment.
3. Which labels vLLM puts on the tokens for a `choice` question, and the prompt text it builds from `state` and `criteria`, were not read: vLLM 0.33.0 is not on
   this machine. RAG-Gate was trained on its own prompt format. A low `label_mass` through this endpoint is the likely first finding.

## Commands for the parent (nothing below has been run)

Disk first. Weights 53.8 GB, plus the tensor cache of the first start (116 GB in the 2026-10-14 run), plus about 3 GB for the venv. Free space on `/` is 224 GB and
on `/mnt/bonus` 293 GB. Put the caches on `/mnt/bonus` with `HF_HOME` and `TT_CACHE_PATH`, which the bundle's `run.sh` honours.

```bash
# 1. Install the bundle (downloads 53.8 GB of weights on first start; ask before running)
tt-model pull episod/rag-gate-27b-p300

# 2. Build a systemone environment inside a COPY of the bundle (the original stays as published)
BUNDLE=<the bundle's install directory>          # `tt-model list` prints it
cp -r "$BUNDLE" "$BUNDLE-systemone"
cd "$BUNDLE-systemone"
git clone https://github.com/tenstorrent/vllm-tt-plugin.git plugin-src && git -C plugin-src checkout 65c5421   # or a later main
source venv/bin/activate
( cd plugin-src && source docs/install-vllm-tt.sh )     # builds vLLM 0.33.0 (needs network and a compiler); installs the plugin editable
uv pip list | grep -i -E "^(vllm|vllm-tt-plugin|transformers|torch) "      # record the versions; do NOT import ttnn here

# 3. Lease two chips and serve on a free port (20200 is not on the do-not-touch list)
gozer run --chips 2 --who "claude:systemone-check" --reason "RAG-Gate-27B /v1/systemone first board run, issue 878" -- \
  env HF_HOME=/mnt/bonus/models/systemone-hf TT_CACHE_PATH=/mnt/bonus/models/systemone-ttcache \
  bash "$BUNDLE-systemone/run.sh" --port 20200
# (a separate shell) wait for readiness, which took 1,406 to 1,546 s on an empty tensor cache before:
until curl -sf http://127.0.0.1:20200/health >/dev/null; do sleep 20; done

# 4. The check (no device, no lease; it only sends HTTP to the port above)
tt-orchard systemone-check http://127.0.0.1:20200 --repeats 2 --json > systemone-check-ragate.json
tt-orchard systemone-check http://127.0.0.1:20200 --tokenizer <the model-dir that run.sh builds, or the Qwen3.8-27B snapshot>   # label tokenization (needs transformers)

# 5. A model outside the table, to record the 501 (any installed bundle with an architecture outside the table, once it can serve the endpoint)
tt-orchard systemone-check http://127.0.0.1:PORT --expect-501
```

If step 2 fails, the useful record is the failing line and the versions. If step 3 starts but `/v1/systemone` answers 404, the vLLM in the venv is older than 0.32.

## Pass criteria

Everything is in the output of `systemone-check`. The run passes when every row says `pass`:

- `contract` for each case: every question answered, probabilities in 0 to 1 summing to 1 within 1e-4, one per label, `label_mass` in (0, 1], `choice` is the largest probability.
- `label mass`: at least 0.5 for each question (adjustable with `--min-mass`; the PR's own example shows 0.908).
- `repeat`: two repeats of the first case differ by at most 1e-6 (the plugin author saw bit-identical answers).
- `state matters`: the billing and shipping tickets do not give the same label probabilities.
- `label tokens` (when `--tokenizer` is given): each choice label is one token with and without a leading space.

Not in the criteria, and stated as not checked by the command: agreement with a CPU reference (the command accepts `--reference FILE` of reference label logprobs, but no
generator for that file exists; it must use the same rendered prompt as the server, which needs vLLM 0.33.0's prompt builder), cold against prefix-cached prefill
(PR 360 saw 1.06 nat on a 382-token prompt), concurrency with completions, speed, and anything with images.

## The coder bundle (`moconnor/qwen3.8-27b-qb2-regen`)

Not eligible. It is a custom C++ server (`extra_code/qwen38_regen/src/serve.cpp`, `serve.h`, `sampling.cpp`), not vLLM, so there is no plugin and no host
sampler, and it has no `/v1/systemone` route. Its routes are `/v1/chat/completions`, `/v1/completions` and `/v1/models`. It can return the logprob of each
generated token and the top 20 logprobs (`sampling_top_logprobs = 20`). It cannot return the logprob of a chosen token id: the request parser refuses `logit_bias`,
`stop_token_ids`, `prompt_logprobs` and similar vLLM fields, and has no field for label ids. A label read through it works only when every label is inside the top 20
for that step. That is enough for a yes/no question with `logprobs` 20, and cannot give a `label_mass` over a fixed label set.

## Open questions this run would answer

1. Does the model code of the 2026-09-29 wheels start under plugin 65c5421 and vLLM 0.33.0?
2. Does vLLM read `Qwen3_5ForCausalLM` or `Qwen3_5ForConditionalGeneration` for this launch, and does the endpoint accept it (no 501)?
3. What is `label_mass` for the built-in gate case, given that the prompt differs from the gate's training format?
4. Does the answer stay the same cold against prefix-cached (not checked by the command; compare two runs of the same request by hand).
