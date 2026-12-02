# Prompt prefix and the prefix cache (issue 888)

One box, one run of each probe, a Qwen3.8-27B bundle served by the `qwen-tt` engine on four chips (`moconnor/qwen3.8-27b-qb2-regen`). These are probes. They state what the server reported and make no benchmark.

## What was run

1. The existing repeated-prefix probe (`orchard.served_probes.probe_prefix_reuse`) at two sizes.
2. A replay of one recorded stage 2 (a prepare step of 30 requests and a finish step of 4) with `orchard.cache_replay`, which rebuilds each request from the run log, sends it with one output token at temperature 0, and reads `usage.prompt_tokens_details.cached_tokens`.
3. An A/B of the first request of each step, with three layouts of the same recorded first prompts. Each arm carries its own random tag at the start of the system message, so no arm can reuse another's cache.

## 1. Repeated prefix

| Prompt tokens | First request | Same prompt again | Different prompt, same size | Cached tokens on the repeat |
|---|---|---|---|---|
| 1,361 | 0.256 s | 0.040 s | 0.257 s | 1,356 |
| 16,883 | 2.059 s | 0.048 s | 2.060 s | 16,878 |

The server's own count decided the verdict (`pass`).

## 2. A recorded stage, as the loop sent it before this change

| Step | Requests | Prompt tokens | Share cached |
|---|---|---|---|
| prepare | 30 | 1,883,857 | 95.2 percent |
| finish | 4 | 38,392 | 71.3 percent |

Inside a step, each request reused almost all of the previous request's prompt (for example turn 2: 6,604 of 16,812 prompt tokens, turn 3: 16,807 of 21,317). The first request of each step reused nothing: 0 of 6,609 tokens for prepare, and 0 of 6,856 for finish, after the prepare step had run.

## 3. The first request of a step, by layout

The recorded first prompts of a prepare and a finish step were re-laid out by text moves, then sent in the order prepare, finish, finish with one more ledger line, finish with two more. Prompt sizes are 6,643 to 6,924 tokens. The table gives tokens served from the cache.

| Layout | prepare | finish | finish again | finish again |
|---|---|---|---|---|
| As recorded (phase on line 2 of the system message) | 0 | 0 | 3,415 | 3,415 |
| Phase at the end of the system message, ledger after the earlier results | 0 | 0 | 3,416 | 3,416 |
| Phase at the head of the user message, ledger after the earlier results | 0 | 3,412 | 3,412 | 3,412 |

Time to the first token of the finish request: 0.82 s with the phase in the system message, 0.45 s with it in the user message.

## What this shows and does not show

- Every hit in section 3 is 3,412 to 3,416 tokens, the length of the system message. The engine's source (`paged_prefix_cache.h`, `qwen27b_dev.cpp`: `find_sys_prefix_end`, `build_prefill_save_points`) explains it. A request saves a snapshot of the model state at the end of its system message (pinned: evicted last), at any `cache_control` marker in the request (pinned), at every 8,192 tokens, and at its own end, where it replaces the snapshot that the same user slot saved last. A later request reuses a snapshot only where it begins with the same tokens as the snapshot. Nothing is saved at other places, so reordering text inside the user message cannot help unless a marker follows the stable block.
- With that rule, a system message that differs by one word between phases is reused by none of them. Moving the phase to the user message gives the finish step about half of its first prompt from the cache. That saves about 0.4 s per step here, which is small next to a step that runs for minutes. Nearly all of the saving a coder step can get is already inside the step (section 2).
- Moving the ledger excerpt after the earlier results changed nothing on this engine, for the reason above. It is kept because a cache that works on token blocks (the vLLM container servers) would reuse the longer stable block. I did not measure such a server.
- A `cache_control` marker on the stable part of a user message does work here. Three questions over one 4,086-token document, with an unrelated prompt between the second and the third, reused 4,075 tokens each time from the second question on. The same requests without the marker reused none. The loop does not send markers today (issue 893).
- The re-laid prompts are text moves of recorded prompts. They do not come from `build_messages`, which `tests/test_context_prefix.py` checks directly.
- `cache_replay` sends the tool definitions of the checkout, which may differ from the recorded run's, and asks for one output token, so the cache holds each earlier prompt but not the recorded reply. A live loop caches its own replies, so a live share can be a little higher.
- One box, one run each, temperature 0. The cache rule above was read from the shipped source and checked with the requests described. I did not build the engine.

## Found on the way

`orchard.rolefit` replays each log row's `sent` as if it were the whole prompt. After the first row of a conversation a row holds only the messages added since the row before, so rolefit's format check sends turn 3 of a step as one tool message with no context. Issue filed separately.
