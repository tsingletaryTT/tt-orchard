# A hot-expert set chosen for each layer, and one shared by all layers (issue 739)

Computed from the committed measurement `2026-11-25-expert-skew-qwen3-coder-next.json` (Qwen3-Coder-Next, 48 MoE layers, 512 experts, top 10; two texts of 16,384 tokens: the
project documents and the project's Python code). No chip and no model run: only the pick counts in that file. `python3 scripts/hot_experts.py FILE --text NAME --fraction F [--shared]`
prints every figure below, and `tests/test_expert_tiering.py` recomputes the 25 percent rows from the file.

## Question

`tt-orchard tier-plan` prices a layout with the busiest experts on the chips and the rest in host memory. It takes the share of picks that stay on the chips from skew points,
which are means over layers. Those points describe a hot set that each layer chooses for itself. The plan's text counts the cost in whole expert indices ("one expert index in
every layer"), which also fits one set of indices shared by all layers. The two cost the same memory. Do they keep the same share of the picks?

## Result

Share of all picks that fall on experts kept on the chips. "Own" is a set for each layer, chosen on the counts of one text. "Shared" is one set of expert ids for all 48 layers, chosen
on the counts summed over the layers. Each row says which text the set was chosen on and which text the picks are counted on.

| Experts kept | Chosen on, counted on | Own set per layer | One set for all layers |
|---|---|---|---|
| 10 percent (51 of 512) | docs, docs | 53.8 percent | 19.3 percent |
| 10 percent | docs, code | 40.7 percent | 16.5 percent |
| 10 percent | code, code | 49.2 percent | 18.3 percent |
| 10 percent | code, docs | 44.2 percent | 17.5 percent |
| 25 percent (128 of 512) | docs, docs | 80.9 percent | 40.3 percent |
| 25 percent | docs, code | 64.0 percent | 36.4 percent |
| 25 percent | code, code | 74.7 percent | 38.7 percent |
| 25 percent | code, docs | 71.5 percent | 37.2 percent |
| 50 percent (256 of 512) | docs, docs | 96.3 percent | 66.6 percent |
| 50 percent | docs, code | 86.4 percent | 62.0 percent |
| 50 percent | code, code | 92.9 percent | 64.7 percent |
| 50 percent | code, docs | 92.4 percent | 64.2 percent |

- A per-layer set reproduces the shares the issue comments quote (81 percent at a quarter of the experts on the text it was chosen on; 64 percent on the other text for a set chosen on the docs; 75 percent for a set chosen on the code).
- One set shared by all layers keeps about half as many picks at a quarter of the experts (40 percent against 81 percent). At a tenth of the experts it keeps 19 percent, close to the 10 percent a random choice would give: the experts that are busy in one layer are not the busy ones in another.
- Carrying a set to the other text costs 3 to 17 points at a quarter of the experts with a per-layer set (3.2 for the set chosen on the code, 16.9 for the set chosen on the docs), and 2 to 4 points with a shared one.

## What follows for the plan

- The plan's hit share (the skew points) holds for a per-layer set. `tier-plan` now says so on every host-experts row (`hit_share_scope`) and in the text it prints.
- A port that wants that share needs a table of resident expert ids for each layer, and the host path decides per layer which picks it computes. `orchard.expert_placement.HotSet` is that record (`orchard-hot-experts/1`); `tiered_moe` is a CPU model of the split computation and a test requires it to give the numbers of the all-resident layer.
- A set shared by all layers is the simpler thing to write and keeps about half the picks, so about three times as many host picks per token at a quarter of the experts (60 percent against 19 percent of picks on the host).

## Limits

One model and two texts. The figures for a set chosen on a text and counted on the same text are in-sample. Both texts are files of this repository, so the carry-over rows say little about other kinds of text. The counts come from prefill over independent 2,048-token chunks, with no decode-time routing, as the measurement's own notes say. Nothing here measures speed, quality, or a host path on a chip: the plan counts picks, and the CPU model counts nothing but correctness.
