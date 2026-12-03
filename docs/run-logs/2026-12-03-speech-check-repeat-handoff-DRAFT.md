# Handoff draft: `speech-check --repeat` against the two Voxtral bundles on chips (2026-12-03)

Status: draft for a chip run that has not happened. Nothing below was run on hardware by the author of the draft.

## Why this step

The Voxtral load run (`2026-11-25-voxtral-load-run.md`) left a loose end: 7 of 50 text-to-speech runs took about 7 s longer than their neighbours and the cause was not found. `speech-check` recorded no time for a speech request and sent each request once, so it could not show a stall or where in a run it fell. `--repeat N` sends the first clip (speech to text) or the first voice's whole-file request (text to speech) N more times in turn, and records each request's seconds and start offset, the median, the largest time and every stall (over twice the median and more than 2 s above it). `--max-seconds S` fails the series when any request is slower. A stall is recorded and does not fail the check.
The candidates that no model on this box can run today were left alone: Haru-4B (issue 899) has no code read and no weights, and the Mini's `/v1/chat/completions` audio route has no documented request shape here.

## Licences

Voxtral Mini 3B 2507 is Apache 2.0. Voxtral 4B TTS 2603 is CC BY-NC 4.0 (non-commercial use only). Both are served from the bundles their author published (`apande-TT/mistralai-voxtral-mini-3b-2507-tt`, `apande-TT/mistralai-voxtral-4b-tts-2603-tt`). Copy no weights and publish no audio. Saved WAV files stay on the machine and carry the CC BY-NC 4.0 terms.

## Bundles and chips

Both bundles are one-chip p150 packages and both are installed (`tt-model list` shows them with image ids `3f3dff15971a` and `d434b52da3e5`). `docker images` already shows the tags `tt-model/voxtral_mini_3b_2507:3f3dff15971a` and `tt-model/voxtral_4b_tts_2603:d434b52da3e5`, so no pull is needed. Use `--local-only` so nothing is pulled.

Each board here holds two chips, so a request for one chip gets a whole board. Two bundles at once need two boards and an explicit `--device-id` for each. A run of only the text-to-speech checks without `--asr-url` needs one board.

## Commands (run by the parent, with the hardware lease)

Ports below are 21000 and 21001; pick others if those are in use. Never 8000, 8100 to 8103, 20000 or 20100.

```bash
# 1. One lease per board, each under a durable owner pid (a shell that stays alive for the whole run; $$ is the pid of that shell).
#    Use --json and read lease_id. Each call can queue (exit 10 with a ticket) or refuse.
gozer acquire --chips 1 --who "claude:speech-check-repeat" --reason "Voxtral Mini under speech-check --repeat" --owner-pid $$ --json
gozer acquire --chips 1 --who "claude:speech-check-repeat" --reason "Voxtral TTS under speech-check --repeat" --owner-pid $$ --json
```

Start neither container until both acquisitions report a granted lease (exit 0 and a `lease_id`). If a call exits 10 it prints a ticket. Do other work, then repeat that same `acquire` with `--ticket <ticket>` added, sleeping a few seconds between calls and retrying at least every 10 minutes (an unretried ticket moves back, and one idle for an hour is dropped: exit 13, so take a new ticket). Do not use `gozer wait`. If you hold one lease while the other queues, say so in the run notes; the held board is idle until both are granted.

```bash
# 2. Read the device indices from each granted lease. `gozer env` prints two lines:
#      export TT_VISIBLE_DEVICES=<PCI addresses of the leased chips>   (what tt-smi and the driver filter on; not used by tt-model serve)
#      export TT_LAB_DEVICES=<chip indices of the leased chips>        (what tt-model serve --device-id takes)
#    On this box a request for 1 chip returns a whole 2-chip board, so each lease names two chip indices. Use the first index of each.
gozer env <mini-lease-id>
gozer env <tts-lease-id>

# 3. Serve each bundle on the first TT_LAB_DEVICES index of its own lease (the 2026-11-24 run used 0 and 2; do not assume that here).
tt-model serve --local-only --detach --port 21000 --device-id <first TT_LAB_DEVICES index, Mini lease> apande-TT/mistralai-voxtral-mini-3b-2507-tt
tt-model serve --local-only --detach --port 21001 --device-id <first TT_LAB_DEVICES index, TTS lease> apande-TT/mistralai-voxtral-4b-tts-2603-tt
# wait for GET /health on each port to answer 200 (Mini under 40 s with cached weights; TTS about 12 minutes on a first start, much less when its kernel cache exists)
```

If `tt-model serve` says the image is not loaded (it was not needed on 2026-12-03), use the retag steps from `2026-11-24-voxtral-chip-run.md`: pull the bundle, read the new image id from `docker events` (the `load` event), `docker tag <id> <the tag tt-model names in its error>`, pull again so tt-model records the image id, then serve with `--local-only`.

Checks (the clip and expected text are the first two from the Mini card, as in the 2026-11-24 run; the clip files are the card's public samples):

```bash
# 1. Mini: 40 requests of the 13 s clip. About 0.8 s each, so about 35 s.
tt-orchard speech-check http://127.0.0.1:21000 --task speech-to-text --language en \
  --clip mlk.flac --expect "<the card's text for mlk.flac>" --repeat 40 --max-seconds 5 --json > mini-repeat.json

# 2. TTS: 100 requests of one voice. About 1.8 s each, so about 3 minutes. This is the run that can show the 7 s stalls.
tt-orchard speech-check http://127.0.0.1:21001 --task text-to-speech --voice casual_male --stream \
  --repeat 100 --max-seconds 6 --json > tts-repeat.json

# 3. TTS, a text of about 300 characters (26 s of audio, over the 20.48 s segment limit), scored through the Mini
tt-orchard speech-check http://127.0.0.1:21001 --task text-to-speech --voice casual_male \
  --text "<a 3-sentence text of about 300 characters>" --asr-url http://127.0.0.1:21000 --repeat 10 --json > tts-long.json
```

Expected total: about 5 minutes of requests after both servers answer `/health`, 15 minutes if the TTS server starts cold.

## Pass criteria

- Every check in the three JSON files has status `pass` and the exit code is 0.
- Series 1: `ok` equals `requests` (40), word error 0.00 for each answer (the check fails on any answer over 0.10).
- Series 2: `ok` equals 100. `--max-seconds 6` sits between the median (about 1.8 s) and the earlier stalls (9 to 10 s), so a stall of the earlier size fails the series. If it does, that is a finding to record. It is not a harness failure.
- Series 3: the long text is judged by the same WAV rules and the word error through the Mini is at most 0.15.

## What to record

- For each series: `median_seconds`, `max_seconds_seen`, the `stalls` list (request number, seconds, offset from the start of the series) and the full `seconds` and `offsets` lists.
- Host load average at the start and end of each series, and whether another process used the board (`tt-model ps`, `docker ps`). The earlier stalls did not line up with host load, so record it again.
- If stalls appear, the offsets between them (a fixed period points to a background task such as the warm-up the container log mentions) and the container log lines around those times (`docker logs --since`).
- The three JSON files, kept with the run log. Firmware and tt-kmd versions.
- Shut down in this order. `gozer release` resets the chips and refuses while a device is still open, so the containers go first.
  1. `tt-model stop apande-TT/mistralai-voxtral-mini-3b-2507-tt` and `tt-model stop apande-TT/mistralai-voxtral-4b-tts-2603-tt`.
  2. Confirm with `tt-model ps` and `docker ps` that no container for either bundle remains. A stop command can return before the device is released, and gozer's own view can show the chip as claimed for a while, so docker is the evidence.
  3. Then `gozer release <mini-lease-id>` and `gozer release <tts-lease-id>`. Each release takes about 42 s because it resets the board.

## What this run cannot show

It times requests one at a time, so it says nothing about concurrency. It cannot say why a request is slow; the TTS container log has no per-stage lines. It repeats one clip and one voice. The Mini's other seven languages and its `/v1/chat/completions` audio route stay unchecked.
