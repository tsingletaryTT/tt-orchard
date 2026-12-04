# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""`speech-check --repeat N --max-seconds S` (orchard/speech_check.py): a series of the same request, with each time recorded.

Added after the Voxtral load run (docs/run-logs/2026-11-25-voxtral-load-run.md), where 7 of 50 text-to-speech runs took about 7 s longer for a
cause nobody found. The series makes a stall visible with its position in the run. A stall is recorded and does not fail the check; a request
that fails, a wrong answer or a request over --max-seconds fails it. Every server is a fake on an ephemeral port; no test needs a chip.
"""
import io
import json

import pytest

from orchard import speech_check as sc
from test_speech_check import Fake, TEXT, clip, run, statuses  # noqa: F401  (clip is a fixture)


def series(res, name):
    return next(r for r in res if r.name == name)


# ---- speech to text ---------------------------------------------------------------------------------------------------


def test_a_speech_to_text_series_sends_the_first_clip_n_times_and_records_each_time(clip):
    with Fake() as f:
        res = sc.check_speech_to_text(f.url, [(clip, "I have a dream")], repeat=4)
        sent = len([p for p in f.posts() if b'name="file"' in p[2]])
    r = series(res, "repeat transcribe mlk.wav")
    assert r.status == "pass" and sent == 1 + 4
    d = r.data
    assert d["requests"] == 4 and d["ok"] == 4 and len(d["seconds"]) == 4 and len(d["offsets"]) == 4
    assert d["offsets"] == sorted(d["offsets"]) and d["max_seconds_seen"] == max(d["seconds"])


def test_a_wrong_answer_inside_the_series_fails_the_series_and_names_the_request(clip):
    with Fake(text="I have a dream") as f:
        orig = f.cfg
        calls = {"n": 0}

        class Flip(dict):
            def __getitem__(self, k):
                if k == "text":
                    calls["n"] += 1
                    return "I have a dream" if calls["n"] != 3 else "something else entirely"
                return super().__getitem__(k)
        f.cfg = Flip(orig)
        res = sc.check_speech_to_text(f.url, [(clip, "I have a dream")], repeat=4)
    r = series(res, "repeat transcribe mlk.wav")
    assert r.status == "fail" and r.data["ok"] == 3 and "request 2" in r.detail


def test_a_series_request_the_server_refuses_fails_the_series(clip):
    with Fake() as f:
        # the single ordinary request passes first, then the server starts answering 500
        res_ok = sc.check_speech_to_text(f.url, [(clip, "I have a dream")], repeat=2)
        f.cfg["post_status"] = 500
        res_bad = sc.check_speech_to_text(f.url, [(clip, "I have a dream")], repeat=2)
    assert series(res_ok, "repeat transcribe mlk.wav").status == "pass"
    r = series(res_bad, "repeat transcribe mlk.wav")
    assert r.status == "fail" and r.data["ok"] == 0


# ---- text to speech ------------------------------------------------------------------------------------------------------


def test_a_text_to_speech_series_uses_the_first_voice_and_judges_every_wav():
    with Fake() as f:
        res = sc.check_text_to_speech(f.url, TEXT, voices=["fr_male", "casual_male"], repeat=3)
        bodies = [json.loads(p[2]) for p in f.posts()]
    r = series(res, "repeat speech fr_male")
    assert r.status == "pass" and r.data["ok"] == 3
    assert sum(1 for b in bodies if b.get("voice") == "fr_male") >= 1 + 3     # the ordinary request plus the series
    assert all(b.get("voice") != "casual_male" or "stream" not in b for b in bodies)


def test_a_series_wav_that_breaks_a_wav_rule_fails_the_series():
    with Fake() as f:
        res = sc.check_text_to_speech(f.url, TEXT, repeat=2, sample_rate=24000)
        f.cfg["wav"] = b"not a wav"
        bad = sc.check_text_to_speech(f.url, TEXT, repeat=2)
    assert series(res, "repeat speech").status == "pass"
    r = series(bad, "repeat speech")
    assert r.status == "fail" and r.data["ok"] == 0


def test_the_ordinary_speech_check_records_its_seconds_too():
    with Fake() as f:
        res = sc.check_text_to_speech(f.url, TEXT)
    assert series(res, "speech").data["request_seconds"] >= 0.0


# ---- the timing record ---------------------------------------------------------------------------------------------------


def test_a_slow_request_is_recorded_as_a_stall_and_does_not_fail_the_series(monkeypatch):
    monkeypatch.setattr(sc, "STALL_MARGIN_SECONDS", 0.2)
    with Fake(delays=[0.0, 0.0, 0.0, 0.5, 0.0, 0.0]) as f:
        res = sc.check_text_to_speech(f.url, TEXT, repeat=5)
    r = series(res, "repeat speech")
    assert r.status == "pass"
    assert [s["request"] for s in r.data["stalls"]] == [3]       # delay 1 is the ordinary request; the 0.5 s is the third series request, counted from 1
    assert r.data["stalls"][0]["seconds"] >= 0.5 and "stall" in r.detail


def test_a_steady_series_records_no_stall():
    with Fake() as f:
        r = series(sc.check_text_to_speech(f.url, TEXT, repeat=5), "repeat speech")
    assert r.data["stalls"] == [] and "stall" not in r.detail


def test_max_seconds_fails_the_series_when_any_request_is_slower():
    with Fake(delays=[0.0, 0.3, 0.0]) as f:
        r = series(sc.check_text_to_speech(f.url, TEXT, repeat=2, max_seconds=0.2), "repeat speech")
    assert r.status == "fail" and r.data["max_seconds"] == 0.2 and "0.2" in r.detail


def test_max_seconds_passes_a_fast_series():
    with Fake() as f:
        r = series(sc.check_text_to_speech(f.url, TEXT, repeat=2, max_seconds=30), "repeat speech")
    assert r.status == "pass"


def test_the_median_is_the_middle_value_and_the_mean_of_the_two_middle_values_for_an_even_count():
    assert sc._median([3.0, 1.0, 2.0]) == 2.0
    assert sc._median([4.0, 1.0, 2.0, 3.0]) == 2.5


@pytest.mark.parametrize("seconds,expect", [([1.0, 1.0, 1.0, 9.0], [4]), ([1.0, 1.0, 1.0, 2.5], []), ([1.0, 1.0, 1.0, 3.05], [4]), ([5.0], [])])
def test_a_stall_is_over_twice_the_median_and_over_the_margin(seconds, expect):
    assert sc._stalls(seconds) == expect


# ---- options refused before anything is sent -------------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [0, 1, -3, 201, 2.5, True, "3"])
def test_repeat_must_be_a_whole_number_from_2_to_200(bad, clip):
    with Fake() as f:
        with pytest.raises(sc.SpeechCheckError, match="--repeat"):
            sc.check_text_to_speech(f.url, TEXT, repeat=bad)
        with pytest.raises(sc.SpeechCheckError, match="--repeat"):
            sc.check_speech_to_text(f.url, [(clip, "x y")], repeat=bad)
        assert f.seen == []


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), True, "5"])
def test_max_seconds_must_be_a_positive_finite_number(bad):
    with Fake() as f:
        with pytest.raises(sc.SpeechCheckError, match="--max-seconds"):
            sc.check_text_to_speech(f.url, TEXT, repeat=2, max_seconds=bad)
        assert f.seen == []


def test_max_seconds_without_repeat_is_refused():
    with Fake() as f:
        with pytest.raises(sc.SpeechCheckError, match="--repeat"):
            sc.check_text_to_speech(f.url, TEXT, max_seconds=5)
        assert f.seen == []


def test_without_repeat_no_series_is_sent_and_no_series_result_appears(clip):
    with Fake() as f:
        res = sc.check_text_to_speech(f.url, TEXT)
        n = len(f.posts())
    assert not any(r.name.startswith("repeat") for r in res) and n == 3     # speech, bad voice, missing input


# ---- the command --------------------------------------------------------------------------------------------------------


def test_the_command_passes_repeat_and_max_seconds_through_and_says_what_a_series_does_not_show(clip):
    with Fake() as f:
        code, out = run(["--task", "text-to-speech", f.url, "--repeat", "3", "--max-seconds", "30"])
    assert code == 0 and "repeat speech" in out
    assert "cause of a slow request" in out        # the not-checked list


def test_json_output_holds_the_series_record_and_the_rule(clip):
    with Fake() as f:
        code, out = run(["--task", "speech-to-text", f.url, "--clip", str(clip), "--expect", "I have a dream", "--repeat", "2", "--json"])
    doc = json.loads(out)
    row = next(c for c in doc["checks"] if c["name"].startswith("repeat"))
    assert code == 0 and row["data"]["requests"] == 2
    assert doc["rule"]["stall"] == {"over_median_times": sc.STALL_FACTOR, "over_median_seconds": sc.STALL_MARGIN_SECONDS}


def test_the_command_refuses_a_series_option_in_a_form_that_cannot_use_it(capsys):
    code, _ = run(["--task", "text-to-speech", "http://127.0.0.1:20000", "--max-seconds", "5"])
    assert code == 2 and "--repeat" in capsys.readouterr().err


# ---- cases added after the first mutation pass left six variants green ---------------------------------------------------------


def test_a_request_over_the_margin_but_under_twice_the_median_is_not_a_stall():
    assert sc._stalls([10.0, 10.0, 10.0, 12.5]) == []


def test_a_series_answer_with_a_bad_status_fails_and_says_the_status():
    with Fake() as f:
        ok = sc.check_text_to_speech(f.url, TEXT, repeat=2)
        f.cfg["post_status"] = 503
        bad = sc.check_text_to_speech(f.url, TEXT, repeat=2)
    assert series(ok, "repeat speech").status == "pass"
    assert "answered 503" in series(bad, "repeat speech").detail


def test_the_series_uses_the_first_clip_when_there_are_several(clip, tmp_path):
    second = tmp_path / "second.wav"
    second.write_bytes(clip.read_bytes())
    with Fake(text="I have a dream") as f:
        res = sc.check_speech_to_text(f.url, [(clip, "I have a dream"), (second, "words the server never says")], repeat=2)
    assert series(res, "repeat transcribe mlk.wav").status == "pass"
    assert not any(r.name == "repeat transcribe second.wav" for r in res)


def test_offsets_are_the_seconds_from_the_start_of_the_series_to_each_request():
    with Fake(delays=[0.0, 0.15, 0.15, 0.0]) as f:
        d = series(sc.check_text_to_speech(f.url, TEXT, repeat=3), "repeat speech").data
    assert d["offsets"][0] < 0.1 and d["offsets"][1] >= 0.15 and d["offsets"][2] >= 0.3


def test_the_speech_to_text_command_passes_max_seconds_through(clip):
    with Fake(delays=[0.0, 0.3, 0.3]) as f:
        code, out = run(["--task", "speech-to-text", f.url, "--clip", str(clip), "--expect", "I have a dream", "--repeat", "2", "--max-seconds", "0.1"])
    assert code == 1 and "over --max-seconds" in out


# ---- the words of each repeated WAV (Copilot review of PR 907) -----------------------------------------------------------------


class _Words(dict):
    """A fake's config whose `text` is right for the first `good` reads and wrong after that."""

    def __init__(self, cfg, good):
        super().__init__(cfg)
        self.good, self.reads = good, 0

    def __getitem__(self, k):
        if k == "text":
            self.reads += 1
            return TEXT if self.reads <= self.good else "completely different words here"
        return super().__getitem__(k)


def test_a_repeated_wav_whose_words_are_wrong_fails_the_series_when_an_asr_server_is_given():
    with Fake() as tts_server, Fake(text=TEXT) as asr:
        asr.cfg = _Words(asr.cfg, good=2)          # the ordinary request and the first series request are heard correctly
        res = sc.check_text_to_speech(tts_server.url, TEXT, asr_url=asr.url, repeat=3, max_wer=0.15)
    assert series(res, "transcribe speech").status == "pass"
    r = series(res, "repeat speech")
    assert r.status == "fail" and r.data["ok"] == 1 and "request 2" in r.detail and "word error rate" in r.detail


def test_the_series_asr_time_is_not_counted_in_the_request_time():
    with Fake() as tts_server, Fake(text=TEXT, delays=[0.0, 0.0, 0.4, 0.4]) as asr:
        r = series(sc.check_text_to_speech(tts_server.url, TEXT, asr_url=asr.url, repeat=2), "repeat speech")
    assert r.status == "pass" and r.data["max_seconds_seen"] < 0.3


def test_without_an_asr_server_a_series_does_not_call_one():
    with Fake() as tts_server:
        assert series(sc.check_text_to_speech(tts_server.url, TEXT, repeat=2), "repeat speech").status == "pass"


def test_a_repeated_wav_that_breaks_a_wav_rule_still_fails_when_the_asr_server_hears_the_words():
    with Fake(wav=b"not a wav") as tts_server, Fake(text=TEXT) as asr:
        r = series(sc.check_text_to_speech(tts_server.url, TEXT, asr_url=asr.url, repeat=2), "repeat speech")
    assert r.status == "fail" and r.data["ok"] == 0 and "WAV" in r.detail


# ---- the count of correct answers comes from the answers, not from the diagnostic text (Copilot review of PR 907, second round) ----


def test_wrong_answers_whose_text_holds_the_max_seconds_phrase_are_still_counted_as_wrong():
    # The heard words end up inside the failure sentence, so they can hold any phrase a text search looks for.
    with Fake() as tts_server, Fake(text="over --max-seconds") as asr:
        r = series(sc.check_text_to_speech(tts_server.url, TEXT, asr_url=asr.url, repeat=2, max_wer=0.15), "repeat speech")
    assert r.status == "fail" and r.data["ok"] == 0 and "0 answered correctly" in r.detail


def test_a_slow_but_correct_answer_counts_as_correct_and_a_wrong_one_does_not():
    with Fake(delays=[0.0, 0.3, 0.0]) as f:
        r = series(sc.check_text_to_speech(f.url, TEXT, repeat=2, max_seconds=0.1), "repeat speech")
    assert r.status == "fail" and r.data["ok"] == 2 and "2 answered correctly" in r.detail
