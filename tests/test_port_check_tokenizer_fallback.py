# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The stage 2 free-run text finds the tokenizer file where the checkpoint keeps it (run 4 of Qwen4-35B-A3B, 2026-12-04).

That checkpoint ships `tiktoken.model` and keeps its `tokenizer.json` in `tokenizer-compat/`. The stage 2 hardware test loaded the port, ran prefill and
decode, and then crashed on `Tokenizer.from_file(<snapshot>/tokenizer.json)` while writing its result, after 19 minutes on the chips. The decode now looks
beside the snapshot first and in `tokenizer-compat/` second, and a missing file is a setup failure that names the places it looked."""
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, decoders

from test_gate_lists_host_weights import PC


def make_tokenizer(path):
    tok = Tokenizer(models.WordLevel({"hello": 0, "world": 1, "[UNK]": 2}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(path))


def test_tokenizer_json_beside_the_snapshot_is_used(tmp_path):
    make_tokenizer(tmp_path / "tokenizer.json")
    assert PC.free_run_text(str(tmp_path), [0, 1]) == "hello world"


def test_tokenizer_compat_directory_is_used_when_the_snapshot_has_no_tokenizer_json(tmp_path):
    (tmp_path / "tokenizer-compat").mkdir()
    make_tokenizer(tmp_path / "tokenizer-compat" / "tokenizer.json")
    assert PC.free_run_text(str(tmp_path), [1, 0]) == "world hello"


def test_the_snapshot_file_wins_over_the_compat_file(tmp_path):
    make_tokenizer(tmp_path / "tokenizer.json")
    (tmp_path / "tokenizer-compat").mkdir()
    tok = Tokenizer(models.WordLevel({"hello": 1, "world": 0, "[UNK]": 2}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(tmp_path / "tokenizer-compat" / "tokenizer.json"))
    assert PC.free_run_text(str(tmp_path), [0]) == "hello"


def test_no_tokenizer_file_is_a_setup_failure_that_names_both_places(tmp_path):
    with pytest.raises(PC.PortFailed) as e:
        PC.free_run_text(str(tmp_path), [0])
    assert e.value.kind == "setup"
    assert "tokenizer.json" in str(e.value) and "tokenizer-compat" in str(e.value)
