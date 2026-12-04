# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""An older result file must never stand for a run that did not finish (review of PR 913, round 11).

`check_server.py`, `check_encoder.py` and `measure_memory.py` wrote `--out` only after a successful run, so an error anywhere (a missing file, a
server that did not start, a refused connection) left the previous result, often a pass, where a reader would take it for the new one. The rule in
`scripts/unlimited_svg/results.py`: move the old file aside first, write a result on every way out, exit non-zero on an error.
"""
import http.server
import json
import sys
import threading
import urllib.error
from pathlib import Path

import pytest

pytest.importorskip("torch", reason="torch is not installed (the check scripts import it)")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "unlimited_svg"))
import check_encoder as CE  # noqa: E402
import check_server as CS  # noqa: E402
import results as R  # noqa: E402

OLD_PASS = {"verdict": {"pass": True, "why": []}, "pass": True, "note": "an older run"}


def old_result(tmp_path, name="result.json"):
    out = tmp_path / name
    out.write_text(json.dumps(OLD_PASS) + "\n")
    return out


def assert_failed_and_old_kept(out, code):
    new = json.loads(out.read_text())
    assert code not in (0, None), "an error must not exit 0"
    assert new.get("pass") is not True and new["verdict"]["pass"] is False, new
    assert "crash" in new and new != OLD_PASS
    assert json.loads(Path(str(out) + ".previous").read_text()) == OLD_PASS, "the older result was not kept next to the new one"


# ---- the helper -----------------------------------------------------------------------------------------------------------------------

def test_move_aside_keeps_the_old_file_replaces_an_older_previous_and_skips_none(tmp_path):
    out = tmp_path / "r.json"
    out.write_text("first")
    R.move_aside(out, None)
    assert not out.exists() and (tmp_path / "r.json.previous").read_text() == "first"
    out.write_text("second")
    R.move_aside(str(out))
    assert (tmp_path / "r.json.previous").read_text() == "second"
    R.move_aside(out)                                           # nothing there: no error


def test_move_aside_moves_a_link_not_what_it_points_at(tmp_path):
    target = tmp_path / "t.json"
    target.write_text("t")
    link = tmp_path / "l.json"
    link.symlink_to(target)
    R.move_aside(link)
    assert not link.is_symlink() and (tmp_path / "l.json.previous").is_symlink() and target.read_text() == "t"


def test_a_file_that_cannot_be_moved_aside_stops_the_run_with_a_message(tmp_path):
    out = tmp_path / "r.json"
    out.write_text("old")
    blocker = tmp_path / "r.json.previous"
    blocker.mkdir()
    (blocker / "x").write_text("x")                              # a non-empty directory cannot be replaced by a file
    with pytest.raises(SystemExit, match="cannot move the existing"):
        R.move_aside(out)
    assert out.read_text() == "old"


def test_run_recorded_writes_the_result_of_a_normal_end(tmp_path, capsys):
    out = tmp_path / "r.json"
    res = {}

    def body():
        res.update(verdict={"pass": True, "why": []})
        return 0
    assert R.run_recorded(res, body, out) == 0
    assert json.loads(out.read_text())["verdict"]["pass"] is True and json.loads(capsys.readouterr().out)["verdict"]["pass"] is True


@pytest.mark.parametrize("exc,code,key", [(RuntimeError("boom"), 2, "crash"), (KeyboardInterrupt(), 130, "interrupted"), (SystemExit(3), 2, "crash"), (R.interrupts.Terminated(), 143, "interrupted")])
def test_run_recorded_writes_a_failing_result_on_every_way_out(tmp_path, exc, code, key):
    out = tmp_path / "r.json"

    def body():
        raise exc
    got = R.run_recorded({"partial": 1}, body, out)
    new = json.loads(out.read_text())
    assert got == code and new["verdict"]["pass"] is False and key in new and new["partial"] == 1
    if key == "crash":
        assert "boom" in new["crash"] or "SystemExit" in new["crash"]


def test_run_recorded_without_out_still_returns_the_failing_code(capsys):
    assert R.run_recorded({}, lambda: 1 / 0, None) == 2
    assert json.loads(capsys.readouterr().out)["verdict"]["pass"] is False


# ---- each script: an error leaves the old result aside and a failing one at --out ---------------------------------------------------------

def test_check_encoder_with_a_missing_file_writes_a_failing_result_and_keeps_the_old_one(tmp_path):
    out = old_result(tmp_path)
    emb = tmp_path / "embeds.pt"
    emb.write_text("an older embeddings file")
    code = CE.main(["--weights", str(tmp_path / "no.safetensors"), "--tokenizer", str(tmp_path / "no.json"), "--cap", str(tmp_path / "no.pt"),
                    "--image", str(tmp_path / "no.png"), "--out", str(out), "--save-embeds", str(emb)])
    assert_failed_and_old_kept(out, code)
    assert not emb.exists() and (tmp_path / "embeds.pt.previous").read_text() == "an older embeddings file", "an older embeddings file was left in place"


def test_check_server_with_a_missing_model_directory_writes_a_failing_result_and_keeps_the_old_one(tmp_path):
    out = old_result(tmp_path)
    code = CS.main(["--model-dir", str(tmp_path / "none"), "--cap", str(tmp_path / "no.pt"), "--image", str(tmp_path / "no.png"), "--out", str(out)])
    assert_failed_and_old_kept(out, code)


def test_measure_memory_with_a_missing_image_writes_a_failing_result_and_keeps_the_old_one(tmp_path):
    pytest.importorskip("PIL", reason="PIL is not installed (measure_memory imports the encoder)")
    import measure_memory as MM
    out = old_result(tmp_path)
    code = MM.main(["--image", str(tmp_path / "no.png"), "--pipeline", "float32", "--out", str(out)])
    assert_failed_and_old_kept(out, code)


# ---- check_server: an HTTP error is a result and is not raised ---------------------------------------------------------------------------

class _Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        code, body = self.server.answer
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def _serve(answer):
    srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    srv.answer = answer
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_post_json_returns_the_status_and_body_of_an_error_reply():
    srv = _serve((503, b'{"error": {"message": "busy"}}'))
    try:
        status, reply = CS.post_json(f"http://127.0.0.1:{srv.server_port}/x", b"{}", 10)
    finally:
        srv.shutdown()
    assert status == 503 and reply["error"]["message"] == "busy"
    res = CS.build_result(status, reply, list(range(20)))
    assert res["pass"] is False and res["why"]


def test_post_json_gives_an_empty_reply_for_a_body_that_is_not_json():
    srv = _serve((502, b"<html>bad gateway</html>"))
    try:
        status, reply = CS.post_json(f"http://127.0.0.1:{srv.server_port}/x", b"{}", 10)
    finally:
        srv.shutdown()
    assert status == 502 and reply == {}


def test_post_json_raises_on_a_refused_connection_so_the_run_records_a_crash():
    srv = _serve((200, b"{}"))
    port = srv.server_port
    srv.shutdown()
    srv.server_close()
    with pytest.raises(urllib.error.URLError):
        CS.post_json(f"http://127.0.0.1:{port}/x", b"{}", 5)
