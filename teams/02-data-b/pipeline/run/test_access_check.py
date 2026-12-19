"""access_check.py: a missing, wrong or unaccepted credential is ONE pack-level configuration failure before any file is leased; the token never appears (PT-003)."""
import io
import sys
import urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import access_check as ac  # noqa: E402
import run_fixtures as fx  # noqa: E402

TOKEN = "hf_SECRETVALUE123"
HUB = "https://huggingface.co/datasets/nvidia/x/resolve/abc/p.parquet"


def queue(tmp_path, url=HUB):
    q, _, _ = fx.sealed_pack("code-go", ("p.parquet",))
    import json
    rows = [json.loads(x) for x in q.decode().splitlines()]
    rows[0]["files"][0]["url"] = url
    p = tmp_path / "queue.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


class Resp:
    def __init__(self, code):
        self.status = code

    def getcode(self):
        return self.status

    def close(self):
        pass


def opener_for(code, seen=None):
    def op(req, timeout=0):
        if seen is not None:
            seen.append(dict(req.header_items()))
        if code >= 400:
            raise urllib.error.HTTPError(req.full_url, code, "x", {}, io.BytesIO(b""))
        return Resp(code)
    return op


def run(tmp_path, code, env, capsys, url=HUB, seen=None):
    rc = ac.main(["--pack", "code-go", "--queue", str(queue(tmp_path, url)), "--out", str(tmp_path / "r.json")], opener=opener_for(code, seen), env=env)
    return rc, capsys.readouterr().out


def test_a_readable_gated_file_is_ok_and_sends_the_token_to_the_hub_only(tmp_path, capsys):
    seen = []
    rc, out = run(tmp_path, 206, {"HF_TOKEN": TOKEN}, capsys, seen=seen)
    assert rc == 0 and "OK" in out and seen[0].get("Authorization") == f"Bearer {TOKEN}"
    seen2 = []
    run(tmp_path, 206, {"HF_TOKEN": TOKEN}, capsys, url="https://cdn.example.com/p.parquet", seen=seen2)
    assert "Authorization" not in seen2[0]


def test_a_missing_token_is_a_configuration_failure_before_any_request(tmp_path, capsys):
    seen = []
    rc, out = run(tmp_path, 206, {}, capsys, seen=seen)
    assert rc == 3 and "NO_CREDENTIAL" in out and seen == []


def test_401_403_404_are_classified_apart_and_5xx_is_not_a_configuration_failure(tmp_path, capsys):
    got = {}
    for code in (401, 403, 404, 503):
        rc, out = run(tmp_path, code, {"HF_TOKEN": TOKEN}, capsys)
        got[code] = (rc, out.split(":")[1].split("(")[0].strip())
    assert got == {401: (3, "CREDENTIAL"), 403: (3, "NO_ACCESS"), 404: (3, "NOT_FOUND"), 503: (4, "UNREACHABLE")}


def test_the_token_is_never_printed_or_written(tmp_path, capsys):
    for code in (206, 401, 403):
        rc, out = run(tmp_path, code, {"HF_TOKEN": TOKEN}, capsys)
        assert TOKEN not in out and TOKEN not in (tmp_path / "r.json").read_text()


def test_a_pack_whose_queue_names_no_file_is_ok(tmp_path, capsys):
    p = tmp_path / "q.jsonl"
    p.write_text('{"part": "p--x", "files": []}\n')
    assert ac.main(["--pack", "p", "--queue", str(p)], env={}) == 0
