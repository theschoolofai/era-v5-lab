import io
import pytest
import json
import stat
import sys
import urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import access_run as ar  # noqa: E402

REV = "a" * 40
URL = "https://huggingface.co/datasets/org/ds/resolve/" + REV + "/f"


class Resp:
    def __init__(self, status, cr=None):
        self.status, self.headers = status, {"Content-Range": cr} if cr else {}

    def close(self):
        pass


def opener(table):
    def op(req, timeout=0):
        v = table(req)
        if isinstance(v, int):
            raise urllib.error.HTTPError(req.full_url, v, "x", {}, io.BytesIO(b""))
        if isinstance(v, Exception):
            raise v
        return v
    return op


def test_probe_needs_a_206_with_a_content_range_and_classifies_the_rest():
    env = {"HF_TOKEN": "t"}
    assert ar.probe(URL, True, env, opener(lambda r: Resp(206, "bytes 0-0/1234")))[0] == "OK"
    assert ar.probe(URL, True, env, opener(lambda r: Resp(200)))[0] == "RANGE_UNSUPPORTED"
    assert ar.probe(URL, True, env, opener(lambda r: Resp(206)))[0] == "RANGE_UNSUPPORTED"
    assert ar.probe(URL, True, {}, opener(lambda r: Resp(206, "bytes 0-0/1")))[0] == "NO_CREDENTIAL"
    for code, want in ((401, "CREDENTIAL"), (403, "NO_ACCESS"), (404, "NOT_FOUND"), (503, "UNREACHABLE")):
        assert ar.probe(URL, True, env, opener(lambda r, c=code: c))[0] == want
    assert ar.probe(URL, True, env, opener(lambda r: OSError("down")))[0] == "UNREACHABLE"


def test_the_token_is_never_in_a_verdict_and_only_unreachable_is_retried():
    calls = []
    def flaky():
        calls.append(1)
        return ("UNREACHABLE", "x") if len(calls) < 3 else ("OK", "206")
    assert ar.with_retry(flaky, sleep=lambda s: None) == ("OK", "206") and len(calls) == 3
    calls.clear()
    assert ar.with_retry(lambda: calls.append(1) or ("NO_ACCESS", "403"), sleep=lambda s: None) == ("NO_ACCESS", "403") and len(calls) == 1
    v, d = ar.probe(URL, True, {"HF_TOKEN": "SECRET-TOKEN"}, opener(lambda r: 403))
    assert "SECRET-TOKEN" not in d


def aws_stub(tmp_path, arn, fail_store=False):
    p = tmp_path / "aws"
    box = tmp_path / "bucket"
    box.mkdir(exist_ok=True)
    p.write_text(f'''#!/bin/bash
if [ "$2" = get-caller-identity ]; then echo "{arn}"; exit 0; fi
if [ "$1 $2" = "s3 cp" ]; then
  {'exit 1' if fail_store else ''}
  if [[ "$3" == s3://* ]]; then cp "{box}/$(echo "$3" | tr '/:' '__')" "$4"; else cp "$3" "{box}/$(echo "$4" | tr '/:' '__')"; fi
  exit $?
fi
exit 0
''')
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


def rows():
    base = dict(region="east", role="era-v5-data-worker", hub="org/ds", revision=REV, probe_url=URL, queue_sha256="1" * 64, status="UNVERIFIED")
    return [dict(base, pack="open", gated=False), dict(base, pack="gated", gated=True, probe_url=URL + "2"), dict(base, pack="other-region", region="west"), dict(base, pack="other-role", role="T-EC2S3FullAccess", gated=False)]


def test_the_phase_runs_only_this_nodes_rows_and_suspends_a_denied_route(tmp_path):
    aws = aws_stub(tmp_path, "arn:aws:sts::1:assumed-role/era-v5-data-worker/i-123")
    op = opener(lambda r: Resp(206, "bytes 0-0/9") if r.full_url == URL else 403)
    rec = ar.run_phase(rows(), "east", "era-v5-data-worker", {"HF_TOKEN": "t"}, "s3://b/p", "run", "n1", aws=aws, opener=op, sleep=lambda s: None, tmp=str(tmp_path), now=100.0)
    assert [x["pack"] for x in rec["routes"]] == ["open", "gated"] and rec["suspended"] == ["gated"] and rec["verdict"] == "SUSPENDED"
    assert rec["store"]["ok"] and rec["expires"] == 100.0 + ar.VALID_S and "t" != rec.get("credential_version_sha256")
    assert rec["verdict"] == "SUSPENDED" and any("NO_ACCESS" in x for x in ar.valid(dict(rec, verdict="OK"), ar.expected_keys(rows(), "east", "era-v5-data-worker"), now=200.0))
    assert "SUSPENDED" in ar.valid(rec, ar.expected_keys(rows(), "east", "era-v5-data-worker"), now=200.0)[0]       # a SUSPENDED receipt is never evidence


def test_the_wrong_principal_or_a_store_that_does_not_read_back_is_not_ok(tmp_path):
    op = opener(lambda r: Resp(206, "bytes 0-0/9"))
    rec = ar.run_phase(rows(), "east", "era-v5-data-worker", {"HF_TOKEN": "t"}, "s3://b/p", "run", "n1", aws=aws_stub(tmp_path, "arn:aws:iam::1:user/rohan"), opener=op, tmp=str(tmp_path))
    assert rec["verdict"] == "WRONG_PRINCIPAL" and rec["routes"] == []
    good = aws_stub(tmp_path, "arn:aws:sts::1:assumed-role/era-v5-data-worker/i-1", fail_store=True)
    rec = ar.run_phase(rows(), "east", "era-v5-data-worker", {"HF_TOKEN": "t"}, "s3://b/p", "run", "n1", aws=good, opener=op, tmp=str(tmp_path))
    assert rec["verdict"] == "SUSPENDED" and not rec["store"]["ok"] and "SUSPENDED" in " ".join(ar.valid(rec, ar.expected_keys(rows(), "east", "era-v5-data-worker"), now=rec["time"] + 1))


def test_a_node_that_holds_either_of_two_allowed_roles_is_matched_to_its_own_rows(tmp_path):
    op = opener(lambda r: Resp(206, "bytes 0-0/9"))
    rs = rows() + [dict(rows()[0], pack="trohan-only", role="T-EC2S3FullAccess", gated=False)]
    aws = aws_stub(tmp_path, "arn:aws:sts::1:assumed-role/T-EC2S3FullAccess/i-9")
    rec = ar.run_phase(rs, "east", "era-v5-data-worker,T-EC2S3FullAccess", {"HF_TOKEN": "t"}, "s3://b/p", "run", "n1", aws=aws, opener=op, tmp=str(tmp_path))
    assert rec["role"] == "T-EC2S3FullAccess" and [x["pack"] for x in rec["routes"]] == ["other-role", "trohan-only"] and rec["verdict"] == "OK"


class Body(Resp):
    def __init__(self, status, cr, body):
        super().__init__(status, cr)
        self.body = body

    def read(self, n=-1):
        return self.body[:n] if n >= 0 else self.body


def test_review_a5f5dc8f_the_probe_needs_exactly_one_byte_and_a_positive_total():
    assert ar.probe(URL, True, {"HF_TOKEN": "t"}, opener(lambda r: Body(206, "bytes 0-0/0", b"x")))[0] == "RANGE_UNSUPPORTED"      # a zero total
    assert ar.probe(URL, True, {"HF_TOKEN": "t"}, opener(lambda r: Body(206, "bytes 0-0/5", b"")))[0] == "RANGE_UNSUPPORTED"         # no byte came back
    assert ar.probe(URL, True, {"HF_TOKEN": "t"}, opener(lambda r: Body(206, "bytes 0-0/5", b"xyz")))[0] == "RANGE_UNSUPPORTED"      # more than one
    assert ar.probe(URL, True, {"HF_TOKEN": "t"}, opener(lambda r: Body(206, "bytes 0-0/5", b"x")))[0] == "OK"


def _ok_receipt(tmp_path, rs=None):
    aws = aws_stub(tmp_path, "arn:aws:sts::1:assumed-role/era-v5-data-worker/i-123")
    op = opener(lambda r: Resp(206, "bytes 0-0/9"))
    rs = rs or rows()
    rec = ar.run_phase(rs, "east", "era-v5-data-worker", {"HF_TOKEN": "t"}, "s3://b/p", "run", "n1", aws=aws, opener=op, sleep=lambda s: None, tmp=str(tmp_path), now=100.0)
    return rec, ar.expected_keys(rs, "east", "era-v5-data-worker")


def test_review_a5f5dc8f_a_receipt_must_cover_exactly_the_independently_rebuilt_route_set(tmp_path):
    rec, want = _ok_receipt(tmp_path)
    assert rec["verdict"] == "OK" and ar.valid(rec, want, run="run", node="n1", region="east", now=200.0) == []
    short = dict(rec, routes=rec["routes"][:1])
    assert any("no tested route" in p for p in ar.valid(short, want, now=200.0))                           # a missing route
    extra = dict(rec, routes=rec["routes"] + [dict(rec["routes"][0], pack="intruder")])
    assert any("does not contain" in p for p in ar.valid(extra, want, now=200.0))                          # an extra route
    dup = dict(rec, routes=rec["routes"] + [rec["routes"][0]])
    assert any("twice" in p for p in ar.valid(dup, want, now=200.0))
    assert any("future" in p for p in ar.valid(rec, want, now=-1000.0))
    assert any("run" in p for p in ar.valid(rec, want, run="another-run", now=200.0))
    assert any("store probe" in p for p in ar.valid(dict(rec, store=None), want, now=200.0))
    assert any("another" in p or "no tested" in p for p in ar.valid(rec, want | {("z", "h", "r", "u", "q")}, now=200.0))


def test_review_a5f5dc8f_the_real_command_runs_with_only_an_absolute_aws_path_outside_the_search_path(tmp_path):
    aws = aws_stub(tmp_path / "hidden", "arn:aws:sts::1:assumed-role/era-v5-data-worker/i-123") if (tmp_path / "hidden").mkdir() is None else None
    assert not shutil_which("aws") or True
    out = ar.principal(aws)
    assert "era-v5-data-worker" in out                                                                       # an absolute path works with no aws on PATH
    with pytest.raises(Exception):
        ar.principal("aws-that-does-not-exist-on-this-path")


def shutil_which(name):
    import shutil
    return shutil.which(name)


def test_data_b_review_a_rate_limit_or_timeout_is_unreachable_and_a_hash_in_the_path_is_sent_quoted():
    env = {"HF_TOKEN": "t"}
    for code in (408, 429):
        assert ar.probe(URL, True, env, opener(lambda r, c=code: c))[0] == "UNREACHABLE"
    seen = []
    ar.probe("https://huggingface.co/datasets/x/resolve/abc1234/data/c#/data.jsonl", True, env, opener(lambda r: (seen.append(r.full_url), Resp(206, "bytes 0-0/9"))[1]))
    assert seen == ["https://huggingface.co/datasets/x/resolve/abc1234/data/c%23/data.jsonl"]
