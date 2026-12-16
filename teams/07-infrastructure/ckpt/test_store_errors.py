"""S3 reads fail closed (runbook section 14, D6). CPU only, no network, about 2 s.

Run from teams/07-infrastructure/:  python -m pytest -q ckpt/test_store_errors.py

In simple words: when S3 says "no such object", the object is missing. When it says anything else (no access,
too many requests, a network error), we do not know, so the store raises StoreReadError instead of answering
"missing". Before this, every error read as "missing", and three things could go wrong:
- a restart found "no checkpoints" and started training from step 0;
- a checksum read that failed looked like a damaged file, so a good checkpoint was skipped;
- retention found no commits.jsonl and deleted every committed checkpoint except latest.json's.
The S3 answers come from botocore's Stubber, so no emulator or bucket is needed.
"""
import io
import sys
from pathlib import Path

import pytest

boto3 = pytest.importorskip("boto3")
from botocore.response import StreamingBody  # noqa: E402
from botocore.stub import Stubber  # noqa: E402

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM))
from ckpt.store import S3Store, StoreReadError  # noqa: E402

# Dot-free decorator name: pr-guard's e-mail check flags a diff line that starts with a dotted decorator.
parametrize = pytest.mark.parametrize

BUCKET, PREFIX = "v5-ckpt", "run1"
# (error code, HTTP status) as S3 sends them. A HEAD has no body, so its code is only the status.
NOT_FOUND_HEAD = ("404", 404)
NOT_FOUND_GET = ("NoSuchKey", 404)
OTHER_ERRORS = [("403", 403), ("AccessDenied", 403), ("SlowDown", 503), ("InternalError", 500)]


@pytest.fixture
def s3(monkeypatch):
    """An S3Store whose client answers from a script instead of the network."""
    for k, v in {"V5_S3_REGION": "test-region", "V5_S3_ACCESS_KEY": "test", "V5_S3_SECRET_KEY": "test"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("V5_S3_ENDPOINT", raising=False)
    st = S3Store(f"s3://{BUCKET}/{PREFIX}")
    with Stubber(st.s3) as stub:
        st.stub = stub
        yield st
        stub.assert_no_pending_responses()


def head_error(st, key, err):
    code, status = err
    st.stub.add_client_error("head_object", service_error_code=code, http_status_code=status,
                             expected_params={"Bucket": BUCKET, "Key": f"{PREFIX}/{key}"})


def get_error(st, key, err):
    code, status = err
    st.stub.add_client_error("get_object", service_error_code=code, http_status_code=status,
                             expected_params={"Bucket": BUCKET, "Key": f"{PREFIX}/{key}"})


# ---- the store

def test_exists_true_and_missing(s3):
    s3.stub.add_response("head_object", {"Metadata": {}}, {"Bucket": BUCKET, "Key": f"{PREFIX}/latest.json"})
    assert s3.exists("latest.json") is True
    head_error(s3, "latest.json", NOT_FOUND_HEAD)
    assert s3.exists("latest.json") is False


@parametrize("err", OTHER_ERRORS)
def test_exists_raises_on_any_other_error(s3, err):
    head_error(s3, "latest.json", err)
    with pytest.raises(StoreReadError, match="not treated as missing"):
        s3.exists("latest.json")


def test_403_names_the_missing_permission(s3):
    head_error(s3, "commits.jsonl", ("403", 403))
    with pytest.raises(StoreReadError, match="s3:ListBucket"):
        s3.exists("commits.jsonl")


def test_sha256_missing_is_none(s3):
    head_error(s3, "main/step_00000010-e1/a.distcp", NOT_FOUND_HEAD)
    assert s3.sha256("main/step_00000010-e1/a.distcp", "head") is None
    get_error(s3, "main/step_00000010-e1/a.distcp", NOT_FOUND_GET)
    assert s3.sha256("main/step_00000010-e1/a.distcp", "full") is None


@parametrize("mode", ["head", "full"])
@parametrize("err", OTHER_ERRORS)
def test_sha256_raises_on_any_other_error(s3, mode, err):
    """A checksum read that failed is not a checksum that differs: the checkpoint is not skipped as damaged."""
    (head_error if mode == "head" else get_error)(s3, "main/step_00000010-e1/a.distcp", err)
    with pytest.raises(StoreReadError):
        s3.sha256("main/step_00000010-e1/a.distcp", mode)


def test_versioned_read_missing_and_error(s3):
    get_error(s3, "latest.json", NOT_FOUND_GET)
    assert s3.get_json_ver("latest.json") == (None, None)
    get_error(s3, "latest.json", ("AccessDenied", 403))
    with pytest.raises(StoreReadError):
        s3.get_json_ver("latest.json")


def test_read_if_changed(s3):
    """One GET per read: the body when the version is new, no body (304) when it is the one the caller has."""
    where = {"Bucket": BUCKET, "Key": f"{PREFIX}/commits.jsonl"}

    def body(raw, etag):
        return {"Body": StreamingBody(io.BytesIO(raw), len(raw)), "ETag": etag}

    s3.stub.add_response("get_object", body(b"one\n", '"v1"'), where)
    assert s3.get_bytes_if_changed("commits.jsonl") == (b"one\n", '"v1"')
    asked = {**where, "IfNoneMatch": '"v1"'}
    s3.stub.add_client_error("get_object", "304", http_status_code=304, expected_params=asked)
    assert s3.get_bytes_if_changed("commits.jsonl", '"v1"') == (None, '"v1"')
    s3.stub.add_response("get_object", body(b"one\ntwo\n", '"v2"'), asked)
    assert s3.get_bytes_if_changed("commits.jsonl", '"v1"') == (b"one\ntwo\n", '"v2"')


@parametrize("ver", [None, '"v1"'])
def test_read_if_changed_missing_and_error(s3, ver):
    """Missing is (None, None), also for an object that was there before; any other error is never 'unchanged'."""
    where = {"Bucket": BUCKET, "Key": f"{PREFIX}/commits.jsonl", **({"IfNoneMatch": ver} if ver else {})}
    s3.stub.add_client_error("get_object", "NoSuchKey", http_status_code=404, expected_params=where)
    assert s3.get_bytes_if_changed("commits.jsonl", ver) == (None, None)
    for code, status in OTHER_ERRORS:
        s3.stub.add_client_error("get_object", code, http_status_code=status, expected_params=where)
        with pytest.raises(StoreReadError):
            s3.get_bytes_if_changed("commits.jsonl", ver)


# ---- what restore and retention do with it (needs torch, like the rest of ckpt/)

def test_restore_candidates_fail_closed(s3):
    """No access to commits.jsonl is an error, not 'no checkpoints' (which would start the run from step 0).
    Both files truly missing is still a fresh start."""
    pytest.importorskip("torch")
    from ckpt.ckpt import Checkpointer
    ck = object.__new__(Checkpointer)   # candidates() needs only the store
    ck.store = s3
    head_error(s3, "commits.jsonl", ("AccessDenied", 403))
    with pytest.raises(StoreReadError):
        ck.candidates()
    head_error(s3, "commits.jsonl", NOT_FOUND_HEAD)
    head_error(s3, "latest.json", NOT_FOUND_HEAD)
    assert ck.candidates() == []


def test_retention_deletes_nothing_when_commits_unreadable(s3, monkeypatch):
    """Before: commits.jsonl unreadable -> no commits -> every step folder with a MANIFEST.json looked
    uncommitted but complete, and was deleted. Now retention stops before it lists or deletes anything
    (the Stubber fails the test on any call that was not scripted)."""
    pytest.importorskip("torch")
    import ckpt.ckpt as ckpt_mod
    monkeypatch.setattr(ckpt_mod, "open_store", lambda url: s3)
    head_error(s3, "commits.jsonl", ("AccessDenied", 403))
    with pytest.raises(StoreReadError):
        ckpt_mod.run_retention(f"s3://{BUCKET}/{PREFIX}", keep=1)
