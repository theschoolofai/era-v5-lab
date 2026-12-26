"""eval_watcher.py and run_lab_ckpt.py on an s3:// store: no network, no GPU, no AWS account.

``boto3`` is replaced by a stand-in whose bucket is a folder, so Team 7's real S3Store runs on top of it. The run
folders are the ones test_eval_watcher.py makes on disk. The export test needs torch >= 2.14.1 and is skipped otherwise.

    python -m pytest teams/09-evaluation/harness_lab/tests/test_store_path.py -q
"""
import hashlib
import io
import json
import shutil
import sys
import threading
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_eval_watcher import FakeScorer, append_commits, ew, make_run, run, state  # noqa: E402

sp = sys.modules["store_path"]
URL = "s3://lab-bucket/ckpt/run-x"
KEY = "main/step_00000100-e1"


class ClientError(Exception):
    def __init__(self, code, status=400):
        super().__init__(f"An error occurred ({code})")
        self.response = {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}


class FakeS3:
    """The S3 client calls Team 7's S3Store reads with. Buckets are folders; ``fail`` is raised by every call."""

    def __init__(self, root: Path):
        self.root, self.fail, self.calls, self.clients = root, None, [], 0
        self.sent = []   # the objects get_object sent in full

    def _file(self, op, bucket, key, missing):
        self.calls.append((op, key))
        if self.fail is not None:
            raise self.fail
        path = self.root / bucket / key
        if not path.is_file():
            raise ClientError(missing)
        return path

    def head_object(self, Bucket, Key):
        return {"ContentLength": self._file("head", Bucket, Key, "404").stat().st_size, "Metadata": {}}

    def get_object(self, Bucket, Key, IfNoneMatch=None):
        raw = self._file("get", Bucket, Key, "NoSuchKey").read_bytes()
        etag = f'"{hashlib.md5(raw).hexdigest()}"'
        if IfNoneMatch == etag:
            raise ClientError("304", 304)
        self.sent.append(Key)
        return {"Body": io.BytesIO(raw), "ETag": etag}

    def download_file(self, bucket, key, dst, Config=None):
        shutil.copyfile(self._file("download", bucket, key, "404"), dst)


@pytest.fixture
def s3(tmp_path, monkeypatch):
    client = FakeS3(tmp_path / "buckets")

    def module(name, **names):
        m = types.ModuleType(name)
        m.__dict__.update(names)
        monkeypatch.setitem(sys.modules, name, m)

    def make_client(*a, **k):
        client.clients += 1
        return client

    anything = lambda *a, **k: None  # noqa: E731
    module("boto3", client=make_client)
    module("boto3.s3")
    module("boto3.s3.transfer", TransferConfig=anything)
    module("botocore")
    module("botocore.config", Config=anything)
    module("botocore.exceptions", ClientError=ClientError)
    return client


def on_disk(s3, commits, **kw) -> Path:
    """A run in the bucket lab-bucket under ckpt/, as a folder the test can change. Its address is URL."""
    run_dir = make_run(s3.root / "lab-bucket" / "ckpt", commits, **kw)
    (run_dir / "latest.json").write_text("{}")
    return run_dir


class S3Scorer(FakeScorer):
    """FakeScorer for a run in the bucket: it reads the folder behind the address the watcher passed."""

    def __init__(self, s3, **kw):
        super().__init__(**kw)
        self.s3, self.given = s3, []

    def __call__(self, argv, *a, **kw):
        at = argv.index("--run-dir") + 1
        self.given.append(argv[at])
        assert argv[at].startswith("s3://")
        local = str(self.s3.root / argv[at][len("s3://"):].rstrip("/"))
        return super().__call__(argv[:at] + [local] + argv[at + 1:], *a, **kw)


@pytest.fixture
def scorer(s3, monkeypatch):
    fake = S3Scorer(s3)
    monkeypatch.setattr(ew, "run_scorer", fake)
    return fake


def watcher(tmp_path, *extra):
    return ew.Watcher(ew.parse_args(["--run-dir", URL, "--out-dir", str(tmp_path / "out"), "--slot-lock",
                                     str(tmp_path / "slot.lock"), "--no-load", *extra]), threading.Event())


# ---- the address ----------------------------------------------------------------------------------------------------

def test_a_folder_on_disk_is_a_plain_path(tmp_path):
    assert sp.run_folder(str(tmp_path)) == tmp_path and isinstance(sp.run_folder("a/b"), Path)


@pytest.mark.parametrize("given", [URL, URL + "/"])
def test_an_s3_address_keeps_its_two_slashes(s3, given):
    folder = sp.run_folder(given)
    assert folder.as_posix() == str(folder) == URL and folder.name == "run-x"
    assert str(folder / KEY / "MANIFEST.json") == f"{URL}/{KEY}/MANIFEST.json"


@pytest.mark.parametrize("given", ["s3://", "s3://bucket", "s3://bucket/", "s3://bucket//run"])
def test_an_address_without_a_bucket_and_a_run_is_refused(s3, given):
    with pytest.raises(ValueError, match="is not s3://"):
        sp.run_folder(given)


def test_missing_and_unanswered_are_different(s3):
    on_disk(s3, [(100, 1, True)])
    folder = sp.run_folder(URL)
    assert (folder / "commits.jsonl").exists() and not (folder / "nothing").exists()
    with pytest.raises(FileNotFoundError):
        (folder / "nothing").read_bytes()
    for failure in (ClientError("403"), ClientError("SlowDown"), ConnectionError("no route")):
        s3.fail = failure
        for read in (folder / "commits.jsonl").exists, (folder / "commits.jsonl").read_bytes:
            with pytest.raises(OSError) as e:
                read()
            assert not isinstance(e.value, FileNotFoundError)


# ---- the watcher ----------------------------------------------------------------------------------------------------

def test_commits_in_s3_are_scored_once_in_order(tmp_path, s3, scorer):
    run_dir = on_disk(s3, [(100, 1, True), (200, 1, True)])
    assert run(tmp_path, URL, "--no-load") == ew.EXIT_OK
    assert scorer.steps == [100, 200] and scorer.given == [URL, URL]
    append_commits(run_dir, [(300, 1, "main", "final")])
    assert run(tmp_path, URL, "--no-load") == ew.EXIT_OK
    assert scorer.steps == [100, 200, 300]
    assert {r["status"] for r in state(tmp_path).values()} == {"scored"}


def test_superseded_gone_and_a_torn_line_follow_the_same_rules(tmp_path, s3, scorer):
    on_disk(s3, [(100, 1, True), (100, 2, True), (200, 2, False), (300, 2, True)], newline_last=False)
    assert run(tmp_path, URL, "--no-load") == ew.EXIT_OK
    assert scorer.steps == [100]
    assert {k: r["status"] for k, r in state(tmp_path).items()} == {
        KEY: "superseded", "main/step_00000100-e2": "scored", "main/step_00000200-e2": "gone"}


def test_the_log_is_parsed_again_only_when_it_changed(s3):
    run_dir = on_disk(s3, [(100, 1, True)])
    log = ew.CommitLog(sp.run_folder(URL))
    first = log.read()
    assert log.read() is first
    append_commits(run_dir, [(200, 1, "main", "interval")])
    assert [c["step"] for c in log.read()] == [100, 200]
    assert [op for op, _ in s3.calls] == ["get"] * 3     # one request per poll
    assert len(s3.sent) == 2                             # and the file only when it changed


def test_a_store_that_drops_out_marks_nothing(tmp_path, s3, scorer):
    """S3 stops answering after commits.jsonl was read, at the check for MANIFEST.json: not "gone", no attempt counted,
    exit 75. Once it answers again, the commit is scored."""
    on_disk(s3, [(100, 1, True)])
    w = watcher(tmp_path, "--max-attempts", "1")
    check = w.manifest_gone

    def drop_out(key):
        s3.fail = ConnectionError("no route")
        return check(key)

    w.manifest_gone = drop_out
    w.poll()
    assert w.unavailable and w.outcome() == ew.EXIT_RETRY and not scorer.calls
    assert w.state.items[KEY].get("status") is None and w.state.items[KEY]["attempts"] == 0
    w.manifest_gone, s3.fail = check, None
    w.poll()
    assert w.outcome() == ew.EXIT_OK and scorer.steps == [100]


def test_a_result_a_killed_watcher_left_is_kept(tmp_path, s3, scorer):
    on_disk(s3, [(100, 1, True)])
    w = watcher(tmp_path)
    w.poll()
    rec = w.state.items[KEY]
    command = hashlib.sha256("\0".join(w.argv({"step": 100}, Path(rec["out"]))).encode("utf-8")).hexdigest()[:16]
    for field in ("status", "loaded", "run_id"):
        rec.pop(field)
    rec["in_flight"] = command   # as saved before the scorer started
    w.poll()
    assert rec["status"] == "scored" and rec["reused"] and len(scorer.calls) == 1


def test_start_refuses_a_wrong_address_and_retries_a_store_that_is_down(tmp_path, s3, capsys):
    on_disk(s3, [(100, 1, True)])
    for given, code in (("s3://lab-bucket/ckpt/run-y", ew.EXIT_FATAL), ("s3://lab-bucket", ew.EXIT_FATAL)):
        with pytest.raises(SystemExit) as e:
            run(tmp_path, given, "--no-load")
        assert e.value.code == code
    s3.fail = ClientError("403")
    with pytest.raises(SystemExit) as e:
        run(tmp_path, URL, "--no-load")
    assert e.value.code == ew.EXIT_RETRY and "s3:ListBucket" in capsys.readouterr().err


def test_without_boto3_the_start_is_refused_by_name(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "boto3", None)
    with pytest.raises(SystemExit) as e:
        run(tmp_path, URL, "--no-load")
    assert e.value.code == ew.EXIT_FATAL and "boto3" in capsys.readouterr().err


def test_the_watcher_makes_one_s3_client(tmp_path, s3, scorer):
    on_disk(s3, [(100, 1, True)])
    watcher(tmp_path).poll()
    assert s3.clients == 1 and scorer.steps == [100]


def test_the_unavailable_message_names_the_address_once(tmp_path, s3, scorer, capsys):
    on_disk(s3, [(100, 1, True)])
    w = watcher(tmp_path)
    s3.fail = ClientError("403")
    w.poll()
    assert w.unavailable.count(f"{URL}/commits.jsonl") == 1 and "s3:ListBucket" in w.unavailable
    assert w.unavailable in capsys.readouterr().err


# ---- the scorer script, with Team 7's real Checkpointer and export --------------------------------------------------

def test_run_lab_ckpt_scores_a_commit_in_s3_as_it_does_on_disk(tmp_path, s3, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    import test_run_lab_ckpt_scorer as t   # skipped with it when torch is too old

    (tmp_path / "stub_scorer.py").write_text(t.STUB, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path / "events"))
    import stub_scorer
    from ckpt.ckpt import Checkpointer
    from trainer.tiny import SyntheticLoader

    was = t.torch.are_deterministic_algorithms_enabled(), t.torch.get_num_threads()
    t.torch.use_deterministic_algorithms(True)
    t.torch.set_num_threads(1)
    try:
        model = stub_scorer.Scorer([]).factory()
        optim = t.torch.optim.AdamW(model.parameters(), lr=1e-3)
        ck = Checkpointer("run-s", str(tmp_path / "local"), str(s3.root / "lab-bucket" / "ckpt"), seed=0)
        assert ck.save(10, model, optim, SyntheticLoader(0, 2, 0, 1), stub_scorer.probe, tokens=40) and ck.wait()
        records = {}
        for where in ("s3://lab-bucket/ckpt/run-s", (s3.root / "lab-bucket" / "ckpt" / "run-s").as_posix()):
            for step in ([], ["--step", "10"]):   # latest.json, then the commits.jsonl line
                out = tmp_path / "o.json"
                assert t.rl.main(["--run-dir", where, *step, "--scorer", "stub_scorer:make", "--out", str(out)]) == 0
                (rec,) = json.loads(out.read_text(encoding="utf-8"))["records"]
                assert rec["checkpoint"].pop("path") == f"{where}/main/step_00000010-e1"
                records[where, bool(step)] = rec
    finally:
        sys.modules.pop("stub_scorer", None)
        t.torch.use_deterministic_algorithms(was[0])
        t.torch.set_num_threads(was[1])
    first, *rest = records.values()
    assert all(r == first for r in rest)
    assert any(op == "download" for op, _ in s3.calls)


@pytest.mark.parametrize("given, reason", [("s3://lab-bucket", "is not s3://<bucket>"), (URL, "boto3")])
def test_run_lab_ckpt_says_why_it_refuses_an_address(monkeypatch, capsys, given, reason):
    """A usage error with the reason, not a traceback: an address without a run, and no boto3."""
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    import test_run_lab_ckpt_scorer as t

    monkeypatch.setitem(sys.modules, "boto3", None)
    with pytest.raises(SystemExit) as e:
        t.rl.main(["--run-dir", given])
    err = capsys.readouterr().err
    assert e.value.code == 2 and f"--run-dir: {given}: " in err and reason in err
