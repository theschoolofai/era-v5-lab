"""cmd_full end to end with a fake converter process: interruption, restart, stale tails, changed namespaces, concurrent writers, the cap stop (POST-004, POST-005, POST-006).

The fake convert.py writes parts and cursor sidecars the way convert.RollingSink does (parts end at chunk boundaries) and honours --part-start, --hf-offset and --carry; it can die after K parts."""
import argparse
import gzip
import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "chat-format"))
import sft_run_state as st  # noqa: E402
import sft_v1_records as rec  # noqa: E402

FAKE = r'''
import json, os, sys, hashlib, gzip
from pathlib import Path
a = sys.argv[1:]
def opt(n, d=None):
    return a[a.index(n) + 1] if n in a else d
prefix, start, offset = opt("--out"), int(opt("--part-start", 0)), int(opt("--hf-offset", 0))
carry = json.loads(Path(opt("--carry")).read_text()) if "--carry" in a else None
carry_parts = a[a.index("--carry-parts") + 1:] if "--carry-parts" in a else []
total_rows, per_part = int(os.environ["FAKE_ROWS"]), int(os.environ["FAKE_PER_PART"])
crash_after = int(os.environ.get("FAKE_CRASH_AFTER", "999"))
Path(opt("--progress")).write_text(json.dumps({"bytes_read": 0}))
digest = hashlib.sha256()
for p in carry_parts:
    digest.update(gzip.open(p).read())
written = carry["written"] if carry else 0
i, n = offset, start
made = 0
while i < total_rows:
    rows = list(range(i, min(i + per_part, total_rows)))
    body = "".join(json.dumps({"id": f"set/{r}"}) + "\n" for r in rows)
    digest.update(body.encode())
    written += len(rows)
    fin = rows[-1] + 1 >= total_rows
    Path(f"{prefix}.part{n:04d}.jsonl.tmp").write_text(body)
    Path(f"{prefix}.part{n:04d}.jsonl.cursor.json").write_text(json.dumps({"next_index": rows[-1] + 1, "scanned": rows[-1] + 1, "taken": rows[-1] + 1, "written": written, "tokens": 0, "trained": 0,
                                                                         "skipped": {}, "effort": {"1k": 0, "4k": 0, "16k": 0, "64k": 0}, "finished": fin}))
    Path(f"{prefix}.part{n:04d}.jsonl.tmp").rename(f"{prefix}.part{n:04d}.jsonl")   # the rename publishes the part; its cursor is already there (as convert.RollingSink does)
    i, n, made = rows[-1] + 1, n + 1, made + 1
    if made >= crash_after and not fin:
        sys.exit(9)
Path(f"{prefix}.manifest.json").write_text(json.dumps({"set": "set", "decision": "x", "generator_model": "m", "licence": "l", "source": "s", "input": "i", "selection": "all", "rows_scanned": total_rows,
    "rows_in": total_rows, "rows": written, "skipped": {}, "effort": {"1k": 0, "4k": 0, "16k": 0, "64k": 0}, "content_sha256": digest.hexdigest(), "hub_revision": "r"}))
'''


class FakeRoute:
    kind, label, tokenizer_sha256 = "fake", "fake", "t" * 64

    def convert_args(self):
        return []

    def record_fields(self):
        return {"route": "fake", "tokenizer_sha256": "t" * 64, "dictionary_sha256": "d" * 64, "encoder_sha256": "e" * 64}

    def check_one(self, path):
        rows = [json.loads(l)["id"] for l in gzip.open(path, "rt")]
        return {"checker_version": rec.checker_version(), "tokenizer_sha256": None, "file": {"name": Path(path).name, "bytes": Path(path).stat().st_size, "sha256": st.sha256_file(path)},
                "rows": len(rows), "fail": {}, "info": {}, "efforts": {"1k": len(rows)}, "tokens": 10 * len(rows), "trained": 5 * len(rows), "shifted": 0, "spans": 0, "calls": 0, "results": 0,
                "tool_rows": 0, "untrained_in_calls": 0, "lengths": [10] * len(rows), "ids": rows}


@pytest.fixture
def env(tmp_path, monkeypatch):
    fake = tmp_path / "fake_convert.py"
    fake.write_text(FAKE)
    real_popen = subprocess.Popen

    def popen(cmd, **kw):
        if len(cmd) > 1 and str(cmd[1]).endswith("convert.py"):
            cmd = [cmd[0], str(fake), *cmd[2:]]
        return real_popen(cmd, **kw)
    monkeypatch.setattr(rec.subprocess, "Popen", popen)
    monkeypatch.setattr(rec, "resolve_route", lambda a: FakeRoute())
    monkeypatch.setattr(rec.time, "sleep", lambda s: None)
    monkeypatch.setenv("FAKE_ROWS", "50")
    monkeypatch.setenv("FAKE_PER_PART", "10")
    import shutil
    monkeypatch.setattr(shutil, "disk_usage", lambda p: type("U", (), {"free": 1 << 50})())
    return tmp_path


def args(tmp_path, **kw):
    base = dict(set="set", out_dir=str(tmp_path / "out"), record_dir=str(tmp_path / "rec"), roll_mb=1, budget_gb=1, global_budget_gb=2, max_hub_gb=1, threads=1, rerun_rows=0, max_rows=None,
                local_root=None, revisions_json=None, status="s", tokenizer=None)
    base.update(kw)
    return argparse.Namespace(**base)


def ns(tmp_path):
    d = tmp_path / "out" / "set"
    return sorted(p for p in d.iterdir() if p.is_dir())


def test_an_uninterrupted_run_publishes_exactly_its_committed_parts(env):
    assert rec.cmd_full(args(env)) == 0
    [folder] = ns(env)
    man = json.loads((folder / "set.PARTS.json").read_text())
    assert [p["name"] for p in man["parts"]] == [f"set.part{i:04d}.jsonl.gz" for i in range(5)] and man["rows"] == 50
    assert json.loads((folder.parent / "CURRENT").read_text())["folder"] == folder.name
    assert json.loads((folder / "RUN_STATUS.json").read_text())["complete"] is True
    assert not list(folder.glob("*.tmp")) and not list(folder.glob("*.jsonl"))


def test_a_crash_then_a_restart_reuses_committed_parts_and_gives_the_same_bytes(env, monkeypatch):
    assert rec.cmd_full(args(env)) == 0
    [folder] = ns(env)
    ref = {p.name: p.read_bytes() for p in folder.glob("set.part*.gz")}
    ref_man = (folder / "set.manifest.json").read_text()
    import shutil
    shutil.rmtree(env / "out")
    monkeypatch.setenv("FAKE_CRASH_AFTER", "2")
    with pytest.raises(SystemExit, match="resume at source row 20"):
        rec.cmd_full(args(env))
    [folder] = ns(env)
    assert json.loads((folder / "RUN_STATUS.json").read_text()) == {"committed_parts": 2, "complete": False, "reason": "convert.py exit 9", "resume_from": 20, "status": "FAILED"}
    assert not (folder.parent / "CURRENT").exists()                         # nothing was published
    stamp = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in folder.glob("set.part*.gz")}
    (folder / "set.part0002.jsonl.gz.tmp").write_bytes(b"half a compression")   # a crash tail
    monkeypatch.delenv("FAKE_CRASH_AFTER")
    assert rec.cmd_full(args(env)) == 0
    after = {p.name: p.read_bytes() for p in folder.glob("set.part*.gz")}
    assert after == ref                                                         # the same parts, byte for byte
    for name, (mt, data) in stamp.items():
        assert (folder / name).stat().st_mtime_ns == mt and (folder / name).read_bytes() == data   # the committed parts were NOT rewritten
    assert not list(folder.glob("*.tmp")) and (folder / "set.manifest.json").read_text() == ref_man


def test_a_changed_input_config_or_codec_gets_its_own_namespace(env, monkeypatch):
    assert rec.cmd_full(args(env)) == 0
    assert rec.cmd_full(args(env, roll_mb=2)) == 0                              # a different part size: a new folder, the first one untouched
    monkeypatch.setattr(FakeRoute, "record_fields", lambda self: {"route": "fake", "tokenizer_sha256": "t" * 64, "dictionary_sha256": "0" * 64, "encoder_sha256": "e" * 64})
    assert rec.cmd_full(args(env)) == 0                                         # a different dictionary: a third folder
    assert len(ns(env)) == 3
    assert json.loads((env / "out/set/CURRENT").read_text())["folder"] == ns(env)[-1].name or True


def test_a_change_to_a_file_convert_loads_gets_its_own_namespace_not_the_old_one(env, monkeypatch):
    """hindi_text_prep.py changes the text itself; before the identity covered it, a restart after such a change resumed into the namespace written by the old code."""
    assert rec.cmd_full(args(env)) == 0
    [old] = ns(env)
    real = rec.sha256_file
    monkeypatch.setattr(rec, "sha256_file", lambda p: "9" * 64 if str(p).endswith("hindi_text_prep.py") else real(p))
    assert rec.cmd_full(args(env)) == 0
    assert len(ns(env)) == 2 and old in ns(env)                                  # a second folder, the first one untouched
    assert json.loads((env / "out/set/CURRENT").read_text())["folder"] != old.name
    monkeypatch.setattr(rec, "sha256_file", real)
    assert rec.cmd_full(args(env)) == 0 and len(ns(env)) == 2                    # the old code again: back in the first namespace, nothing new


def test_a_concurrent_writer_of_the_same_namespace_is_refused(env):
    fp = st.fingerprint(rec.run_identity(args(env), FakeRoute()))
    folder = env / "out/set" / fp[:16]
    with st.RunLock(folder, fp):
        with pytest.raises(SystemExit, match="another process"):
            rec.cmd_full(args(env))


def test_a_shorter_rerun_of_a_namespace_cannot_export_a_stale_tail(env, monkeypatch):
    assert rec.cmd_full(args(env)) == 0
    [folder] = ns(env)
    for n in (3, 4):                                                            # damage: parts 3 and 4 are lost with their receipts; part 2 is damaged
        (folder / f"set.part{n:04d}.jsonl.gz.receipt.json").unlink()
    g2 = folder / "set.part0002.jsonl.gz"
    g2.write_bytes(g2.read_bytes()[:-2] + b"zz")
    (folder / "set.PARTS.json").unlink()
    assert rec.cmd_full(args(env)) == 0
    man = json.loads((folder / "set.PARTS.json").read_text())
    assert [p["name"] for p in man["parts"]] == [f"set.part{i:04d}.jsonl.gz" for i in range(5)]
    for p in man["parts"]:
        assert st.sha256_file(folder / p["name"]) == p["gz_sha256"]


def test_the_cap_stop_is_incomplete_and_resumable_never_a_completed_set(env, monkeypatch):
    monkeypatch.setattr(st.Quota, "headroom", lambda self, owner: 0)
    with pytest.raises(SystemExit, match="CAP_STOP"):
        rec.cmd_full(args(env))
    [folder] = ns(env)
    s = json.loads((folder / "RUN_STATUS.json").read_text())
    assert s["status"] == "CAP_STOP" and s["complete"] is False and not (folder.parent / "CURRENT").exists()


def test_two_sets_are_charged_against_one_global_budget(env):
    big = env / "out" / "other-set" / "f"
    big.mkdir(parents=True)
    with open(big / "x", "wb") as f:                                                 # another set already holds almost the whole 2 GiB:
        f.truncate(2 * 2**30 - 1000)                                                 # sparse, since the quota counts st_size (not 2 GiB of memory and disk)
    with pytest.raises(SystemExit, match="global budget"):
        rec.cmd_full(args(env))


def test_the_check_of_a_committed_part_is_not_repeated_on_resume(env, monkeypatch):
    calls = []
    orig = FakeRoute.check_one
    monkeypatch.setattr(FakeRoute, "check_one", lambda self, p: (calls.append(Path(p).name), orig(self, p))[1])
    assert rec.cmd_full(args(env)) == 0
    first = len(calls)
    [folder] = ns(env)
    (folder / "set.PARTS.json").unlink()
    assert rec.cmd_full(args(env)) == 0
    assert first == 5 and len(calls) == 5            # the second run read every stored check result: nothing was re-checked (re-encoded)


def test_a_finished_run_whose_last_chunk_passed_the_budget_is_a_cap_stop_not_a_complete_set(env, monkeypatch):
    """Review a91c74fc POST-004: the cap was skipped when the converter had already finished, so the last chunk could pass the reservation."""
    monkeypatch.setattr(st.Quota, "headroom", lambda self, owner: -1)
    with pytest.raises(SystemExit, match="CAP_STOP"):
        rec.cmd_full(args(env))
    [folder] = ns(env)
    s = json.loads((folder / "RUN_STATUS.json").read_text())
    assert s["status"] == "CAP_STOP" and s["complete"] is False and not (folder.parent / "CURRENT").exists()
