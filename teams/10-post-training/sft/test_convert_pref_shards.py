"""convert_pref.py output: bounded shards, commit protocol, restart, memory bound, pinned arguments. The stub encoder runs everywhere; no network."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import socket
import sys
import tracemalloc
import urllib.request
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent
sys.path.insert(0, str(TEAM / "chat-format"))
sys.path.insert(0, str(TEAM / "adapters"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cp = _load("g10_convert_pref_shards_t", HERE / "convert_pref.py")
native = _load("g10_native_codec_shards_t", HERE / "native_codec.py")
import preference_record as pr  # noqa: E402
from splice_encode import LIVE_MARKERS  # noqa: E402

SET = "rl-skywork-reward-80k"
HUB = cp.SET_ADAPTERS[SET][1]
REV = "2" * 40
MK = {m: 1000 + i for i, m in enumerate(LIVE_MARKERS)}
DSHA, ESHA = "d" * 64, None


def _ctx_encode(texts):
    return [np.array([5 + ord(c) % 90 for c in t], dtype=np.uint32) for t in texts]


def stub(enc_sha="e" * 64):
    return native.NativeCodec.from_encoder(_ctx_encode, MK, provenance={"dictionary_sha256": DSHA, "encoder_sha256": enc_sha}, vocab_size=2048)


def U(c):
    return {"role": "user", "content": c}


def A(c):
    return {"role": "assistant", "content": c}


def row(i, long=False):
    good = "g " + "w " * (400 if long else 2) + str(i)
    return {"chosen": [U(f"question number {i}"), A(good)], "rejected": [U(f"question number {i}"), A(f"bad {i}")]}


def rows(n, bad_every=0):
    for i in range(n):
        if bad_every and i % bad_every == bad_every - 1:
            yield {"chosen": [U("q"), A("")], "rejected": [U("q"), A("x")]}  # empty answer: skipped
        else:
            yield row(i)


def convert(tmp, n, out="out", **kw):
    args = dict(effort="4k", max_len=4096, revision=REV, no_heldout_registry=True, max_pairs=7, max_bytes=1 << 30)
    args.update(kw)
    return cp.convert_to_shards(SET, lambda: rows(n, kw.pop("bad_every", 0)) if False else rows(n), stub(), tmp / out, **args)


def shard_files(d):
    return {p.name: p.read_bytes() for p in sorted(d.iterdir()) if p.name.startswith("shard-") and p.name.endswith(".jsonl")}


# ------------------------------------------------------------------ shards and manifest
def test_shards_roll_by_pair_count_and_the_manifest_lists_them_exactly(tmp_path):
    m = convert(tmp_path, 30)
    assert m["pairs"] == 30 and [s["pairs"] for s in m["shards"]] == [7, 7, 7, 7, 2]
    d = tmp_path / "out"
    assert sorted(shard_files(d)) == [s["name"] for s in m["shards"]]
    for s in m["shards"]:
        data = (d / s["name"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == s["sha256"] and len(data) == s["bytes"] and data.count(b"\n") == s["pairs"]
    receipts = [json.loads((d / f"shard-{i:05d}.receipt.json").read_text()) for i in range(5)]
    assert [r["next_source_row"] for r in receipts] == [7, 14, 21, 28, 30]
    assert all(r["sha256"] == s["sha256"] and r["bytes"] == s["bytes"] and r["pairs"] == s["pairs"] for r, s in zip(receipts, m["shards"]))
    assert m["rows_scanned"] == 30 and m["unique_families"] == 30 and m["identity"]["codec"]["encoder_sha256"] == "e" * 64
    assert m["config_sha256"] and m["record_schema"] == pr.SCHEMA


def test_shards_roll_by_bytes_too(tmp_path):
    m = convert(tmp_path, 12, max_pairs=1000, max_bytes=2500)
    assert len(m["shards"]) > 1 and all(s["bytes"] < 2500 + 2000 for s in m["shards"])


def test_streamed_conversion_equals_the_list_conversion(tmp_path):
    convert(tmp_path, 20)
    got = list(pr.iter_shard_records(tmp_path / "out"))
    want, _ = cp.convert_pairs(SET, rows(20), stub(), effort="4k", max_len=4096, revision=REV, no_heldout_registry=True)
    assert got == want


def test_readers_are_iterators(tmp_path):
    convert(tmp_path, 10)
    it = pr.iter_shard_records(tmp_path / "out")
    assert iter(it) is it and next(it)["pair_id"] == f"{SET}/0"


def test_overlong_pairs_are_refused_whole_and_counted(tmp_path):
    def src():
        yield row(0)
        yield row(1, long=True)
        yield row(2)
    m = cp.convert_to_shards(SET, src, stub(), tmp_path / "o", effort="4k", max_len=300, revision=REV, no_heldout_registry=True, max_pairs=10)
    ids = [r["pair_id"] for r in pr.iter_shard_records(tmp_path / "o")]
    assert ids == [f"{SET}/0", f"{SET}/2"] and any("over --max-len" in k for k in m["skipped"])
    for r in pr.iter_shard_records(tmp_path / "o"):
        assert len(r["prompt"]) + max(len(r["chosen_actions"]) + len(r["chosen_suffix"]), len(r["rejected_actions"]) + len(r["rejected_suffix"])) <= 300 + 5


def test_one_record_keeps_prompt_once_branches_stop_markers_and_masks(tmp_path):
    convert(tmp_path, 3)
    stop = MK["<|im_end|>"]
    for r in pr.iter_shard_records(tmp_path / "out"):
        assert r["stop_id"] == stop and r["chosen_actions"][-1] == stop and r["rejected_actions"][-1] == stop
        assert r["chosen_mask"] == [1] * len(r["chosen_actions"]) + [0] * len(r["chosen_suffix"])
        assert "prompt" in r and "chosen_actions" in r and "rejected_actions" in r


def test_duplicate_pair_ids_are_refused_through_external_state(tmp_path):
    out = pr.ShardedOutput(tmp_path / "o", {"x": 1}, 10, 1 << 20)
    recs, _ = cp.convert_pairs(SET, rows(2), stub(), effort="4k", max_len=4096, revision=REV, no_heldout_registry=True)
    out.add(recs[0])
    with pytest.raises(pr.PreferenceRecordError, match="duplicate pair_id"):
        out.add(recs[0])
    out.abort()
    assert (tmp_path / "o" / "ids.sqlite").exists()


# ------------------------------------------------------------------ crashes and restart
class Crash(Exception):
    pass


def clean(tmp, n=30, **kw):
    m = convert(tmp, n, out="clean", **kw)
    return m, shard_files(tmp / "clean")


@pytest.mark.parametrize("crash_at", [0, 2, 4])
def test_crash_between_shards_resumes_without_loss_or_duplicates(tmp_path, monkeypatch, crash_at):
    ref_m, ref_files = clean(tmp_path)
    orig = pr.ShardedOutput._write_receipt

    def boom(self, i, rec):
        if i == crash_at:
            raise Crash
        return orig(self, i, rec)
    monkeypatch.setattr(pr.ShardedOutput, "_write_receipt", boom)
    with pytest.raises(Crash):
        convert(tmp_path, 30, out="run")  # the shard file was renamed but its receipt was not written
    monkeypatch.setattr(pr.ShardedOutput, "_write_receipt", orig)
    m = convert(tmp_path, 30, out="run")
    assert shard_files(tmp_path / "run") == ref_files
    assert m["shards"] == ref_m["shards"] and m["pairs"] == 30 and m["skipped"] == ref_m["skipped"] and m["rows_scanned"] == ref_m["rows_scanned"]
    ids = [r["pair_id"] for r in pr.iter_shard_records(tmp_path / "run")]
    assert ids == [f"{SET}/{i}" for i in range(30)]


def test_crash_in_the_middle_of_a_shard_leaves_a_tmp_that_is_removed(tmp_path):
    ref_m, ref_files = clean(tmp_path)

    def src():
        for i, r in enumerate(rows(30)):
            if i == 17:
                raise Crash
            yield r
    with pytest.raises(Crash):
        cp.convert_to_shards(SET, src, stub(), tmp_path / "run", effort="4k", max_len=4096, revision=REV, no_heldout_registry=True, max_pairs=7, max_bytes=1 << 30)
    assert list((tmp_path / "run").glob("*.tmp"))
    m = convert(tmp_path, 30, out="run")
    assert not list((tmp_path / "run").glob("*.tmp")) and shard_files(tmp_path / "run") == ref_files and m["shards"] == ref_m["shards"]


def test_crash_between_the_last_shard_and_the_manifest(tmp_path, monkeypatch):
    ref_m, ref_files = clean(tmp_path)
    orig = pr.ShardedOutput._write_manifest

    def boom(self, manifest):
        raise Crash
    monkeypatch.setattr(pr.ShardedOutput, "_write_manifest", boom)
    with pytest.raises(Crash):
        convert(tmp_path, 30, out="run")
    d = tmp_path / "run"
    assert not (d / "manifest.json").exists() and len(shard_files(d)) == 5  # the run is not complete without its manifest
    with pytest.raises(pr.PreferenceRecordError, match="not complete"):
        list(pr.iter_shard_records(d))
    monkeypatch.setattr(pr.ShardedOutput, "_write_manifest", orig)
    m = convert(tmp_path, 30, out="run")
    assert shard_files(d) == ref_files and m["shards"] == ref_m["shards"] and m["rows_scanned"] == 30
    assert len(list(pr.iter_shard_records(d))) == 30


def test_skip_counts_survive_a_restart(tmp_path, monkeypatch):
    def mk(out):
        return cp.convert_to_shards(SET, lambda: rows(40, bad_every=4), stub(), tmp_path / out, effort="4k", max_len=4096, revision=REV, no_heldout_registry=True, max_pairs=6)
    ref = mk("clean")
    orig = pr.ShardedOutput._write_receipt
    monkeypatch.setattr(pr.ShardedOutput, "_write_receipt", lambda self, i, rec: (_ for _ in ()).throw(Crash) if i == 3 else orig(self, i, rec))
    with pytest.raises(Crash):
        mk("run")
    monkeypatch.setattr(pr.ShardedOutput, "_write_receipt", orig)
    m = mk("run")
    assert m["skipped"] == ref["skipped"] and m["tokens"] == ref["tokens"] and m["rows_scanned"] == 40 and m["pairs"] == ref["pairs"] == 30


def test_a_finished_run_is_returned_not_redone_and_a_different_run_is_refused(tmp_path):
    m1 = convert(tmp_path, 10, out="x")
    before = shard_files(tmp_path / "x")
    assert convert(tmp_path, 10, out="x") == m1 and shard_files(tmp_path / "x") == before
    with pytest.raises(pr.PreferenceRecordError, match="different run"):
        convert(tmp_path, 10, out="x", max_len=999)


def test_a_committed_shard_that_no_longer_matches_its_receipt_stops_the_run(tmp_path):
    convert(tmp_path, 20, out="x")
    (tmp_path / "x" / "manifest.json").unlink()
    p = tmp_path / "x" / "shard-00001.jsonl"
    p.write_bytes(p.read_bytes()[:-5])
    with pytest.raises(pr.PreferenceRecordError, match="does not match its receipt"):
        convert(tmp_path, 20, out="x")


def test_a_tampered_shard_is_caught_by_the_reader(tmp_path):
    convert(tmp_path, 10, out="x")
    p = tmp_path / "x" / "shard-00000.jsonl"
    p.write_bytes(p.read_bytes().replace(b"/0\"", b"/9\"", 1))
    with pytest.raises(pr.PreferenceRecordError):
        list(pr.iter_shard_records(tmp_path / "x"))


# ------------------------------------------------------------------ memory
def peak_for(tmp_path, n, out):
    tracemalloc.start()
    cp.convert_to_shards(SET, lambda: rows(n), stub(), tmp_path / out, effort="4k", max_len=4096, revision=REV, no_heldout_registry=True, max_pairs=50, max_bytes=1 << 30)
    assert sum(1 for _ in pr.iter_shard_records(tmp_path / out)) == n
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak


def test_memory_peak_is_bounded_and_does_not_grow_with_pair_count(tmp_path):
    small, big = peak_for(tmp_path, 400, "a"), peak_for(tmp_path, 3200, "b")  # 8 parts against 64 parts
    bound = 6 << 20
    assert small < bound and big < bound, (small, big)
    assert big < small * 1.5, (small, big)


# ------------------------------------------------------------------ arguments, pins, network
def table(tmp):
    t = tmp / "t.md"
    t.write_text("## x\n### Stage 2: Preference optimization and RLVR\n| Set | Source | Language | Generator | Licence | Decision |\n|---|---|---|---|---|---|\n"
                 f"| {SET} | [{HUB}](https://x) | English | none | apache-2.0 | allowed |\n### Next\n", encoding="utf-8")
    return t


class Env:
    """A stub native module, an encoder file with a known sha, a local input with its receipt, a source lock, and a spy on every data and network entry."""

    def __init__(self, tmp, monkeypatch, enc_bytes=b"encoder-v1"):
        self.tmp = tmp
        self.enc = tmp / "enc"
        self.enc.write_bytes(enc_bytes)
        self.esha = hashlib.sha256(enc_bytes).hexdigest()
        self.inp = tmp / "rows.jsonl"
        self.inp.write_text("".join(json.dumps(r) + "\n" for r in rows(9)), encoding="utf-8")
        self.rc = tmp / "rows.receipt.json"
        self.rc.write_text(json.dumps({"dataset": HUB, "revision": REV, "files": [{"path": "data/rows.jsonl", "size": self.inp.stat().st_size,
                                                                                    "sha256": hashlib.sha256(self.inp.read_bytes()).hexdigest()}]}))
        self.lock = tmp / "lock.json"
        self.lock.write_text(json.dumps({"datasets": {HUB: {"sha": "3" * 40}}}))
        self.touched = []
        esha = self.esha

        class FakeNative:
            class NativeCodec:
                @staticmethod
                def from_dirs(d, e, expect_sha=None):
                    c = stub(hashlib.sha256(Path(e).read_bytes()).hexdigest())
                    c.provenance["dictionary_sha256"] = expect_sha or DSHA
                    return c
        monkeypatch.setattr(cp.convert, "_native", lambda: FakeNative)
        for owner, name in ((cp, "read_rows_any"), (cp, "hub_rows"), (cp.convert, "hf_file_rows")):
            monkeypatch.setattr(owner, name, self._spy(getattr(owner, name), name), raising=True)
        monkeypatch.setattr(cp.convert, "_native", self._spy_native(FakeNative), raising=True)

    def _spy(self, fn, name):
        def f(*a, **k):
            self.touched.append(name)
            return fn(*a, **k)
        return f

    def _spy_native(self, native_mod):
        def f():
            self.touched.append("codec")
            return native_mod
        return f

    def args(self, *more, local=True):
        base = ["--set", SET, "--dictionary-dir", str(self.tmp), "--encoder", str(self.enc), "--expect-dictionary-sha", DSHA, "--expect-encoder-sha", self.esha,
                "--max-len", "4096", "--out-dir", str(self.tmp / "o"), "--licence-table", str(table(self.tmp)), "--shard-pairs", "4",
                "--no-heldout-registry"]
        src = ["--input", str(self.inp), "--acquisition-receipt", str(self.rc)] if local else ["--hf-file", "9", "--source-lock", str(self.lock)]
        return [*base, *src, *more]


@pytest.mark.parametrize("extra,local,msg", [
    (["--revision", "1" * 40], True, "--revision is not accepted"),
    (["--revision", "1" * 40], False, "--revision is not accepted"),
    (["--source-lock", "x"], True, "belong to Hub mode"),
    (["--file-spec", "a"], True, "belong to Hub mode"),
    (["--hf-offset", "5"], True, "belong to Hub mode"),
    (["--acquisition-receipt", "x"], False, "belongs to local"),
])
def test_conflicting_arguments_are_refused_before_any_io(tmp_path, monkeypatch, extra, local, msg):
    env = Env(tmp_path, monkeypatch)
    args = env.args(*extra, local=local)
    if extra[0] in ("--source-lock", "--acquisition-receipt"):  # the same flag appears twice: the last one wins in argparse, so drop the first
        args = [a for a in env.args(local=local)]
        args += extra
    with pytest.raises(SystemExit, match=msg):
        cp.main(args)
    assert env.touched == [] and not (tmp_path / "o").exists()


def test_missing_receipt_lock_or_pins_are_refused_before_any_io(tmp_path, monkeypatch):
    env = Env(tmp_path, monkeypatch)
    a = env.args()
    i = a.index("--acquisition-receipt")
    with pytest.raises(SystemExit, match="needs --acquisition-receipt"):
        cp.main(a[:i] + a[i + 2:])
    b = env.args(local=False)
    i = b.index("--source-lock")
    with pytest.raises(SystemExit, match="needs --source-lock"):
        cp.main(b[:i] + b[i + 2:])
    c = env.args()
    i = c.index("--expect-encoder-sha")
    with pytest.raises(SystemExit, match="both required"):
        cp.main(c[:i] + c[i + 2:])
    d = env.args()
    d[d.index("--expect-dictionary-sha") + 1] = "nothex"
    with pytest.raises(SystemExit, match="64 lowercase hex"):
        cp.main(d)
    assert env.touched == []


def test_a_changed_encoder_sha_is_refused_before_tokenizing(tmp_path, monkeypatch):
    env = Env(tmp_path, monkeypatch)
    env.enc.write_bytes(b"encoder-v2")  # not the pinned binary
    with pytest.raises(SystemExit, match="encoder sha256"):
        cp.main(env.args())
    assert "read_rows_any" not in env.touched and not (tmp_path / "o").exists()


def test_a_changed_dictionary_sha_is_refused(tmp_path, monkeypatch):
    env = Env(tmp_path, monkeypatch)
    monkeypatch.setattr(cp.convert, "_native", lambda: type("N", (), {"NativeCodec": type("C", (), {"from_dirs": staticmethod(lambda d, e, expect_sha=None: stub(env.esha))})}))
    a = env.args()
    a[a.index("--expect-dictionary-sha") + 1] = "9" * 64  # the codec reports DSHA
    with pytest.raises(SystemExit, match="differs from the pinned"):
        cp.main(a)
    assert not (tmp_path / "o").exists()


def test_a_local_file_that_differs_from_the_receipt_is_refused(tmp_path, monkeypatch):
    env = Env(tmp_path, monkeypatch)
    env.inp.write_text(env.inp.read_text() + "\n")
    with pytest.raises(SystemExit, match="differs from the acquisition receipt"):
        cp.main(env.args())
    assert "read_rows_any" not in env.touched


def test_local_mode_converts_without_touching_the_network_and_records_the_hashes(tmp_path, monkeypatch):
    env = Env(tmp_path, monkeypatch)

    def no_net(*a, **k):
        raise AssertionError("network used in local mode")
    monkeypatch.setattr(urllib.request, "urlopen", no_net)
    monkeypatch.setattr(socket.socket, "connect", no_net)
    monkeypatch.setattr(cp, "hub_rows", no_net)
    monkeypatch.setattr(cp.convert, "hf_file_rows", no_net)
    cp.main(env.args())
    m = pr.read_manifest(tmp_path / "o")
    assert m["pairs"] == 9 and len(m["shards"]) == 3 and m["revision"] == REV
    assert m["source_identity"]["mode"] == "local" and m["source_identity"]["files"][0]["sha256"] == hashlib.sha256(env.inp.read_bytes()).hexdigest()
    assert m["source_identity"]["acquisition_receipt_sha256"] == hashlib.sha256(env.rc.read_bytes()).hexdigest()
    assert m["config_sha256"] and m["codec"]["encoder_sha256"] == env.esha and m["codec"]["dictionary_sha256"] == DSHA
    assert m["provenance_revision" if False else "revision"] == REV
    assert {r["provenance"]["revision"] for r in pr.iter_shard_records(tmp_path / "o")} == {REV}


def test_hub_mode_takes_its_only_revision_from_the_source_lock(tmp_path, monkeypatch):
    env = Env(tmp_path, monkeypatch)
    seen = {}

    def fake_hub_rows(hub, spec, offset, n):
        seen["rev"] = cp.convert.hub_revision(hub)
        seen["revisions"] = dict(cp.convert.REVISIONS)
        return rows(9)
    monkeypatch.setattr(cp, "hub_rows", fake_hub_rows)
    cp.main(env.args(local=False))
    m = pr.read_manifest(tmp_path / "o")
    assert seen["rev"] == "3" * 40 and seen["revisions"] == {HUB: "3" * 40}
    assert m["revision"] == "3" * 40 and m["source_identity"]["mode"] == "hub" and m["source_identity"]["source_lock_sha256"] == hashlib.sha256(env.lock.read_bytes()).hexdigest()
    assert {r["provenance"]["revision"] for r in pr.iter_shard_records(tmp_path / "o")} == {"3" * 40}


def test_file_spec_outside_the_lock_file_list_is_refused(tmp_path, monkeypatch):
    env = Env(tmp_path, monkeypatch)
    env.lock.write_text(json.dumps({"datasets": {HUB: {"sha": "3" * 40, "files": [{"path": "data/ok.parquet", "size": 1, "sha256": "a" * 64}]}}}))
    with pytest.raises(SystemExit, match="does not list"):
        cp.main(env.args("--file-spec", "data/other.parquet", local=False))
    assert "hub_rows" not in env.touched


def test_the_heldout_gate_is_part_of_the_run_identity_and_drops_registered_pairs(tmp_path):
    """Team 10 review of #2129: the shard route takes the SFT route's held-out gate. A folder made under one registry is refused under another."""
    with pytest.raises(ValueError, match="heldout family registry"):
        cp.convert_to_shards(SET, lambda: rows(3), stub(), tmp_path / "none", effort="4k", max_len=4096, revision=REV)
    key = cp.convert.problem_family_keys_of([U("question number 1")])[0]
    m = cp.convert_to_shards(SET, lambda: rows(5), stub(), tmp_path / "o", effort="4k", max_len=4096, revision=REV, max_pairs=2, heldout_families=[key],
                             heldout_registry_sha256="f" * 64)
    recs = list(pr.iter_shard_records(tmp_path / "o"))
    assert m["pairs"] == 4 == len(recs) and m["skipped"] == {cp.convert.HELDOUT_FAMILY_REASON: 1}
    assert m["heldout_registry"]["keys"] == 1 and m["heldout_registry"]["excluded"] == 1 and m["heldout_registry"]["registry_sha256"] == "f" * 64
    with pytest.raises(pr.PreferenceRecordError, match="different run"):
        cp.convert_to_shards(SET, lambda: rows(5), stub(), tmp_path / "o", effort="4k", max_len=4096, revision=REV, max_pairs=2, no_heldout_registry=True)
