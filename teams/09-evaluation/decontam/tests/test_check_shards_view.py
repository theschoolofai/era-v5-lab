"""Tests for check_shards.py --view: the shards of a synced store or frozen view (G9).

    pytest teams/09-evaluation/decontam/tests/test_check_shards_view.py -q

The store is built the way Data A's own tests build one: real shard-v1 files (test_decode_shard.write_shard, with its
toy tokenizer) under out/<part>/, and done/<part>.json listing every file (key, bytes, sha256), the marker that
test_frozen_store_view.write_part writes. Data A's attempt_layout.to_attempt_layout then moves each part to
out/<part>/<attempt>/ and puts a stale attempt next to it (a flipped payload byte, and a file only that attempt
wrote). Frozen views are made with Data A's frozen_store_view.freeze. Where os.symlink is not allowed (Windows
without Developer Mode), freeze's one symlink (view/out to the store's out/) is replaced by a copy of out/ made at the
freeze; the done markers still decide what is read. check_one is a stub where no decode is needed. One test runs
decode_shard's own checks, and the real decontam_check.py and canary_scan.py, on the files the run gives them.
"""

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("tokenizers")

import check_shards as cs  # noqa: E402
import test_check_shards as tcs  # noqa: E402  (result, fake_set)
import test_decode_shard as tds  # noqa: E402  (write_shard and the toy tokenizer)

sys.path.insert(0, str(Path(cs.__file__).resolve().parents[2] / "01-data-a" / "shards" / "tests"))
import attempt_layout as al  # noqa: E402  (Data A's attempt layout with stale attempts)

fsv = cs.view_tools()
sl = fsv.sl
A = {"pk-a-train-000064": tds.DOCS, "pk-a-validation-000065": {"v1": "foo bar"}}
B = {"pk-b-train-000128": {"b1": "hello world foo bar baz qux quux", "b2": "quux", "b3": "foo foo foo"}}
C = {"pk-c-train-000192": {"c1": "bar baz"}}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def commit(store, pid, shards, tok, attempt=None):
    """One part: its shard files (and the writer's cleaning_pipeline.json) under out/<pid>/, or out/<pid>/<attempt>/,
    and done/<pid>.json listing every file with its byte count and sha256."""
    folder = Path(store) / "out" / pid / (attempt or "")
    folder.mkdir(parents=True)
    for shard_id, docs in shards.items():
        tds.write_shard(folder, tok, docs=docs, shard_id=shard_id)
    (folder / "cleaning_pipeline.json").write_text("{}")
    write_marker(store, pid, folder)


def write_marker(store, pid, folder):
    prefix = Path(folder).relative_to(store).as_posix()
    outs = [{"key": f"{prefix}/{p.name}", "bytes": p.stat().st_size, "sha256": _sha(p)}
            for p in sorted(Path(folder).iterdir()) if p.is_file()]
    (Path(store) / "done").mkdir(exist_ok=True)
    (Path(store) / "done" / f"{pid}.json").write_text(json.dumps({"part": pid, "outputs": outs}))


@pytest.fixture
def tok(tmp_path):
    return tds._toy(tmp_path)


@pytest.fixture
def store(tmp_path, tok):
    """Two committed parts in the attempt layout, each with a stale attempt next to it."""
    s = tmp_path / "store"
    commit(s, "pk-a--p0", A, tok)
    commit(s, "pk-b--p0", B, tok)
    al.to_attempt_layout(s, with_orphans=True)
    assert al.orphan_dirs(s)
    return s


@pytest.fixture
def freeze(tmp_path, monkeypatch):
    probe = tmp_path / "symlink-probe"
    try:
        os.symlink(tmp_path, probe, target_is_directory=True)
        probe.unlink()
    except OSError:  # no symlinks here: the view gets a copy of out/ made at the freeze
        monkeypatch.setattr(fsv.os, "symlink", lambda src, dst, target_is_directory=False: shutil.copytree(src, dst))
    return lambda s, view: fsv.freeze(s, view)


def decoded(a, shard_id, tok_sha, **changes):
    """A stub decode's result for the manifest on disk where the run reads it: its payload_sha256, and the sha256 of
    its bytes (manifest_sha256, what decode_shard.py reports). changes: fields to report instead (None: left out)."""
    raw = (a.shard_dirs[shard_id] / f"{shard_id}.json").read_bytes()
    r = tcs.result(shard_id, sha=json.loads(raw)["payload_sha256"])
    r.update(tokenizer_sha256=tok_sha, manifest_sha256=hashlib.sha256(raw).hexdigest())
    r.update(changes)
    return {k: v for k, v in r.items() if v is not None}


@pytest.fixture
def seen(monkeypatch):
    """check_one replaced by a stub: {shard_id: the .bin path the run gave it}."""
    calls = {}

    def fake(shard_id, a, tok_sha, pool):
        calls[shard_id] = a.shard_dirs[shard_id] / f"{shard_id}.bin"
        return decoded(a, shard_id, tok_sha)

    monkeypatch.setattr(cs, "check_one", fake)
    return calls


def run_view(tmp_path, view, tok, work="w", *extra, fingerprints=None):
    return cs.main(["--view", str(view), "--tokenizer", str(tok), "--work", str(tmp_path / work), "--jobs", "2",
                    "--fingerprints", str(fingerprints or tcs.fake_set(tmp_path)), *extra])


def refused(tmp_path, view, tok, capsys, *extra):
    """Run --view and return stderr; the run must stop with a usage error before the work folder is made."""
    with pytest.raises(SystemExit) as e:
        run_view(tmp_path, view, tok, "refused", *extra)
    assert e.value.code == 2 and not (tmp_path / "refused").exists()
    return capsys.readouterr().err


def result_of(tmp_path, shard_id, work="w"):
    return json.loads((tmp_path / work / "results" / f"{shard_id}.json").read_text())


# ---- what is read ----
def test_only_the_committed_shards_are_checked_never_a_stale_attempt(tmp_path, store, tok, seen, capsys):
    assert run_view(tmp_path, store, tok) == 0
    assert sorted(seen) == sorted([*A, *B])                     # train and validation shards, of both parts
    for path in seen.values():
        assert path.parent.name == al.ATTEMPT and path.is_file()  # never the stale attempt next to it
    assert result_of(tmp_path, "pk-b-train-000128")["store_key"] == f"out/pk-b--p0/{al.ATTEMPT}/pk-b-train-000128.bin"
    out = capsys.readouterr()
    assert f"2 parts, store catalog sha256 `{sl.committed_catalog_sha256(store)}`" in out.out
    assert "(a live store, not a frozen view)" in out.out and "is a live store" in out.err


def test_the_biggest_shard_is_listed_first(store):
    ids, dirs, keys, shas, info = cs.find_view_shards(store)
    sizes = {s: (dirs[s] / f"{s}.bin").stat().st_size for s in ids}
    assert ids == sorted(sizes, key=lambda s: (-sizes[s], s)) and len(set(sizes.values())) > 1
    assert info["parts"] == 2 and info["frozen_at"] is None
    assert shas == {s: _sha(dirs[s] / f"{s}.json") for s in ids}   # the manifest sha256 each done marker lists


def test_the_committed_files_pass_the_real_decode_and_checks(tmp_path, store, tok, monkeypatch):
    """Only the decode step is replaced (a real one needs the frozen tokenizer): it runs decode_shard's own checks
    with the toy tokenizer on the .bin the run gives it. decontam_check.py and canary_scan.py run as they are. The
    stale attempt's .bin (a flipped byte) fails the same checks, so reading it would fail the run."""
    import decode_shard as ds
    import fpset

    fp_dir = tmp_path / "set"
    fpset.write_benchmark(fp_dir, "bench", [("bench:test:0", {"prose": [
        "the old stone bridge over the quiet river was built by farmers who carried every rock from the hills"]})],
        {"prose": 13, "code": 20}, {"name": "Bench", "tags": ["english"]})
    fpset.write_index(fp_dir)
    toy, toy_sha = ds.load_tokenizer(tok, any_tokenizer=True)
    real_run, decoded = cs.run, []

    def run(cmd):
        if not cmd[1].endswith("decode_shard.py"):
            return real_run(cmd)
        bin_path, out = Path(cmd[2]), Path(cmd[cmd.index("--out") + 1])
        table = ds.decode_shard(bin_path, toy, toy_sha, eos_id=tds.EOS, special_from=tds.SPECIAL)
        path = out / f"{bin_path.name[:-len('.bin')]}.text.parquet"
        pq.write_table(table, path)
        decoded.append(bin_path)
        return 0, json.dumps({"out": str(path), "payload_sha256": table.column("payload_sha256")[0].as_py(),
                              "manifest_sha256": table.column("manifest_sha256")[0].as_py(),
                              "docs": table.num_rows, "tokens": int(sum(table.column("n_tokens").to_pylist())),
                              "dataset_version": "test", "split": table.column("split")[0].as_py()}), ""

    monkeypatch.setattr(cs, "run", run)
    assert run_view(tmp_path, store, tok, fingerprints=fp_dir) == 0
    assert sorted(p.name for p in decoded) == sorted(f"{s}.bin" for s in [*A, *B])
    r = result_of(tmp_path, "pk-a-train-000064")
    assert r["docs"] == len(tds.DOCS) and r["flagged"] == 0 and r["canary_hits"] == 0
    stale = store / "out" / "pk-a--p0" / al.STALE / "pk-a-train-000064.bin"
    with pytest.raises(ds.ShardError):
        ds.decode_shard(stale, toy, toy_sha, eos_id=tds.EOS, special_from=tds.SPECIAL)


def test_a_store_in_the_legacy_layout_is_read(tmp_path, tok, seen):
    s = tmp_path / "legacy"
    commit(s, "pk-b--p0", B, tok)
    assert run_view(tmp_path, s, tok) == 0
    assert list(seen) == ["pk-b-train-000128"]
    assert result_of(tmp_path, "pk-b-train-000128")["store_key"] == "out/pk-b--p0/pk-b-train-000128.bin"


def test_a_frozen_view_checks_only_its_parts(tmp_path, store, tok, seen, freeze, capsys):
    record = freeze(store, tmp_path / "view")
    commit(store, "pk-c--p0", C, tok, attempt=al.ATTEMPT)    # commits after the freeze: in the store, not the view
    assert run_view(tmp_path, tmp_path / "view", tok) == 0
    assert sorted(seen) == sorted([*A, *B])
    out = capsys.readouterr()
    assert f"store catalog sha256 `{record['store_catalog_sha256']}`, frozen at {record['frozen_at']}" in out.out
    assert "live store" not in out.err
    seen.clear()
    assert run_view(tmp_path, store, tok, "w-store") == 0       # the live store has the new part
    assert sorted(seen) == sorted([*A, *B, *C])


# ---- what is refused, before anything is decoded ----
def test_a_view_changed_after_its_freeze_is_refused(tmp_path, store, tok, seen, freeze, capsys):
    freeze(store, tmp_path / "view")
    marker = tmp_path / "view" / "done" / "pk-a--p0.json"
    marker.write_text(marker.read_text() + "\n")               # the same outputs, not the frozen bytes
    err = refused(tmp_path, tmp_path / "view", tok, capsys)
    assert "the frozen view does not check" in err and "done markers differ from the freeze" in err and not seen


def test_a_marker_added_after_the_view_checks_is_refused(tmp_path, store, tok, seen, freeze, capsys, monkeypatch):
    """A part committed into the view after frozen_store_view.check passes, before the listing: the catalog listed
    is not the one FROZEN.json records, so the run stops (it would print the new catalog next to the old frozen_at)."""
    view = tmp_path / "view"
    freeze(store, view)
    real = fsv.check

    def check_then_commit(v, notes=None):
        problems = real(v, notes)
        if not (Path(v) / "done" / "pk-c--p0.json").exists():
            commit(v, "pk-c--p0", C, tok, attempt=al.ATTEMPT)    # a marker added right after the check
        return problems

    monkeypatch.setattr(fsv, "check", check_then_commit)
    err = refused(tmp_path, view, tok, capsys)
    assert "is not the one FROZEN.json records" in err and not seen


def test_a_frozen_record_swapped_during_the_check_is_refused(tmp_path, store, tok, seen, freeze, capsys, monkeypatch):
    """FROZEN.json rewritten after the tool read it: its frozen_at and pins would be printed without being checked."""
    view = tmp_path / "view"
    freeze(store, view)
    real = fsv.check

    def check_then_swap(v, notes=None):
        problems = real(v, notes)
        rec = Path(v) / "FROZEN.json"
        r = json.loads(rec.read_text(encoding="utf-8"))
        r["frozen_at"] = "2000-01-01T00:00:00+00:00"
        rec.write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8")
        return problems

    monkeypatch.setattr(fsv, "check", check_then_swap)
    err = refused(tmp_path, view, tok, capsys)
    assert "FROZEN.json changed while the view was checked and listed" in err and not seen


CHANGED = "pk-b-train-000128"


def changed_bytes(manifest):
    """The manifest with another payload_sha256 at the same size (one-line JSON, so still valid)."""
    text = manifest.read_text()
    return text.replace(json.loads(text)["payload_sha256"], "0" * 64).encode()


def change_after_listing(monkeypatch):
    """find_view_shards wrapped: right after it returns, CHANGED's manifest gets other bytes of the same size, in the
    folder the run reads (the view's own copy of out/ where there are no symlinks)."""
    real = cs.find_view_shards

    def listing_then_change(view):
        found = real(view)
        manifest = found[1][CHANGED] / f"{CHANGED}.json"       # found[1]: {shard_id: folder}
        new = changed_bytes(manifest)
        assert len(new) == manifest.stat().st_size
        manifest.write_bytes(new)
        return found

    monkeypatch.setattr(cs, "find_view_shards", listing_then_change)


def view_of(kind, tmp_path, store, freeze):
    if kind == "live":
        return store
    freeze(store, tmp_path / "view")
    return tmp_path / "view"


@pytest.mark.parametrize("kind", ["live", "frozen"])
def test_a_manifest_changed_after_the_listing_fails_the_shard(kind, tmp_path, store, tok, seen, freeze, capsys,
                                                              monkeypatch):
    """A same-size manifest change after the listing, before the shard's task: the shard fails (exit 1) and no result
    records the changed manifest. The other shards are checked."""
    view = view_of(kind, tmp_path, store, freeze)
    change_after_listing(monkeypatch)
    assert run_view(tmp_path, view, tok) == 1
    err = capsys.readouterr().err
    assert f"{CHANGED}: FAILED: {CHANGED}.json is not the manifest the done marker lists" in err
    assert CHANGED not in seen and sorted(seen) == sorted(set(A) | set(B) - {CHANGED})
    assert not (tmp_path / "w" / "results" / f"{CHANGED}.json").exists()


@pytest.mark.parametrize("kind", ["live", "frozen"])
def test_a_resume_keeps_no_result_made_from_another_manifest(kind, tmp_path, store, tok, seen, freeze, capsys,
                                                             monkeypatch):
    """An earlier result made from other manifest bytes (the ones on disk now, changed after the listing) is not
    kept: it is checked again, and fails, because the manifest is not the one the done marker lists."""
    view = view_of(kind, tmp_path, store, freeze)
    assert run_view(tmp_path, view, tok) == 0
    seen.clear()
    dirs = cs.find_view_shards(view)[1]
    rp = tmp_path / "w" / "results" / f"{CHANGED}.json"
    r = json.loads(rp.read_text())
    r["manifest_sha256"] = hashlib.sha256(changed_bytes(dirs[CHANGED] / f"{CHANGED}.json")).hexdigest()
    rp.write_text(json.dumps(r))                               # as a run that read the changed manifest wrote it
    change_after_listing(monkeypatch)
    capsys.readouterr()
    assert run_view(tmp_path, view, tok) == 1
    err = capsys.readouterr().err
    assert f"{CHANGED}: result kept" not in err
    assert f"{CHANGED}: FAILED: {CHANGED}.json is not the manifest the done marker lists" in err and seen == {}


def index_changed_and_back(monkeypatch):
    """CHANGED's decode checks a manifest whose index_sha256 was changed during the decode (and changed back before
    the check ends): the same payload_sha256, other manifest bytes. Returns {"sha": the manifest_sha256 reported}."""
    real, reported = cs.check_one, {}

    def check_one(shard_id, a, tok_sha, pool):
        if shard_id != CHANGED:
            return real(shard_id, a, tok_sha, pool)
        m = json.loads((a.shard_dirs[shard_id] / f"{shard_id}.json").read_text())
        m["index_sha256"] = "0" * 64
        reported["sha"] = hashlib.sha256(json.dumps(m).encode()).hexdigest()
        return decoded(a, shard_id, tok_sha, manifest_sha256=reported["sha"])

    monkeypatch.setattr(cs, "check_one", check_one)
    return reported


@pytest.mark.parametrize("kind", ["live", "frozen"])
def test_a_decode_against_another_manifest_fails_the_shard(kind, tmp_path, store, tok, seen, freeze, capsys,
                                                           monkeypatch):
    """decode_shard.py reads the manifest itself. A manifest whose index_sha256 is changed during the decode and
    changed back has the committed payload_sha256 but other bytes: the decode reports their sha256, and the shard
    fails (exit 1, no result). The other shards are checked."""
    view = view_of(kind, tmp_path, store, freeze)
    committed = cs.find_view_shards(view)[3][CHANGED]
    reported = index_changed_and_back(monkeypatch)
    assert run_view(tmp_path, view, tok) == 1
    assert reported["sha"] != committed
    assert (f"{CHANGED}: FAILED: {CHANGED}: the decode checked manifest sha256 {reported['sha'][:12]}..., not the "
            f"manifest this check read ({committed[:12]}...)") in capsys.readouterr().err
    assert not (tmp_path / "w" / "results" / f"{CHANGED}.json").exists()
    assert sorted(seen) == sorted(set(A) | set(B) - {CHANGED})


def test_a_decode_that_reports_no_manifest_sha256_fails_the_shard(tmp_path, tok, monkeypatch, capsys):
    """A decode summary without manifest_sha256 (an older decode_shard.py) does not bind the check: the shard fails."""
    s = tmp_path / "s"
    commit(s, "pk-b--p0", B, tok)
    monkeypatch.setattr(cs, "check_one",
                        lambda shard_id, a, tok_sha, pool: decoded(a, shard_id, tok_sha, manifest_sha256=None))
    assert run_view(tmp_path, s, tok) == 1
    assert (f"{CHANGED}: FAILED: {CHANGED}: the decode checked manifest sha256 None..., not the manifest this check "
            "read") in capsys.readouterr().err
    assert not (tmp_path / "w" / "results" / f"{CHANGED}.json").exists()


def test_a_listed_file_with_another_size_is_refused(tmp_path, store, tok, seen, capsys):
    idx = store / "out" / "pk-b--p0" / al.ATTEMPT / "pk-b-train-000128.idx.npy"
    idx.write_bytes(idx.read_bytes() + b"\0")
    assert "the done marker says" in refused(tmp_path, store, tok, capsys) and not seen


def test_a_marker_without_outputs_is_refused(tmp_path, store, tok, seen, capsys):
    (store / "done" / "pk-b--p0.json").write_text(json.dumps({"part": "pk-b--p0", "outputs": []}))
    assert "lists no outputs" in refused(tmp_path, store, tok, capsys) and not seen


def test_a_docs_file_the_marker_does_not_list_is_refused(tmp_path, store, tok, seen, capsys):
    marker = store / "done" / "pk-b--p0.json"
    m = json.loads(marker.read_text())
    m["outputs"] = [o for o in m["outputs"] if not o["key"].endswith(".docs.parquet")]
    marker.write_text(json.dumps(m))
    assert "pk-b-train-000128.docs.parquet is not listed by the done marker" in refused(tmp_path, store, tok, capsys)
    assert not seen


def test_a_docs_file_that_is_not_the_manifests_is_refused(tmp_path, tok, seen, capsys):
    """The marker lists docs.parquet at its size and sha256, but the manifest names another docs file: the sizes all
    check, so only the sha256 comparison finds it."""
    s = tmp_path / "s"
    commit(s, "pk-b--p0", B, tok)
    docs = s / "out" / "pk-b--p0" / "pk-b-train-000128.docs.parquet"
    pq.write_table(pa.table({"doc_id": ["x1", "x2", "x3"], "n_tokens": [8, 2, 4]}), docs)
    write_marker(s, "pk-b--p0", docs.parent)
    err = refused(tmp_path, s, tok, capsys)
    assert "the done marker's sha256 is not the manifest's sample_metadata_sha256" in err and not seen


def store_with_manifest(tmp_path, tok, change):
    """A one-part store (B) whose manifest change(manifest, folder) rewrote, its done marker written again after."""
    s = tmp_path / "s"
    commit(s, "pk-b--p0", B, tok)
    folder = s / "out" / "pk-b--p0"
    mpath = folder / "pk-b-train-000128.json"
    m = json.loads(mpath.read_text())
    change(m, folder)
    mpath.write_text(json.dumps(m))
    write_marker(s, "pk-b--p0", folder)
    return s


@pytest.mark.parametrize("ext,uri_field", [(".bin", "payload_uri"), (".idx.npy", "index_uri"),
                                           (".docs.parquet", "sample_metadata_uri")])
def test_a_manifest_that_names_its_files_otherwise_is_refused_for_that_reason(tmp_path, tok, seen, capsys, ext,
                                                                              uri_field):
    """Soma's repro: the file renamed to other<ext>, the manifest naming it, the marker listing it. The loader reads it
    (committed_manifests accepts it), but decode_shard.py reads <shard_id><ext>: refused, with that as the reason."""
    def rename(m, folder):
        (folder / f"pk-b-train-000128{ext}").rename(folder / f"other{ext}")
        m[uri_field] = f"other{ext}"

    s = store_with_manifest(tmp_path, tok, rename)
    sl.committed_manifests(s, sl.is_shard_manifest)  # the loader's own listing accepts the store
    err = refused(tmp_path, s, tok, capsys)
    assert f"its {uri_field} is 'other{ext}'" in err and "decode_shard.py reads a shard by the writer's names" in err
    assert "not listed by the done marker" not in err and not seen


def test_a_manifest_without_an_index_uri_is_refused_before_any_decode(tmp_path, tok, seen, capsys):
    """The loader falls back to <shard_id>.idx.npy, but decode_shard.py needs every *_uri: refused here, not after
    the work folder is made."""
    s = store_with_manifest(tmp_path, tok, lambda m, folder: m.pop("index_uri"))
    sl.committed_manifests(s, sl.is_shard_manifest)
    err = refused(tmp_path, s, tok, capsys)
    assert "its index_uri is None" in err and not seen


def test_a_store_whose_listing_crashes_is_refused(tmp_path, tok, seen, capsys):
    """An index_uri that is not a string makes store_layout raise TypeError, not StoreLayoutError: exit 2, no
    traceback."""
    s = store_with_manifest(tmp_path, tok, lambda m, folder: m.update(index_uri=5))
    err = refused(tmp_path, s, tok, capsys)
    assert "the store cannot be listed (TypeError" in err and not seen


def test_a_frozen_record_that_is_not_an_object_is_refused(tmp_path, store, tok, seen, freeze, capsys):
    freeze(store, tmp_path / "view")
    rec = tmp_path / "view" / "FROZEN.json"
    rec.write_text(json.dumps([json.loads(rec.read_text())]))
    err = refused(tmp_path, tmp_path / "view", tok, capsys)
    assert "FROZEN.json is not a JSON object" in err and not seen


def test_a_frozen_record_that_crashes_the_view_check_is_refused(tmp_path, store, tok, seen, freeze, capsys):
    """markers_sha256 as a list of the part ids: frozen_store_view.check indexes it by part id (TypeError)."""
    freeze(store, tmp_path / "view")
    rec = tmp_path / "view" / "FROZEN.json"
    r = json.loads(rec.read_text())
    r["markers_sha256"] = sorted(r["markers_sha256"])
    rec.write_text(json.dumps(r))
    err = refused(tmp_path, tmp_path / "view", tok, capsys)
    assert "the frozen view cannot be checked (TypeError" in err and not seen


def test_a_part_that_commits_while_the_store_is_listed_is_refused(tmp_path, store, tok, seen, capsys, monkeypatch):
    """A part that commits between store_layout's reads would be in the printed catalog and not checked: the
    catalog is read before and after the listing, and the run stops."""
    real = sl.committed_manifests

    def committing(view, is_manifest):
        found = real(view, is_manifest)
        if not (Path(view) / "done" / "pk-c--p0.json").exists():
            commit(view, "pk-c--p0", C, tok, attempt=al.ATTEMPT)   # the writer finishes a part right now
        return found

    monkeypatch.setattr(sl, "committed_manifests", committing)
    err = refused(tmp_path, store, tok, capsys)
    assert "the store changed while it was listed" in err and not seen
    monkeypatch.setattr(sl, "committed_manifests", real)
    assert run_view(tmp_path, store, tok) == 0                 # a quiet store: all three parts, one catalog
    assert sorted(seen) == sorted([*A, *B, *C])
    assert f"3 parts, store catalog sha256 `{sl.committed_catalog_sha256(store)}`" in capsys.readouterr().out


def test_a_shard_id_in_two_parts_is_refused(tmp_path, tok, seen, capsys):
    s = tmp_path / "s"
    commit(s, "pk-b--p0", B, tok)
    commit(s, "pk-b--p1", {"pk-b-train-000128": {"z": "foo"}}, tok)
    assert "pk-b-train-000128 is in two parts" in refused(tmp_path, s, tok, capsys) and not seen


# ---- --only, resume ----
def test_only_and_resume_in_a_store(tmp_path, tok, seen, capsys):
    s = tmp_path / "s"
    commit(s, "pk-a--p0", A, tok)
    commit(s, "pk-b--p0", B, tok)
    assert run_view(tmp_path, s, tok, "w", "--only", "pk-b-train-000128") == 0
    assert list(seen) == ["pk-b-train-000128"]
    seen.clear()
    r = result_of(tmp_path, "pk-b-train-000128")
    r["store_key"] = None                                      # as written by a folder run on the same shard
    (tmp_path / "w" / "results" / "pk-b-train-000128.json").write_text(json.dumps(r))
    assert run_view(tmp_path, s, tok, "w", "--only", "pk-b-train-000128") == 0
    assert seen == {} and "result kept" in capsys.readouterr().err
    assert result_of(tmp_path, "pk-b-train-000128")["store_key"] == "out/pk-b--p0/pk-b-train-000128.bin"
    # A new upload of the part (other docs, a new marker) is checked again.
    shutil.rmtree(s / "out" / "pk-b--p0")
    commit(s, "pk-b--p0", {"pk-b-train-000128": {"n1": "baz qux"}}, tok)
    assert run_view(tmp_path, s, tok, "w", "--only", "pk-b-train-000128") == 0
    assert list(seen) == ["pk-b-train-000128"]
    # A manifest changed without its marker is not a new upload: the store does not check.
    manifest = s / "out" / "pk-b--p0" / "pk-b-train-000128.json"
    m = json.loads(manifest.read_text())
    manifest.write_text(manifest.read_text().replace(m["payload_sha256"], "0" * 64))   # same size, other bytes
    assert "differs from the sha256 in the done marker" in refused(tmp_path, s, tok, capsys)


def test_only_in_a_store_says_it_is_a_partial_check(tmp_path, store, tok, seen, freeze, capsys):
    """--only checks some shards, not the store: the summary says so, and the store catalog and loader pins are
    labelled as the store's. A full run prints no such line."""
    assert run_view(tmp_path, store, tok, "w", "--only", "pk-b-train-000128") == 0
    out = capsys.readouterr()
    partial = "Partial check (--only): 1 of 3 shards committed in the store, not a release-wide check."
    assert partial in out.out and partial in out.err
    assert "store catalog sha256" in out.out and "(the store as listed: only the 1 shard(s) above were checked)" in out.out
    assert "Total of the selected shards: 1 shards" in out.out
    assert "checked 1 of 1 selected shard(s) (--only; 3 committed in the store)" in out.err
    record = freeze(store, tmp_path / "view")
    assert run_view(tmp_path, tmp_path / "view", tok, "wv", "--only", "pk-b-train-000128") == 0
    out = capsys.readouterr().out
    assert f"frozen at {record['frozen_at']} (the store as listed: only the 1 shard(s) above were checked)" in out
    assert run_view(tmp_path, store, tok, "w-all") == 0
    out = capsys.readouterr()
    assert "Partial check" not in out.out + out.err and "the store as listed" not in out.out
    assert "Total: 3 shards" in out.out and "checked 3 of 3 shard(s) in" in out.err


def test_resume_in_a_store_checks_again_a_bin_changed_at_the_same_size(tmp_path, store, tok, seen, capsys):
    """The listing checks sizes, not the .bin's bytes: a resume hashes the committed files, so a flipped byte in a
    committed .bin (marker and manifest unchanged) is not kept from the earlier result."""
    assert run_view(tmp_path, store, tok) == 0
    seen.clear()
    assert run_view(tmp_path, store, tok) == 0 and seen == {}  # nothing changed: every result kept
    b = store / "out" / "pk-b--p0" / al.ATTEMPT / "pk-b-train-000128.bin"
    data = bytearray(b.read_bytes())
    data[-1] ^= 1
    b.write_bytes(bytes(data))
    capsys.readouterr()
    run_view(tmp_path, store, tok)
    assert list(seen) == ["pk-b-train-000128"]                 # only the changed shard, read from the same key
    assert "not the one the earlier result checked" in capsys.readouterr().err
    assert result_of(tmp_path, "pk-b-train-000128")["store_key"] == f"out/pk-b--p0/{al.ATTEMPT}/pk-b-train-000128.bin"


# ---- usage ----
def test_a_folder_or_a_view_not_both_and_not_neither(tmp_path, store, tok):
    fp = ["--fingerprints", str(tcs.fake_set(tmp_path))]
    for argv in (["--tokenizer", str(tok), "--work", str(tmp_path / "w"), *fp],
                 [str(store), "--view", str(store), "--tokenizer", str(tok), "--work", str(tmp_path / "w"), *fp]):
        with pytest.raises(SystemExit) as e:
            cs.main(argv)
        assert e.value.code == 2


def test_a_store_given_as_the_folder_says_to_use_view(tmp_path, store, tok, capsys):
    with pytest.raises(SystemExit) as e:
        cs.main([str(store), "--tokenizer", str(tok), "--work", str(tmp_path / "w"),
                 "--fingerprints", str(tcs.fake_set(tmp_path))])
    err = capsys.readouterr().err
    assert e.value.code == 2 and "no shards to check" in err and f"use --view {store}" in err


def test_view_refuses_a_folder_that_is_not_a_store(tmp_path, store, tok, capsys):
    (tmp_path / "plain").mkdir()
    assert "is not a store or a frozen view" in refused(tmp_path, tmp_path / "plain", tok, capsys)
    raw = tmp_path / "raw"                                     # out/<part>/<attempt>/ and no done/ markers
    shutil.copytree(store / "out", raw / "out")
    assert "holds attempt folders" in refused(tmp_path, raw, tok, capsys)


def test_view_runs_as_a_script_in_isolated_mode(tmp_path, store, tok):
    """python -I leaves the script's folder out of sys.path: Data A's code is still found by its path."""
    import subprocess

    p = subprocess.run([sys.executable, "-I", str(Path(cs.__file__)), "--view", str(store), "--tokenizer", str(tok),
                        "--work", str(tmp_path / "w"), "--fingerprints", str(tcs.fake_set(tmp_path)), "--only", "none"],
                       capture_output=True, text=True)
    assert p.returncode == 2 and "not found: none" in p.stderr and "Traceback" not in p.stderr
