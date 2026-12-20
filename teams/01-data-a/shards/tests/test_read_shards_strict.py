"""read_shards_strict.py: a good shard passes; every broken invariant fails with a nonzero exit; an empty folder fails."""
import hashlib
import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import read_shards_strict as rs  # noqa: E402

D, EOS, V = rs.DICT, 130822, 1287967


def make(tmp, name="s-train-000000", docs=((5, 6, 7), (8, 1_287_966)), magic=rs.MAGIC, version=rs.VERSION, dict_hex=D, eos_last=True, bump_id=None, idx_ok=True, man_ok=True, raw_tokens=None, idx_override=None, doc_count=None, omit=()):
    toks, idx = [], [0]
    for d in docs:
        toks += list(d) + [EOS]
        idx.append(len(toks))
    if raw_tokens is not None:
        toks = list(raw_tokens)
    if not eos_last:
        toks = toks[:-1]
    if bump_id is not None:
        toks[0] = bump_id
    n = len(toks)
    head = np.zeros(rs.HEADER_INTS, dtype="<i4")
    head[0], head[1], head[2] = magic, version, n
    head[3:11] = np.frombuffer(bytes.fromhex(dict_hex), dtype="<i4")
    b = tmp / f"{name}.bin"
    b.write_bytes(head.tobytes() + np.array(toks, dtype="<u4").tobytes())
    ix = tmp / f"{name}.idx.npy"
    np.save(ix, idx_override if idx_override is not None else np.array(idx if idx_ok else idx[:-1], dtype=np.int64))
    man = {"dictionary_sha256": D, "payload_sha256": hashlib.sha256(b.read_bytes()).hexdigest(), "index_sha256": hashlib.sha256(ix.read_bytes()).hexdigest(), "token_count": n,
           "doc_count": toks.count(EOS) if doc_count is None else doc_count}
    for k in omit:
        man.pop(k)
    if not man_ok:
        man["payload_sha256"] = "0" * 64
    (tmp / f"{name}.json").write_text(json.dumps(man))
    return tmp


def code(tmp):
    return rs.main([str(tmp)])


def test_a_good_shard_passes(tmp_path):
    assert code(make(tmp_path)) == 0


def test_an_empty_folder_fails(tmp_path):
    assert code(tmp_path) == 1


@pytest.mark.parametrize("kw", [dict(magic=1), dict(version=1), dict(dict_hex="ab" * 32), dict(eos_last=False), dict(bump_id=V), dict(bump_id=1288000), dict(idx_ok=False), dict(man_ok=False)])
def test_each_broken_invariant_fails(tmp_path, kw):
    assert code(make(tmp_path, **kw)) == 1


def test_id_just_below_the_dictionary_size_passes_and_the_size_itself_fails(tmp_path):
    assert code(make(tmp_path, bump_id=V - 1)) == 0
    other = tmp_path / "x"
    other.mkdir()
    assert code(make(other, bump_id=V)) == 1


def test_v2_ld005_misaligned_boundaries_internal_eos_and_wrong_index_types_fail(tmp_path):
    """V2-LD-005: tokens [1,EOS,2,3,EOS] with idx [0,3,5] has the right count, hash and ends but the first indexed document does not end on EOS."""
    cases = {
        "misaligned": dict(raw_tokens=[1, EOS, 2, 3, EOS], idx_override=np.array([0, 3, 5], dtype=np.int64)),
        "unsigned": dict(idx_override=np.array([0, 4, 7], dtype=np.uint64)),
        "float": dict(idx_override=np.array([0, 4, 7], dtype=np.float64)),
        "two_dimensional": dict(idx_override=np.array([[0, 4, 7]], dtype=np.int64)),
    }
    for name, kw in cases.items():
        d = tmp_path / name
        d.mkdir()
        assert code(make(d, **kw)) == 1, name
    ok = tmp_path / "ok"
    ok.mkdir()
    assert code(make(ok, raw_tokens=[1, EOS, 2, 3, EOS], idx_override=np.array([0, 2, 5], dtype=np.int64))) == 0
    empty = tmp_path / "empty"
    empty.mkdir()
    assert code(empty) == 1


def test_a_document_of_its_eos_alone_fails_and_one_id_then_eos_passes(tmp_path):
    """The writer leaves an empty document out, so a document that is its EOS alone (an index step of 1) is refused. The near
    miss, the shortest document it writes (one id, then the EOS), passes."""
    alone, short = tmp_path / "alone", tmp_path / "short"
    alone.mkdir()
    short.mkdir()
    assert code(make(alone, docs=((5, 6, 7), (), (8, 9)))) == 1
    assert rs.check_shard(str(alone / "s-train-000000.bin"), D, V, EOS)[0] == [
        "1 document(s) of one token, the EOS alone (first: document 1); the writer leaves an empty document out"]
    assert code(make(short, docs=((5, 6, 7), (4,), (8, 9)))) == 0


@pytest.mark.parametrize("kw", [dict(doc_count=1), dict(doc_count=3), dict(doc_count=0), dict(doc_count="2"), dict(omit=("doc_count",))])
def test_a_manifest_doc_count_that_is_not_the_files_fails(tmp_path, kw):
    """The manifest's doc_count must be the file's documents (its EOS tokens): Team 6's loader refuses the shard at
    training start otherwise. make() writes 2 documents; a missing key reads as None."""
    make(tmp_path, **kw)
    assert code(tmp_path) == 1
    wrong = kw.get("doc_count")
    assert rs.check_shard(str(tmp_path / "s-train-000000.bin"), D, V, EOS)[0] == [
        f"manifest doc_count {wrong!r} differs from the file's 2 documents (EOS tokens)"]


def test_a_manifest_doc_count_equal_to_the_files_passes(tmp_path):
    """The near miss: the right count passes, also for one document and for many."""
    for name, docs in {"one": ((5,),), "many": tuple((i + 1,) for i in range(1_000))}.items():
        d = tmp_path / name
        d.mkdir()
        make(d, docs=docs, doc_count=len(docs))
        assert code(d) == 0, name


def test_a_manifest_whose_bin_is_missing_fails(tmp_path, capsys):
    """Audit of 17 Dec, R8: a shard is found by its manifest too, not only by its .bin, so a manifest left without its
    payload (a lost or deleted .bin) fails the folder instead of being skipped. One good shard and one orphan manifest."""
    make(tmp_path)
    make(tmp_path, name="s-train-000001")
    (tmp_path / "s-train-000001.bin").unlink()
    (tmp_path / "s-train-000001.idx.npy").unlink()
    assert code(tmp_path) == 1
    out = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert {"shard": "s-train-000001.bin", "ok": False, "problems": ["no .bin; its other files are here: s-train-000001.json"]} in out
    assert out[-1]["shards"] == 2 and out[-1]["failed"] == 1


LOST = {   # what is left of shard s-train-000001 when its .bin is gone: {file suffix: its content, None for its .idx.npy}
    "shard_v1_manifest_without_payload_sha256": {".json": json.dumps({"schema_version": "shard-v1", "shard_id": "s-train-000001"})},
    "shard_v0_manifest_without_payload_sha256": {".json": json.dumps({"schema_version": "shard-v0", "shard_id": "s-train-000001"})},
    "corrupt_manifest_and_its_idx": {".json": '{"schema_version": "shard-v1", "payload_sha', ".idx.npy": None},
    "corrupt_manifest_alone": {".json": b"\x00\xff not json"},
    "idx_alone": {".idx.npy": None},
    "docs_parquet_alone": {".docs.parquet": b"PAR1"},
    "quality_report_alone": {".quality_report.json": json.dumps({"docs_in_shard": 2})},
    "dump_alone": {".dump.md": "# Shard `s-train-000001`\n"},
}


@pytest.mark.parametrize("case", LOST)
def test_a_shard_whose_bin_is_gone_fails_whichever_of_its_files_is_left(tmp_path, capsys, case):
    """Review of c0a02563: a manifest without a payload_sha256 but with a shard-v1 schema_version, and a corrupt
    manifest with its .idx.npy, let the folder pass. The writer writes the .bin first, so any of a shard's other files without
    its .bin is a lost shard, and a lone .json fails unless it reads as JSON and is not a shard manifest."""
    make(tmp_path)
    make(tmp_path, name="s-train-000001")
    for x in (".bin", ".idx.npy", ".json"):
        (tmp_path / f"s-train-000001{x}").unlink()
    for x, body in LOST[case].items():
        if body is None:   # the shard's own .idx.npy, as make() wrote it
            np.save(tmp_path / "s-train-000001.idx.npy", np.array([0, 4, 7], dtype=np.int64))
        elif isinstance(body, bytes):
            (tmp_path / f"s-train-000001{x}").write_bytes(body)
        else:
            (tmp_path / f"s-train-000001{x}").write_text(body)
    assert code(tmp_path) == 1
    out = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    left = ", ".join(f"s-train-000001{x}" for x in sorted(LOST[case]))
    assert {"shard": "s-train-000001.bin", "ok": False, "problems": [f"no .bin; its other files are here: {left}"]} in out
    assert out[-1]["shards"] == 2 and out[-1]["failed"] == 1


def test_a_json_that_reads_and_is_not_a_shard_manifest_is_not_counted(tmp_path):
    """The near miss: JSON files that parse and carry neither a payload_sha256 nor a shard-v* schema_version (another
    schema, an object without one, a list) are not shards, so a good folder with them still passes."""
    make(tmp_path)
    for name, doc in {"pipeline_manifest.json": {"schema_version": "corpus-v1"}, "notes.json": {"shard_id": None},
                      "ids.json": [1, 2]}.items():
        (tmp_path / name).write_text(json.dumps(doc))
    assert code(tmp_path) == 0


def test_files_that_are_not_shard_manifests_are_not_counted(tmp_path):
    """The near miss: the run's summary and record sit next to the shards and carry no payload_sha256, and a quality report
    has its shard's .bin beside it; none is a shard of its own, so a good folder with them still passes."""
    make(tmp_path)
    for name, doc in {"shards_summary.json": {"parts": {}}, "cleaning_pipeline.json": {"stages": []},
                      "s-train-000000.quality_report.json": {"docs": 2}}.items():
        (tmp_path / name).write_text(json.dumps(doc))
    assert code(tmp_path) == 0
