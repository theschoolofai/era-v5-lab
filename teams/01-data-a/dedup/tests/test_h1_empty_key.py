"""H1 with empty keys: a document whose H1 key is empty (only whitespace, control or invisible characters, no-break spaces
or HTML space entities) matches nothing. Every H1 path leaves such documents out of the exact groups, so no H1 pair, no
exact group and no copy count holds one, and each summary states how many there are (empty_key_documents). The drop list
does not change: dedup.py sets documents with no shingles aside and lists them in empty_documents.csv.

Every path runs on made-up data that holds empty-key documents and real exact pairs:
  h1_sha256.py (one pack), the sharded H1 map and reduce, overlap.py, minhash_overlap.py, hash_overlap.py, and the
  streamed runs of global_dedup.py and global_dedup_sharded.py on the same parts (their summaries must agree).

  python3 -B -m pytest teams/01-data-a/dedup/tests/test_h1_empty_key.py -q
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("pygments")
pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

DEDUP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEDUP))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import global_dedup_sharded as gs  # noqa: E402
import h1_sha256  # noqa: E402
import test_global_dedup_sharded as tgs  # noqa: E402
import test_hash_overlap as tho  # noqa: E402
import test_minhash_overlap as tmh  # noqa: E402
import test_overlap as tov  # noqa: E402

EMPTY_SHA = hashlib.sha256(b"").digest()
ZWSP = "​​"                         # zero-width spaces only
CONTROLS = "\x01\x02\x03"                     # control characters only
NBSP = "  "                         # no-break and em spaces only
ENTITIES = "&nbsp;&nbsp;"                     # HTML space entities only
WHITESPACE = "  \n\t \n"                      # ASCII whitespace only
SOFT_HYPHEN_BOM = "­﻿"              # soft hyphen and byte order mark only
EMPTY_TEXTS = [ZWSP, CONTROLS, NBSP, ENTITIES, WHITESPACE, SOFT_HYPHEN_BOM]
REAL = "Rivers carry sediment from the mountains down to the sea, where it settles into deltas."
REAL_HEX = hashlib.sha256(h1_sha256.h1_key(REAL).encode("utf-8")).hexdigest()


def sha_of(text):
    """What part_signature.PartSigner stores for a document: the raw sha256 of its UTF-8 H1 key."""
    return hashlib.sha256(h1_sha256.h1_key(text).encode("utf-8")).digest()


def test_the_shared_constant_and_the_fixture_texts_have_empty_keys():
    assert h1_sha256.EMPTY_KEY_SHA256 == EMPTY_SHA
    assert h1_sha256.EMPTY_KEY_SHA256_HEX == EMPTY_SHA.hex()
    for text in EMPTY_TEXTS:
        assert h1_sha256.h1_key(text) == "" and sha_of(text) == EMPTY_SHA, repr(text)
    assert h1_sha256.h1_key(REAL) != ""


# --- the sharded H1 step: h1_map (which leaves the empty keys out before bucketing) and h1_reduce ---------------------
def map_then_reduce(tmp_path, texts):
    """One part's docs.npz (sha, row) through h1_map (one bucket) and then h1_reduce; return the reduce output and the
    record h1_map wrote."""
    stem = tmp_path / "signed" / "train" / "en-a" / "part-00000"
    stem.parent.mkdir(parents=True)
    np.savez(stem.with_suffix(".docs.npz"), row=np.arange(len(texts), dtype=np.int64),
             sha=np.array([sha_of(t) for t in texts], dtype="S32"))
    buckets = tmp_path / "buckets"
    gs.h1_map({"parts": [{"stem": str(stem), "offset": 0, "lane_id": 0}], "buckets": 1, "dir": str(buckets),
               "chunk": 0, "done": str(tmp_path / "map.done")})
    gs.h1_reduce({"dir": str(buckets / "b00000"), "out": str(tmp_path / "h1.npz"), "done": str(tmp_path / "h1.done")})
    with np.load(tmp_path / "h1.npz") as z:
        out = {k: z[k].tolist() for k in z.files}
    return out, json.loads((tmp_path / "map.done").read_text(encoding="utf-8"))


@pytest.mark.parametrize("empty_a, empty_b", [(EMPTY_TEXTS[0], EMPTY_TEXTS[1]), (EMPTY_TEXTS[2], EMPTY_TEXTS[3]),
                                              (EMPTY_TEXTS[4], EMPTY_TEXTS[5])],
                         ids=["zwsp-vs-controls", "nbsp-vs-entities", "whitespace-vs-soft-hyphen"])
def test_sharded_h1_does_not_pair_two_different_empty_key_documents(tmp_path, empty_a, empty_b):
    # rows 0 and 1: two empty-key documents; rows 2 and 3: a real exact pair
    out, rec = map_then_reduce(tmp_path, [empty_a, empty_b, REAL, REAL])
    assert list(zip(out["h1_a"], out["h1_b"])) == [(2, 3)]
    assert out["groups"] == [1] and out["grp_mem"] == [2, 3] and out["grp_rep"] == [2, 2]
    assert rec["empty_key_documents"] == 2


def test_sharded_map_counts_the_empty_keys_and_buckets_only_the_real_ones(tmp_path):
    out, rec = map_then_reduce(tmp_path, [ZWSP, CONTROLS, WHITESPACE, REAL])
    assert out["h1_a"] == [] and out["h1_b"] == [] and out["grp_mem"] == [] and out["groups"] == [0]
    assert rec["empty_key_documents"] == 3
    assert sorted(p.name for p in (tmp_path / "buckets").glob("b*/c*.npz")) == ["c00000.npz"]
    with np.load(tmp_path / "buckets/b00000/c00000.npz") as z:
        assert z["row"].tolist() == [3]


# --- h1_sha256.py on one pack --------------------------------------------------------------------------------------
def test_h1_sha256_pack_does_not_pair_empty_key_documents(tmp_path, monkeypatch):
    pack = tmp_path / "en-a"
    part = pack / "Part_1"
    part.mkdir(parents=True)
    texts = [ZWSP, CONTROLS, REAL, REAL, ENTITIES]
    pq.write_table(pa.table({"doc_id": [f"d{i}" for i in range(len(texts))], "text": texts}),
                   part / "part-00000.parquet")
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["h1_sha256.py", "--pack", str(pack), "--out", str(out)])
    assert h1_sha256.main() in (None, 0)
    with open(out / "duplicate_pairs.csv", encoding="utf-8") as f:
        pairs = [(p["doc_id_a"], p["doc_id_b"]) for p in csv.DictReader(f)]
    assert pairs == [("d2", "d3")]
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["duplicate_pairs"] == 1 and summary["duplicate_groups"] == 1 and summary["extra_copies"] == 1
    assert summary["empty_key_documents"] == 3
    with open(out / "docs.csv", encoding="utf-8") as f:
        copies = {r["doc_id"]: int(r["copies"]) for r in csv.DictReader(f)}
    assert copies == {"d0": 1, "d1": 1, "d2": 2, "d3": 2, "d4": 1}
    with open(out / "duplicate_groups.csv", encoding="utf-8") as f:
        assert [r["sha256"] for r in csv.DictReader(f)] == [REAL_HEX]


# --- overlap.py (exact method) ----------------------------------------------------------------------------------------
# Rows: en-a 0-2, en-b 3-4, math-x 5-6. The empty keys are a2, a3, b2, m1, m2; a1 and b1 are an exact pair.
OV_PARTS = {
    "train/en-a/part-00000.parquet": [("a1", REAL), ("a2", ZWSP), ("a3", CONTROLS)],
    "train/en-b/part-00000.parquet": [("b1", REAL.upper()), ("b2", NBSP)],
    "train/math-x/part-00000.parquet": [("m1", ""), ("m2", " \n")],
}


def test_overlap_h1_and_h2_leave_empty_key_documents_out(tmp_path, monkeypatch):
    tov.make_sample(tmp_path, OV_PARTS)
    out, pairs, s = tov.run(monkeypatch, tmp_path, tov.make_config(tmp_path))
    assert (s["h1_exact_groups"], s["documents_in_h1_exact_groups"]) == (1, 2)
    assert s["empty_key_documents"] == 5 and s["empty_documents"] == 5
    assert {tuple(sorted((p["id_a"], p["id_b"]))) for p in pairs if p["exact"] == "True"} == {("en-a-a1", "en-b-b1")}
    with open(out / "overlap_matches.csv", newline="", encoding="utf-8") as f:
        matches = [(m["rule"], m["row_a"], m["row_b"]) for m in csv.DictReader(f)]
    assert matches == [("H1", "0", "3")]           # no pair of empty documents, neither H1 nor (math) H2
    assert s["qualifying_pairs_by_rule"] == {"H1": 1}


# --- minhash_overlap.py and hash_overlap.py on their shared samples (empty-key documents: a4 and b3) -----------------
def test_minhash_overlap_h1_leaves_empty_key_documents_out(tmp_path, monkeypatch):
    tmh.write(tmp_path, tmh.sample())
    out, s = tmh.run_mh(monkeypatch, tmp_path, tmh.config(tmp_path, "mh", "out/mh", workers=1))
    empty_rows = {r["row"] for r in pq.read_table(out / "overlap_docs.parquet").to_pylist() if r["shingles"] == 0}
    with open(out / "overlap_matches.csv", newline="", encoding="utf-8") as f:
        h1 = [(int(r["row_a"]), int(r["row_b"])) for r in csv.DictReader(f) if r["rule"] == "H1"]
    assert len(empty_rows) == 2 and not [p for p in h1 if set(p) & empty_rows]
    assert s["empty_key_documents"] == 2 and s["empty_documents"] == 2
    assert (s["h1_exact_groups"], s["documents_in_h1_exact_groups"]) == (2, 4)   # a1/b1 and m1/m3
    assert s["qualifying_pairs_by_rule"]["H1"] == len(h1) == 2


def test_hash_overlap_h1_leaves_empty_key_documents_out(tmp_path, monkeypatch):
    tho.write(tmp_path, tho.sample())
    out, s = tho.run_hash(monkeypatch, tmp_path, tho.config(tmp_path, "h", "out/hash"))
    h1 = [(int(r["row_a"]), int(r["row_b"])) for r in tho.matches(out) if r["rule"] == "H1"]
    assert (3, 7) not in h1 and not [p for p in h1 if set(p) & {3, 7}]   # a4 and b3: both empty
    assert s["empty_key_documents"] == 2 and s["empty_documents"] == 2
    assert (s["h1_exact_groups"], s["documents_in_h1_exact_groups"]) == (4, 8)
    assert s["qualifying_pairs_by_rule"] == {"H1": 4}


# --- global_dedup.py and global_dedup_sharded.py: streamed runs on the same parts; their summaries must agree --------
def test_streamed_global_and_sharded_h1_agree_and_leave_empty_keys_out(tmp_path, monkeypatch):
    parts = tgs.lanes_sample()
    tgs.build(tmp_path, parts)
    tgs.stream_gd(monkeypatch, tmp_path, "store", "out/gd")
    tgs.run_gs(monkeypatch, tmp_path, tgs.gs_config(tmp_path))
    gd_s = json.loads((tmp_path / "out/gd/global_dedup_summary.json").read_text(encoding="utf-8"))
    gs_s = json.loads((tmp_path / "out/gs/global_dedup_summary.json").read_text(encoding="utf-8"))
    # exact groups: a1, b1 (case) and c1 (another lane); m1, m3 (a trailing space). The empty a4 and b3 are in none.
    assert gd_s["h1_exact_groups"] == gs_s["h1_exact_groups"] == 2
    assert gd_s["empty_key_documents"] == gs_s["empty_key_documents"] == 2
    assert gd_s["documents_in"] == gs_s["documents_in"] == sum(len(v) for v in parts.values())
    # documents_dropped is not compared: lanes_sample() has a near copy across lanes (H2 across lanes is not in the
    # sharded scope), so the two drop lists differ by design
