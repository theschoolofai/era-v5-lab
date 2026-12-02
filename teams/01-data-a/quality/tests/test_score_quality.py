"""Tests for quality/score_quality.py (D5): the classifier table, int_score, the per-pack outputs, resume and the out
checks, with a stub scorer (no model download, no network)."""
import json
import sys
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import score_quality as sq  # noqa: E402


class Stub:
    """Scores a text by its length: len // 10, so the test knows every score."""
    def __init__(self, spec):
        self.max_length, self.commit, self.device, self.dtype = spec["max_length"], "c0ffee", "cpu", "float32"
        self.calls = 0

    def score(self, texts):
        self.calls += 1
        return [len(t or "") / 10 for t in texts]


def world(tmp_path):
    """A pack folder, a manifest and a classifier table for two scored packs and one unscored."""
    packs = tmp_path / "packs"
    docs = {"en-a": ["x" * 5, "x" * 25, "x" * 45, None], "code-b": ["y" * 31, "y" * 60], "cadj-c": ["z"]}
    shards = []
    for pack, texts in docs.items():
        p = packs / pack / "Part_1" / "part-00000.parquet"
        p.parent.mkdir(parents=True)
        pq.write_table(pa.table({"doc_id": [f"{pack}-{i}" for i in range(len(texts))], "text": texts}), p)
        shards.append({"path": f"train/{pack}/part-00000.parquet", "split": "train", "pack_id": pack,
                       "rows": len(texts), "bytes": p.stat().st_size, "sha256": sq.sha256(p)})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"shards": shards}))
    table = tmp_path / "table.json"
    spec = {"model": "m", "subfolder": None, "revision": None, "max_length": 8}
    table.write_text(json.dumps({"classifiers": {"edu": spec, "code": dict(spec, max_length=16)},
                                 "packs": {"en-a": "edu", "code-b": "code", "cadj-c": None},
                                 "unscored": {"cadj-c": "no classifier"}}))
    return packs, manifest, table


def run(tmp_path, out_name="d5_test", **kw):
    packs, manifest, table = world(tmp_path)
    out = sq.REPO / "out" / f"{out_name}_{tmp_path.name}"
    args = ["--packs", str(packs), "--manifest", str(manifest), "--table", str(table), "--out", str(out)]
    return sq.main(args + kw.get("extra", []), make_scorer=kw.get("make_scorer", Stub)), out


@pytest.fixture
def cleanup():
    made = []
    yield made
    import shutil
    for p in made:
        shutil.rmtree(p, ignore_errors=True)


def test_int_score_clamps_and_rounds():
    assert [sq.int_score(x) for x in (-1, 0.49, 0.5, 2.5, 3.51, 9)] == [0, 0, 0, 2, 4, 5]   # Python rounds half to even


def test_scores_per_pack(tmp_path, cleanup):
    summary, out = run(tmp_path)
    cleanup.append(out)
    t = pq.read_table(out / "scores" / "en-a.parquet").to_pydict()
    assert t["doc_id"] == ["en-a-0", "en-a-1", "en-a-2", "en-a-3"]
    assert t["score"] == [0.5, 2.5, 4.5, 0.0] and t["int_score"] == [0, 2, 4, 0]
    assert t["n_chars"] == [5, 25, 45, 0] and t["row"] == [0, 1, 2, 3]
    assert "text" not in t                                     # no document text leaves the packs
    s = summary["packs"]["en-a"]
    assert s["int_score_histogram"] == [2, 0, 1, 0, 1, 0] and s["documents"] == 4
    assert s["share_int_ge_3"] == 0.25 and s["commit"] == "c0ffee"
    assert summary["packs"]["cadj-c"] == {"classifier": None, "reason": "no classifier"}
    assert summary["documents"] == 6
    assert json.loads((out / "quality_summary.json").read_text())["documents"] == 6


def test_a_rerun_skips_finished_packs(tmp_path, cleanup):
    _, out = run(tmp_path)
    cleanup.append(out)
    made = []

    def counting(spec):
        s = Stub(spec)
        made.append(s)
        return s
    packs, manifest, table = tmp_path / "packs", tmp_path / "manifest.json", tmp_path / "table.json"
    summary = sq.main(["--packs", str(packs), "--manifest", str(manifest), "--table", str(table), "--out", str(out)],
                      make_scorer=counting)
    assert all(s.calls == 0 for s in made)                     # nothing scored again
    assert summary["packs"]["en-a"]["resumed"] and summary["packs"]["en-a"]["int_score_histogram"] == [2, 0, 1, 0, 1, 0]


def test_a_changed_classifier_commit_scores_again(tmp_path, cleanup):
    _, out = run(tmp_path)
    cleanup.append(out)

    class Newer(Stub):
        def __init__(self, spec):
            super().__init__(spec)
            self.commit = "beef"
    packs, manifest, table = tmp_path / "packs", tmp_path / "manifest.json", tmp_path / "table.json"
    summary = sq.main(["--packs", str(packs), "--manifest", str(manifest), "--table", str(table), "--out", str(out)],
                      make_scorer=Newer)
    assert not summary["packs"]["en-a"].get("resumed") and summary["packs"]["en-a"]["commit"] == "beef"


def test_only_some_packs(tmp_path, cleanup):
    summary, out = run(tmp_path, extra=["--only", "code-b"])
    cleanup.append(out)
    assert list(summary["packs"]) == ["code-b"]


def test_a_changed_part_stops_the_run(tmp_path, cleanup):
    packs, manifest, table = world(tmp_path)
    p = packs / "en-a" / "Part_1" / "part-00000.parquet"
    pq.write_table(pa.table({"doc_id": ["other"], "text": ["t"]}), p)
    out = sq.REPO / "out" / f"d5_changed_{tmp_path.name}"
    cleanup.append(out)
    with pytest.raises(SystemExit, match="sha256"):
        sq.main(["--packs", str(packs), "--manifest", str(manifest), "--table", str(table), "--out", str(out)],
                make_scorer=Stub)


def test_table_names_an_undefined_classifier(tmp_path):
    t = tmp_path / "t.json"
    t.write_text(json.dumps({"classifiers": {}, "packs": {"en-a": "edu"}}))
    with pytest.raises(SystemExit, match="not defined"):
        sq.load_table(t)


def test_unscored_pack_needs_a_reason(tmp_path):
    t = tmp_path / "t.json"
    t.write_text(json.dumps({"classifiers": {}, "packs": {"cadj-c": None}}))
    with pytest.raises(SystemExit, match="no reason"):
        sq.load_table(t)


def test_the_shipped_table_loads_and_covers_team1():
    t = sq.load_table()
    assert len(t["packs"]) == 16 and t["packs"]["cadj-commits"] is None
    assert {t["classifiers"][c]["model"].split("/")[0] for c in t["classifiers"]} <= {"HuggingFaceFW", "HuggingFaceTB"}


def test_out_must_be_inside_out(tmp_path):
    packs, manifest, table = world(tmp_path)
    with pytest.raises(SystemExit, match="inside the repository's out/"):
        sq.main(["--packs", str(packs), "--manifest", str(manifest), "--table", str(table), "--out", str(tmp_path / "x")],
                make_scorer=Stub)


def test_quantiles():
    q = sq.quantiles([float(i) for i in range(11)])
    assert q == {"p10": 1.0, "p25": 3.0, "p50": 5.0, "p75": 8.0, "p90": 9.0}
