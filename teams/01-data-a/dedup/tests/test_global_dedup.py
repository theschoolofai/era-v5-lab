"""R2: per-part signature files (part_signature.py) and the global drop list (global_dedup.py), on made-up data.

The reference is today's path, minhash_overlap.py then dedup.py, on the same cleaned parts: the global job must give the
same documents, the same qualifying pairs and the same remove list while reading only the signature files.

  python3 -B -m pytest teams/01-data-a/dedup/tests/test_global_dedup.py -q
"""
import csv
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
import dedup  # noqa: E402
import global_dedup as gd  # noqa: E402
import minhash_overlap as mh  # noqa: E402
import part_signature as ps  # noqa: E402
from test_minhash_overlap import config, run_mh, sample, write  # noqa: E402

PACKS = ["code-go", "en-a", "en-b", "math-x"]


def sign_all(root, parts, out="out/sig", settings=None):
    """Sign every cleaned part, as the clean job does when it writes them."""
    base = root / "inputs" / "cleaned"
    for name in parts:
        ps.sign_cleaned_part((str(base / name), name, name.split("/")[0], str(root / out), settings or {}))
    return out


def gd_config(root, **over):
    p = root / "gd.json"
    p.write_text(json.dumps({"signatures": "out/sig", "out": "out/gd", "inputs": "inputs/cleaned", "pack_order": PACKS,
                             "default_licence_usable": True, **over}))
    return p


def run_gd(monkeypatch, root, cfg_path):
    monkeypatch.setattr(gd, "REPO", root)
    monkeypatch.setattr(dedup, "REPO", root)
    return gd.run(gd.load_config(cfg_path))


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def both(tmp_path, monkeypatch):
    """(global job summary, its out folder, v1's dedup out folder, v1's overlap out folder)."""
    parts = sample()
    write(tmp_path, parts)
    v1_out, _ = run_mh(monkeypatch, tmp_path, config(tmp_path, "mh", "out/mh", workers=1))
    monkeypatch.setattr(dedup, "REPO", tmp_path)
    dedup.run({**dedup.DEFAULTS, "results": "out/mh", "inputs": "inputs/cleaned", "out": "out/v1dedup",
               "pack_order": PACKS, "default_licence_usable": True})
    sign_all(tmp_path, parts)
    summary = run_gd(monkeypatch, tmp_path, gd_config(tmp_path))
    return summary, tmp_path / "out/gd", tmp_path / "out/v1dedup", v1_out


def test_same_documents_pairs_and_remove_list_as_minhash_overlap_and_dedup(both):
    summary, out, v1dedup, v1 = both
    assert pq.read_table(out / "overlap/overlap_docs.parquet").equals(pq.read_table(v1 / "overlap_docs.parquet"))
    assert (out / "overlap/overlap_matches.csv").read_bytes() == (v1 / "overlap_matches.csv").read_bytes()
    assert (out / "dedup/remove_list.csv").read_bytes() == (v1dedup / "remove_list.csv").read_bytes()
    assert summary["documents_dropped"] > 0 and summary["status"] == "complete"


def test_one_drop_list_with_reason_and_kept_copy(both):
    summary, out, v1dedup, _ = both
    drops = read_csv(out / "drop_list.csv")
    removed = read_csv(v1dedup / "remove_list.csv")
    assert [(d["pack_id"], d["split"], d["part"], d["row_in_part"], d["doc_id"]) for d in drops] == \
           [(r["pack_id"], r["split"], r["part"], r["row_in_part"], r["doc_id"]) for r in removed]
    assert {d["reason"] for d in drops} <= {"H1", "H2", "licence"} and {"H1", "H2"} <= {d["reason"] for d in drops}
    assert all(d["kept_doc_id"] for d in drops if d["reason"] in ("H1", "H2"))
    assert not any(d["split"] == "heldout" for d in drops)
    assert all(summary["invariants"].values())
    assert summary["documents_in"] == summary["documents_kept"] + summary["documents_dropped"]


def test_the_global_job_reads_no_text(both, tmp_path, monkeypatch):
    """Without "inputs", the cleaned parts are never opened: the result is the same (no url decides here, no mixed pairs)."""
    summary, out, _, _ = both
    import shutil
    shutil.rmtree(tmp_path / "out/gd")
    moved = tmp_path / "gone"
    (tmp_path / "inputs").rename(moved)
    again = run_gd(monkeypatch, tmp_path, gd_config(tmp_path, inputs=""))
    assert again["documents_dropped"] == summary["documents_dropped"]
    assert again["mixed_code_text_pairs_unresolved"] == 0


def test_a_changed_signature_file_is_refused(both, tmp_path, monkeypatch):
    stem = ps.stem_of(tmp_path / "out/sig", "train/en-a/part-00000.parquet")
    arr = np.load(stem.with_suffix(".sig.npy"))
    arr[0, 0] ^= 1
    np.save(stem.with_suffix(".sig.npy"), arr)
    with pytest.raises(gd.Fatal, match="do not match their .json"):
        run_gd(monkeypatch, tmp_path, gd_config(tmp_path, out="out/gd2"))


def test_parts_signed_with_other_settings_are_refused(tmp_path, monkeypatch):
    parts = sample()
    write(tmp_path, parts)
    names = list(parts)
    sign_all(tmp_path, {n: parts[n] for n in names[:2]})
    sign_all(tmp_path, {n: parts[n] for n in names[2:]}, settings={"seed": 1})
    with pytest.raises(gd.Fatal, match="differ from"):
        run_gd(monkeypatch, tmp_path, gd_config(tmp_path))


def test_bands_must_divide_hashes_and_too_many_documents_stop_before_lsh(tmp_path, monkeypatch):
    parts = sample()
    write(tmp_path, parts)
    sign_all(tmp_path, parts)
    with pytest.raises(gd.Fatal, match="multiple of bands"):
        run_gd(monkeypatch, tmp_path, gd_config(tmp_path, bands=30))
    monkeypatch.setattr(gd, "MAX_ROWS", 5)
    with pytest.raises(gd.Fatal, match="overflow"):
        run_gd(monkeypatch, tmp_path, gd_config(tmp_path))


def test_other_bands_still_find_the_planted_groups(both, tmp_path, monkeypatch):
    """21 x 6 needs 126 hashes (#1143); 16 x 8 runs on the same 128-hash files."""
    summary, out, _, _ = both
    again = run_gd(monkeypatch, tmp_path, gd_config(tmp_path, bands=16, out="out/gd16"))
    assert again["documents_dropped"] == summary["documents_dropped"]


def test_signatures_are_those_of_minhash_overlap_step_1(tmp_path, monkeypatch):
    """The signature files hold exactly minhash_overlap.py's per-part work files (same hashes, same layout)."""
    parts = sample()
    write(tmp_path, parts)
    run_mh(monkeypatch, tmp_path, config(tmp_path, "mh", "out/mh", workers=1))
    sign_all(tmp_path, parts)
    for name in parts:
        split, part = name.split("/", 1)
        work = mh.part_stem(tmp_path / "out/mh/work", split, part)
        sig = ps.stem_of(tmp_path / "out/sig", name)
        for sfx in (".sig.npy", ".csig.npy", ".code.npy"):
            assert np.array_equal(np.load(work.with_suffix(sfx)), np.load(sig.with_suffix(sfx))), (name, sfx)
        a, b = np.load(work.with_suffix(".docs.npz"), allow_pickle=True), np.load(sig.with_suffix(".docs.npz"), allow_pickle=True)
        for k in a.files:
            assert np.array_equal(a[k], b[k]), (name, k)


def test_a_partly_written_part_is_not_finished(tmp_path):
    parts = sample()
    write(tmp_path, parts)
    sign_all(tmp_path, parts)
    name = next(iter(parts))
    assert ps.verify(tmp_path / "out/sig", name) is not None
    ps.stem_of(tmp_path / "out/sig", name).with_suffix(".wsh.npy").unlink()
    assert ps.verify(tmp_path / "out/sig", name) is None


@pytest.mark.parametrize("bad", [{"k": 4}, {"hashes": 0}, {"bands": 4}, "x"])
def test_bad_signature_settings_are_refused(bad):
    with pytest.raises(ValueError):
        ps.check_settings(bad)
