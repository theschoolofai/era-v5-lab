"""Tests for run_f2_v3.py: spec_v1/run_f2.py unchanged, with G9's fingerprint set v3 pinned. The real run_f2.py and the
real sets, cut to one benchmark (gsm8k) so they load in seconds, except the last test, which runs the command alone on
the whole v3 set. The flagged docs carry G9's lab canary, built at run time from lab_canary.py: no benchmark text is in
this file.

  python -B -m pytest -p no:cacheprovider teams/01-data-a/pipeline/tests/test_run_f2_v3.py -q
"""
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys

import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq

from conftest import PIPELINE
import f2_pool

WRAPPER = PIPELINE / "run_f2_v3.py"
RUN_F2 = PIPELINE.parent / "spec_v1" / "run_f2.py"
SETS = PIPELINE.parents[1] / "09-evaluation" / "fingerprints"
V2_SHA = "2826a3b883210c653979103c09ce1c79e40fc4f7034b54027f2836482370d22a"
V3_SHA = "db85c9a070ced3efe6ef9d798ca32be3133671de516083c2adef0d6106b89150"

V2 = f2_pool.load_run_f2()  # spec_v1/run_f2.py, as the pipeline runs it by default
V3 = f2_pool.load_run_f2(WRAPPER)  # as f2_pool.py loads a --script
sys.path.insert(0, str(V3.G9))
from lab_canary import LAB_CANARY  # noqa: E402

BENCH = ("gsm8k",)
METHODS = [m for m in ("spawn", "fork") if m in mp.get_all_start_methods() and not (m == "fork" and sys.platform == "darwin")]


def docs(pack, n, flagged=()):
    return [{"doc_id": f"{pack}-{i}", "text": (f"text {i} {LAB_CANARY} more" if i in flagged else f"plain text {i} of {pack}"),
             "pack_id": pack} for i in range(n)]


@pytest.fixture
def deduped(tmp_path):
    """<deduped>/train with 2 packs and 4 parts of different sizes, three flagged docs."""
    root = tmp_path / "deduped" / "train"
    parts = {"code-go/part-00000.parquet": docs("code-go", 40, {3}), "code-go/part-00001.parquet": docs("code-go", 7),
             "en-dclm/part-00000.parquet": docs("en-dclm", 120, {0, 99}), "en-dclm/part-00001.parquet": docs("en-dclm", 1)}
    for rel, rows in parts.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), root / rel)
    return root


def serial(mod, script, src_root, out):
    """What run_f2.py does with mod's pin, part by part, in this process."""
    fp, code = mod.fingerprints(BENCH), mod.sha256(script)
    for f in sorted(src_root.rglob("*.parquet")):
        mod.run_file(f, out / f.relative_to(src_root), fp, code)


def snapshot(folder):
    """{relative path: bytes} for the Parquet parts, and {relative path: report without its seconds} for the .f2.json."""
    parts, reports = {}, {}
    for f in sorted(folder.rglob("*")):
        rel = f.relative_to(folder).as_posix()
        if f.suffix == ".parquet":
            parts[rel] = f.read_bytes()
        elif f.name.endswith(".f2.json"):
            r = json.loads(f.read_text(encoding="utf-8"))
            r.pop("seconds")
            reports[rel] = r
    return parts, reports


def set_sha256(folder):
    """As fpset.py and run_f2.py compute it."""
    return hashlib.sha256((folder / "SHA256SUMS").read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def test_the_pin_is_v3_as_g9_froze_it():
    assert (V3.SET, V3.SET_SHA256) == ("v3", V3_SHA)
    assert set_sha256(SETS / "v3") == V3_SHA
    assert json.loads((SETS / "v3" / "MANIFEST.json").read_text(encoding="utf-8"))["set_sha256"] == V3_SHA
    f2_pool.check_pin(V3)  # the pool's check before any worker starts


def test_run_f2_py_is_the_file_of_599_and_keeps_its_v2_pin():
    before = RUN_F2.read_bytes()
    assert hashlib.sha256(before).hexdigest() == V3.RUN_F2_SHA256
    f2_pool.load_run_f2(WRAPPER)
    assert RUN_F2.read_bytes() == before  # loading run_f2_v3.py changes nothing on disk
    assert (V2.SET, V2.SET_SHA256) == ("v2", V2_SHA)  # nor any other load of run_f2.py


@pytest.mark.parametrize("other", ["v2", "v31", "v32"])
def test_another_set_is_refused(monkeypatch, other):
    monkeypatch.setenv("F2_FINGERPRINTS", str(SETS / other))
    mod = f2_pool.load_run_f2(WRAPPER)  # a fresh load: fingerprints() is cached per load
    with pytest.raises(f2_pool.Stop, match=f"not the pinned {V3_SHA}"):
        f2_pool.check_pin(mod)
    with pytest.raises(ValueError, match=f"not the pinned {V3_SHA}"):
        mod.fingerprints(BENCH)


def test_a_changed_run_f2_py_is_refused(tmp_path):
    pipeline, spec_v1 = tmp_path / "teams" / "01-data-a" / "pipeline", tmp_path / "teams" / "01-data-a" / "spec_v1"
    pipeline.mkdir(parents=True)
    spec_v1.mkdir(parents=True)
    shutil.copy(WRAPPER, pipeline / WRAPPER.name)
    (spec_v1 / "run_f2.py").write_bytes(RUN_F2.read_bytes() + b"\n# changed\n")
    with pytest.raises(ValueError, match=f"not {V3.RUN_F2_SHA256}"):
        f2_pool.load_run_f2(pipeline / WRAPPER.name)


def test_v3_changes_only_the_set_in_what_run_f2_writes(tmp_path, deduped):
    serial(V2, RUN_F2, deduped, tmp_path / "v2")
    serial(V3, WRAPPER, deduped, tmp_path / "v3")
    parts2, reports2 = snapshot(tmp_path / "v2")
    parts3, reports3 = snapshot(tmp_path / "v3")
    assert parts3 == parts2 and len(parts3) == 4  # the same docs kept, the same bytes
    assert set(reports3) == set(reports2)
    for rel, r in reports3.items():
        assert (r["set_sha256"], reports2[rel]["set_sha256"]) == (V3_SHA, V2_SHA)
        assert (r["run_f2_py_sha256"], reports2[rel]["run_f2_py_sha256"]) == (V3.sha256(WRAPPER), V2.sha256(RUN_F2))
        same = ("set_sha256", "run_f2_py_sha256")
        assert {k: v for k, v in r.items() if k not in same} == {k: v for k, v in reports2[rel].items() if k not in same}


@pytest.mark.parametrize("workers,method", [(1, None)] + [(3, m) for m in METHODS])
def test_the_pool_with_v3_writes_what_run_f2_writes_with_v3(tmp_path, deduped, workers, method):
    serial(V3, WRAPPER, deduped, tmp_path / "serial")
    summary, pool = f2_pool.run([deduped], tmp_path / "pool", workers=workers, start=method, benchmarks=BENCH,
                                script=WRAPPER, log=lambda m: None)
    assert snapshot(tmp_path / "pool") == snapshot(tmp_path / "serial")
    assert (summary["rows"], summary["kept"], summary["dropped_by_f2"], summary["errors"]) == (168, 165, 3, 0)
    assert (summary["set_sha256"], summary["run_f2_py_sha256"]) == (V3_SHA, V3.sha256(WRAPPER))
    assert pool["start_method"] == (method or "in-process")


def run_alone(deduped, out, **env):
    return subprocess.run([sys.executable, "-I", "-B", str(WRAPPER), "--inputs", str(deduped), "--out", str(out)],
                          capture_output=True, text=True, env={**os.environ, **env})


def test_alone_it_refuses_overlap_before_loading(deduped):
    p = run_alone(deduped, deduped / "final")
    assert p.returncode == 1 and "overlap" in p.stderr and not (deduped / "final").exists()


def test_alone_it_refuses_another_set_before_writing(tmp_path, deduped):
    p = run_alone(deduped, tmp_path / "out", F2_FINGERPRINTS=str(SETS / "v2"))
    assert p.returncode == 1 and f"not the pinned {V3_SHA}" in p.stderr and not (tmp_path / "out").exists()


def test_alone_it_runs_f2_on_the_whole_v3_set(tmp_path, deduped):
    """The command as run_pipeline.py runs it without the pool: the whole set (about 1.2 GB, about 20 s to load)."""
    p = run_alone(deduped, tmp_path / "out")
    assert p.returncode == 0, p.stderr[-2000:]
    summary = json.loads((tmp_path / "out" / "f2_summary.json").read_text(encoding="utf-8"))
    assert (summary["rows"], summary["kept"], summary["dropped_by_f2"], summary["errors"]) == (168, 165, 3, 0)
    assert (summary["set_sha256"], summary["run_f2_py_sha256"]) == (V3_SHA, V3.sha256(WRAPPER))
    kept = set(pq.read_table(tmp_path / "out" / "en-dclm" / "part-00000.parquet").column("doc_id").to_pylist())
    assert kept == {f"en-dclm-{i}" for i in range(120)} - {"en-dclm-0", "en-dclm-99"}
    assert LAB_CANARY not in (tmp_path / "out" / "f2_summary.json").read_text(encoding="utf-8")
