"""finish_data_a.py: Data A's post-stream phase as one command, on a made-up streamed store.

The store is laid out as stream_v1.py leaves it (test_store_invariants.py's add_part), with real MinHash signature files
(part_signature.py, as the clean job writes them) and the keep stage (verify_sample.py keep) as each part's last stage,
so every step is the real script: part_invariants.py, R2b (global_dedup_sharded.py), reconcile_drop_list.py (check,
then --stamp), part_invariants.py --stamped and verify_shards.py --final on the sample. Three parts: pk-a's
part-00000 and part-00001, and pk-b's part-00000, all holding the same three texts, so R2b drops pk-a part-00001's and
pk-b's copies (H1); the sample is pk-a--part-00000 and pk-b--part-00000.
R2b takes repository-relative paths inside out/, so the store and the outputs are made under out/ in the repository and
removed afterwards. Made-up documents only.

  python -m pytest teams/01-data-a/pipeline/tests/test_finish_data_a.py -q
"""
import csv
import json
import shutil
import sys
import uuid
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
pytest.importorskip("tokenizers")

HERE = Path(__file__).resolve().parent
PIPELINE = HERE.parent
REPO = PIPELINE.parents[2]
SHARDS_TESTS = REPO / "teams/01-data-a/shards/tests"
sys.path.insert(0, str(PIPELINE))
sys.path.insert(0, str(SHARDS_TESTS))
sys.path.insert(0, str(REPO / "teams/01-data-a/dedup"))
import finish_data_a as fin  # noqa: E402
import part_signature as ps  # noqa: E402
import verify_sample as vs  # noqa: E402
from test_streaming_provenance import TABLE, cfg, dictionary, raw_sha, rows, run, sha, shards, spec_argv, stream_part  # noqa: E402,F401
from test_store_invariants import COMMIT, stream_v1  # noqa: E402

PARTS = (("pk-a", 0, "a", ("a1",), "code"), ("pk-a", 1, "c", (), "code"), ("pk-b", 0, "b", (), "english"))
# (pack, part number, doc tag, F2 drops, lane)


def torch_importable():
    import subprocess
    return subprocess.run([sys.executable, "-I", "-c", "import torch"], capture_output=True).returncode == 0


# verify_shards.py and part_invariants.py import Team 6's loader, which imports torch; the steps run as python -I
pytestmark = pytest.mark.skipif(not torch_importable(), reason="the steps run with python -I and need torch importable")


def part_id(pack, n=0):
    return f"{pack}--part-{n:05d}"


def queue_line(store, pack, n, lane):
    """The part's queue line, with its lane as make-queue --lanes writes it."""
    store.mkdir(parents=True, exist_ok=True)
    with open(store / "queue.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"part": part_id(pack, n), "files": [{"name": f"part-{n:05d}.parquet",
                            "sha256": raw_sha(f"train/{pack}/part-{n:05d}.parquet")}], "worker": "shared", "lane": lane}) + "\n")


def add_part(store, work_root, cfg, table, dictionary, sample, pack, n, tag, f2_drop):
    """One streamed part: the clean job's output with real signature files, the shards stage, the keep stage, the
    upload and its done marker."""
    pid, rel = part_id(pack, n), f"{pack}/part-{n:05d}.parquet"
    work = work_root / pid
    stream_part(work, cfg, "train", rel, rows(pack, tag), f2_drop=f2_drop, minhash=False)
    clean = work / "00-clean"
    record = ps.sign_cleaned_part((str(clean / "train" / rel), f"train/{rel}", "train", str(clean / "minhash"),
                                   ps.check_settings({})))
    job = json.loads((clean / "job_summary.json").read_text(encoding="utf-8"))
    job["parts"][0]["minhash"] = {"documents": record["documents"], "code_documents": record["code_documents"],
                                  "files": record["files"]}
    (clean / "job_summary.json").write_text(json.dumps(job), encoding="utf-8")
    report = clean / "reports" / f"train/{rel}.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({"rule_counts": {"DA-E1-001": {"drop": 1, "keep": 3}}}), encoding="utf-8")
    out = store / "out" / pid
    assert shards(work, cfg, table, work / "02-shards", dictionary, "--first-shard", str(64 * n)) == 0
    vs.keep(sample, pid, work / "02-shards", work / "01-f2", out)
    (store / "done").mkdir(parents=True, exist_ok=True)
    outputs = [{"key": f"out/{pid}/{f.relative_to(out).as_posix()}", "bytes": f.stat().st_size, "sha256": sha(f)}
               for f in sorted(out.rglob("*")) if f.is_file()]
    (store / "done" / f"{pid}.json").write_text(json.dumps({"part": pid, "outputs": outputs,
                                                            **stream_v1.done_record(out, COMMIT)}), encoding="utf-8")


@pytest.fixture
def area():
    """A folder under out/ in the repository (R2b's out must be there), removed afterwards."""
    root = REPO / "out" / f".finish_data_a_test-{uuid.uuid4().hex[:12]}"
    root.mkdir(parents=True)
    yield root
    shutil.rmtree(root)
    if (REPO / "out").is_dir() and not any((REPO / "out").iterdir()):
        (REPO / "out").rmdir()


@pytest.fixture
def setup(area, tmp_path, cfg, dictionary):
    """(finish config path, the config): a two-part store, R2b's config, the pins and the shard values."""
    table = tmp_path / "pack_table.json"
    table.write_text(json.dumps(TABLE), encoding="utf-8")
    store = area / "store"
    for pack, n, _, _, lane in PARTS:
        queue_line(store, pack, n, lane)
    sample = area / "verify_sample.json"
    assert vs.main(["plan", "--queue", str(store / "queue.jsonl"), "--out", str(sample)]) == 0
    for pack, n, tag, drop, _ in PARTS:
        add_part(store, tmp_path / "work", cfg, table, dictionary, sample, pack, n, tag, drop)
    rel = lambda p: p.relative_to(REPO).as_posix()  # noqa: E731
    r2b = area / "r2b.json"
    r2b.write_text(json.dumps({"store": rel(store), "queue": rel(store / "queue.jsonl"), "out": rel(area / "r2b"),
                               "splits": ["train"], "bands": 21, "rows_per_band": 6, "pack_order": ["pk-a", "pk-b"],
                               "default_licence_usable": True}), encoding="utf-8")
    pins = tmp_path / "pins.json"
    pins.write_text(json.dumps({"tokenizer_sha256": sha(dictionary)}), encoding="utf-8")
    spec = dict(zip(spec_argv(dictionary)[0::2], spec_argv(dictionary)[1::2]))
    config = {"_comment": "test", "store": rel(store), "queue": rel(store / "queue.jsonl"), "r2b_config": rel(r2b),
              "run_of_record": str(cfg.parent.parent), "expect_pins": str(pins), "pack_table": str(table),
              "verify_sample": rel(sample), "out": rel(area / "finish"), "s3": None,
              "shards": {"tokenizer": str(dictionary), "tokenizer_sha256": spec["--tokenizer-sha256"],
                         "vocab_size": int(spec["--vocab-size"]), "eos_id": int(spec["--eos-id"]), "special_start": None,
                         "special_end": None, "forced_rows": None, "forced_start": None, "forced_placeholders": None}}
    path = area / "finish.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path, config


def write(path, config):
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def receipt(config):
    return json.loads((REPO / config["out"] / fin.RECEIPT).read_text(encoding="utf-8"))


def test_every_step_runs_in_order_and_the_receipt_links_them(setup, capsys):
    path, config = setup
    assert fin.main(["--config", str(path)]) == 0
    r = receipt(config)
    assert r["status"] == "complete" and list(r["steps"]) == list(fin.STEPS)
    assert r["steps"]["s3_readback"] == {"status": "skipped", "reason": "s3 is null: the S3 read-back did not run"}
    ran = {k: v for k, v in r["steps"].items() if k != "s3_readback"}
    assert all(s["status"] == "passed" and set(s["exit"]) == {0} for s in ran.values())
    s = {k: v["checked"] for k, v in ran.items()}
    dl = REPO / json.loads((REPO / config["r2b_config"]).read_text())["out"] / "drop_list.csv"
    assert s["r2b"]["drop_list_sha256"] == sha(dl) and s["r2b"]["documents_dropped"] == 6 == s["r2b"]["drop_list_rows"]
    assert sorted((row["pack_id"], row["part"]) for row in csv.DictReader(open(dl, encoding="utf-8"))) == \
        [("pk-a", "pk-a/part-00001.parquet")] * 3 + [("pk-b", "pk-b/part-00000.parquet")] * 3
    assert s["reconcile_stamp"]["stamped"] is True and s["stamped_check"]["part_manifests_stamped_with_this_list"] == 3
    assert s["store_check"]["parts"] == s["r2b"]["documents_in"] // 3 == s["reconcile_check"]["parts"] == 3
    sample = {"pk-a": "pk-a--part-00000", "pk-b": "pk-b--part-00000"}
    assert r["verify_sample"]["parts"] == sample and r["verify_sample"]["rule"] == vs.RULE
    assert s["verify_shards"]["sampled_parts"] == 2 and r["steps"]["verify_shards"]["exit_by_part"] == {p: 0 for p in sample.values()}
    assert r["queue_parts"] == 3
    out = REPO / config["store"] / "out"
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob(f"{vs.SAMPLE_DIR}/**/*.parquet")) == \
        ["pk-a--part-00000/final_sample/train/pk-a/part-00000.parquet", "pk-b--part-00000/final_sample/train/pk-b/part-00000.parquet"]
    for pack, n, *_ in PARTS:   # every part manifest names the drop list, applied
        m = json.loads((out / part_id(pack, n) / "parts/train" / pack / f"part-{n:05d}.parquet.json").read_text())
        assert m["drop_list"]["sha256"] == sha(dl) and m["drop_list"]["status"] == "applied"
    assert "complete" in capsys.readouterr().out


def test_a_second_run_is_a_resume_and_changes_nothing(setup):
    path, config = setup
    assert fin.main(["--config", str(path)]) == 0
    store = REPO / config["store"]
    before = {p: sha(p) for p in sorted(store.rglob("*")) if p.is_file()}
    first = receipt(config)["steps"]["r2b"]["checked"]["drop_list_sha256"]
    assert fin.main(["--config", str(path)]) == 0
    assert {p: sha(p) for p in sorted(store.rglob("*")) if p.is_file()} == before
    assert receipt(config)["steps"]["r2b"]["checked"]["drop_list_sha256"] == first


def test_a_failed_store_check_stops_before_r2b(setup, capsys):
    path, config = setup
    with open(REPO / config["queue"], "a", encoding="utf-8") as f:   # a queued part that never streamed
        f.write(json.dumps({"part": "pk-a--part-00002", "files": [], "lane": "code"}) + "\n")
    assert fin.main(["--config", str(path)]) == 1
    r = receipt(config)
    assert r["status"] == "failed" and r["failed_step"] == "store_check" and list(r["steps"]) == ["store_check"]
    assert vs.choose(vs.queue_parts(REPO / config["queue"])) == vs.read_sample(REPO / config["verify_sample"])["parts"]
    assert not (REPO / json.loads((REPO / config["r2b_config"]).read_text())["out"] / "drop_list.csv").exists()
    assert "FAILED at store_check" in capsys.readouterr().err


def test_a_sampled_shard_that_fails_stops_the_stage_after_the_stamp(setup, capsys):
    """The worker kept a cleaned part that is not what its shards hold (uploaded and recorded as such, so the store
    checks pass): verify_shards --final fails on that sampled part, and the stage stops naming it."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    path, config = setup
    store, pid = REPO / config["store"], part_id("pk-b")
    kept = store / "out" / pid / vs.SAMPLE_DIR / "train/pk-b/part-00000.parquet"
    t = pq.read_table(kept).to_pylist()
    t[0]["text"] = "another text\n"
    pq.write_table(pa.Table.from_pylist(t), kept)
    done = store / "done" / f"{pid}.json"
    d = json.loads(done.read_text())
    key = f"out/{pid}/{vs.SAMPLE_DIR}/train/pk-b/part-00000.parquet"
    for o in d["outputs"]:
        if o["key"] == key:
            o.update(bytes=kept.stat().st_size, sha256=sha(kept))
    done.write_text(json.dumps(d), encoding="utf-8")
    assert fin.main(["--config", str(path)]) == 1
    r = receipt(config)
    assert r["failed_step"] == "verify_shards" and r["steps"]["verify_shards"]["exit_by_part"] == {
        "pk-a--part-00000": 0, "pk-b--part-00000": 1}
    assert pid in r["reason"] and "tell the team channel" in r["reason"]
    assert r["steps"]["stamped_check"]["status"] == "passed"
    assert "tell the team channel" in capsys.readouterr().err


def test_a_sampled_part_without_its_kept_cleaned_part_fails(setup):
    path, config = setup
    store, pid = REPO / config["store"], part_id("pk-a")
    shutil.rmtree(store / "out" / pid / vs.SAMPLE_DIR)
    done = store / "done" / f"{pid}.json"
    d = json.loads(done.read_text())
    d["outputs"] = [o for o in d["outputs"] if f"/{vs.SAMPLE_DIR}/" not in o["key"]]
    done.write_text(json.dumps(d), encoding="utf-8")
    assert fin.main(["--config", str(path)]) == 1
    r = receipt(config)
    assert r["failed_step"] == "verify_shards" and r["steps"]["verify_shards"]["exit"] == []
    assert f"no {vs.SAMPLE_DIR}/" in r["reason"] and pid in r["reason"]


def test_another_drop_list_in_r2b_out_is_caught_by_the_link(setup, monkeypatch):
    path, config = setup
    real = fin.check_step

    def swap(step, cfg, r2b, parts, state):
        if step == "reconcile_check":
            state["drop_list_sha256"] = "0" * 64
        return real(step, cfg, r2b, parts, state)

    monkeypatch.setattr(fin, "check_step", swap)
    assert fin.main(["--config", str(path)]) == 1
    r = receipt(config)
    assert r["failed_step"] == "reconcile_check" and "another drop list" in r["reason"]
    assert "reconcile_stamp" not in r["steps"]


@pytest.mark.parametrize("change, message", [
    (lambda c: c.pop("verify_sample"), "missing keys \\['verify_sample'\\]"),
    (lambda c: c.update(extra=1), "unknown keys \\['extra'\\]"),
    (lambda c: c["shards"].pop("eos_id"), "missing keys \\['eos_id'\\]"),
    (lambda c: c["shards"].update(vocab_size="400"), "vocab_size must be an integer"),
    (lambda c: c["shards"].update(forced_rows=12), "all null or all set"),
    (lambda c: c.update(verify_sample=""), "verify_sample must be a non-empty string"),
    (lambda c: c.update(queue=c["store"] + "/other.jsonl"), "queue: .* does not exist"),
    (lambda c: c.pop("s3"), "missing keys \\['s3'\\]"),
    (lambda c: c.update(s3="made-up-bucket/store"), "s3 must be s3://"),
    (lambda c: c.update(s3="s3://made-up-bucket"), "s3 must be s3://"),
    (lambda c: c.update(s3=""), "s3 must be s3://"),
])
def test_the_config_is_checked_before_anything_runs(setup, change, message, capsys):
    path, config = setup
    change(config)
    write(path, config)
    with pytest.raises(fin.Refused, match=message):
        fin.load_config(path)
    assert fin.main(["--config", str(path)]) == 2
    assert not (REPO / setup[1]["out"]).exists()


def test_r2b_must_read_this_store_and_queue(setup, area):
    path, config = setup
    r2b = json.loads((REPO / config["r2b_config"]).read_text())
    other = area / "other_queue.jsonl"
    shutil.copy(REPO / config["queue"], other)
    write(REPO / config["r2b_config"], {**r2b, "queue": other.relative_to(REPO).as_posix()})
    with pytest.raises(fin.Refused, match="r2b_config's queue is"):
        fin.load_config(path)


def test_a_receipt_of_another_config_is_refused(setup):
    path, config = setup
    assert fin.main(["--config", str(path)]) == 0
    write(path, {**config, "_comment": "another config"})
    with pytest.raises(fin.Refused, match="receipt of another config"):
        fin.finish(path)


def test_plan_prints_every_command_and_writes_nothing(setup, capsys):
    path, config = setup
    assert fin.main(["--config", str(path), "--plan"]) == 0
    out = capsys.readouterr().out
    assert [line[3:] for line in out.splitlines() if line.startswith("== ")] == list(fin.STEPS)
    assert out.count("verify_shards.py") == 2 and "--stamp" in out and "--stamped" in out
    assert "--special-start" not in out and "--forced-rows" not in out
    assert "(does not run: s3 is null)" in out and "s3_readback.py" not in out
    write(path, {**config, "s3": "s3://made-up-bucket/corpus/shared/run"})
    assert fin.main(["--config", str(path), "--plan"]) == 0
    out = capsys.readouterr().out
    assert "s3_readback.py" in out and "--sync-stamped" in out and "--s3 s3://made-up-bucket/corpus/shared/run" in out
    assert not (REPO / config["out"]).exists()


def test_indic3s_forced_rows_go_to_verify_shards_as_given():
    sh = {"tokenizer": "t.json", "tokenizer_sha256": "s", "vocab_size": 1287967, "eos_id": 130822, "special_start": 130725,
          "special_end": 131072, "forced_rows": 12, "forced_start": 1131072, "forced_placeholders": "spec.json"}
    argv = fin.spec_argv(sh)
    assert argv[argv.index("--forced-rows") + 1] == "12" and argv[argv.index("--forced-start") + 1] == "1131072"
    assert argv[argv.index("--forced-placeholders") + 1] == "spec.json"
    assert argv[argv.index("--special-start") + 1] == "130725" and argv[argv.index("--special-end") + 1] == "131072"


def test_every_flag_the_steps_get_is_one_their_scripts_take(setup, monkeypatch):
    """The commands are checked against each script's own argparse, so a renamed option fails here, not at run time."""
    import argparse
    path, config = setup
    cfg, r2b = fin.load_config(path)
    cfg["s3"] = "s3://made-up-bucket/corpus/shared/run"  # so step 7 has its command too
    parts = fin.queue_parts(cfg["queue"])
    cmds = fin.commands(cfg, r2b, parts, fin.sample_of(cfg, parts))
    assert set(cmds) == set(fin.STEPS) and all(cmds.values())
    seen = {}

    class Stop(Exception):
        pass

    def capture(self, args=None, namespace=None):
        seen["ns"] = argparse.ArgumentParser.parse_known_args(self, args, namespace)
        raise Stop

    import importlib.util
    for step, cs in cmds.items():
        script = REPO / cs[0][2]
        spec = importlib.util.spec_from_file_location(f"_fin_{step}", script)
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.syspath_prepend(str(script.parent))
        spec.loader.exec_module(mod)
        monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture)
        with pytest.raises(Stop):
            mod.main(cs[0][3:])
        monkeypatch.undo()
        ns, unknown = seen.pop("ns")
        assert unknown == [], (step, unknown)


def test_a_sample_that_is_not_the_rules_choice_is_refused(setup, tmp_path):
    path, config = setup
    f = REPO / config["verify_sample"]
    d = json.loads(f.read_text())
    d["parts"]["pk-a"] = "pk-a--part-00001"   # not the first part id of pk-a
    f.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(fin.Refused, match="not the rule's choice for this queue \\(packs \\['pk-a'\\]\\)"):
        fin.sample_of(config, fin.queue_parts(config["queue"]))
    d["rule"] = "any part"
    f.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(fin.Refused, match="not a verify_sample/1 sample made with this rule"):
        fin.sample_of(config, fin.queue_parts(config["queue"]))


def test_the_sample_is_the_first_part_id_of_each_pack(tmp_path):
    q = tmp_path / "q.jsonl"
    q.write_text("".join(json.dumps({"part": p}) + "\n" for p in
                         ["en-dclm--b.parquet", "code-go--x__part-00010.parquet", "en-dclm--a.parquet",
                          "code-go--x__part-00002.parquet"]), encoding="utf-8")
    s = vs.plan(q)
    assert s["parts"] == {"code-go": "code-go--x__part-00002.parquet", "en-dclm": "en-dclm--a.parquet"}
    assert s["queue_sha256"] == sha(q) and s["rule"] == vs.RULE
    q.write_text(json.dumps({"part": "no-pack-here"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="has no pack"):
        vs.plan(q)


def test_the_keep_stage_passes_the_shards_on_and_keeps_only_a_sampled_part(tmp_path):
    shards, clean = tmp_path / "shards", tmp_path / "clean"
    (shards / "parts").mkdir(parents=True)
    (shards / "s.bin").write_bytes(b"x")
    (shards / "parts" / "p.json").write_text("{}")
    for f in ("train/pk/part-00000.parquet", "minhash/train/pk/part-00000.sig.npy", "reports/train/pk/part-00000.parquet.json"):
        (clean / f).parent.mkdir(parents=True, exist_ok=True)
        (clean / f).write_bytes(b"c")
    sample = tmp_path / "sample.json"
    sample.write_text(json.dumps({"format": vs.FORMAT, "rule": vs.RULE, "parts": {"pk": "pk--part-00000"}}))
    assert vs.main(["keep", "--sample", str(sample), "--part", "pk--part-00001", "--shards", str(shards),
                    "--final", str(clean), "--out", str(tmp_path / "o1")]) == 0
    assert sorted(p.relative_to(tmp_path / "o1").as_posix() for p in (tmp_path / "o1").rglob("*") if p.is_file()) == \
        ["parts/p.json", "s.bin"]
    assert vs.main(["keep", "--sample", str(sample), "--part", "pk--part-00000", "--shards", str(shards),
                    "--final", str(clean), "--out", str(tmp_path / "o2")]) == 0
    assert sorted(p.relative_to(tmp_path / "o2").as_posix() for p in (tmp_path / "o2").rglob("*") if p.is_file()) == \
        ["final_sample/train/pk/part-00000.parquet", "parts/p.json", "s.bin"]
    (clean / "train/pk/part-00000.parquet").unlink()
    assert vs.main(["keep", "--sample", str(sample), "--part", "pk--part-00000", "--shards", str(shards),
                    "--final", str(clean), "--out", str(tmp_path / "o3")]) == 1


def test_the_stage_template_keeps_the_sample_and_uploads_it():
    t = json.loads((REPO / "teams/02-data-b/pipeline/stages_team1_template.json").read_text(encoding="utf-8"))
    last = t["stages"][-1]
    assert last["name"] == "keep_sample" and "teams/01-data-a/pipeline/verify_sample.py" in last["cmd"]
    assert last["cmd"][last["cmd"].index("--part") + 1] == "{part}" and last["cmd"][last["cmd"].index("--shards") + 1] == "{in}"
    import fnmatch
    for name in ("part-00000.parquet", "x.dump.md"):   # the kept cleaned part, and the dump verify_shards.py requires
        assert any(fnmatch.fnmatchcase(name, p) for p in t["upload"]), name


def test_the_receipt_is_written_again_when_windows_holds_the_old_one_for_a_moment(tmp_path, monkeypatch):
    real, calls = fin.os.replace, []

    def busy(src, dst):
        calls.append(dst)
        if len(calls) < 3:
            raise PermissionError("[WinError 5] Access is denied")
        return real(src, dst)

    monkeypatch.setattr(fin.os, "replace", busy)
    monkeypatch.setattr(fin.time, "sleep", lambda s: None)
    fin.write_receipt(tmp_path, {"status": "complete"})
    assert len(calls) == 3 and json.loads((tmp_path / fin.RECEIPT).read_text()) == {"status": "complete"}
    assert [p.name for p in tmp_path.iterdir()] == [fin.RECEIPT]



# --- step 7: the stamped part manifests synced up, then the S3 read-back (Kunal on #1546, 7 Dec) ------------------------------

S3 = "s3://made-up-bucket/corpus/shared/run"


def s3_report(config, **change):
    """A read-back receipt as s3_readback.py --store writes it, for the link checks."""
    queue = REPO / config["queue"]
    rep = {"mode": "store", "s3": S3, "queue_sha256": sha(queue), "queue_parts": 3, "verified": True, "problems": [],
           "counts": {"parts": 3, "objects": 60, "ok": 60, "failed": 0, "restamped": 3, "bytes": 1, "synced": 3}}
    for k, v in change.items():
        (rep["counts"] if k in rep["counts"] else rep)[k] = v
    f = REPO / config["out"] / "s3_readback" / "receipt.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(rep), encoding="utf-8")


@pytest.mark.parametrize("change, message", [
    ({}, None),
    ({"verified": False, "problems": ["x: sha256 mismatch"]}, "not verified"),
    ({"s3": "s3://made-up-bucket/other"}, "not this run's"),
    ({"queue_sha256": "0" * 64}, "another queue"),
    ({"parts": 2}, "covers 2 of 3"),
    ({"restamped": 2}, "2 stamped part manifests read back"),
])
def test_the_read_back_links(setup, change, message):
    path, config = setup
    config = {**config, "s3": S3}
    write(path, config)
    cfg, r2b = fin.load_config(path)
    s3_report(config, **change)
    parts = fin.queue_parts(cfg["queue"])
    if message is None:
        got = fin.check_step("s3_readback", cfg, r2b, parts, {})
        assert got["restamped"] == 3 and got["synced"] == 3
    else:
        with pytest.raises(fin.Failed, match=message):
            fin.check_step("s3_readback", cfg, r2b, parts, {})


def test_the_whole_phase_against_s3_syncs_the_stamped_manifests_and_reads_everything_back(setup, monkeypatch):
    """Every step for real, step 7 against moto's S3 server (the subprocess reaches it through AWS_ENDPOINT_URL): S3 holds
    the store as the workers uploaded it, before the stamp. Step 7 uploads the 3 stamped part manifests, and only those,
    then reads every object back: 3 restamped, every part covered."""
    server = pytest.importorskip("moto.server")
    boto3 = pytest.importorskip("boto3")
    path, config = setup
    srv = server.ThreadedMotoServer(port=0, verbose=False)
    srv.start()
    try:
        host, port = srv.get_host_and_port()
        url = f"http://{host}:{port}"
        for k, v in (("AWS_ACCESS_KEY_ID", "testing"), ("AWS_SECRET_ACCESS_KEY", "testing"), ("AWS_DEFAULT_REGION", "us-east-1"),
                     ("AWS_ENDPOINT_URL", url)):
            monkeypatch.setenv(k, v)  # moto's made-up credentials and its local server
        c = boto3.client("s3", endpoint_url=url, region_name="us-east-1")
        c.create_bucket(Bucket="made-up-bucket")
        store = REPO / config["store"]
        for p in store.rglob("*"):
            if p.is_file():
                c.upload_file(str(p), "made-up-bucket", f"corpus/shared/run/{p.relative_to(store).as_posix()}")
        write(path, {**config, "s3": S3})
        assert fin.main(["--config", str(path)]) == 0
        r = receipt(config)
        step = r["steps"]["s3_readback"]
        assert r["status"] == "complete" and step["status"] == "passed" and step["exit"] == [0]
        assert step["checked"]["restamped"] == 3 and step["checked"]["synced"] == 3
        rb = json.loads((REPO / config["out"] / "s3_readback" / "receipt.json").read_text(encoding="utf-8"))
        assert sorted(o["key"].rsplit("/", 1)[-1] for o in rb["sync"]["objects"]) == \
            ["part-00000.parquet.json", "part-00000.parquet.json", "part-00001.parquet.json"]
        for pack, n, *_ in PARTS:   # S3 now holds each stamped manifest
            key = f"corpus/shared/run/out/{part_id(pack, n)}/parts/train/{pack}/part-{n:05d}.parquet.json"
            assert json.loads(c.get_object(Bucket="made-up-bucket", Key=key)["Body"].read())["drop_list"]["status"] == "applied"
        assert fin.main(["--config", str(path)]) == 0   # a resume uploads the same stamped bytes again and reads back the same
        rb = json.loads((REPO / config["out"] / "s3_readback" / "receipt.json").read_text(encoding="utf-8"))
        assert rb["counts"]["synced"] == 3 and rb["verified"]  # the stamped bytes still differ from the upload list
    finally:
        srv.stop()
