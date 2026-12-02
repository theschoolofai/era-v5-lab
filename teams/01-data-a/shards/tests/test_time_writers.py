"""Tests for time_writers.py, the timing step for stages.shards.workers: tiny made-up packs, the real run_shards.py and
shard_writer.py with G6's baseline tokenizer (--any-tokenizer), as in test_run_shards.py.

  python -m pytest teams/01-data-a/shards/tests/test_time_writers.py
"""
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_run_shards as trs  # noqa: E402  (its fixtures run4 and table4; also puts shards/ and pipeline/ on the path)
from test_run_shards import fork_children, run4, table4  # noqa: E402,F401  (fixtures)
import time_writers as tw  # noqa: E402


def timing(run, table, work, *extra):
    return tw.main(["--input", str(run / "final"), "--manifest", str(run / "pipeline_manifest.json"), "--tokenizer", str(trs.BASE),
                    "--any-tokenizer", "--pack-table", str(table), "--work-dir", str(work), *extra])


def test_it_prints_tokens_per_second_for_each_number_of_writers_and_the_shards_are_the_same(run4, table4, tmp_path, capsys, monkeypatch):
    monkeypatch.delenv(tw.THREADS, raising=False)
    work = tmp_path / "timing"
    assert timing(run4, table4, work, "--workers", "1", "2", "4") == 0
    printed = capsys.readouterr().out
    assert "shards for every count: identical" in printed and "to be taken from it" in printed
    report = json.loads((work / "timing.json").read_text(encoding="utf-8"))
    rows = report["rows"]
    assert [r["workers"] for r in rows] == [1, 2, 4] and report["identical_shards"] is True
    assert {r["tokens"] for r in rows} == {rows[0]["tokens"]} and rows[0]["tokens"] > 0   # 4 packs x 2 train parts x 3 docs
    assert all(r["parts_written"] == 8 and r["exit_code"] == 0 for r in rows)
    for r in rows:
        assert r["tokens_per_second"] == round(r["tokens"] / r["wall_seconds"])
        assert r["tokens_per_second_per_writer"] == round(r["tokens"] / r["wall_seconds"] / r["workers"])
        assert r["peak_bound_mib"] == round(r["workers"] * r["peak_writer_mib"])
    assert [line.split()[0] for line in printed.splitlines() if line.split()[:1] in (["1"], ["2"], ["4"])] == ["1", "2", "4"]
    assert not any(p.is_dir() for p in work.iterdir())     # the shards are deleted once compared


def test_keep_leaves_each_count_in_its_own_folder_and_the_threads_setting_is_restored(run4, table4, tmp_path, monkeypatch):
    monkeypatch.setenv(tw.THREADS, "3")
    work = tmp_path / "timing"
    assert timing(run4, table4, work, "--workers", "1", "2", "--keep", "--pack", "pk-a") == 0
    assert sorted(p.name for p in work.iterdir() if p.is_dir()) == ["w1", "w2"]
    assert all((work / f"w{n}" / "pk-a-train-000000.bin").is_file() for n in (1, 2))
    assert not (work / "w1" / "pk-b-train-000000.bin").exists()      # --pack reached run_shards.py
    assert tw.os.environ[tw.THREADS] == "3"


def test_threads_option_sets_the_variable_for_every_count_and_puts_it_back(run4, table4, tmp_path, monkeypatch):
    monkeypatch.delenv(tw.THREADS, raising=False)
    seen = []
    real = tw.run_shards.main
    monkeypatch.setattr(tw.run_shards, "main", lambda argv: (seen.append(tw.os.environ.get(tw.THREADS)), real(argv))[1])
    assert timing(run4, table4, tmp_path / "t1", "--workers", "1", "2", "--threads", "1", "--pack", "pk-a") == 0
    assert seen == ["1", "1"] and tw.THREADS not in tw.os.environ
    seen.clear()
    assert timing(run4, table4, tmp_path / "t2", "--workers", "2", "--pack", "pk-a") == 0
    assert seen == [None]      # not set: run_shards.py chooses CPUs / workers, as the job does


def test_a_threads_value_in_the_environment_reaches_every_count_with_its_writer_count(run4, table4, tmp_path, monkeypatch):
    monkeypatch.setenv(tw.THREADS, "1")
    seen, real = [], tw.run_shards.main
    monkeypatch.setattr(tw.run_shards, "main",
                        lambda argv: (seen.append((tw.os.environ.get(tw.THREADS), argv[argv.index("--workers") + 1])), real(argv))[1])
    assert timing(run4, table4, tmp_path / "t", "--workers", "1", "2", "--pack", "pk-a") == 0
    assert seen == [("1", "1"), ("1", "2")] and tw.os.environ[tw.THREADS] == "1"


def test_a_folder_that_exists_and_bad_counts_are_refused(run4, table4, tmp_path):
    (tmp_path / "timing" / "w2").mkdir(parents=True)
    with pytest.raises(SystemExit, match="w2 exists already"):
        timing(run4, table4, tmp_path / "timing", "--workers", "1", "2", "--pack", "pk-a")
    for bad in (("--workers", "0"), ("--workers", "2", "2")):
        with pytest.raises(SystemExit, match="different whole numbers"):
            timing(run4, table4, tmp_path / "other", *bad)
    with pytest.raises(SystemExit, match="set by this script"):
        timing(run4, table4, tmp_path / "other", "--workers", "1", "--no-verify")


def test_shards_that_differ_between_counts_make_it_fail(run4, table4, tmp_path, capsys, monkeypatch):
    real = tw.run_shards.main
    calls = []

    def spoil(argv):
        code = real(argv)
        calls.append(code)
        if len(calls) == 2:                                 # the second count's output differs by one byte
            out = Path(argv[argv.index("--out") + 1])
            with (out / "pk-a-train-000000.bin").open("ab") as f:
                f.write(b"\0")
        return code
    monkeypatch.setattr(tw.run_shards, "main", spoil)
    assert timing(run4, table4, tmp_path / "timing", "--workers", "1", "2", "--pack", "pk-a") == 1
    assert "shards for every count: DIFFERENT" in capsys.readouterr().out


def test_a_count_that_writes_nothing_fails(run4, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tw, "cpus", lambda: (None, 4))      # macOS has no sched_getaffinity
    table = tmp_path / "only_pk_b.json"
    table.write_text(json.dumps({"packs": {"pk-b": trs.TABLE4["packs"]["pk-b"]}}), encoding="utf-8")
    assert timing(run4, table, tmp_path / "timing", "--workers", "1", "--pack", "pk-a") == 1     # pk-a has no table row: skipped
    out, err = capsys.readouterr()
    assert "failed or wrote no tokens" in err
    assert "no shards to compare" in out and "identical" not in out      # nothing was written, so nothing was compared
    assert "may use: n/a;" in out and "None" not in out.splitlines()[0]
