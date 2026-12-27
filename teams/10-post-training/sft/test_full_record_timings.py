"""The record of `sft_v1_records.py full`: the peak memory in MiB on Linux and macOS, and the conversion timings of a set
that a second run reuses instead of converting (seen by Team 1 while running tests on the post-training lane: max_rss_mb
0.1 for a conversion of about 100 MB, and rows_per_s 902,483,060 after a reuse).

Uses the fake converter of test_full_resume.py."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sft_v1_records as rec  # noqa: E402
from test_full_resume import args, env  # noqa: E402,F401  (env is the fixture)


def record(tmp_path):
    return json.loads((tmp_path / "rec" / "set.full.record.json").read_text())


def test_max_rss_mb_reads_kilobytes_on_linux_and_bytes_on_macos(monkeypatch):
    monkeypatch.setattr(rec.sys, "platform", "linux")
    assert rec.max_rss_mb(SimpleNamespace(ru_maxrss=102_400)) == 100.0          # 102,400 KB
    monkeypatch.setattr(rec.sys, "platform", "darwin")
    assert rec.max_rss_mb(SimpleNamespace(ru_maxrss=104_857_600)) == 100.0      # 104,857,600 bytes


def test_a_reused_set_keeps_the_timings_of_the_run_that_converted_it(env, monkeypatch):
    assert rec.cmd_full(args(env)) == 0
    first = record(env)
    assert first["reused"] is False and first["convert"]["wall_s"] is not None and first["rows_per_s_convert"] is not None
    first["convert"]["wall_s"], first["rows_per_s_convert"] = 12.5, 400.0         # recognisable values, as a real conversion would leave
    (env / "rec" / "set.full.record.json").write_text(json.dumps(first))
    assert rec.cmd_full(args(env)) == 0                                            # the namespace is finished: nothing is converted
    second = record(env)
    assert second["reused"] is True
    assert second["convert"] == first["convert"] and second["rows_per_s_convert"] == 400.0
    assert second["tokens_per_s_convert"] == first["tokens_per_s_convert"]


def test_a_reused_set_without_the_record_of_its_conversion_has_no_timings(env):
    assert rec.cmd_full(args(env)) == 0
    (env / "rec" / "set.full.record.json").unlink()
    assert rec.cmd_full(args(env)) == 0
    second = record(env)
    assert second["reused"] is True and second["rows_per_s_convert"] is None and second["tokens_per_s_convert"] is None
    assert set(second["convert"].values()) == {None}


def test_a_record_of_other_content_is_not_borrowed(env):
    assert rec.cmd_full(args(env)) == 0
    first = record(env)
    first["content_sha256"] = "0" * 64
    (env / "rec" / "set.full.record.json").write_text(json.dumps(first))
    assert rec.cmd_full(args(env)) == 0
    assert record(env)["rows_per_s_convert"] is None
