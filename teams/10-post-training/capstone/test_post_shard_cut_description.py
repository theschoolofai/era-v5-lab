"""The cutter passes Team 1's descriptive manifest fields to every shard of a cut (G10; `--pack-id`, `--language`, ... of post_shard_cut.py).

The values are the caller's: the cutter does not know a set's language or lane and never guesses it (null when not given). These tests pin that the
fields reach every shard manifest and the release, that a malformed value stops the run before any file is made, that the command line takes each flag,
and that TSAI's shard checks (`adapters/run_checks.py` SHARD-01, SHARD-03, DATA-06) pass on a whole cut.

    python -m pytest capstone/test_post_shard_cut_description.py -q

Needs Team 5's stand-in harness (as test_post_shard_cut.py does) and pyarrow. Not covered: what the values should be (asked on #2101).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("pyarrow")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    import test_post_shard_cut as base
    from test_post_shard_cut import native_standin, recs  # noqa: F401  (fixtures)
    from test_sft_g5_resume import deterministic, standin  # noqa: F401  (fixtures)
except ImportError as exc:
    pytest.skip(f"Team 5 harness not available: {exc}", allow_module_level=True)
import post_shard as ps  # noqa: E402
import post_shard_cut as cut  # noqa: E402

def legacy_cut(records, out, **over):
    """These tests state a pack_id of their own, which a one-set-per-shard cut refuses (test_post_shard_cut_sets.py): they cut with --mixed-sets."""
    return base._cut(records, out, one_set_per_shard=False, **over)


DESC = {"pack_id": "post-sft", "dataset_version": "post-v1", "language": "multi", "script": "multi", "domain": "chat",
        "capability_lane": "instruction", "split": "train", "programming_language": None, "translation_provenance": "native"}
FLAGS = {"pack_id": "--pack-id", "dataset_version": "--dataset-version", "language": "--language", "script": "--script", "domain": "--domain",
         "capability_lane": "--capability-lane", "split": "--split", "programming_language": "--programming-language",
         "translation_provenance": "--translation-provenance"}


def manifests(folder, rel):
    return [json.loads((Path(folder) / f"{s['shard_id']}.json").read_text(encoding="utf-8")) for s in rel["shards"]]


def test_every_shard_of_a_cut_and_the_release_carry_the_description(tmp_path, recs):
    d, rows = recs
    rel = legacy_cut([base._write(tmp_path / "a.jsonl", rows)], tmp_path / "out", max_tokens=300, description=DESC)
    assert len(rel["shards"]) > 1                                                  # several shards: each one carries it
    for m in manifests(tmp_path / "out", rel):
        assert {k: m[k] for k in ps.DESCRIPTION_KEYS} == DESC and m["schema_version"] == "shard-v1"
    assert rel["description"] == DESC
    assert json.loads((tmp_path / "out" / "release.manifest").read_text(encoding="utf-8"))["description"] == DESC


def test_without_a_description_every_field_is_null_and_nothing_is_guessed(tmp_path, recs):
    d, rows = recs
    rel = legacy_cut([base._write(tmp_path / "a.jsonl", rows)], tmp_path / "out")
    assert rel["description"] == {k: None for k in ps.DESCRIPTION_KEYS}
    for m in manifests(tmp_path / "out", rel):
        assert all(m[k] is None for k in ps.DESCRIPTION_KEYS if k != "split")
        assert m["split"] == "train"                                  # not guessed: the records carry that label themselves


def test_a_partial_description_leaves_the_rest_null(tmp_path, recs):
    d, rows = recs
    rel = legacy_cut([base._write(tmp_path / "a.jsonl", rows)], tmp_path / "out", description={"pack_id": "x", "split": "train"})
    assert rel["description"]["pack_id"] == "x" and rel["description"]["split"] == "train" and rel["description"]["language"] is None


@pytest.mark.parametrize("bad", [{"colour": "red"}, {"language": ""}, {"language": 3}, {"split": "test"}, {"translation_provenance": "machine"}])
def test_a_malformed_description_stops_the_run_before_any_file_is_made(tmp_path, recs, bad):
    d, rows = recs
    with pytest.raises(cut.CutError):
        legacy_cut([base._write(tmp_path / "a.jsonl", rows)], tmp_path / "out", description=bad)
    assert not (tmp_path / "out").exists() and not (tmp_path / "out.tmp").exists()


def test_the_description_does_not_change_the_documents_or_the_token_counts(tmp_path, recs):
    d, rows = recs
    a = legacy_cut([base._write(tmp_path / "a.jsonl", rows)], tmp_path / "o1")
    b = legacy_cut([base._write(tmp_path / "b.jsonl", rows)], tmp_path / "o2", description=DESC)
    for key in ("records_in", "documents", "tokens", "trained_tokens"):
        assert a[key] == b[key]
    pins = dict(expect_dictionary_sha256=base.D, expect_encoder_sha256=base.E, expect_vocab_size=base.nat.VALID)
    assert [r["input_ids"] for r in ps.read_rows(tmp_path / "o1", **pins)] == [r["input_ids"] for r in ps.read_rows(tmp_path / "o2", **pins)]


def test_the_same_cut_twice_gives_byte_identical_manifests(tmp_path, recs):
    d, rows = recs
    ra = legacy_cut([base._write(tmp_path / "a.jsonl", rows)], tmp_path / "o1", description=DESC)
    legacy_cut([base._write(tmp_path / "b.jsonl", rows)], tmp_path / "o2", description=DESC)
    for s in ra["shards"]:
        assert (tmp_path / "o1" / f"{s['shard_id']}.json").read_bytes() == (tmp_path / "o2" / f"{s['shard_id']}.json").read_bytes()


def test_the_command_line_takes_one_flag_per_field(tmp_path, recs, capsys):
    d, rows = recs
    a = base._write(tmp_path / "a.jsonl", rows)
    argv = ["--records", str(a), "--out", str(tmp_path / "out"), "--dictionary-sha256", base.D, "--encoder-sha256", base.E, "--tokenizer-sha256", base.TOK]
    for key, flag in FLAGS.items():
        if DESC[key] is not None:
            argv += [flag, DESC[key]]
    assert cut.main(argv + ["--mixed-sets"]) == 0
    capsys.readouterr()
    rel = json.loads((tmp_path / "out" / "release.manifest").read_text(encoding="utf-8"))
    assert rel["description"] == DESC
    assert all({k: m[k] for k in ps.DESCRIPTION_KEYS} == DESC for m in manifests(tmp_path / "out", rel))


def test_the_command_line_without_the_flags_gives_null_fields(tmp_path, recs, capsys):
    d, rows = recs
    a = base._write(tmp_path / "a.jsonl", rows)
    assert cut.main(["--records", str(a), "--out", str(tmp_path / "out"), "--dictionary-sha256", base.D, "--encoder-sha256", base.E,
                     "--tokenizer-sha256", base.TOK]) == 0
    capsys.readouterr()
    assert json.loads((tmp_path / "out" / "release.manifest").read_text(encoding="utf-8"))["description"] == {k: None for k in ps.DESCRIPTION_KEYS}


def test_the_command_line_refuses_a_bad_value_without_writing(tmp_path, recs):
    d, rows = recs
    a = base._write(tmp_path / "a.jsonl", rows)
    with pytest.raises(cut.CutError, match="split"):
        cut.main(["--records", str(a), "--out", str(tmp_path / "out"), "--dictionary-sha256", base.D, "--encoder-sha256", base.E,
                  "--tokenizer-sha256", base.TOK, "--split", "test"])
    assert not (tmp_path / "out").exists()


@pytest.fixture(scope="module")
def run_checks():
    spec = importlib.util.spec_from_file_location("run_checks_for_cut", HERE.parent / "adapters" / "run_checks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tsais_shard_checks_pass_on_a_whole_cut(tmp_path, recs, run_checks, monkeypatch):
    d, rows = recs
    rel = legacy_cut([base._write(tmp_path / "a.jsonl", rows)], tmp_path / "out", max_tokens=300, description=DESC)
    monkeypatch.setattr(run_checks.ARGS, "shards", str(tmp_path / "out"))
    got = {c: run_checks.CHECKS[c]() for c in ("TOK-02", "TOK-03", "SHARD-01", "SHARD-03", "DATA-06")}
    assert {c: r[0] for c, r in got.items()} == {c: "PASS" for c in got}, got
    assert f"{len(rel['shards'])} shard manifests" in got["SHARD-01"][1]


def test_the_release_file_is_not_read_by_the_checks_as_a_shard_manifest(tmp_path, recs, run_checks, monkeypatch):
    d, rows = recs
    legacy_cut([base._write(tmp_path / "a.jsonl", rows)], tmp_path / "out", description=DESC)
    monkeypatch.setattr(run_checks.ARGS, "shards", str(tmp_path / "out"))
    assert "1 shard manifests" in run_checks.CHECKS["SHARD-01"]()[1]
