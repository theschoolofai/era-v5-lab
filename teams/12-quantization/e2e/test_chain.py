"""Tests of chain.py with tiny files (no network, no weights).

    python -m pytest test_chain.py -q
"""
import hashlib, json, sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chain as ch  # noqa: E402

REV = "a" * 40


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def make_snapshot(tmp_path, body=b"weights"):
    d = tmp_path / "snap"; d.mkdir()
    (d / "model.safetensors").write_bytes(body)
    (d / "config.json").write_bytes(b"{}")
    return d


def listing(body=b"weights"):
    return {"model.safetensors": {"size": len(body), "lfs_sha256": sha(body)}, "config.json": {"size": 2, "lfs_sha256": None}}


def base_chain(tmp_path):
    c = {"model": "m/x", "revision": REV, "checkpoint": [], "stages": [], "scores": {}, "expect": {}}
    return ch.fetch(c, make_snapshot(tmp_path), listing())


def test_fetch_hashes_every_file_and_checks_the_lfs_one(tmp_path):
    c = base_chain(tmp_path)
    names = {f["name"]: f for f in c["checkpoint"]}
    assert names["model.safetensors"]["sha256"] == sha(b"weights") and names["config.json"]["hf_lfs_sha256"] is None


def test_fetch_refuses_a_file_that_differs_from_the_hf_hash(tmp_path):
    c = {"model": "m/x", "revision": REV, "checkpoint": [], "stages": [], "scores": {}, "expect": {}}
    with pytest.raises(SystemExit, match="differs from the"):
        ch.fetch(c, make_snapshot(tmp_path, b"tampered"), listing(b"weights"))


def test_fetch_refuses_a_size_mismatch_and_a_snapshot_without_lfs_file(tmp_path):
    c = {"model": "m/x", "revision": REV, "checkpoint": [], "stages": [], "scores": {}, "expect": {}}
    bad = listing(); bad["model.safetensors"]["lfs_sha256"] = None; bad["model.safetensors"]["size"] = 1
    with pytest.raises(SystemExit, match="Hugging Face lists 1"):
        ch.fetch(c, make_snapshot(tmp_path), bad)
    only_json = {"config.json": {"size": 2, "lfs_sha256": None}}
    d = tmp_path / "only"; d.mkdir(); (d / "config.json").write_bytes(b"{}")
    with pytest.raises(SystemExit, match="nothing ties it"):
        ch.fetch(c, d, only_json)


def test_init_refuses_a_branch_name(tmp_path):
    with pytest.raises(SystemExit):
        ch.init(tmp_path / "c.json", "m/x", "main")
    assert ch.init(tmp_path / "c.json", "m/x", REV)["revision"] == REV


def chain_with_stages(tmp_path):
    c = base_chain(tmp_path)
    snap = tmp_path / "snap"
    bf16 = tmp_path / "x-bf16.gguf"; bf16.write_bytes(b"bf16 gguf")
    q8 = tmp_path / "x-Q8_0.gguf"; q8.write_bytes(b"q8 gguf")
    ch.record(c, "convert", "llama.cpp convert", [snap / "model.safetensors", snap / "config.json"], [bf16], "bf16", True)
    ch.record(c, "quantize", "llama-quantize Q8_0", [bf16], [q8], "Q8_0", True)
    return c, bf16, q8


def test_a_complete_chain_verifies_and_files_are_rehashed(tmp_path):
    c, bf16, q8 = chain_with_stages(tmp_path)
    assert ch.problems(c) == []
    assert ch.problems(c, tmp_path) == []


def test_a_changed_file_is_caught_by_files(tmp_path):
    c, bf16, q8 = chain_with_stages(tmp_path)
    q8.write_bytes(b"q8 gguf, changed")
    assert any("differs from chain.json" in p for p in ch.problems(c, tmp_path))


def test_a_broken_link_is_caught(tmp_path):
    c, bf16, q8 = chain_with_stages(tmp_path)
    other = tmp_path / "other.gguf"; other.write_bytes(b"not made by the convert stage")
    out = tmp_path / "y-Q6_K.gguf"; out.write_bytes(b"q6")
    ch.record(c, "quantize", "llama-quantize Q6_K", [other], [out], "Q6_K", True)
    bad = ch.problems(c)
    assert len(bad) == 1 and "not the output of an earlier stage" in bad[0]


def test_two_outputs_with_the_same_bytes_under_different_names_are_flagged(tmp_path):
    c, bf16, q8 = chain_with_stages(tmp_path)
    same = tmp_path / "x-Q6_K.gguf"; same.write_bytes(b"q8 gguf")
    ch.record(c, "quantize", "llama-quantize Q6_K", [bf16], [same], "Q6_K", True)
    assert any("same sha256" in p for p in ch.problems(c))


def test_record_needs_inputs_and_outputs(tmp_path):
    c = base_chain(tmp_path)
    with pytest.raises(SystemExit):
        ch.record(c, "convert", "t", [], [tmp_path / "snap" / "config.json"], None, False)


def test_ingest_manifest_ties_the_stage_to_a_checkpoint_file(tmp_path):
    c = base_chain(tmp_path)
    man = {"files": {"model.safetensors": {"sha256": sha(b"w8"), "bytes": 2}, "config.json": {"sha256": sha(b"c"), "bytes": 1}}}
    ch.ingest_manifest(c, "w8a16", "gptq", sha(b"weights"), man, "w8a16/", True)
    assert ch.problems(c) == [] and [r["name"] for r in c["stages"][0]["outputs"]] == ["w8a16/config.json", "w8a16/model.safetensors"]
    assert c["stages"][0]["outputs_listed_by"]
    with pytest.raises(SystemExit, match="not a file of the checkpoint"):
        ch.ingest_manifest(c, "w8a16", "gptq", "0" * 64, man, "w8a16/", True)


def test_ingested_outputs_are_not_rehashed_from_files(tmp_path):
    c = base_chain(tmp_path)
    man = {"files": {"model.safetensors": {"sha256": sha(b"w8"), "bytes": 2}}}
    ch.ingest_manifest(c, "w8a16", "gptq", sha(b"weights"), man, "w8a16/", True)
    assert ch.problems(c, tmp_path) == []          # the files are not in tmp_path, and that is not a problem for a manifest-listed stage


def test_expect_checks_a_named_output(tmp_path):
    c, bf16, q8 = chain_with_stages(tmp_path)
    assert ch.problems(c, expect={"x-Q8_0.gguf": sha(b"q8 gguf")}) == []
    assert any("expected" in p for p in ch.problems(c, expect={"x-Q8_0.gguf": "1" * 64}))
    assert any("no such output" in p for p in ch.problems(c, expect={"nope": "1" * 64}))


def test_release_lists_only_release_files_with_what_they_were_built_from(tmp_path):
    c, bf16, q8 = chain_with_stages(tmp_path)
    c["stages"][0]["release"] = False                       # bf16 is an intermediate here
    ch.attach(c, "x", {"k3": 0.001})
    r = ch.release(c)
    assert [f["file"] for f in r["files"]] == ["x-Q8_0.gguf"] and r["files"][0]["built_from"] == [sha(b"bf16 gguf")]
    assert r["scores"] == {"x": {"k3": 0.001}} and r["checkpoint"][0]["file"] == "model.safetensors"
    with pytest.raises(SystemExit):
        ch.attach(c, "x", {})


def test_cli_roundtrip_verify_and_release(tmp_path, capsys):
    snap = make_snapshot(tmp_path)
    cj = tmp_path / "chain.json"
    ch.init(cj, "m/x", REV)
    c = ch.load(cj); ch.fetch(c, snap, listing()); ch.save(cj, c)
    bf16 = tmp_path / "b.gguf"; bf16.write_bytes(b"b")
    sys.argv = ["chain.py", "record", "--chain", str(cj), "--stage", "convert", "--tool", "t", "--input", str(snap / "model.safetensors"),
                "--output", str(bf16), "--format", "bf16", "--release"]
    assert ch.main() == 0
    sys.argv = ["chain.py", "verify", "--chain", str(cj), "--files", str(tmp_path), "--expect", f"b.gguf={sha(b'b')}"]
    assert ch.main() == 0 and "the chain holds" in capsys.readouterr().out
    sys.argv = ["chain.py", "release", "--chain", str(cj), "--out", str(tmp_path / "release.json")]
    assert ch.main() == 0 and json.loads((tmp_path / "release.json").read_text())["files"][0]["format"] == "bf16"
    bf16.write_bytes(b"changed")
    sys.argv = ["chain.py", "verify", "--chain", str(cj), "--files", str(tmp_path)]
    assert ch.main() == 1


def test_prefix_keeps_the_score_files_of_two_formats_apart(tmp_path):
    c, bf16, q8 = chain_with_stages(tmp_path)
    for fmt, gguf in (("bf16", bf16), ("Q8_0", q8)):
        d = tmp_path / fmt; d.mkdir()
        f = d / "summary.json"; f.write_text(json.dumps({"format": fmt}))
        ch.record(c, "score", "eval_wide", [gguf], [f], fmt, False, prefix=f"{fmt}/")
    names = [r["name"] for s in c["stages"] if s["stage"] == "score" for r in s["outputs"]]
    assert names == ["bf16/summary.json", "Q8_0/summary.json"] and ch.problems(c, tmp_path) == []


def test_only_present_skips_deleted_files_but_not_changed_ones(tmp_path):
    c, bf16, q8 = chain_with_stages(tmp_path)
    q8.unlink()
    assert any("is missing" in p for p in ch.problems(c, tmp_path))
    assert ch.problems(c, tmp_path, only_present=True) == []
    bf16.write_bytes(b"changed")
    assert any("differs from chain.json" in p for p in ch.problems(c, tmp_path, only_present=True))


def test_compact_scores_keep_only_the_table_numbers():
    import scores_from_runs as sr
    tref = {"reference": "m@rev", "dtype": "bfloat16", "eps": 0.2, "formats": [
        {"format": "a", "outside": 0.01, "k3": 0.002, "top1_agreement": 0.98, "mean_abs_logratio": 0.1, "per_rollout": [1, 2, 3],
         "ci95_by_prompt": {"outside": [0.0, 0.02], "k3": [0.001, 0.003], "top1_agreement": [0.97, 0.99]}},
        {"format": "b", "outside": 0.4, "k3": 0.12, "top1_agreement": 0.8, "ci95_by_prompt": {"outside": [0.3, 0.5], "k3": [0.1, 0.14], "top1_agreement": [0.7, 0.9]}}]}
    c = sr.compact(tref, ["a"], "n")
    assert list(c["formats"]) == ["a"] and c["formats"]["a"]["k3_ci95"] == [0.001, 0.003] and "per_rollout" not in json.dumps(c) and c["note"] == "n"
    with pytest.raises(SystemExit, match="not in the file"):
        sr.compact(tref, ["zzz"], None)


def test_identical_score_files_of_two_formats_are_fine_but_identical_release_files_are_not(tmp_path):
    c, bf16, q8 = chain_with_stages(tmp_path)
    for fmt, gguf in (("bf16", bf16), ("Q8_0", q8)):
        d = tmp_path / fmt; d.mkdir()
        f = d / "belebele.samples.jsonl"; f.write_text("same per-item outcomes\n")           # the same bytes for both formats
        ch.record(c, "score", "eval_wide", [gguf], [f], fmt, False, prefix=f"{fmt}/")
    assert ch.problems(c) == []
    same = tmp_path / "x-Q6_K.gguf"; same.write_bytes(b"q8 gguf")                              # a "quantized" GGUF equal to the Q8_0 one
    ch.record(c, "quantize", "llama-quantize Q6_K", [bf16], [same], "Q6_K", True)
    assert any("same sha256" in p for p in ch.problems(c))


def test_release_marks_which_files_are_kept_and_refuses_unknown_names(tmp_path):
    c, bf16, q8 = chain_with_stages(tmp_path)
    r = ch.release(c, kept=["x-Q8_0.gguf"], kept_in="a private dataset")
    kept = {f["file"]: f["kept"] for f in r["files"]}
    assert kept == {"x-bf16.gguf": False, "x-Q8_0.gguf": True} and r["kept_in"] == "a private dataset"
    assert "kept" not in ch.release(c)["files"][0]                                          # without --kept the file list is as before
    with pytest.raises(SystemExit, match="not release files"):
        ch.release(c, kept=["nope.gguf"])


def test_summary_is_written_from_the_files_and_refuses_a_broken_chain(tmp_path):
    import summarize_chain as sm
    c, bf16, q8 = chain_with_stages(tmp_path)
    c["stages"][1]["release"] = True
    ch.attach(c, "rollout_mismatch_w8a16", {"limit_k3": 0.05, "note": "n", "formats": {"f": {"outside": 0.01, "outside_ci95": [0.0, 0.02], "k3": 0.001, "k3_ci95": [0.0005, 0.002],
                                                                                      "top1_agreement": 0.98, "top1_ci95": [0.97, 0.99]}}})
    rel = ch.release(c, kept=["x-Q8_0.gguf"], kept_in="private dataset")
    scores = [{"format": "bf16", "task": "mmlu", "n": 14042, "score": 53.0, "guard": "default"}, {"format": "Q8_0", "task": "mmlu", "n": 14042, "score": 53.0, "guard": "default"}]
    md = sm.render(c, rel, "x\n| Format | Task |\n|---|---|\n| Q8_0 | mmlu |\n", scores, {"gpu": "Tesla T4, 15360 MiB", "notebook_version": "v", "started": "a", "finished": "b", "run_by": "me"})
    assert "| `x-Q8_0.gguf` | quantize | yes |" in md and "no (hash only)" in md and "| Q8_0 | mmlu |" in md and "0.00100 [0.00050, 0.00200]" in md
    assert "x-bf16.gguf" in md and sm.pct(0.0158) == "1.58%"
    cj = tmp_path / "c.json"; c2 = json.loads(json.dumps(c)); c2["stages"][1]["inputs"][0]["sha256"] = "0" * 64; cj.write_text(json.dumps(c2))
    assert ch.problems(c2)


def test_named_inputs_keep_same_named_files_of_two_formats_apart(tmp_path):
    c, bf16, q8 = chain_with_stages(tmp_path)
    ins = []
    for fmt in ("bf16", "Q8_0"):
        d = tmp_path / fmt; d.mkdir(exist_ok=True)
        f = d / "mmlu.samples.jsonl"; f.write_text(f"rows of {fmt}\n"); ins.append((f"{fmt}/mmlu.samples.jsonl", f))
        ch.record(c, "score", "eval_wide", [bf16 if fmt == "bf16" else q8], [f], fmt, False, prefix=f"{fmt}/")
    out = tmp_path / "paired.md"; out.write_text("table\n")
    ch.record(c, "paired", "paired.py", [], [out], None, False, named_inputs=ins)
    paired = c["stages"][-1]
    assert [i["name"] for i in paired["inputs"]] == ["bf16/mmlu.samples.jsonl", "Q8_0/mmlu.samples.jsonl"] and ch.problems(c) == []
    with pytest.raises(SystemExit):
        ch.record(c, "paired", "t", [], [out], None, False)                                  # no input at all is still refused


def test_verify_flags_a_checkpoint_file_that_differs_from_the_huggingface_hash(tmp_path):
    """Mutation guard: verify must not rely on `fetch` alone; a chain.json edited after fetch must still fail."""
    c = base_chain(tmp_path)
    assert ch.problems(c) == []
    lfs = next(f for f in c["checkpoint"] if f["name"] == "model.safetensors")
    lfs["hf_lfs_sha256"] = "1" * 64
    assert any("differs from the one Hugging Face lists" in p for p in ch.problems(c))


def test_verify_notices_a_checkpoint_without_any_huggingface_hash_only_through_fetch(tmp_path):
    c = {"model": "m/x", "revision": REV, "checkpoint": [], "stages": [], "scores": {}, "expect": {}}
    assert any("no checkpoint files recorded" in p for p in ch.problems(c))


PAIRED = """Paired against **bf16**.

| Format | Task | n | Base | Format | Difference (95% CI) | b / c | McNemar p |
|---|---|---|---|---|---|---|---|
| Q6_K | mmlu | 14042 | 53.0 | 52.7 | -0.3 (-0.6 to -0.0) | 249 / 201 | 0.027 |
| Q8_0 | mmlu | 14042 | 53.0 | 53.0 | +0.0 (-0.2 to +0.3) | 142 / 145 | 0.906 |
| Q4_K_M | mmlu | 14042 | 53.0 | 51.5 | -1.5 (-2.0 to -1.0) | 728 / 514 | 0.000 |
| Q5_K_M | arc_challenge | 1172 | 39.7 | 39.9 | +0.3 (-0.8 to +1.3) | 17 / 20 | 0.743 |
"""


def test_reading_notes_flag_intervals_that_exclude_zero_and_k3_intervals_that_straddle_the_limit():
    import summarize_chain as sm
    rows = {(r["format"], r["task"]): r["excludes_zero"] for r in sm.paired_rows(PAIRED)}
    assert rows == {("Q6_K", "mmlu"): True, ("Q8_0", "mmlu"): False, ("Q4_K_M", "mmlu"): True, ("Q5_K_M", "arc_challenge"): False}
    chain = {"scores": {"rollout_mismatch_gguf": {"limit_k3": 0.05, "formats": {
        "Q8_0": {"k3": 0.0018, "k3_ci95": [0.0015, 0.0023]}, "Q4_K_M": {"k3": 0.04678, "k3_ci95": [0.03641, 0.06211]}}}}}
    notes = "\n".join(sm.reading_notes(PAIRED, chain))
    assert "Q6_K mmlu -0.3 (-0.6 to -0.0), p 0.027" in notes and "Q4_K_M mmlu -1.5 (-2.0 to -1.0), p < 0.001" in notes and "Q8_0 mmlu" not in notes
    assert "Q6_K passes" in notes and "excludes zero" in notes
    assert "Q4_K_M: the rollout k3 0.04678 has a 95% interval [0.03641, 0.06211] that straddles Team 10's limit of 0.05" in notes and "Q8_0: the rollout" not in notes
