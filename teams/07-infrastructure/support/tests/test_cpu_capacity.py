"""CPU capacity checks. Run: python -m pytest -q support/tests/test_cpu_capacity.py"""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "..")]
from cost import cpu_capacity as cc  # noqa: E402


# corpus-v1's returned files reach main with Team 1's results PR (#1106); until then these tests are skipped, not failed
CORPUS_V1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "01-data-a", "jobs", "results",
                         "2026-11-19-first-training", "shards_summary.json")
needs_corpus_v1 = pytest.mark.skipif(not os.path.exists(CORPUS_V1),
                                     reason="corpus-v1's returned files are not in the repository yet (Team 1, #1106)")


def inputs():
    return {"supply": {"name": "S", "raw_tokens": 3600 * 3600, "cleaned_tokens": 3600 * 7200, "source": "s"},
            "node": {"gpus": 8, "boxes_vcpu": [2, 4]},
            "cpu": {"rates": [{"stage": "a", "input": "raw", "tokens": 3600, "seconds": 1, "cores": 2,
                               "machine": "m", "source": "s", "caveats": "c"},
                              {"stage": "b", "input": "cleaned", "tokens": 7200, "seconds": 2, "cores": 1,
                               "machine": "m", "source": "s", "caveats": "c"}],
                    "scenarios": [{"name": "n", "raw": 3600 * 1800, "cleaned": 3600 * 3600, "source": "s"},
                                  {"name": "supply", "from_supply": True}],
                    "download": {"stored_bytes": 450e9, "source": "s", "bandwidths_gbit_s": [1]}}}


def run_files(tmp_path):
    """A small run: 2 stages in its manifest, 1,000 train + 200 validation shard tokens, F2 parts in a CSV."""
    manifest = {"stages": [{"stage": "clean", "seconds": 10.0},
                           {"stage": "f2", "workers": 4, "wall_seconds": 5.0, "seconds": 5.1}]}
    summary = {"parts": {"train/a/p.parquet": {"status": "written", "tokens": 1000},
                         "heldout/a/p.parquet": {"status": "written", "tokens": 200},
                         "train/b/p.parquet": {"status": "empty"}}}
    (tmp_path / "m.json").write_text(json.dumps(manifest))
    (tmp_path / "s.json").write_text(json.dumps(summary))
    (tmp_path / "f2.csv").write_text("split,pack,part,rows,dropped_by_f2,seconds\n"
                                     "train,a,p,1,0,8.0\ntrain,b,p,1,0,2.0\nheldout,a,p,1,0,4.0\n")
    return {"label": "test run", "machine": "box", "pipeline_manifest": str(tmp_path / "m.json"),
            "shards_summary": str(tmp_path / "s.json"), "f2_part_seconds": str(tmp_path / "f2.csv")}


def test_rate_and_core_hours():
    p = cc.plan(inputs())
    assert [r["tokens_per_core_s"] for r in p["rates"]] == [1800, 3600]
    a, b = p["scenarios"][0]["stages"]
    assert a["tokens"] == 3600 * 1800 and a["core_hours"] == pytest.approx(1.0)   # raw input for "a"
    assert b["tokens"] == 3600 * 3600 and b["core_hours"] == pytest.approx(1.0)   # cleaned input for "b"
    s = p["scenarios"][0]
    assert s["core_hours"] == pytest.approx(2.0) and s["hours_on"] == {"2": pytest.approx(1.0), "4": pytest.approx(0.5)}
    sup = p["scenarios"][1]                                                       # from the supply section
    assert [x["tokens"] for x in sup["stages"]] == [3600 * 3600, 3600 * 7200]
    assert p["download"]["hours_at"]["1"] == pytest.approx(1.0)                  # 450 GB x 8 / 1 Gbit/s = 3,600 s


def test_total_as_built_and_unsized_download():
    """A stage that does not run as built at a scenario's size is left out of a second total; datasets with no size
    are estimated at the sized ones' bytes per token."""
    data = inputs()
    data["cpu"]["scenarios"][1].update(not_as_built=["a"], not_as_built_reason="r")
    data["cpu"]["download"].update(unsized_tokens=3600 * 900, unsized_source="s")  # a quarter of the raw tokens
    p = cc.plan(data)
    sup = p["scenarios"][1]
    assert sup["core_hours_as_built"] == pytest.approx(sup["core_hours"] - sup["stages"][0]["core_hours"])
    assert p["download"]["sized_token_share"] == pytest.approx(0.75)
    assert p["download"]["hours_at_all_estimate"]["1"] == pytest.approx(4 / 3)
    assert "| Total without a |" in cc.report(p)
    data["cpu"]["scenarios"][1]["not_as_built"] = ["nope"]
    with pytest.raises(ValueError):
        cc.plan(data)


def test_rates_from_a_run(tmp_path):
    data = inputs()
    data["cpu"]["run"] = run_files(tmp_path)
    data["cpu"]["rates"] = [
        {"stage": "clean", "input": "raw", "from_run": {"stage": "clean", "workers": 2}, "source": "s", "caveats": "c"},
        {"stage": "F2", "input": "cleaned", "from_run": {"stage": "f2", "busy_seconds": "f2_part_seconds", "split": "train"},
         "source": "s", "caveats": "c"}]
    data["cpu"]["scenarios"] = [{"name": "run", "from_run": True}]
    p = cc.plan(data, cc.load_run(data["cpu"]["run"]))
    clean, f2 = p["rates"]
    assert clean["tokens_per_core_s"] == pytest.approx(1200 / (10.0 * 2))        # all shard tokens / (seconds x workers)
    assert f2["tokens_per_core_s"] == pytest.approx(1000 / 10.0)                # train tokens / train worker-seconds
    assert f2["efficiency"] == pytest.approx(14.0 / (4 * 5.0))                  # all worker-seconds / (workers x wall)
    s = p["scenarios"][0]
    assert s["stages"][0]["tokens"] == 1200
    assert s["stages"][0]["core_hours"] * 3600 == pytest.approx(20.0)           # gives back seconds x workers
    data["cpu"]["rates"][0]["from_run"] = {"stage": "clean"}                     # no workers in the run, none given
    with pytest.raises(ValueError):
        cc.plan(data, cc.load_run(data["cpu"]["run"]))


def test_measured_efficiency_row(tmp_path):
    """Only the stage with a measured pool efficiency is slowed down in the "measured" total."""
    data = inputs()
    data["cpu"]["run"] = run_files(tmp_path)
    data["cpu"]["rates"].append({"stage": "F2", "input": "cleaned", "source": "s", "caveats": "c",
                                 "from_run": {"stage": "f2", "busy_seconds": "f2_part_seconds", "split": "train"}})
    p = cc.plan(data, cc.load_run(data["cpu"]["run"]))
    s = p["scenarios"][0]
    a, b, f2 = s["stages"]
    eff = p["rates"][2]["efficiency"]
    assert "hours_on_measured" not in a and "hours_on_measured" not in b
    assert f2["hours_on_measured"]["2"] == pytest.approx(f2["hours_on"]["2"] / eff)
    assert s["hours_on_with_measured"]["2"] == pytest.approx(
        a["hours_on"]["2"] + b["hours_on"]["2"] + f2["hours_on"]["2"] / eff)


def test_minhash_and_shard_stage_from_a_run(tmp_path):
    """Workers from a settings file, capped at the machine's vCPUs; shard writers' per-part seconds x their threads."""
    spec = run_files(tmp_path)
    m = json.loads((tmp_path / "m.json").read_text())
    m["stages"] += [{"stage": "overlap", "seconds": 6.0}, {"stage": "shards", "seconds": 5.0}]
    (tmp_path / "m.json").write_text(json.dumps(m))
    s = json.loads((tmp_path / "s.json").read_text())
    s["parts"]["train/a/p.parquet"]["seconds"] = 3.0         # per-part writer seconds (shards_summary.json since #823)
    s["parts"]["heldout/a/p.parquet"]["seconds"] = 1.0
    (tmp_path / "s.json").write_text(json.dumps(s))
    (tmp_path / "minhash.json").write_text(json.dumps({"workers": 16}))
    spec["vcpus"] = 8
    run = cc.load_run(spec)
    minhash = cc.rate({"stage": "MinHash", "input": "cleaned", "source": "s",
                       "from_run": {"stage": "overlap", "workers": {"json": str(tmp_path / "minhash.json")}}}, run)
    assert minhash["tokens_per_core_s"] == pytest.approx(1200 / (6.0 * 8))  # 16 workers on 8 vCPUs: 8 cores
    assert "16 workers on 8 vCPUs" in minhash["formula"]
    shards = cc.rate({"stage": "tokenize", "input": "cleaned", "source": "s",
                      "from_run": {"stage": "shards", "busy_seconds": "shard_parts", "workers": 4}}, run)
    assert shards["tokens_per_core_s"] == pytest.approx(1200 / ((3.0 + 1.0) * 2))  # 8 vCPUs / 4 writers = 2 threads
    assert shards["efficiency"] == pytest.approx(8.0 / (8 * 5.0))
    no_seconds = {**spec, "shards_summary": str(tmp_path / "plain.json")}
    (tmp_path / "plain.json").write_text(json.dumps({"parts": {"train/a/p.parquet": {"status": "written", "tokens": 5}}}))
    with pytest.raises(ValueError):                           # a summary from before #823 has no per-part seconds
        cc.rate({"stage": "t", "from_run": {"stage": "shards", "busy_seconds": "shard_parts", "workers": 1}},
                cc.load_run(no_seconds))
    del spec["vcpus"]
    with pytest.raises(ValueError):                           # threads unknown: no vcpus and none given
        cc.rate({"stage": "t", "from_run": {"stage": "shards", "busy_seconds": "shard_parts", "workers": 4}},
                cc.load_run(spec))


@needs_corpus_v1
def test_committed_inputs_run_and_give_back_the_run():
    """The shared inputs file runs on corpus-v1's returned files, and its corpus-v1 scenario gives back the run's own
    worker-seconds: clean and MinHash from their summaries, F2 from the manifest."""
    data = json.load(open(cc.DEFAULT_INPUTS))
    spec = data["cpu"]["run"]
    run = cc.load_run(spec)
    p = cc.plan(data, run)
    by = {x["stage"]: x for x in p["scenarios"][0]["stages"]}
    clean = json.load(open(cc.run_file(spec, "clean_job_summary.json")))
    overlap = json.load(open(cc.run_file(spec, "overlap_summary.json")))
    f2 = run["stages"]["f2"]
    assert by["clean"]["core_hours"] * 3600 == pytest.approx(clean["wall_seconds"] * clean["workers"])
    assert by["MinHash near-dup overlap"]["core_hours"] * 3600 == pytest.approx(overlap["wall_seconds"] * overlap["workers"])
    assert by["F2 benchmark-overlap check"]["core_hours"] * 3600 == pytest.approx(f2["seconds"] * f2["workers"])
    assert cc.main([]) == 0


def test_rate_from_a_stage_summary(tmp_path):
    """A stage whose wall time and workers are in its own summary file, not in the manifest."""
    spec = run_files(tmp_path)
    (tmp_path / "clean_summary.json").write_text(json.dumps({"wall_seconds": 4.0, "workers": 3}))
    run = cc.load_run(spec)
    r = cc.rate({"stage": "clean", "input": "raw", "source": "s",
                 "from_run": {"file": str(tmp_path / "clean_summary.json")}}, run)
    assert r["tokens_per_core_s"] == pytest.approx(1200 / (4.0 * 3)) and "x 3 workers" in r["formula"]
    with pytest.raises(ValueError):                           # a stage the manifest does not have
        cc.rate({"stage": "x", "from_run": {"stage": "nope", "workers": 1}}, run)


def test_cli(tmp_path, capsys):
    f = tmp_path / "in.json"
    f.write_text(json.dumps(inputs()))
    out = tmp_path / "out.json"
    assert cc.main(["--inputs", str(f), "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "### Measured rates" in text and "| **Total** | | **2.0** |" in text and "### Download" in text
    assert json.loads(out.read_text())["scenarios"][0]["core_hours"] == pytest.approx(2.0)
