"""make_queues.sh / make_queue_one.sh fail closed (FL-002): the review's 'all helpers refuse -> exit 0 with an empty bundle' is now a failure."""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def setup(tmp_path, packs, builder_body):
    (tmp_path / "teams/02-data-b/supply").mkdir(parents=True)
    import shutil
    (tmp_path / "teams/02-data-b/pipeline/run").mkdir(parents=True)
    (tmp_path / "teams/02-data-b/pipeline/run/make_stream_queue.py").write_text("import sys\nsys.exit(3)   # not a stream pack\n")
    shutil.copy(HERE.parents[1] / "supply" / "catalog.py", tmp_path / "teams/02-data-b/supply/catalog.py")
    (tmp_path / "teams/02-data-b/supply/source_list_v1_files_t.csv").write_text("lane,pack_id,hub_id,revision,path,bytes,sha256,url\n" + "".join(f"lane,{p},x,r,data/f.parquet,1,{'a' * 64},u\n" for p in packs))
    caps = tmp_path / "caps.csv"
    caps.write_text("pack_id,queued\n" + "".join(f"{p},yes\n" for p in packs))
    build = tmp_path / "build.sh"
    build.write_text("#!/bin/bash\n" + builder_body)
    (tmp_path / "ledger.json").write_text("{}")
    env = dict(os.environ, PY=sys.executable, CAPS=str(caps), PILOT_LEDGER=str(tmp_path / "ledger.json"), HERE=str(HERE), BUILD_SCRIPT=str(build), JOBS="2")
    return env


GOOD = 'echo "{}" > "$QUEUE"; echo "{}" > "$QUEUE.admission.json"; echo "{}" > "$(dirname $QUEUE)/verify_sample.json"; exit 0\n'
BAD = 'echo "refused: fixture"; exit 2\n'


def run(tmp_path, env, **extra):
    return subprocess.run(["bash", str(HERE / "make_queues.sh")], cwd=tmp_path, env=dict(env, **extra), capture_output=True, text=True, timeout=60)


def test_all_helpers_refuse_is_a_failure_with_no_bundle(tmp_path):
    env = setup(tmp_path, ["pack-a", "pack-b"], BAD)
    r = run(tmp_path, env)
    assert r.returncode == 1 and "QUEUES_INCOMPLETE" in r.stdout
    assert not (tmp_path / "out/control.tgz").exists()
    assert "MISSING pack-a" in r.stdout and "MISSING pack-b" in r.stdout


def test_one_refused_pack_fails_the_whole_build(tmp_path):
    env = setup(tmp_path, ["pack-a", "pack-b"], 'if [ "$PACK" = pack-b ]; then echo "refused: bad"; exit 2; fi\n' + GOOD)
    r = run(tmp_path, env)
    assert r.returncode == 1 and "MISSING pack-b" in r.stdout and not (tmp_path / "out/control.tgz").exists()
    assert (tmp_path / "out/control/PACKS.txt").read_text().split() == ["pack-a"]


def test_all_built_makes_the_bundle(tmp_path):
    env = setup(tmp_path, ["pack-a", "pack-b"], GOOD)
    r = run(tmp_path, env)
    assert r.returncode == 0 and "QUEUES_COMPLETE" in r.stdout and (tmp_path / "out/control.tgz").is_file()


def test_a_deliberate_exclusion_is_allowed_and_a_silent_one_is_not(tmp_path):
    env = setup(tmp_path, ["pack-a", "pack-b"], 'if [ "$PACK" = pack-b ]; then exit 2; fi\n' + GOOD)
    ex = tmp_path / "exclude.tsv"
    ex.write_text("pack-b\tthe owner rejected access\n")
    r = run(tmp_path, env, EXCLUDE_FILE=str(ex))
    assert r.returncode == 0 and "excluded on purpose: pack-b" in r.stdout


def test_an_old_queue_is_not_kept_without_the_request_check(tmp_path):
    env = setup(tmp_path, ["pack-a"], BAD)
    d = tmp_path / "out/control/pack-a"
    d.mkdir(parents=True)
    (d / "queue.jsonl").write_text("old queue\n")
    (d / "queue.jsonl.admission.json").write_text("{}\n")
    (d / "verify_sample.json").write_text("{}\n")
    r = run(tmp_path, env)
    assert r.returncode == 1 and "kept" not in r.stdout and "REFUSED pack-a" in r.stdout


def test_the_queue_is_the_materialized_selection_not_cut_by_a_disk_guess(tmp_path):
    """A default FREE_KB of about 10 TB silently cut four packs (code-stack-v3 queued 2626 of the 8192 files its cap allowed). The builder must not pass a free-disk figure unless asked."""
    body = 'echo "free=[${FREE_KB-unset}] materialize=[${MATERIALIZE-unset}]" > "$(dirname $QUEUE)/seen.txt"; ' + GOOD
    env = setup(tmp_path, ["pack-a"], body)
    r = run(tmp_path, env)
    assert r.returncode == 0
    assert (tmp_path / "out/control/pack-a/seen.txt").read_text().strip() == "free=[] materialize=[1]"


def test_data_a_review_a_helper_killed_before_its_result_does_not_pass_on_old_or_partial_files(tmp_path):
    # the helper writes its files and is killed before it can print its success line: no REFUSED line either
    env = setup(tmp_path, ["pack-a"], 'echo "{}" > "$QUEUE"; echo "{}" > "$QUEUE.admission.json"; echo "{}" > "$(dirname $QUEUE)/verify_sample.json"; kill -9 $$\n')
    r = run(tmp_path, env)
    assert r.returncode == 1 and "MISSING pack-a" in r.stdout and not (tmp_path / "out/control.tgz").exists()
    # an old valid bundle is removed first and a helper that exits without a word cannot revive it
    d = tmp_path / "out/control/pack-a"
    d.mkdir(parents=True, exist_ok=True)
    (d / "queue.jsonl").write_text("old queue\n")
    (d / "queue.jsonl.admission.json").write_text("{}\n")
    (d / "verify_sample.json").write_text("{}\n")
    (tmp_path / "out/control/RESULT.txt").write_text("pack-a 3 parts\n")          # an old success line too
    r = run(tmp_path, env)
    assert r.returncode == 1 and "MISSING pack-a" in r.stdout
    assert not (d / "queue.jsonl").exists() or "old queue" not in (d / "queue.jsonl").read_text()


def test_data_a_review_a_deliberate_exclusion_still_works_after_the_per_pack_reset(tmp_path):
    env = setup(tmp_path, ["pack-a", "pack-b"], 'if [ "$PACK" = pack-b ]; then exit 2; fi\n' + GOOD)
    ex = tmp_path / "exclude.tsv"
    ex.write_text("pack-b\tthe owner rejected access\n")
    r = run(tmp_path, env, EXCLUDE_FILE=str(ex))
    assert r.returncode == 0 and (tmp_path / "out/control/PACKS.txt").read_text().split() == ["pack-a"]


def test_data_a_review_materialize_has_one_convention_in_every_script(tmp_path):
    for bad in ("2", "maybe", "on"):
        r = subprocess.run(["bash", "-c", f'MATERIALIZE={bad} PY=x CAPS=x PILOT_LEDGER=x bash "{HERE}/make_queues.sh"'], cwd=tmp_path, capture_output=True, text=True, timeout=30)
        assert r.returncode == 2 and "MATERIALIZE must be" in r.stderr
        r = subprocess.run(["bash", "-c", f'MATERIALIZE={bad} PY=x CAPS=x PILOT_LEDGER=x bash "{HERE}/make_queue_one.sh" p'], cwd=tmp_path, capture_output=True, text=True, timeout=30)
        assert r.returncode == 2 and "MATERIALIZE must be" in r.stderr
    for good in ("1", "yes", "true", "0", "no", "false", ""):
        r = subprocess.run(["bash", "-c", f'MATERIALIZE={good} PY=x CAPS=x PILOT_LEDGER=x bash "{HERE}/make_queue_one.sh" p'], cwd=tmp_path, capture_output=True, text=True, timeout=30)
        assert "MATERIALIZE must be" not in r.stderr


def test_data_b_review_the_two_dated_packs_are_cut_by_directory_strata():
    sys.path.insert(0, str(HERE.parents[1]))
    from registry import limits
    assert "en-fineweb-edu" in limits.STRATIFIED_PACKS and "en-nemotron-spec-v1-2" in limits.STRATIFIED_PACKS
    rows = [{"path": f"data/CC-MAIN-{y}/f{i}.parquet", "bytes": "100"} for y in (2013, 2019, 2025) for i in range(10)]
    take, rep = limits.stratified_take(rows, 900)
    assert {k for k, v in rep.items() if v["selected_files"]} == {"data/CC-MAIN-2013", "data/CC-MAIN-2019", "data/CC-MAIN-2025"}


def test_data_3_review_an_exclusion_wins_even_for_a_pack_that_builds(tmp_path):
    env = setup(tmp_path, ["pack-a", "pack-b"], GOOD)
    ex = tmp_path / "exclude.tsv"
    ex.write_text("pack-b\tnot part of this run\n")
    r = run(tmp_path, env, EXCLUDE_FILE=str(ex))
    assert r.returncode == 0 and "excluded on purpose: pack-b" in r.stdout
    assert (tmp_path / "out/control/PACKS.txt").read_text().split() == ["pack-a"] and not (tmp_path / "out/control/pack-b").exists()


def test_data_2_review_an_exclusion_that_names_no_queued_pack_is_refused(tmp_path):
    env = setup(tmp_path, ["pack-a", "pack-b"], GOOD)
    ex = tmp_path / "exclude.tsv"
    ex.write_text("pack-bb\tmeant pack-b, misspelt\n")
    r = run(tmp_path, env, EXCLUDE_FILE=str(ex))
    assert r.returncode == 1 and "QUEUES_INCOMPLETE" in r.stdout and "pack-bb" in r.stdout and not (tmp_path / "out/control.tgz").exists()


def test_data_run_20dec_the_exclusions_file_names_the_nine_held_packs_with_reasons_and_only_queued_rows():
    """The 10T run does not build ind-hi-hplt and the eight packs on hold under #1223 (0.91B tokens). Each line has a reason, none repeats, and every name is a
    queued row of the 10T caps file, so make_queues.sh and `run_manifest.py compile --exclude` can take the same list."""
    import csv
    sup = HERE.parents[1] / "supply"
    rows = [ln.split("\t", 1) for ln in (sup / "run_exclusions_10t.tsv").read_text(encoding="utf-8").splitlines() if ln.strip()]
    names = [r[0] for r in rows]
    assert all(len(r) == 2 and r[1].strip() for r in rows) and len(names) == len(set(names))
    assert set(names) == {"ind-hi-hplt", "ind-pa-sangraha-u", "ind-as-sangraha-u", "ind-ne-sangraha-u", "ind-mai-sangraha-v", "ind-gom-sangraha-v",
                          "ind-doi-sangraha-v", "ind-mni-fw2", "ind-mni-sangraha-v"}
    queued = {r["pack_id"] for r in csv.DictReader(open(sup / "source_list_v1_caps_10t.csv", encoding="utf-8", newline="")) if r["queued"].strip().lower() == "yes"}
    assert set(names) <= queued
