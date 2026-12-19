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
