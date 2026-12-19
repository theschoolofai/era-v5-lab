"""start_workers.sh gives Team 8's worker-silence alarm what it needs (register row 3, #1934): every worker it starts
gets V5_EVENTS_DIR and RUN_ID (stream_v1 writes worker.alive only when V5_EVENTS_DIR is set, tagged with RUN_ID), and
each node writes its worker ids to $LOG_DIR/expect_workers_<PREFIX>.txt for r1_rules.py --expect-workers.

The script runs for real in a throwaway repository: the real start_workers.sh and worker_launch.sh, with a fake
verify_sample.py (accepts) and a fake stream_v1.py that records the environment it was started with and exits."""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
FAKE_STREAM = """import json, os, sys
a = sys.argv
wid = a[a.index("--worker-id") + 1]
os.makedirs("out/seen", exist_ok=True)
json.dump({k: os.environ.get(k) for k in ("RUN_ID", "V5_EVENTS_DIR")}, open(f"out/seen/{wid}.json", "w"))
"""


@pytest.fixture
def repo(tmp_path):
    p = tmp_path / "teams/02-data-b/pipeline"
    p.mkdir(parents=True)
    for name in ("start_workers.sh", "worker_launch.sh"):
        shutil.copy(HERE / name, p / name)
    (p / "stream_v1.py").write_text(FAKE_STREAM)
    v = tmp_path / "teams/01-data-a/pipeline"
    v.mkdir(parents=True)
    (v / "verify_sample.py").write_text("import sys\nsys.exit(0)\n")
    (tmp_path / "teams/01-data-a/jobs/2026-12-07-corpus-v1-stream-v14/run_of_record/cfg").mkdir(parents=True)
    (tmp_path / "teams/01-data-a/jobs/2026-12-07-corpus-v1-stream-v14/run_of_record/cfg/clean.json").write_text("{}")
    (tmp_path / "out").mkdir()
    (tmp_path / "out/sample.json").write_text("{}")
    (tmp_path / "out/stages.json").write_text(json.dumps({"stages": [{"cmd": ["echo", "<THREADS>"]}]}))
    return tmp_path


def run(repo, *args, **env):  # CLAIM_TTL: a non-empty extra[] array (bash 3.2 on macOS calls an empty one unbound)
    base = dict(os.environ, WORK_ROOT="out/w", QUEUE="out/q", STORE="out/corpus/shared/s", STAGES_TEMPLATE="out/stages.json",
                VERIFY_SAMPLE="out/sample.json", DICT_DIR="d", ENCODER="e", DATASET_VERSION="corpus-v1",
                BYTE_TABLE_DIR="b", BYTE_TABLE_SHA256="0" * 64, VCPU="2", PREFIX="n1", CLAIM_TTL="600",
                V5_EVENTS_DIR=str(repo / "events"))
    base.pop("RUN_ID", None)
    base.update(env)
    base = {k: v for k, v in base.items() if v is not None}
    return subprocess.run(["bash", "teams/02-data-b/pipeline/start_workers.sh", *args], cwd=repo, env=base,
                          capture_output=True, text=True, timeout=60)


def seen(repo, wid, wait=10.0):
    f = repo / "out/seen" / f"{wid}.json"
    end = time.time() + wait
    while not f.exists() and time.time() < end:
        time.sleep(0.1)
    return json.loads(f.read_text()) if f.exists() else None


def test_a_real_start_passes_events_dir_and_run_id_and_writes_the_expected_workers(repo):
    r = run(repo, "start", "2", RUN_ID="data-run-7")
    assert r.returncode == 0, r.stderr
    assert (repo / "out/w/logs/expect_workers_n1.txt").read_text() == "n1-w1\nn1-w2\n"
    for wid in ("n1-w1", "n1-w2"):
        assert seen(repo, wid) == {"RUN_ID": "data-run-7", "V5_EVENTS_DIR": str(repo / "events")}


def test_two_nodes_join_into_one_expect_workers_list(repo):
    assert run(repo, "start", "2", RUN_ID="r").returncode == 0
    assert run(repo, "start", "1", RUN_ID="r", PREFIX="n2").returncode == 0
    joined = subprocess.run("cat out/w/logs/expect_workers_*.txt | paste -sd, -", shell=True, cwd=repo,
                            capture_output=True, text=True).stdout.strip()
    assert joined == "n1-w1,n1-w2,n2-w1"


def test_a_real_start_without_run_id_is_refused_before_any_worker(repo):
    r = run(repo, "start", "2")
    assert r.returncode != 0 and "RUN_ID" in r.stderr
    assert not list((repo / "out/w/logs").glob("*.pid"))
    assert not (repo / "out/w/logs/expect_workers_n1.txt").exists()


def test_a_real_start_with_an_events_dir_it_cannot_write_is_refused_before_any_worker(repo):
    (repo / "afile").write_text("")                      # a folder under a regular file cannot be made, even as root
    r = run(repo, "start", "2", RUN_ID="r", V5_EVENTS_DIR=str(repo / "afile" / "events"))
    assert r.returncode == 2 and "V5_EVENTS_DIR" in r.stderr and "cannot be written" in r.stderr
    assert not list((repo / "out/w/logs").glob("*.pid"))
    assert not (repo / "out/w/logs/expect_workers_n1.txt").exists()


def test_control_dry_run_and_status_need_no_run_id(repo):
    assert run(repo, "status").returncode == 0
    r = run(repo, "start", "1", DRY="1")
    assert r.returncode == 0, r.stderr
    assert not (repo / "out/w/logs/expect_workers_n1.txt").exists()   # nothing really starts, so nothing is expected


def test_a_log_dir_outside_work_root_still_starts_the_workers(repo):
    """node_supervisor.py keeps the pid files in its --log-dir, which need not be below WORK_ROOT. The stages file is written to WORK_ROOT
    before any worker folder is made, so the script must make WORK_ROOT itself (18 Dec rehearsal of #2309: exit 1, nothing started)."""
    r = run(repo, "start", "2", RUN_ID="r", WORK_ROOT="out/fresh", LOG_DIR=str(repo / "logs-elsewhere"))
    assert r.returncode == 0, r.stderr
    assert (repo / "out/fresh/stages_n1.json").is_file()
    assert sorted(f.name for f in (repo / "logs-elsewhere").glob("*.pid")) == ["n1-w1.pid", "n1-w2.pid"]
    for wid in ("n1-w1", "n1-w2"):
        assert seen(repo, wid) is not None
