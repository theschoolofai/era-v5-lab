import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stage_warm as sw  # noqa: E402


@pytest.fixture
def warm(tmp_path):
    w = sw.Warm(tmp_path, preload=()).start()
    yield w
    w.stop()


def script(tmp_path, name, body):
    p = tmp_path / name
    p.write_text(body)
    return str(p)


def run(w, tmp_path, name, body, args=(), env=None):
    s = script(tmp_path, name, body)
    log = tmp_path / f"{name}.log"
    p = w.spawn([sys.executable, "-I", s, *args], log, env or {"PATH": os.environ["PATH"]}, tmp_path)
    assert p is not None
    rc = p.wait(timeout=20)
    return rc, log.read_text()


def test_a_stage_runs_as_main_with_its_args_env_and_cwd_and_its_exit_code_comes_back(tmp_path, warm):
    rc, out = run(warm, tmp_path, "a.py", "import sys, os\nprint(__name__, sys.argv[1:], os.environ.get('X'), os.getcwd())\nsys.exit(7)\n", ["--k", "v"], {"X": "1", "PATH": os.environ["PATH"]})
    assert rc == 7 and "__main__ ['--k', 'v'] 1" in out and str(tmp_path.resolve()) in out or str(tmp_path) in out


def test_a_crash_is_exit_1_with_the_traceback_in_the_log_and_the_server_survives(tmp_path, warm):
    rc, out = run(warm, tmp_path, "b.py", "raise ValueError('boom')\n")
    assert rc == 1 and "ValueError: boom" in out
    rc2, _ = run(warm, tmp_path, "c.py", "pass\n")
    assert rc2 == 0


def test_nothing_of_one_request_reaches_the_next(tmp_path, warm):
    body = "import os, random\nprint(os.environ.get('LEAK'), os.getpid())\nos.environ['LEAK'] = '1'\n"
    rc1, o1 = run(warm, tmp_path, "d.py", body)
    rc2, o2 = run(warm, tmp_path, "e.py", "import os\nprint(os.environ.get('LEAK'))\n")
    assert rc1 == rc2 == 0 and o1.split()[0] == "None" and o2.strip() == "None"           # the first request set LEAK, the second never sees it


def test_the_child_has_its_own_process_group_so_the_workers_kill_and_guardian_logic_still_applies(tmp_path, warm):
    s = script(tmp_path, "slow.py", "import time\ntime.sleep(30)\n")
    p = warm.spawn([sys.executable, "-I", s], tmp_path / "slow.log", {"PATH": os.environ["PATH"]}, tmp_path)
    assert os.getpgid(p.pid) == p.pid                                                       # a new session: its group id is its pid
    with pytest.raises(subprocess.TimeoutExpired):
        p.wait(timeout=0.3)
    os.killpg(p.pid, 9)
    assert p.wait(timeout=10) == -9


def test_a_command_that_is_not_a_plain_python_script_is_refused_for_the_normal_path(tmp_path, warm):
    assert warm.spawn(["bash", "-c", "true"], tmp_path / "x.log", {}, tmp_path) is None
    assert warm.spawn([sys.executable, "-m", "json.tool"], tmp_path / "y.log", {}, tmp_path) is None


def test_the_warm_path_saves_the_interpreter_start_for_a_heavy_import(tmp_path):
    heavy = tmp_path / "heavylib"
    heavy.mkdir()
    (heavy / "slowmod.py").write_text("import time\ntime.sleep(0.4)\n")
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(heavy)}
    s = script(tmp_path, "uses.py", f"import sys\nsys.path.insert(0, {str(heavy)!r})\nimport slowmod\n")
    t0 = time.monotonic()
    subprocess.run([sys.executable, s], env=env, check=True)
    cold = time.monotonic() - t0
    w = sw.Warm(tmp_path, preload=("slowmod",), extra_path=(str(heavy),)).start()
    try:
        t0 = time.monotonic()
        rc, _ = run(w, tmp_path, "uses2.py", "import slowmod\n")
        warm_t = time.monotonic() - t0
    finally:
        w.stop()
    assert rc == 0 and cold > 0.4 and warm_t < cold - 0.25                                # the import cost is paid once, by the server


def _sv(monkeypatch, tmp_path):
    import importlib
    sv = importlib.import_module("stream_v1")
    monkeypatch.setenv("STAGE_WARM", "1")
    monkeypatch.setattr(sv, "_WARM", None)
    monkeypatch.setattr(sv, "_WARM_OFF", False)
    return sv


def test_run_stage_process_uses_the_warm_server_and_keeps_its_exit_code_and_log(tmp_path, monkeypatch):
    sv = _sv(monkeypatch, tmp_path)
    s = script(tmp_path, "st.py", "import sys\nprint('stage ran', sys.argv[1:])\nsys.exit(0)\n")
    out = tmp_path / "out"
    out.mkdir()
    try:
        rc = sv.run_stage_process([sys.executable, "-I", s, "a"], tmp_path / "l.log", out, dict(os.environ), 20, 60)
        assert rc == 0 and "stage ran ['a']" in (tmp_path / "l.log").read_text() and sv._WARM is not None
        s2 = script(tmp_path, "st2.py", "import sys\nsys.exit(5)\n")
        assert sv.run_stage_process([sys.executable, "-I", s2], tmp_path / "l2.log", out, dict(os.environ), 20, 60) == 5
    finally:
        if sv._WARM is not None:
            sv._WARM.stop()


def test_a_warm_stage_that_hangs_is_ended_with_its_whole_group_by_the_deadline(tmp_path, monkeypatch):
    sv = _sv(monkeypatch, tmp_path)
    s = script(tmp_path, "hang.py", "import time\ntime.sleep(60)\n")
    out = tmp_path / "out"
    out.mkdir()
    try:
        t0 = time.monotonic()
        with pytest.raises(sv.StageTimeout):
            sv.run_stage_process([sys.executable, "-I", s], tmp_path / "h.log", out, dict(os.environ), 1.0, 60, grace=1)
        assert time.monotonic() - t0 < 20
    finally:
        if sv._WARM is not None:
            sv._WARM.stop()


def test_without_the_flag_or_for_a_command_the_server_refuses_the_normal_path_runs(tmp_path, monkeypatch):
    import importlib
    sv = importlib.import_module("stream_v1")
    monkeypatch.delenv("STAGE_WARM", raising=False)
    out = tmp_path / "out"
    out.mkdir()
    assert sv.run_stage_process([sys.executable, "-c", "print('plain')"], tmp_path / "p.log", out, dict(os.environ), 20, 60) == 0
    assert sv._spawn_warm([sys.executable, "-c", "x"], tmp_path / "q.log", {}) is None
    sv2 = _sv(monkeypatch, tmp_path)
    try:
        assert sv2.run_stage_process([sys.executable, "-c", "print('refused by the server, run normally')"], tmp_path / "r.log", out, dict(os.environ), 20, 60) == 0
        assert "refused by the server" in (tmp_path / "r.log").read_text()
    finally:
        if sv2._WARM is not None:
            sv2._WARM.stop()


def _q(tmp_path, n):
    import json
    q = tmp_path / "queue.jsonl"
    q.write_text("".join(json.dumps({"part": f"p{i:03d}", "files": [{"bytes": 10, "url": f"u{i}", "sha256": "a" * 64}]}) + "\n" for i in range(n)))
    return q


def test_workers_start_in_different_groups_and_every_part_is_still_tried_once(tmp_path, monkeypatch):
    import importlib
    import json
    sv = importlib.import_module("stream_v1")
    sys.path.insert(0, str(HERE / "run"))
    import dolma_dispatch as dd
    q = _q(tmp_path, 64)
    d = tmp_path / "d.jsonl"
    d.write_text("".join(json.dumps(g) + "\n" for g in dd.build(q, "pk", max_children=8, max_bytes=10**6)))       # 8 groups of 8
    queue = sv.read_queue(q)
    firsts = []
    for slot in range(4):
        env = {"DISPATCH_FILE": str(d), "WORKER_SLOT": str(slot), "WORKER_COUNT": "4"}
        order = [p["part"] for p in sv.dispatch_order(queue, q, env)]
        assert sorted(order) == sorted(p["part"] for p in queue)                    # nothing lost, nothing repeated
        firsts.append(order[0])
    assert firsts == ["p000", "p016", "p032", "p048"]                              # four workers, four different starting groups
    assert [p["part"] for p in sv.dispatch_order(queue, q, {})] == [p["part"] for p in queue]


def test_a_dispatch_sidecar_for_another_queue_refuses_the_run(tmp_path):
    import importlib
    import json
    sv = importlib.import_module("stream_v1")
    sys.path.insert(0, str(HERE / "run"))
    import dolma_dispatch as dd
    q = _q(tmp_path, 20)
    d = tmp_path / "d.jsonl"
    d.write_text("".join(json.dumps(g) + "\n" for g in dd.build(q, "pk")))
    other = tmp_path / "other"
    other.mkdir()
    q2 = _q(other, 21)
    with pytest.raises(sv.QueueRefused):
        sv.dispatch_order(sv.read_queue(q2), q2, {"DISPATCH_FILE": str(d), "WORKER_SLOT": "0", "WORKER_COUNT": "2"})


def test_review_a5f5dc8f_cold_and_warm_runs_of_the_same_stage_give_byte_identical_output_and_mid_group_failure_isolated(tmp_path, monkeypatch):
    """Equivalence: a deterministic stage writes the same bytes through the normal subprocess path and through the warm server; a failing child does not touch the next one."""
    import hashlib
    import importlib
    sv = importlib.import_module("stream_v1")
    body = ("import sys, json, random\nrandom.seed(7)\nout = sys.argv[1]\nopen(out + '/a.jsonl', 'w').write(''.join(json.dumps({'i': i, 'r': random.random()}) + chr(10) for i in range(200)))\n"
            "if len(sys.argv) > 2 and sys.argv[2] == 'fail':\n    raise SystemExit(4)\n")
    s = script(tmp_path, "det.py", body)
    digests = []
    for mode in ("cold", "warm"):
        if mode == "warm":
            monkeypatch.setenv("STAGE_WARM", "1")
            monkeypatch.setattr(sv, "_WARM", None)
            monkeypatch.setattr(sv, "_WARM_OFF", False)
        else:
            monkeypatch.delenv("STAGE_WARM", raising=False)
        out = tmp_path / mode
        out.mkdir()
        try:
            assert sv.run_stage_process([sys.executable, "-I", s, str(out)], tmp_path / f"{mode}.log", out, dict(os.environ), 30, 60) == 0
            # a failing child, then a good one: the failure leaves nothing behind for the next request
            assert sv.run_stage_process([sys.executable, "-I", s, str(out), "fail"], tmp_path / f"{mode}-f.log", out, dict(os.environ), 30, 60) == 4
            assert sv.run_stage_process([sys.executable, "-I", s, str(out)], tmp_path / f"{mode}-g.log", out, dict(os.environ), 30, 60) == 0
        finally:
            if sv._WARM is not None:
                sv._WARM.stop()
        digests.append(hashlib.sha256((out / "a.jsonl").read_bytes()).hexdigest())
    assert digests[0] == digests[1]


def test_review_a5f5dc8f_a_superseded_attempt_cannot_publish_and_the_current_one_can(tmp_path):
    import importlib
    sv = importlib.import_module("stream_v1")
    store = sv.LocalStore(tmp_path / "s") if hasattr(sv, "LocalStore") else None
    if store is None:
        return
    env_old = {"ERA_FENCE_SLOT": "node-1", "ERA_ATTEMPT": "run-node-1"}
    env_new = {"ERA_FENCE_SLOT": "node-1", "ERA_ATTEMPT": "run-node-1-r1"}
    with pytest.raises(sv.AttemptFenced, match="missing"):
        sv.check_attempt_fence(store, env_old)                                          # managed and no fence record: refused (fail closed)
    store.put_json("_fleet/fence/node-1.json", {"attempt": "run-node-1-r1"})
    sv.check_attempt_fence(store, env_new)                                              # the current attempt publishes
    with pytest.raises(sv.AttemptFenced):
        sv.check_attempt_fence(store, env_old)                                          # the old generation does not
    assert issubclass(sv.AttemptFenced, sv.ClaimLost)
    sv.check_attempt_fence(store, {})                                                   # a run without a controller is not fenced


def test_data_a_review_a_managed_worker_fails_closed_on_missing_empty_malformed_and_partial_fences(tmp_path):
    import importlib
    sv = importlib.import_module("stream_v1")
    store = sv.LocalStore(tmp_path / "s")
    full = {"ERA_FENCE_SLOT": "node-1", "ERA_ATTEMPT": "t1"}
    with pytest.raises(sv.AttemptFenced):                                       # no record
        sv.check_attempt_fence(store, full)
    for bad in (None, {}, [], "x", {"attempt": ""}, {"attempt": None}, {"attempt": 7}):
        store.put_json("_fleet/fence/node-1.json", bad)
        with pytest.raises(sv.AttemptFenced):
            sv.check_attempt_fence(store, full)
    store.put_json("_fleet/fence/node-1.json", {"attempt": "t1", "generation": 0})
    assert sv.check_attempt_fence(store, full)["generation"] == 0
    for partial in ({"ERA_FENCE_SLOT": "node-1"}, {"ERA_ATTEMPT": "t1"}, {"ERA_FLEET_MANAGED": "1"}, {"ERA_FLEET_MANAGED": "1", "ERA_ATTEMPT": "t1"}):
        with pytest.raises(sv.AttemptFenced):                                   # one missing variable does not switch fencing off
            sv.check_attempt_fence(store, partial)
    assert sv.check_attempt_fence(store, {}) is None                            # only an environment with none of the three is an unmanaged run


def test_a_stage_that_leaves_a_file_unclosed_still_gets_it_written_and_its_atexit_and_threads_run(tmp_path, warm):
    out = tmp_path / "result.txt"
    body = (f"import atexit, threading, time\nf = open({str(out)!r}, 'w')\nf.write('line\\n')\n"                              # never closed, as a three-line stage may leave it
            f"atexit.register(lambda: open({str(out) + '.atexit'!r}, 'w').write('ran'))\n"
            f"threading.Thread(target=lambda: (time.sleep(0.3), open({str(out) + '.thread'!r}, 'w').write('done'))).start()\n")
    rc, _ = run(warm, tmp_path, "unclosed.py", body)
    assert rc == 0 and out.read_text() == "line\n" and Path(str(out) + ".atexit").read_text() == "ran" and Path(str(out) + ".thread").read_text() == "done"


PROBE = """import importlib.util, json, os, sys
here, stage, out = sys.argv[1:4]
assert here not in sys.path                                  # as in a worker started with python -I
spec = importlib.util.spec_from_file_location("stream_v1", os.path.join(here, "stream_v1.py"))
sv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sv)
os.environ["STAGE_WARM"] = "1"
rc = sv.run_stage_process([sys.executable, "-I", stage], os.path.join(out, "st.log"), out, dict(os.environ), 20, 60)
server = sv._WARM.proc.pid if sv._WARM is not None else None
if sv._WARM is not None:
    sv._WARM.stop()
print(json.dumps({"rc": rc, "warm_off": sv._WARM_OFF, "server": server}))
"""


def test_rehearsal_7915bc99_a_worker_started_with_python_I_still_uses_the_warm_server(tmp_path):
    """A worker runs as `python3 -I .../stream_v1.py` (start_workers.sh), so the pipeline folder is not on sys.path. On the 20 Dec rehearsal (#2360) the
    import of stage_warm failed there and every stage ran the normal way without a word. Here stream_v1 is loaded the same way and its stage must be a child
    of the warm server."""
    import json
    stage = script(tmp_path, "st.py", "import os\nprint('stage ran, parent', os.getppid())\n")
    probe = script(tmp_path, "probe.py", PROBE)
    out = tmp_path / "out"
    out.mkdir()
    r = subprocess.run([sys.executable, "-I", probe, str(HERE), stage, str(out)], capture_output=True, text=True, timeout=120, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    res = json.loads(r.stdout.strip().splitlines()[-1])
    assert res["rc"] == 0 and res["warm_off"] is False and res["server"], (res, r.stderr)
    assert f"stage ran, parent {res['server']}" in (out / "st.log").read_text()


def test_rehearsal_7915bc99_a_warm_server_that_cannot_start_is_said_in_the_log(tmp_path, monkeypatch, capsys):
    sv = _sv(monkeypatch, tmp_path)

    def no_start(self, timeout=30.0):
        raise OSError("the warm stage server did not start")
    monkeypatch.setattr(sw.Warm, "start", no_start)
    s = script(tmp_path, "st.py", "print('x')\n")
    assert sv._spawn_warm([sys.executable, "-I", s], tmp_path / "s.log", dict(os.environ)) is None and sv._WARM_OFF
    assert "the warm stage server is off for this worker (OSError: the warm stage server did not start)" in capsys.readouterr().err
