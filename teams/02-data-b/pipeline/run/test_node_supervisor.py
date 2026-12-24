"""node_supervisor.py: completion comes from done markers, never from a process list or an exit code (FL-001, FL-003, G2).

The fake worker is a callable that writes to a real LocalStore the way stream_v1 does (done markers, claims, failed states), so the supervisor reads the same layout it reads in production."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import node_supervisor as ns  # noqa: E402
import run_fixtures as fx  # noqa: E402
import run_manifest as rm  # noqa: E402
import stream_v1  # noqa: E402

COMMIT = "c" * 40


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += max(s, 1.0)


def make(tmp_path, names=("one.parquet", "two.parquet"), commit=COMMIT):
    q, _, _ = fx.sealed_pack("pack-a", names)
    qp = tmp_path / "queue.jsonl"
    qp.write_bytes(q)
    store = stream_v1.open_store(str(tmp_path / "store"))
    (tmp_path / "logs").mkdir()
    clock = Clock()
    ids = [json.loads(x)["part"] for x in q.decode().splitlines()]
    return qp, store, clock, ids


def done(store, pid, commit=COMMIT):
    store.put_json(f"done/{pid}.json", {"part": pid, "script_commit": commit, "attempt": "w-1", "fingerprint": "f" * 64,
                                        "outputs": [{"key": f"out/{pid}/w-1/s.bin", "bytes": 4, "sha256": "a" * 64}]})


def sup(tmp_path, qp, store, clock, worker, **kw):
    """worker(round_number) is what a round of workers does to the store; it returns the exit code of the start command."""
    calls = {"n": 0, "stops": 0}

    def run_cmd(cmd):
        if cmd == "START":
            calls["n"] += 1
            return worker(calls["n"])
        if cmd == "STOP":
            calls["stops"] += 1
        return 0
    s = ns.Supervisor("pack-a", qp, store, tmp_path / "status" / "pack-a.json", tmp_path / "logs", "START", "STOP", commit=COMMIT,
                      wall=clock, sleep=clock.sleep, run_cmd=run_cmd, pids=kw.pop("pids", lambda d: {"w1": 1}), is_alive=lambda p: False, **kw)
    return s, calls


def status(tmp_path):
    return json.loads((tmp_path / "status" / "pack-a.json").read_text())


def test_a_worker_that_exits_zero_with_a_foreign_live_claim_does_not_complete_the_pack(tmp_path):
    """The review's control: one part committed, one under another worker's live lease. Round 1 leaves the second part pending; the lease expires; round 2
    takes it; the pack completes, and the first part is not done twice."""
    qp, store, clock, ids = make(tmp_path)
    log = []

    def worker(n):
        if n == 1:
            done(store, ids[0])
            store.put_json(f"claims/{ids[1]}.json", {"part": ids[1], "worker": "other", "status": "claimed", "expires": clock() + 900})
            log.append(("r1", ids[0]))
        else:
            assert not store.exists(f"done/{ids[1]}.json")
            done(store, ids[1])
            log.append(("r2", ids[1]))
        return 0
    s, calls = sup(tmp_path, qp, store, clock, worker)
    assert s.run() == ns.COMPLETE
    assert log == [("r1", ids[0]), ("r2", ids[1])] and calls["n"] == 2
    assert status(tmp_path)["status"] == "COMPLETE" and status(tmp_path)["pending"] == []
    assert clock() >= 1000 + 900   # it waited for the lease, it did not take the part early


def test_the_time_budget_publishes_a_resumable_partial_status_with_the_exact_unfinished_parts(tmp_path):
    qp, store, clock, ids = make(tmp_path)

    def worker(n):
        done(store, ids[0])
        clock.t += 5000
        return 0
    s, _ = sup(tmp_path, qp, store, clock, worker, deadline=clock() + 3000)
    assert s.run() == ns.BUDGET_STOP
    st = status(tmp_path)
    assert st["status"] == "BUDGET_STOP" and st["resumable"] is True and st["pending"] == [ids[1]] and st["done"] == 1


def test_a_drain_request_stops_with_a_resumable_status(tmp_path):
    qp, store, clock, ids = make(tmp_path)
    drain = tmp_path / "DRAIN"
    drain.write_text("budget")
    s, calls = sup(tmp_path, qp, store, clock, lambda n: 0, drain_file=drain)
    assert s.run() == ns.BUDGET_STOP and calls["n"] == 0 and status(tmp_path)["pending"] == ids


def test_a_start_command_that_fails_can_never_become_complete(tmp_path):
    """The review's missing RUN_ID: start_workers.sh exits 1 before any worker starts. The old script went on to NODE_DONE."""
    qp, store, clock, ids = make(tmp_path)
    s, calls = sup(tmp_path, qp, store, clock, lambda n: 1)
    assert s.run() == ns.FAILED and calls["stops"] >= 1
    st = status(tmp_path)
    assert st["status"] == "FAILED" and "could not start" in st["reason"] and st["pending"] == ids


def test_a_part_that_fails_every_round_ends_failed_after_its_attempts(tmp_path):
    qp, store, clock, ids = make(tmp_path)

    def worker(n):
        done(store, ids[0])
        store.put_json(f"state/{ids[1]}.json", {"status": "failed", "error": "stage clean exited 1"})
        return 1   # stream_v1 exits 1 when a part failed
    s, calls = sup(tmp_path, qp, store, clock, worker, max_attempts=2)
    # exit 1 of a worker that ran is a failed part, not a failure to start: the start command here is the launcher, which returns 0
    s.run_cmd = lambda cmd: (calls.__setitem__("n", calls["n"] + 1) or worker(calls["n"]) and 0) if cmd == "START" else 0
    assert s.run() == ns.FAILED
    st = status(tmp_path)
    assert st["terminal_failed"] == [ids[1]] and st["attempts"][ids[1]] == 2 and calls["n"] == 2


def test_a_done_marker_written_by_other_code_does_not_count(tmp_path):
    qp, store, clock, ids = make(tmp_path)
    done(store, ids[0], commit="d" * 40)
    snap = ns.snapshot(store, stream_v1.read_queue(qp), COMMIT)
    assert snap["done"] == 0 and snap["unusable_markers"] == [ids[0]] and snap["pending"] == ids
    assert ns.snapshot(store, stream_v1.read_queue(qp), None)["done"] == 1


def test_the_round_limit_is_a_resumable_incomplete_not_a_completion(tmp_path):
    qp, store, clock, ids = make(tmp_path)
    s, _ = sup(tmp_path, qp, store, clock, lambda n: 0, max_rounds=3)
    assert s.run() == ns.INCOMPLETE and status(tmp_path)["resumable"] is True


def test_reconcile_cli_exit_codes(tmp_path):
    qp, store, clock, ids = make(tmp_path)
    assert ns.main(["reconcile", "--queue", str(qp), "--store", str(tmp_path / "store")]) == 1
    for p in ids:
        done(store, p)
    assert ns.main(["reconcile", "--queue", str(qp), "--store", str(tmp_path / "store"), "--commit", COMMIT]) == 0


def test_a_start_that_leaves_no_pid_file_fails_at_once_instead_of_stopping_its_own_workers_every_round(tmp_path):
    """With no pid file in --log-dir there is nothing to wait for: the round would end at once and the stop command would kill the workers just
    started, round after round, until the round limit (18 Dec rehearsal of #2309, found while reading)."""
    qp, store, clock, ids = make(tmp_path)

    def start(n):
        (tmp_path / "logs" / "n1-w1.log").write_text("no pid file\n")
        return 0
    s, calls = sup(tmp_path, qp, store, clock, start, pids=lambda d: {})
    assert s.run() == ns.FAILED and calls["n"] == 1
    st = status(tmp_path)
    assert "no pid file in --log-dir" in st["reason"] and st["pending"] == ids
    assert (tmp_path / "logs" / "round-001" / "n1-w1.log").read_text() == "no pid file\n"   # kept, as on the other two paths


def real_sup(tmp_path, qp, start, **kw):
    """The real command runner: start/stop/archive run in a shell, with the default pid and liveness checks."""
    return ns.Supervisor("pack-a", qp, stream_v1.open_store(str(tmp_path / "store")), tmp_path / "status" / "pack-a.json", tmp_path / "logs",
                         start, "true", commit=COMMIT, poll=0.05, **kw)


def test_a_failed_start_reports_the_last_lines_of_its_output(tmp_path):
    """18 Dec rehearsal of #2309: the supervisor printed only 'the start command failed with exit 1'; the reason was in the captured output."""
    qp, store, clock, ids = make(tmp_path)
    s = real_sup(tmp_path, qp, 'echo "starting"; echo "FileNotFoundError: out/work_east/stages_east.json" >&2; exit 1')
    assert s.run() == ns.FAILED
    reason = status(tmp_path)["reason"]
    assert "could not start (exit 1)" in reason and "FileNotFoundError: out/work_east/stages_east.json" in reason


def test_the_start_command_gets_log_dir_and_each_rounds_worker_log_is_kept(tmp_path):
    """The start command writes its pid file and log through LOG_DIR (= --log-dir). Round 1 commits one part, round 2 the other, both under the
    same worker id, as start_workers.sh does: round 1's log must survive round 2."""
    qp, store, clock, ids = make(tmp_path)
    d = tmp_path / "store" / "done"
    start = (f'mkdir -p {d}; if [ -f {d}/{ids[0]}.json ]; then p={ids[1]}; r=2; else p={ids[0]}; r=1; fi; '
             f"""printf '{{"part": "%s", "script_commit": "{COMMIT}", "attempt": "w-1", "fingerprint": "{"f" * 64}", """
             f""""outputs": [{{"key": "out/%s/w-1/s.bin", "bytes": 4, "sha256": "{"a" * 64}"}}]}}' "$p" "$p" > {d}/$p.json; """
             'echo "round $r" > "$LOG_DIR/n1-w1.log"; sh -c \'echo $$ > "$LOG_DIR/n1-w1.pid"\'')
    s = real_sup(tmp_path, qp, start)
    assert s.run() == ns.COMPLETE
    logs = tmp_path / "logs"
    assert (logs / "round-001" / "n1-w1.log").read_text() == "round 1\n"
    assert (logs / "round-002" / "n1-w1.log").read_text() == "round 2\n"
    assert not (logs / "n1-w1.log").exists()


def test_a_rerun_in_the_same_log_folder_numbers_its_rounds_after_the_earlier_ones(tmp_path):
    """Round numbers start at 1 in each supervisor process: a rerun, or the next pack's supervisor, in the same --log-dir must not overwrite
    round-001/ of the earlier run (Data B lead review of #2318 at 5139ce7b, follow-up 1)."""
    qp, store, clock, ids = make(tmp_path)
    earlier = tmp_path / "logs" / "round-001"
    earlier.mkdir()
    (earlier / "n1-w1.log").write_text("earlier run\n")

    def start(n):
        (tmp_path / "logs" / "n1-w1.log").write_text("this run\n")
        for p in ids:
            done(store, p)
        return 0
    s, calls = sup(tmp_path, qp, store, clock, start)
    assert s.run() == ns.COMPLETE and calls["n"] == 1
    assert (earlier / "n1-w1.log").read_text() == "earlier run\n"
    assert (tmp_path / "logs" / "round-002" / "n1-w1.log").read_text() == "this run\n"


# ---- the node summary is judged against the manifest ----
IDS = {"code_sha256": "1" * 64, "dictionary_sha256": "2" * 64, "encoder_sha256": "3" * 64, "byte_table_sha256": "4" * 64, "cleaner_sha256": "5" * 64, "dictionary_archive_sha256": "6" * 64, "requirements_sha256": "7" * 64}


def manifest(tmp_path):
    e = fx.write_bundle(tmp_path / "control-east.tgz", {"pack-a": fx.sealed_pack("pack-a"), "pack-b": fx.sealed_pack("pack-b")})
    w = fx.write_bundle(tmp_path / "control-west.tgz", {"pack-c": fx.sealed_pack("pack-c")})
    caps = tmp_path / "caps.csv"
    caps.write_text("pack_id,queued\npack-a,yes\npack-b,yes\npack-c,yes\n")
    m = rm.compile_manifest("run-1", caps, {"east": e, "west": w}, IDS, COMMIT)
    f = tmp_path / "m.json"
    f.write_text(json.dumps(m))
    return f


def write_status(d, pack, st, expected=2):
    ns.atomic_write(d / f"{pack}.json", {"pack": pack, "status": st, "expected": expected})


def test_the_node_summary_is_incomplete_when_a_manifest_pack_has_no_status(tmp_path, capsys):
    f = manifest(tmp_path)
    d = tmp_path / "st"
    write_status(d, "pack-a", "COMPLETE")
    out = tmp_path / "node.json"
    assert ns.main(["summary", "--manifest", str(f), "--region", "east", "--status-dir", str(d), "--out", str(out)]) == 4
    assert "NODE_INCOMPLETE" in capsys.readouterr().out and json.loads(out.read_text())["packs"]["pack-b"] == "MISSING"


def test_the_node_summary_is_done_only_when_every_manifest_pack_of_the_region_is_complete(tmp_path, capsys):
    f = manifest(tmp_path)
    d = tmp_path / "st"
    write_status(d, "pack-a", "COMPLETE")
    write_status(d, "pack-b", "COMPLETE")
    assert ns.main(["summary", "--manifest", str(f), "--region", "east", "--status-dir", str(d), "--out", str(tmp_path / "n.json")]) == 0
    assert "NODE_DONE" in capsys.readouterr().out
    write_status(d, "pack-b", "BUDGET_STOP")
    assert ns.main(["summary", "--manifest", str(f), "--region", "east", "--status-dir", str(d), "--out", str(tmp_path / "n.json")]) == 4


def test_a_status_for_another_part_count_is_a_mismatch_not_a_completion(tmp_path):
    f = manifest(tmp_path)
    d = tmp_path / "st"
    write_status(d, "pack-a", "COMPLETE", expected=99)
    write_status(d, "pack-b", "COMPLETE")
    out = tmp_path / "n.json"
    ns.main(["summary", "--manifest", str(f), "--region", "east", "--status-dir", str(d), "--out", str(out)])
    assert json.loads(out.read_text())["packs"]["pack-a"] == "MISMATCH"


# ---- review a91c74fc FL-007/008 ----
def test_a_marker_with_only_a_matching_commit_and_an_unrelated_part_is_not_done():
    assert ns.marker_ok({"part": "x", "pins": {"script_commit": COMMIT}}, "unrelated", COMMIT) is False      # the reviewer's probe: a bare commit, another part id
    assert ns.marker_ok({"pins": {"script_commit": COMMIT}}, "x", COMMIT) is False
    good = {"part": "x", "script_commit": COMMIT, "attempt": "w-1", "fingerprint": "f" * 64, "outputs": [{"key": "out/x/w-1/s.bin", "bytes": 4, "sha256": "a" * 64}]}
    assert ns.marker_ok(good, "x", COMMIT) is True
    assert ns.marker_ok(dict(good, outputs=[]), "x", COMMIT) is False
    assert ns.marker_ok(dict(good, outputs=[{"key": "out/x/w-2/s.bin", "bytes": 4, "sha256": "a" * 64}]), "x", COMMIT) is False   # an output of another attempt
    assert ns.marker_ok(dict(good, fingerprint=""), "x", COMMIT) is False


def test_a_cold_queue_costs_three_listings_and_no_per_part_probes(tmp_path):
    qp, store, clock, ids = make(tmp_path, names=tuple(f"f{i:03d}.parquet" for i in range(50)))

    class Counting:
        def __init__(self, s):
            self.s, self.calls = s, {"names": 0, "exists": 0, "get": 0}

        def names(self, p):
            self.calls["names"] += 1
            return self.s.names(p)

        def exists(self, k):
            self.calls["exists"] += 1
            return self.s.exists(k)

        def get_json(self, k):
            self.calls["get"] += 1
            return self.s.get_json(k)
    c = Counting(store)
    snap = ns.snapshot(c, stream_v1.read_queue(qp), COMMIT)
    assert len(snap["pending"]) == 50 and c.calls == {"names": 3, "exists": 0, "get": 0}


def test_a_validated_marker_is_read_once_per_supervisor_not_once_per_snapshot(tmp_path):
    qp, store, clock, ids = make(tmp_path)
    for p in ids:
        done(store, p)
    gets = []
    real = store.get_json
    store.get_json = lambda k: (gets.append(k), real(k))[1]
    cache = {}
    for _ in range(3):
        assert ns.snapshot(store, stream_v1.read_queue(qp), COMMIT, cache=cache)["done"] == len(ids)
    assert len(gets) == len(ids)


def test_attempt_counts_survive_a_supervisor_restart(tmp_path):
    qp, store, clock, ids = make(tmp_path)
    s1 = sup(tmp_path, qp, store, clock, lambda n: 0)[0]
    s1.attempts = {ids[0]: 2}
    ns.atomic_write(s1.attempts_file, s1.attempts)
    s2 = sup(tmp_path, qp, store, clock, lambda n: 0)[0]
    assert s2.attempts == {ids[0]: 2}


def test_data_a_review_a_replaced_marker_is_read_again_not_taken_from_the_cache(tmp_path):
    ids = ["train/p/a.parquet"]
    qp = tmp_path / "q.jsonl"
    qp.write_text("".join(json.dumps({"part": i}) + "\n" for i in ids))
    good = {"part": ids[0], "attempt": "a1", "fingerprint": "f" * 64, "script_commit": COMMIT,
            "outputs": [{"key": f"out/{ids[0]}/a1/s.bin", "bytes": 4, "sha256": "0" * 64}]}

    class Versioned:
        def __init__(self):
            self.docs, self.t = {}, {}

        def names(self, prefix):
            return [k.split("/", 1)[1] for k in self.docs if k.startswith(prefix)]

        def modified_map(self, prefix):
            return {k.split("/", 1)[1]: self.t[k] for k in self.docs if k.startswith(prefix)}

        def get_json(self, key):
            return self.docs[key]

    st = Versioned()
    key = f"done/{ids[0]}.json"
    st.docs[key], st.t[key] = good, 1.0
    cache = {}
    assert ns.snapshot(st, stream_v1.read_queue(qp), COMMIT, cache=cache)["done"] == 1
    st.docs[key], st.t[key] = {"part": ids[0], "attempt": "a2"}, 2.0          # requeue replaced it with something invalid, with no absent listing between
    snap = ns.snapshot(st, stream_v1.read_queue(qp), COMMIT, cache=cache)
    assert snap["done"] == 0 and snap["unusable_markers"] == [ids[0]]
    del st.docs[key]                                                            # deleted, then back again with the good content at a new time
    assert ns.snapshot(st, stream_v1.read_queue(qp), COMMIT, cache=cache)["done"] == 0
    st.docs[key], st.t[key] = good, 3.0
    assert ns.snapshot(st, stream_v1.read_queue(qp), COMMIT, cache=cache)["done"] == 1


def test_data_a_review_a_replacement_in_the_same_second_is_seen_through_the_object_identity(tmp_path):
    import os as _os
    store = stream_v1.LocalStore(tmp_path / "s")
    ids = ["p-a.parquet"]
    qp = tmp_path / "q.jsonl"
    qp.write_text(json.dumps({"part": ids[0]}) + "\n")
    good = {"part": ids[0], "attempt": "a1", "fingerprint": "f" * 64, "script_commit": COMMIT, "outputs": [{"key": f"out/{ids[0]}/a1/s.bin", "bytes": 4, "sha256": "0" * 64}]}
    key = f"done/{ids[0]}.json"
    store.put_json(key, good)
    p = store._p(key)
    cache = {}
    assert ns.snapshot(store, stream_v1.read_queue(qp), COMMIT, cache=cache)["done"] == 1
    st = p.stat()
    p.unlink()
    store.put_json(key, {"part": ids[0], "attempt": "a2"})                            # invalid replacement ...
    _os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))                                  # ... with exactly the same modification time
    assert ns.snapshot(store, stream_v1.read_queue(qp), COMMIT, cache=cache)["done"] == 0


def killed_on(store, clock, pid, worker="w1", host=stream_v1.HOST):
    """What a worker killed on a part (out of memory, SIGKILL) leaves: its claim, still 'claimed', and a 'downloaded' state; no failed record."""
    store.put_json(f"claims/{pid}.json", {"part": pid, "worker": worker, "host": host, "status": "claimed", "expires": clock() + 240})
    store.put_json(f"state/{pid}.json", {"part": pid, "status": "downloaded"})


def test_a_part_that_kills_its_worker_every_round_ends_failed_after_its_attempts(tmp_path):
    """Before: no failed state, so no attempt was counted; the pack ran all 20 rounds to a resumable INCOMPLETE, and again on every rerun."""
    qp, store, clock, ids = make(tmp_path)

    def worker(n):
        done(store, ids[0])
        killed_on(store, clock, ids[1])
        clock.t += 300   # the claim has expired by the time the round ends
        return 0
    s, calls = sup(tmp_path, qp, store, clock, worker, max_attempts=3)
    assert s.run() == ns.FAILED and calls["n"] == 3
    st = status(tmp_path)
    assert st["terminal_failed"] == [ids[1]] and st["attempts"] == {ids[1]: 3}
    assert "exited without a result" in st["failed"][ids[1]]
    assert st["status"] == "FAILED" and f"{ids[1]}: the worker exited without a result" in st["reason"]


def test_a_worker_killed_once_uses_one_attempt_and_the_next_round_finishes(tmp_path):
    qp, store, clock, ids = make(tmp_path)

    def worker(n):
        done(store, ids[0])
        if n == 1:
            killed_on(store, clock, ids[1])   # the claim is still live: the restarted worker has the same id and takes it back
        else:
            done(store, ids[1])
        return 0
    s, calls = sup(tmp_path, qp, store, clock, worker)
    assert s.run() == ns.COMPLETE and calls["n"] == 2 and status(tmp_path)["attempts"] == {ids[1]: 1}


@pytest.mark.parametrize("stop", ["drain", "deadline"])
def test_a_round_stopped_for_a_drain_or_the_deadline_uses_no_attempt(tmp_path, stop):
    """stop_workers kills the workers then: their claims stay, but the part did not fail."""
    qp, store, clock, ids = make(tmp_path)
    drain = tmp_path / "DRAIN"

    def worker(n):
        killed_on(store, clock, ids[1])
        if stop == "drain":
            drain.write_text("budget")
        else:
            clock.t += 5000
        return 0
    s, _ = sup(tmp_path, qp, store, clock, worker, drain_file=drain, deadline=clock() + 3000)
    s.is_alive = lambda p: True   # the workers are still running when the drain or the deadline comes
    assert s.run() == ns.BUDGET_STOP and status(tmp_path)["attempts"] == {}


def test_a_claim_of_a_worker_not_started_by_this_round_uses_no_attempt(tmp_path):
    """Another node's worker (not in this round's pid files) holding a part is a wait, not a try."""
    qp, store, clock, ids = make(tmp_path)

    def worker(n):
        done(store, ids[0])
        if n == 1:
            killed_on(store, clock, ids[1], worker="other-node-w1")
        else:
            done(store, ids[1])
        return 0
    s, calls = sup(tmp_path, qp, store, clock, worker)
    assert s.run() == ns.COMPLETE and status(tmp_path)["attempts"] == {}


def test_a_failed_part_whose_claim_was_not_released_uses_one_attempt_not_two(tmp_path):
    """Data B review: the failed state and the kill rule must not both count. The release of a failed part's claim can fail (a store error), so both can show."""
    qp, store, clock, ids = make(tmp_path)

    def worker(n):
        done(store, ids[0])
        killed_on(store, clock, ids[1])
        store.put_json(f"state/{ids[1]}.json", {"status": "failed", "error": "stage clean exited 1"})
        clock.t += 300
        return 0
    s, calls = sup(tmp_path, qp, store, clock, worker, max_attempts=2)
    assert s.run() == ns.FAILED and calls["n"] == 2
    st = status(tmp_path)
    assert st["attempts"] == {ids[1]: 2} and st["failed"][ids[1]] == "stage clean exited 1"


def test_a_claim_of_the_same_worker_id_on_another_node_uses_no_attempt(tmp_path):
    """Review on #2380: ids are $PREFIX-w<i> with PREFIX the short hostname by default, so two nodes can both have w1. Only this node's claims count."""
    qp, store, clock, ids = make(tmp_path)

    def worker(n):
        done(store, ids[0])
        if n == 1:
            killed_on(store, clock, ids[1], host="another-node")
        else:
            done(store, ids[1])
        return 0
    s, calls = sup(tmp_path, qp, store, clock, worker)
    assert s.run() == ns.COMPLETE and status(tmp_path)["attempts"] == {}


def test_a_killed_worker_with_a_prefetched_part_uses_one_attempt_of_each(tmp_path):
    """Review on #2380, pins the known limit: stream_v1 claims and downloads part i+1 while it processes part i, and the claim does not say which part
    was running. A worker killed every round therefore uses an attempt of both, and the FAILED status names both with the same reason."""
    qp, store, clock, ids = make(tmp_path, names=("a.parquet", "b.parquet", "c.parquet"))

    def worker(n):
        done(store, ids[0])
        killed_on(store, clock, ids[1])   # running when the worker was killed
        killed_on(store, clock, ids[2])   # prefetched, not started
        clock.t += 300
        return 0
    s, calls = sup(tmp_path, qp, store, clock, worker, max_attempts=3)
    assert s.run() == ns.FAILED and calls["n"] == 3
    st = status(tmp_path)
    assert st["attempts"] == {ids[1]: 3, ids[2]: 3} and st["terminal_failed"] == sorted(ids[1:])
    assert all("exited without a result" in st["failed"][p] for p in ids[1:])


def failed_once(store, clock, pid):
    """What stream_v1 writes when a part fails: a failed state stamped with the time of the write."""
    store.put_json(f"state/{pid}.json", {"status": "failed", "error": "stage clean exited 1", "updated": f"t{clock():.0f}"})


def test_a_failed_state_left_from_an_earlier_round_uses_no_more_attempts(tmp_path):
    """#2380 review (Data B): one real failure, then two rounds whose workers never reach the part. Before, each of those rounds counted the
    old failed state again and the pack ended FAILED, 'used 3 attempts', after one try; now the part is tried again and completes."""
    qp, store, clock, ids = make(tmp_path)

    def worker(n):
        done(store, ids[0])
        if n == 1:
            failed_once(store, clock, ids[1])
        elif n == 4:
            done(store, ids[1])
        clock.t += 300
        return 0
    s, calls = sup(tmp_path, qp, store, clock, worker, max_attempts=3)
    assert s.run() == ns.COMPLETE
    assert calls["n"] == 4 and status(tmp_path)["attempts"] == {ids[1]: 1}


def test_a_failed_state_from_an_earlier_run_uses_no_attempt_after_a_restart(tmp_path):
    """The attempts survive a restart (<status>.attempts.json), so a rerun must not count the same old failed state on top of them."""
    qp, store, clock, ids = make(tmp_path)
    failed_once(store, clock, ids[1])
    (tmp_path / "status").mkdir()
    (tmp_path / "status" / "pack-a.attempts.json").write_text(json.dumps({ids[1]: 2}))

    def worker(n):
        done(store, ids[0])
        if n == 2:
            done(store, ids[1])
        clock.t += 300
        return 0
    s, calls = sup(tmp_path, qp, store, clock, worker, max_attempts=3)
    assert s.run() == ns.COMPLETE
    assert calls["n"] == 2 and status(tmp_path)["attempts"] == {ids[1]: 2}


def test_a_part_that_fails_again_in_a_later_round_uses_another_attempt(tmp_path):
    """A new failed state (a new `updated`) is a new try: a part that fails every round still ends FAILED after its attempts."""
    qp, store, clock, ids = make(tmp_path)

    def worker(n):
        done(store, ids[0])
        failed_once(store, clock, ids[1])
        clock.t += 300
        return 1
    s, calls = sup(tmp_path, qp, store, clock, worker, max_attempts=3)
    s.run_cmd = lambda cmd: (calls.__setitem__("n", calls["n"] + 1) or worker(calls["n"]) and 0) if cmd == "START" else 0
    assert s.run() == ns.FAILED
    assert calls["n"] == 3 and status(tmp_path)["attempts"] == {ids[1]: 3}
