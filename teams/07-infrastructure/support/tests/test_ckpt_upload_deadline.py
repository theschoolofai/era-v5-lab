"""Checkpointer.wait() ends when a store call of the newest upload has not returned for upload_timeout_s (#1935).

wait() used to join the upload thread with no timeout, so a final save on a store that does not answer kept the main
run's node with no limit and no event. Now:
- a stuck store call ends the wait: wait() returns False, and checkpoint.failed (UploadTimeout) names the step;
- the upload that ends after that does not commit: latest.json and commits.jsonl keep the last commit, and the next
  save is not held by it;
- a long upload whose calls keep returning is still waited for: the limit is per store call, not per save;
- a latest.json write already sent when the wait ends is named in the event;
- a process that exits after wait() gave up ends: the save's store calls run on daemon threads, not on
  ThreadPoolExecutor threads, which Python joins at exit.

save() waits for the previous upload by the same rule (Release, on #1946: the final save waited for the last interval
upload with no limit, before it reached wait()):
- a save behind a stuck upload gives it up and is skipped: save() returns False, checkpoint.failed names the stuck
  step (UploadTimeout) and the skipped one (previous_upload_stuck), wait() then returns False, and neither commits;
- the save after that commits, as training goes on after a skipped interval save;
- a save behind a long upload whose calls keep returning waits for it, and both commit;
- a process whose final save was skipped exits 75 and ends.

Two checks from Release's own test (#1946), which guard both cases above:
- the stuck step is reported once, also after its upload has ended (the events are read again then);
- a wait() after a give-up returns False at once: a second wait() after wait() gave up, and the wait() after save()
  gave up, each timed on a helper thread.

The runs use the real Checkpointer on the folder store with upload_timeout_s=LIMIT_S, as test_ckpt.py does
(V5_TEST_REMOTE=s3://... runs them on S3). A blocked store call waits for an event that the test sets after it has
looked. The exit checks run this file as a child process, which exits 75 when the final save is skipped or wait()
returns False, as the trainer does after a final save that did not commit. The runs and their setup checks are in
setUpClass.

  cd teams/07-infrastructure/support/tests && python -m pytest test_ckpt_upload_deadline.py -q
"""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest import mock

import torch

HERE = Path(__file__).resolve().parent
TEAM7 = HERE.parents[1]
sys.path[:0] = [str(TEAM7), str(HERE.parent / "simulation")]
from ckpt.ckpt import Checkpointer  # noqa: E402
from common.events import read_all  # noqa: E402
from trainer.tiny import SyntheticLoader, TinyLM, lm_loss, make_probe_fn  # noqa: E402

SEED = 1234
STUCK = 4        # the step whose store call does not answer
NEXT = 6         # the save behind it (the final save of a trainer)
LATER = 8        # the save after that one
LIMIT_S = 0.5    # upload_timeout_s
GRACE_S = 5.0    # time past LIMIT_S before the test calls wait() stuck
SLOW_S = 0.25    # each step-4 upload in the slow run: under LIMIT_S, three of them over it
EXIT_S = 60.0    # the child process must end within this


def tiny_state():
    model = TinyLM(SEED)
    return model, torch.optim.AdamW(model.parameters(), lr=1e-3), SyntheticLoader(SEED, 8, 0, 1), make_probe_fn(SEED)


def train_steps(model, optim, loader, n):
    for _ in range(n):
        ntp, mtp = lm_loss(model, loader.next())
        optim.zero_grad(set_to_none=True)
        (ntp + 0.0 * mtp).backward()
        optim.step()


def events_for(events, name, step):
    return [e for e in read_all(events) if e["event"] == name and e.get("step") == step]


def timed_wait(cp, limit_s):
    """cp.wait() on a helper thread: (it returned within limit_s, its result, seconds taken or waited)."""
    result = {}
    waiter = threading.Thread(target=lambda: result.setdefault("ok", cp.wait()), daemon=True)
    t0 = time.monotonic()
    waiter.start()
    waiter.join(limit_s)
    return not waiter.is_alive(), result.get("ok"), round(time.monotonic() - t0, 2)


def checkpointer(tmp, run_id):
    base = os.environ.get("V5_TEST_REMOTE")
    remote = f"{base.rstrip('/')}/{os.path.basename(os.path.dirname(tmp))}" if base else os.path.join(tmp, "store")
    return Checkpointer(run_id, os.path.join(tmp, "nvme"), remote, seed=SEED, upload_timeout_s=LIMIT_S)


def faults(store_cls, mode, entered, release):
    """Store methods for a mode. stuck_put: step STUCK's uploads block until release. stuck_commit: its latest.json
    write blocks until release. slow: its uploads take SLOW_S each. clean: no fault."""
    real_put, real_if = store_cls.put_file, store_cls.put_json_if

    def put_file(self, src, key):
        if f"step_{STUCK:08d}" in key and mode in ("stuck_put", "slow"):
            entered.set()
            if mode == "stuck_put":
                release.wait()
            else:
                time.sleep(SLOW_S)
        return real_put(self, src, key)

    def put_json_if(self, key, obj, ver):
        if mode == "stuck_commit" and key == "latest.json" and obj.get("step") == STUCK:
            entered.set()
            release.wait()
        return real_if(self, key, obj, ver)
    return {"put_file": put_file, "put_json_if": put_json_if}


def run(tmp, mode):
    """Save step 2, then step STUCK under `mode`: how wait() stands after LIMIT_S + GRACE_S; then, once the fault is
    released and the upload has ended, what the store holds; in mode stuck_put, a save of step 6 after that."""
    events = os.path.join(tmp, "events")
    entered, release = threading.Event(), threading.Event()
    got, result = {}, {}
    env = {"V5_EVENTS_DIR": events, "V5_ASYNC_SAVE": "0"}
    if mode == "slow":
        env["V5_SAVE_THREADS"] = "1"   # one upload at a time: the save takes longer than LIMIT_S, no call does
    with mock.patch.dict(os.environ, env):
        cp = checkpointer(tmp, mode)
        store_cls = type(cp.store)
        model, optim, loader, probe = tiny_state()
        if cp.restore(model, optim, loader, probe) is not None:
            raise RuntimeError("setup: the run is not fresh")
        with mock.patch.multiple(store_cls, **faults(store_cls, mode, entered, release)):
            train_steps(model, optim, loader, 2)
            cp.save(2, model, optim, loader, probe)
            got["committed_2"] = cp.wait()
            train_steps(model, optim, loader, 2)
            cp.save(STUCK, model, optim, loader, probe)
            waiter = threading.Thread(target=lambda: result.setdefault("ok", cp.wait()), daemon=True)
            t0 = time.monotonic()
            waiter.start()
            waiter.join(LIMIT_S + GRACE_S)
            got["waited_s"] = round(time.monotonic() - t0, 2)
            got["returned"], got["result"], got["entered"] = not waiter.is_alive(), result.get("ok"), entered.is_set()
            got["failed"] = [(e["cause"], e.get("detail", "")) for e in events_for(events, "checkpoint.failed", STUCK)]
            if mode == "stuck_put":
                got["again"] = timed_wait(cp, GRACE_S)   # a second wait() after the give-up, before the release
            release.set()
            waiter.join(60)
            cp._thread.join(60)   # the released upload ends before the folder is read or removed
            if waiter.is_alive() or cp._thread.is_alive():
                raise RuntimeError("cleanup: the upload did not end after the release")
            got["failed_after"] = [e["cause"] for e in events_for(events, "checkpoint.failed", STUCK)]
            got["upload_s"] = [e.get("upload_s") for e in events_for(events, "checkpoint.committed", STUCK)]
            got["latest"] = (cp.store.get_json_ver("latest.json")[0] or {}).get("step")
            got["history"] = [c["step"] for c in cp.commits()]
            if mode == "stuck_put":
                train_steps(model, optim, loader, 2)
                cp.save(6, model, optim, loader, probe)
                t0 = time.monotonic()
                got["committed_6"] = cp.wait()
                got["wait_6_s"] = round(time.monotonic() - t0, 2)
                got["latest_6"] = (cp.store.get_json_ver("latest.json")[0] or {}).get("step")
    return got


def run_save(tmp, mode):
    """Save step 2, then step STUCK under `mode`, then, while STUCK's upload is in flight, save step NEXT as a trainer's
    final save: how that save stands after LIMIT_S + GRACE_S, and wait() after it; once the fault is released and the
    upload has ended, what the store holds; in mode stuck_put, a save of step LATER after that."""
    events = os.path.join(tmp, "events")
    entered, release = threading.Event(), threading.Event()
    got, result = {}, {}
    env = {"V5_EVENTS_DIR": events, "V5_ASYNC_SAVE": "0"}
    if mode == "slow":
        env["V5_SAVE_THREADS"] = "1"   # one upload at a time: the save takes longer than LIMIT_S, no call does
    with mock.patch.dict(os.environ, env):
        cp = checkpointer(tmp, f"save-{mode}")
        store_cls = type(cp.store)
        model, optim, loader, probe = tiny_state()
        if cp.restore(model, optim, loader, probe) is not None:
            raise RuntimeError("setup: the run is not fresh")
        with mock.patch.multiple(store_cls, **faults(store_cls, mode, entered, release)):
            train_steps(model, optim, loader, 2)
            cp.save(2, model, optim, loader, probe)
            got["committed_2"] = cp.wait()
            train_steps(model, optim, loader, 2)
            cp.save(STUCK, model, optim, loader, probe)
            got["entered"] = entered.wait(GRACE_S)        # STUCK's upload is in flight before the next save starts
            train_steps(model, optim, loader, 2)
            saver = threading.Thread(daemon=True, target=lambda: result.setdefault(
                "saved", cp.save(NEXT, model, optim, loader, probe, reason="final")))
            t0 = time.monotonic()
            saver.start()
            saver.join(LIMIT_S + GRACE_S)
            got["save_s"] = round(time.monotonic() - t0, 2)
            got["returned"], got["saved"] = not saver.is_alive(), result.get("saved")
            if mode == "stuck_put" and got["returned"]:
                # the wait() after save() gave up, timed (before the release, as a trainer's would run)
                got["wait_returned"], got["committed"], got["wait_s"] = timed_wait(cp, GRACE_S)
            else:
                got["committed"] = cp.wait() if got["returned"] else None
            got["failed"] = {s: [e["cause"] for e in events_for(events, "checkpoint.failed", s)] for s in (STUCK, NEXT)}
            release.set()
            saver.join(60)
            cp._thread.join(60)   # the released upload ends before the folder is read or removed
            if saver.is_alive() or cp._thread.is_alive():
                raise RuntimeError("cleanup: the upload did not end after the release")
            got["failed_after"] = {s: [e["cause"] for e in events_for(events, "checkpoint.failed", s)]
                                   for s in (STUCK, NEXT)}
            got["upload_s"] = [e.get("upload_s") for e in events_for(events, "checkpoint.committed", STUCK)]
            got["latest"] = (cp.store.get_json_ver("latest.json")[0] or {}).get("step")
            got["history"] = [c["step"] for c in cp.commits()]
            if mode == "stuck_put":
                train_steps(model, optim, loader, 2)
                got["saved_later"] = cp.save(LATER, model, optim, loader, probe)
                got["committed_later"] = cp.wait()
                got["latest_later"] = (cp.store.get_json_ver("latest.json")[0] or {}).get("step")
    return got


def child(tmp):
    """Run as a child process: step STUCK's uploads never answer; exit 75 if wait() returns False."""
    entered, release = threading.Event(), threading.Event()   # release is never set
    with mock.patch.dict(os.environ, {"V5_EVENTS_DIR": os.path.join(tmp, "events"), "V5_ASYNC_SAVE": "0"}):
        cp = checkpointer(tmp, "exit")
        store_cls = type(cp.store)
        model, optim, loader, probe = tiny_state()
        cp.restore(model, optim, loader, probe)
        with mock.patch.multiple(store_cls, **faults(store_cls, "stuck_put", entered, release)):
            train_steps(model, optim, loader, 2)
            cp.save(2, model, optim, loader, probe)
            committed_2 = cp.wait()
            train_steps(model, optim, loader, 2)
            cp.save(STUCK, model, optim, loader, probe)
            ok = cp.wait()
    print(json.dumps({"committed_2": committed_2, "entered": entered.is_set(), "result": ok}), flush=True)
    sys.exit(0 if ok else 75)


def child_final(tmp):
    """Run as a child process: step STUCK's uploads never answer, then the final save of step NEXT; exit 75 unless that
    save was made and wait() returns True, as train_week2.py does after its final save."""
    entered, release = threading.Event(), threading.Event()   # release is never set
    with mock.patch.dict(os.environ, {"V5_EVENTS_DIR": os.path.join(tmp, "events"), "V5_ASYNC_SAVE": "0"}):
        cp = checkpointer(tmp, "exit-final")
        store_cls = type(cp.store)
        model, optim, loader, probe = tiny_state()
        cp.restore(model, optim, loader, probe)
        with mock.patch.multiple(store_cls, **faults(store_cls, "stuck_put", entered, release)):
            train_steps(model, optim, loader, 2)
            cp.save(2, model, optim, loader, probe)
            committed_2 = cp.wait()
            train_steps(model, optim, loader, 2)
            cp.save(STUCK, model, optim, loader, probe)
            reached = entered.wait(GRACE_S)
            train_steps(model, optim, loader, 2)
            requested = cp.save(NEXT, model, optim, loader, probe, reason="final")
            committed = cp.wait()
    print(json.dumps({"committed_2": committed_2, "entered": reached, "requested": requested,
                      "committed": committed}), flush=True)
    sys.exit(0 if requested and committed else 75)


def run_child(tmp, flag="--child"):
    """The child's exit code and report, or ended False if it was still running after EXIT_S (then killed)."""
    t0 = time.monotonic()
    try:
        p = subprocess.run([sys.executable, str(Path(__file__).resolve()), flag, tmp], cwd=str(HERE),
                           capture_output=True, text=True, timeout=EXIT_S)
    except subprocess.TimeoutExpired:
        return {"ended": False, "code": None, "report": None, "s": round(time.monotonic() - t0, 2), "stderr": ""}
    lines = [x for x in p.stdout.splitlines() if x.startswith("{")]
    return {"ended": True, "code": p.returncode, "report": json.loads(lines[-1]) if lines else None,
            "s": round(time.monotonic() - t0, 2), "stderr": p.stderr[-800:]}


class UploadDeadlineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = TemporaryDirectory()
        cls.runs = {m: run(os.path.join(cls._tmp.name, m), m) for m in ("clean", "stuck_put", "stuck_commit", "slow")}
        cls.exit = run_child(os.path.join(cls._tmp.name, "exit"))
        cls.saves = {m: run_save(os.path.join(cls._tmp.name, f"save-{m}"), m) for m in ("stuck_put", "slow")}
        cls.final_exit = run_child(os.path.join(cls._tmp.name, "exit-final"), "--child-final")
        for mode, r in cls.saves.items():
            if not (r["committed_2"] and r["entered"]):
                raise AssertionError(f"setup: save run {mode} did not commit step 2 or reach its step-{STUCK} "
                                     f"fault: {r}")
        slow_save = cls.saves["slow"]
        if not (slow_save["upload_s"] and slow_save["upload_s"][0] > LIMIT_S):
            raise AssertionError(f"setup: in the slow save run, step {STUCK}'s upload did not take longer than "
                                 f"LIMIT_S: {slow_save}")
        final = cls.final_exit["report"]
        if cls.final_exit["ended"] and not (final and final["committed_2"] and final["entered"]):
            raise AssertionError(f"setup: the final-save child did not commit step 2 or reach its fault: "
                                 f"{cls.final_exit}")
        for mode, r in cls.runs.items():
            if not r["committed_2"]:
                raise AssertionError(f"setup: run {mode} did not commit step 2: {r}")
            if mode != "clean" and not r["entered"]:
                raise AssertionError(f"setup: run {mode} never reached its step-{STUCK} fault: {r}")
        slow = cls.runs["slow"]
        if not (slow["upload_s"] and slow["upload_s"][0] > LIMIT_S):
            raise AssertionError(f"setup: the slow upload did not take longer than LIMIT_S, so it does not show that "
                                 f"the limit is per store call: {slow}")
        report = cls.exit["report"]
        if cls.exit["ended"] and not (report and report["committed_2"] and report["entered"]):
            raise AssertionError(f"setup: the child did not commit step 2 or reach its fault: {cls.exit}")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_control_an_answering_store_commits_in_time(self):
        c = self.runs["clean"]
        self.assertEqual((c["returned"], c["result"], c["failed"], c["latest"]), (True, True, [], STUCK), str(c))

    def test_a_stuck_upload_ends_the_wait_and_is_reported(self):
        s = self.runs["stuck_put"]
        self.assertEqual((s["returned"], s["result"], [c for c, _ in s["failed"]]), (True, False, ["UploadTimeout"]),
                         f"the step-{STUCK} upload has not answered for {s['waited_s']} s (upload_timeout_s="
                         f"{LIMIT_S}): {s}")

    def test_the_upload_that_ends_later_does_not_commit(self):
        s = self.runs["stuck_put"]
        self.assertEqual((s["latest"], STUCK in s["history"], s["upload_s"]), (2, False, []),
                         f"after wait() gave up, the released upload still committed step {STUCK}: {s}")

    def test_the_next_save_is_not_held_and_commits(self):
        s = self.runs["stuck_put"]
        self.assertEqual((s["committed_6"], s["latest_6"]), (True, 6), str(s))
        self.assertLess(s["wait_6_s"], LIMIT_S + GRACE_S, str(s))

    def test_a_long_upload_whose_calls_return_is_waited_for(self):
        s = self.runs["slow"]
        self.assertEqual((s["returned"], s["result"], s["failed"], s["latest"]), (True, True, [], STUCK), str(s))

    def test_a_latest_json_write_already_sent_is_named(self):
        s = self.runs["stuck_commit"]
        self.assertEqual((s["returned"], s["result"], [c for c, _ in s["failed"]]), (True, False, ["UploadTimeout"]),
                         str(s))
        self.assertIn("already sent", s["failed"][0][1], str(s))

    def test_a_process_that_exits_after_wait_gave_up_ends(self):
        e = self.exit
        result = e["report"]["result"] if e["report"] else None
        self.assertEqual((e["ended"], e["code"], result), (True, 75, False),
                         f"the child with a stuck step-{STUCK} upload did not exit 75 within {EXIT_S} s: {e}")

    def test_a_save_behind_a_stuck_upload_gives_it_up_and_is_skipped(self):
        s = self.saves["stuck_put"]
        self.assertEqual((s["returned"], s["saved"], s["failed"]),
                         (True, False, {STUCK: ["UploadTimeout"], NEXT: ["previous_upload_stuck"]}),
                         f"the final save of step {NEXT}, behind a step-{STUCK} upload that has not answered: {s}")

    def test_after_that_save_wait_is_false_and_nothing_commits(self):
        s = self.saves["stuck_put"]
        self.assertEqual((s["committed"], s["latest"], s["history"]), (False, 2, [2]), str(s))

    def test_the_save_after_a_skipped_one_commits(self):
        s = self.saves["stuck_put"]
        self.assertEqual((s["saved_later"], s["committed_later"], s["latest_later"]), (True, True, LATER), str(s))

    def test_a_save_behind_a_long_upload_whose_calls_return_waits_and_both_commit(self):
        s = self.saves["slow"]
        self.assertEqual((s["returned"], s["saved"], s["committed"], s["failed"], s["latest"], s["history"]),
                         (True, True, True, {STUCK: [], NEXT: []}, NEXT, [2, STUCK, NEXT]), str(s))

    def test_a_process_whose_final_save_was_skipped_exits_75_and_ends(self):
        e = self.final_exit
        report = e["report"] or {}
        self.assertEqual((e["ended"], e["code"], report.get("requested"), report.get("committed")),
                         (True, 75, False, False),
                         f"the child whose final save sat behind a stuck step-{STUCK} upload did not exit 75 within "
                         f"{EXIT_S} s: {e}")

    def test_the_stuck_step_is_reported_once_also_after_its_upload_ends(self):
        w, s = self.runs["stuck_put"], self.saves["stuck_put"]
        self.assertEqual((w["failed_after"], s["failed_after"]),
                         (["UploadTimeout"], {STUCK: ["UploadTimeout"], NEXT: ["previous_upload_stuck"]}),
                         f"checkpoint.failed once the given-up step-{STUCK} upload has ended: after wait() gave up "
                         f"{w['failed_after']}, after save() gave up {s['failed_after']}")

    def test_a_wait_after_a_give_up_returns_false_at_once(self):
        again = self.runs["stuck_put"]["again"]
        s = self.saves["stuck_put"]
        self.assertEqual((again[0], again[1], s["wait_returned"], s["committed"]), (True, False, True, False),
                         f"a second wait() after wait() gave up {again}; the wait() after save() gave up {s}")
        self.assertLess(max(again[2], s["wait_s"]), LIMIT_S,
                        f"a wait() after a give-up took {again[2]} s (after wait()) and {s['wait_s']} s (after "
                        f"save()); the upload it gave up must not be waited for again")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        child(sys.argv[2])
    if sys.argv[1:2] == ["--child-final"]:
        child_final(sys.argv[2])
    unittest.main()
