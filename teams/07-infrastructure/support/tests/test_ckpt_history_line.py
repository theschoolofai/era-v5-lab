"""A commit whose commits.jsonl line is lost stays in the run's history (#1933).

A save commits in two writes (ckpt/ckpt.py, Checkpointer._upload_and_commit): it moves latest.json to the new step,
then appends the step to commits.jsonl. If the append does not happen (a store error, or a kill between the two
writes), latest.json names a step that commits.jsonl never lists. The restart restores that step, but retention and
--from-step read only commits.jsonl, so before the fix the folder the run restored from was deleted once latest.json
moved on, even when pinned, and --from-step could not find it.

The fix: a failed append is tried again (HISTORY_TRIES); a line that still fails is added before the attempt's next
commit line (checkpoint.history_missing, then checkpoint.history_repaired by commit); and a restore of the commit
latest.json names adds its line when it is missing (checkpoint.history_repaired by restore).

CommitLineLostTests is adapted from Team 1's test_ckpt_commit_line_lost.py (#1933, #1932), without its
expectedFailure: steps 2 and 4 are saved with every step-4 append raising, a new Checkpointer restores step 4 and
commits step 6, then retention runs as a dry run. HistoryTests check the retry, the next commit of the same attempt,
no line added twice, the repaired line's fields, and a repair that fails.

  cd teams/07-infrastructure/support/tests && python -m pytest test_ckpt_history_line.py -q
"""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import torch

HERE = Path(__file__).resolve().parent
TEAM7 = HERE.parents[1]
sys.path[:0] = [str(TEAM7), str(HERE.parent / "simulation")]
from ckpt.ckpt import MANIFEST, Checkpointer, run_retention, run_url  # noqa: E402
import ckpt.ckpt as ckpt_mod  # noqa: E402
from common.events import read_all  # noqa: E402
from trainer.tiny import SyntheticLoader, TinyLM, lm_loss, make_probe_fn  # noqa: E402

SEED = 1234
LOST = 4  # the step whose commits.jsonl line is lost


def tiny_state():
    model = TinyLM(SEED)
    return model, torch.optim.AdamW(model.parameters(), lr=1e-3), SyntheticLoader(SEED, 8, 0, 1), make_probe_fn(SEED)


def train_steps(model, optim, loader, n):
    for _ in range(n):
        ntp, mtp = lm_loss(model, loader.next())
        optim.zero_grad(set_to_none=True)
        (ntp + 0.0 * mtp).backward()
        optim.step()


def removed(remote, run_id, keep):
    out = run_retention(run_url(remote, run_id), keep=keep, dry_run=True, orphan_age_s=0)
    return sorted(out["deleted"] + out["orphans"])


def run(tmp, lose_line):
    """Save steps 2 and 4, restart, save step 6; then what retention and a rollback to step 4 would do."""
    base = os.environ.get("V5_TEST_REMOTE")
    remote = f"{base.rstrip('/')}/{os.path.basename(os.path.dirname(tmp))}" if base else os.path.join(tmp, "store")
    run_id = "lost" if lose_line else "clean"
    events = os.path.join(tmp, "events")
    got = {}
    with mock.patch.dict(os.environ, {"V5_EVENTS_DIR": events, "V5_ASYNC_SAVE": "0"}):
        first = Checkpointer(run_id, os.path.join(tmp, "nvme1"), remote, seed=SEED)
        store_cls = type(first.store)
        real_append = store_cls.append_line

        def append_line(self, key, line):
            if lose_line and key == "commits.jsonl" and json.loads(line)["step"] == LOST:
                raise OSError("the store refused the append (test)")
            return real_append(self, key, line)

        model, optim, loader, probe = tiny_state()
        if first.restore(model, optim, loader, probe) is not None:
            raise RuntimeError("setup: the run is not fresh")
        with mock.patch.object(store_cls, "append_line", append_line):
            for step in (2, LOST):
                train_steps(model, optim, loader, 2)
                first.save(step, model, optim, loader, probe)
                got[f"committed_{step}"] = first.wait()
        latest = first.store.get_json("latest.json")
        got["latest"] = (latest["step"], latest["path"])
        got["manifest"] = first.store.exists(f"{latest['path']}/{MANIFEST}")

        second = Checkpointer(run_id, os.path.join(tmp, "nvme2"), remote, seed=SEED)
        model, optim, loader, probe = tiny_state()
        info = second.restore(model, optim, loader, probe)
        got["restored"] = (info["step"], info["from_path"])
        train_steps(model, optim, loader, 2)
        second.save(6, model, optim, loader, probe)
        got["committed_6"] = second.wait()

        got["commits"] = [c["step"] for c in second.commits()]
        got["removed_keep3"] = removed(remote, run_id, 3)
        second.store.put_json("pins.json", [LOST])
        got["removed_keep1_pinned"] = removed(remote, run_id, 1)
        got["rollback"] = [c["path"] for c in second.candidates(from_step=LOST)]
    got["failed"] = [(e["step"], e["cause"]) for e in read_all(events) if e["event"] == "checkpoint.failed"]
    return got


class CommitLineLostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = TemporaryDirectory()
        cls.clean = run(os.path.join(cls._tmp.name, "clean"), lose_line=False)
        cls.lost = run(os.path.join(cls._tmp.name, "lost"), lose_line=True)
        cls.path4 = cls.lost["latest"][1]
        clean_ok = (cls.clean["committed_2"], cls.clean["committed_4"], cls.clean["committed_6"],
                    cls.clean["restored"][0], cls.clean["failed"])
        if clean_ok != (True, True, True, LOST, []):
            raise AssertionError(f"setup: the clean run did not commit steps 2, 4 and 6: {cls.clean}")
        lost_ok = (cls.lost["committed_2"], cls.lost["committed_4"], cls.lost["committed_6"],
                   cls.lost["latest"][0], cls.lost["manifest"], cls.lost["restored"], cls.lost["failed"])
        if lost_ok != (True, False, True, LOST, True, (LOST, cls.path4), [(LOST, "OSError")]):
            raise AssertionError("setup: the step-4 append was not the only failure, or latest.json did not name "
                                 f"step 4, or the restart did not restore it: {cls.lost}")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_control_every_commit_is_in_the_history(self):
        c = self.clean
        self.assertEqual(c["commits"], [2, LOST, 6])
        self.assertEqual(c["removed_keep3"], [])
        self.assertEqual(c["removed_keep1_pinned"], [f"main/step_{2:08d}-e1"])
        self.assertEqual(c["rollback"], [c["restored"][1]])

    def test_a_step_latest_json_named_stays_in_the_history(self):
        lo = self.lost
        kept = (self.path4 not in lo["removed_keep3"], self.path4 not in lo["removed_keep1_pinned"],
                lo["rollback"] == [self.path4])
        self.assertEqual(
            kept, (True, True, True),
            f"the step-{LOST} commits.jsonl append failed after latest.json moved to {self.path4}; the restart "
            f"restored step {lo['restored'][0]} from it, but commits.jsonl lists steps {lo['commits']}. Retention "
            f"with keep=3 removes {lo['removed_keep3']}, with keep=1 and step {LOST} pinned removes "
            f"{lo['removed_keep1_pinned']}, and --from-step {LOST} finds {len(lo['rollback'])} commits")


def saved(tmp, fail_tries, steps=(2, LOST), after=None):
    """One Checkpointer saves `steps`; the first `fail_tries` appends of step LOST's line raise. Returns what it saw."""
    remote = os.path.join(tmp, "store")
    events = os.path.join(tmp, "events")
    calls = {"n": 0}
    got = {}
    with mock.patch.dict(os.environ, {"V5_EVENTS_DIR": events, "V5_ASYNC_SAVE": "0"}), \
            mock.patch.object(ckpt_mod, "HISTORY_RETRY_S", 0.0):
        ck = Checkpointer("h", os.path.join(tmp, "nvme"), remote, seed=SEED)
        store_cls = type(ck.store)
        real_append = store_cls.append_line

        def append_line(self, key, line):
            if key == "commits.jsonl" and json.loads(line)["step"] == LOST and calls["n"] < fail_tries:
                calls["n"] += 1
                if after == "write":                  # the line reaches the store, then the call raises
                    real_append(self, key, line)
                raise OSError("the store refused the append (test)")
            return real_append(self, key, line)

        model, optim, loader, probe = tiny_state()
        ck.restore(model, optim, loader, probe)
        with mock.patch.object(store_cls, "append_line", append_line):
            for step in steps:
                train_steps(model, optim, loader, 1)
                ck.save(step, model, optim, loader, probe)
                got[step] = ck.wait()
        got["lines"] = [c["step"] for c in ck.commits()]
        got["pending"] = len(ck._history_pending)
    got["events"] = [(e["event"], e.get("step"), e.get("by")) for e in read_all(events)
                     if e["event"].startswith("checkpoint.history") or e["event"] == "checkpoint.failed"]
    got["calls"] = calls["n"]
    return got


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.tmp = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_failed_append_that_works_on_a_later_try_commits_as_usual(self):
        got = saved(self.tmp, fail_tries=ckpt_mod.HISTORY_TRIES - 1)
        self.assertEqual((got[2], got[LOST]), (True, True))
        self.assertEqual(got["lines"], [2, LOST])
        self.assertEqual(got["events"], [])

    def test_a_try_that_wrote_its_line_does_not_add_it_twice(self):
        got = saved(self.tmp, fail_tries=1, after="write")
        self.assertTrue(got[LOST])
        self.assertEqual(got["lines"], [2, LOST])

    def test_the_next_commit_adds_the_lost_line_first(self):
        got = saved(self.tmp, fail_tries=ckpt_mod.HISTORY_TRIES, steps=(2, LOST, 6))
        self.assertEqual((got[2], got[LOST], got[6]), (True, False, True))
        self.assertEqual(got["lines"], [2, LOST, 6])
        self.assertEqual(got["pending"], 0)
        self.assertEqual(got["events"], [("checkpoint.history_missing", LOST, None),
                                         ("checkpoint.failed", LOST, None),
                                         ("checkpoint.history_repaired", LOST, "commit")])

    def test_the_restore_adds_the_line_from_the_manifest(self):
        lo = CommitLineLostTests.lost if hasattr(CommitLineLostTests, "lost") else None
        if lo is None:
            self.skipTest("CommitLineLostTests did not run")
        self.assertEqual(lo["commits"], [2, LOST, 6])

    def test_the_repaired_line_has_the_commits_fields(self):
        got = saved(self.tmp, fail_tries=ckpt_mod.HISTORY_TRIES)
        self.assertEqual(got["lines"], [2])
        with mock.patch.dict(os.environ, {"V5_EVENTS_DIR": os.path.join(self.tmp, "events"), "V5_ASYNC_SAVE": "0"}):
            ck = Checkpointer("h", os.path.join(self.tmp, "nvme2"), os.path.join(self.tmp, "store"), seed=SEED)
            model, optim, loader, probe = tiny_state()
            info = ck.restore(model, optim, loader, probe)
            line = ck.commits()[-1]
        self.assertEqual(info["step"], LOST)
        self.assertEqual({k: line[k] for k in ("step", "branch", "path", "reason", "epoch", "repaired_by_epoch")},
                         {"step": LOST, "branch": "main", "path": info["from_path"], "reason": "interval",
                          "epoch": 1, "repaired_by_epoch": 2})
        self.assertIsInstance(line["time"], float)
        self.assertEqual([c["step"] for c in ck.commits()], [2, LOST])

    def test_repeated_restarts_do_not_add_the_line_twice(self):
        """A restart storm restores the same lost-line step again and again: the first adds its commits.jsonl
        line, every later one finds it and adds nothing. Without the repair's check of the history first, each
        restart would append the restore point once more, skewing retention's keep count and --from-step."""
        saved(self.tmp, fail_tries=ckpt_mod.HISTORY_TRIES)
        events = os.path.join(self.tmp, "events3")
        for i in (2, 3):
            with mock.patch.dict(os.environ, {"V5_EVENTS_DIR": events, "V5_ASYNC_SAVE": "0"}):
                ck = Checkpointer("h", os.path.join(self.tmp, f"nvme{i}"), os.path.join(self.tmp, "store"),
                                  seed=SEED)
                model, optim, loader, probe = tiny_state()
                info = ck.restore(model, optim, loader, probe)
                self.assertEqual(info["step"], LOST)
        self.assertEqual([c["step"] for c in ck.commits()], [2, LOST])
        self.assertEqual(ck._history_pending, [])
        repaired = [e for e in read_all(events) if e["event"] == "checkpoint.history_repaired"]
        self.assertEqual([(e["step"], e["by"]) for e in repaired], [(LOST, "restore")])

    def test_a_repair_that_fails_does_not_stop_the_restore(self):
        saved(self.tmp, fail_tries=ckpt_mod.HISTORY_TRIES)
        events = os.path.join(self.tmp, "events2")
        with mock.patch.dict(os.environ, {"V5_EVENTS_DIR": events, "V5_ASYNC_SAVE": "0"}):
            ck = Checkpointer("h", os.path.join(self.tmp, "nvme2"), os.path.join(self.tmp, "store"), seed=SEED)
            model, optim, loader, probe = tiny_state()
            with mock.patch.object(type(ck.store), "append_line", side_effect=OSError("still down (test)")):
                info = ck.restore(model, optim, loader, probe)
        self.assertEqual(info["step"], LOST)
        failed = [e for e in read_all(events) if e["event"] == "checkpoint.history_repair_failed"]
        self.assertEqual([(e["step"], e["cause"]) for e in failed], [(LOST, "OSError")])


class StoreKeepsRefusingTests(unittest.TestCase):
    """Team 7's review of #1942: the store refuses the appends beyond HISTORY_TRIES, so the owed line is only in
    memory. Before the change, the next save moved latest.json past the owed step (retention could then delete it),
    and a restart whose repair was refused let its first save move latest.json past the step without its line."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.tmp = self._tmp.name
        self.remote = os.path.join(self.tmp, "store")
        self.env = mock.patch.dict(os.environ, {"V5_EVENTS_DIR": os.path.join(self.tmp, "events"),
                                                "V5_ASYNC_SAVE": "0"})
        self.env.start()
        self.fast = mock.patch.object(ckpt_mod, "HISTORY_RETRY_S", 0.0)
        self.fast.start()

    def tearDown(self):
        self.fast.stop()
        self.env.stop()
        self._tmp.cleanup()

    def test_the_next_save_does_not_move_latest_json_past_an_owed_line(self):
        ck = Checkpointer("h", os.path.join(self.tmp, "nvme"), self.remote, seed=SEED)
        store_cls = type(ck.store)
        real_append = store_cls.append_line

        def append_line(self_, key, line):           # from step LOST on, the store refuses every history append
            if key == "commits.jsonl" and json.loads(line)["step"] >= LOST:
                raise OSError("the store refused the append (test)")
            return real_append(self_, key, line)

        model, optim, loader, probe = tiny_state()
        ck.restore(model, optim, loader, probe)
        got = {}
        with mock.patch.object(store_cls, "append_line", append_line):
            for step in (2, LOST, 6):
                train_steps(model, optim, loader, 1)
                ck.save(step, model, optim, loader, probe)
                got[step] = ck.wait()
        latest = ck.store.get_json("latest.json")
        self.assertEqual((got[2], got[LOST], got[6]), (True, False, False))
        self.assertEqual(latest["step"], LOST, "save 6 moved latest.json past the step whose line is owed")
        self.assertEqual([c["step"] for c in ck.commits()], [2])
        self.assertNotIn(latest["path"], removed(self.remote, "h", 1))
        self.assertEqual(len(ck._history_pending), 1)

    def test_a_refused_repair_is_owed_and_the_first_save_writes_it(self):
        saved(self.tmp, fail_tries=ckpt_mod.HISTORY_TRIES)  # steps 2 and 4; the step-4 line is lost
        ck = Checkpointer("h", os.path.join(self.tmp, "nvme2"), self.remote, seed=SEED)
        model, optim, loader, probe = tiny_state()
        with mock.patch.object(type(ck.store), "append_line", side_effect=OSError("still down (test)")):
            info = ck.restore(model, optim, loader, probe)
        self.assertEqual(info["step"], LOST)
        train_steps(model, optim, loader, 1)
        ck.save(6, model, optim, loader, probe)
        self.assertTrue(ck.wait())
        self.assertEqual([c["step"] for c in ck.commits()], [2, LOST, 6])
        self.assertEqual(ck._history_pending, [])


if __name__ == "__main__":
    unittest.main()
