"""A commit whose commits.jsonl line is lost gets the line back, and latest.json never moves past a step the history lacks.

#1933 (test_ckpt_commit_line_lost.py) covers the restart: the restart restores the step latest.json names, and the
fix adds its line from the folder's MANIFEST. These cover the other ways through the same fault:

1. No restart: the attempt that lost the line trains on and saves again. The next commit writes the owed line
   before it moves latest.json, so the history lists every step latest.json ever named, in order.
2. The store still refuses at the next save: that save fails before its commit point, so latest.json stays on the
   step whose line is owed (retention keeps it: latest.json protects it). Once the store takes appends again, the
   next save writes both lines.
3. The restart's repair is refused: the restore still stands (the step was checked), the line stays owed, and the
   first save of the new attempt writes it before moving latest.json.

Same set-up as test_ckpt_commit_line_lost.py and test_ckpt.py's T24/T40: the real Checkpointer, synchronous saves, the
folder store (V5_TEST_REMOTE=s3://... runs it on S3). On main 0863fad3, tests 1 to 3 fail: the history lacks step 4.

  cd teams/07-infrastructure/support/tests && python -m pytest test_ckpt_history_repair.py -q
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
from ckpt.ckpt import Checkpointer, run_retention, run_url  # noqa: E402
from common.events import read_all  # noqa: E402
from trainer.tiny import SyntheticLoader, TinyLM, lm_loss, make_probe_fn  # noqa: E402

SEED = 1234
LOST = 4


def tiny_state():
    model = TinyLM(SEED)
    return model, torch.optim.AdamW(model.parameters(), lr=1e-3), SyntheticLoader(SEED, 8, 0, 1), make_probe_fn(SEED)


def train(model, optim, loader, n=2):
    for _ in range(n):
        ntp, mtp = lm_loss(model, loader.next())
        optim.zero_grad(set_to_none=True)
        (ntp + 0.0 * mtp).backward()
        optim.step()


class Refusing:
    """Patch the store's append_line: refuse the commits.jsonl appends while `on` is true (and for step LOST once)."""

    def __init__(self, store_cls):
        self.store_cls, self.real, self.on, self.lost_once = store_cls, store_cls.append_line, False, True

    def __enter__(self):
        refusing = self

        def append_line(store, key, line):
            if key == "commits.jsonl":
                step = json.loads(line)["step"]
                if refusing.on or (refusing.lost_once and step == LOST):
                    refusing.lost_once = refusing.lost_once and step != LOST
                    raise OSError("the store refused the append (test)")
            return refusing.real(store, key, line)

        self.patch = mock.patch.object(self.store_cls, "append_line", append_line)
        self.patch.start()
        return self

    def __exit__(self, *exc):
        self.patch.stop()


class HistoryRepairTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        tmp = self._tmp.name
        base = os.environ.get("V5_TEST_REMOTE")
        self.remote = f"{base.rstrip('/')}/{os.path.basename(tmp)}" if base else os.path.join(tmp, "store")
        self.events = os.path.join(tmp, "events")
        self.env = mock.patch.dict(os.environ, {"V5_EVENTS_DIR": self.events, "V5_ASYNC_SAVE": "0"})
        self.env.start()
        self.n = 0

    def tearDown(self):
        self.env.stop()
        self._tmp.cleanup()

    def attempt(self):
        self.n += 1
        ck = Checkpointer("run", os.path.join(self._tmp.name, f"nvme{self.n}"), self.remote, seed=SEED)
        model, optim, loader, probe = tiny_state()
        info = ck.restore(model, optim, loader, probe)
        return ck, (model, optim, loader, probe), info

    def save(self, ck, state, step):
        model, optim, loader, probe = state
        train(model, optim, loader)
        ck.save(step, model, optim, loader, probe)
        return ck.wait()

    def latest_step(self, ck):
        return ck.store.get_json("latest.json")["step"]

    def history(self, ck):
        return [c["step"] for c in ck.commits()]

    def events_named(self, name):
        return [e for e in read_all(self.events) if e["event"] == name]

    def test_no_restart_the_next_commit_writes_the_owed_line_first(self):
        ck, state, _ = self.attempt()
        with Refusing(type(ck.store)):
            self.assertTrue(self.save(ck, state, 2))
            self.assertFalse(self.save(ck, state, LOST))      # latest.json moved, the line was lost
        self.assertEqual((self.latest_step(ck), self.history(ck)), (LOST, [2]))
        self.assertTrue(self.save(ck, state, 6))
        self.assertEqual(self.history(ck), [2, LOST, 6])
        path4 = ck.commits()[1]["path"]
        self.assertEqual([c["path"] for c in ck.candidates(from_step=LOST)], [path4])
        out = run_retention(run_url(self.remote, "run"), keep=2, dry_run=True, orphan_age_s=0)
        self.assertNotIn(path4, out["deleted"] + out["orphans"])
        self.assertEqual([e["step"] for e in self.events_named("checkpoint.history_repaired")], [LOST])

    def test_store_still_refusing_latest_json_stays_on_the_unlisted_step(self):
        ck, state, _ = self.attempt()
        with Refusing(type(ck.store)) as refusing:
            self.assertTrue(self.save(ck, state, 2))
            self.assertFalse(self.save(ck, state, LOST))
            refusing.on = True
            self.assertFalse(self.save(ck, state, 6))         # the owed line is refused: no commit point
            self.assertEqual((self.latest_step(ck), self.history(ck)), (LOST, [2]))
            path4 = ck.store.get_json("latest.json")["path"]
            out = run_retention(run_url(self.remote, "run"), keep=1, dry_run=True, orphan_age_s=0)
            self.assertNotIn(path4, out["deleted"] + out["orphans"])   # latest.json protects it meanwhile
            refusing.on = False
        self.assertTrue(self.save(ck, state, 8))
        self.assertEqual((self.latest_step(ck), self.history(ck)), (8, [2, LOST, 8]))

    def test_refused_repair_at_restart_is_written_by_the_first_save(self):
        first, state, _ = self.attempt()
        with Refusing(type(first.store)) as refusing:
            self.assertTrue(self.save(first, state, 2))
            self.assertFalse(self.save(first, state, LOST))
            refusing.on = True
            second, state, info = self.attempt()               # the restart's repair is refused too
            self.assertEqual(info["step"], LOST)
            self.assertEqual(self.history(second), [2])
            refusing.on = False
        self.assertTrue(self.save(second, state, 6))
        self.assertEqual(self.history(second), [2, LOST, 6])    # the outcome first: on main this is [2, 6]
        self.assertEqual(second.commits()[1]["epoch"], 1)       # the epoch of the attempt that committed it
        self.assertEqual([e["step"] for e in self.events_named("checkpoint.history_repair_failed")], [LOST])

    def test_control_a_restart_with_a_complete_history_adds_nothing(self):
        ck, state, _ = self.attempt()
        for step in (2, LOST):
            self.assertTrue(self.save(ck, state, step))
        lines = ck.store.get_text("commits.jsonl")
        second, state, info = self.attempt()
        self.assertEqual(info["step"], LOST)
        self.assertEqual(second.store.get_text("commits.jsonl"), lines)
        self.assertEqual(self.events_named("checkpoint.history_repaired"), [])


if __name__ == "__main__":
    unittest.main()
