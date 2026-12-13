"""A commit whose commits.jsonl line is lost stays the restore point, but drops out of the run's history.

A save commits in two writes (ckpt/ckpt.py, Checkpointer._upload_and_commit): it moves latest.json to the new step
(:817), then appends the step to commits.jsonl (:825). If the append does not happen, latest.json names a step that
commits.jsonl never lists. Two ways there:
- the store refuses the append (an S3 error, or "append lost 20 times in a row", ckpt/store.py:322-332). The
  exception is caught (:833), the save is reported as checkpoint.failed, and training goes on;
- the process is killed between the two writes (by Slurm, the node or the OOM killer).

The restart restores that step, because restore tries latest.json first (ckpt/candidates.py). The rest reads only
commits.jsonl:
- retention counts keep, pins and protect_every over the commits.jsonl lines (run_retention, :1135-1145). Once
  latest.json moves on, the folder is deleted even when it is one of the keep newest and is pinned. Open PR #1851
  keeps it while it is younger than orphan_age_s, then deletes it as an orphan;
- a rollback to that step (--from-step) finds no commit: for a from_step, pick_candidates reads only
  commits.jsonl (ckpt/candidates.py:38-39).

The test runs the real Checkpointer on the folder store, as test_ckpt.py's T24 and T40 do (V5_TEST_REMOTE=s3://...
runs it on S3). Steps 2 and 4 are saved, and the step-4 append raises OSError. A new Checkpointer then restores
(step 4) and commits step 6. Retention runs as a dry run with orphan_age_s=0 (the state an hour later), with keep=3
and no pin, then with keep=1 and step 4 pinned. The control does the same with no failure. The runs and the setup
checks (step 4 is what latest.json named and what the restart restored) are in setUpClass, so a broken setup is
reported as an error, not as the expected failure.

Expected to fail on main 0863fad3: both retention runs remove the step-4 folder that the restart restored from, and
--from-step 4 finds no commit. Remove @unittest.expectedFailure with the fix; until then a pass is an unexpected
success.

  cd teams/07-infrastructure/support/tests && python -m pytest test_ckpt_commit_line_lost.py -q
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

    @unittest.expectedFailure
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


if __name__ == "__main__":
    unittest.main()
