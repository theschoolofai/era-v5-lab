"""A final save on a store that does not answer holds the main run's node with no limit, and no event says why.

At the end of training the trainer disarms its step watchdog (train_week2.py:1537-1538), marks its heartbeat final
(:1551), saves, and calls Checkpointer.wait() (:1558-1561). wait() joins the upload thread with no timeout
(ckpt/ckpt.py:852). The only bound in the upload is rank 0's wait for the other ranks' sums files
(upload_timeout_s, :798-799, UploadTimeout); a rank's own put_file and the join have none. Then:
- the main run's job sets no --time, and the gpu partition and the mainrun QOS set no limit
  (slurm/mainrun.sbatch:16-17);
- the wrapper waits for srun with no timeout (queue/job_queue.py:415);
- supervisor.py leaves a hang in the final wait to the job's time limit (:37-38).
Interval saves are covered: the watchdog is armed (:1447-1448) when save_committed("interval") runs (:1535).

So when the store (/shared/ckpt on the main run) stops answering during the final upload, the job keeps the
exclusive 8-GPU node until a person acts.

The test runs the real Checkpointer on the folder store with upload_timeout_s=LIMIT_S, as test_ckpt.py does
(V5_TEST_REMOTE=s3://... runs it on S3). Step 2 commits. For step 4, put_file blocks until the test releases it, as
a store that does not answer. wait() runs in a helper thread, and the test looks at it after LIMIT_S + GRACE_S.
Then the test releases the upload, so every thread ends. The control saves both steps with no block. The runs and
the setup checks (step 2 committed; the step-4 upload reached put_file) are in setUpClass, so a broken setup is
reported as an error, not as the expected failure.

Expected to fail on main 0863fad3: wait() has not returned after GRACE_S, and no checkpoint.failed names step 4.
The bound here is upload_timeout_s, the limit rank 0 already gives every other rank; a fix may choose another
bound, and then GRACE_S changes. Remove @unittest.expectedFailure with the fix; until then a pass is an unexpected
success.

  cd teams/07-infrastructure/support/tests && python -m pytest test_ckpt_final_upload_stuck.py -q
"""

import os
from pathlib import Path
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
STUCK = 4        # the step whose upload does not answer
LIMIT_S = 0.5    # upload_timeout_s
GRACE_S = 5.0    # time past LIMIT_S before the test calls wait() stuck


def tiny_state():
    model = TinyLM(SEED)
    return model, torch.optim.AdamW(model.parameters(), lr=1e-3), SyntheticLoader(SEED, 8, 0, 1), make_probe_fn(SEED)


def train_steps(model, optim, loader, n):
    for _ in range(n):
        ntp, mtp = lm_loss(model, loader.next())
        optim.zero_grad(set_to_none=True)
        (ntp + 0.0 * mtp).backward()
        optim.step()


def failed(events):
    return [e["cause"] for e in read_all(events) if e["event"] == "checkpoint.failed" and e["step"] == STUCK]


def run(tmp, stuck):
    """Save step 2, then step 4 with its upload blocked (or not); how wait() stands after LIMIT_S + GRACE_S."""
    base = os.environ.get("V5_TEST_REMOTE")
    remote = f"{base.rstrip('/')}/{os.path.basename(os.path.dirname(tmp))}" if base else os.path.join(tmp, "store")
    events = os.path.join(tmp, "events")
    entered, release = threading.Event(), threading.Event()
    got, result = {}, {}
    with mock.patch.dict(os.environ, {"V5_EVENTS_DIR": events, "V5_ASYNC_SAVE": "0"}):
        cp = Checkpointer("stuck" if stuck else "clean", os.path.join(tmp, "nvme"), remote, seed=SEED,
                          upload_timeout_s=LIMIT_S)
        store_cls = type(cp.store)
        real_put = store_cls.put_file

        def put_file(self, src, key):
            if stuck and f"step_{STUCK:08d}" in key:
                entered.set()
                release.wait()  # a store that does not answer, until the test lets it go
            return real_put(self, src, key)

        model, optim, loader, probe = tiny_state()
        if cp.restore(model, optim, loader, probe) is not None:
            raise RuntimeError("setup: the run is not fresh")
        with mock.patch.object(store_cls, "put_file", put_file):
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
            got["returned"] = not waiter.is_alive()
            got["result"] = result.get("ok")
            got["entered"] = entered.is_set()
            got["failed"] = failed(events)
            release.set()
            waiter.join(60)
            upload = getattr(cp, "_thread", None)
            if upload is not None:
                upload.join(60)  # let the released upload end before the folder is removed
            if waiter.is_alive() or (upload is not None and upload.is_alive()):
                raise RuntimeError("cleanup: the upload did not end after the release")
    return got


class FinalUploadStuckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = TemporaryDirectory()
        cls.clean = run(os.path.join(cls._tmp.name, "clean"), stuck=False)
        cls.stuck = run(os.path.join(cls._tmp.name, "stuck"), stuck=True)
        if not cls.clean["committed_2"]:
            raise AssertionError(f"setup: the clean run did not commit step 2: {cls.clean}")
        if (cls.stuck["committed_2"], cls.stuck["entered"]) != (True, True):
            raise AssertionError(f"setup: step 2 did not commit, or the step-{STUCK} upload never reached put_file: "
                                 f"{cls.stuck}")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_control_an_answering_store_commits_in_time(self):
        c = self.clean
        self.assertEqual((c["returned"], c["result"], c["failed"]), (True, True, []), str(c))

    @unittest.expectedFailure
    def test_a_stuck_final_upload_ends_and_is_reported(self):
        s = self.stuck
        self.assertEqual(
            (s["returned"], s["result"], bool(s["failed"])), (True, False, True),
            f"the step-{STUCK} upload has not answered for {s['waited_s']} s (upload_timeout_s={LIMIT_S}); wait() "
            f"returned: {s['returned']}, checkpoint.failed for step {STUCK}: {s['failed']}. At the end of training "
            f"this is the trainer's last call, with no watchdog, heartbeat or job time limit, so the job keeps its "
            f"node and no event says why")


if __name__ == "__main__":
    unittest.main()
