"""An upload whose store call never returns is not "in flight" (#2076, Team 7's review).

Checkpointer.upload_in_flight() lets the trainer put an interval save off while the previous upload runs (#2049), so a
slow but healthy commit is not waited for inside the step watchdog. Only save() and wait() give a stuck upload up
(#1935: _join_upload, a fence, checkpoint.failed cause UploadTimeout). So if upload_in_flight() said True for a store
that stopped answering, the trainer would skip save() for the rest of the run, UploadTimeout would never be reported, and
nothing new would be checkpointed until the final wait(). An upload with a store call past upload_timeout_s is
therefore not in flight: the trainer's next save() gives it up and saves.

Built like test_open_save_alert.py's stuck-upload case (the real Checkpointer, a put_file that does not answer).

  cd teams/07-infrastructure/support/tests && python -m pytest test_upload_in_flight_stuck.py -q
"""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import time
from unittest import mock

import pytest

HERE = Path(__file__).resolve().parent
TEAM7 = HERE.parents[1]
sys.path[:0] = [str(TEAM7), str(HERE.parent / "simulation")]
from common.events import read_all  # noqa: E402


def run(hang_s, timeout_s, wait_s):
    """Save step 2, whose upload blocks in put_file for up to `hang_s`; `wait_s` later ask upload_in_flight(4) as the
    trainer does, and save step 4 if it is not in flight. Returns (in flight?, save(4) result or None, events)."""
    torch = pytest.importorskip("torch")
    from ckpt.ckpt import Checkpointer
    from trainer.tiny import SyntheticLoader, TinyLM, lm_loss, make_probe_fn

    def train(model, optim, loader, n):
        for _ in range(n):
            ntp, mtp = lm_loss(model, loader.next())
            optim.zero_grad(set_to_none=True)
            (ntp + 0.0 * mtp).backward()
            optim.step()

    with TemporaryDirectory() as tmp:
        events = os.path.join(tmp, "events")
        entered, release = threading.Event(), threading.Event()
        with mock.patch.dict(os.environ, {"V5_EVENTS_DIR": events, "V5_ASYNC_SAVE": "0", "RUN_ID": "stuck"}):
            cp = Checkpointer("stuck", os.path.join(tmp, "nvme"), os.path.join(tmp, "store"), seed=1234,
                              upload_timeout_s=timeout_s)
            store_cls = type(cp.store)
            real_put = store_cls.put_file

            def put_file(self, src, key):
                if "step_00000002" in key:
                    entered.set()
                    release.wait(hang_s)                 # hang_s past the timeout: a store that does not answer
                    if cp._abandon.is_set():             # given up: it must not write into the folder being removed
                        raise OSError("the store stopped answering")
                return real_put(self, src, key)

            model = TinyLM(1234)
            optim, loader, probe = torch.optim.AdamW(model.parameters(), lr=1e-3), SyntheticLoader(1234, 8, 0, 1), \
                make_probe_fn(1234)
            assert cp.restore(model, optim, loader, probe) is None
            with mock.patch.object(store_cls, "put_file", put_file):
                train(model, optim, loader, 2)
                cp.save(2, model, optim, loader, probe)
                assert entered.wait(60), "the step-2 upload never reached put_file"
                time.sleep(wait_s)
                in_flight = cp.upload_in_flight(4)
                train(model, optim, loader, 2)
                saved = cp.save(4, model, optim, loader, probe) if not in_flight else None
                release.set()
                cp.wait()
            got = read_all(events)
    return in_flight, saved, got


# The given-up upload's thread ends with its OSError after the test has its answer (Team 7's review of #2076).
@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_store_that_stopped_answering_is_not_in_flight_and_the_next_save_gives_it_up():
    in_flight, saved, events = run(hang_s=60, timeout_s=1.0, wait_s=2.5)   # the open put_file is past the timeout
    assert in_flight is False, "a stuck upload would put off every later interval save"
    assert saved is False                                         # save(4) gave the stuck upload up (#1935) ...
    failed = [e for e in events if e["event"] == "checkpoint.failed"]
    assert any(e.get("cause") == "UploadTimeout" and e["step"] == 2 for e in failed)   # ... and reported it
    assert not any(e["event"] == "checkpoint.backpressure" and e.get("deferred") for e in events)


def test_control_a_slow_upload_within_the_timeout_is_still_in_flight():
    in_flight, _, events = run(hang_s=60, timeout_s=30.0, wait_s=1.5)   # slow, but well within the timeout
    assert in_flight is True
    assert [e["step"] for e in events if e["event"] == "checkpoint.backpressure" and e.get("deferred")] == [4]
