"""An interval save behind a slow upload is put off, not waited for inside the step watchdog (#2049).

Checkpointer.save() waits for the previous upload (backpressure). Its commit re-reads every object at verify_mode
full, so at the main run's size a commit can take longer than the checkpoint interval, and the wait ran while the
step watchdog was armed: the run exited 75 as a "hang" and, after three, was held as a hang loop. The trainer now
asks Checkpointer.upload_in_flight() first and, while that upload runs, keeps the deadline and saves at the first step
after it ends. checkpoint.backpressure is still emitted, once, with deferred=True, so Team 7's CK-10 counts it. A save
that hangs on its own still trips the watchdog (test_week2_step_watchdog.py, "save").

The trainer runs in a child process (the watchdog ends it with os._exit). Step 1's upload sleeps 4 s against a 1.5 s
limit; step 2's interval save lands behind it; step 3 is the last step, whose final save waits with the watchdog off.

  cd teams/05-architecture/tests && python -m pytest test_week2_interval_save_backpressure.py -q
"""

from contextlib import ExitStack
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from test_week2_model import TEAM, fixture
import train_week2


def slow_upload_run(root):
    """Child process: three smoke steps with a Team 7 store, an interval save after every step, a 4 s upload."""
    from ckpt.ckpt import Checkpointer

    root = Path(root)
    cfg, byte_rows, _ = fixture()
    cfg["model"]["ke_max_pos"] = byte_rows.shape[1]
    artifacts = SimpleNamespace(
        bytes=byte_rows, lengths=np.ones(len(byte_rows), dtype=np.int16), pos_dim=byte_rows.shape[1],
        bos_id=0, pad_id=1, encode=lambda text: [ord(char) - ord("a") + 2 for char in text],
        identity=lambda: {}, normalize_input=False,
    )
    (root / "train.jsonl").write_text('{"text":"aaaa"}\n', encoding="utf8")
    (root / "val.jsonl").write_text('{"text":"bbbb"}\n', encoding="utf8")
    args = [
        "train_week2.py", "--config", "fixture.yaml", "--tokenizer", "fixture.json", "--byte-table", "fixture.npz",
        "--train-data", str(root / "train.jsonl"), "--heldout-data", str(root / "val.jsonl"),
        "--eval-batch-tokens", "64", "--out", str(root / "out"),
        "--smoke", "--smoke-steps", "3", "--smoke-batch-size", "1",
        "--checkpoint-store", str(root / "store"), "--run-id", "backpressure", "--checkpoint-interval-s", "0.001",
    ]
    upload = Checkpointer._upload_and_commit

    def slow_upload(checkpointer, *a, **k):
        time.sleep(4)
        return upload(checkpointer, *a, **k)

    ticks = itertools.count()   # every step reaches the interval check; the watchdog keeps its real clock
    with ExitStack() as stack:
        stack.enter_context(patch.object(train_week2, "load_runtime", return_value=cfg))
        stack.enter_context(patch.object(train_week2, "Artifacts", return_value=artifacts))
        stack.enter_context(patch.object(train_week2, "checkpoint_clock", side_effect=lambda: next(ticks)))
        stack.enter_context(patch.object(Checkpointer, "_upload_and_commit", slow_upload))
        stack.enter_context(patch.object(sys, "argv", args))
        train_week2.main()


class IntervalSaveBackpressureTests(unittest.TestCase):
    def test_an_interval_save_behind_a_slow_upload_is_put_off_not_a_hang(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            paths = [str(TEAM / "tests"), str(TEAM.parent / "07-infrastructure")]
            env = {**os.environ, "PYTHONPATH": os.pathsep.join(paths), "OMP_NUM_THREADS": "1", "WATCHDOG_S": "1.5",
                   "RUN_ID": "backpressure", "V5_EVENTS_DIR": str(root / "events"), "V5_RUNS_DIR": str(root / "notes")}
            script = "import sys; from test_week2_interval_save_backpressure import slow_upload_run; slow_upload_run(sys.argv[1])"
            result = subprocess.run([sys.executable, "-B", "-c", script, str(root)], env=env,
                                    capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)          # main: 75, the stack in ckpt.py save()
            self.assertNotIn("G5 step watchdog", result.stderr)
            events = [json.loads(line) for path in (root / "events").glob("*.jsonl")
                      for line in path.read_text().splitlines() if line.strip()]
            deferred = [e["step"] for e in events if e["event"] == "checkpoint.backpressure" and e.get("deferred")]
            self.assertEqual(deferred, [2])                                 # noted once, at the step it was put off
            commits = sorted(e["step"] for e in events if e["event"] == "checkpoint.committed")
            self.assertEqual(commits[-1], 3)                                # the final save commits the last step
            self.assertEqual(json.loads((root / "out" / "summary.json").read_text())["steps"], 3)


if __name__ == "__main__":
    unittest.main()
