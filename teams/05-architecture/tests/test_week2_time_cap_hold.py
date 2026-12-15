"""A run cut by run.max_time_min with a checkpoint store is held (exit 78, cause time_cap), not recorded as done (#2052).

train_week2.py stops when the wall time of all attempts reaches run.max_time_min, saves, and writes summary.json with
status INCOMPLETE_NOT_A_RESULT. It exited 0, which Team 7's job wrapper (queue/job_queue.py) records as "done". With a
checkpoint store it now commits the last step and exits 78 with an exit note whose cause, time_cap, Team 7's
common/reasons.py lists. Without a store (studies, smoke runs) it still exits normally.

The trainer's clock is moved forward after step 2, so the cap is reached at step 3 without waiting.

  cd teams/05-architecture/tests && python -m pytest test_week2_time_cap_hold.py -q
"""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

import numpy as np

from test_week2_model import TEAM, fixture
import train_week2


class JumpingClock:
    """time for train_week2 only: perf_counter jumps a day ahead once `jump` is set."""

    def __init__(self):
        self.jump = 0.0

    def perf_counter(self):
        return time.perf_counter() + self.jump

    def __getattr__(self, name):
        return getattr(time, name)


def capped_run(with_store):
    team7 = TEAM.parent / "07-infrastructure"
    clock = JumpingClock()
    next_batch = train_week2.BatchStream.next
    calls = []

    def read_batch(stream, device):
        calls.append(1)
        if len(calls) == 2:          # step 2 trains; the check before step 3 finds the cap reached
            clock.jump = 86_400.0
        return next_batch(stream, device)

    with TemporaryDirectory() as temp:
        root = Path(temp)
        cfg, byte_rows, _ = fixture()
        cfg["model"]["ke_max_pos"] = byte_rows.shape[1]
        cfg["run"]["max_time_min"] = 60
        artifacts = SimpleNamespace(
            bytes=byte_rows, lengths=np.ones(len(byte_rows), dtype=np.int16),
            pos_dim=byte_rows.shape[1], bos_id=0, pad_id=1,
            encode=lambda text: [ord(char) - ord("a") + 2 for char in text],
            identity=lambda: {}, normalize_input=False,
        )
        train, val = root / "train.jsonl", root / "val.jsonl"
        train.write_text('{"text":"aaaa"}\n', encoding="utf8")
        val.write_text('{"text":"bbbb"}\n', encoding="utf8")
        args = [
            "trainer", "--config", "fixture.yaml", "--tokenizer", "fixture.json",
            "--byte-table", "fixture.npz", "--train-data", str(train),
            "--heldout-data", str(val), "--eval-batch-tokens", "64", "--out", str(root / "out"),
            "--smoke", "--smoke-steps", "5", "--smoke-batch-size", "1",
        ]
        args += (["--checkpoint-store", str(root / "store"), "--run-id", "time-cap"] if with_store else ["--no-checkpoint"])
        with (
            patch.object(sys, "argv", args),
            patch.object(sys, "path", [str(team7), *sys.path]),
            patch.object(train_week2, "load_runtime", return_value=cfg),
            patch.object(train_week2, "Artifacts", return_value=artifacts),
            patch.object(train_week2, "time", clock),
            patch.object(train_week2.BatchStream, "next", read_batch),
            patch.dict(os.environ, {"V5_RUNS_DIR": str(root / "notes")}),
        ):
            from common.reasons import lookup
            try:
                train_week2.main()
            except SystemExit as stop:
                code = stop.code
            else:
                code = None
        summary = json.loads((root / "out" / "summary.json").read_text())
        notes = [json.loads(p.read_text()) for p in (root / "notes").rglob("exit-*.json")]
    return SimpleNamespace(code=code, summary=summary, notes=notes, lookup=lookup)


class TimeCapHoldTests(unittest.TestCase):
    def test_with_a_checkpoint_store_the_cut_run_is_held_with_a_known_cause(self):
        r = capped_run(with_store=True)
        self.assertEqual((r.summary["timed_out"], r.summary["steps"]), (True, 2))
        self.assertEqual(r.code, 78)
        note, = r.notes
        self.assertEqual((note["code"], note["cause"], note["step"]), (78, "time_cap", 2))
        self.assertEqual(r.lookup("time_cap")["title"], "time cap reached: held")
        self.assertTrue(r.summary.get("team7_checkpoint_path"))     # the last step was committed before the hold

    def test_without_a_store_the_run_still_ends_normally(self):
        r = capped_run(with_store=False)
        self.assertEqual((r.summary["timed_out"], r.summary["steps"]), (True, 2))
        self.assertIsNone(r.code)
        self.assertEqual(r.notes, [])


if __name__ == "__main__":
    unittest.main()
