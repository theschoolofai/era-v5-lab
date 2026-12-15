"""metrics.jsonl is flushed every flush_every_steps steps and also once 60 s have passed since the last flush (#2063).

Team 8's no_new_step (alarms/r1_rules.py) clocks a metrics row when it reads it and pages after STALL_S = 600 s without
one. With a step-count rule alone (runtime.yaml: flush_every_steps 10), a run whose steps take 60 s or more pages while
healthy, and the rows written before a real hang stay in the buffer. The writer now also flushes on time, with the
trainer's STEP_EVENT_S (the cadence of its train.step events). The rows and their keys are unchanged.

  cd teams/05-architecture/tests && python -m pytest test_week2_metrics_flush_time.py -q
"""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import test_week2_model  # noqa: F401  (puts the harness on sys.path, as the other trainer tests do)
import train_week2


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class MetricsFlushTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.clock = Clock()
        self.writer = train_week2.JsonWriter(self.out, cadence=10, clock=self.clock)

    def tearDown(self):
        self.writer.close()
        self.tmp.cleanup()

    def on_disk(self):
        """The steps another process (Team 8's watcher) can read now."""
        return [json.loads(line)["step"] for line in (self.out / "metrics.jsonl").read_text(encoding="utf8").splitlines()]

    def test_the_time_rule_is_the_train_step_event_cadence(self):
        self.assertEqual(self.writer.flush_s, train_week2.STEP_EVENT_S)
        self.assertEqual(train_week2.STEP_EVENT_S, 60.0)

    def test_slow_steps_reach_the_file_one_by_one(self):
        for step in range(1, 6):          # 61 s per step, well under any flush_every_steps boundary
            self.clock.t += 61
            self.writer.write({"step": step, "loss": 1.0})
            self.assertEqual(self.on_disk(), list(range(1, step + 1)))

    def test_fast_steps_still_wait_for_the_step_rule_or_the_minute(self):
        for step in range(1, 5):          # 5 s per step: the rows stay in the buffer
            self.clock.t += 5
            self.writer.write({"step": step})
        self.assertEqual(self.on_disk(), [])
        self.clock.t += 41                # 61 s since the writer started: the next row flushes them all
        self.writer.write({"step": 5})
        self.assertEqual(self.on_disk(), [1, 2, 3, 4, 5])
        for step in range(6, 10):
            self.clock.t += 5
            self.writer.write({"step": step})
        self.assertEqual(self.on_disk(), [1, 2, 3, 4, 5])
        self.clock.t += 5
        self.writer.write({"step": 10})   # the step rule, as before
        self.assertEqual(self.on_disk(), list(range(1, 11)))

    def test_a_flush_by_the_step_rule_restarts_the_minute(self):
        self.clock.t += 59
        self.writer.write({"step": 10})   # step rule at 59 s
        self.clock.t += 30
        self.writer.write({"step": 11})   # 89 s since start, but 30 s since the last flush: not yet
        self.assertEqual(self.on_disk(), [10])
        self.clock.t += 30
        self.writer.write({"step": 12})
        self.assertEqual(self.on_disk(), [10, 11, 12])


if __name__ == "__main__":
    unittest.main()
