"""week2.evaluation.evaluate calls on_batch once after each scored batch (#2051).

The trainer passes a keep-alive that re-arms its step watchdog, so the watchdog times one held-out batch instead of the
whole evaluation, which at the final dictionary's vocabulary can take longer than --watchdog-s. Without on_batch the
evaluation is as before. The batches are stand-ins; only the loop is tested.

  cd teams/05-architecture/tests && python -m pytest test_week2_eval_on_batch.py -q
"""

from types import SimpleNamespace
import contextlib
import unittest
from unittest.mock import patch

import test_week2_model  # noqa: F401  (puts the harness on sys.path, as the other trainer tests do)
from week2 import evaluation


class Model:
    training = True

    def eval(self):
        self.training = False

    def train(self, mode=True):
        self.training = mode


def batches(*a, **k):
    for i in range(3):
        yield i, 1.0 + i, 4, 2    # window, nats, bytes, tokens


class OnBatchTests(unittest.TestCase):
    def run_eval(self, **kw):
        data = SimpleNamespace(window_slices=[None, None, None], raw_bytes=12, encoded_bytes=12)
        with patch.object(evaluation, "_scored_batches", batches):
            return evaluation.evaluate(Model(), data, 1, "cpu", contextlib.nullcontext, max_batch_tokens=64, **kw)

    def test_on_batch_is_called_once_per_batch(self):
        calls = []
        result = self.run_eval(on_batch=lambda: calls.append(1))
        self.assertEqual(len(calls), 3)
        self.assertEqual(result["val/scored_tokens"], 6)

    def test_without_on_batch_the_result_is_the_same(self):
        self.assertEqual(self.run_eval(), self.run_eval(on_batch=lambda: None))


if __name__ == "__main__":
    unittest.main()
