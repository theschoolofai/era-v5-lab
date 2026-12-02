import unittest
from trace_summary import summarize


def span(name, cat, ts, dur, tid=1, **tags):
    return dict(name=name, cat=cat, ts=ts, dur=dur, pid=1, tid=tid, args=tags, ph="X")


class ForwardShare(unittest.TestCase):
    def test_async_overlapping_kernels_and_distinct_loss(self):
        events = [span("task7.step", "user_annotation", 0, 100),
                  span("task7.kas_head_forward", "user_annotation", 2, 10),
                  span("launch", "cuda_runtime", 4, 1, correlation=9),
                  span("task7.token_nll_forward", "user_annotation", 15, 5),
                  span("aten::loss", "cpu_op", 16, 2, **{"External id": 33}),
                  span("a", "kernel", 25, 20, 2, correlation=9),
                  span("b", "kernel", 35, 20, 3, correlation=9),
                  span("c", "kernel", 65, 5, 2, **{"External id": 33}),
                  span("backward", "kernel", 80, 15, 2, correlation=111)]
        report = summarize({"traceEvents": events}, "cuda")
        self.assertEqual(report["kas_head_forward"]["pct_of_traced_step_wall"], 30)
        self.assertEqual(report["token_nll_forward"]["pct_of_traced_step_wall"], 5)
        self.assertIsNone(summarize({"traceEvents": events[:3]}, "cuda")
                          ["kas_head_forward"]["gpu_kernel_active_ms"])
