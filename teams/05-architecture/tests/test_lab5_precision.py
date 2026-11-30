"""Design task 8 (bf16 vs fp8 for expert matmuls): CPU tests for the shape table, the simulated fp8 rounding and
the benchmark's CPU smoke path. The fp8 GEMM arms need an fp8 GPU and are not exercised here."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "lab5" / "precision"))
import bench_expert_fp8 as bench  # noqa: E402
import shapes  # noqa: E402


class ShapeTests(unittest.TestCase):
    def test_tokens_per_expert_dry_run_2(self):
        # batch 8 x 2,048 tokens, top-2 of 16 experts, one GPU -> 2,048 tokens per expert
        self.assertEqual(shapes.tokens_per_expert(8 * 2048, 1, 2, 16), 2048)

    def test_tokens_per_expert_designs_on_one_node(self):
        self.assertEqual(shapes.tokens_per_expert(8192, 8, 8, 128), 4096)   # A1
        self.assertEqual(shapes.tokens_per_expert(8192, 8, 6, 256), 1536)   # B3

    def test_expert_flops_is_nine_gemms(self):
        m, d, h = 4, 8, 16
        gemms = shapes.gemm_shapes(m, d, h)
        self.assertEqual(len(gemms), 9)
        self.assertEqual(shapes.expert_flops(m, d, h), sum(2 * g["M"] * g["K"] * g["N"] for g in gemms))

    def test_dense_fast_path_ratio(self):
        dp = shapes.dense_fast_path()
        self.assertEqual(dp["M_dense_path"], 16384)
        self.assertEqual(dp["expert_flop_ratio_dense_over_routed"], 8)

    def test_table_marks_estimates(self):
        self.assertTrue(all(r["kind"] == "estimate" for r in shapes.table()))


class FakeFp8Tests(unittest.TestCase):
    def test_shapes_preserved_with_padding(self):
        x = torch.randn(70, 200)          # neither dim a multiple of 128
        for g in ("tensor", "row", "tile", "block"):
            self.assertEqual(bench.fake_fp8(x, g).shape, x.shape)

    def test_zero_stays_zero(self):
        for g in ("tensor", "row", "tile", "block"):
            self.assertEqual(float(bench.fake_fp8(torch.zeros(4, 256), g).abs().max()), 0.0)

    def test_values_representable_in_fp8_are_exact(self):
        x = torch.tensor([[1.0, -2.0, 448.0, 0.5]])
        self.assertTrue(torch.equal(bench.fake_fp8(x, "tensor"), x))

    def test_finer_scales_do_not_lose_to_per_tensor_on_outliers(self):
        rows = {r["recipe"]: r["rel_error_Y"] for r in bench.quant_error_rows(256, 512, 256, seed=0)}
        self.assertLessEqual(rows["blockwise_1x128_128x128"], rows["tensorwise"])
        self.assertLessEqual(rows["rowwise"], rows["tensorwise"])
        self.assertTrue(all(0 < v < 0.2 for v in rows.values()))

    def test_unknown_granularity(self):
        with self.assertRaises(ValueError):
            bench.fake_fp8(torch.ones(2, 2), "column")


class BenchSmokeTests(unittest.TestCase):
    def test_fp8_unsupported_on_cpu(self):
        ok, why = bench.fp8_supported(torch.device("cpu"))
        self.assertFalse(ok)
        self.assertIn("CUDA", why)

    def test_smoke_cpu_writes_outputs_and_skips_fp8(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(bench.main(["--smoke-cpu", "--out", tmp]), 0)
            for f in ("rows.csv", "rows.jsonl", "quant_error.csv", "env.json", "summary.md"):
                self.assertTrue((Path(tmp) / f).exists(), f)
            rows = [json.loads(l) for l in (Path(tmp) / "rows.jsonl").read_text().splitlines()]
            bf16 = [r for r in rows if r["arm"] == "bf16"]
            self.assertTrue(bf16 and all(r["status"] == "ok" and r["nonfinite"] == 0 for r in bf16))
            self.assertTrue(all(r["status"] == "skipped" for r in rows if r["arm"] != "bf16"))

    def test_crossover_needs_every_larger_m_to_win(self):
        rows = [{"design": "x", "arm": "fp8", "status": "ok", "M": m, "speedup": s}
                for m, s in ((128, 0.8), (256, 1.1), (512, 0.95), (1024, 1.2), (2048, 1.3))]
        (c,) = bench.crossover(rows)
        self.assertEqual(c["crossover_M"], 1024)

    def test_preflight_on_cpu(self):
        report = {r["arm"]: r for r in bench.preflight(torch.device("cpu"), ["bf16", "fp8_tensorwise", "grouped_fp8"],
                                                       compile_=False)}
        self.assertEqual(report["bf16"]["status"], "runs")
        self.assertEqual(report["bf16"]["detail"], "0/0/0;0/0/0;0/0/0")
        self.assertEqual(report["fp8_tensorwise"]["status"], "unavailable")
        self.assertEqual(report["grouped_fp8"]["status"], "unavailable")

    def test_failed_arm_is_not_rebuilt_at_later_m(self):
        calls = []
        real_unavail, real_make = bench.arm_unavailable, bench.make_single

        def make(arm, base):
            calls.append(arm)
            if arm == "fp8_rowwise":
                raise RuntimeError("no kernel for this GPU")
            return real_make("bf16", base)

        bench.arm_unavailable, bench.make_single = (lambda arm, device: ""), make
        try:
            rows = bench.sweep(["dryrun2"], [16, 32], ["bf16", "fp8_rowwise"], torch.device("cpu"), warmup=1, reps=1,
                               rounds=1, compile_=False, flush=False, seed=0, kernel_time=False)
        finally:
            bench.arm_unavailable, bench.make_single = real_unavail, real_make
        self.assertEqual(calls.count("fp8_rowwise"), 1)
        reasons = [r["reason"] for r in rows if r["arm"] == "fp8_rowwise"]
        self.assertTrue(reasons[0].startswith("RuntimeError") and reasons[1].startswith("failed at a smaller M"))

    def test_per_linear_compile_wraps_each_linear(self):
        mod = bench._prepare(bench.Expert(16, 32), compile_=True, per_linear=True)   # torch.compile is lazy: no build
        self.assertIsInstance(mod, bench.Expert)
        for name in ("gate", "up", "down"):
            self.assertTrue(hasattr(getattr(mod, name), "_orig_mod"), name)
        self.assertEqual(mod.gate.weight.shape, (32, 16))

    def test_bf16_weights_variant(self):
        rows = bench.sweep(["dryrun2"], [16], ["bf16"], torch.device("cpu"), warmup=1, reps=1, rounds=1,
                           compile_=False, flush=False, seed=0, kernel_time=False, bf16_weights=True)
        (r,) = rows
        self.assertEqual((r["status"], r["variant"]), ("ok", "whole_expert_bf16_weights"))
        self.assertLess(r["rel_err_Y"], 5e-2)

    def test_crossover_excludes_nonfinite_rows(self):
        rows = [{"design": "x", "arm": "fp8", "status": "invalid_nonfinite", "M": 128, "speedup": 0.2},
                {"design": "x", "arm": "fp8", "status": "ok", "M": 256, "speedup": 1.2}]
        (c,) = bench.crossover(rows)
        self.assertEqual(c["crossover_M"], 256)
        self.assertIn("non-finite at M=128", c["note"])

    def test_merge_remarks_nonfinite_and_refuses_mixed_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, compiled in (("a", True), ("b", True), ("c", False)):
                d = Path(tmp) / name
                d.mkdir()
                row = {"design": "x", "family": "single", "M": 64, "d": 8, "h": 8, "arm": "fp8_tensorwise",
                       "status": "ok", "nonfinite": 5 if name == "a" else 0, "speedup": 1.5, "median_ms": 1.0,
                       "p10_ms": 1.0, "p90_ms": 1.0, "tflops": 1.0, "peak_mib": 1.0, "rel_err_Y": 0.1,
                       "rel_err_dW_gate": 0.1, "grad_uncovered": ""}
                (d / "rows.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
                (d / "env.json").write_text(json.dumps({"gpu": "G", "torch": "t", "torchao": "a",
                                                        "settings": {"compile": compiled}}), encoding="utf-8")
            rows, _, _ = bench.load_rows([Path(tmp) / "a"])
            self.assertEqual(rows[0]["status"], "invalid_nonfinite")
            out = Path(tmp) / "merged"
            self.assertEqual(bench.main(["--merge", str(Path(tmp) / "a"), str(Path(tmp) / "b"), "--out", str(out)]), 0)
            self.assertIn("invalid_nonfinite", (out / "summary.md").read_text(encoding="utf-8"))
            with self.assertRaises(SystemExit):
                bench.main(["--merge", str(Path(tmp) / "a"), str(Path(tmp) / "c"), "--out", str(out)])

    def test_crossover_margin_ignores_noise_level_wins(self):
        rows = [{"design": "x", "arm": "fp8", "status": "ok", "M": m, "speedup": 1.01} for m in (128, 256)]
        self.assertIsNone(bench.crossover(rows, margin=0.02)[0]["crossover_M"])
        self.assertEqual(bench.crossover(rows, margin=0.0)[0]["crossover_M"], 128)

    def test_time_steps_interleaves_every_arm(self):
        calls = []
        steps = {a: (lambda a=a: calls.append(a)) for a in ("p", "q", "r")}
        t = bench.time_steps(steps, torch.device("cpu"), warmup=1, reps=4, rounds=3, flush=True, seed=0)
        self.assertEqual({k: len(v) for k, v in t.items()}, {"p": 12, "q": 12, "r": 12})
        self.assertEqual(len(calls), 3 * (1 + 12))

    def test_cpu_has_no_kernel_time_or_peak(self):
        self.assertIsNone(bench.kernel_ms(lambda: None, torch.device("cpu")))
        self.assertTrue(bench.peak_mib(lambda: None, torch.device("cpu")) != bench.peak_mib(lambda: None, torch.device("cpu")))


def _loop_grouped_mm(a, b, offs):
    """CPU stand-in for torch._grouped_mm: rows [offs[i-1], offs[i]) of a times b[i]."""
    out, start = [], 0
    for i, end in enumerate(offs.tolist()):
        out.append(a[start:end].float() @ b[i].float())
        start = end
    return torch.cat(out).to(torch.bfloat16)


class GroupedPathTests(unittest.TestCase):
    """The grouped family needs Hopper. These run its plumbing on CPU with a loop in place of the grouped kernel."""

    def setUp(self):
        self._unavail, self._mmfn = bench.arm_unavailable, bench.grouped_mm_fn
        bench.arm_unavailable = lambda arm, device: ""
        bench.grouped_mm_fn = lambda arm: _loop_grouped_mm

    def tearDown(self):
        bench.arm_unavailable, bench.grouped_mm_fn = self._unavail, self._mmfn

    def test_grouped_layout_matches_fp32_reference(self):
        cases, skipped, grp = bench.build_grouped_cases("dryrun2", ["grouped_bf16"], 32, torch.device("cpu"),
                                                        compile_=False, seed=0)
        self.assertEqual((skipped, grp), ([], 2))       # 16 experts / 8 GPUs
        c = cases["grouped_bf16"]
        self.assertLess(c["rel_err_Y"], 2e-2)            # bf16 against fp32: the layout and offsets are right
        self.assertLess(c["rel_err_dW_gate"], 2e-2)
        self.assertEqual((c["nonfinite"], c["grad_uncovered"]), (0, ""))

    def test_sweep_rows_for_both_families(self):
        rows = bench.sweep(["dryrun2"], [32], ["bf16", "grouped_bf16", "grouped_fp8"], torch.device("cpu"),
                           warmup=1, reps=2, rounds=1, compile_=False, flush=False, seed=0, kernel_time=False)
        ok = {r["arm"]: r for r in rows if r["status"] == "ok"}
        self.assertEqual(set(ok), {"bf16", "grouped_bf16", "grouped_fp8"})
        self.assertEqual(ok["grouped_fp8"]["baseline"], "grouped_bf16")
        self.assertEqual(ok["grouped_bf16"]["experts_in_step"], 2)
        self.assertAlmostEqual(ok["bf16"]["speedup"], 1.0)


if __name__ == "__main__":
    unittest.main()
