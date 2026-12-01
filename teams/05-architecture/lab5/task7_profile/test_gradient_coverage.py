import unittest
import torch
from torch import nn
from gradient_coverage import compare_lists, inspect_gradients


class CoverageTests(unittest.TestCase):
    def test_unexplained_even_when_both_arms_match(self):
        model = nn.Linear(2, 1)
        model.bias.grad = torch.zeros_like(model.bias)
        report = inspect_gradients(model, [])
        self.assertEqual(report["none"], ["weight"])
        self.assertEqual(report["all_zero"], ["bias"])
        self.assertFalse(compare_lists(report, report)["passed"])

    def test_nonfinite_and_new_missing_tensor_fail(self):
        model = nn.Linear(2, 1)
        for p in model.parameters():
            p.grad = torch.ones_like(p)
        base = inspect_gradients(model, [])
        self.assertTrue(compare_lists(base, base)["passed"])
        model.weight.grad = None
        model.bias.grad.fill_(float("nan"))
        changed = inspect_gradients(model, [])
        result = compare_lists(base, changed)
        self.assertFalse(result["passed"])
        self.assertEqual(result["differences"]["none"]["added"], ["weight"])
        self.assertEqual(changed["nonfinite"], ["bias"])


if __name__ == "__main__":
    unittest.main()
