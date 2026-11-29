"""Seeded sparse conversion mechanics, not training or recovery evidence."""

import copy
from pathlib import Path
import random
import sys
import unittest

import numpy as np
import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
from week2.growth_reference import state_sha256
from week2.growth_sparse import build_sparse_upcycle, load_sparse_upcycle
from test_week2_growth_reference import models


class SparseUpcycleTests(unittest.TestCase):
    def setUp(self):
        self.source, self.target = models()
        self.target.spec["moe"]["top_k"] = 2
        for block in self.target.blocks:
            block.moe.topk = 2
        self.settings = dict(seed=101234, perturbation_rms=0.001, router_std=0.01)

    def build(self, **overrides):
        return build_sparse_upcycle(self.source, self.target, **{**self.settings, **overrides})

    def test_repeatable_independent_of_global_rng_and_target_initialization(self):
        first, receipt = self.build()
        torch.manual_seed(789)
        with torch.no_grad():
            for parameter in self.target.parameters():
                parameter.normal_()
        second, repeated = self.build()
        self.assertEqual(state_sha256(first), state_sha256(second))
        self.assertEqual(receipt, repeated)
        load_sparse_upcycle(self.source, self.target, first, receipt, **self.settings)

    def test_seed_changes_only_experts_and_new_router(self):
        first, _ = self.build()
        second, _ = self.build(seed=101235)
        changed = [key for key in first if not torch.equal(first[key], second[key])]
        self.assertTrue(changed)
        self.assertTrue(any(".experts." in key for key in changed))
        self.assertTrue(any(key.endswith("router.weight") for key in changed))
        self.assertTrue(all(".experts." in key or key.endswith("router.weight") for key in changed))

    def test_no_perturbation_inherits_every_expert_exactly(self):
        state, receipt = self.build(perturbation_rms=0.0)
        src = self.source.state_dict()
        for entry in receipt["entries"]:
            key = entry["target_key"]
            if entry["action"] == "partition_and_perturb":
                expected = src[entry["source_key"]].narrow(entry["axis"], entry["start"], 4) * entry["scale"]
                self.assertTrue(torch.equal(state[key], expected), key)
                self.assertEqual(entry["perturbation"]["realized_delta_rms"], 0)
            elif entry["action"] == "copy":
                self.assertTrue(torch.equal(state[key], src[entry["source_key"]]), key)
        self.assertEqual(len(receipt["entries"]), len(self.target.state_dict()))

    def test_realized_perturbation_matches_requested_rms(self):
        state, receipt = self.build()
        src = self.source.state_dict()
        for entry in receipt["entries"]:
            if entry["action"] != "partition_and_perturb":
                continue
            inherited = src[entry["source_key"]].narrow(entry["axis"], entry["start"], 4)
            actual = state[entry["target_key"]] / entry["scale"]
            delta_rms = float((actual - inherited).double().square().mean().sqrt())
            requested = entry["perturbation"]["requested_delta_rms"]
            self.assertAlmostEqual(delta_rms / requested, 1.0, delta=1e-4)

    def test_zero_inherited_partition_does_not_get_random_weights(self):
        with torch.no_grad():
            self.source.blocks[0].moe.experts[0].gate.weight[:4].zero_()
        state, _ = self.build()
        self.assertEqual(int(torch.count_nonzero(state["blocks.0.moe.experts.0.gate.weight"])), 0)

    def test_source_target_and_global_rng_preserved_by_builder(self):
        source_hash = state_sha256(self.source.state_dict())
        target_hash = state_sha256(self.target.state_dict())
        rng, python_rng, numpy_rng = torch.get_rng_state().clone(), random.getstate(), np.random.get_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        self.build()
        self.assertEqual(source_hash, state_sha256(self.source.state_dict()))
        self.assertEqual(target_hash, state_sha256(self.target.state_dict()))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(python_rng, random.getstate())
        actual_numpy = np.random.get_state()
        self.assertEqual(numpy_rng[0], actual_numpy[0])
        self.assertTrue(np.array_equal(numpy_rng[1], actual_numpy[1]))
        self.assertEqual(numpy_rng[2:], actual_numpy[2:])
        for a, b in zip(cuda_rng, torch.cuda.get_rng_state_all() if cuda_rng else []):
            self.assertTrue(torch.equal(a, b))

    def test_independent_manual_topk_equation_and_gradients(self):
        state, receipt = self.build()
        load_sparse_upcycle(self.source, self.target, state, receipt, **self.settings)
        moe = self.target.blocks[0].moe
        x = torch.randn(2, 5, 16, requires_grad=True)
        other = x.detach().clone().requires_grad_()
        valid = torch.ones(2, 5, dtype=torch.bool)
        valid[0, -2:] = False
        scores = (other @ moe.router.weight.t()).softmax(-1)
        gates, chosen = scores.topk(2, dim=-1)
        gates = gates / gates.sum(-1, keepdim=True)
        weights = torch.zeros_like(scores).scatter(-1, chosen, gates)
        expected = sum(expert(other) * weights[..., i, None] for i, expert in enumerate(moe.experts))
        expected = expected * valid[..., None]
        actual = moe(x, valid)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
        upstream = torch.randn_like(x)
        actual_grad = torch.autograd.grad((actual * upstream).sum(), x)[0]
        expected_grad = torch.autograd.grad((expected * upstream).sum(), other)[0]
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-5, rtol=1e-4)

    def test_corrupted_state_or_receipt_rejected_before_target_changes(self):
        state, receipt = self.build()
        altered = dict(state)
        key = "blocks.0.moe.experts.0.gate.weight"
        altered[key] = state[key] + 0.01
        missing = dict(state)
        del missing["blocks.0.moe.router_bias"]
        tampered = copy.deepcopy(receipt)
        tampered["policy"]["seed"] += 1
        original = state_sha256(self.target.state_dict())
        for candidate, note in ((altered, receipt), (missing, receipt), (state, tampered)):
            with self.assertRaises(ValueError):
                load_sparse_upcycle(self.source, self.target, candidate, note, **self.settings)
            self.assertEqual(original, state_sha256(self.target.state_dict()))

    def test_wrong_seed_rejected(self):
        state, receipt = self.build()
        with self.assertRaisesRegex(ValueError, "mapped-value"):
            load_sparse_upcycle(self.source, self.target, state, receipt, **{**self.settings, "seed": 12})

    def test_invalid_policies_rejected(self):
        for invalid in (dict(seed=True), dict(seed=-1), dict(seed=2**63), dict(seed=1.5),
                        dict(perturbation_rms=-1), dict(perturbation_rms=float("nan")),
                        dict(router_std=0), dict(router_std=float("inf"))):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.build(**invalid)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
