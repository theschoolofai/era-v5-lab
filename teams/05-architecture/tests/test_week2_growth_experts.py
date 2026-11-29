"""Expert-family growth mechanics; not router-recovery or quality evidence."""

import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
from week2.growth_experts import build_expert_growth, load_expert_growth
from week2.growth_reference import state_sha256
from week2.model import LanguageModel
from test_week2_growth_depth import models as depth_models


def models():
    source, _ = depth_models()
    spec = copy.deepcopy(source.spec)
    spec["moe"]["num_experts"] = 16
    with patch("week2.kas_v2.initialize_prior", return_value={"test_only": True}):
        target = LanguageModel(spec, source.embedding.rows.numpy(), source.embedding.lengths.numpy())
    return source, target


class ExpertGrowthTests(unittest.TestCase):
    def test_zero_perturbation_clones_exactly_and_scales_balance_bias(self):
        source, target = models()
        state, receipt = build_expert_growth(source, target, seed=123, perturbation_rms=0)
        load_expert_growth(source, target, state, receipt, seed=123, perturbation_rms=0)
        self.assertEqual(receipt["parent_map"], list(range(8)) * 2)
        for index, block in enumerate(target.blocks):
            for child, expert in enumerate(block.moe.experts):
                parent = source.blocks[index].moe.experts[child % 8]
                for role in ("gate", "up", "down"):
                    self.assertTrue(torch.equal(getattr(expert, role).weight, getattr(parent, role).weight))
            self.assertTrue(torch.equal(block.moe.router.weight, source.blocks[index].moe.router.weight.repeat(2, 1)))
            self.assertTrue(torch.equal(block.moe.router_bias, source.blocks[index].moe.router_bias.repeat(2) / 2))
        self.assertTrue(torch.equal(source.head.W_out, target.head.W_out))

    def test_reproducible_seeded_clones_and_rng_preservation(self):
        source, target = models()
        before_source, before_target = state_sha256(source.state_dict()), state_sha256(target.state_dict())
        rng = torch.get_rng_state().clone()
        state, receipt = build_expert_growth(source, target, seed=123)
        repeated, note = build_expert_growth(source, target, seed=123)
        self.assertEqual(state_sha256(state), state_sha256(repeated))
        self.assertEqual(receipt, note)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(before_source, state_sha256(source.state_dict()))
        self.assertEqual(before_target, state_sha256(target.state_dict()))
        self.assertFalse(torch.equal(state["blocks.0.moe.experts.0.up.weight"], state["blocks.0.moe.experts.8.up.weight"]))

    def test_copy_only_diagnostic_exposes_clone_family_crowding(self):
        source, target = models()
        state, receipt = build_expert_growth(source, target, seed=123, perturbation_rms=0)
        load_expert_growth(source, target, state, receipt, seed=123, perturbation_rms=0)
        x = torch.randn(30, 16)
        scores = (x @ target.blocks[0].moe.router.weight.t()).softmax(-1)
        chosen = scores.topk(2, dim=-1).indices
        self.assertTrue(bool(((chosen[:, 0] % 8) == (chosen[:, 1] % 8)).all()))
        source.eval()
        target.eval()
        valid = torch.ones(1, 30, dtype=torch.bool)
        original = source.blocks[0].moe(x[None], valid)
        grown = target.blocks[0].moe(x[None], valid)
        self.assertGreater(float((grown - original).abs().max()), 1e-5)

    def test_changed_seed_only_affects_experts_and_router(self):
        source, target = models()
        first, _ = build_expert_growth(source, target, seed=123)
        second, _ = build_expert_growth(source, target, seed=124)
        changed = [key for key in first if not torch.equal(first[key], second[key])]
        self.assertTrue(changed)
        self.assertTrue(all(".experts." in key or key.endswith("router.weight") for key in changed))

    def test_incompatible_counts_and_other_changes_rejected(self):
        for field, value in (("num_experts", 12), ("num_experts", 8), ("top_k", 1), ("ffn_hidden", 8), ("num_shared", 1)):
            source, target = models()
            target.spec["moe"][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                build_expert_growth(source, target, seed=123)

    def test_wrong_clone_or_receipt_rejected_before_loading(self):
        source, target = models()
        state, receipt = build_expert_growth(source, target, seed=123)
        altered = dict(state)
        a, b = "blocks.0.moe.experts.8.up.weight", "blocks.0.moe.experts.9.up.weight"
        altered[a], altered[b] = altered[b], altered[a]
        bad_receipt = copy.deepcopy(receipt)
        bad_receipt["parent_map"][8] = 1
        before = state_sha256(target.state_dict())
        for candidate, note in ((altered, receipt), (state, bad_receipt)):
            with self.assertRaises(ValueError):
                load_expert_growth(source, target, candidate, note, seed=123)
            self.assertEqual(before, state_sha256(target.state_dict()))

    def test_pending_router_update_rejected(self):
        source, target = models()
        target.blocks[0].moe._balance_load = torch.ones(16)
        with self.assertRaisesRegex(ValueError, "update boundary"):
            build_expert_growth(source, target, seed=123)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
