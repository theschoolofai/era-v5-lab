"""Layer-map and head-role mechanics; no trained loss/recovery claims."""

import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
from week2.growth_depth import build_depth_growth, load_depth_growth
from week2.growth_reference import state_sha256
from week2.model import LanguageModel
from test_week2_growth_reference import specification


MAPS = {"terminal_stack": [0, 1, 1], "interposed": [0, 0, 1], "interior_end": [0, 1, 0]}


def models(layer_map=None, source_pattern=None, target_pattern=None, mtp=False):
    layer_map = MAPS["terminal_stack"] if layer_map is None else layer_map
    torch.manual_seed(1234)
    src = specification()
    src["moe"].update(num_experts=8, top_k=2, ffn_hidden=4)
    src["mtp"] = mtp
    source_pattern = ["G", "G"] if source_pattern is None else source_pattern
    src["attn_pattern"] = source_pattern
    if "L" in source_pattern:
        src.update(attn_window=4, attn_sink=True)
    dst = copy.deepcopy(src)
    dst["n_layer"] = len(layer_map)
    dst["attn_pattern"] = ([source_pattern[index] for index in layer_map]
                           if target_pattern is None else target_pattern)
    rows = np.random.default_rng(7).integers(0, 256, (31, 4), dtype=np.uint8)
    lengths = np.full(31, 4, dtype=np.int16)
    with patch("week2.kas_v2.initialize_prior", return_value={"test_only": True}):
        source, target = LanguageModel(src, rows, lengths), LanguageModel(dst, rows, lengths)
    with torch.no_grad():
        # Nonzero, distinct buffers ensure router state follows the source layer.
        for i, block in enumerate(source.blocks):
            block.moe.router_bias.fill_(0.01 * (i + 1))
        source.norm.weight.fill_(1.25)
    return source, target


class DepthGrowthTests(unittest.TestCase):
    def test_all_three_maps_match_independent_composition_and_input_gradients(self):
        for name, mapping in MAPS.items():
            with self.subTest(mapping=name):
                source, target = models(mapping)
                state, receipt = build_depth_growth(source, target, layer_map=mapping)
                load_depth_growth(source, target, state, receipt, layer_map=mapping)
                source.eval()
                target.eval()
                x = torch.randn(2, 5, 16, requires_grad=True)
                other = x.detach().clone().requires_grad_()
                valid = torch.ones(2, 5, dtype=torch.bool)
                valid[0, -2:] = False
                expected = x
                for index in mapping:
                    expected = source.blocks[index](expected, valid)
                expected = source.head(source.norm(expected))
                actual = target.head(target.hidden_from_embeddings(other, valid))
                torch.testing.assert_close(actual[valid], expected[valid], atol=1e-4, rtol=1e-4)
                weights = torch.randn_like(actual)
                original_grad = torch.autograd.grad((expected * weights).sum(), x)[0]
                grown_grad = torch.autograd.grad((actual * weights).sum(), other)[0]
                torch.testing.assert_close(grown_grad, original_grad, atol=1e-4, rtol=1e-4)

    def test_buffer_head_auxiliary_head_and_optimizer_intents_follow_roles(self):
        source, target = models(MAPS["interposed"], mtp=True)
        state, receipt = build_depth_growth(source, target, layer_map=MAPS["interposed"])
        load_depth_growth(source, target, state, receipt, layer_map=MAPS["interposed"])
        self.assertEqual([layer["is_new_copy"] for layer in receipt["layers"]], [False, True, False])
        self.assertEqual(receipt["layers"][1]["optimizer_intent"], "reset_new_layer_state")
        for index, parent in enumerate(MAPS["interposed"]):
            self.assertTrue(torch.equal(target.blocks[index].moe.router_bias, source.blocks[parent].moe.router_bias))
        for name in ("head.W_out", "head.unigram", "norm.weight", "mtp_head.weight"):
            self.assertTrue(torch.equal(target.state_dict()[name], source.state_dict()[name]))
        self.assertTrue(all(parameter.requires_grad for parameter in target.parameters()))

    def test_head_validation_required_even_for_terminal_maps(self):
        for name, mapping in MAPS.items():
            source, target = models(mapping)
            _, receipt = build_depth_growth(source, target, layer_map=mapping)
            head = receipt["head_transfer"]
            self.assertEqual(head["ends_on_source_terminal"], name != "interior_end")
            self.assertTrue(head["heldout_interface_validation_required"])
            self.assertEqual(head["recovery_status"], "not_tested")

    def test_builder_preserves_source_target_and_rng(self):
        source, target = models()
        source_hash, target_hash = state_sha256(source.state_dict()), state_sha256(target.state_dict())
        rng = torch.get_rng_state().clone()
        state, _ = build_depth_growth(source, target, layer_map=MAPS["terminal_stack"])
        state["head.W_out"].zero_()
        self.assertEqual(state_sha256(source.state_dict()), source_hash)
        self.assertEqual(state_sha256(target.state_dict()), target_hash)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_invalid_maps_rejected(self):
        source, target = models()
        for mapping in ([0, 1], [0, 1, 2], [0, -1, 1], [0, True, 1], [0, 0, 0], "011"):
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                build_depth_growth(source, target, layer_map=mapping)

    def test_hybrid_attention_matching_and_mismatch(self):
        mapping = MAPS["terminal_stack"]
        source, target = models(mapping, source_pattern=["G", "L"])
        state, receipt = build_depth_growth(source, target, layer_map=mapping)
        load_depth_growth(source, target, state, receipt, layer_map=mapping)
        self.assertEqual([row["attention_role"] for row in receipt["layers"]], ["G", "L", "L"])
        source, target = models(mapping, source_pattern=["G", "L"], target_pattern=["G", "L", "G"])
        with self.assertRaisesRegex(ValueError, "role mismatch"):
            build_depth_growth(source, target, layer_map=mapping)

    def test_runtime_attention_window_mismatch_rejected(self):
        source, target = models(source_pattern=["G", "L"])
        target.blocks[2].attn.window = 2
        with self.assertRaisesRegex(ValueError, "Runtime layer"):
            build_depth_growth(source, target, layer_map=MAPS["terminal_stack"])

    def test_changed_expert_configuration_rejected(self):
        source, target = models()
        target.spec["moe"]["top_k"] = 1
        with self.assertRaisesRegex(ValueError, "cannot change"):
            build_depth_growth(source, target, layer_map=MAPS["terminal_stack"])

    def test_pending_router_counter_rejected(self):
        source, target = models()
        source.blocks[0].moe._balance_load = torch.ones(8)
        with self.assertRaisesRegex(ValueError, "update boundary"):
            build_depth_growth(source, target, layer_map=MAPS["terminal_stack"])

    def test_unknown_block_role_rejected(self):
        source, target = models()
        target.blocks[2].register_parameter("surprise", torch.nn.Parameter(torch.zeros(1)))
        with self.assertRaisesRegex(ValueError, "Unsupported block tensor role"):
            build_depth_growth(source, target, layer_map=MAPS["terminal_stack"])

    def test_wrong_map_and_corruption_rejected_before_loading(self):
        source, target = models()
        mapping = MAPS["terminal_stack"]
        state, receipt = build_depth_growth(source, target, layer_map=mapping)
        wrong = dict(state)
        wrong["head.W_out"] = wrong["head.W_out"] + 0.01
        missing = dict(state)
        del missing["blocks.2.moe.router_bias"]
        edited = copy.deepcopy(receipt)
        edited["head_transfer"]["heldout_interface_validation_required"] = False
        before = state_sha256(target.state_dict())
        cases = ((state, receipt, MAPS["interior_end"]), (wrong, receipt, mapping),
                 (missing, receipt, mapping), (state, edited, mapping))
        for candidate, note, indices in cases:
            with self.assertRaises(ValueError):
                load_depth_growth(source, target, candidate, note, layer_map=indices)
            self.assertEqual(before, state_sha256(target.state_dict()))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
