"""Copy-reference mechanics only; not trained-source or architecture evidence."""

import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
from week2.model import LanguageModel, MoE
from week2.growth_reference import build_copy_reference, load_copy_reference, state_sha256


def specification():
    return dict(n_embd=16, n_layer=2, n_head=4, n_kv_head=2,
                norm_eps=1e-5, rope_theta=10000.0, block_size=8,
                head_mode="kas_v2", vocab_size=31, mtp=False,
                moe=dict(num_experts=1, top_k=1, num_shared=0,
                         ffn_hidden=32, bias=False, bias_gamma=0.0))


def models():
    torch.manual_seed(1234)
    src = specification()
    dst = copy.deepcopy(src)
    dst["moe"].update(num_experts=8, top_k=8, ffn_hidden=4)
    rows = np.random.default_rng(7).integers(0, 256, (31, 4), dtype=np.uint8)
    lengths = np.full(31, 4, dtype=np.int16)
    # Small synthetic vocabulary has no released unigram counts. The full-size
    # integration runner uses the actual table and unpatched KAS initializer.
    with patch("week2.kas_v2.initialize_prior", return_value={"test_only": True}):
        return LanguageModel(src, rows, lengths), LanguageModel(dst, rows, lengths)


class FunctionalDenseTests(unittest.TestCase):
    def test_one_expert_outputs_and_gradients_equal_plain_swiglu(self):
        torch.manual_seed(4)
        moe = MoE(specification())
        plain = copy.deepcopy(moe.experts[0])
        x = torch.randn(2, 5, 16, requires_grad=True)
        other = x.detach().clone().requires_grad_()
        valid = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
        actual = moe(x, valid)
        expected = plain(other) * valid[..., None]
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
        weights = torch.randn_like(actual)
        (actual * weights).sum().backward()
        (expected * weights).sum().backward()
        torch.testing.assert_close(x.grad, other.grad, atol=1e-5, rtol=1e-4)
        for name, parameter in plain.named_parameters():
            torch.testing.assert_close(dict(moe.experts[0].named_parameters())[name].grad,
                                       parameter.grad, atol=1e-5, rtol=1e-4)
        self.assertIsNotNone(moe.router.weight.grad)
        self.assertEqual(int(torch.count_nonzero(moe.router.weight.grad)), 0)


class CopyReferenceTests(unittest.TestCase):
    def setUp(self):
        self.source, self.target = models()
        self.state, self.receipt = build_copy_reference(self.source, self.target)

    def test_whole_model_valid_logits_and_all_roles(self):
        before = state_sha256(self.source.state_dict())
        load_copy_reference(self.source, self.target, self.state, self.receipt)
        self.source.eval()
        self.target.eval()
        ids = torch.randint(0, 31, (2, 8))
        valid = torch.ones_like(ids, dtype=torch.bool)
        valid[0, -3:] = False
        with torch.no_grad():
            expected, actual = self.source(ids, valid), self.target(ids, valid)
        torch.testing.assert_close(actual[valid], expected[valid], atol=1e-4, rtol=1e-4)
        self.assertEqual(before, state_sha256(self.source.state_dict()))
        self.assertEqual(len(self.receipt["entries"]), len(self.target.state_dict()))
        self.assertTrue(torch.equal(self.target.head.W_out, self.source.head.W_out))
        self.assertTrue(torch.equal(self.target.codec.G, self.source.codec.G))

    def test_partitioned_ffn_input_and_inherited_parameter_gradients(self):
        load_copy_reference(self.source, self.target, self.state, self.receipt)
        src, dst = self.source.blocks[0].moe, self.target.blocks[0].moe
        x = torch.randn(2, 5, 16, requires_grad=True)
        other = x.detach().clone().requires_grad_()
        valid = torch.ones(2, 5, dtype=torch.bool)
        valid[0, -2:] = False
        weights = torch.randn_like(x)
        (src(x, valid) * weights).sum().backward()
        (dst(other, valid) * weights).sum().backward()
        torch.testing.assert_close(other.grad, x.grad, atol=1e-5, rtol=1e-4)
        for role in ("gate", "up", "down"):
            original = getattr(src.experts[0], role).weight.grad
            gradients = [getattr(expert, role).weight.grad for expert in dst.experts]
            axis = 1 if role == "down" else 0
            reconstructed = torch.cat(gradients, dim=axis) * (8 if role == "down" else 1)
            torch.testing.assert_close(reconstructed, original, atol=1e-5, rtol=1e-4)

    def test_builder_does_not_mutate_or_alias_models(self):
        before_source = state_sha256(self.source.state_dict())
        before_target = state_sha256(self.target.state_dict())
        rng = torch.get_rng_state().clone()
        state, _ = build_copy_reference(self.source, self.target)
        state["head.W_out"].zero_()
        self.assertEqual(before_source, state_sha256(self.source.state_dict()))
        self.assertEqual(before_target, state_sha256(self.target.state_dict()))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def assert_rejected(self, state, receipt=None):
        before = state_sha256(self.target.state_dict())
        with self.assertRaises(ValueError):
            load_copy_reference(self.source, self.target, state,
                                self.receipt if receipt is None else receipt)
        self.assertEqual(before, state_sha256(self.target.state_dict()))

    def test_missing_router_bias_cannot_use_compatibility_fallback(self):
        state = dict(self.state)
        del state["blocks.0.moe.router_bias"]
        self.assert_rejected(state)

    def test_extra_key_rejected(self):
        self.assert_rejected({**self.state, "unknown.weight": torch.ones(1)})

    def test_wrong_shape_dtype_or_nonfinite_rejected(self):
        for value in (self.state["head.W_out"][:1], self.state["head.W_out"].double(),
                      torch.full_like(self.state["head.W_out"], float("nan"))):
            with self.subTest(shape=tuple(value.shape), dtype=value.dtype):
                self.assert_rejected({**self.state, "head.W_out": value})

    def test_same_shape_wrong_role_rejected(self):
        state = dict(self.state)
        a, b = "blocks.0.moe.experts.0.gate.weight", "blocks.0.moe.experts.0.up.weight"
        state[a], state[b] = state[b], state[a]
        self.assert_rejected(state)

    def test_expert_permutation_rejected_even_when_sum_is_equivalent(self):
        state = dict(self.state)
        for role in ("gate", "up", "down"):
            a = f"blocks.0.moe.experts.0.{role}.weight"
            b = f"blocks.0.moe.experts.1.{role}.weight"
            state[a], state[b] = state[b], state[a]
        self.assert_rejected(state)

    def test_receipt_tampering_rejected(self):
        receipt = copy.deepcopy(self.receipt)
        next(entry for entry in receipt["entries"] if entry["action"] == "partition")["start"] = 1
        self.assert_rejected(self.state, receipt)

    def test_sparse_or_shared_target_not_claimed_equivalent(self):
        self.target.spec["moe"]["top_k"] = 2
        self.target.blocks[0].moe.topk = 2
        with self.assertRaisesRegex(ValueError, "all target experts"):
            build_copy_reference(self.source, self.target)

    def test_changed_attention_or_head_contract_rejected(self):
        self.target.spec["rope_theta"] = 50000.0
        with self.assertRaisesRegex(ValueError, "Non-growth"):
            build_copy_reference(self.source, self.target)

    def test_output_rescaling_overflow_rejected(self):
        with torch.no_grad():
            self.source.blocks[0].moe.experts[0].down.weight.fill_(torch.finfo(torch.float32).max / 2)
        with self.assertRaisesRegex(ValueError, "Mapping produced a nonfinite"):
            build_copy_reference(self.source, self.target)

    def test_nonzero_dense_balancing_bias_rejected(self):
        self.source.blocks[0].moe.router_bias.fill_(0.1)
        with self.assertRaisesRegex(ValueError, "zero balancing bias"):
            build_copy_reference(self.source, self.target)

    def test_different_same_shape_byte_table_rejected(self):
        self.target.embedding.rows[0, 0] ^= 1
        with self.assertRaisesRegex(ValueError, "static buffer mismatch"):
            build_copy_reference(self.source, self.target)

    def test_nonpersistent_head_buffer_mismatch_rejected(self):
        self.target.head.indices[0] += 1
        with self.assertRaisesRegex(ValueError, "static buffer mismatch"):
            build_copy_reference(self.source, self.target)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
