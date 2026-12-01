"""Design task 4 arms (Team 4, Lab 5): n-gram memory, depth mix, shared MTP block, KAS dropout key.
Every arm is off unless configured; with the key absent the model equals today's baseline."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
sys.path.insert(0, str(TEAM / "tests"))
from test_week2_model import fixture  # noqa: E402
from week2.arch_arms import DepthMix, ngram_buckets  # noqa: E402
from week2.config import validate  # noqa: E402
from week2.model import LanguageModel, SharedMTPBlock  # noqa: E402
from week2.optim import uses_muon  # noqa: E402


def dense_model(seed=1234, **model_updates):
    """Team 5's tiny dense-head fixture (vocab 31, width 16, 2 layers) with extra model keys."""
    cfg, rows, lengths = fixture(mtp=bool(model_updates.get("mtp", False)))
    cfg["model"].update(model_updates)
    torch.manual_seed(seed)
    return cfg, rows, lengths, LanguageModel(cfg["model"], rows, lengths)


def kas_model(tmp, seed=1234, **model_updates):
    """The same fixture with the KAS v2 input and head (rows padded to 32 positions), as test_week2_kas_v2 does."""
    cfg, rows, lengths = fixture(mtp=bool(model_updates.get("mtp", False)))
    rows = np.pad(rows, ((0, 0), (0, 28)))
    count = len(rows)
    path = Path(tmp) / "counts.json"
    spec = {"tokenizer_sha256": "a" * 64, "vocab_size": count,
            "total": [1] * count, "special_ids": [0, 1], "eos_id": 0,
            "summary": {"tokens": count, "ids_seen": count, "ids_zero": 0, "special_ids_seen": 2, "docs": 1},
            "sources": {"fixture": {"sha256": "b" * 64, "bytes": count, "tokens": count, "docs": 1}}}
    path.write_text(json.dumps(spec))
    cfg["model"].update(head_mode="kas_v2", ke_max_pos=32, kas_prior={
        "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "tokenizer_sha256": "a" * 64, "add_eos_per_document": False})
    cfg["optim"].update(name="muon", muon_lr=0.006)
    cfg["model"].update(model_updates)
    torch.manual_seed(seed)
    return cfg, rows, lengths, LanguageModel(cfg["model"], rows, lengths)


def ids_and_valid(batch=2, length=8, vocab=31, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (batch, length), generator=g)
    return ids, torch.ones_like(ids, dtype=torch.bool)


def copy_shared_state(src, dst):
    """Load every tensor of src into dst (strict=False: dst may have extra modules). Returns the missing keys."""
    result = dst.load_state_dict(src.state_dict(), strict=False)
    assert not result.unexpected_keys, result.unexpected_keys
    return result.missing_keys


class KasDropoutKeyTests(unittest.TestCase):
    def test_default_is_today_s_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, model = kas_model(tmp)
        self.assertEqual(model.head.tok_dropout, 0.05)

    def test_key_sets_the_head_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, model = kas_model(tmp, kas_tok_dropout=0.1)
        self.assertEqual(model.head.tok_dropout, 0.1)

    def test_zero_rate_draws_no_mask_and_matches_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, model = kas_model(tmp, kas_tok_dropout=0.0)
        ids, valid = ids_and_valid()
        model.eval()
        expected = model(ids, valid)
        model.train()
        before = torch.random.get_rng_state()
        actual = model(ids, valid)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()), "p = 0 must consume no RNG")
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_validate_accepts_rates_and_rejects_bad_ones(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, _, _, _ = kas_model(tmp)
        for rate in (0, 0.05, 0.1):
            cfg["model"]["kas_tok_dropout"] = rate
            self.assertFalse(any("kas_tok_dropout" in e for e in validate(cfg)), rate)
        for bad in (-0.1, 1.0, "5%"):
            cfg["model"]["kas_tok_dropout"] = bad
            self.assertTrue(any("kas_tok_dropout" in e for e in validate(cfg)), bad)
        dense, _, _, _ = dense_model()
        dense["model"]["kas_tok_dropout"] = 0.05
        self.assertTrue(any("kas_tok_dropout" in e for e in validate(dense)))


class NGramBucketTests(unittest.TestCase):
    def test_incomplete_windows_are_invalid_and_equal_ngrams_share_a_bucket(self):
        ids = torch.tensor([[1, 2, 1, 2, 9]])
        bucket, valid = ngram_buckets(ids, n=2, buckets=1000)
        self.assertEqual(valid.tolist(), [[False, True, True, True, True]])
        self.assertEqual(bucket[0, 0].item(), 0)
        self.assertEqual(bucket[0, 1].item(), bucket[0, 3].item())  # (1, 2) twice
        self.assertNotEqual(bucket[0, 1].item(), bucket[0, 2].item())  # (1, 2) vs (2, 1): order matters
        self.assertTrue((bucket < 1000).all())

    def test_trigram_needs_three_tokens(self):
        ids = torch.tensor([[3, 4, 5, 6]])
        _, valid = ngram_buckets(ids, n=3, buckets=64)
        self.assertEqual(valid.tolist(), [[False, False, True, True]])

    def test_sequence_shorter_than_n_is_all_invalid(self):
        bucket, valid = ngram_buckets(torch.tensor([[7]]), n=2, buckets=64)
        self.assertEqual(valid.tolist(), [[False]])
        self.assertEqual(bucket.tolist(), [[0]])

    def test_document_boundary_breaks_the_window(self):
        ids = torch.tensor([[1, 2, 3, 4]])
        doc = torch.tensor([[0, 0, 1, 1]])
        _, valid = ngram_buckets(ids, n=2, buckets=64, doc_ids=doc)
        self.assertEqual(valid.tolist(), [[False, True, False, True]])

    def test_same_result_on_a_batch_as_row_by_row(self):
        ids = torch.randint(0, 131072, (3, 16), generator=torch.Generator().manual_seed(1))
        whole, _ = ngram_buckets(ids, n=4, buckets=16384)
        for r in range(3):
            one, _ = ngram_buckets(ids[r : r + 1], n=4, buckets=16384)
            self.assertTrue(torch.equal(whole[r : r + 1], one))


class NGramMemoryArmTests(unittest.TestCase):
    KEY: ClassVar[dict] = {"n": 2, "buckets": 128, "dim": 8}

    def test_absent_key_builds_no_module(self):
        _, _, _, model = dense_model()
        self.assertIsNone(model.ngram)

    def test_equals_baseline_at_init_and_adds_the_formula_parameters(self):
        _, _, _, base = dense_model()
        _, _, _, arm = dense_model(ngram_memory=self.KEY)
        missing = copy_shared_state(base, arm)
        self.assertEqual(sorted(missing), ["ngram.proj.weight", "ngram.table.weight"])
        ids, valid = ids_and_valid()
        base.eval(), arm.eval()
        torch.testing.assert_close(arm(ids, valid), base(ids, valid), rtol=0, atol=0)
        self.assertEqual(arm.parameter_count() - base.parameter_count(), 128 * 8 + 8 * 16)

    def test_projection_learns_first_then_the_table(self):
        _, _, _, arm = dense_model(ngram_memory=self.KEY)
        ids, valid = ids_and_valid()
        arm.train()
        arm(ids, valid).float().logsumexp(-1).sum().backward()
        self.assertGreater(arm.ngram.proj.weight.grad.abs().sum().item(), 0)
        self.assertEqual(arm.ngram.table.weight.grad.abs().sum().item(), 0)  # proj is zero at init
        with torch.no_grad():
            arm.ngram.proj.weight.fill_(0.1)
        arm.zero_grad()
        arm(ids, valid).float().logsumexp(-1).sum().backward()
        self.assertGreater(arm.ngram.table.weight.grad.abs().sum().item(), 0)

    def test_both_tensors_go_on_muon_by_the_shape_rule(self):
        _, _, _, arm = dense_model(ngram_memory=self.KEY)
        self.assertTrue(uses_muon("ngram.table.weight", arm.ngram.table.weight))
        self.assertTrue(uses_muon("ngram.proj.weight", arm.ngram.proj.weight))

    def test_packed_segments_reach_the_memory(self):
        _, _, _, arm = dense_model(ngram_memory=self.KEY)
        with torch.no_grad():
            arm.ngram.proj.weight.fill_(0.1)
        ids, valid = ids_and_valid(batch=1)
        doc = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
        pos = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]])
        arm.eval()
        with_doc = arm(ids, valid, segments=(doc, pos))
        without = arm(ids, valid, segments=(torch.zeros_like(doc), torch.arange(8).reshape(1, 8)))
        self.assertFalse(torch.equal(with_doc[0, 4], without[0, 4]))  # the boundary position differs
        torch.testing.assert_close(with_doc[0, 1:4], without[0, 1:4], rtol=0, atol=0)

    def test_validate_rules(self):
        cfg, _, _, _ = dense_model()
        cfg["model"]["ngram_memory"] = {"n": 3, "buckets": 16384, "dim": 64}
        self.assertFalse(any("ngram" in e for e in validate(cfg)))
        for bad in ({"n": 1, "buckets": 16, "dim": 8}, {"n": 5, "buckets": 16, "dim": 8},
                    {"n": 2, "buckets": 16}, {"n": 2, "buckets": 0, "dim": 8}, "bigram"):
            cfg["model"]["ngram_memory"] = bad
            self.assertTrue(any("ngram" in e for e in validate(cfg)), bad)


class DepthMixArmTests(unittest.TestCase):
    def test_absent_key_builds_no_module(self):
        _, _, _, model = dense_model()
        self.assertIsNone(model.depth_mix)

    def test_identity_at_init_and_parameter_count(self):
        _, _, _, base = dense_model()
        _, _, _, arm = dense_model(cross_layer="dwa")
        missing = copy_shared_state(base, arm)
        self.assertEqual(sorted(missing), ["depth_mix.mix.0", "depth_mix.mix.1", "depth_mix.mix.2"])  # 2 layers + norm
        ids, valid = ids_and_valid()
        base.eval(), arm.eval()
        torch.testing.assert_close(arm(ids, valid), base(ids, valid), rtol=0, atol=0)
        self.assertEqual(arm.parameter_count() - base.parameter_count(), 1 + 2 + 3)

    def test_identity_under_bf16_autocast(self):
        """Stage 2 trains in bf16: the mix must not turn the fp32 residual stream into bf16 (review F3)."""
        _, _, _, base = dense_model()
        _, _, _, arm = dense_model(cross_layer="dwa")
        copy_shared_state(base, arm)
        ids, valid = ids_and_valid()
        base.eval(), arm.eval()
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            expected = base.hidden(ids, valid)
            actual = arm.hidden(ids, valid)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertTrue(torch.equal(actual, expected), (actual - expected).abs().max().item())

    def test_weights_are_1d_so_adamw_owns_them(self):
        _, _, _, arm = dense_model(cross_layer="dwa")
        for name, p in arm.depth_mix.named_parameters():
            self.assertEqual(p.ndim, 1)
            self.assertFalse(uses_muon("depth_mix." + name, p))

    def test_mix_of_three_outputs(self):
        mix = DepthMix(n_layer=2)
        outs = [torch.full((1, 2, 4), float(v)) for v in (1.0, 10.0, 100.0)]
        torch.testing.assert_close(mix(outs, 1), outs[0])          # block 1 sees the embedding only
        torch.testing.assert_close(mix(outs, 2), outs[1])          # init: latest only
        with torch.no_grad():
            mix.mix[2].copy_(torch.tensor([0.5, 0.25, 0.25]))
        torch.testing.assert_close(mix(outs, 3), torch.full((1, 2, 4), 0.5 + 2.5 + 25.0))

    def test_changing_a_weight_changes_the_logits_and_gets_a_gradient(self):
        _, _, _, arm = dense_model(cross_layer="dwa")
        ids, valid = ids_and_valid()
        arm.train()
        arm(ids, valid).float().logsumexp(-1).sum().backward()
        self.assertGreater(arm.depth_mix.mix[2].grad.abs().sum().item(), 0)

    def test_validate_rules(self):
        cfg, _, _, _ = dense_model()
        cfg["model"]["cross_layer"] = "dwa"
        self.assertFalse(any("cross_layer" in e for e in validate(cfg)))
        cfg["model"]["cross_layer"] = "dense"
        self.assertTrue(any("cross_layer" in e for e in validate(cfg)))


class SharedMTPBlockTests(unittest.TestCase):
    ARM: ClassVar[dict] = dict(mtp=True, mtp_weight=0.3, mtp_mode="shared_block")

    def test_linear_mode_is_today_s_head(self):
        _, _, _, model = dense_model(mtp=True, mtp_weight=0.3)
        self.assertIsInstance(model.mtp_head, torch.nn.Linear)

    def test_shared_block_reuses_the_head_without_a_second_copy(self):
        cfg, _, _, model = dense_model(**self.ARM)
        self.assertIsInstance(model.mtp_head, SharedMTPBlock)
        keys = list(model.state_dict())
        self.assertFalse(any(k.startswith("mtp_head.head") for k in keys), keys)
        self.assertIs(model.mtp_head.head_ref, model.head)
        w = 16
        attn = 2 * w * w + 2 * w * 2 * (w // 4)          # q, o: w x w; k, v: w x (n_kv_head * head_dim)
        # The runtime config has no mlp_ratio key (the loader resolves it into moe.ffn_hidden), so the block's
        # dense SwiGLU uses the expert width: 24 in this fixture.
        ffn = 3 * w * cfg["model"]["moe"]["ffn_hidden"]
        _, _, _, plain = dense_model()
        self.assertEqual(model.parameter_count() - plain.parameter_count(), attn + ffn + 3 * w)

    def test_mtp_logits_shape_and_gradient_into_the_shared_head(self):
        _, _, _, model = dense_model(**self.ARM)
        ids, valid = ids_and_valid()
        model.train()
        _, mtp = model(ids, valid, return_mtp=True)
        self.assertEqual(tuple(mtp.shape), (2, 8, 31))
        mtp.float().logsumexp(-1).sum().backward()
        self.assertGreater(model.head.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.mtp_head.attn.q.weight.grad.abs().sum().item(), 0)

    def test_kas_head_is_shared_too(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, model = kas_model(tmp, **self.ARM)
            ids, valid = ids_and_valid()
            model.eval()
            _, mtp = model(ids, valid, return_mtp=True)
            self.assertEqual(tuple(mtp.shape), (2, 8, 31))
            self.assertFalse(any(k.startswith("mtp_head.head") for k in model.state_dict()))

    def test_segments_reach_the_block(self):
        _, _, _, model = dense_model(**self.ARM)
        ids, valid = ids_and_valid(batch=1)
        doc = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
        pos = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]])
        model.eval()
        _, a = model(ids, valid, return_mtp=True, segments=(doc, pos))
        _, b = model(ids, valid, return_mtp=True, segments=(torch.zeros_like(doc), torch.arange(8).reshape(1, 8)))
        self.assertFalse(torch.equal(a[0, 4:], b[0, 4:]))

    def test_validate_rules(self):
        cfg, _, _, _ = dense_model(mtp=True, mtp_weight=0.3)
        cfg["model"]["mtp_mode"] = "shared_block"
        self.assertFalse(any("mtp_mode" in e for e in validate(cfg)))
        cfg["model"]["mtp_mode"] = "tower"
        self.assertTrue(any("mtp_mode" in e for e in validate(cfg)))
        cfg["model"]["mtp_mode"] = "shared_block"
        cfg["model"]["mtp_weight"] = 0.0
        self.assertTrue(any("mtp_mode" in e for e in validate(cfg)))
        off, _, _, _ = dense_model()
        off["model"]["mtp_mode"] = "shared_block"
        self.assertTrue(any("mtp_mode" in e for e in validate(off)))


class SameSeedSharedWeightsTests(unittest.TestCase):
    """The protocol's 'same seed' only means something if every arm's shared tensors start where the base's do: a new
    module must not draw from the RNG stream before the blocks, norm and head are built (review F2)."""

    ARMS: ClassVar[dict] = {
        "ngram": {"ngram_memory": {"n": 2, "buckets": 128, "dim": 8}},
        "dwa": {"cross_layer": "dwa"},
        "mtp_shared": dict(mtp=True, mtp_weight=0.3, mtp_mode="shared_block"),
    }

    def test_shared_tensors_equal_the_base_s_at_the_same_seed(self):
        _, _, _, base = dense_model()
        base_state = base.state_dict()
        for arm_name, key in self.ARMS.items():
            with self.subTest(arm=arm_name):
                _, _, _, arm = dense_model(**key)
                arm_state = arm.state_dict()
                shared = sorted(set(base_state) & set(arm_state))
                self.assertTrue(shared)
                differ = [n for n in shared if not torch.equal(base_state[n], arm_state[n])]
                self.assertEqual(differ, [], f"{arm_name}: {len(differ)} shared tensors differ from the base: {differ}")


class BaselineUnchangedTests(unittest.TestCase):
    def test_no_key_means_no_new_module_and_no_new_parameter(self):
        _, _, _, model = dense_model()
        self.assertIsNone(model.ngram)
        self.assertIsNone(model.depth_mix)
        self.assertIsNone(model.mtp_head)
        names = {n.split(".")[0] for n, _ in model.named_parameters()}
        self.assertEqual(names, {"embedding", "blocks", "norm", "head"})

    def test_u49m_arm_still_validates(self):
        from week2.config import load_runtime
        cfg = load_runtime(TEAM / "configs/arms/ke2_units/u49m_screen.yaml")
        self.assertEqual([e for e in validate(cfg) if "kas_tok_dropout" in e or "ngram" in e
                          or "cross_layer" in e or "mtp_mode" in e], [])


class ArmConfigTests(unittest.TestCase):
    ARMS = ("base", "drop0", "drop10", "ngram2", "ngram3", "ngram4", "dwa", "mtp_shared")

    def test_every_arm_loads_validates_and_changes_one_thing(self):
        from week2.config import load_runtime
        base = load_runtime(TEAM / "configs/arms/ke2_arch/base.yaml")["model"]
        for arm in self.ARMS:
            with self.subTest(arm=arm):
                cfg = load_runtime(TEAM / f"configs/arms/ke2_arch/{arm}.yaml")
                self.assertEqual(validate(cfg), [])
                changed = {k for k in set(cfg["model"]) | set(base) if cfg["model"].get(k) != base.get(k)}
                allowed = {"base": set(), "drop0": {"kas_tok_dropout"}, "drop10": {"kas_tok_dropout"},
                           "ngram2": {"ngram_memory"}, "ngram3": {"ngram_memory"}, "ngram4": {"ngram_memory"},
                           "dwa": {"cross_layer"}, "mtp_shared": {"mtp", "mtp_weight", "mtp_mode"}}[arm]
                self.assertEqual(changed, allowed)
                self.assertEqual(cfg["run"]["dtype"], "fp32")


if __name__ == "__main__":
    unittest.main()
