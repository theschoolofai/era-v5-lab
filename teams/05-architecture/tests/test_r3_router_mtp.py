"""T05 R3: loss-free router balance test and MTP block test at the production config, CPU.

WHAT THIS TEST COVERS
  * teams/05-architecture/production/router_mtp.py: route, expert_load, update_bias, MoEBlock, MTPHead, mtp_targets,
    mtp_loss, total_loss, R3Config. The review repo has no router or MTP file, so this module is written to the
    interfaces the review repo does fix, and these tests check it against them:
      - era-v5-review-team-05 v5/optim/groups.py classify(): router.gate.weight -> adamw_gates; the routed experts
        W_gate, W_up [E, d, h] and W_down [E, h, d] -> muon_experts (batched); the balancer bias is a buffer, in no group;
      - era-v5-review-team-05 v5/sched/lr.py mtp_weight: called directly by router_mtp (MTP_WEIGHT_SOURCE).
    The review repo is found at $V5_REVIEW, else beside the lab clone (../era-v5-review-05); those tests skip without it.
  * harness/week2/model.py MoE (the code dry run 2 ran): same output and same bias updates on the same weights.
  * harness/train_week2.py MTP loss: the same t+2 labels and the same loss formula.

The tests read configs/config_v1.yaml for what it fixes (16 experts, 1 shared, top-2, bias_gamma 0.001, vocab 131,072).
model.d_model, model.d_ff and data.seq_len are empty until the Sat 5 Dec briefing, so they come from R3_D_MODEL,
R3_D_FF and R3_SEQ_LEN (defaults: dry run 2's T2 test shape, 384 / 768 / 256, NOT production). Once the config holds
them, the tests read them from there and refuse a different value. Every run prints the values it used.

    python -m pytest teams/05-architecture/tests/test_r3_router_mtp.py -v -s
    R3_D_MODEL=... R3_D_FF=... R3_SEQ_LEN=... python -m pytest teams/05-architecture/tests/test_r3_router_mtp.py -v -s
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "production"))
sys.path.insert(0, str(TEAM / "harness"))
import router_mtp  # noqa: E402
from router_mtp import (IGNORE, MoEBlock, MTPHead, R3Config, expert_load, mtp_loss, mtp_targets, mtp_weight,  # noqa: E402
                        route, total_loss, update_bias)

CONFIG = TEAM / "configs/config_v1.yaml"
REVIEW = Path(os.environ.get("V5_REVIEW", TEAM.parents[2] / "era-v5-review-05"))


def _env(name, default):
    value = os.environ.get(name)
    return int(value) if value else default


def load_cfg():
    """config_v1 values; the empty sizes from the environment, else the T2 test shape only while the config is empty."""
    import yaml
    conf = {r["key"]: r.get("value") for r in yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["settings"]}
    pick = lambda key, env, default: None if conf.get(key) is not None else _env(env, default)  # noqa: E731
    return R3Config.load(CONFIG, d_model=pick("model.d_model", "R3_D_MODEL", 384),
                         d_ff=pick("model.d_ff", "R3_D_FF", 768), seq_len=pick("data.seq_len", "R3_SEQ_LEN", 256))


CFG = load_cfg()
TOKENS = min(CFG.seq_len, 256)  # tokens per CPU forward; the full seq_len x vocab logits would not fit a CPU test
print(f"\n[R3] config: {CFG.describe()}; tokens per test forward: {TOKENS}; mtp_weight from {router_mtp.MTP_WEIGHT_SOURCE}")


def block(seed=0, gamma=None):
    torch.manual_seed(seed)
    m = MoEBlock(CFG).train()
    if gamma is not None:
        m.gamma = gamma
    return m


def inputs(n=TOKENS, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, CFG.d_model, generator=g), torch.ones(n, dtype=torch.bool)


class ConfigTests(unittest.TestCase):
    def test_fixed_values_come_from_config_v1(self):
        self.assertEqual((CFG.n_expert, CFG.n_shared, CFG.top_k), (16, 1, 2))
        self.assertEqual(CFG.bias_gamma, 0.001)
        self.assertEqual(CFG.vocab_size, 131072)
        for key in ("moe.n_expert", "moe.n_shared", "moe.top_k", "moe.bias_gamma", "tokenizer.vocab_size"):
            self.assertEqual(CFG.sources[key], "config")

    def test_an_empty_size_must_be_passed_in(self):
        text = CONFIG.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.yaml"
            p.write_text(text, encoding="utf-8")
            import yaml
            if all(r.get("value") is not None for r in yaml.safe_load(text)["settings"] if r["key"] == "model.d_model"):
                self.skipTest("model.d_model is set in config_v1")
            with self.assertRaises(ValueError):
                R3Config.load(p, d_ff=8, seq_len=8)

    def test_a_set_size_refuses_a_different_argument(self):
        import yaml
        doc = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        for r in doc["settings"]:
            if r["key"] in ("model.d_model", "model.d_ff", "data.seq_len"):
                r["value"] = 64
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.yaml"
            p.write_text(yaml.safe_dump(doc), encoding="utf-8")
            self.assertEqual(R3Config.load(p).d_model, 64)
            self.assertEqual(R3Config.load(p).sources["model.d_model"], "config")
            with self.assertRaises(ValueError):
                R3Config.load(p, d_model=128)


class RouteTests(unittest.TestCase):
    def test_bias_changes_the_choice_not_the_gates(self):
        torch.manual_seed(0)
        logits = torch.randn(TOKENS, CFG.n_expert)
        bias = torch.zeros(CFG.n_expert)
        bias[3] = 10.0  # far above any softmax gap: expert 3 is chosen for every token
        choice, gates = route(logits, bias, CFG.top_k)
        self.assertTrue((choice == 3).any(-1).all())
        p = logits.softmax(-1).gather(-1, choice)
        self.assertTrue(torch.allclose(gates, p / p.sum(-1, keepdim=True), atol=1e-7))
        self.assertTrue(torch.allclose(gates.sum(-1), torch.ones(TOKENS)))

    def test_zero_bias_is_plain_top_k(self):
        torch.manual_seed(0)
        logits = torch.randn(TOKENS, CFG.n_expert)
        choice, _ = route(logits, torch.zeros(CFG.n_expert), CFG.top_k)
        ref = logits.softmax(-1).topk(CFG.top_k, -1).indices
        self.assertTrue(torch.equal(choice, ref))

    def test_bias_is_a_buffer_with_no_gradient_and_no_loss_term(self):
        m = block()
        names = dict(m.named_buffers())
        self.assertIn("router_bias", names)
        self.assertNotIn("router_bias", dict(m.named_parameters()))
        x, v = inputs()
        m(x, v).sum().backward()
        self.assertIsNone(m.router_bias.grad)
        self.assertGreater(m.router.gate.weight.grad.abs().sum().item(), 0)


class BiasUpdateTests(unittest.TestCase):
    def test_each_bias_moves_by_exactly_gamma_toward_balance(self):
        load = torch.tensor([10, 0, 5, 5] + [5] * (CFG.n_expert - 4))
        bias = torch.zeros(CFG.n_expert)
        update_bias(bias, load, CFG.bias_gamma)
        mean = load.float().mean()
        g = torch.tensor(CFG.bias_gamma).item()  # gamma as a float32 buffer holds it, compared exactly
        for e in range(CFG.n_expert):
            want = 0.0 if load[e] == mean else (-g if load[e] > mean else g)
            self.assertEqual(bias[e].item(), want)

    def test_an_expert_with_no_tokens_moves_up(self):
        load = torch.full((CFG.n_expert,), 8)
        load[7] = 0
        bias = torch.zeros(CFG.n_expert)
        update_bias(bias, load, CFG.bias_gamma)
        self.assertEqual(bias[7].item(), torch.tensor(CFG.bias_gamma).item())

    def test_gamma_zero_moves_nothing(self):
        m = block(gamma=0.0)
        x, v = inputs()
        m(x, v)
        m.balance_step()
        self.assertTrue(torch.equal(m.router_bias, torch.zeros(CFG.n_expert)))

    def test_load_counts_real_tokens_only(self):
        choice = torch.tensor([[0, 1], [0, 2], [3, 4]])
        valid = torch.tensor([True, True, False])
        load = expert_load(choice, CFG.n_expert, valid)
        self.assertEqual(load[:5].tolist(), [2, 1, 1, 0, 0])
        self.assertEqual(int(load.sum()), 2 * CFG.top_k)

    def test_load_sums_over_accumulation_and_resets_after_the_step(self):
        m = block()
        x, v = inputs()
        m(x, v)
        m(x, v)
        load = m.balance_step()
        self.assertEqual(int(load.sum()), 2 * TOKENS * CFG.top_k)
        self.assertIsNone(m.balance_step())

    def test_the_balancer_evens_out_a_skewed_router(self):
        m = block()
        w = m.router.gate.weight
        with torch.no_grad():
            w[0] += 0.5 * w.norm(dim=1).mean() * w[0].sign()  # favour expert 0
        m.gamma = 0.01  # a larger step so 60 steps show the trend on CPU; the rule is the same
        x, v = inputs()
        share = []
        for _ in range(60):
            with torch.no_grad():
                m(x, v)
            load = m.balance_step().float()
            share.append((load.max() / load.sum()).item())
        print(f"\n[R3] busiest-expert share: step 1 {share[0]:.3f}, step 60 {share[-1]:.3f} (even = {1 / CFG.n_expert:.3f})")
        self.assertLess(share[-1], share[0])
        self.assertLess(share[-1], 0.3125)  # the router-health gate in #892/#1093


class MoEBlockTests(unittest.TestCase):
    def test_forward_and_backward_at_the_config_width(self):
        m = block()
        x, v = inputs()
        out = m(x, v)
        self.assertEqual(out.shape, x.shape)
        self.assertTrue(torch.isfinite(out).all())
        out.pow(2).mean().backward()
        used = set(m.last_choice.unique().tolist())
        for e in range(CFG.n_expert):
            for name in ("W_gate", "W_up", "W_down"):
                g = getattr(m, name).grad[e]
                if e in used:
                    self.assertGreater(g.abs().sum().item(), 0, f"expert {e} was chosen but {name} got no gradient")
                else:  # exactly zero: the optimizer's idle-expert guard (v5/optim/optim.py) leaves this slice alone
                    self.assertEqual(g.abs().sum().item(), 0, f"expert {e} was not chosen but {name} got a gradient")
        self.assertGreater(m.shared[0].up.weight.grad.abs().sum().item(), 0)

    def test_padding_rows_give_only_zero(self):
        m = block()
        x, v = inputs()
        v[-10:] = False
        out = m(x, v)
        self.assertTrue(torch.equal(out[-10:], torch.zeros_like(out[-10:])))

    def test_same_numbers_as_the_lab_moe(self):
        """The module and harness/week2/model.py MoE agree: output, choice, and the bias after one update."""
        from week2.model import MoE
        mine = block()
        torch.manual_seed(5)
        lab = MoE({"n_embd": CFG.d_model, "moe": {"num_experts": CFG.n_expert, "top_k": CFG.top_k,
                                                  "num_shared": CFG.n_shared, "ffn_hidden": CFG.d_ff, "bias": False,
                                                  "bias_gamma": CFG.bias_gamma}}).train()
        with torch.no_grad():  # lab nn.Linear weights are [out, in]; production stores experts [E, in, out]
            lab.router.weight.copy_(mine.router.gate.weight)
            for e, a in enumerate(lab.experts):
                a.gate.weight.copy_(mine.W_gate[e].T)
                a.up.weight.copy_(mine.W_up[e].T)
                a.down.weight.copy_(mine.W_down[e].T)
        for a, b in zip(lab.shared, mine.shared):
            a.load_state_dict(b.state_dict())
        x, v = inputs()
        for _ in range(3):  # three steps, so the bias moves and then changes the choice
            with torch.no_grad():
                yo, yl = mine(x, v), lab(x, v)
            err = (yo - yl).abs().max().item()
            self.assertLess(err, 1e-4 * max(1.0, yl.abs().max().item()))
            mine.balance_step()
            lab.apply_balance_update()
            self.assertTrue(torch.equal(mine.router_bias, lab.router_bias))
        print(f"\n[R3] lab MoE parity: max abs difference {err:.2e}, bias equal after 3 updates")


class ProductionInterfaceTests(unittest.TestCase):
    """Checked against the review repo (era-v5-review-team-05): the production names, shapes and groups."""

    def setUp(self):
        if not (REVIEW / "v5/optim/groups.py").exists():
            self.skipTest(f"review repo not found at {REVIEW} (set V5_REVIEW)")
        if str(REVIEW) not in sys.path:
            sys.path.insert(0, str(REVIEW))

    def test_names_and_shapes_are_the_production_ones(self):
        m = block()
        shapes = {n: tuple(p.shape) for n, p in m.named_parameters()}
        d, h, E = CFG.d_model, CFG.d_ff, CFG.n_expert
        self.assertEqual(shapes["router.gate.weight"], (E, d))
        self.assertEqual(shapes["W_gate"], (E, d, h))
        self.assertEqual(shapes["W_up"], (E, d, h))
        self.assertEqual(shapes["W_down"], (E, h, d))

    def test_review_repo_groups_classify_every_parameter(self):
        from v5.optim.groups import classify
        m = block()
        prefix = "blocks.0.moe."  # as the block sits in a model
        got = {n: classify(prefix + n, p) for n, p in m.named_parameters()}
        self.assertEqual(got["router.gate.weight"], "adamw_gates")
        for name in ("W_gate", "W_up", "W_down"):
            self.assertEqual(got[name], "muon_experts")
        for n, g in got.items():
            if n.startswith("shared."):
                self.assertEqual(g, "muon")
        self.assertNotIn("router_bias", got)  # a buffer: no optimizer group, never stepped
        print(f"\n[R3] review repo groups: {sorted(set(got.values()))} for {len(got)} parameters")

    def test_mtp_weight_is_the_review_repos(self):
        self.assertEqual(router_mtp.MTP_WEIGHT_SOURCE, "review repo v5/sched/lr.py")
        for total in (10, 1221):
            for step in range(1, total + 1):
                self.assertEqual(mtp_weight(step, total, 0.1), router_mtp._local_mtp_weight(step, total, 0.1))


class MTPTests(unittest.TestCase):
    def test_targets_are_the_token_after_next(self):
        y = torch.tensor([[11, 12, 13, 14]])
        self.assertEqual(mtp_targets(y).tolist(), [[12, 13, 14, IGNORE]])

    def test_targets_stop_at_a_document_boundary(self):
        y = torch.tensor([[11, 12, 13, 14]])
        seg = torch.tensor([[0, 0, 1, 1]])
        self.assertEqual(mtp_targets(y, seg).tolist(), [[12, IGNORE, 14, IGNORE]])

    def test_head_at_the_config_vocab_builds_once_learns_and_gives_a_finite_loss(self):
        torch.manual_seed(0)
        head = MTPHead(CFG)
        self.assertEqual(tuple(head.proj.weight.shape), (CFG.vocab_size, CFG.d_model))
        self.assertEqual(len(list(head.parameters())), 1)
        h = torch.randn(1, TOKENS, CFG.d_model, requires_grad=True)
        y = torch.randint(0, CFG.vocab_size, (1, TOKENS))
        loss = mtp_loss(head(h), y)
        self.assertTrue(torch.isfinite(loss))
        # an untrained head is near uniform: loss close to ln(vocab)
        self.assertLess(abs(loss.item() - torch.log(torch.tensor(float(CFG.vocab_size))).item()), 1.0)
        loss.backward()
        self.assertGreater(head.proj.weight.grad.abs().sum().item(), 0)
        self.assertGreater(h.grad.abs().sum().item(), 0)
        print(f"\n[R3] loss_mtp at init {loss.item():.4f} (ln vocab {torch.log(torch.tensor(float(CFG.vocab_size))).item():.4f})")

    def test_loss_is_the_trainers_formula(self):
        """train_week2.py: token_nll(mtp_logits, targets).sum() / count of positions with a t+2 label."""
        torch.manual_seed(0)
        logits = torch.randn(2, 9, 50)
        y = torch.randint(0, 50, (2, 9))
        y[1, 6:] = IGNORE  # padding at the end of row 2
        t = mtp_targets(y)
        nll = F.cross_entropy(logits.reshape(-1, 50), t.reshape(-1), ignore_index=IGNORE, reduction="sum")
        count = int((y[:, 1:] != IGNORE).sum())
        self.assertTrue(torch.allclose(mtp_loss(logits, y), nll / count))

    def test_weight_switches_where_the_wsd_decay_starts(self):
        for total, decay in ((1221, 0.1), (1000, 0.2), (10, 0.2)):
            start = total - round(decay * total)
            self.assertEqual(mtp_weight(1, total, decay), 0.3)
            self.assertEqual(mtp_weight(start, total, decay), 0.3)
            self.assertEqual(mtp_weight(start + 1, total, decay), 0.1)
            self.assertEqual(mtp_weight(total, total, decay), 0.1)
        with self.assertRaises(ValueError):
            mtp_weight(0, 10)

    def test_total_loss(self):
        ntp, mtp = torch.tensor(2.0), torch.tensor(3.0)
        self.assertTrue(torch.equal(total_loss(ntp, mtp, 0.3), ntp + 0.3 * mtp))
        self.assertIs(total_loss(ntp, mtp, 0.0), ntp)
        self.assertIs(total_loss(ntp, None, 0.3), ntp)


if __name__ == "__main__":
    unittest.main(verbosity=2)
