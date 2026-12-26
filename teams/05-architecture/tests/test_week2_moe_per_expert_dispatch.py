"""model.moe.dispatch "per_expert": the week2 MoE runs each routed expert only on the tokens that chose it (#1997, A2).

"loop" (every arm today) runs all routed experts on every token in one batched product and keeps each token's top_k
results (#521): no data-dependent shapes and no host synchronisation, at about 4.9 times the counted compute at
d_model 4096 and about 2 GB of saved activations per layer per 2,048-token row. "per_expert" sorts the (token, expert)
pairs by expert and runs each expert on its own tokens, as the production MoE's torch fallback does: the same values,
the chosen experts' work only, and one host synchronisation per layer per step (the group sizes).

The tests compare the two dispatches on the same layer, in float32 on CPU: the output, the gradient of every
parameter and of the input, with padding rows, uneven routing and an expert no token chooses (its gradient must be
zero, not missing, as in loop, so optimizer state and weight decay see the same thing). They also check the FLOPs per
token against sizing.py's count for the chosen experts, and that the config accepts "per_expert" and nothing else new.

    python -m pytest teams/05-architecture/tests/test_week2_moe_per_expert_dispatch.py -q
"""
import copy
from pathlib import Path
import sys
import unittest

import torch
from torch.utils.flop_counter import FlopCounterMode

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
import sizing  # noqa: E402
from week2.config import validate  # noqa: E402
from week2.model import LanguageModel, MoE  # noqa: E402
from test_week2_model import fixture  # noqa: E402

WIDTH, HIDDEN = 32, 48


def layer(dispatch, experts=8, shared=1, top_k=2, seed=0, **extra):
    torch.manual_seed(seed)
    return MoE({"n_embd": WIDTH, "moe": {"ffn_hidden": HIDDEN, "num_experts": experts, "num_shared": shared,
                                         "top_k": top_k, "bias": False, "dispatch": dispatch, **extra}})


def pair(**kwargs):
    """A loop layer and a per_expert layer with the same weights."""
    loop = layer("loop", **kwargs)
    per_expert = copy.deepcopy(loop)
    per_expert.dispatch = "per_expert"
    return loop, per_expert


def run(moe, x, valid, upstream):
    moe.zero_grad(set_to_none=True)
    x = x.clone().requires_grad_(True)
    out = moe(x, valid)
    (out * upstream).sum().backward()
    grads = {n: p.grad for n, p in moe.named_parameters()}
    return out.detach(), x.grad, grads


class PerExpertDispatchMatchesLoop(unittest.TestCase):
    def compare(self, loop, per_expert, x, valid):
        upstream = torch.randn_like(x)
        a_out, a_dx, a_grads = run(loop, x, valid, upstream)
        b_out, b_dx, b_grads = run(per_expert, x, valid, upstream)
        torch.testing.assert_close(b_out, a_out, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(b_dx, a_dx, rtol=1e-5, atol=1e-5)
        self.assertEqual(a_grads.keys(), b_grads.keys())
        for name in a_grads:
            if a_grads[name] is None:                      # the router bias is a buffer; no parameter is skipped
                self.assertIsNone(b_grads[name], name)
                continue
            self.assertIsNotNone(b_grads[name], f"{name}: no gradient in per_expert (loop has one)")
            torch.testing.assert_close(b_grads[name], a_grads[name], rtol=1e-5, atol=1e-5, msg=name)

    def test_same_output_and_gradients_with_padding(self):
        loop, per_expert = pair()
        torch.manual_seed(1)
        x = torch.randn(2, 24, WIDTH)
        valid = torch.ones(2, 24, dtype=torch.bool)
        valid[1, 17:] = False                              # a padded row end: gate 0, no expert output
        self.compare(loop, per_expert, x, valid)

    def test_an_expert_no_token_chooses_still_gets_a_zero_gradient(self):
        loop, per_expert = pair()
        for moe in (loop, per_expert):
            with torch.no_grad():
                moe.router.weight[7] = -50.0       # with positive inputs, expert 7's score is never in a top 2
        torch.manual_seed(2)
        x = torch.randn(1, 20, WIDTH).abs()
        valid = torch.ones(1, 20, dtype=torch.bool)
        _, _, grads = run(per_expert, x, valid, torch.randn_like(x))
        chosen = (x.reshape(-1, WIDTH) @ per_expert.router.weight.T).topk(2, dim=-1).indices
        self.assertNotIn(7, chosen.unique().tolist())                  # the case under test: no token for expert 7
        self.assertTrue(torch.equal(grads["experts.7.gate.weight"], torch.zeros_like(grads["experts.7.gate.weight"])))
        self.compare(loop, per_expert, x, valid)

    def test_uneven_routing_and_no_shared_expert(self):
        loop, per_expert = pair(shared=0, top_k=3)
        for moe in (loop, per_expert):
            with torch.no_grad():
                moe.router.weight[0] += 0.5                # expert 0 takes most tokens
        torch.manual_seed(3)
        x = torch.randn(3, 16, WIDTH)
        self.compare(loop, per_expert, x, torch.ones(3, 16, dtype=torch.bool))

    def test_a_row_of_padding_only(self):
        loop, per_expert = pair()
        x = torch.randn(1, 8, WIDTH)
        self.compare(loop, per_expert, x, torch.zeros(1, 8, dtype=torch.bool))


class PerExpertDispatchComputeTests(unittest.TestCase):
    def flops_per_token(self, dispatch, tokens=256):
        moe = layer(dispatch, experts=16, shared=1, top_k=2).eval()
        x = torch.randn(1, tokens, WIDTH)
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            moe(x, torch.ones(1, tokens, dtype=torch.bool))
        return counter.get_total_flops() / tokens

    def counted(self, experts_run):
        c = sizing.count(sizing.spec(WIDTH, 1, 4, 2, HIDDEN, num_experts=16, num_shared=1, top_k=2), experts_run)
        g = c["groups"]
        rest = c["total"] - g["router"] - g["experts_routed"] - g["experts_shared"]
        return 2 * (c["compute"] - rest)

    def test_per_expert_does_the_chosen_experts_work(self):
        measured = self.flops_per_token("per_expert")
        self.assertAlmostEqual(measured / self.counted(sizing.experts_run("per_expert")), 1.0, delta=0.05)

    def test_loop_still_does_every_experts_work(self):
        measured = self.flops_per_token("loop")
        self.assertAlmostEqual(measured / self.counted(sizing.experts_run("loop")), 1.0, delta=0.05)

    def test_sizing_names_what_each_dispatch_runs(self):
        self.assertEqual(sizing.experts_run("loop"), "all")
        self.assertEqual(sizing.experts_run("per_expert"), "chosen")
        with self.assertRaises(ValueError):
            sizing.experts_run("grouped_mm")


class WholeModelTests(unittest.TestCase):
    def test_the_config_setting_reaches_every_moe_layer_and_keeps_the_loss(self):
        cfg, rows, lengths = fixture()
        losses = {}
        for dispatch in ("loop", "per_expert"):
            cfg["model"]["moe"]["dispatch"] = dispatch
            torch.manual_seed(5)
            model = LanguageModel(cfg["model"], rows, lengths)
            self.assertEqual({b.moe.dispatch for b in model.blocks}, {dispatch})
            ids = torch.randint(0, 31, (2, 8))
            valid = torch.ones(2, 8, dtype=torch.bool)
            valid[1, 6:] = False
            hidden = model.hidden(ids, valid)
            loss = model.head(hidden[valid]).logsumexp(-1).mean()
            loss.backward()
            losses[dispatch] = (loss.item(), [p.grad.clone() for p in model.parameters() if p.grad is not None])
        self.assertAlmostEqual(losses["loop"][0], losses["per_expert"][0], places=5)
        self.assertEqual(len(losses["loop"][1]), len(losses["per_expert"][1]))   # no parameter loses its gradient
        for a, b in zip(losses["loop"][1], losses["per_expert"][1]):
            torch.testing.assert_close(b, a, rtol=1e-4, atol=1e-5)


class GrowthRuntimeTests(unittest.TestCase):
    """The expert-growth runtime keeps its own copy of MoE.forward's loop path, pinned by MoE.forward's source hash."""

    def test_the_growth_runtime_still_accepts_a_loop_layer(self):
        from week2.growth_runtime import GrowthMoE, enable_growth_runtime
        self.assertIs(type(enable_growth_runtime(layer("loop"))), GrowthMoE)

    def test_the_growth_runtime_refuses_per_expert(self):
        from week2.growth_runtime import enable_growth_runtime
        with self.assertRaisesRegex(ValueError, "loop dispatch only"):
            enable_growth_runtime(layer("per_expert"))


class DispatchConfigTests(unittest.TestCase):
    def errors(self, dispatch):
        cfg, _, _ = fixture()
        cfg["model"]["moe"]["dispatch"] = dispatch
        return " ".join(validate(cfg))          # validate returns the list of errors

    def test_per_expert_is_accepted(self):
        self.assertNotIn("dispatch", self.errors("per_expert"))

    def test_loop_is_still_accepted(self):
        self.assertNotIn("dispatch", self.errors("loop"))

    def test_other_dispatches_are_refused(self):
        for value in ("grouped_mm", "capacity", None):
            self.assertIn("dispatch", self.errors(value), value)


if __name__ == "__main__":
    unittest.main()
