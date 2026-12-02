"""A8 (#1093, TSAI's ablation of 30 Nov): the router on AdamW as an explicit flag, the router-drift log, and the
resume check that refuses moving the router between Muon and AdamW."""
from pathlib import Path
import sys
import unittest

import torch
from torch.nn import functional as F

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_week2_model import fixture  # noqa: E402
from week2.config import load_runtime, validate  # noqa: E402
from week2.model import LanguageModel  # noqa: E402
from week2.optim import build_optimizer, describe, saved_router_optimizer, uses_muon  # noqa: E402

ARMS = TEAM / "configs/arms/router_balance"


def muon(**optim):
    c, rows, lengths = fixture()
    c["optim"].update(name="muon", muon_lr=0.02, **optim)
    return c, rows, lengths


def routers(model):
    return [b.moe.router.weight for b in model.blocks]


class FlagTests(unittest.TestCase):
    def test_the_flag_moves_only_the_routers_to_adamw(self):
        c, rows, lengths = muon(router_adamw_ablation=True)
        m = LanguageModel(c["model"], rows, lengths)
        groups = dict(build_optimizer(m, c["optim"]).named)
        in_muon = {id(p) for g in groups["muon"].param_groups for p in g["params"]}
        in_adamw = {id(p) for g in groups["adamw"].param_groups for p in g["params"]}
        for w in routers(m):
            self.assertIn(id(w), in_adamw)
            self.assertNotIn(id(w), in_muon)
        others = [p for n, p in m.named_parameters() if p.ndim == 2 and not n.endswith("moe.router.weight")]
        self.assertTrue(others and all(id(p) in in_muon for p in others))
        d = describe(m, c["optim"])
        self.assertEqual((d["router_on_muon"], d["router_adamw_ablation"]), (False, True))
        self.assertEqual(d["muon_parameters"] + d["adamw_parameters"], sum(p.numel() for p in m.parameters()))

    def test_default_unchanged_and_ruling_3_still_holds(self):
        c, rows, lengths = muon()
        m = LanguageModel(c["model"], rows, lengths)
        groups = dict(build_optimizer(m, c["optim"]).named)
        in_muon = {id(p) for g in groups["muon"].param_groups for p in g["params"]}
        self.assertTrue(all(id(w) in in_muon for w in routers(m)))
        c, rows, lengths = muon(router_on_muon=False)            # without the explicit flag: still refused
        with self.assertRaisesRegex(ValueError, "router_on_muon=true"):
            build_optimizer(LanguageModel(c["model"], rows, lengths), c["optim"])
        with self.assertRaisesRegex(ValueError, "router_on_muon=true"):
            uses_muon("blocks.0.moe.router.weight", torch.ones(2, 2), False)
        self.assertFalse(uses_muon("blocks.0.moe.router.weight", torch.ones(2, 2), False, ablation=True))
        self.assertTrue(uses_muon("blocks.0.attn.q.weight", torch.ones(2, 2), False, ablation=True))

    def test_config_checks(self):
        a8 = load_runtime(ARMS / "sample_window_bias_router_adamw.yaml")
        self.assertEqual(validate(a8), [])
        a7x = load_runtime(ARMS / "sample_window_bias_guard_mask_exact.yaml")
        # the only differences from A4b+A7x: the flag, and no exact mask (it cannot act on an AdamW router)
        self.assertEqual(a8["model"], a7x["model"])
        diff = {k for k in set(a8["optim"]) | set(a7x["optim"]) if a8["optim"].get(k) != a7x["optim"].get(k)}
        self.assertEqual(diff, {"router_adamw_ablation", "mask_idle_rows"})
        bad = {"router_adamw_ablation": "yes"}, {"mask_idle_rows": "exact"}, {"router_on_muon": True}
        for change in bad:
            c = load_runtime(ARMS / "sample_window_bias_router_adamw.yaml")
            c["optim"].update(change)
            if "mask_idle_rows" in change:
                c["model"]["moe"]["gate_over_chosen"] = True
            self.assertTrue(any("router_adamw_ablation" in e for e in validate(c)), change)
        c = load_runtime(ARMS / "sample_window_bias_router_adamw.yaml")
        c["optim"].update(name="adamw")
        c["optim"].pop("muon_lr", None)
        self.assertTrue(any("Muon runs only" in e for e in validate(c)))


class DriftTests(unittest.TestCase):
    def test_drift_is_the_std_of_the_router_logit_change_on_the_steps_inputs(self):
        c, rows, lengths = muon(router_adamw_ablation=True)
        torch.manual_seed(5)
        m = LanguageModel(c["model"], rows, lengths).train()
        opt = build_optimizer(m, c["optim"])
        ids = torch.arange(16).reshape(2, 8) % 31
        before = m.start_router_drift()
        w0 = [w.detach().clone() for w in routers(m)]
        loss = F.cross_entropy(m(ids, torch.ones_like(ids, dtype=torch.bool)).reshape(-1, 31), (ids + 1).reshape(-1) % 31)
        inputs = [b.moe.drift_inputs.clone() for b in m.blocks]
        loss.backward()
        opt.step()
        drift = m.finish_router_drift(before)
        for d, x, wa, wb in zip(drift, inputs, w0, routers(m)):
            expected = float((x @ (wb.detach() - wa).t()).std())
            self.assertAlmostEqual(d, expected, places=6)
            self.assertGreater(d, 0.0)
        self.assertTrue(all(b.moe.drift_inputs is None and not b.moe.keep_drift_inputs for b in m.blocks))

    def test_no_inputs_kept_unless_asked(self):
        c, rows, lengths = muon()
        m = LanguageModel(c["model"], rows, lengths).train()
        ids = torch.arange(16).reshape(2, 8) % 31
        m(ids, torch.ones_like(ids, dtype=torch.bool))
        self.assertTrue(all(b.moe.drift_inputs is None for b in m.blocks))


class ResumeTests(unittest.TestCase):
    def test_which_optimizer_held_the_routers(self):
        muon_keys = ["model.blocks.0.moe.router.weight", "optim.state.blocks.0.moe.router.weight.buf",
                     "optim.state.blocks.0.attn.q.weight.buf"]
        adamw_keys = ["optim.state.blocks.0.moe.router.weight.exp_avg", "optim.state.blocks.0.moe.router.weight.exp_avg_sq",
                      "optim.state.blocks.0.moe.router.weight.step", "optim.state.blocks.0.attn.q.weight.buf"]
        self.assertEqual(saved_router_optimizer(muon_keys), "muon")
        self.assertEqual(saved_router_optimizer(adamw_keys), "adamw")
        self.assertIsNone(saved_router_optimizer(["optim.state.blocks.0.attn.q.weight.buf"]))

    def test_state_dicts_differ_by_optimizer_so_the_move_cannot_load(self):
        names = {}
        for flag in (False, True):
            c, rows, lengths = muon(router_adamw_ablation=flag)
            torch.manual_seed(1)
            m = LanguageModel(c["model"], rows, lengths)
            opt = build_optimizer(m, c["optim"])
            ids = torch.arange(16).reshape(2, 8) % 31
            F.cross_entropy(m(ids, torch.ones_like(ids, dtype=torch.bool)).reshape(-1, 31), (ids + 1).reshape(-1) % 31).backward()
            opt.step()
            idx = {id(p): n for n, p in m.named_parameters()}
            state = dict(opt.named)
            names[flag] = {name: {idx[id(p)] for p in o.state} for name, o in state.items()}
        router = "blocks.0.moe.router.weight"
        self.assertIn(router, names[False]["muon"])
        self.assertIn(router, names[True]["adamw"])
        self.assertNotIn(router, names[True]["muon"])


if __name__ == "__main__":
    unittest.main()
