"""Looped arms (model.attn_res_block, model.layer_loop): Inkling 2's attention residuals and loop, and SMELT's repeat.

Run by lab5/looped/run_checks.sh in a scratch copy of the base commit with harness_loop.patch applied; the arm files of
lab5/looped/arms/ are copied to configs/arms/looped/ there, and this file to tests/. Not collected by `pytest teams/05-architecture`.

Arms (configs/arms/looped/ in the scratch copy): R is dryrun2.yaml, AR attention residuals, IM the loop over the middle half, IL the loop over
the last half, SM SMELT's repeat. The proposed design is to be tested to TSAI's protocol; these tests check that the code
does what the design says, on a small model (8 layers, C 16, 4 experts) in fp32 on the CPU. They say nothing about
whether a looped arm trains better at dry run 2's size.

Equality is bit for bit unless a tolerance is stated. The independent reference forward in this file is a literal
transcription of llama.cpp inkling2-loop.cpp:76-123 and inkling2.cpp:298-442 (and SMELT eqs. 8-9 for SM).
"""
import copy
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import looped_switches_off_model as switches_off_model  # noqa: E402
import train_week2  # noqa: E402
from test_week2_model import fixture  # noqa: E402
from week2 import model as model_module  # noqa: E402
from week2.config import load_runtime, validate  # noqa: E402
from week2.evaluation import exit_nll_by_pass, token_nll  # noqa: E402
from week2.model import GQA, LanguageModel, MoE  # noqa: E402
from week2.optim import build_optimizer  # noqa: E402

N_LAYER, C, RANK = 8, 16, 4
ARMS = {
    "R": {},
    "AR": {"attn_res_block": 2},
    "IM": {"attn_res_block": 2, "layer_loop": {"kind": "inkling", "start": 2, "end": 6, "passes": 3, "gate_rank": RANK}},
    "IL": {"attn_res_block": 2, "layer_loop": {"kind": "inkling", "start": 4, "end": 8, "passes": 3, "gate_rank": RANK}},
    "SM": {"layer_loop": {"kind": "repeat", "start": 2, "end": 6, "passes": 2}},
}
LOOPED = ("IM", "IL", "SM")
MUON = {"name": "muon", "lr": 1e-3, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0, "muon_lr": 0.01}
QKVF = ("q", "k", "v", "ffn")
rng = np.random.default_rng(3)
IDS = torch.tensor(rng.integers(2, 31, (3, 8)))
VALID = torch.ones_like(IDS, dtype=torch.bool)
VALID[2, 6:] = False
TARGETS = torch.roll(IDS, -1, 1).masked_fill(~VALID, -100)


def loop_fixture(arm, **loop_over):
    """tests/test_week2_model.fixture() at 8 layers plus the arm's keys (S = 2; gate_rank 4; the router bias on)."""
    c, rows, lengths = fixture()
    c["model"]["n_layer"] = N_LAYER
    c["model"]["moe"]["bias_gamma"] = 0.001
    c["model"].update(copy.deepcopy(ARMS[arm]))
    if loop_over:
        c["model"]["layer_loop"].update(loop_over)
    return c, rows, lengths


def build(arm, seed=1234, **loop_over):
    c, rows, lengths = loop_fixture(arm, **loop_over)
    torch.manual_seed(seed)
    return LanguageModel(c["model"], rows, lengths)


def loss_of(model, ids=IDS, valid=VALID, targets=TARGETS, passes=None):
    h = model.hidden(ids, valid) if passes is None else model.hidden(ids, valid, passes=passes)
    return F.cross_entropy(model.head(h[valid]).float(), targets[valid], reduction="sum")


def grads(model, **kw):
    model.zero_grad(set_to_none=True)
    loss = loss_of(model, **kw)
    loss.backward()
    return loss.detach(), {n: (None if p.grad is None else p.grad.clone()) for n, p in model.named_parameters()}


def zero_grad_names(g):
    return {n for n, x in g.items() if x is None or not bool(x.ne(0).any())}


def gate_zero_names(model):
    """The gate parameters whose gradient is exactly zero at step 1 with closed gates (G = F = 0): D and the queries."""
    n = len(model.loop_gates)
    return {f"loop_gates.{i}.{c}.{w}" for i in range(n) for c in QKVF for w in ("down.weight", "query")}


def open_everything(model, seed=11):
    """Nonzero depth queries and message queries, and open gates (G, F nonzero)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith("query"):
                p.copy_(torch.randn(p.shape, generator=g) * 0.5)
            if n.endswith(("gain.weight", "forget.weight")):
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)


def new_names(arm):
    return set(build(arm).state_dict()) - set(build("R").state_dict())


# ---- the independent reference forward ---------------------------------------------------------------------------
# Own rms, softmax, gate formula and explicit lists. It uses the model's leaf submodules (attn, moe, n1, n2, norm, head,
# query tensors, gate weights) and must not call forward_ar, forward_scaled, depth_mix, unit_rms or MessageGate.forward.

def r_rms(v, eps):
    return v / torch.sqrt((v * v).mean(-1, keepdim=True) + eps)


def r_mix(w, sources, eps):
    keys = [r_rms(s.float(), eps) for s in sources]
    score = torch.stack([(k * w).sum(-1) for k in keys], -1) / math.sqrt(C)
    alpha = torch.softmax(score, -1)
    return sum(alpha[..., i:i + 1] * keys[i] for i in range(len(keys)))


def r_gate(g, h, m, eps):
    z = torch.cat([r_rms(h, eps), r_rms(m, eps)], -1) @ g.down.weight.t()
    return h - torch.tanh(z @ g.forget.weight.t()) * h + torch.tanh(z @ g.gain.weight.t()) * m


def r_layer(block, l, done, p, S, eps, valid, segments=None, gate=None, msg=None):
    a = p if l == 0 else r_mix(block.attn_res_query, done + [p], eps)
    if gate is None:
        u = block.attn(block.n1(a), segments=segments)
    else:
        xq, xk, xv = (r_gate(gate[c], a, msg[c], eps) for c in ("q", "k", "v"))
        u = block.attn(block.n1(xq), segments=segments, kv=(block.n1(xk), block.n1(xv)))
    if l % S == 0:
        done.append(p)
        p = u.float()
    else:
        p = p + u
    f = r_mix(block.ffn_res_query, done + [p], eps)
    if gate is not None:
        f = r_gate(gate["ffn"], f, msg["ffn"], eps)
    return p + block.moe(block.n2(f), valid)


def reference_forward(model, ids, valid):
    eps, S, loop = model.norm.eps, model.res_block, model.layer_loop
    x = model.embedding(ids)
    if S is None:  # SM: SMELT eqs. 8-9
        a, e, P = loop["start"], loop["end"], loop["passes"]
        for i in range(a):
            x = model.blocks[i](x, valid)
        for _ in range(P):
            for i in range(a, e):
                b = model.blocks[i]
                x = x + b.attn(b.n1(x)) / P
                x = x + b.moe(b.n2(x), valid) / P
        for i in range(e, N_LAYER):
            x = model.blocks[i](x, valid)
        return model.head(model.norm(x))
    a, e, P = (loop["start"], loop["end"], loop["passes"]) if loop else (N_LAYER, N_LAYER, 1)
    done, p = [], x.float()
    for i in range(a):
        p = r_layer(model.blocks[i], i, done, p, S, eps, valid)
    pre_done, pre_p = list(done), p
    for k in range(P):
        if k:
            bank = done[len(pre_done) + 1:] + [p]
            done, p = list(pre_done), pre_p
        for i in range(a, e):
            gate = msg = None
            if k:
                gate = model.loop_gates[i - a]
                msg = {c: r_mix(gate[c].query, bank, eps) for c in QKVF}
            p = r_layer(model.blocks[i], i, done, p, S, eps, valid, None, gate, msg)
    for i in range(e, N_LAYER):
        p = r_layer(model.blocks[i], i, done, p, S, eps, valid)
    return model.head(model.norm(r_mix(model.out_res_query, done + [p], eps)))


# ---- 13.2 config and shapes ---------------------------------------------------------------------------------------

class ConfigTests(unittest.TestCase):
    def test_loop_arm_files_resolve_and_validate(self):
        arms = TEAM / "configs/arms"
        files = sorted((arms / "looped").glob("*.yaml"))
        self.assertEqual(len(files), 4)
        base = load_runtime(arms / "dryrun2.yaml")
        self.assertEqual(validate(base), [])
        self.assertNotIn("attn_res_block", base["model"])
        self.assertNotIn("layer_loop", base["model"])
        seen = {}
        for path in files:
            c = load_runtime(path)
            self.assertEqual(validate(c), [], path.name)
            raw = __import__("yaml").safe_load(path.read_text())
            for key in ("attn_res_block", "layer_loop"):
                self.assertEqual(c["model"].get(key), raw.get("model", {}).get(key), (path.name, key))
            seen[c["intended"]["arm"]] = c["model"]
        self.assertEqual(set(seen), {"looped-AR", "looped-IM", "looped-IL", "looped-SM"})
        self.assertEqual(seen["looped-IM"]["layer_loop"]["gate_rank"], 16)
        self.assertEqual((seen["looped-IM"]["layer_loop"]["start"], seen["looped-IM"]["layer_loop"]["end"]), (2, 6))
        self.assertEqual((seen["looped-IL"]["layer_loop"]["start"], seen["looped-IL"]["layer_loop"]["end"]), (4, 8))
        self.assertEqual(seen["looped-SM"]["layer_loop"], {"kind": "repeat", "start": 2, "end": 6, "passes": 2})
        # Everything else is dry run 2's.
        for model in seen.values():
            rest = {k: v for k, v in model.items() if k not in ("attn_res_block", "layer_loop")}
            self.assertEqual(rest, base["model"])

    def test_unknown_keys_still_fail(self):
        # The loader resolves arms inside the team's tree, so the probe goes in a throwaway folder there.
        with tempfile.TemporaryDirectory(dir=TEAM / "configs/arms") as temp:
            probe = Path(temp) / "probe.yaml"
            probe.write_text("inherit: ../dryrun2.yaml\nintended:\n  arm: probe\nmodel:\n  loop_depth: 2\n")
            with self.assertRaises(ValueError) as caught:
                load_runtime(probe)
            self.assertIn("loop_depth", str(caught.exception))
            probe.write_text("inherit: ../dryrun2.yaml\nintended:\n  arm: probe\nmodel:\n  layer_loop:\n    kind: repeat\n"
                             "    start: 2\n    end: 6\n    passes: 2\n    extra: 1\n")
            self.assertTrue(any("needs exactly" in e for e in validate(load_runtime(probe))))

    def test_validation_messages(self):
        def run(arm, mutate=None, run_over=None, model_over=None):
            c, _, _ = loop_fixture(arm)
            if model_over:
                c["model"].update(copy.deepcopy(model_over))
            if mutate:
                mutate(c)
            if run_over:
                c["run"].update(run_over)
            return validate(c)

        def loop(arm, **over):
            def mutate(c):
                c["model"]["layer_loop"].update(over)
            return mutate

        def drop(key):
            def mutate(c):
                del c["model"]["layer_loop"][key]
            return mutate

        def extra(c):
            c["model"]["layer_loop"]["gate_rank"] = 4

        for arm in ARMS:
            self.assertEqual(run(arm), [], arm)
        n = N_LAYER
        rows = [
            ("AR", None, {"model_over": {"attn_res_block": True}}, "model.attn_res_block must be a whole number of layers in [1, n_layer]"),
            ("AR", None, {"model_over": {"attn_res_block": 0}}, "model.attn_res_block must be a whole number of layers in [1, n_layer]"),
            ("AR", None, {"model_over": {"attn_res_block": n + 1}}, "model.attn_res_block must be a whole number of layers in [1, n_layer]"),
            ("AR", None, {"model_over": {"attn_res_block": "2"}}, "model.attn_res_block must be a whole number of layers in [1, n_layer]"),
            ("SM", None, {"model_over": {"layer_loop": [2, 6]}}, "model.layer_loop must be a mapping"),
            ("IM", loop("IM", kind="loop"), {}, "model.layer_loop.kind must be inkling or repeat"),
            ("IM", drop("gate_rank"), {}, "model.layer_loop kind inkling needs exactly ['end', 'gate_rank', 'kind', 'passes', 'start']"),
            ("SM", extra, {}, "model.layer_loop kind repeat needs exactly ['end', 'kind', 'passes', 'start']"),
            ("SM", loop("SM", start=0), {}, "model.layer_loop needs whole numbers 0 < start < end <= n_layer"),
            ("SM", loop("SM", end=n + 1), {}, "model.layer_loop needs whole numbers 0 < start < end <= n_layer"),
            ("SM", loop("SM", start=6, end=6), {}, "model.layer_loop needs whole numbers 0 < start < end <= n_layer"),
            ("SM", loop("SM", start=True), {}, "model.layer_loop needs whole numbers 0 < start < end <= n_layer"),
            ("SM", loop("SM", passes=1), {}, "model.layer_loop.passes must be a whole number of at least 2"),
            ("SM", loop("SM", passes=True), {}, "model.layer_loop.passes must be a whole number of at least 2"),
            ("IM", None, {"model_over": {"attn_res_block": None}}, None),  # attn_res_block null: refused, see below
            ("IM", loop("IM", start=3, end=7), {}, "model.layer_loop start and end must be multiples of attn_res_block"),
            ("IM", loop("IM", start=2, end=4), {}, "model.layer_loop core must span at least two attention-residual blocks (one block gives the message a single source)"),
            ("IM", loop("IM", gate_rank=0), {}, "model.layer_loop.gate_rank must be a whole number in [1, n_embd]"),
            ("IM", loop("IM", gate_rank=C + 1), {}, "model.layer_loop.gate_rank must be a whole number in [1, n_embd]"),
            ("IM", loop("IM", gate_rank=True), {}, "model.layer_loop.gate_rank must be a whole number in [1, n_embd]"),
            ("SM", None, {"model_over": {"attn_res_block": 2}}, "model.layer_loop kind repeat is SMELT's loop on the plain residual stream; attn_res_block must be off"),
        ]
        for arm, mutate, over, message in rows:
            with self.subTest(arm=arm, message=message):
                errors = run(arm, mutate, **over)
                if message is None:
                    self.assertTrue(errors)
                else:
                    self.assertEqual(errors, [message])
        # inkling without attention residuals
        c, _, _ = loop_fixture("IM")
        del c["model"]["attn_res_block"]
        self.assertEqual(validate(c), ["model.layer_loop kind inkling needs attn_res_block (Inkling 2 loops on attention residuals)"])
        # TST, attn_gate and the aux loss
        tst = {"tst": True, "tst_bag": 2, "tst_frac": 0.3}
        for arm in ("AR", "IM", "SM"):
            with self.subTest(arm=arm, interaction="tst"):
                self.assertEqual(run(arm, run_over=tst), ["attn_res_block or layer_loop with run.tst is not tested; turn one off"])
        gate = {"attn_gate": True, "attn_gate_input": "normalized", "attn_gate_bias": False, "attn_gate_init": "zero"}
        for arm in ("AR", "IM", "SM"):
            with self.subTest(arm=arm, interaction="attn_gate"):
                self.assertEqual(run(arm, model_over=gate), ["attn_res_block or layer_loop with attn_gate is not tested; turn one off"])

        def aux(c):
            c["model"]["moe"]["aux_loss_weight"] = 0.001
        for arm in ("IM", "IL", "SM"):
            with self.subTest(arm=arm, interaction="aux"):
                self.assertEqual(run(arm, aux), ["model.layer_loop with moe.aux_loss_weight is not supported: the aux loss keeps only the last pass"])
        self.assertEqual(run("AR", aux), [])  # AR has no loop, so A5 is fine
        self.assertEqual(run("R", aux), [])

    def test_parameter_counts_per_arm(self):
        base = build("R")
        r_count = base.parameter_count()
        r_names = set(dict(base.named_parameters()))
        core = {"IM": 4, "IL": 4}
        for arm in ("AR", "IM", "IL", "SM"):
            model = build(arm)
            queries = (N_LAYER - 1) + N_LAYER + 1 if arm != "SM" else 0
            gates = core.get(arm, 0) * 4 * (C + RANK * 2 * C + 2 * C * RANK)
            self.assertEqual(model.parameter_count(), r_count + queries * C + gates, arm)
            names = set(dict(model.named_parameters())) - r_names
            for name in names:
                ok = re.fullmatch(r"blocks\.([1-7])\.attn_res_query", name) or re.fullmatch(r"blocks\.[0-7]\.ffn_res_query", name) \
                    or name == "out_res_query" or re.fullmatch(r"loop_gates\.[0-3]\.(q|k|v|ffn)\.(query|down\.weight|gain\.weight|forget\.weight)", name)
                self.assertTrue(ok, name)
            self.assertNotIn("blocks.0.attn_res_query", names)
            shapes = {n: tuple(p.shape) for n, p in model.named_parameters() if n in names}
            for name, shape in shapes.items():
                if name.endswith("down.weight"):
                    self.assertEqual(shape, (RANK, 2 * C))
                elif name.endswith(("gain.weight", "forget.weight")):
                    self.assertEqual(shape, (C, RANK))
                else:
                    self.assertEqual(shape, (C,))
        # The off model has none of them.
        self.assertFalse([n for n in r_names if "res_query" in n or "loop_gates" in n])

    def test_layer_applications_per_arm(self):
        def count(model, **kw):
            calls = {"attn": 0, "moe": 0}
            hooks = []
            for block in model.blocks:
                hooks.append(block.attn.register_forward_hook(lambda *a: calls.__setitem__("attn", calls["attn"] + 1)))
                hooks.append(block.moe.register_forward_hook(lambda *a: calls.__setitem__("moe", calls["moe"] + 1)))
            with torch.no_grad():
                h = model.hidden(IDS, VALID, **kw)
            for hook in hooks:
                hook.remove()
            self.assertEqual(calls["attn"], calls["moe"])
            self.assertEqual(model.head(h).shape, (3, 8, 31))
            return calls["attn"]
        self.assertEqual({a: count(build(a)) for a in ARMS}, {"R": 8, "AR": 8, "IM": 16, "IL": 16, "SM": 12})
        prelude_coda = {"IM": 4, "IL": 4, "SM": 4}   # layers outside the core
        core = {"IM": 4, "IL": 4, "SM": 4}
        for arm in LOOPED:
            model = build(arm)
            for k in range(1, model.layer_loop["passes"] + 1):
                self.assertEqual(count(model, passes=k), prelude_coda[arm] + k * core[arm], (arm, k))
        for arm in ("R", "AR"):
            with self.assertRaises(ValueError):
                build(arm).hidden(IDS, VALID, passes=1)
        with self.assertRaises(ValueError):
            build("IM").hidden(IDS, VALID, passes=0)

    def test_new_parameters_routed_by_shape(self):
        for arm in ARMS:
            model = build(arm)
            opt = build_optimizer(model, MUON)
            owners = {id(p): name for name, o in opt.named for g in o.param_groups for p in g["params"]}
            self.assertEqual(len(owners), sum(1 for _ in model.parameters()), arm)
            for name, p in model.named_parameters():
                self.assertLessEqual(p.ndim, 2, name)
                # TSAI's Muon rule: every 2D matrix on Muon (the gate's D, G, F included), only 1D on AdamW.
                self.assertEqual(owners[id(p)], "muon" if p.ndim == 2 else "adamw", (arm, name))
            all_ids = [id(p) for _, o in opt.named for g in o.param_groups for p in g["params"]]
            self.assertEqual(len(all_ids), len(set(all_ids)))
        model = build("IM")
        opt = build_optimizer(model, MUON)
        muon = {id(p) for p in dict(opt.named)["muon"].param_groups[0]["params"]}
        by_name = dict(model.named_parameters())
        self.assertIn(id(by_name["loop_gates.0.q.gain.weight"]), muon)
        self.assertIn(id(by_name["loop_gates.0.q.down.weight"]), muon)
        self.assertNotIn(id(by_name["loop_gates.0.q.query"]), muon)
        self.assertNotIn(id(by_name["out_res_query"]), muon)


# ---- 13.3 equivalences and gradient coverage ----------------------------------------------------------------------

class EquivalenceTests(unittest.TestCase):
    def test_base_weights_equal_r_at_the_same_seed(self):
        r = build("R").state_dict()
        for arm in ("AR", "IM", "IL", "SM"):
            sd = build(arm).state_dict()
            for key in r:
                self.assertTrue(torch.equal(r[key], sd[key]), (arm, key))

    def test_closed_gates_equal_ar(self):
        ar = build("AR")
        l_ar, g_ar = grads(ar)
        with torch.no_grad():
            logits_ar = ar(IDS, VALID)
        for arm in ("IM", "IL"):
            model = build(arm)
            with torch.no_grad():
                logits = model(IDS, VALID)
            self.assertTrue(torch.equal(logits, logits_ar), arm)
            loss, g = grads(model)
            self.assertTrue(torch.equal(loss, l_ar), arm)
            for name, ref in g_ar.items():
                rel = float((ref - g[name]).abs().max() / ref.abs().max().clamp_min(1e-30))
                self.assertLessEqual(rel, 1e-5, (arm, name))
            with torch.no_grad():
                model.loop_gates[0]["q"].gain.weight[0, 0] = 0.1
                self.assertFalse(torch.equal(model(IDS, VALID), logits_ar), arm)

    def test_one_pass_equals_the_base(self):
        ar = build("AR")
        l_ar, g_ar = grads(ar)
        for arm in ("IM", "IL"):
            model = build(arm)
            with torch.no_grad():
                self.assertTrue(torch.equal(model.hidden(IDS, VALID, passes=1), ar.hidden(IDS, VALID)), arm)
            loss, g = grads(model, passes=1)
            self.assertTrue(torch.equal(loss, l_ar), arm)
            for name, ref in g_ar.items():
                self.assertTrue(torch.equal(ref, g[name]), (arm, name))
        r = build("R")
        l_r, g_r = grads(r)
        sm = build("SM", passes=1)
        loss, g = grads(sm)
        self.assertTrue(torch.equal(loss, l_r))
        for name, ref in g_r.items():
            self.assertTrue(torch.equal(ref, g[name]), name)

    def test_open_gates_match_reference_forward(self):
        for arm in ("AR", "IM", "IL", "SM"):
            model = build(arm)
            open_everything(model)
            with torch.no_grad():
                got, ref = model(IDS, VALID), reference_forward(model, IDS, VALID)
            torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6, msg=lambda m: f"{arm}: {m}")
        # The gates really are open: the reference is not trivially the closed model.
        model = build("IM")
        open_everything(model)
        with torch.no_grad():
            self.assertFalse(torch.allclose(model(IDS, VALID), build("AR")(IDS, VALID), atol=1e-3))

    def test_open_gates_match_reference_with_a_kas_head(self):
        for arm in ("AR", "IM"):
            with tempfile.TemporaryDirectory() as temp:
                c, rows, lengths = switches_off_model.fixture_cfg(TEAM / "harness", "kas", temp)
                c["model"]["n_layer"] = N_LAYER
                c["model"].update(copy.deepcopy(ARMS[arm]))
                torch.manual_seed(1234)
                model = LanguageModel(c["model"], rows, lengths).eval()
                open_everything(model)
                with torch.no_grad():
                    h = model.hidden(IDS, VALID)
                    self.assertEqual(tuple(model.head(h).shape), (3, 8, 31))
                    torch.testing.assert_close(model(IDS, VALID), reference_forward(model, IDS, VALID), rtol=1e-5, atol=1e-6)

    def test_gqa_takes_separate_k_and_v_inputs(self):
        """kv=(xk, xv) feeds K from xk and V from xv, and kv=(x, x) is the ordinary call. The reference forward uses
        GQA as a leaf, so this is the test that GQA itself honours kv."""
        attn = build("IM").blocks[2].attn
        x, xk, xv = (torch.randn(2, 8, C, generator=torch.Generator().manual_seed(s)) for s in (1, 2, 3))
        with torch.no_grad():
            plain = attn(x)
            self.assertTrue(torch.equal(attn(x, kv=(x, x)), plain))
            both = attn(x, kv=(xk, xv))
            self.assertFalse(torch.allclose(both, plain, atol=1e-4))
            self.assertFalse(torch.allclose(attn(x, kv=(xk, x)), plain, atol=1e-4))   # K comes from xk
            self.assertFalse(torch.allclose(attn(x, kv=(x, xv)), plain, atol=1e-4))   # V comes from xv
            # K from xk and V from xv, independently: swapping the sources of K and V gives another result
            self.assertFalse(torch.allclose(attn(x, kv=(xv, xk)), both, atol=1e-4))

    def test_repeat_unrolls_to_a_deeper_r(self):
        sm = build("SM")
        c, rows, lengths = loop_fixture("R")
        c["model"]["n_layer"] = 12
        torch.manual_seed(0)
        deep = LanguageModel(c["model"], rows, lengths)
        order = [0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7]
        with torch.no_grad():
            deep.embedding.load_state_dict(sm.embedding.state_dict())
            deep.norm.load_state_dict(sm.norm.state_dict())
            deep.head.load_state_dict(sm.head.state_dict())
            for j, i in enumerate(order):
                deep.blocks[j].load_state_dict(sm.blocks[i].state_dict())  # copies router_bias too
                if 2 <= j < 10:
                    b = deep.blocks[j]
                    b.attn.o.weight.mul_(0.5)
                    for ex in list(b.moe.experts) + list(b.moe.shared):
                        ex.down.weight.mul_(0.5)
            a, b = sm(IDS, VALID), deep(IDS, VALID)
        # Halving is exact in floating point, so this is expected bit for bit. A platform whose BLAS reorders a sum
        # would need rtol=1e-6 here; none seen so far.
        self.assertTrue(torch.equal(a, b), float((a - b).abs().max()))

    def test_causality_per_arm(self):
        for arm in ARMS:
            model = build(arm)
            open_everything(model)
            changed = IDS.clone()
            changed[:, 4:] = (changed[:, 4:] + 5) % 29 + 2
            with torch.no_grad():
                self.assertTrue(torch.equal(model(IDS, VALID)[:, :4], model(changed, VALID)[:, :4]), arm)

    def test_gradient_coverage_at_init_and_after_one_step(self):
        """TSAI lab rule 6. At init the only parameters without a gradient are the closed gates' D and message queries
        (dL/dz = G^T(.) + F^T(.) = 0 when G = F = 0); after one Muon step nothing is missing."""
        r_zero = zero_grad_names(grads(build("R"))[1])
        self.assertEqual(r_zero, set())
        for arm in ARMS:
            model = build(arm)
            _, g = grads(model)
            expected = r_zero | (gate_zero_names(model) if arm in ("IM", "IL") else set())
            self.assertEqual(zero_grad_names(g), expected, arm)
            opt = build_optimizer(model, MUON)
            opt.step()
            _, g1 = grads(model)
            self.assertEqual(zero_grad_names(g1), set(), arm)
            # Muon momentum exists for every matrix that got a gradient; D's buffer is created at step 2, not before.
            if arm in ("IM", "IL"):
                muon = dict(opt.named)["muon"]
                names = {id(p): n for n, p in model.named_parameters()}
                with_buffer = {names[id(p)] for p in muon.state if "buf" in muon.state[p]}
                self.assertTrue(any(n.endswith("gain.weight") for n in with_buffer))
                self.assertFalse(any(n.endswith("down.weight") and n.startswith("loop_gates") for n in with_buffer))

    def test_gates_run_in_fp32_under_autocast(self):
        model = build("IM")
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out, alpha = model_module.depth_mix(torch.zeros(C), torch.randn(1, 2, 3, C))
            gated = model.loop_gates[0]["q"](torch.randn(1, 2, C), torch.randn(1, 2, C))
        self.assertEqual((out.dtype, alpha.dtype, gated.dtype), (torch.float32,) * 3)
        # The partial block after a block boundary stays fp32: attention returns bf16 under autocast, and the layer
        # must widen it. Every state the layer mixes (unit_rms) must be fp32, and so is the layer's output.
        seen = []
        real = model_module.unit_rms

        def spy(x, eps):
            seen.append(x.dtype)
            return real(x, eps)

        block = model.blocks[2]
        p = torch.randn(1, 8, C)
        keys = [real(torch.randn(1, 8, C), 1e-6)]
        with torch.autocast("cpu", dtype=torch.bfloat16), patch.object(model_module, "unit_rms", spy):
            with torch.no_grad():
                out = block.forward_ar(p, keys, torch.ones(1, 8, dtype=torch.bool), None, 2, 2)
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(seen and all(d == torch.float32 for d in seen), seen)


# ---- 13.4 router bias and telemetry -------------------------------------------------------------------------------

class TelemetryTests(unittest.TestCase):
    def forward_train(self, model):
        model.train()
        model.clear_router_bias_load()
        return loss_of(model)

    def test_router_bias_counts_every_pass_and_updates_once(self):
        n_valid, top_k = int(VALID.sum()), 2
        for arm in ("IM", "SM"):
            model = build(arm)
            loop = model.layer_loop
            before = [b.moe.router_bias.clone() for b in model.blocks]
            self.forward_train(model)
            for i, block in enumerate(model.blocks):
                passes = loop["passes"] if loop["start"] <= i < loop["end"] else 1
                self.assertEqual(int(block.moe._balance_load.sum()), passes * n_valid * top_k, (arm, i))
            model.update_router_bias()
            gamma = 0.001
            for b, was in zip(model.blocks, before):
                moved = (b.moe.router_bias - was).abs()
                self.assertTrue(bool(((moved == 0) | torch.isclose(moved, torch.tensor(gamma))).all()), arm)

    def test_expert_load_pooled_equals_sum_over_passes(self):
        n_valid, top_k = int(VALID.sum()), 2
        for arm in LOOPED:
            model = build(arm)
            loop = model.layer_loop
            model.train()
            model.start_expert_load()
            model.start_loop_stats()
            loss_of(model)
            pooled = model.finish_expert_load()
            stats = model.finish_loop_stats()
            for i in range(loop["start"], loop["end"]):
                by_pass = stats[f"expert_load_by_pass/{i}"]
                self.assertEqual(len(by_pass), loop["passes"])
                self.assertEqual(pooled[i], [sum(col) for col in zip(*by_pass)], (arm, i))
                for row in by_pass:
                    self.assertEqual(sum(row), n_valid * top_k)
            for i in range(N_LAYER):
                if not loop["start"] <= i < loop["end"]:
                    self.assertEqual(sum(pooled[i]), n_valid * top_k)
            for block in model.blocks:
                self.assertIsNone(block.moe.expert_load)
                self.assertIsNone(block.moe.expert_load_by_pass)
            self.assertIsNone(model.finish_loop_stats())

    def expected_loop_keys(self, model):
        keys = set()
        res, loop = model.res_block, model.layer_loop
        if res is not None:
            keys |= {f"res_alpha/attn/{i}" for i in range(1, N_LAYER)} | {f"res_alpha/ffn/{i}" for i in range(N_LAYER)}
            keys.add("res_alpha/out")
        if loop is not None:
            keys |= {f"pass_rms/{k}" for k in range(loop["passes"])}
            keys |= {f"expert_load_by_pass/{i}" for i in range(loop["start"], loop["end"])}
            if loop["kind"] == "inkling":
                for i in range(loop["start"], loop["end"]):
                    keys |= {f"gain_abs/{i}/{c}" for c in QKVF} | {f"forget/{i}/{c}" for c in QKVF}
        return keys

    def test_loop_stats_and_probe_leave_training_state_alone(self):
        windows = [(list(map(int, IDS[i, :7])), list(map(int, IDS[i, 1:8])), [1] * 7) for i in range(3)]

        class Windows:
            def __init__(self):
                self.windows = windows

            def batch(self, indices, device):
                rows = [self.windows[int(i)] for i in indices]
                x = torch.tensor([r[0] + [1] for r in rows])
                y = torch.tensor([r[1] + [-100] for r in rows])
                return x, y, torch.zeros_like(x)

        for arm in ARMS:
            model = build(arm)
            model.train()
            model.start_expert_load()
            model.start_loop_stats()
            loss_of(model)
            model.finish_expert_load()
            stats = model.finish_loop_stats()
            if arm == "R":
                self.assertIsNone(stats)
                continue
            self.assertEqual(set(stats), self.expected_loop_keys(model), arm)
            for key, value in stats.items():
                if key.startswith(("gain_abs/", "forget/")):
                    self.assertEqual(value, 0.0, (arm, key))   # closed at init
                if not key.startswith("expert_load_by_pass/"):
                    self.assertTrue(np.isfinite(np.asarray(value)).all(), (arm, key))
            if model.layer_loop is None:
                continue
            # the probe
            model.train()
            model.clear_router_bias_load()
            model.start_expert_load()
            bias = [b.moe.router_bias.clone() for b in model.blocks]
            ds = Windows()
            from contextlib import nullcontext
            out = exit_nll_by_pass(model, ds, torch.device("cpu"), nullcontext)
            self.assertEqual(len(out), model.layer_loop["passes"])
            self.assertTrue(all(math.isfinite(v) for v in out))
            x, y, _ = ds.batch(range(3), "cpu")
            valid = y != -100
            model.eval()
            with torch.no_grad():
                full = float(token_nll(model.head(model.hidden(x, valid)[valid]), y[valid]).mean())
            model.train()
            self.assertAlmostEqual(out[-1], full, places=6)
            self.assertTrue(model.training)
            for b, was in zip(model.blocks, bias):
                self.assertTrue(torch.equal(b.moe.router_bias, was))
                self.assertIsNone(b.moe._balance_load)
                self.assertEqual(int(b.moe.expert_load.sum()), 0)
            eval_mode = build(arm).eval()
            exit_nll_by_pass(eval_mode, ds, torch.device("cpu"), nullcontext)
            self.assertFalse(eval_mode.training)

    def test_trainer_smoke_rows_per_arm(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                rows = run_trainer(arm, steps=3, args=["--expert-load-every", "1"])
                steps = [r for r in rows if r["step"] >= 1]
                self.assertEqual(len(steps), 3)
                for row in steps:
                    self.assertEqual(len(row["expert_load"]), N_LAYER)
                    if arm == "R":
                        self.assertNotIn("loop", row)
                    else:
                        probe = build(arm)
                        probe.start_loop_stats()
                        self.assertEqual(set(row["loop"]), self.expected_loop_keys(probe), (arm, row["step"]))
                        for key, value in row["loop"].items():
                            self.assertTrue(np.isfinite(np.asarray(value, dtype=float)).all(), (arm, key))
                    if row["step"] < 3:
                        self.assertNotIn("loop_exit_nll", row)
                last = steps[-1]
                self.assertIn("val/bpb", last)
                if arm in LOOPED:
                    passes = ARMS[arm]["layer_loop"]["passes"]
                    self.assertEqual(len(last["loop_exit_nll"]), passes)
                    self.assertTrue(all(math.isfinite(v) for v in last["loop_exit_nll"]))
                else:
                    self.assertNotIn("loop_exit_nll", last)
                if arm in ("IM", "IL"):
                    # step 1 is taken with closed gates, so gain is exactly 0 in its row; later rows may differ
                    self.assertTrue(all(v == 0.0 for k, v in steps[0]["loop"].items() if k.startswith(("gain_abs/", "forget/"))))


def run_trainer(arm, steps=3, args=(), cfg_edit=None, out=None):
    """The real trainer in smoke mode on the arm's 8-layer fixture; returns the metrics rows."""
    c, rows, _ = loop_fixture(arm)
    c["optim"].update(name="muon", muon_lr=0.01)
    c["model"]["ke_max_pos"] = rows.shape[1]
    c["model"].update(mtp=False, mtp_weight=0.0)
    if cfg_edit:
        cfg_edit(c)
    artifacts = SimpleNamespace(
        bytes=rows, lengths=np.ones(len(rows), dtype=np.int16), pos_dim=rows.shape[1], bos_id=0, pad_id=1,
        encode=lambda text: [ord(ch) - ord("a") + 2 for ch in text], identity=lambda: {}, normalize_input=False,
    )
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        (root / "train.jsonl").write_text('{"text":"abcabca"}\n{"text":"cabba"}\n{"text":"aabbcc"}\n', encoding="utf8")
        (root / "val.jsonl").write_text('{"text":"bbbb"}\n{"text":"abab"}\n', encoding="utf8")
        dest = out or root / "out"
        argv = ["train_week2.py", "--config", "fixture.yaml", "--tokenizer", "fixture.json", "--byte-table", "fixture.npz",
                "--train-data", str(root / "train.jsonl"), "--heldout-data", str(root / "val.jsonl"), "--smoke",
                "--smoke-steps", str(steps), "--smoke-batch-size", "2", "--seed", "1234", "--out", str(dest), *args]
        with patch.object(sys, "argv", argv), patch.object(train_week2, "load_runtime", return_value=c), \
                patch.object(train_week2, "Artifacts", return_value=artifacts):
            train_week2.main()
        return [json.loads(line) for line in (Path(dest) / "metrics.jsonl").read_text(encoding="utf8").splitlines()]


# ---- 13.5 packed rows ---------------------------------------------------------------------------------------------

class PackedRowTests(unittest.TestCase):
    def test_packed_rows_do_not_leak_across_documents(self):
        for impl in ("eager", "sdpa"):
            for arm in ("AR", "IM", "IL", "SM"):
                c, rows, lengths = loop_fixture(arm)
                c["model"]["attn_impl"] = impl
                torch.manual_seed(1234)
                model = LanguageModel(c["model"], rows, lengths).eval()
                open_everything(model)
                row = torch.tensor([[5, 6, 7, 8, 9, 10, 11]])
                doc = torch.tensor([[0, 0, 0, 1, 1, 1, 1]])
                pos = torch.tensor([[0, 1, 2, 0, 1, 2, 3]])
                valid = torch.ones_like(row, dtype=torch.bool)
                changed = row.clone()
                changed[0, :3] = torch.tensor([20, 21, 22])
                with torch.no_grad():
                    packed = model.head(model.hidden(row, valid, (doc, pos)))[:, 3:]
                    alone = model.head(model.hidden(row[:, 3:], valid[:, 3:]))
                    packed2 = model.head(model.hidden(changed, valid, (doc, pos)))[:, 3:]
                torch.testing.assert_close(packed, alone, rtol=1e-5, atol=1e-6, msg=lambda m: f"{impl} {arm}: {m}")
                self.assertTrue(torch.equal(packed, packed2), (impl, arm))


# ---- 13.6 checkpoints (state_dict strictness; the Team 7 resume tests are in test_looped_resume.py) ---------------------

class StateDictTests(unittest.TestCase):
    def test_loop_state_dict_is_strict(self):
        for arm in ("AR", "IM", "IL", "SM"):
            looped, plain = build(arm), build("R")
            if arm == "SM":
                # SM adds no parameters: it loads either way, by design (the loop is a forward-pass choice).
                plain.load_state_dict(looped.state_dict(), strict=True)
                looped.load_state_dict(plain.state_dict(), strict=True)
                continue
            with self.assertRaises(RuntimeError):
                plain.load_state_dict(looped.state_dict(), strict=True)
            with self.assertRaises(RuntimeError):
                looped.load_state_dict(plain.state_dict(), strict=True)
        with self.assertRaises(RuntimeError):
            build("IM").load_state_dict(build("AR").state_dict(), strict=True)

    def test_new_parameters_exist_only_with_a_switch_on(self):
        self.assertEqual(new_names("SM"), set())
        self.assertEqual(len(new_names("AR")), (N_LAYER - 1) + N_LAYER + 1)
        self.assertEqual(len(new_names("IM")), len(new_names("AR")) + 4 * 4 * 4)


if __name__ == "__main__":
    unittest.main()
