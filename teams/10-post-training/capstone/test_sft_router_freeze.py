"""Frozen routers under `--method full` and the G5 routing pre-hook (capstone/sft_g5.py, rl-loop/routing.py).

(a) `full` re-enabled every parameter, so it silently trained the MoE routers the adapter froze, while LoRA and DT kept
    them frozen, and its frozen-weight checksum was skipped. Now `full` keeps them frozen unless `--train-router`, and
    both the router checksum and the frozen-weight SHA-256 are checked after real optimizer steps.
(b) Team 5's MoE.forward calls its router weight functionally, so routing.record's hook on a router module never fired
    on it. routing.g5_gates recomputes the gates in a pre-hook on the MoE; it must equal what MoE.forward used, exactly.

Tiny CPU models of Team 5's real classes (this checkout's harness). The end-to-end tests run the real sft_g5.run on a
G10 stand-in run folder named by G10_STANDIN_ADAPTER (an adapter yaml, e.g. the rehearsal's b_small) and skip without it.

    python -m pytest capstone/test_sft_router_freeze.py -q
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
HERE = Path(__file__).resolve().parent
TEAMS = HERE.parents[1]
H5 = TEAMS / "05-architecture" / "harness"
sys.path[:0] = [str(HERE), str(TEAMS / "10-post-training" / "rl-loop"), str(H5)]
import hybrid_optim as ho  # noqa: E402
import mismatch_g5  # noqa: E402
import sft_g5  # noqa: E402
from sft_g5 import bench  # noqa: E402
from week2 import config as C  # noqa: E402
from week2.model import LanguageModel, MoE  # noqa: E402

import router as g10_router  # noqa: E402
import routing  # noqa: E402

parametrize = pytest.mark.parametrize
skipif = pytest.mark.skipif
F = torch.nn.functional
HAS_BIAS = "router_bias" in dict(MoE({"n_embd": 4, "moe": {"ffn_hidden": 4, "top_k": 1, "num_experts": 2, "num_shared": 0,
                                                             "bias": False}}).named_buffers())
# A G10 stand-in run folder of Team 5's model, named by its adapter yaml (e.g. the rehearsal's b_small). The adapter pins
# the Team 5 code the run was trained with and refuses a different `week2` in the same process, so the real-model checks
# run in a fresh subprocess (the sft_g5 ones through its CLI).
STANDIN = os.environ.get("G10_STANDIN_ADAPTER")
needs_standin = skipif(not (STANDIN and Path(STANDIN).is_file()),
                       reason="set G10_STANDIN_ADAPTER to a G10 adapter yaml (run_folder mode, e.g. rehearsal b_small)")
IDS = torch.randint(0, 256, (2, 16), generator=torch.Generator().manual_seed(5))
VALID = torch.ones_like(IDS, dtype=torch.bool)
PADDED = torch.tensor([[True] * 16, [True] * 11 + [False] * 5])


def _make(gamma: float = 0.0, layers: int = 2):
    m = copy.deepcopy(C.load_runtime(str(TEAMS / "05-architecture" / "configs" / "arms" / "t2.yaml"))["model"])
    m.update(vocab_size=256, block_size=32, n_layer=layers, n_head=2, n_kv_head=1, n_embd=64)
    m["moe"] = dict(m["moe"], num_experts=4, top_k=2, num_shared=1, ffn_hidden=32, bias_gamma=gamma)
    rows = torch.randint(0, 255, (256, 32), generator=torch.Generator().manual_seed(1)).to(torch.uint8)
    lengths = torch.randint(1, 5, (256,), generator=torch.Generator().manual_seed(2))
    torch.manual_seed(0)
    lm = LanguageModel(m, rows, lengths)
    g10_router.freeze_router(lm)  # as team5_adapter.build leaves it: routers frozen, everything else trainable
    return lm


def _bias(lm, value: float = 0.3):
    with torch.no_grad():
        for n, b in lm.named_buffers():
            if n.endswith("router_bias"):
                b.zero_()
                b[0], b[1] = value, -value
    return lm


def _steps(lm, n: int = 3, wd: float = 0.1):
    """n AdamW steps through hybrid_optim exactly as sft_g5.run builds it (weight decay on, to catch decay on routers)."""
    opt = ho.build_optimizer(lm.named_parameters(), kind="adamw", lr=1e-2, wd=wd, betas=(0.9, 0.95), eps=1e-8)
    gen = torch.Generator().manual_seed(3)
    lm.train()
    for _ in range(n):
        ids = torch.randint(0, 256, (2, 16), generator=gen)
        logits = lm(ids, torch.ones_like(ids, dtype=torch.bool))
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    lm.eval()


# ---------------------------------------------------------------- (a) full keeps the router frozen


def test_full_keeps_routers_frozen_by_default_and_checksums_hold_after_optimizer_steps():
    lm = _make()
    n_router = sum(p.numel() for _, p in g10_router.router_params(lm))
    info = sft_g5.apply_method(lm, "full", types.SimpleNamespace(train_router=False))
    assert info["train_router"] is False
    assert info["frozen_router_params"] == [f"blocks.{i}.moe.router.weight" for i in range(2)]
    assert info["trainable"] == sum(p.numel() for p in lm.parameters()) - n_router
    g10_router.assert_router_frozen(lm)
    assert all(p.requires_grad for n, p in lm.named_parameters() if ".moe.router." not in n)
    r0, f0 = g10_router.router_checksum(lm), bench.frozen_sha256(lm)
    q0 = lm.blocks[0].attn.q.weight.detach().clone()
    _steps(lm)
    assert not torch.equal(q0, lm.blocks[0].attn.q.weight)  # full FT really trained the rest
    assert g10_router.router_checksum(lm) == r0
    assert bench.frozen_sha256(lm) == f0  # the check sft_g5 now runs for full (routers + every buffer)


def test_callers_without_the_flag_get_the_frozen_router():
    """dt/run_lab5_dt_study.py and dt/bench_gpu_muon_recompute.py pass namespaces without train_router."""
    lm = _make()
    info = sft_g5.apply_method(lm, "full", types.SimpleNamespace(seed=1))
    assert info["train_router"] is False and len(info["frozen_router_params"]) == 2
    g10_router.assert_router_frozen(lm)


def test_full_train_router_trains_routers_and_says_so():
    lm = _make()
    info = sft_g5.apply_method(lm, "full", types.SimpleNamespace(train_router=True))
    assert info["train_router"] is True and info["frozen_router_params"] == []
    assert info["trainable"] == sum(p.numel() for p in lm.parameters())
    r0 = g10_router.router_checksum(lm)
    _steps(lm)
    assert g10_router.router_checksum(lm) != r0
    with pytest.raises(AssertionError, match="router weights are trainable"):
        g10_router.assert_router_frozen(lm)


def test_frozen_sha256_catches_a_router_change_under_full():
    lm = _make()
    sft_g5.apply_method(lm, "full", types.SimpleNamespace(train_router=False))
    f0 = bench.frozen_sha256(lm)
    with torch.no_grad():
        lm.blocks[1].moe.router.weight[0, 0] += 1e-3
    assert bench.frozen_sha256(lm) != f0


def test_cli_flags_default_off_and_parse():
    base = ["--adapter-config", "a.yaml", "--train", "t.jsonl", "--eval", "e.jsonl", "--method", "full", "--out", "o"]
    a = sft_g5.parse_args(base)
    assert a.train_router is False and a.log_routing is False and a.routing_rows == 8
    a = sft_g5.parse_args(base + ["--train-router", "--log-routing", "--routing-rows", "3"])
    assert a.train_router is True and a.log_routing is True and a.routing_rows == 3


# ---------------------------------------------------------------- (b) routing pre-hook == MoE.forward


def _forward_gates_via_topk_spy(lm, ids, valid, monkeypatch):
    """Ground truth from inside MoE.forward (gamma 0 branch): the (values, indices) its own `scores.topk(k)` returned,
    renormalised and scattered as forward does, padding rows zero. Only topk calls made inside MoE.forward count."""
    seen, inside = [], [False]
    orig = torch.Tensor.topk

    def spy(self, *a, **k):
        out = orig(self, *a, **k)
        if inside[0]:
            seen.append((self.detach().clone(), out.values.detach().clone(), out.indices.detach().clone()))
        return out

    def enter(*_):
        inside[0] = True

    def leave(*_):
        inside[0] = False

    monkeypatch.setattr(torch.Tensor, "topk", spy)
    moes = routing.g5_moe_modules(lm)
    hs = [m.register_forward_pre_hook(enter) for m in moes] + [m.register_forward_hook(leave) for m in moes]
    try:
        with torch.no_grad():
            lm(ids, valid)
    finally:
        for h in hs:
            h.remove()
        monkeypatch.undo()
    assert len(seen) == len(moes)  # one topk per MoE call, the gate choice
    active = valid.reshape(-1)
    return [torch.zeros_like(s).scatter(-1, i, v / v.sum(-1, keepdim=True)) * active[:, None] for s, v, i in seen]


def _record(lm, ids, valid):
    with torch.no_grad(), routing.record(lm) as store:
        lm(ids, valid)
    return store


@parametrize("valid", [VALID, PADDED], ids=["full_rows", "right_padded"])
def test_prehook_gates_equal_moe_forward_topk_exactly(valid, monkeypatch):
    lm = _make(gamma=0.0)
    lm.eval()
    got = _record(lm, IDS, valid)
    want = _forward_gates_via_topk_spy(lm, IDS, valid, monkeypatch)
    assert len(got) == len(want) == 2
    for g, w in zip(got, want):
        assert g.dtype == torch.float32 and g.shape == (IDS.numel(), 4)
        assert float((g - w).abs().max()) == 0.0


def _moe_output_from_gates(mod, x, valid, gate_dense):
    """MoE.forward's own combine (this checkout's batched fast path) with given dense gates."""
    flat = x.reshape(-1, x.shape[-1])
    active = valid.reshape(-1)
    Wg = torch.stack([e.gate.weight for e in mod.experts])
    Wu = torch.stack([e.up.weight for e in mod.experts])
    Wd = torch.stack([e.down.weight for e in mod.experts])
    hg = torch.einsum("td,ehd->teh", flat, Wg)
    hu = torch.einsum("td,ehd->teh", flat, Wu)
    y = torch.einsum("teh,edh->ted", F.silu(hg) * hu, Wd)
    out = torch.einsum("te,ted->td", gate_dense.float(), y.float()).to(flat.dtype)
    for expert in mod.shared:
        out = out + expert(flat) * active[:, None]
    return out.reshape(x.shape)


@parametrize("gamma", [0.0, pytest.param(0.01, marks=skipif(not HAS_BIAS, reason="harness predates router_bias"))])
@parametrize("valid", [VALID, PADDED], ids=["full_rows", "right_padded"])
def test_prehook_gates_rebuild_the_moe_output_bit_for_bit(gamma, valid):
    """Both branches of MoE.forward (plain top-k; loss-free balancer with a bias that changes the chosen set): the MoE's
    real output equals its combine run on the captured gates, max abs diff 0.0."""
    lm = _make(gamma=gamma)
    if gamma:
        _bias(lm)
    lm.eval()
    seen = []
    hs = [m.register_forward_pre_hook(lambda mod, a: seen.append((mod, a[0].detach().clone(), a[1])))
          for m in routing.g5_moe_modules(lm)]
    outs = []
    hs += [m.register_forward_hook(lambda mod, a, o: outs.append(o.detach().clone())) for m in routing.g5_moe_modules(lm)]
    try:
        store = _record(lm, IDS, valid)
    finally:
        for h in hs:
            h.remove()
    assert len(store) == len(seen) == len(outs) == 2
    with torch.no_grad():
        for (mod, x, v), out, dense in zip(seen, outs, store):
            assert float((_moe_output_from_gates(mod, x, v, dense) - out).abs().max()) == 0.0
    if gamma:  # the bias really moved the expert choice, so the biased branch was exercised
        plain = [routing.g5_gates(types.SimpleNamespace(router=m.router, topk=m.topk), x, v)
                 for (m, x, v) in seen]
        assert any(bool(((p > 0) != (d > 0)).any()) for p, d in zip(plain, store))


def test_prehook_sets_agree_with_mismatch_g5_recorder_and_hooks_are_removed():
    lm = _make(gamma=0.01 if HAS_BIAS else 0.0)
    if HAS_BIAS:
        _bias(lm)
    lm.eval()
    rec = mismatch_g5.RouteRecorder(lm, MoE)
    try:
        rec.start()
        store = _record(lm, IDS, VALID)
        sets = rec.stop()
    finally:
        rec.close()
    for dense, s in zip(store, sets):
        assert torch.equal(dense.topk(2, -1).indices.sort(-1).values, s.reshape(-1, 2))
    assert all(not m._forward_pre_hooks for m in routing.g5_moe_modules(lm))


def test_stack_layers_joins_several_forwards_in_layer_order():
    lm = _make(layers=3)
    lm.eval()
    with torch.no_grad(), routing.record(lm) as store:
        lm(IDS[:1], VALID[:1])
        lm(IDS, VALID)
    w = routing.stack_layers(store, 3)
    assert w.shape == (3, 16 + 32, 4)
    assert torch.equal(w[1, :16], store[1]) and torch.equal(w[1, 16:], store[4])
    with pytest.raises(ValueError):
        routing.stack_layers(store, 4)


def test_routing_probe_drops_padding_and_is_unchanged_without_training():
    lm = _make()
    rows = [{"id": f"r{i}", "input_ids": list(range(1, n + 1)), "loss_mask": [0] * n} for i, n in enumerate((5, 9, 12))]
    w = sft_g5.routing_probe(lm, rows, "cpu", micro_tokens=24)
    assert w.shape == (2, 5 + 9 + 12, 4)
    assert bool((w.sum(-1) - 1).abs().max() < 1e-6)  # every kept row is a real token (gates sum to 1)
    assert routing.routing_shift(w, sft_g5.routing_probe(lm, rows, "cpu", 24))["any_layer_set_flip"] == 0.0


# ---------------------------------------------------------------- shift metrics vs hand-built ground truth


def test_shift_metrics_match_hand_computed_values():
    # L=2, N=2, E=4. Layer 0: token 0 moves 0.4 of its mass from expert 1 to 2 (set changes); token 1 unchanged.
    a = torch.tensor([[[0.6, 0.4, 0, 0], [0, 0, 0.5, 0.5]], [[0.7, 0.3, 0, 0], [0, 0.9, 0.1, 0]]])
    b = torch.tensor([[[0.6, 0, 0.4, 0], [0, 0, 0.5, 0.5]], [[0.3, 0.7, 0, 0], [0, 0.9, 0.1, 0]]])
    assert routing.set_flip(a, b).tolist() == [0.5, 0.0]  # layer 1 swaps weights inside the same set
    assert routing.soft_tv(a, b).tolist() == pytest.approx([0.4 / 2, 0.4 / 2])  # layer 1: |0.4|+|0.4| /2 on one token
    # loads: a L0 = [1,1,1,1]/4, b L0 = [1,0,2,1]/4 -> TV 0.25; L1 sets identical -> 0
    assert routing.load_tv(a, b).tolist() == pytest.approx([0.25, 0.0])
    s = routing.routing_shift(a, b)
    assert s["any_layer_set_flip"] == 0.5 and s["tokens"] == 2 and s["layers"] == 2 and s["experts"] == 4
    assert s["load_ratio_before"] == [1.0, pytest.approx(2.0)] and s["load_ratio_after"][0] == pytest.approx(2.0)
    # agree with the module's existing per-layer flip list and whole-model mass_shift
    assert routing.flip_rate(a, b)[1] == [round(x, 4) for x in s["set_flip"]]
    assert float(routing.soft_tv(a, b).mean()) == pytest.approx(routing.mass_shift(a, b))
    z = routing.routing_shift(a, a)
    assert z["set_flip"] == z["soft_tv"] == z["load_tv"] == [0.0, 0.0] and z["any_layer_set_flip"] == 0.0


# ---------------------------------------------------------------- real model (subprocess) on a stand-in run folder


def _py(args: list[str], tmp_path) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, *args], cwd=str(TEAMS / "10-post-training"), env=env, capture_output=True,
                       text=True, timeout=900)
    (tmp_path / "subprocess.log").write_text(r.stdout + "\n" + r.stderr)
    return r


def _standin_args(tmp_path):
    import yaml  # noqa: PLC0415
    import sft_rows  # noqa: PLC0415
    cfg = yaml.safe_load(Path(STANDIN).read_text())
    rt = sft_rows.Retok(Path(cfg["tokenizer"]["path"]), Path(cfg["ke2"]["table"]))
    rows = []
    for i in range(10):  # test fixtures only: not training data
        text = sft_g5.render.render([{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i} b"}])
        row, why = rt.row({"id": f"t/{i}", "text": text, "train_spans": rt.convert.train_spans(text)})
        assert why == "ok"
        row["split"] = "train" if i < 6 else "eval"
        rows.append(row)
    tr, ev = tmp_path / "train.jsonl", tmp_path / "eval.jsonl"
    tr.write_text("".join(json.dumps(r) + "\n" for r in rows if r["split"] == "train"))
    ev.write_text("".join(json.dumps(r) + "\n" for r in rows if r["split"] == "eval"))
    return ["capstone/sft_g5.py", "--adapter-config", STANDIN, "--train", str(tr), "--eval", str(ev), "--steps", "2",
            "--batch", "3", "--device", "cpu", "--gen-limit", "1", "--gen-max-new", "2", "--no-before", "--wd", "0.1"]


@needs_standin
def test_real_full_run_keeps_router_frozen_and_logs_routing(tmp_path):
    common = _standin_args(tmp_path)
    r = _py(common + ["--method", "full", "--log-routing", "--routing-rows", "3", "--out", str(tmp_path / "full")], tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    rep = json.loads((tmp_path / "full" / "sft_report.json").read_text())
    assert rep["method"]["train_router"] is False and len(rep["method"]["frozen_router_params"]) > 0
    rw = rep["router_weights"]
    assert rw["frozen"] and rw["unchanged"] and rw["pass"] and rw["before"] == rw["after"]
    assert rep["frozen_weights_unchanged"]["pass"]  # now checked for full
    assert rep["router_bias_unchanged"]["pass"]
    assert rep["writeback_step1"]["pass"] and rep["reload_parity"]["pass"]
    assert rep["args"]["train_router"] == "False" and rep["args"]["log_routing"] == "True"
    rs = rep["routing_shift"]
    n_layers = len(rep["method"]["frozen_router_params"])
    assert rs["probe_rows"] == 3 and rs["layers"] == n_layers and rs["tokens"] > 0 and rs["router_frozen"]
    assert len(rs["set_flip"]) == len(rs["soft_tv"]) == len(rs["load_tv"]) == n_layers

    r = _py(common + ["--method", "full", "--train-router", "--out", str(tmp_path / "tr")], tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    rep = json.loads((tmp_path / "tr" / "sft_report.json").read_text())
    assert "routing_shift" not in rep  # --log-routing off by default
    rw = rep["router_weights"]
    assert rep["method"]["train_router"] is True and not rw["frozen"] and not rw["unchanged"] and rw["pass"]
    assert "frozen_weights_unchanged" not in rep  # every weight trains: nothing frozen to hash


@needs_standin
def test_real_run_refuses_train_router_outside_full(tmp_path):
    r = _py(_standin_args(tmp_path) + ["--method", "lora", "--train-router", "--out", str(tmp_path / "x")], tmp_path)
    assert r.returncode != 0 and "--method full only" in r.stderr


_PREHOOK_CHECK = r"""
import json, sys, torch
sys.path.insert(0, "rl-loop")
import routing, team5_adapter as ta
lm = ta.build(sys.argv[1], device="cpu").require_bundle().model.eval()
ids = torch.randint(0, 1000, (2, 24), generator=torch.Generator().manual_seed(7))
valid = torch.ones_like(ids, dtype=torch.bool); valid[1, 17:] = False
moes = routing.g5_moe_modules(lm)
gammas = sorted({float(getattr(m, "balance_gamma", 0.0) or 0.0) for m in moes})
with torch.no_grad(), routing.record(lm) as got:
    lm(ids, valid)
seen, inside, orig = [], [False], torch.Tensor.topk
def spy(self, *a, **k):
    out = orig(self, *a, **k)
    if inside[0]:
        seen.append((out.values.clone(), out.indices.clone()))
    return out
def enter(*_): inside[0] = True
def leave(*_): inside[0] = False
hs = [m.register_forward_pre_hook(enter) for m in moes] + [m.register_forward_hook(leave) for m in moes]
torch.Tensor.topk = spy
try:
    with torch.no_grad():
        lm(ids, valid)
finally:
    torch.Tensor.topk = orig
    for h in hs: h.remove()
act = valid.reshape(-1)[:, None]
want = [torch.zeros(v.shape[0], len(m.experts)).scatter(-1, i, v / v.sum(-1, keepdim=True)) * act
        for (v, i), m in zip(seen, moes)]
print(json.dumps({"layers": len(moes), "captured": len(got), "topk_calls": len(seen), "gammas": gammas,
                  "max_abs_diff": max(float((g - w).abs().max()) for g, w in zip(got, want)),
                  "hooks_left": sum(len(m._forward_pre_hooks) for m in moes)}))
"""


@needs_standin
def test_real_standin_prehook_matches_its_moe_forward(tmp_path):
    """The stand-in's own (pinned) Team 5 model.py and real weights: the pre-hook gates equal forward's own topk output,
    renormalised and scattered, padding rows zero; max abs diff 0.0 over every layer."""
    r = _py(["-c", _PREHOOK_CHECK, STANDIN], tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.loads(r.stdout.strip().splitlines()[-1])
    if res["gammas"] != [0.0]:
        pytest.skip("stand-in uses the loss-free balancer; forward's topk then reads biased scores")
    assert res["layers"] == res["captured"] == res["topk_calls"] > 0
    assert res["max_abs_diff"] == 0.0 and res["hooks_left"] == 0
