"""Tests for batched Muon zero-grad guard, zero-state Muon controls, and routed-only SFT scoping.

    python -m pytest capstone/test_muon_routed_controls.py -q -s
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

HERE = Path(__file__).resolve().parent
TEAM10 = HERE.parent
TEAM5 = TEAM10.parent / "05-architecture"
for p in (HERE, TEAM10 / "rl-loop", TEAM10 / "sft", TEAM10 / "chat-format", TEAM5 / "harness"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import hybrid_optim as ho  # noqa: E402
import sft_g5  # noqa: E402


class _TinySwiGLU(nn.Module):
    def __init__(self, d: int, ff: int):
        super().__init__()
        self.gate = nn.Linear(d, ff, bias=False)
        self.up = nn.Linear(d, ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)


class _TinyMoE(nn.Module):
    def __init__(self, d: int, ff: int, n_routed: int = 4, n_shared: int = 1):
        super().__init__()
        self.router = nn.Linear(d, n_routed, bias=False)
        self.register_buffer("router_bias", torch.zeros(n_routed))
        self.experts = nn.ModuleList([_TinySwiGLU(d, ff) for _ in range(n_routed)])
        self.shared = nn.ModuleList([_TinySwiGLU(d, ff) for _ in range(n_shared)])


class _TinyAttn(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)


class _TinyBlock(nn.Module):
    def __init__(self, d: int, ff: int):
        super().__init__()
        self.attn = _TinyAttn(d)
        self.moe = _TinyMoE(d, ff)


class _TinyG5(nn.Module):
    def __init__(self, layers: int = 2, d: int = 16, ff: int = 8, vocab: int = 32):
        super().__init__()
        self.blocks = nn.ModuleList([_TinyBlock(d, ff) for _ in range(layers)])
        self.head = nn.Linear(d, vocab, bias=False)


class _CudaGuardGrad(torch.Tensor):
    """CPU tensor whose Python device property selects the CUDA guard predicate."""

    @property
    def device(self):
        return torch.device("cuda")


def test_g5_backward_gradient_coverage_and_idle_muon_step(monkeypatch):
    from week2 import config
    from week2.model import LanguageModel

    spec = config.load_runtime(str(TEAM5 / "configs" / "arms" / "t2.yaml"))["model"]
    spec.update(vocab_size=64, block_size=16, n_layer=1, n_head=2, n_kv_head=1, n_embd=32, mtp=True)
    spec["moe"].update(num_experts=4, top_k=2, num_shared=1, ffn_hidden=16, bias_gamma=0.001)
    generator = torch.Generator().manual_seed(50)
    rows = torch.randint(0, 255, (64, 32), generator=generator, dtype=torch.uint8)
    lengths = torch.full((64,), 4)
    ids = torch.randint(0, 64, (2, 8), generator=generator)
    valid = torch.ones_like(ids, dtype=torch.bool)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        base = LanguageModel(spec, rows, lengths).train()
    base.blocks[0].moe.router_bias.copy_(torch.tensor([2.0, 2.0, 0.0, 0.0]))
    sft_g5.apply_method(base, "full", argparse.Namespace())

    foreach_norm = torch._foreach_norm
    norm_calls = []

    def record_norm(grads, order):
        norm_calls.append((len(grads), order))
        return foreach_norm(grads, order)

    monkeypatch.setattr(torch, "_foreach_norm", record_norm)
    original_guard = ho._active_muon_params

    def cpu_stand_in(params, skip_zero):
        grads = [(p, p.grad) for p in params if p.grad is not None]
        for p, grad in grads:
            p.grad = grad.as_subclass(_CudaGuardGrad)
        try:
            return original_guard(params, skip_zero)
        finally:
            for p, grad in grads:
                p.grad = grad

    monkeypatch.setattr(ho, "_active_muon_params", cpu_stand_in)
    states = {}
    lr, wd = 4e-3, 0.1
    for guard in (True, False):
        model = copy.deepcopy(base)
        trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
        wrapper = sft_g5.G5ForBench(model)
        opt = ho.build_optimizer(model.named_parameters(), kind="hybrid_muon", muon_lr=lr,
                                 muon_wd=wd, skip_zero_grad_muon=guard)
        muon = dict(opt.named)["muon"]
        # Emulate prior activity for expert 2. Expert 3 is a cold idle control.
        warm = {n: torch.full_like(p, 0.25) for n, p in trainable.items() if ".experts.2." in n}
        for name, old_buf in warm.items():
            muon.state[trainable[name]]["buf"] = old_buf.clone()
        model.start_expert_load()
        logits = wrapper(ids, valid).logits
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
        loss.backward()
        assert model.finish_expert_load() == [[16, 16, 0, 0]]
        none = sorted(n for n, p in trainable.items() if p.grad is None)
        zero = sorted(n for n, p in trainable.items() if p.grad is not None and not p.grad.count_nonzero())
        assert none == ["mtp_head.weight"]  # SFT calls the next-token head only.
        assert zero == [f"blocks.0.moe.experts.{i}.{proj}.weight"
                        for i in (2, 3) for proj in ("down", "gate", "up")]
        before = {n: p.detach().clone() for n, p in trainable.items()}
        opt.step()
        changed = {n for n, p in trainable.items() if not torch.equal(p, before[n])}
        print(f"G5_GRAD_COVERAGE guard={'on' if guard else 'off'} trainable={len(trainable)} "
              f"nonzero={len(trainable) - len(none) - len(zero)} none={json.dumps(none)} "
              f"zero={json.dumps(zero)} updated={len(changed)}")
        assert changed == set(trainable) - set(none) - (set(zero) if guard else set())
        assert trainable[none[0]] not in muon.state
        for name in zero:
            p = trainable[name]
            decayed = before[name] * (1.0 - lr * wd)
            if guard:
                assert torch.equal(p, before[name]), name
                if name in warm:
                    assert torch.equal(muon.state[p]["buf"], warm[name]), name
                else:
                    assert p not in muon.state, name
            elif name in warm:
                momentum = muon.param_groups[0]["momentum"]
                assert torch.equal(muon.state[p]["buf"], warm[name].lerp(p.grad, 1.0 - momentum)), name
                assert not torch.equal(p, decayed), name
            else:
                assert muon.state[p]["buf"].count_nonzero() == 0, name
                assert torch.equal(p, decayed), name
        states[guard] = trainable
        assert norm_calls == [(sum(p.ndim == 2 and p.grad is not None for p in trainable.values()), 1.0)]

    for name, on in states[True].items():
        off = states[False][name]
        if on.grad is None:
            assert off.grad is None, name
        else:
            assert torch.equal(on.grad, off.grad), name
        assert torch.equal(on, off) == (name not in zero), name
    print(f"G5_GUARD_STEP CPU stand-in foreach_norm={norm_calls} expert_load=[16,16,0,0] "
          "active_weights=bitwise_equal warm_idle=weights_and_momentum_preserved "
          "cold_idle=weights_preserved_no_state")


def _legacy_active(params: list[torch.Tensor], skip_zero: bool) -> list[torch.Tensor]:
    out = []
    for p in params:
        if p.grad is None:
            continue
        if skip_zero and int(torch.count_nonzero(p.grad)) == 0:
            continue
        out.append(p)
    return out


def test_batched_zero_grad_guard_matches_legacy_across_edge_cases():
    torch.manual_seed(0)
    p_none = nn.Parameter(torch.randn(4, 4))
    p_zero = nn.Parameter(torch.randn(4, 4))
    p_zero.grad = torch.zeros(4, 4)
    p_sparse = nn.Parameter(torch.randn(4, 4))
    p_sparse.grad = torch.zeros(4, 4)
    p_sparse.grad[2, 3] = 1e-30
    p_bf16_zero = nn.Parameter(torch.randn(4, 4, dtype=torch.bfloat16))
    p_bf16_zero.grad = torch.zeros(4, 4, dtype=torch.bfloat16)
    p_bf16_nz = nn.Parameter(torch.randn(4, 4, dtype=torch.bfloat16))
    p_bf16_nz.grad = torch.zeros(4, 4, dtype=torch.bfloat16)
    p_bf16_nz.grad[0, 1] = torch.tensor(-0.25, dtype=torch.bfloat16)
    p_inf = nn.Parameter(torch.randn(4, 4))
    p_inf.grad = torch.zeros(4, 4)
    p_inf.grad[1, 1] = float("-inf")
    p_nan = nn.Parameter(torch.randn(4, 4))
    p_nan.grad = torch.zeros(4, 4)
    p_nan.grad[3, 0] = float("nan")
    p_empty = nn.Parameter(torch.empty(0, 4))
    p_empty.grad = torch.empty(0, 4)

    params = [p_none, p_zero, p_sparse, p_bf16_zero, p_bf16_nz, p_inf, p_nan, p_empty]
    got = ho._active_muon_params(params, skip_zero=True)
    want = _legacy_active(params, skip_zero=True)
    assert [id(p) for p in got] == [id(p) for p in want]
    assert [id(p) for p in got] == [id(p_sparse), id(p_bf16_nz), id(p_inf), id(p_nan)]
    assert [id(p) for p in ho._active_muon_params(params, skip_zero=False)] == [
        id(p) for p in _legacy_active(params, skip_zero=False)
    ]
    # Also verify L1 foreach_norm equivalence (exact CUDA branch predicate) on all non-empty edge cases
    non_empty = [p for p in params if p.grad is not None and p.grad.numel() > 0]
    by_dt: dict[torch.dtype, list[torch.Tensor]] = {}
    for p in non_empty:
        by_dt.setdefault(p.grad.dtype, []).append(p)
    l1_ids: set[int] = set()
    for bucket in by_dt.values():
        norms = torch._foreach_norm([p.grad for p in bucket], 1.0)
        for p, ok in zip(bucket, torch.stack(norms).ne(0).tolist()):
            if ok:
                l1_ids.add(id(p))
    assert l1_ids == {id(p) for p in want}


def test_batched_guard_step_bitwise_equal_to_legacy():
    torch.manual_seed(7)
    base = [nn.Parameter(torch.randn(32, 64)) for _ in range(64)]
    a = [nn.Parameter(p.detach().clone()) for p in base]
    b = [nn.Parameter(p.detach().clone()) for p in base]
    opt_new = ho.Muon(a, lr=4e-3, weight_decay=0.1, skip_zero_grad=True)
    opt_old = ho.Muon(b, lr=4e-3, weight_decay=0.1, skip_zero_grad=True)

    for step in range(4):
        g = torch.Generator().manual_seed(100 + step)
        for idx, (pa, pb) in enumerate(zip(a, b)):
            grad = torch.zeros_like(pa) if (idx + step) % 3 == 0 else torch.randn(pa.shape, generator=g)
            pa.grad = grad.clone()
            pb.grad = grad.clone()
        opt_new.step()
        # Run legacy filter path explicitly against opt_old
        saved_active = ho._active_muon_params
        ho._active_muon_params = _legacy_active
        try:
            opt_old.step()
        finally:
            ho._active_muon_params = saved_active

    for pa, pb in zip(a, b):
        assert torch.equal(pa.data, pb.data)
        assert ("buf" in opt_new.state[pa]) == ("buf" in opt_old.state[pb])
        if "buf" in opt_new.state[pa]:
            assert torch.equal(opt_new.state[pa]["buf"], opt_old.state[pb]["buf"])

    # Matched representative timing on 408 DR2-scale matrices (10 calls)
    # Uses accelerator when available (eliminating 408 host-device syncs/step); falls back to CPU.
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    sync = (
        torch.cuda.synchronize if dev.type == "cuda"
        else (torch.mps.synchronize if dev.type == "mps" else (lambda: None))
    )
    mats = [nn.Parameter(torch.empty(256, 512, dtype=torch.bfloat16, device=dev)) for _ in range(408)]
    for idx, p in enumerate(mats):
        p.grad = torch.zeros(256, 512, dtype=torch.bfloat16, device=dev)
        if idx % 20 != 0:
            p.grad[0, 0] = 1.0
    _ = _legacy_active(mats, True)
    _ = ho._active_muon_params(mats, True)
    sync()
    t0 = time.perf_counter()
    for _ in range(10):
        old_res = _legacy_active(mats, True)
    sync()
    old_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    for _ in range(10):
        new_res = ho._active_muon_params(mats, True)
    sync()
    new_ms = (time.perf_counter() - t0) * 1000.0
    assert [id(p) for p in old_res] == [id(p) for p in new_res]
    print(f"GUARD_TIMING device={dev.type} matrices=408 shape=256x512 steps=10 old_ms={old_ms:.3f} new_ms={new_ms:.3f} speedup={old_ms/new_ms:.2f}x")

    # Keep the expert count and aspect ratio for the CPU fallback, with smaller
    # matrices so devices without BF16 matmul acceleration can run the test.
    rows, cols = (16, 64) if dev.type == "cpu" else (256, 1024)

    def _bench_e2e(use_legacy: bool) -> tuple[float, str]:
        torch.manual_seed(0)
        ps = [nn.Parameter(torch.randn(rows, cols, dtype=torch.bfloat16, device=dev)) for _ in range(272)]
        ps += [nn.Parameter(torch.randn(cols, rows, dtype=torch.bfloat16, device=dev)) for _ in range(136)]
        opt = ho.Muon(ps, lr=4e-3, weight_decay=0.1, skip_zero_grad=True)
        saved = ho._active_muon_params
        if use_legacy:
            ho._active_muon_params = _legacy_active
        try:
            for i, p in enumerate(ps):
                p.grad = torch.zeros_like(p) if i % 20 == 0 else torch.full_like(p, 0.01)
            opt.step()
            sync()
            t_start = time.perf_counter()
            for _ in range(5):
                opt.step()
            sync()
            dt_ms = (time.perf_counter() - t_start) * 1000.0
        finally:
            ho._active_muon_params = saved
        digest = hashlib.sha256()
        for p in ps:
            digest.update(p.detach().cpu().view(torch.uint8).numpy())
        return dt_ms, digest.hexdigest()

    e2e_old, w_old = _bench_e2e(True)
    e2e_new, w_new = _bench_e2e(False)
    assert w_old == w_new
    print(f"E2E_MUON_STEP device={dev.type} matrices=408 shapes=272x{rows}x{cols}+136x{cols}x{rows} steps=5 "
          f"old_ms={e2e_old:.2f} new_ms={e2e_new:.2f} speedup={e2e_old / e2e_new:.2f}x weights_sha256={w_new}")


def test_muon_wd_ns_steps_and_differential_shared_lr_zero_extra_state():
    torch.manual_seed(11)
    model = _TinyG5(layers=2, d=16, ff=8)
    for p in model.parameters():
        p.requires_grad_(False)
    for name, p in model.named_parameters():
        if ".moe.experts." in name or ".moe.shared." in name:
            p.requires_grad_(True)

    opt = ho.build_optimizer(
        model.named_parameters(),
        kind="hybrid_muon",
        lr=1e-3,
        muon_lr=4e-3,
        muon_wd=0.1,
        muon_ns_steps=2,
        shared_muon_lr=4e-4,
    )
    assert opt.meta["muon_wd"] == 0.1
    assert opt.meta["ns_steps"] == 2
    assert opt.meta["shared_muon_lr"] == 4e-4
    assert len(opt.named) == 1 and opt.named[0][0] == "muon"
    muon_opt = opt.named[0][1]
    assert len(muon_opt.param_groups) == 2
    assert muon_opt.param_groups[0]["lr"] == 4e-3
    assert muon_opt.param_groups[1]["lr"] == 4e-4
    assert len(muon_opt.param_groups[0]["params"]) == 24  # 2L * 4 routed * 3
    assert len(muon_opt.param_groups[1]["params"]) == 6   # 2L * 1 shared * 3

    # Equal identical initial weight and identical gradient -> exact 10x displacement ratio (wd=0 check)
    m_wd0 = copy.deepcopy(model)
    opt_wd0 = ho.build_optimizer(
        m_wd0.named_parameters(),
        kind="hybrid_muon",
        lr=1e-3,
        muon_lr=4e-3,
        muon_wd=0.0,
        shared_muon_lr=4e-4,
    )
    g = torch.Generator().manual_seed(42)
    shared_w = m_wd0.blocks[0].moe.shared[0].gate.weight
    routed_w = m_wd0.blocks[0].moe.experts[0].gate.weight
    shared_w.data.copy_(routed_w.data)
    w0 = routed_w.data.clone()
    grad = torch.randn(routed_w.shape, generator=g)
    shared_w.grad = grad.clone()
    routed_w.grad = grad.clone()
    # Idle expert with zero grad must stay untouched
    idle_w = m_wd0.blocks[0].moe.experts[1].gate.weight
    idle_before = idle_w.data.clone()
    idle_w.grad = torch.zeros_like(idle_w)

    opt_wd0.step()
    routed_delta = (routed_w.data - w0).norm().item()
    shared_delta = (shared_w.data - w0).norm().item()
    assert abs(routed_delta / shared_delta - 10.0) < 1e-4
    assert torch.equal(idle_w.data, idle_before)
    # Zero extra state tensors: only "buf" for updated matrices
    for p, st in opt_wd0.named[0][1].state.items():
        assert set(st.keys()) == {"buf"}

    # scale_lr preserves 10:1 ratio, and state_dict round-trip resumes bit-identically
    opt_wd0.scale_lr(0.5)
    assert abs(opt_wd0.named[0][1].param_groups[0]["lr"] - 2e-3) < 1e-12
    assert abs(opt_wd0.named[0][1].param_groups[1]["lr"] - 2e-4) < 1e-12

    m_copy = copy.deepcopy(m_wd0)
    opt_copy = ho.build_optimizer(
        m_copy.named_parameters(),
        kind="hybrid_muon",
        lr=1e-3,
        muon_lr=4e-3,
        muon_wd=0.0,
        shared_muon_lr=4e-4,
    )
    opt_copy.load_state_dict(copy.deepcopy(opt_wd0.state_dict()))
    grad2 = torch.randn(routed_w.shape, generator=torch.Generator().manual_seed(99))
    for mm, oo in ((m_wd0, opt_wd0), (m_copy, opt_copy)):
        mm.blocks[0].moe.shared[0].gate.weight.grad = grad2.clone()
        mm.blocks[0].moe.experts[0].gate.weight.grad = grad2.clone()
        oo.step()
    assert torch.equal(m_wd0.blocks[0].moe.shared[0].gate.weight, m_copy.blocks[0].moe.shared[0].gate.weight)
    assert torch.equal(m_wd0.blocks[0].moe.experts[0].gate.weight, m_copy.blocks[0].moe.experts[0].gate.weight)


def test_shared_muon_lr_refuses_zero_shared_matches():
    m = nn.Sequential(nn.Linear(8, 8, bias=False))
    with pytest.raises(ValueError, match="0 trainable shared-expert"):
        ho.build_optimizer(m.named_parameters(), kind="hybrid_muon", muon_lr=4e-3, shared_muon_lr=4e-4)


def test_freeze_and_muon_lr_share_expert_classification(monkeypatch):
    model = nn.ModuleDict({"lm": _TinyG5(layers=1)})
    expert = model["lm"].blocks[0].moe.shared[0]
    expert.gate.bias = nn.Parameter(torch.zeros_like(expert.gate.weight[:, 0]))
    classify = ho.is_shared_expert_param
    classified = []

    def record_shared(name, **kwargs):
        result = classify(name, **kwargs)
        if result:
            classified.append(name)
        return result

    monkeypatch.setattr(ho, "is_shared_expert_param", record_shared)
    opt = ho.build_optimizer(model.named_parameters(), kind="hybrid_muon", shared_muon_lr=4e-4)
    weights = {f"lm.blocks.0.moe.shared.0.{p}.weight" for p in ("gate", "up", "down")}
    assert set(classified) == weights
    slow_group = dict(opt.named)["muon"].param_groups[1]
    assert {id(p) for p in slow_group["params"]} == {id(dict(model.named_parameters())[n]) for n in weights}
    classified.clear()

    sft_g5.apply_method(model, "full", argparse.Namespace(freeze_shared_experts=True))
    expected = weights | {"lm.blocks.0.moe.shared.0.gate.bias"}
    assert set(classified) == expected
    assert {n for n, p in model.named_parameters() if not p.requires_grad} == expected | {"lm.blocks.0.moe.router.weight"}


def test_sft_g5_full_targets_freeze_shared_and_resume_key_compat(tmp_path):
    model_a = _TinyG5(layers=2, d=16, ff=8)
    model_b = copy.deepcopy(model_a)
    model_c = copy.deepcopy(model_a)

    info_routed = sft_g5.apply_method(
        model_a, "full", argparse.Namespace(train_router=False, full_targets="g5_routed_mlp", freeze_shared_experts=False)
    )
    info_mlp_freeze = sft_g5.apply_method(
        model_b, "full", argparse.Namespace(train_router=False, full_targets="g5_mlp", freeze_shared_experts=True)
    )
    info_full_freeze = sft_g5.apply_method(
        model_c, "full", argparse.Namespace(train_router=False, full_targets=None, freeze_shared_experts=True)
    )

    train_a = {n for n, p in model_a.named_parameters() if p.requires_grad}
    train_b = {n for n, p in model_b.named_parameters() if p.requires_grad}
    train_c = {n for n, p in model_c.named_parameters() if p.requires_grad}
    assert train_a == train_b
    assert len(train_a) == 24  # 2L * 4 routed * 3
    assert all(".moe.experts." in n for n in train_a)
    assert not any(".moe.shared." in n for n in train_c)
    assert not any(".router." in n for n in train_c)
    assert "blocks.0.attn.q.weight" in train_c
    assert info_routed["target_modules"] == 24
    assert info_mlp_freeze["frozen_shared_params"] == 6
    assert info_full_freeze["frozen_shared_params"] == 6

    # Resume key compatibility: defaults match legacy key; non-default values change key
    train_file = tmp_path / "train.jsonl"
    train_file.write_text('{"id": "a"}\n')
    base_ns = argparse.Namespace(train=train_file, steps=5, lr=1e-3, out=tmp_path / "out", save_every=2)
    default_ns = argparse.Namespace(
        train=train_file, steps=5, lr=1e-3, out=tmp_path / "out", save_every=2,
        muon_wd=0.0, muon_ns_steps=5, full_targets=None, freeze_shared_experts=False, shared_muon_lr=None,
    )
    legacy_key = sft_g5.resume_key(base_ns, {"block_size": 8}, model_a)
    assert sft_g5.resume_key(default_ns, {"block_size": 8}, model_a) == legacy_key
    changed_ns = copy.copy(default_ns)
    changed_ns.muon_wd = 0.1
    assert sft_g5.resume_key(changed_ns, {"block_size": 8}, model_a) != legacy_key
    changed_ns2 = copy.copy(default_ns)
    changed_ns2.freeze_shared_experts = True
    assert sft_g5.resume_key(changed_ns2, {"block_size": 8}, model_a) != legacy_key
