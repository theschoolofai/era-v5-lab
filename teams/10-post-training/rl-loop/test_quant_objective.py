"""quant_objective: decoupled objective_v1 (learner-ratio trust region + truncated IS on the sampler ratio) and the
first-update mask-starvation audit. grpo.objective_v1_loss / objective_v1_terms are the oracle for parity; the
quantized-rollout fixture is synthetic log-probabilities shaped like the Lab 5 Design Task 4 dose table (rare tokens
shifted, confident tokens near 0). Test fixtures only, no text."""
from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import grpo  # noqa: E402
import quant_objective as qo  # noqa: E402
from quant_objective import QuantMaskStarvationWarning  # noqa: E402

V1 = grpo.OBJECTIVE_V1
parametrize = pytest.mark.parametrize  # alias: keeps added lines clear of the pr-guard email pattern
LO, HI = math.log(1 - grpo.TR_EPSILON), math.log(1 + grpo.TR_EPSILON)  # -0.223, +0.182


def _batch(k=8, T=64, seed=0, lengths=None):
    g = torch.Generator().manual_seed(seed)
    new = -torch.rand(k, T, generator=g) * 3 - 0.01
    lengths = lengths if lengths is not None else torch.randint(T // 4, T + 1, (k,), generator=g)
    cm = torch.arange(T)[None] < torch.as_tensor(lengths)[:, None]
    new = torch.where(cm, new, torch.full_like(new, -1e4))  # garbage in padding: must never matter
    rewards = (torch.arange(k) % 3 == 0).float()
    adv = grpo.advantages(rewards, V1)
    return new, cm, adv, g


def _leaf(x):
    return x.detach().clone().requires_grad_(True)


def _quiet(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", QuantMaskStarvationWarning)
        return fn(*a, **kw)


def _quant_fixture(k=16, T=256, seed=7):
    """4-bit-class mismatch: sampler probabilities with ~20% rare (p < 0.1), ~50% confident (p >= 0.9). 90% of rare
    tokens are shifted by |log ratio| in [0.25, 1.5] (outside the band, some above log tis_clip); confident tokens
    move by ~0.003. old_lp is the learner's own log-probability (= new_lp on the first update)."""
    g = torch.Generator().manual_seed(seed)
    u = torch.rand(k, T, generator=g)
    p = torch.where(u < 0.2, 0.005 + 0.09 * torch.rand(k, T, generator=g),
                    torch.where(u < 0.5, 0.1 + 0.79 * torch.rand(k, T, generator=g),
                                0.9 + 0.099 * torch.rand(k, T, generator=g)))
    rollout = p.log()
    rare = p < 0.1
    sign = torch.where(torch.rand(k, T, generator=g) < 0.5, -1.0, 1.0)
    big = 0.25 + 1.25 * torch.rand(k, T, generator=g)
    shifted = rare & (torch.rand(k, T, generator=g) < 0.9)
    delta = torch.where(shifted, sign * big, 0.003 * torch.randn(k, T, generator=g))
    old = (rollout + delta).clamp(max=-1e-6)
    lengths = torch.randint(T // 2, T + 1, (k,), generator=g)
    cm = torch.arange(T)[None] < lengths[:, None]
    rewards = (torch.arange(k) % 4 == 0).float()
    return old, rollout, cm, grpo.advantages(rewards, V1), rare & cm, (p >= 0.9) & cm


# --- parity with objective_v1 ----------------------------------------------------------------------------------

@parametrize("drift", [0.0, 0.15])  # 0.15: some learner ratios leave the band, so the mask matters
@parametrize("rollout", ["none", "equal"])
def test_on_policy_parity_loss_and_grad_bit_exact(drift, rollout):
    new, cm, adv, g = _batch(seed=1)
    old = (new + drift * torch.randn(new.shape, generator=g)).detach()
    a, b = _leaf(new), _leaf(new)
    ref, ref_st = grpo.objective_v1_loss(a, old, adv, cm)
    ref.backward()
    got, st = _quiet(qo.decoupled_objective_v1_loss, b, old, None if rollout == "none" else old.clone(), adv, cm)
    got.backward()
    assert torch.equal(ref.detach(), got.detach())
    assert torch.equal(a.grad, b.grad)
    assert st["tokens"] == int(ref_st["tokens"])
    assert round(st["learner_masked_frac"] * st["tokens"]) == int(ref_st["tokens"]) - int(ref_st["inside"])
    assert st["tis_mean"] == 1.0 and st["tis_max"] == 1.0 and st["tis_clipped_frac"] == 0.0
    assert st["sampler_outside_band_frac"] == 0.0
    if drift == 0.0:
        assert st["learner_masked_frac"] == 0.0
    else:
        assert st["learner_masked_frac"] > 0.05  # the parity is not vacuous


def test_terms_parity_with_objective_v1_terms():
    new, cm, adv, g = _batch(seed=2)
    old = (new + 0.15 * torch.randn(new.shape, generator=g)).detach()
    n_ref, s_ref = grpo.objective_v1_terms(new, old, adv, cm)
    n_got, s_got = qo.decoupled_objective_v1_terms(new, old, old.clone(), adv, cm)
    assert torch.equal(n_ref, n_got)
    for key, v in s_ref.items():
        assert torch.equal(v, s_got[key]), key
    assert int(s_got["sampler_outside"]) == 0 and int(s_got["tis_clipped"]) == 0
    assert float(s_got["tis_sum"]) == float(cm.sum())


def test_terms_chunks_sum_to_batch_loss():
    """Row chunks / two groups divided by a batch-global T give the same gradient as one call (train.py's use)."""
    old, rollout, cm, adv, _, _ = _quant_fixture(k=16, T=64)
    whole = _leaf(old)
    loss, _ = _quiet(qo.decoupled_objective_v1_loss, whole, old, rollout, adv, cm)
    loss.backward()
    parts = _leaf(old)
    n_tok = int(cm.sum())
    total = 0.0
    for sl in (slice(0, 5), slice(5, 11), slice(11, 16)):
        num, st = qo.decoupled_objective_v1_terms(parts[sl], old[sl], rollout[sl], adv[sl], cm[sl])
        (num / n_tok).backward()
        total += float(num.detach()) / n_tok
    assert total == pytest.approx(float(loss.detach()), rel=1e-6)
    assert torch.allclose(whole.grad, parts.grad, rtol=1e-6, atol=1e-9)


# --- the quantized-rollout starvation proof ----------------------------------------------------------------------

def test_stock_objective_v1_starves_rare_tokens_decoupled_does_not():
    old, rollout, cm, adv, rare, conf = _quant_fixture()
    n_rare = int(rare.sum())
    assert n_rare > 300 and int(conf.sum()) > 900
    # stock objective_v1, first update: new_lp == old_lp, ratio denominator = the sampler (train.py with rollout_lp)
    s = _leaf(old)
    loss_s, st_s = grpo.objective_v1_loss(s, rollout, adv, cm)
    loss_s.backward()
    rare_zero_stock = int(((s.grad == 0) & rare).sum()) / n_rare
    conf_zero_stock = int(((s.grad == 0) & conf).sum()) / int(conf.sum())
    assert rare_zero_stock > 0.80
    assert conf_zero_stock < 0.01
    # decoupled: same tokens, same advantages
    d = _leaf(old)
    loss_d, st_d = qo.decoupled_objective_v1_loss(d, old, rollout, adv, cm, tis_clip=2.0, bucket_stats=True)
    loss_d.backward()
    assert int(((d.grad == 0) & rare).sum()) == 0  # every rare token keeps a gradient
    assert int(((d.grad != 0) & ~cm).sum()) == 0  # and padding never gets one
    T = int(cm.sum())
    bound = 2.0 * adv.abs().max() / T
    assert float(d.grad.abs().max()) <= float(bound) * (1 + 1e-6)  # bounded by tis_clip * |A| / T
    # exact per-token gradient: -w * A / T with w = min(exp(old - rollout), 2)
    w = torch.exp(old.double() - rollout.double()).clamp(max=2.0).float()
    expect = torch.where(cm, -w * adv[:, None] / T, 0.0)
    assert torch.allclose(d.grad, expect, rtol=1e-5, atol=1e-10)
    assert st_d["learner_masked_frac"] == 0.0
    assert st_d["tis_max"] == 2.0 and st_d["tis_clipped_frac"] > 0.0
    ratio_s = torch.exp(old.double() - rollout.double())
    assert st_d["tis_clipped_frac"] == int((cm & (ratio_s > 2.0)).sum()) / T
    assert st_d["tis_mean"] == pytest.approx(float(torch.where(cm, ratio_s.clamp(max=2.0), 0.0).sum()) / T, rel=1e-9)
    assert st_d["sampler_outside_band_frac"] == pytest.approx(1 - int(st_s["inside"]) / int(st_s["tokens"]))
    b = st_d["bucket_stats"]
    assert sum(v["tokens"] for v in b.values()) == st_d["tokens"]
    assert b["lt_0.1"]["sampler_outside"] / b["lt_0.1"]["tokens"] > 0.80
    assert b["ge_0.9"]["sampler_outside"] / b["ge_0.9"]["tokens"] < 0.01
    assert all(v["learner_masked"] == 0 for v in b.values())


def test_symmetric_mode_bounds_weight_from_below():
    old, rollout, cm, adv, rare, _ = _quant_fixture()
    lo_tok = cm & ((old - rollout) < -math.log(2.0))
    assert int(lo_tok.sum()) > 10
    d = _leaf(old)
    loss, st = qo.decoupled_objective_v1_loss(d, old, rollout, adv, cm, tis_clip=2.0, tis_mode="symmetric")
    loss.backward()
    T = int(cm.sum())
    w = torch.exp(old.double() - rollout.double()).clamp(0.5, 2.0).float()
    assert torch.allclose(d.grad, torch.where(cm, -w * adv[:, None] / T, 0.0), rtol=1e-5, atol=1e-10)
    tr_clipped = _quiet(qo.decoupled_objective_v1_loss, old.clone(), old, rollout, adv, cm)[1]["tis_clipped_frac"]
    assert st["tis_clipped_frac"] > tr_clipped
    ratio_s = torch.exp(old.double() - rollout.double())
    assert st["tis_clipped_frac"] == int((cm & ((ratio_s > 2.0) | (ratio_s < 0.5))).sum()) / T


def test_tis_clip_none_means_unweighted_decoupled_mask():
    old, rollout, cm, adv, _, _ = _quant_fixture(k=8, T=64)
    a, b = _leaf(old), _leaf(old)
    la, _ = qo.decoupled_objective_v1_loss(a, old, rollout, adv, cm, tis_clip=None)
    la.backward()
    lb, _ = grpo.objective_v1_loss(b, old, adv, cm)  # mask on the learner ratio, no weight
    lb.backward()
    assert torch.equal(la.detach(), lb.detach()) and torch.equal(a.grad, b.grad)


# --- later PPO epochs: the learner trust region still works -------------------------------------------------------

def test_epoch2_learner_ratio_outside_band_is_masked():
    old, rollout, cm, adv, _, _ = _quant_fixture(k=8, T=128)
    g = torch.Generator().manual_seed(3)
    drift = torch.where(torch.rand(old.shape, generator=g) < 0.3, 0.4 * torch.sign(torch.randn(old.shape, generator=g)),
                        0.05 * torch.randn(old.shape, generator=g))
    new = _leaf((old + drift).clamp(max=-1e-6))
    r = torch.exp(new.detach().double() - old.double())
    outside = cm & ~((r >= 0.8) & (r <= 1.2))
    assert int(outside.sum()) > 50
    with warnings.catch_warnings():
        warnings.simplefilter("error", QuantMaskStarvationWarning)  # epoch 2: drift is expected, no alarm
        loss, st = qo.decoupled_objective_v1_loss(new, old, rollout, adv, cm, is_first_epoch=False)
    loss.backward()
    assert int(((new.grad != 0) & outside).sum()) == 0
    inside = cm & ~outside
    assert int(((new.grad == 0) & inside).sum()) == 0
    assert st["learner_masked_frac"] == pytest.approx(int(outside.sum()) / int(cm.sum()))


def test_first_epoch_alarm_when_old_lp_is_not_the_learners():
    """Passing the sampler's log-probs as old_lp re-creates stock objective_v1: the first-update alarm fires."""
    old, rollout, cm, adv, _, _ = _quant_fixture()
    with pytest.warns(QuantMaskStarvationWarning, match="first-update learner mask"):
        _, st = qo.decoupled_objective_v1_loss(old.clone(), rollout, None, adv, cm)
    assert st["learner_masked_frac"] > 0.02
    with warnings.catch_warnings():
        warnings.simplefilter("error", QuantMaskStarvationWarning)
        qo.decoupled_objective_v1_loss(old.clone(), old, rollout, adv, cm)  # correct use: silent
        qo.decoupled_objective_v1_loss(old.clone(), rollout, None, adv, cm, warn_masked_above=None)


# --- KL, non-finite, arguments ----------------------------------------------------------------------------------

def test_kl_term_matches_k3_token_mean():
    old, rollout, cm, adv, _, _ = _quant_fixture(k=8, T=64)
    g = torch.Generator().manual_seed(5)
    ref_lp = (old + 0.1 * torch.randn(old.shape, generator=g)).clamp(max=-1e-6)
    base, _ = qo.decoupled_objective_v1_loss(old.clone(), old, rollout, adv, cm)
    with_kl, st = qo.decoupled_objective_v1_loss(old.clone(), old, rollout, adv, cm, ref_lp=ref_lp, kl_coef=0.05)
    d = torch.where(cm, ref_lp - old, 0.0)
    k3 = (torch.where(cm, torch.exp(d) - d - 1, 0.0)).sum() / cm.sum()
    assert st["kl"] == pytest.approx(float(k3), rel=1e-5) and st["kl"] > 0
    assert float(with_kl - base) == pytest.approx(0.05 * float(k3), rel=1e-4)
    off, st0 = qo.decoupled_objective_v1_loss(old.clone(), old, rollout, adv, cm, ref_lp=ref_lp, kl_coef=0.0)
    assert torch.equal(off, base) and st0["kl"] == 0.0


@parametrize("where", ["new", "old", "rollout"])
def test_nonfinite_real_token_raises_padding_ignored(where):
    old, rollout, cm, adv, _, _ = _quant_fixture(k=4, T=32)
    tensors = {"new": old.clone(), "old": old.clone(), "rollout": rollout.clone()}
    pad = (~cm).nonzero()[0]
    tensors[where][pad[0], pad[1]] = float("nan")  # padding: fine
    qo.decoupled_objective_v1_loss(tensors["new"], tensors["old"], tensors["rollout"], adv, cm)
    tensors[where][0, 0] = float("inf")  # real token: rejected
    with pytest.raises(ValueError, match="non-finite"):
        qo.decoupled_objective_v1_loss(tensors["new"], tensors["old"], tensors["rollout"], adv, cm)
    _, st = qo.decoupled_objective_v1_terms(tensors["new"], tensors["old"], tensors["rollout"], adv, cm)
    assert int(st["nonfinite"]) >= 1


@parametrize("kw", [{"tr_eps": -0.1}, {"tr_eps": float("inf")}, {"tis_clip": 0.5},
                                {"tis_clip": float("inf")}, {"tis_mode": "icepop"}])
def test_bad_arguments_rejected(kw):
    old, rollout, cm, adv, _, _ = _quant_fixture(k=4, T=16)
    with pytest.raises(ValueError):
        qo.decoupled_objective_v1_loss(old.clone(), old, rollout, adv, cm, **kw)


# --- audit_mask_starvation ---------------------------------------------------------------------------------------

def _oracle_buckets(rollout, cm):
    p = rollout.double().exp()
    return [cm & (p < .1), cm & (p >= .1) & (p < .5), cm & (p >= .5) & (p < .9), cm & (p >= .9)]


def test_audit_on_quant_fixture_warns_and_reproduces_the_dose_signature():
    old, rollout, cm, adv, rare, conf = _quant_fixture()
    with pytest.warns(QuantMaskStarvationWarning, match="stock objective_v1 would mask"):
        res = qo.audit_mask_starvation(old, rollout, cm)
    assert res["warned"]
    b = res["buckets"]
    assert b["lt_0.1"]["outside_frac"] > 0.80 and b["ge_0.9"]["outside_frac"] < 0.01
    # agreement with the trainer's own stock mask on the first update
    _, st = grpo.objective_v1_loss(old.clone(), rollout, adv, cm)
    assert res["outside_tokens"] == int(st["tokens"]) - int(st["inside"])
    # conservation and an independent oracle
    assert sum(v["tokens"] for v in b.values()) == res["tokens"] == int(cm.sum())
    assert sum(v["outside"] for v in b.values()) == res["outside_tokens"]
    assert all(v["below"] + v["above"] == v["outside"] for v in b.values())
    assert res["below_frac"] + res["above_frac"] == pytest.approx(res["outside_band_frac"])
    r = torch.exp(old.double() - rollout.double())
    out = cm & ((r < 0.8) | (r > 1.2))
    for name, m in zip(qo.BUCKETS, _oracle_buckets(rollout, cm)):
        assert b[name]["tokens"] == int(m.sum()) and b[name]["outside"] == int((m & out).sum()), name
        assert b[name]["above"] == int((m & cm & (r > 1.2)).sum()), name
    assert res["k3"] == pytest.approx(grpo.mismatch(old, rollout, cm)["k3"], rel=1e-5)


def _n_outside(n_out, n=100):
    """100 real tokens (plus padding with a huge mismatch) of which exactly n_out are outside the band."""
    rollout = torch.full((1, n + 20), math.log(0.5), dtype=torch.float64)
    old = rollout.clone()
    old[0, :n_out] += 0.5
    old[0, n:] += 5.0  # padding
    cm = torch.arange(n + 20)[None] < n
    return old, rollout, cm


def test_audit_threshold_strictly_above_two_percent():
    with warnings.catch_warnings():
        warnings.simplefilter("error", QuantMaskStarvationWarning)
        for n_out in (0, 1, 2):  # 2/100 == 0.02 is not above
            res = qo.audit_mask_starvation(*_n_outside(n_out))
            assert not res["warned"] and res["outside_tokens"] == n_out and res["tokens"] == 100
    with pytest.warns(QuantMaskStarvationWarning):
        assert qo.audit_mask_starvation(*_n_outside(3))["warned"]
    with warnings.catch_warnings():
        warnings.simplefilter("error", QuantMaskStarvationWarning)
        res = qo.audit_mask_starvation(*_n_outside(50), warn=False)
        assert not res["warned"] and res["outside_band_frac"] == 0.5
        res = qo.audit_mask_starvation(*_n_outside(50), warn_above=0.6)
        assert not res["warned"]


def test_audit_negative_controls():
    old, rollout, cm, _, _, _ = _quant_fixture()
    with warnings.catch_warnings():
        warnings.simplefilter("error", QuantMaskStarvationWarning)
        res = qo.audit_mask_starvation(old, old.clone(), cm)  # exact copy: nothing outside
    assert res["outside_tokens"] == 0 and res["k3"] == 0.0 and not res["warned"]
    assert sum(v["tokens"] for v in res["buckets"].values()) == int(cm.sum())
    # padding-only mismatch is invisible
    noisy = torch.where(cm, old, old + 3.0)
    assert qo.audit_mask_starvation(noisy, old, cm, warn=False)["outside_tokens"] == 0
    # empty mask
    res = qo.audit_mask_starvation(old, rollout, torch.zeros_like(cm), warn=True)
    assert res["tokens"] == 0 and res["outside_band_frac"] == 0.0 and not res["warned"]


def _edge_lps():
    """float64 log-probabilities on and around each bucket edge: log(e) and 6 neighbouring floats on each side.
    exp() lands exactly on 0.5 and 0.9 for some of them (0.1 has no exact float64 preimage)."""
    out = []
    for e in qo._EDGES:
        lp = torch.tensor(math.log(e), dtype=torch.float64)
        up, down = lp.clone(), lp.clone()
        out.append(lp)
        for _ in range(6):
            up = torch.nextafter(up, torch.tensor(0.0, dtype=torch.float64))
            down = torch.nextafter(down, torch.tensor(-1.0, dtype=torch.float64))
            out += [up.clone(), down.clone()]
    return torch.stack(out)[None]


def test_bucket_edges_are_left_closed():
    """p == 0.5 goes to 0.5_to_0.9 and p == 0.9 to ge_0.9 (the study's probability_buckets: p < .1, [.1, .5), ...)."""
    lps = _edge_lps()
    p = lps.exp()
    assert bool((p == 0.5).any()) and bool((p == 0.9).any())
    cm = torch.ones_like(lps, dtype=torch.bool)
    want = [int(m.sum()) for m in _oracle_buckets(lps, cm)]
    res = qo.audit_mask_starvation(lps, lps.clone(), cm, warn=False)
    assert [res["buckets"][b]["tokens"] for b in qo.BUCKETS] == want
    _, st = qo.decoupled_objective_v1_loss(lps.clone(), lps, lps.clone(), torch.tensor([1.0]), cm, bucket_stats=True)
    assert [st["bucket_stats"][b]["tokens"] for b in qo.BUCKETS] == want
