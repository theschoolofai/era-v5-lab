"""CPU checks for Study 52 arithmetic, measurements and dry model integration."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

import pipeline_s52 as study
from verify_s52 import check_hygiene_json


def vector(values):
    return torch.tensor(values, dtype=torch.float64)


def test_global_prefix_budget_prop1_and_module_breakdown():
    q, lin, k, other = ("layer.self_attn.q_proj.weight", "layer.linear_attn.out_proj.weight",
                         "layer.self_attn.v_proj.weight", "layer.gate.weight")
    base = {q: vector([1, 1]), lin: vector([2, 2]), k: vector([3]), other: vector([4])}
    delta = {q: vector([1, 2]), lin: vector([1, 3]), k: vector([1]), other: vector([4])}
    fisher = {q: vector([90, 1]), lin: vector([100, 0]), k: vector([80]), other: vector([0])}
    merged, diag = study.fisher_mass_reversion_merge(base, [delta], fisher, 0.075)
    # ||D||²=32. Two unit coordinates fit, and the third would exceed 2.4.
    assert diag["eps_realized"] == 2 / 32 <= 0.075
    assert diag["reverted_coord_frac"] == 2 / 6
    assert diag["l2_from_add"] == math.sqrt(2)
    assert diag["l2_from_base"] == math.sqrt(30)
    assert diag["predicted_drift_removed_R_eps"] == 190 / 274
    assert diag["prop1_scaling_threshold"] == 2 * math.sqrt(2 / 32) - 2 / 32
    assert diag["prop1_advantage"] is True
    assert diag["top_0p25pct_mass_drift_share"] == 0
    assert {g: x["reverted_squared_update_mass"] for g, x in diag["module_group_breakdown"].items()} == {
        "linear_attn": 1, "self_attn.q_proj": 1, "self_attn.{k,v,o}": 0, "other": 0,
    }
    torch.testing.assert_close(merged[q], vector([1, 3]))
    torch.testing.assert_close(merged[lin], vector([2, 5]))
    torch.testing.assert_close(merged[k], vector([4]))
    torch.testing.assert_close(merged[other], vector([8]))


def test_prefix_stops_at_first_unaffordable_coordinate():
    base = {"w": vector([0, 0, 0])}
    delta = {"w": vector([10, 1, 1])}
    fisher = {"w": vector([3, 2, 1])}
    merged, stats = study.fisher_mass_reversion_merge(base, [delta], fisher, 0.02)
    torch.testing.assert_close(merged["w"], delta["w"])
    assert stats["eps_realized"] == stats["reverted_coord_frac"] == 0


def test_ties_have_canonical_order_and_zero_mass_coords_are_included():
    base = {"z": vector([0, 0]), "a": vector([0, 0])}
    d = {"z": vector([1, 1]), "a": vector([0, 1])}
    f = {"z": vector([1, 1]), "a": vector([1, 1])}
    merged, diag = study.fisher_mass_reversion_merge(base, [d], f, 0.34)
    torch.testing.assert_close(merged["a"], vector([0, 0]))
    torch.testing.assert_close(merged["z"], d["z"])
    assert diag["reverted_coord_frac"] == 0.5


def test_scaled_and_random_match_mass_on_equal_coordinate_updates():
    base = {"w": torch.arange(100, dtype=torch.float64)}
    d = {"w": torch.ones_like(base["w"])}
    sensitivity = {"w": base["w"].clone()}
    full_add = base["w"] + 2 * d["w"]
    f, stats = study.fisher_mass_reversion_merge(base, [d, d], sensitivity)
    scaled = study.scaled_ta_matched_dist(base, [d, d], stats["eps_realized"])
    rnd, diag = study.random_mass_reversion_merge(base, [d, d], stats["eps_realized"])
    repeat, diag_repeat = study.random_mass_reversion_merge(base, [d, d], stats["eps_realized"])
    assert diag == diag_repeat
    assert diag["eps_realized"] == stats["eps_realized"] == 0.03
    for w in (f, scaled, rnd):
        assert (w["w"] - full_add).square().sum().item() == pytest.approx(12.0, rel=1e-13)
    torch.testing.assert_close(rnd["w"], repeat["w"], rtol=0, atol=0)
    different, _ = study.random_mass_reversion_merge(base, [d, d], stats["eps_realized"], seed=52521)
    assert not torch.equal(rnd["w"], different["w"])


def test_exact_random_prefix_can_undershoot_fisher_mass():
    base = {"w": vector([0, 0, 0])}
    order = torch.randperm(3, generator=torch.Generator().manual_seed(52520))
    delta = {"w": vector([0, 0, 0])}
    delta["w"][order] = vector([1, 3, 2])
    merged, stats = study.random_mass_reversion_merge(base, [delta], 4/14)
    assert stats["eps_realized"] == 1/14
    assert merged["w"][order].tolist() == [0, 3, 2]


def test_euclidean_cross_term_and_cancellation():
    a = {"w": vector([1, 2]), "v": vector([2])}
    b = {"w": vector([2, -1]), "v": vector([1])}
    cross, cos = study.compute_euclid_cross_term_share(a, b)
    assert cross == pytest.approx(4 / 19)
    assert cos == pytest.approx(2 / math.sqrt(9 * 6))
    neg = {k: -v for k, v in a.items()}
    assert study.compute_euclid_cross_term_share(a, neg) == (None, -1)
    base = {k: torch.zeros_like(v) for k, v in a.items()}
    merged, stats = study.fisher_mass_reversion_merge(base, [a, neg], base)
    assert stats["eps_realized"] == stats["l2_from_base"] == stats["l2_from_add"] == 0
    assert stats["prop1_advantage"] is False
    torch.testing.assert_close(merged, base)


def test_quadratic_fisher_toy_reduces_drift_by_at_least_75_percent_vs_both_controls():
    n = 400
    base = {"w": torch.zeros(n, dtype=torch.float64)}
    d = {"w": torch.ones_like(base["w"])}
    order = torch.randperm(n, generator=torch.Generator().manual_seed(52520))
    hot = order[-12:]
    f = {"w": torch.ones_like(base["w"])}
    f["w"][hot] = 1_000_000
    fish, diag = study.fisher_mass_reversion_merge(base, [d], f)
    scaled = study.scaled_ta_matched_dist(base, [d], diag["eps_realized"])
    random, random_diag = study.random_mass_reversion_merge(base, [d], diag["eps_realized"])

    def drift(weights):
        return 0.5 * (f["w"] * weights["w"].square()).sum().item()

    assert diag["eps_realized"] == random_diag["eps_realized"] == 0.03
    assert diag["top_0p25pct_mass_drift_share"] == pytest.approx(1_000_000 / 12_000_388)
    assert diag["predicted_drift_removed_R_eps"] == pytest.approx(1 - drift(fish) / drift(d))
    assert diag["prop1_advantage"]
    assert drift(fish) <= 0.25 * min(drift(scaled), drift(random))


@pytest.mark.parametrize("eps", [True, False, None, math.nan, math.inf, -0.1, 1.1, "0.03"])
def test_invalid_fraction_rejected_by_all_merges(eps):
    w = {"w": vector([1])}
    for merge in (
        lambda: study.fisher_mass_reversion_merge(w, [w], w, eps),
        lambda: study.scaled_ta_matched_dist(w, [w], eps),
        lambda: study.random_mass_reversion_merge(w, [w], eps),
    ):
        with pytest.raises(ValueError):
            merge()


@pytest.mark.parametrize("bad", [
    {"wrong": vector([1])}, {"w": vector([1, 2])}, {"w": vector([math.nan])},
    {"w": torch.tensor([True])}, {"w": "not tensor"},
])
def test_invalid_tensor_maps(bad):
    w = {"w": vector([1])}
    with pytest.raises(ValueError):
        study.fisher_mass_reversion_merge(w, [w], bad)
    with pytest.raises(ValueError):
        study.compute_euclid_cross_term_share(w, bad)


def test_negative_or_missing_fisher_invalid_seed_and_empty_branches():
    w = {"w": vector([1])}
    with pytest.raises(ValueError):
        study.fisher_mass_reversion_merge(w, [w], {"w": vector([-1])})
    with pytest.raises(ValueError):
        study.fisher_mass_reversion_merge(w, [w], None)
    with pytest.raises(ValueError):
        study.random_mass_reversion_merge(w, [w], 0.03, seed=True)
    with pytest.raises(ValueError):
        study.scaled_ta_matched_dist(w, [], 0.03)


def test_fp64_accumulation_preserves_small_prefix_mass():
    base = {"w": torch.zeros(3, dtype=torch.float32)}
    d = {"w": torch.tensor([65536., 1., 1.])}
    f = {"w": torch.tensor([0., 2., 1.])}
    merged, diag = study.fisher_mass_reversion_merge(base, [d], f, 1 / (2**32 + 2))
    assert diag["eps_realized"] == 1 / (2**32 + 2)
    assert merged["w"].tolist() == [65536., 0., 1.]


@pytest.mark.parametrize("token", ["H100", "h200", "A100", "B200", "L4", "T4", "V100",
                                   "NVIDIA", "80 GB", "141 GB", "141GiB", "80gb"])
def test_json_hardware_hygiene(token):
    with pytest.raises(ValueError, match="hardware"):
        check_hygiene_json(json.dumps({"hardware": "one cloud GPU", "nested": [token]}))
    check_hygiene_json(json.dumps({"hardware": "one cloud GPU", "status": "DONE"}))


def test_json_hygiene_unescapes_before_checking():
    with pytest.raises(ValueError, match="hardware"):
        check_hygiene_json(r'{"note":"\u0048200"}')


class DryScorer:
    def score(self, ids, texts):
        assert len(ids) == len(texts)
        pattern = [(1, "pass", True), (0, "wrong", True),
                   (0, "no_code", False), (0, "syntax", True)]
        return [pattern[i % 4] for i in range(len(ids))]


def exercise_dry_backbone(model, tok, routers, train_pref, eval_pref, train_rl):
    """Exercise the real dry-36B training and evaluation helper chain."""
    from muon_learner_s28 import MuonLearner36B
    from pipeline_s46 import snapshot_active_weights
    from pipeline_s49 import apply_q_restore_from_snap
    from pref_s38 import encode_pref_pair, eval_pref_split, paired_bootstrap_ci
    from pref_s40 import build_echo_probe_tensors, compute_echo_metrics, extract_hidden_probe
    from train_s28 import TinyStubTokenizer, tokenize

    class DryTokenizer(TinyStubTokenizer):
        def encode(self, text, add_special_tokens=False):
            return [20 + (ord(ch) % 200) for ch in text[:16]]

    if isinstance(tok, TinyStubTokenizer):
        tok = DryTokenizer()
    torch.set_num_threads(2)
    model.config.use_cache = False
    learner = MuonLearner36B(model)
    route = study._fresh_muon(learner)
    assert route["ns_steps"] == 5 and route["adamw_params"] == 0 and route["partition_qkv"]
    base = snapshot_active_weights(learner)
    fisher = study.compute_base_diagonal_fisher_36b(
        model, learner, tok, train_pref, train_rl, n_per_domain=1, max_new=2,
    )
    assert fisher.keys() == base.keys()
    assert all(f.dtype == torch.float32 and f.device.type == "cpu" for f in fisher.values())
    assert sum(f.count_nonzero() for f in fisher.values()) > 0
    assert all(p.grad is None for p in learner.params)
    drift = study.build_drift_eval_cache_36b(model, tok, eval_pref, n_prompts=1, max_new=3)
    assert drift[0]["base_logp_fp16"].dtype == torch.float16
    assert study.measure_forward_kl_drift_36b(model, drift) == pytest.approx(0, abs=1e-9)

    encoded = [encode_pref_pair(tok, r, 32) for r in eval_pref[:1]]
    ids, mask = build_echo_probe_tensors(encoded, n_pairs=1, seq_len=24)
    baseline_hidden = extract_hidden_probe(model, ids, "cpu", batch_size=2)
    _, refs = eval_pref_split(model, encoded, "cpu", ref_scores=None)
    fit = study._train_simpo(model, learner, [encode_pref_pair(tok, train_pref[0], 32)],
                             n_steps=1, batch_size=1)
    assert len(fit) == 1 and fit[0]["grad_norm"] > 0
    s2 = snapshot_active_weights(learner)
    study._fresh_muon(learner, base)
    held = tokenize(tok, train_rl[:1])
    rl = study._train_rlvr(model, routers, tok, DryScorer(), learner, [held], horizon=2)
    assert rl[0]["mixed_groups"] == 1 and rl[0]["optimizer_updates"] == 2
    s3 = snapshot_active_weights(learner)
    deltas = [{name: s[name] - base[name] for name in base} for s in (s2, s3)]
    merged, diag = study.fisher_mass_reversion_merge(base, deltas, fisher)
    scaled = study.scaled_ta_matched_dist(base, deltas, diag["eps_realized"])
    rnd, rnd_diag = study.random_mass_reversion_merge(base, deltas, diag["eps_realized"])
    assert rnd.keys() == scaled.keys() == merged.keys()
    assert rnd_diag["eps_realized"] <= diag["eps_realized"] + 1e-12
    study._copy_active(learner, merged)
    drift_nats = study.measure_forward_kl_drift_36b(model, drift)
    assert drift_nats > 0
    # Independently compute full-vocab KL from the full-model logits in FP64.
    item = drift[0]
    study._copy_active(learner, base)
    with torch.no_grad():
        lp0 = model(input_ids=item["ids"], use_cache=False).logits[0, item["plen"]-1:-1].double().log_softmax(-1)
        study._copy_active(learner, merged)
        lp1 = model(input_ids=item["ids"], use_cache=False).logits[0, item["plen"]-1:-1].double().log_softmax(-1)
    expected = (lp0.exp() * (lp0 - lp1)).sum(-1).mean().item()
    assert drift_nats == pytest.approx(expected, rel=0.003, abs=1e-10)
    study._copy_active(learner, study.scaled_ta_matched_dist(base, deltas, 0))
    info = apply_q_restore_from_snap(learner, base)
    assert info["restored_matrices"] == 1
    versions = [(p, p._version, p.data_ptr()) for p in model.parameters() if not p.requires_grad]
    assert study._freeze_report(learner, versions)["frozen_routed_digest"]["pass"]
    pref, _ = eval_pref_split(model, encoded, "cpu", ref_scores=refs)
    assert pref["n_pairs"] == 1
    now = extract_hidden_probe(model, ids, "cpu", batch_size=2)
    echo = compute_echo_metrics(now, baseline_hidden, mask, model.lm_head.weight)
    assert echo["common_mode_norm"] >= 0
    code = study._eval_code(model, routers, tok, DryScorer(), held,
                            lambda name, make: make(), "dry", lambda: None, horizon=2)
    assert code["samples"] == 4 and code["pass@1"] == 0.25
    assert paired_bootstrap_ci([1.0, 0.0], [0.0, 0.0])["diff"] == 0.5
    return {"dry_kl_nats": drift_nats, "dry_rl_updates": rl[0]["optimizer_updates"]}


def test_real_dry_backbone_helper_chain():
    train_s28 = pytest.importorskip("train_s28")
    make_policy_36b = train_s28.make_policy_36b

    model, tok, routers = make_policy_36b(Path("."), dry=True)
    train_pref = [{"id": "p", "prompt": "Explain gravity.", "chosen": "A force.", "rejected": "No idea."}]
    eval_pref = [{"id": "e", "prompt": "Count vowels.", "chosen": "Five.", "rejected": "Two."}]
    train_rl = [{"id": "r", "text": "Read an integer and print its square."}]
    exercise_dry_backbone(model, tok, routers, train_pref, eval_pref, train_rl)


def test_seven_arm_resume_reuses_branches_and_code_chunks(monkeypatch):
    import tempfile

    pipeline_s49 = pytest.importorskip("pipeline_s49")
    pref_s38 = pytest.importorskip("pref_s38")
    pref_s40 = pytest.importorskip("pref_s40")
    study_io = pytest.importorskip("study_io")
    train_s28 = pytest.importorskip("train_s28")
    MuonLearner36B = pytest.importorskip("muon_learner_s28").MuonLearner36B
    from verify_s52 import verify

    class LocalVerifier:
        def __init__(self, *_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

    original_routing = MuonLearner36B.routing_summary

    def routing(learner):
        return {**original_routing(learner), "muon_matrices": 120}

    train_pref = [{"id": f"p{i}", "prompt": f"Explain {i}.", "chosen": "Yes.", "rejected": "No."}
                  for i in range(192)]
    eval_pref = [{"id": f"e{i}", "prompt": f"Recall {i}.", "chosen": "Yes.", "rejected": "No."}
                 for i in range(128)]
    train_rl = [{"id": f"r{i}", "text": f"Print {i}."} for i in range(32)]
    held_rl = [{"id": f"h{i}", "text": f"Count to {i}."} for i in range(64)]
    orig_make = train_s28.make_policy_36b
    calls = {"s2": 0, "s3": 0, "fisher": 0}
    code_calls = []
    pause_at = 6  # Interrupt the second code chunk of the Fisher arm.

    def fit(learner, key, n, scale):
        calls[key] += 1
        with torch.no_grad():
            for tensor, master in zip(learner.params, learner.masters, strict=True):
                master.add_(scale)
                tensor.copy_(master)
        return [{"epochs": [{"teacher_route_flip_rate": 0.0}]} for _ in range(n)]

    def fisher(model, learner, *_args, **_kw):
        calls["fisher"] += 1
        return {name: torch.ones_like(w) for name, w in zip(learner.active_names, learner.masters)}

    def code(model, routers, tok, scorer, data, **kw):
        code_calls.append(kw["seed"])
        if len(code_calls) == pause_at:
            raise TimeoutError("test interruption")
        n = len(data)
        return {"success_counts": [1] * n, "outcomes": {"pass": n, "wrong": 3 * n},
                "samples": n * 4, "extractable": 1.0, "truncation": 0.0, "seconds": 0.01}

    def kl(model, *_args, **_kw):
        with torch.no_grad():
            return next(p for p in model.parameters() if p.requires_grad).float().square().mean().item()

    original_restore = pipeline_s49.apply_q_restore_from_snap

    def restore(learner, weights):
        info = original_restore(learner, weights)
        assert info["restored_matrices"] == 1
        return {**info, "restored_matrices": 10}

    pref = {"n_pairs": 128, "pref_acc_mean": 0.5, "per_pair_wins_mean": [0, 1] * 64}
    monkeypatch.setattr(train_s28, "make_policy_36b", lambda path, dry: orig_make(path, dry=True))
    monkeypatch.setattr(train_s28, "DetailedVerifier", LocalVerifier)
    monkeypatch.setattr(train_s28, "eval_policy_36b", code)
    monkeypatch.setattr(MuonLearner36B, "routing_summary", routing)
    monkeypatch.setattr(study_io, "verify", lambda src: (train_rl, held_rl))
    monkeypatch.setattr(pref_s38, "verify_pref_inputs", lambda src: (train_pref, eval_pref))
    monkeypatch.setattr(pref_s38, "encode_pref_pair", lambda *args: {})
    monkeypatch.setattr(pref_s38, "eval_pref_split", lambda *args: (pref, []))
    monkeypatch.setattr(pref_s40, "build_echo_probe_tensors", lambda *a, **kw: (None, None))
    monkeypatch.setattr(pref_s40, "extract_hidden_probe", lambda *args: torch.zeros(1))
    monkeypatch.setattr(pref_s40, "compute_echo_metrics", lambda *args: {"common_mode_norm": 0.0})
    monkeypatch.setattr(pipeline_s49, "apply_q_restore_from_snap", restore)
    monkeypatch.setattr(study, "compute_base_diagonal_fisher_36b", fisher)
    monkeypatch.setattr(study, "build_drift_eval_cache_36b", lambda *a, **kw: ["dry"])
    monkeypatch.setattr(study, "measure_forward_kl_drift_36b", kl)
    monkeypatch.setattr(study, "_train_simpo", lambda model, learner, *a, **kw: fit(learner, "s2", 24, 0.001))
    monkeypatch.setattr(study, "_train_rlvr", lambda m, r, t, s, l, *a, **kw: fit(l, "s3", 4, 0.002))

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        inputs = root / "inputs"
        inputs.mkdir()
        for name in (*study_io.PINS, *pref_s38.PREF_PINS):
            (inputs / name).touch()
        first = study.run_study52(root, root)
        assert first["status"] == "STOPPED"
        assert first["arms_completed"] == list(study.ARMS[:2])
        assert calls == {"s2": 1, "s3": 1, "fisher": 1}
        assert code_calls == [5252, 5284] * 3
        second = study.run_study52(root, root)
        assert second["status"] == "DONE"
        assert second["arms_completed"] == list(study.ARMS)
        assert calls == {"s2": 1, "s3": 2, "fisher": 1}
        assert code_calls[pause_at:] == [5284] + [5252, 5284] * 4
        assert verify(root / "out")["manifest_ok"] == 10
        assert study.run_study52(root, root) == second


def test_repo_sys_path_and_hybrid_optim_import():
    import importlib
    import inspect
    import sys

    assert study.TEAM == study.HERE.parents[1]
    assert (study.TEAM / "rl-loop").is_dir() and str(study.TEAM / "rl-loop") in sys.path
    assert (study.TEAM / "capstone").is_dir() and str(study.TEAM / "capstone") in sys.path
    assert importlib.import_module("hybrid_optim") is not None
    sig = inspect.signature(study.run_study52)
    assert sig.parameters["max_seconds"].default == 3500
    assert sig.parameters["cap_usd"].default == 5.20


def test_learner_import_on_stack():
    muon_learner = pytest.importorskip("muon_learner_s28")
    assert hasattr(muon_learner, "MuonLearner36B")
