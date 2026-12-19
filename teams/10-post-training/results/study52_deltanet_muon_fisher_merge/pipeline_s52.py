"""Study 52: parallel SimPO + RLVR composition with base-Fisher reversion."""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
import hashlib
from itertools import combinations
import json
import math
from numbers import Real
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
from typing import Any

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
TEAM = HERE.parents[1]
for path in (
    TEAM / "rl-loop", TEAM / "capstone", TEAM / "rl-data",
    STUDIES / "study49_deltanet_normgate_stage_order",
    STUDIES / "study46_deltanet_s2_to_s3_composition",
    STUDIES / "study40_deltanet_echo_amnesia_hiddencfa",
    STUDIES / "study38_deltanet_35b_muon_pref_cfa",
    STUDIES / "study28_qwen36_35b_deltanet_muon_rlvr",
):
    if path.is_dir() and str(path) not in sys.path:
        sys.path.append(str(path))

MODEL_REPO = "Qwen/Qwen3.6-35B-A3B"
MODEL_REV = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
SEED = CODE_EVAL_SEED = 5252
FISHER_SEED, DRIFT_SEED, RANDOM_SEED = 52521, 52522, 52520
S2_STEPS, S2_BATCH_PAIRS = 24, 8
S3_STEPS, S3_PPS, S3_K, S3_MAX_NEW = 4, 8, 4, 768
MUON_LR, NS_STEPS = 1e-4, 5
FISHER_BUDGET = 0.03
HARDWARE = "one cloud GPU"
ARMS = (
    "Base_36B", "Par_Add", "Par_FisherRevert_3pct", "Par_ScaledTA_MatchedDist",
    "Par_RandomRevert_3pct", "Par_Add_QRestore", "Seq_S2_to_S3_Plain",
)
MODULE_GROUPS = ("linear_attn", "self_attn.q_proj", "self_attn.{k,v,o}", "other")
TensorMap = Mapping[str, torch.Tensor]


def _fraction(value: Real, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a real number in [0, 1]")
    return float(value)


def _positive_int(value: int, name: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _validate_maps(first: TensorMap, others: Sequence[TensorMap], *, nonnegative_last=False) -> None:
    if not isinstance(first, Mapping) or not first or any(
        not isinstance(k, str) or not k for k in first
    ):
        raise ValueError("expected a nonempty mapping of named tensors")
    ref = next(iter(first.values()))
    if not isinstance(ref, torch.Tensor):
        raise ValueError("expected floating-point tensors")
    flags = []
    for index, tensors in enumerate((first, *others)):
        if not isinstance(tensors, Mapping) or tensors.keys() != first.keys():
            raise ValueError("tensor mappings must have identical keys")
        for name, tensor in tensors.items():
            if (not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point()
                    or tensor.layout != torch.strided or tensor.device != ref.device
                    or tensor.numel() == 0 or tensor.shape != first[name].shape):
                raise ValueError(f"invalid shape, dtype, layout or device for {name}")
            flags.append(torch.isfinite(tensor).all())
            if nonnegative_last and index == len(others):
                flags.append(tensor.amin().ge(0))
    if not torch.stack(flags).all().item():
        raise ValueError("tensors must be finite and Fisher sensitivities nonnegative")


def _validate_merge(base, deltas, fisher_diag=None) -> None:
    if not isinstance(deltas, Sequence) or isinstance(deltas, (str, bytes)) or not deltas:
        raise ValueError("deltas must be a nonempty sequence of tensor mappings")
    _validate_maps(base, (*deltas, fisher_diag) if fisher_diag is not None else deltas,
                   nonnegative_last=fisher_diag is not None)


def _combined_delta(base: TensorMap, deltas: Sequence[TensorMap]) -> dict[str, torch.Tensor]:
    combined = {}
    for name in base:
        total = deltas[0][name].to(dtype=torch.float64, copy=True)
        for branch in deltas[1:]:
            total.add_(branch[name])
        combined[name] = total
    return combined


def _checked_norm_sq(mass: torch.Tensor) -> float:
    norm_sq = mass.sum().item()
    if not math.isfinite(norm_sq):
        raise ValueError("squared update mass exceeds FP64 range")
    return norm_sq


def _prefix(prefix_mass: torch.Tensor, norm_sq: float, fraction: float) -> int:
    if fraction == 1 or norm_sq == 0:
        return prefix_mass.numel()
    return int(torch.searchsorted(prefix_mass, fraction * norm_sq, right=True).item())


def _module_group(name: str) -> str:
    parts = name.split(".")
    if "linear_attn" in parts:
        return MODULE_GROUPS[0]
    if "self_attn" in parts:
        proj = parts[parts.index("self_attn") + 1:]
        if proj and proj[0] == "q_proj":
            return MODULE_GROUPS[1]
        if proj and proj[0] in {"k_proj", "v_proj", "o_proj"}:
            return MODULE_GROUPS[2]
    return MODULE_GROUPS[3]


def _merged_weights(base: TensorMap, update: TensorMap) -> dict[str, torch.Tensor]:
    merged = {name: (update[name] + weight).to(weight.dtype) for name, weight in base.items()}
    if not torch.stack([x.isfinite().all() for x in merged.values()]).all().item():
        raise ValueError("merged weights exceed output dtype range")
    return merged


def _mass_reversion(base, deltas, fraction, *, fisher=None, seed=None):
    _validate_merge(base, deltas, fisher)
    base = dict(sorted(base.items()))
    combined = _combined_delta(base, deltas)
    sizes = [t.numel() for t in combined.values()]
    # One global ordering, including zero-update coordinates. Stable Fisher ties
    # follow a canonical parameter-name order, then flattened coordinate order.
    device = next(iter(base.values())).device
    mass = torch.empty(sum(sizes), dtype=torch.float64, device=device)
    for part, delta in zip(mass.split(sizes), combined.values(), strict=True):
        torch.square(delta.reshape(-1), out=part)
    norm_sq = _checked_norm_sq(mass)
    if fisher is not None:
        sensitivities = torch.cat([fisher[name].reshape(-1) for name in base])
        order = torch.argsort(sensitivities, descending=True, stable=True)
        del sensitivities
    else:
        order = torch.randperm(mass.numel(), device=device,
                               generator=torch.Generator(device=device).manual_seed(seed))
    prefix_mass = mass[order].cumsum(0)
    selected = _prefix(prefix_mass, norm_sq, fraction)
    selected_top = _prefix(prefix_mass, norm_sq, 0.0025) if fisher is not None else 0
    del prefix_mass
    mask = torch.zeros_like(mass, dtype=torch.bool)
    mask[order[:selected]] = True
    top_mask = None
    if fisher is not None:
        top_mask = torch.zeros_like(mask)
        top_mask[order[:selected_top]] = True
    del order

    # Reduce selected mass in the same FP64 precision as the prefix calculation.
    diag: dict[str, Any] = {"eps_budget": fraction, "reverted_coord_frac": selected / mass.numel()}
    group_mass = {name: [] for name in MODULE_GROUPS}
    group_drift = {name: [] for name in MODULE_GROUPS}
    removed_parts, kept_parts, fisher_total, fisher_removed, fisher_top = [], [], [], [], []
    top_parts = top_mask.split(sizes) if top_mask is not None else (None,) * len(sizes)
    for name, part, reverted, top in zip(base, mass.split(sizes), mask.split(sizes), top_parts, strict=True):
        removed = part.masked_fill(~reverted, 0).sum()
        removed_parts.append(removed)
        kept_parts.append(part.masked_fill(reverted, 0).sum())
        if fisher is not None:
            weighted = part * fisher[name].reshape(-1)
            group = _module_group(name)
            weighted_removed = weighted.masked_fill(~reverted, 0).sum()
            group_mass[group].append(removed)
            group_drift[group].append(weighted_removed)
            fisher_total.append(weighted.sum())
            fisher_removed.append(weighted_removed)
            fisher_top.append(weighted.masked_fill(~top, 0).sum())
        combined[name].masked_fill_(reverted.reshape(base[name].shape), 0)

    def sum_parts(parts):
        return torch.stack(parts).sum() if parts else mass.new_zeros(())

    diagnostics = [sum_parts(removed_parts), sum_parts(kept_parts)]
    if fisher is not None:
        diagnostics.extend(sum_parts(parts) for parts in (fisher_total, fisher_removed, fisher_top))
        diagnostics.extend(sum_parts(parts) for parts in (*group_mass.values(), *group_drift.values()))
    removed_sq, kept_sq, *fisher_stats = torch.stack(diagnostics).tolist()
    if not all(map(math.isfinite, (removed_sq, kept_sq, *fisher_stats))):
        raise ValueError("weighted update mass exceeds FP64 range")
    realized = min(removed_sq / norm_sq, 1.0) if norm_sq else 0.0
    diag.update(eps_realized=realized, l2_from_base=math.sqrt(kept_sq), l2_from_add=math.sqrt(removed_sq))
    if fisher is not None:
        total, removed, top, *by_module = fisher_stats
        masses, drifts = by_module[:len(MODULE_GROUPS)], by_module[len(MODULE_GROUPS):]
        ratio = removed / total if total else 0.0
        threshold = 2 * math.sqrt(realized) - realized
        diag.update(
            predicted_drift_removed_R_eps=ratio,
            prop1_scaling_threshold=threshold,
            prop1_advantage=ratio > threshold,
            top_0p25pct_mass_drift_share=top / total if total else 0.0,
            module_group_breakdown={
                name: {"reverted_squared_update_mass": value,
                       "share_of_reverted_mass": value / removed_sq if removed_sq else 0.0,
                       "share_of_predicted_drift_removed": drift / removed if removed else 0.0}
                for name, value, drift in zip(MODULE_GROUPS, masses, drifts, strict=True)
            },
        )
    return _merged_weights(base, combined), diag


@torch.no_grad()
def fisher_mass_reversion_merge(base, deltas, fisher_diag, eps_budget=0.03):
    """Apply Algorithm 1 in arXiv:2612.24751 and report ideal update geometry."""
    fraction = _fraction(eps_budget, "eps_budget")
    if fisher_diag is None:
        raise ValueError("a Fisher diagonal is required")
    return _mass_reversion(base, deltas, fraction, fisher=fisher_diag)


@torch.no_grad()
def scaled_ta_matched_dist(base, deltas, eps_realized):
    """Uniform task arithmetic at the same ideal squared distance from addition."""
    scale = 1.0 - math.sqrt(_fraction(eps_realized, "eps_realized"))
    _validate_merge(base, deltas)
    combined = _combined_delta(base, deltas)
    for update in combined.values():
        update.mul_(scale)
    return _merged_weights(base, combined)


@torch.no_grad()
def random_mass_reversion_merge(base, deltas, eps_realized, seed=RANDOM_SEED):
    """Revert the longest prefix of a seeded uniform coordinate permutation."""
    fraction = _fraction(eps_realized, "eps_realized")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    return _mass_reversion(base, deltas, fraction, seed=seed)


@torch.no_grad()
def compute_euclid_cross_term_share(delta_a, delta_b):
    """Return (2<a,b>/||a+b||², cosine); use None for undefined ratios."""
    _validate_maps(delta_a, (delta_b,))
    terms = []
    for name, ta in delta_a.items():
        a, b = ta.reshape(-1).double(), delta_b[name].reshape(-1).double()
        d = a + b
        terms.append(torch.stack((torch.dot(a, b), torch.dot(a, a), torch.dot(b, b), torch.dot(d, d))))
    dot, a_sq, b_sq, d_sq = torch.stack(terms).sum(dim=0).tolist()
    if not all(map(math.isfinite, (dot, a_sq, b_sq, d_sq))):
        raise ValueError("cross-term exceeds FP64 range")
    return (2 * (dot / d_sq) if d_sq else None,
            (dot / math.sqrt(a_sq)) / math.sqrt(b_sq) if a_sq and b_sq else None)


def _prompt_key(text: str) -> str:
    return " ".join(text.split()).casefold()


def _sample_unique(rows, field, n, rng, forbidden=()):
    excluded = set(forbidden)
    selected = []
    for row in rng.sample(rows, len(rows)):
        key = _prompt_key(row[field])
        if key and key not in excluded:
            selected.append(row)
            excluded.add(key)
            if len(selected) == n:
                return selected
    raise ValueError(f"expected {n} distinct eligible {field} prompts")


def _pref_prompt(tokenizer, text):
    from train_s28 import _apply_chat_template

    tokens = _apply_chat_template(tokenizer, [{"role": "user", "content": text}])
    if hasattr(tokens, "input_ids"):
        tokens = tokens.input_ids
    if tokens and isinstance(tokens[0], (list, tuple)):
        tokens = tokens[0]
    return [int(t) for t in tokens]


@torch.no_grad()
def _base_response(model, tokenizer, prompt, max_new):
    if not prompt:
        raise ValueError("base prompt tokenized to an empty sequence")
    device = next(model.parameters()).device
    ids = torch.tensor([prompt], dtype=torch.long, device=device)
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    seq = model.generate(
        input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new,
        use_cache=True, disable_compile=True, do_sample=False, temperature=1.0, top_p=1.0,
        top_k=50, eos_token_id=eos, pad_token_id=pad, return_dict_in_generate=False,
    )
    if seq.shape[1] <= len(prompt):
        raise RuntimeError("base generation produced no response tokens")
    return seq


@contextmanager
def _checkpoint_backbone(model, *, enabled):
    if not enabled:
        yield
        return
    was_training = model.training
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    try:
        yield
    finally:
        model.gradient_checkpointing_disable()
        model.train(was_training)


def compute_base_diagonal_fisher_36b(
    model, learner, tokenizer, pref_train, rl_train, *, n_per_domain=8, max_new=128,
    seed=FISHER_SEED, forbidden_prompt_keys=(), check_deadline=lambda: None,
):
    """Estimate the diagonal using per-example response-only scores on the frozen base."""
    from pref_s38 import branch_logp
    from train_s28 import tokenize

    _positive_int(n_per_domain, "n_per_domain")
    _positive_int(max_new, "max_new")
    _positive_int(seed, "seed")
    rng = random.Random(seed)
    pref = _sample_unique(pref_train, "prompt", n_per_domain, rng, forbidden_prompt_keys)
    rl = _sample_unique(rl_train, "text", n_per_domain, rng,
                        (*forbidden_prompt_keys, *(_prompt_key(r["prompt"]) for r in pref)))
    prompts = [_pref_prompt(tokenizer, r["prompt"]) for r in pref]
    prompts.extend(ids for _, ids in tokenize(tokenizer, rl))
    params = list(learner.params)
    if not params or any(not p.requires_grad for p in params):
        raise ValueError("Fisher requires the configured active Muon parameters")
    acc = [torch.zeros_like(p, dtype=torch.float32) for p in params]
    device = params[0].device
    was_training = model.training
    model.eval()
    for p in params:
        p.grad = None
    try:
        for prompt in prompts:
            check_deadline()
            ids = _base_response(model, tokenizer, prompt, max_new)[0].tolist()
            # Checkpoint the real backbone during the gradient pass. The pinned
            # backbone uses zero dropout; generation itself always uses eval mode.
            with torch.enable_grad(), _checkpoint_backbone(
                model, enabled=device.type == "cuda" and hasattr(model, "gradient_checkpointing_enable")
            ):
                _, mean_logp, _ = branch_logp(model, ids, len(prompt), device)
                grads = torch.autograd.grad(mean_logp, params, allow_unused=True)
            with torch.no_grad():
                for dst, grad in zip(acc, grads, strict=True):
                    if grad is not None:
                        g32 = grad.float()
                        dst.addcmul_(g32, g32, value=0.5 / n_per_domain)
                del grads, mean_logp
    finally:
        for p in params:
            p.grad = None
        model.train(was_training)
    if not torch.stack([x.isfinite().all() for x in acc]).all().item():
        raise RuntimeError("nonfinite_fisher")
    return {name: value.cpu() for name, value in zip(learner.active_names, acc, strict=True)}


def _response_hidden(model, ids, plen):
    from pref_s38 import text_backbone

    return text_backbone(model)(input_ids=ids, use_cache=False).last_hidden_state[0, plen-1:-1]


@torch.no_grad()
def build_drift_eval_cache_36b(
    model, tokenizer, pref_eval, *, n_prompts=32, max_new=128, seed=DRIFT_SEED,
    check_deadline=lambda: None,
):
    """Keep fixed Base continuations, FP16 log-probs, and unquantized predictor states on CPU."""
    _positive_int(n_prompts, "n_prompts")
    _positive_int(max_new, "max_new")
    _positive_int(seed, "seed")
    rows = _sample_unique(pref_eval, "prompt", n_prompts, random.Random(seed))
    model.eval()
    records = []
    for row in rows:
        check_deadline()
        prompt = _pref_prompt(tokenizer, row["prompt"])
        ids = _base_response(model, tokenizer, prompt, max_new)
        hidden = _response_hidden(model, ids, len(prompt))
        base_logp = torch.cat([
            F.log_softmax(model.lm_head(h).float(), dim=-1).to(device="cpu", dtype=torch.float16)
            for h in hidden.split(16)
        ])
        records.append({"ids": ids.cpu(), "plen": len(prompt), "base_hidden": hidden.cpu(),
                        "base_logp_fp16": base_logp})
    return records


@torch.no_grad()
def measure_forward_kl_drift_36b(model, drift_cache, *, check_deadline=lambda: None):
    """Token-weighted, full-vocab forward KL with FP32 log-probs and reduction.

    Reproject Base predictor states through the frozen head to avoid the FP16
    cache's quantization floor. Each 16-token slice contains the whole vocab.
    """
    if not drift_cache:
        raise ValueError("drift cache is empty")
    model.eval()
    device = next(model.parameters()).device
    prompt_sums, tokens = [], 0
    for row in drift_cache:
        check_deadline()
        hidden = _response_hidden(model, row["ids"].to(device), row["plen"])
        base_hidden = row["base_hidden"].to(device)
        cache_shape = row["base_logp_fp16"].shape
        if hidden.shape != base_hidden.shape or cache_shape[0] != hidden.shape[0] or not hidden.shape[0]:
            raise ValueError("drift cache response shape mismatch")
        prompt_kl = torch.zeros((), dtype=torch.float32, device=device)
        for hb, ha in zip(base_hidden.split(16), hidden.split(16), strict=True):
            lp0 = F.log_softmax(model.lm_head(hb).float(), dim=-1)
            lp1 = F.log_softmax(model.lm_head(ha).float(), dim=-1)
            if lp0.shape[-1] != cache_shape[-1]:
                raise ValueError("drift cache vocab mismatch")
            # Convex form of KL: sum(q-p-p*log(q/p)). Use expm1 near
            # equality so rounding in the normalization cannot dominate drift.
            d = lp1 - lp0
            p = lp0.exp()
            small = d.abs() <= 0.05
            near = torch.where(small, d, 0)
            # Taylor through the sixth power avoids cancellation in expm1(d)-d.
            curved = near.square() * (0.5 + near * (1/6 + near * (1/24 + near * (1/120 + near/720))))
            prompt_kl += torch.where(small, p * curved, lp1.exp() - p * (1 + d)).sum()
        prompt_sums.append(prompt_kl)
        tokens += hidden.shape[0]
    value = (torch.stack(prompt_sums).sum() / tokens).item()
    if not math.isfinite(value) or value < 0:
        raise RuntimeError("invalid_forward_kl")
    return value


def _train_simpo(model, learner, encoded, *, n_steps=S2_STEPS, batch_size=S2_BATCH_PAIRS,
                 check_deadline=lambda: None):
    from pref_s38 import branch_logp, simpo_pair_loss

    device = next(model.parameters()).device
    model.train()
    logs = []
    with _checkpoint_backbone(
        model, enabled=device.type == "cuda" and hasattr(model, "gradient_checkpointing_enable")
    ):
        for step in range(n_steps):
            check_deadline()
            batch = encoded[step * batch_size:(step + 1) * batch_size]
            if len(batch) != batch_size:
                raise ValueError("short SimPO training batch")
            loss_sum = margin_sum = 0.0
            for item in batch:
                _, c_mean, _ = branch_logp(model, item["chosen_ids"], item["chosen_plen"], device)
                _, r_mean, _ = branch_logp(model, item["rejected_ids"], item["rejected_plen"], device)
                loss, margin = simpo_pair_loss(c_mean, r_mean)
                (loss / batch_size).backward()
                loss_sum += float(loss.detach()) / batch_size
                margin_sum += margin / batch_size
            gn, skipped = learner.update()
            if not math.isfinite(loss_sum) or not math.isfinite(gn):
                raise RuntimeError("nonfinite_simpo")
            logs.append({"step": step + 1, "loss": loss_sum, "margin": margin_sum,
                         "grad_norm": gn, "zero_grad_skipped": skipped})
    model.eval()
    return logs


def _train_rlvr(model, routers, tokenizer, scorer, learner, batches, *,
                horizon=S3_MAX_NEW, check_deadline=lambda: None):
    from pipeline_s49 import train_rlvr_step_s49

    model.eval()
    logs = []
    for step, batch in enumerate(batches):
        check_deadline()
        try:
            event = train_rlvr_step_s49(
                model, routers, tokenizer, scorer, learner, batch, step,
                cfa_cache=None, cfa_lambda=0.0, horizon=horizon, seed=SEED,
            )
        finally:
            # The upstream step installs this hook for checkpointed replay.
            if getattr(model, "_require_grads_hooks", None) or hasattr(model, "_require_grads_hook"):
                model.disable_input_require_grads()
        if any(ep["teacher_route_flip_rate"] != 0.0 for ep in event["epochs"]):
            raise RuntimeError("route_replay_mismatch")
        logs.append(event)
    return logs


def _freeze_report(learner, frozen_versions, *, displacement=True):
    from muon_learner_s28 import fast_frozen_digest

    _check_frozen_versions(frozen_versions)
    report = {}
    for label, tensors, before in (
        ("routed", learner.routed_named, learner.routed_digest_before),
        ("shared", [(name, p) for name, _, p in learner.shared_named], learner.shared_digest_before),
    ):
        after = fast_frozen_digest(tensors)
        if before != after:
            raise RuntimeError(f"frozen_{label}_digest_changed")
        report[f"frozen_{label}_digest"] = {"before": before, "after": after, "pass": True}
    if displacement:
        with torch.no_grad():
            master_sq = []
            policy_sq = []
            for name, master, param in zip(learner.active_names, learner.masters, learner.params, strict=True):
                base = learner.initial[name].double()
                master_sq.append((master.double() - base).square().sum())
                policy_sq.append((param.double() - base).square().sum())
            a, b = torch.stack((torch.stack(master_sq).sum(), torch.stack(policy_sq).sum())).tolist()
        report.update(delta_frobenius_total=math.sqrt(a), policy_delta_frobenius_total=math.sqrt(b))
    return report


def _check_frozen_versions(frozen_versions):
    if any(p.requires_grad or p._version != version or p.data_ptr() != address
           for p, version, address in frozen_versions):
        raise RuntimeError("frozen_parameter_changed")


def _fresh_muon(learner, snapshot=None):
    from pipeline_s46 import load_stage2_weights_and_fresh_muon

    config = dict(muon_lr=MUON_LR, freeze_shared=True, partition_qkv=True, ns_steps=NS_STEPS)
    if snapshot is None:
        return learner.configure(**config, use_muonh=False, muon_wd=0.0)
    return load_stage2_weights_and_fresh_muon(learner, snapshot, **config)


@torch.no_grad()
def _copy_active(learner, weights):
    if weights.keys() != set(learner.active_names):
        raise ValueError("active snapshot key mismatch")
    for name, p, master in zip(learner.active_names, learner.params, learner.masters, strict=True):
        master.copy_(weights[name])
        p.copy_(master)
        p.grad = None


def _write_json(path, obj):
    from verify_s52 import check_hygiene_json

    text = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    check_hygiene_json(text)
    pending = path.with_suffix(".json.tmp")
    pending.write_text(text, encoding="utf-8")
    pending.replace(path)


def _write_manifest(out):
    from verify_s52 import PUBLIC_JSON, sha256_file

    paths = sorted(p for p in out.glob("*.json") if p.name in PUBLIC_JSON)
    tmp = out / ".manifest.tmp"
    tmp.write_text("".join(f"{sha256_file(p)}  {p.name}\n" for p in paths), encoding="utf-8")
    tmp.replace(out / "SHA256SUMS.txt")


def _paired(arms):
    from pref_s38 import paired_bootstrap_ci

    paired = {}
    for a, b in combinations((name for name in ARMS if name in arms), 2):
        ac, bc = arms[a]["code_eval"], arms[b]["code_eval"]
        if ac["ordered_cohort_sha256"] != bc["ordered_cohort_sha256"]:
            raise RuntimeError("ordered_code_cohort_changed")
        paired[f"{a}__vs__{b}"] = {
            "pref": paired_bootstrap_ci(arms[a]["pref_eval"]["per_pair_wins_mean"],
                                        arms[b]["pref_eval"]["per_pair_wins_mean"], seed=52523),
            "pass@1": paired_bootstrap_ci([v / S3_K for v in ac["success_counts"]],
                                          [v / S3_K for v in bc["success_counts"]], seed=52524),
        }
    drift = {}
    for ref in ("Par_Add", "Seq_S2_to_S3_Plain"):
        if ref in arms:
            baseline = arms[ref]["kl_drift_nats"]
            drift[ref] = {n: 100 * (1 - item["kl_drift_nats"] / baseline) if baseline > 0 else None
                          for n, item in arms.items()}
    return {"pairwise": paired, "drift_reduction_pct": drift}


def _eval_code(model, routers, tokenizer, scorer, held, cache, name, check_deadline, *, horizon=S3_MAX_NEW):
    from collections import Counter
    from study_io import json_bytes
    from train_s28 import EVAL_CHUNK_PROMPTS, eval_policy_36b

    parts = []
    # Same per-chunk seeds and batch shapes as eval_policy_36b on the whole split.
    for begin in range(0, len(held), EVAL_CHUNK_PROMPTS):
        check_deadline()
        chunk = held[begin:begin + EVAL_CHUNK_PROMPTS]
        parts.append(cache(
            f"code_{name}_{begin}",
            lambda: eval_policy_36b(model, routers, tokenizer, scorer, chunk, max_new=horizon,
                                    rows=len(chunk), seed=CODE_EVAL_SEED + begin),
        ))
    counts = [value for part in parts for value in part["success_counts"]]
    outcomes = Counter()
    for part in parts:
        outcomes.update(part["outcomes"])
    samples = len(counts) * S3_K
    return {
        "problems": len(counts), "samples": samples,
        "pass@1": sum(counts) / samples, "pass@4": sum(x > 0 for x in counts) / len(counts),
        "ext": sum(x["extractable"] * x["samples"] for x in parts) / samples,
        "trunc": sum(x["truncation"] * x["samples"] for x in parts) / samples,
        "no_code": outcomes["no_code"], "syntax": outcomes["syntax"], "outcomes": dict(outcomes),
        "success_counts": counts, "seconds": sum(x["seconds"] for x in parts),
        "ordered_cohort_sha256": hashlib.sha256(json_bytes([uid for uid, _ in held])).hexdigest(),
    }


def run_study52(vol_dir, model_dir, *, max_seconds=3500, hourly_usd=4.54, cap_usd=5.20, commit_fn=None):
    from muon_learner_s28 import MuonLearner36B
    from pipeline_s46 import snapshot_active_weights
    from pipeline_s49 import apply_q_restore_from_snap
    from pref_s38 import (
        MAX_SEQ_LEN, PREF_PINS, encode_pref_pair, eval_pref_split,
        strong_base_forgetting_breakdown, verify_pref_inputs,
    )
    from pref_s40 import build_echo_probe_tensors, compute_echo_metrics, extract_hidden_probe
    from study_io import PINS, verify as verify_rl
    from train_s28 import DetailedVerifier, StudyStop, make_policy_36b, tokenize
    from verify_s52 import check_arm, check_hygiene_json, verify

    _positive_int(max_seconds, "max_seconds")
    for value, label in ((hourly_usd, "hourly_usd"), (cap_usd, "cap_usd")):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{label} must be positive and finite")

    started = time.monotonic()
    vol_dir, model_dir = Path(vol_dir), Path(model_dir)
    out, work = vol_dir / "out", vol_dir / "work_cache"
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    commit = commit_fn or (lambda: None)
    identity = {
        "cache_schema": 1, "model": MODEL_REPO, "revision": MODEL_REV,
        "seed": SEED, "code_eval_seed": CODE_EVAL_SEED, "fisher_seed": FISHER_SEED,
        "drift_seed": DRIFT_SEED, "random_seed": RANDOM_SEED,
        "input_pins": {**PINS, **PREF_PINS},
        "simpo_steps": S2_STEPS, "simpo_pairs_per_step": S2_BATCH_PAIRS,
        "rlvr_steps": S3_STEPS, "rlvr_prompts_per_step": S3_PPS, "code_samples_per_problem": S3_K,
        "code_max_new": S3_MAX_NEW, "muon_lr": MUON_LR, "ns_steps": NS_STEPS,
        "fisher_mass_budget": FISHER_BUDGET, "freeze_shared": True, "partition_qkv": True,
    }
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    run_path = out / "run.json"
    previous_seconds = 0.0
    if run_path.exists():
        prior = json.loads(run_path.read_text(encoding="utf-8"))
        if prior["fingerprint"] != fingerprint or prior["hourly_usd"] != hourly_usd:
            raise ValueError("prior run identity or rate changed")
        # A killed invocation might have spent beyond its last committed snapshot.
        # Charge its reserved remote timeout on resume if no final report was written.
        previous_seconds = prior["cumulative_wall_seconds"]
        if prior["status"] == "RUNNING":
            previous_seconds += prior["unaccounted_reserve_seconds"]
    hard_timeout_reserve = 3300 - 2850
    remaining_seconds = cap_usd * 3600 / hourly_usd - previous_seconds
    deadline = started + min(max_seconds, max(0, remaining_seconds - hard_timeout_reserve))

    def check_deadline():
        if time.monotonic() >= deadline:
            raise TimeoutError("soft_deadline_or_budget")

    def save_public(name, value):
        _write_json(out / f"{name}.json", value)
        _write_manifest(out)
        commit()

    def cache(key, make):
        path = work / f"{key}.pt"
        if path.exists():
            record = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            if record["fingerprint"] != fingerprint:
                raise ValueError(f"checkpoint identity mismatch for {key}")
            return record["value"]
        check_deadline()
        value = make()
        pending = path.with_suffix(".tmp")
        torch.save({"fingerprint": fingerprint, "value": value}, pending)
        pending.replace(path)
        commit()
        return value

    arms = {}
    for name in ARMS:
        path = out / f"{name}.json"
        if path.exists():
            text = path.read_text(encoding="utf-8")
            check_hygiene_json(text)
            arm = json.loads(text)
            check_arm(name, arm)
            if arm["fingerprint"] != fingerprint:
                raise ValueError(f"arm identity mismatch for {name}")
            arms[name] = arm

    def save_run(status, reason=None):
        elapsed = time.monotonic() - started
        cumulative = previous_seconds + elapsed
        meta = {
            **{k: v for k, v in identity.items() if k != "input_pins"},
            "input_sha256": list(identity["input_pins"].values()),
            "study": "study52_deltanet_muon_fisher_merge", "hardware": HARDWARE,
            "fingerprint": fingerprint, "status": status, "stop_reason": reason,
            "arms_completed": [n for n in ARMS if n in arms],
            "total_wall_seconds": elapsed, "cumulative_wall_seconds": cumulative,
            "unaccounted_reserve_seconds": max(0, min(max_seconds + hard_timeout_reserve, remaining_seconds) - elapsed)
            if status == "RUNNING" else 0,
            "hourly_usd": hourly_usd, "cap_usd": cap_usd,
            "projected_usd": round(cumulative * hourly_usd / 3600, 4),
            "route_replay": "R3-idx", "adamw_states": 0,
        }
        save_public("run", meta)
        return meta

    if len(arms) == len(ARMS):
        if not run_path.exists() or prior["status"] != "DONE":
            save_public("paired", _paired(arms))
            prior = save_run("DONE")
        verify(out)
        return prior

    status, reason = "DONE", None
    try:
        check_deadline()
        save_run("RUNNING")
        with tempfile.TemporaryDirectory(prefix="s52-") as td:
            source = vol_dir / "inputs"
            source.chmod(0o700)
            inputs = Path(td) / "inputs"
            shutil.copytree(source, inputs)
            inputs.chmod(0o700)
            for filename in (*PINS, *PREF_PINS):
                (source / filename).chmod(0o600)
                (inputs / filename).chmod(0o600)
            train_rl, held_rl = verify_rl(inputs)
            pref_train, pref_eval = verify_pref_inputs(inputs)
            if len(pref_eval) != 128 or len(held_rl) < 64:
                raise ValueError("wrong held-out cohort size")
            held_keys = {_prompt_key(r["prompt"]) for r in pref_eval}
            held_keys.update(_prompt_key(r["text"]) for r in held_rl)

            with DetailedVerifier(inputs, (source, inputs)) as scorer:
                check_deadline()
                model, tok, routers = make_policy_36b(model_dir, dry=False)
                model.config.use_cache = False
                device = next(model.parameters()).device
                learner = MuonLearner36B(model)
                routing = _fresh_muon(learner)
                if routing["muon_matrices"] != 120 or routing["adamw_params"] != 0:
                    raise RuntimeError("unexpected_active_muon_scope")
                frozen_versions = [(p, p._version, p.data_ptr()) for p in model.parameters()
                                   if not p.requires_grad]
                shared_ids = {id(p) for _, _, p in learner.shared_named}

                def guard():
                    check_deadline()
                    _check_frozen_versions(frozen_versions)

                # Every autoregressive decode calls forward. Abort on deadline
                # rather than scoring an incomplete set of generated samples.
                hook = model.register_forward_pre_hook(lambda *_: check_deadline())
                base = snapshot_active_weights(learner)
                pref_eval_enc = [encode_pref_pair(tok, row, MAX_SEQ_LEN) for row in pref_eval]
                held = tokenize(tok, held_rl[:64])
                pref_rows = _sample_unique(pref_train, "prompt", S2_STEPS * S2_BATCH_PAIRS,
                                           random.Random(SEED), held_keys)
                rl_rows = _sample_unique(train_rl, "text", S3_STEPS * S3_PPS,
                                         random.Random(SEED), held_keys)
                rl_batches = [tokenize(tok, rl_rows[i:i + S3_PPS])
                              for i in range(0, len(rl_rows), S3_PPS)]
                pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
                echo_ids, echo_mask = build_echo_probe_tensors(pref_eval_enc, n_pairs=16, pad_id=pad)
                pref_base, ref_rows = cache("pref_base", lambda: eval_pref_split(model, pref_eval_enc, device))
                echo_base = cache("echo_base", lambda: extract_hidden_probe(model, echo_ids, device))

                def train_branch(kind, start=base):
                    guard()
                    _fresh_muon(learner, start)
                    # configure() copies identical Base bytes into shared weights.
                    # Only those expected writes may advance a frozen version.
                    frozen_versions[:] = [(p, v + int(id(p) in shared_ids), address)
                                          for p, v, address in frozen_versions]
                    guard()
                    start_time = time.monotonic()
                    if kind == "s2":
                        encoded = [encode_pref_pair(tok, r, MAX_SEQ_LEN) for r in pref_rows]
                        logs = _train_simpo(model, learner, encoded, check_deadline=guard)
                    else:
                        logs = _train_rlvr(model, routers, tok, scorer, learner, rl_batches, check_deadline=guard)
                    _freeze_report(learner, frozen_versions, displacement=False)
                    snap = snapshot_active_weights(learner)
                    value = snap if kind == "seq" else {name: w.sub_(base[name]) for name, w in snap.items()}
                    learner.optimizer.state.clear()
                    return {"weights": value, "logs": logs, "seconds": time.monotonic() - start_time}

                drift_cache = d2 = d3 = None
                try:
                    for name in ARMS:
                        if name in arms:
                            continue
                        guard()
                        arm_start = time.monotonic()
                        if name == "Base_36B":
                            pref, kl, s2_logs, s3_logs, extra = pref_base, 0.0, [], [], {}
                            echo = compute_echo_metrics(echo_base, echo_base, echo_mask, model.lm_head.weight)
                        else:
                            _copy_active(learner, base)
                            if drift_cache is None:
                                drift_cache = cache("drift_base", lambda: build_drift_eval_cache_36b(
                                    model, tok, pref_eval, check_deadline=guard,
                                ))
                            if d2 is None:
                                d2 = cache("Delta_S2", lambda: train_branch("s2"))
                            if d3 is None:
                                d3 = cache("Delta_S3", lambda: train_branch("s3"))
                            deltas = (d2["weights"], d3["weights"])
                            s2_logs, s3_logs, extra = d2["logs"], d3["logs"], {}

                            def measure_weights(weights):
                                guard()
                                _copy_active(learner, weights)
                                return measure_forward_kl_drift_36b(model, drift_cache, check_deadline=guard)

                            def combine_fisher():
                                _copy_active(learner, base)
                                fisher = cache("fisher_diag", lambda: compute_base_diagonal_fisher_36b(
                                    model, learner, tok, pref_train, train_rl,
                                    forbidden_prompt_keys=held_keys, check_deadline=guard,
                                ))
                                guard()
                                return fisher_mass_reversion_merge(base, deltas, fisher, FISHER_BUDGET)

                            diag_path = out / "merge_diagnostics.json"
                            diag = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.is_file() else {}
                            if name == "Par_Add":
                                k2, k3 = (
                                    cache(key, lambda d=d: measure_weights(scaled_ta_matched_dist(base, (d,), 0.0)))
                                    for key, d in zip(("kl_s2", "kl_s3"), deltas, strict=True)
                                )
                                total = scaled_ta_matched_dist(base, deltas, 0.0)
                                kl = cache("kl_add", lambda: measure_weights(total))
                                cross, cosine = compute_euclid_cross_term_share(*deltas)
                                diag.update(K_Delta_S2=k2, K_Delta_S3=k3, K_Delta_S2_plus_Delta_S3=kl,
                                            superadditive_ratio=kl / (k2 + k3) if k2 + k3 else None,
                                            euclidean_cross_term_share=cross, delta_cosine=cosine)
                                save_public("merge_diagnostics", diag)
                                _copy_active(learner, total)
                                del total
                            elif name == "Par_FisherRevert_3pct":
                                weights, fisher_info = cache("fisher_merge", combine_fisher)
                                diag["fisher_reversion"] = fisher_info
                                save_public("merge_diagnostics", diag)
                                extra["merge"] = fisher_info
                                _copy_active(learner, weights)
                                del weights
                            elif name == "Par_ScaledTA_MatchedDist":
                                eps = diag["fisher_reversion"]["eps_realized"]
                                _copy_active(learner, scaled_ta_matched_dist(base, deltas, eps))
                                extra["merge"] = {"eps_realized": eps, "scale": 1 - math.sqrt(eps)}
                            elif name == "Par_RandomRevert_3pct":
                                eps = diag["fisher_reversion"]["eps_realized"]
                                weights, extra["merge"] = cache(
                                    "random_merge", lambda: random_mass_reversion_merge(base, deltas, eps),
                                )
                                _copy_active(learner, weights)
                                del weights
                                diag["random_reversion"] = extra["merge"]
                                save_public("merge_diagnostics", diag)
                            elif name == "Par_Add_QRestore":
                                _copy_active(learner, scaled_ta_matched_dist(base, deltas, 0.0))
                                q_restore = apply_q_restore_from_snap(learner, base)
                                if q_restore["restored_matrices"] != 10:
                                    raise RuntimeError("unexpected_q_restore_scope")
                                extra["q_restore"] = q_restore
                            elif name == "Seq_S2_to_S3_Plain":
                                seq = cache("Seq_S2_to_S3_Plain", lambda: train_branch(
                                    "seq", scaled_ta_matched_dist(base, (deltas[0],), 0.0),
                                ))
                                _copy_active(learner, seq["weights"])
                                s3_logs = seq["logs"]
                                del seq
                            del deltas
                            if name != "Par_Add":
                                kl = cache("kl_" + name, lambda: measure_forward_kl_drift_36b(
                                    model, drift_cache, check_deadline=guard,
                                ))
                            pref, echo = cache("pref_echo_" + name, lambda: (
                                eval_pref_split(model, pref_eval_enc, device, ref_rows)[0],
                                compute_echo_metrics(extract_hidden_probe(model, echo_ids, device),
                                                     echo_base, echo_mask, model.lm_head.weight),
                            ))

                        guard()
                        disp = _freeze_report(learner, frozen_versions)
                        code = _eval_code(model, routers, tok, scorer, held, cache, name, guard)
                        base_code = code if name == "Base_36B" else arms["Base_36B"]["code_eval"]
                        code.update(strong_base_forgetting_breakdown(code["success_counts"], base_code["success_counts"]))
                        _check_frozen_versions(frozen_versions)
                        report = {
                            "arm": name, "hardware": HARDWARE, "fingerprint": fingerprint,
                            "seed": SEED, "code_eval_seed": CODE_EVAL_SEED, "routing": routing,
                            "pref_eval": {"n": pref["n_pairs"], **pref}, "code_eval": code,
                            "kl_drift_nats": kl, "echo": echo, "route_flips": 0,
                            "displacement_and_freeze_report": disp, "s2_step_logs": s2_logs,
                            "s3_step_logs": s3_logs, "seconds": time.monotonic() - arm_start, **extra,
                        }
                        check_arm(name, report)
                        save_public(name, report)
                        arms[name] = report
                        print(f"[S52] {name}: pass@1={code['pass@1']:.4f} "
                              f"pref={pref['pref_acc_mean']:.4f} KL={kl:.6g}", flush=True)
                        save_run("RUNNING")
                finally:
                    hook.remove()
    except TimeoutError:
        status, reason = "STOPPED", "soft_deadline_or_budget"
    except StudyStop as exc:
        status, reason = "FAILED", str(exc)
    except Exception:
        save_run("FAILED", "execution_error")
        raise

    save_public("paired", _paired(arms))
    result = save_run(status, reason)
    if status == "DONE":
        verify(out)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Study 52 parallel Muon SimPO+RLVR Base-Fisher merge.")
    parser.add_argument("--vol-dir", type=Path, required=True, help="Directory holding inputs/, work_cache/, and out/.")
    parser.add_argument("--model-dir", type=Path, required=True, help="Local directory with pinned Qwen3.6-35B-A3B weights.")
    parser.add_argument("--max-seconds", type=int, default=3500)
    parser.add_argument("--hourly-usd", type=float, default=4.54)
    parser.add_argument("--cap-usd", type=float, default=5.20)
    args = parser.parse_args(argv)
    run_study52(
        args.vol_dir,
        args.model_dir,
        max_seconds=args.max_seconds,
        hourly_usd=args.hourly_usd,
        cap_usd=args.cap_usd,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
