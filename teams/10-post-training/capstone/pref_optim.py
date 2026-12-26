"""Hybrid Muon preference optimization for ``preference-pair-v1`` records (Team 10).

Consumes atomic preference pairs from ``adapters/preference_record.py`` and trains
them with shape-based Hybrid Muon via ``hybrid_optim.build_optimizer(..., kind="hybrid_muon")``:

* Batched branch scoring. ``collate_preference_batch`` packs the chosen and
  rejected branch of every pair into one right-padded ``[2*B, L]`` tensor, so one
  minibatch costs one batched forward pass instead of ``2*B`` single-row forwards.
  ``batched_branch_logprobs`` sums next-token log-probabilities only where
  ``score_mask`` is set (shift aligned, never prompt, suffix, or padding tokens).
* Objectives. ``simpo_loss`` is the default (Study 37 ``#2165``: length-normalized
  margins, ``beta=2.0``, ``gamma=0.5``, and ``nll_alpha=0.0`` by default; adding an
  NLL term was falsified there because it inflated rejected log-probabilities).
  ``cached_ref_dpo_loss`` keeps the DPO alternative at zero live reference-model
  cost: reference sums are precomputed once by ``cache_reference_logprobs``.
  ``build_hidden_cfa_cache`` / ``hidden_cfa_loss`` add optional hidden-state
  anchoring through ``forward_hidden`` or a ``.model`` backbone.
* Optimizer. ``build_muon_pref_optimizer`` delegates to
  ``hybrid_optim.build_optimizer(..., kind="hybrid_muon")`` following TSAI's
  shape-based Hybrid Muon rule (28 Nov): trainable 2D matrices use
  ``hybrid_optim.Muon`` (``skip_zero_grad=True``) and every trainable non-2D
  parameter (1D norms, scalar gates, biases) stays trainable on AdamW (no SGD,
  no frozen 1D parameters). Routed experts are frozen by default and shared
  experts are trainable by default, the Study 37 preference setup and the
  opposite of the RLVR freeze-shared setup. Frozen weights are SHA-256 pinned in
  the routing report and can be rechecked with ``verify_freeze_invariants``.
  ``run_pref_step`` runs one optimization step, and ``train_preferences`` wraps
  it in a resumable training loop with atomic checkpoint ``state_dict`` /
  ``load_state_dict`` (preserving Muon ``buf`` and AdamW 1D states),
  ``evaluate_preferences`` held-out scoring, freeze-invariant re-checks, and
  ``HybridOptimizer.summary`` ``optim_step_share`` reporting (Muon rule items
  2 and 3).

Usage:
    python capstone/pref_optim.py --check-records <pairs.jsonl>
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import os
import random
import re
import sys
import time
import warnings
from collections.abc import Mapping
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
TEAM10 = HERE.parent
for _p in (HERE, TEAM10 / "adapters"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


try:
    import hybrid_optim
    import preference_record
except ImportError:
    hybrid_optim = _load("hybrid_optim", HERE / "hybrid_optim.py")
    preference_record = _load("preference_record", TEAM10 / "adapters" / "preference_record.py")

SCHEMA = preference_record.SCHEMA
validate_record = preference_record.validate

__all__ = [
    "SCHEMA",
    "MuonPrefLRWarning",
    "batched_branch_logprobs",
    "build_hidden_cfa_cache",
    "build_muon_pref_optimizer",
    "cache_reference_logprobs",
    "cached_ref_dpo_loss",
    "collate_preference_batch",
    "hidden_cfa_loss",
    "run_pref_step",
    "simpo_loss",
    "validate_record",
    "verify_freeze_invariants",
]


class MuonPrefLRWarning(UserWarning):
    """Muon LR below the Study 24/37 stall floor of 1e-4."""


_ROUTED_RE = re.compile(r"(?:^|\.)(?:routed_)?experts(?:\.\d+)?\.")
_SHARED_RE = re.compile(r"(?:^|\.)shared(?:_experts?)?(?:\.\d+)?\.")


def _is_shared_expert(name: str) -> bool:
    if _SHARED_RE.search(name):
        return True
    fn = getattr(hybrid_optim, "is_shared_expert_param", None)
    if fn is not None:
        try:
            return bool(fn(name, weights_only=False))
        except TypeError:
            return bool(fn(name))
    return False


def _is_routed_expert(name: str) -> bool:
    return not _is_shared_expert(name) and bool(_ROUTED_RE.search(name))


def _device_of(model, device=None) -> torch.device:
    if device is not None:
        return torch.device(device)
    try:
        return next(model.parameters()).device
    except (StopIteration, AttributeError, TypeError):
        return torch.device("cpu")


def _accepts_attention_mask(fn) -> bool:
    # nn.Module.__call__ is (*args, **kwargs); its forward signature is the real one.
    target = fn.forward if isinstance(fn, torch.nn.Module) else fn
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return False
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD or p.name == "attention_mask":
            return True
    return False


def _call_model(model, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
    if attention_mask is not None and _accepts_attention_mask(model):
        return model(input_ids, attention_mask=attention_mask)
    return model(input_ids)


def _extract_logits(out) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "logits"):
        return out.logits
    if isinstance(out, Mapping) and "logits" in out:
        return out["logits"]
    if isinstance(out, (tuple, list)) and out:
        return _extract_logits(out[0])
    raise TypeError(f"cannot extract logits from model output of type {type(out).__name__}")


def _extract_hidden(out) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state
    if isinstance(out, Mapping):
        if "last_hidden_state" in out:
            return out["last_hidden_state"]
        if "hidden_states" in out:
            return out["hidden_states"][-1]
    if isinstance(out, (tuple, list)) and out:
        return _extract_hidden(out[0])
    raise TypeError(f"cannot extract hidden states from output of type {type(out).__name__}")


def _hidden_states(model, input_ids: torch.Tensor) -> torch.Tensor:
    forward_hidden = getattr(model, "forward_hidden", None)
    if callable(forward_hidden):
        if _accepts_attention_mask(forward_hidden):
            return _extract_hidden(forward_hidden(input_ids, attention_mask=None))
        return _extract_hidden(forward_hidden(input_ids))
    backbone = getattr(model, "model", None)
    if backbone is not None and callable(backbone):
        return _extract_hidden(backbone(input_ids))
    raise TypeError(
        "model must expose forward_hidden(input_ids) or a .model backbone returning "
        "an object with last_hidden_state for hidden-state anchoring"
    )


def _branch_sequences(record: dict, which: str, max_seq_len: int | None) -> tuple[list[int], list[int]]:
    try:
        ids, mask = preference_record.branch_ids_and_mask(record, which)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"record {record.get('pair_id', '?')!r}: missing {which} branch fields") from exc
    ids = [int(x) for x in ids]
    mask = [int(x) for x in mask]
    prompt_len = len(record["prompt"])
    action_len = len(record[f"{which}_actions"])
    suffix_len = len(record[f"{which}_suffix"])
    if len(ids) != len(mask):
        raise ValueError(f"{which} branch: ids/mask length mismatch ({len(ids)} != {len(mask)})")
    if any(m not in (0, 1) for m in mask):
        raise ValueError(f"{which} branch: mask entries must be 0 or 1")
    if any(mask[:prompt_len]):
        raise ValueError(f"{which} branch: mask must be 0 on every prompt token")
    if action_len == 0 or not all(mask[prompt_len:prompt_len + action_len]):
        raise ValueError(f"{which} branch: mask must be 1 on every action token (at least one scored token)")
    if any(mask[prompt_len + action_len:]):
        raise ValueError(f"{which} branch: mask must be 0 on every suffix token")
    if suffix_len and prompt_len + action_len + suffix_len != len(ids):
        raise ValueError(f"{which} branch: prompt/actions/suffix lengths do not add up to the branch length")
    if max_seq_len is not None:
        if int(max_seq_len) < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len!r}")
        if len(ids) > int(max_seq_len):
            ids, mask = ids[:int(max_seq_len)], mask[:int(max_seq_len)]
            if sum(mask) < 1:
                raise ValueError(
                    f"{which} branch: max_seq_len={max_seq_len} leaves no scored action token "
                    f"(prompt alone is {prompt_len} tokens)"
                )
    first_scored = next((i for i, m in enumerate(mask) if m), -1)
    if first_scored < 1:
        raise ValueError(f"{which} branch: no scored action token has a preceding context token")
    return ids, mask


def collate_preference_batch(records, pad_id: int = 0, max_seq_len: int | None = None) -> dict:
    """Pack ``B`` pairs into one right-padded batch.

    Rows ``0:B`` are the chosen branches and rows ``B:2*B`` the rejected branches.
    Returns ``input_ids`` (long), ``score_mask`` (bool), ``attention_mask`` (bool),
    and ``chosen_len`` / ``rejected_len`` (long scored-token counts per pair).
    Truncation keeps the prompt prefix and raises ``ValueError`` if it would leave
    a branch without a scored action token.
    """
    records = list(records)
    if not records:
        raise ValueError("collate_preference_batch needs at least one preference record")
    for rec in records:
        preference_record.validate(rec)
    sequences: list[tuple[list[int], list[int]]] = []
    for rec in records:
        sequences.append(_branch_sequences(rec, "chosen", max_seq_len))
    for rec in records:
        sequences.append(_branch_sequences(rec, "rejected", max_seq_len))
    width = max(len(ids) for ids, _ in sequences)
    input_ids = torch.full((len(sequences), width), int(pad_id), dtype=torch.long)
    score_mask = torch.zeros((len(sequences), width), dtype=torch.bool)
    attention_mask = torch.zeros((len(sequences), width), dtype=torch.bool)
    for row, (ids, mask) in enumerate(sequences):
        input_ids[row, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        score_mask[row, :len(mask)] = torch.tensor(mask, dtype=torch.bool)
        attention_mask[row, :len(ids)] = True
    b = len(records)
    return {
        "input_ids": input_ids,
        "score_mask": score_mask,
        "attention_mask": attention_mask,
        "chosen_len": score_mask[:b].sum(dim=1),
        "rejected_len": score_mask[b:].sum(dim=1),
        "pad_id": int(pad_id),
    }


def _batch_tensors(batch, device: torch.device):
    if isinstance(batch, Mapping):
        input_ids = batch["input_ids"]
        score_mask = batch["score_mask"]
        attention_mask = batch.get("attention_mask")
    else:
        input_ids, score_mask = batch[0], batch[1]
        attention_mask = batch[2] if len(batch) > 2 else None
    input_ids = torch.as_tensor(input_ids, device=device, dtype=torch.long)
    score_mask = torch.as_tensor(score_mask, device=device, dtype=torch.bool)
    if attention_mask is not None:
        attention_mask = torch.as_tensor(attention_mask, device=device, dtype=torch.bool)
    return input_ids, score_mask, attention_mask


def batched_branch_logprobs(model, batch, *, temperature: float = 1.0):
    """One batched forward pass scoring both branches of every pair.

    Returns ``(chosen_sum, chosen_mean, chosen_len, rejected_sum, rejected_mean,
    rejected_len)``. Scoring is shift aligned: the log-probability of token ``t``
    is read from position ``t - 1`` and counted only where ``score_mask[:, 1:]``
    is set, so prompt, suffix, and padding tokens are never scored.
    """
    if not (math.isfinite(float(temperature)) and float(temperature) > 0):
        raise ValueError(f"temperature must be positive and finite, got {temperature!r}")
    input_ids, score_mask, attention_mask = _batch_tensors(batch, _device_of(model))
    if input_ids.ndim != 2 or input_ids.shape[0] % 2:
        raise ValueError(f"input_ids must be [2*B, L] with an even row count, got {tuple(input_ids.shape)}")
    if input_ids.shape[1] < 2:
        raise ValueError("sequences must have at least 2 tokens for shift-aligned scoring")
    logits = _extract_logits(_call_model(model, input_ids, attention_mask))
    logp = F.log_softmax(logits.to(torch.float32) / float(temperature), dim=-1)
    token_logp = logp[:, :-1].gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    effective = score_mask[:, 1:]
    if attention_mask is not None:
        effective = effective & attention_mask[:, 1:]
    per_row_sum = torch.where(effective, token_logp, torch.zeros_like(token_logp)).sum(dim=1)
    per_row_len = effective.sum(dim=1)
    per_row_mean = per_row_sum / per_row_len.clamp(min=1).to(per_row_sum.dtype)
    b = input_ids.shape[0] // 2
    return (
        per_row_sum[:b],
        per_row_mean[:b],
        per_row_len[:b],
        per_row_sum[b:],
        per_row_mean[b:],
        per_row_len[b:],
    )


def simpo_loss(c_mean, r_mean, *, beta: float = 2.0, gamma: float = 0.5, nll_alpha: float = 0.0):
    """SimPO loss on length-normalized branch log-probs (Study 37 defaults).

    ``nll_alpha`` defaults to 0.0. A positive value warns: Study 37 falsified
    ``+0.5*NLL`` on top of SimPO because the NLL term inflated rejected
    log-probabilities as well as chosen ones.
    """
    if float(beta) <= 0:
        raise ValueError(f"beta must be > 0, got {beta!r}")
    if float(nll_alpha) < 0:
        raise ValueError(f"nll_alpha must be >= 0, got {nll_alpha!r}")
    if float(nll_alpha) > 0:
        warnings.warn(
            f"nll_alpha={float(nll_alpha)} adds {float(nll_alpha)}*NLL to SimPO; Study 37 falsified "
            "+0.5*NLL due to rejected log-prob inflation (default nll_alpha=0.0)",
            UserWarning,
            stacklevel=2,
        )
    c_mean = torch.as_tensor(c_mean)
    r_mean = torch.as_tensor(r_mean, dtype=c_mean.dtype, device=c_mean.device)
    margin = c_mean - r_mean
    loss = -F.logsigmoid(float(beta) * margin - float(gamma)).mean()
    metrics = {
        "margin_mean": float(margin.detach().mean()),
        "pref_acc": float((margin.detach() > 0).to(torch.float32).mean()),
        "beta": float(beta),
        "gamma": float(gamma),
        "nll_alpha": float(nll_alpha),
    }
    if float(nll_alpha) > 0:
        nll = -c_mean.mean()
        loss = loss + float(nll_alpha) * nll
        metrics["nll"] = float(nll.detach())
    return loss, metrics


def _as_ref(x, like: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(x, dtype=like.dtype, device=like.device).detach()


def cached_ref_dpo_loss(c_sum, r_sum, ref_c_sum, ref_r_sum, *, beta: float = 0.1):
    """DPO loss against precomputed reference sums; no reference model is kept."""
    if float(beta) <= 0:
        raise ValueError(f"beta must be > 0, got {beta!r}")
    c_sum = torch.as_tensor(c_sum)
    r_sum = torch.as_tensor(r_sum, dtype=c_sum.dtype, device=c_sum.device)
    ref_c = _as_ref(ref_c_sum, c_sum)
    ref_r = _as_ref(ref_r_sum, c_sum)
    margin = (c_sum - ref_c) - (r_sum - ref_r)
    loss = -F.logsigmoid(float(beta) * margin).mean()
    metrics = {
        "dpo_margin_mean": float(margin.detach().mean()),
        "dpo_acc": float((margin.detach() > 0).to(torch.float32).mean()),
        "beta": float(beta),
    }
    return loss, metrics


def cache_reference_logprobs(model, records, batch_size: int = 16, pad_id: int = 0,
                             max_seq_len: int | None = None, device=None):
    """Precompute ``(ref_chosen_sum, ref_rejected_sum)`` once, then drop the reference model."""
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
    records = list(records)
    dev = _device_of(model, device)
    if not records:
        empty = torch.empty(0, dtype=torch.float32, device=dev)
        return empty, empty.clone()
    was_training = bool(getattr(model, "training", False))
    chosen_parts: list[torch.Tensor] = []
    rejected_parts: list[torch.Tensor] = []
    try:
        if hasattr(model, "eval"):
            model.eval()
        with torch.no_grad():
            for start in range(0, len(records), int(batch_size)):
                batch = collate_preference_batch(
                    records[start:start + int(batch_size)], pad_id=pad_id, max_seq_len=max_seq_len
                )
                c_sum, _, _, r_sum, _, _ = batched_branch_logprobs(model, batch)
                chosen_parts.append(c_sum.detach().to(dev))
                rejected_parts.append(r_sum.detach().to(dev))
    finally:
        if was_training and hasattr(model, "train"):
            model.train()
    return torch.cat(chosen_parts), torch.cat(rejected_parts)


def build_hidden_cfa_cache(model, vocab_size: int, *, n_rows: int = 64, seq_len: int = 64,
                           seed: int = 37000, batch_size: int = 8, device=None):
    """Cache random anchor ids, init hidden states, and varentropy weights.

    Returns ``(anchor_ids, h_star, w_tilde)`` with ``w_tilde`` of shape
    ``[n_rows, seq_len]``, normalized to mean 1. Weights come from the predictive
    distribution at init (varentropy of the sampled log-probability); if a model
    cannot produce logits here, uniform weights are used.
    """
    if int(vocab_size) < 1 or int(n_rows) < 1 or int(seq_len) < 1 or int(batch_size) < 1:
        raise ValueError("vocab_size, n_rows, seq_len, and batch_size must all be >= 1")
    dev = _device_of(model, device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    anchor_ids = torch.randint(0, int(vocab_size), (int(n_rows), int(seq_len)), generator=gen).to(dev)
    hidden_parts: list[torch.Tensor] = []
    weight_parts: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, int(n_rows), int(batch_size)):
            chunk = anchor_ids[start:start + int(batch_size)]
            hidden_parts.append(_hidden_states(model, chunk).detach())
            try:
                logits = _extract_logits(_call_model(model, chunk)).to(torch.float32)
                logp = F.log_softmax(logits, dim=-1)
                probs = logp.exp()
                mean_logp = (probs * logp).sum(dim=-1, keepdim=True)
                varentropy = (probs * (logp - mean_logp) ** 2).sum(dim=-1)
            except Exception:
                varentropy = torch.ones(chunk.shape, dtype=torch.float32, device=dev)
            weight_parts.append(varentropy.detach())
    h_star = torch.cat(hidden_parts)
    w_tilde = torch.cat(weight_parts)
    mean_w = w_tilde.mean()
    if float(mean_w) > 0 and math.isfinite(float(mean_w)):
        w_tilde = w_tilde / mean_w
    else:
        w_tilde = torch.ones_like(w_tilde)
    return anchor_ids, h_star, w_tilde


def hidden_cfa_loss(model, anchor_ids, h_star, w_tilde) -> torch.Tensor:
    """Varentropy-weighted MSE between current hidden states and the cached anchor.

    Uses only the hidden path (``forward_hidden`` or ``.model``), so the lm_head
    never enters this graph and receives no gradient from it.
    """
    dev = _device_of(model)
    hidden = _hidden_states(model, torch.as_tensor(anchor_ids, device=dev))
    target = torch.as_tensor(h_star, device=hidden.device, dtype=hidden.dtype).detach()
    if tuple(target.shape) != tuple(hidden.shape):
        raise ValueError(f"h_star shape {tuple(target.shape)} does not match hidden shape {tuple(hidden.shape)}")
    if w_tilde is None:
        weights = torch.ones(tuple(hidden.shape[:-1]) + (1,), dtype=hidden.dtype, device=hidden.device)
    else:
        weights = torch.as_tensor(w_tilde, device=hidden.device, dtype=hidden.dtype)
        if weights.ndim == hidden.ndim - 1:
            weights = weights.unsqueeze(-1)
    weights = torch.broadcast_to(weights, hidden.shape)
    diff2 = (hidden - target) ** 2
    return (weights * diff2).sum() / weights.sum().clamp(min=1e-12)


def _params_sha256(named: dict, names) -> str:
    h = hashlib.sha256()
    for name in sorted(names):
        p = named[name]
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(bytes(p.detach().cpu().contiguous().untyped_storage()))
        h.update(b"\0")
    return h.hexdigest()


def build_muon_pref_optimizer(model, *, muon_lr: float = 1e-4, adamw_lr: float | None = None,
                              momentum: float = 0.95, nesterov: bool = True, ns_steps: int = 5,
                              weight_decay: float = 0.0, adamw_wd: float = 0.0,
                              freeze_shared: bool = False, freeze_routed: bool = True):
    """Build the shape-based Hybrid Muon optimizer used for preference training.

    Routed experts are frozen when ``freeze_routed`` (default) and shared
    experts when ``freeze_shared``. All remaining trainable parameters are
    routed through ``hybrid_optim.build_optimizer(..., kind="hybrid_muon")`` so
    2D matrices use Muon (``skip_zero_grad=True``) and every non-2D trainable
    parameter (1D norms, scalar gates, biases) uses AdamW per TSAI's 28 Nov
    rule (no frozen 1D parameters). When ``adamw_lr`` is ``None`` (default),
    non-2D parameters inherit ``muon_lr`` (``1e-4`` by default); pass
    ``adamw_lr`` explicitly when raising ``muon_lr`` so the 1D AdamW rate does
    not move unintentionally. Returns ``(HybridOptimizer, routing_report)``.
    """
    if float(muon_lr) < 0:
        raise ValueError(f"muon_lr must be >= 0, got {muon_lr!r}")
    if adamw_lr is not None and float(adamw_lr) < 0:
        raise ValueError(f"adamw_lr must be >= 0, got {adamw_lr!r}")
    if not 0.0 <= float(momentum) < 1.0:
        raise ValueError(f"momentum must be in [0, 1), got {momentum!r}")
    if int(ns_steps) < 1:
        raise ValueError(f"ns_steps must be >= 1, got {ns_steps!r}")
    if float(weight_decay) < 0:
        raise ValueError(f"weight_decay must be >= 0, got {weight_decay!r}")
    if float(adamw_wd) < 0:
        raise ValueError(f"adamw_wd must be >= 0, got {adamw_wd!r}")
    if 0 < float(muon_lr) < 1e-4:
        warnings.warn(
            f"muon_lr={float(muon_lr)} is below the Study 24/37 Muon stall floor of 1e-4; "
            "expect stalled preference learning at this rate",
            MuonPrefLRWarning,
            stacklevel=2,
        )
    named = dict(model.named_parameters())
    frozen_routed: list[str] = []
    frozen_shared: list[str] = []
    muon_names: list[str] = []
    adamw_names: list[str] = []
    for name, p in named.items():
        if _is_shared_expert(name) and freeze_shared:
            p.requires_grad_(False)
            frozen_shared.append(name)
            continue
        if _is_routed_expert(name) and freeze_routed:
            p.requires_grad_(False)
            frozen_routed.append(name)
            continue
        if not p.requires_grad:
            continue
        if hybrid_optim.is_muon_param(name, p):
            muon_names.append(name)
        else:
            adamw_names.append(name)
    if not muon_names:
        raise ValueError(
            "no trainable 2D matrices remain for the Hybrid Muon preference optimizer "
            "(check freeze flags and requires_grad)"
        )
    non2d_lr = float(muon_lr) if adamw_lr is None else float(adamw_lr)
    optimizer = hybrid_optim.build_optimizer(
        named.items(),
        kind="hybrid_muon",
        lr=non2d_lr,
        muon_lr=float(muon_lr),
        muon_wd=float(weight_decay),
        muon_ns_steps=int(ns_steps),
        wd=float(adamw_wd),
        skip_zero_grad_muon=True,
    )
    for opt_name, sub_opt in optimizer.named:
        if opt_name == "muon":
            for group in sub_opt.param_groups:
                group["momentum"] = float(momentum)
                group["nesterov"] = bool(nesterov)
    frozen_routed_all = frozen_routed if freeze_routed else []
    frozen_shared_all = frozen_shared if freeze_shared else []
    report = {
        "optimizer_kind": "hybrid_muon",
        "adamw_tensors": len(adamw_names),
        "adamw_params": int(sum(named[n].numel() for n in adamw_names)),
        "adamw_names": sorted(adamw_names),
        "adamw_lr": non2d_lr,
        "adamw_wd": float(adamw_wd),
        "muon_matrices": len(muon_names),
        "muon_params": int(sum(named[n].numel() for n in muon_names)),
        "muon_names": sorted(muon_names),
        "muon_lr": float(muon_lr),
        "momentum": float(momentum),
        "nesterov": bool(nesterov),
        "ns_steps": int(ns_steps),
        "weight_decay": float(weight_decay),
        "skip_zero_grad": True,
        "freeze_routed": bool(freeze_routed),
        "freeze_shared": bool(freeze_shared),
        "frozen_routed_names": sorted(frozen_routed_all),
        "frozen_shared_names": sorted(frozen_shared_all),
        "frozen_routed_sha256": _params_sha256(named, frozen_routed_all),
        "frozen_shared_sha256": _params_sha256(named, frozen_shared_all),
    }
    return optimizer, report


def verify_freeze_invariants(model, routing_report) -> bool:
    """Assert frozen routed/shared weights still hash to the routing report values."""
    named = dict(model.named_parameters())
    for label, names_key, hash_key in (
        ("routed", "frozen_routed_names", "frozen_routed_sha256"),
        ("shared", "frozen_shared_names", "frozen_shared_sha256"),
    ):
        names = list(routing_report.get(names_key, []) or [])
        expected = routing_report.get(hash_key)
        if expected is None:
            continue
        missing = [n for n in names if n not in named]
        if missing:
            raise AssertionError(f"frozen {label} experts missing from model: {missing[:3]}")
        actual = _params_sha256(named, names)
        if actual != expected:
            raise AssertionError(
                f"frozen {label} expert weights changed: sha256 {actual} != report {expected}"
            )
    return True


def _cfa_terms(cfa_batch):
    if isinstance(cfa_batch, Mapping):
        return cfa_batch["anchor_ids"], cfa_batch["h_star"], cfa_batch.get("w_tilde")
    anchor_ids, h_star, w_tilde = cfa_batch
    return anchor_ids, h_star, w_tilde


def run_pref_step(model, optimizer, batch, *, objective: str = "simpo", beta: float | None = None,
                  gamma: float = 0.5, nll_alpha: float = 0.0, ref_c_sum=None, ref_r_sum=None,
                  cfa_batch=None, cfa_lambda: float = 0.0, clip_grad_norm: float | None = 1.0) -> dict:
    """One preference step: forward, loss, backward, clip, Muon step, zero grads.

    Returns a JSON-serializable telemetry dict. ``objective`` is ``"simpo"`` or
    ``"dpo"`` / ``"cached_ref_dpo"`` (the latter requires ``ref_c_sum`` and
    ``ref_r_sum`` from ``cache_reference_logprobs``).
    """
    if float(cfa_lambda) < 0:
        raise ValueError(f"cfa_lambda must be >= 0, got {cfa_lambda!r}")
    if float(cfa_lambda) > 0 and cfa_batch is None:
        raise ValueError("cfa_lambda > 0 needs cfa_batch from build_hidden_cfa_cache")
    if objective not in ("simpo", "dpo", "cached_ref_dpo"):
        raise ValueError(f"unknown objective {objective!r}; expected 'simpo' or 'dpo'")
    if objective != "simpo" and (ref_c_sum is None or ref_r_sum is None):
        raise ValueError("cached-ref DPO needs ref_c_sum/ref_r_sum from cache_reference_logprobs")
    if hasattr(model, "train"):
        model.train()
    c_sum, c_mean, c_len, r_sum, r_mean, r_len = batched_branch_logprobs(model, batch)
    metrics: dict = {}
    if objective == "simpo":
        loss, metrics = simpo_loss(
            c_mean, r_mean, beta=2.0 if beta is None else float(beta),
            gamma=float(gamma), nll_alpha=float(nll_alpha),
        )
        margin_key, acc_key = "margin_mean", "pref_acc"
    else:
        loss, metrics = cached_ref_dpo_loss(
            c_sum, r_sum, ref_c_sum, ref_r_sum, beta=0.1 if beta is None else float(beta)
        )
        margin_key, acc_key = "dpo_margin_mean", "dpo_acc"
    cfa_value = 0.0
    if cfa_batch is not None and float(cfa_lambda) > 0:
        anchor_ids, h_star, w_tilde = _cfa_terms(cfa_batch)
        cfa_loss = hidden_cfa_loss(model, anchor_ids, h_star, w_tilde)
        loss = loss + float(cfa_lambda) * cfa_loss
        cfa_value = float(cfa_loss.detach())
    loss_value = float(loss.detach())
    loss.backward()
    if clip_grad_norm is not None:
        if optimizer is not None and getattr(optimizer, "param_groups", None):
            clip_params = [p for g in optimizer.param_groups for p in g["params"]]
        else:
            clip_params = list(model.parameters())
        grad_norm = float(torch.nn.utils.clip_grad_norm_(clip_params, float(clip_grad_norm)))
    else:
        grad_norm = 0.0
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    margin = float(metrics[margin_key])
    pref_acc = float(metrics[acc_key])
    telemetry = {
        "loss": loss_value,
        "objective": objective,
        "finite": bool(math.isfinite(loss_value) and math.isfinite(grad_norm)),
        "grad_norm": grad_norm,
        "margin": margin,
        "margin_mean": margin,
        "pref_acc": pref_acc,
        "chosen_len_mean": float(c_len.to(torch.float32).mean()) if c_len.numel() else 0.0,
        "rejected_len_mean": float(r_len.to(torch.float32).mean()) if r_len.numel() else 0.0,
        "cfa_loss": cfa_value,
        "cfa_lambda": float(cfa_lambda),
        **{k: float(v) for k, v in metrics.items()},
    }
    return telemetry


@torch.no_grad()
def evaluate_preferences(model, records, *, batch_size: int = 8, pad_id: int = 0,
                         max_seq_len: int | None = None,
                         device=None, ref_c_sum=None, ref_r_sum=None,
                         beta: float = 2.0, gamma: float = 0.5, dpo_beta: float = 0.1) -> dict:
    """Evaluate pairwise preference accuracy and margins on ``preference-pair-v1`` records."""
    rec_list = list(records)
    if not rec_list:
        raise ValueError("records must not be empty")
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval"):
        model.eval()
    try:
        c_means, r_means, c_sums, r_sums = [], [], [], []
        bs = int(batch_size)
        for i in range(0, len(rec_list), bs):
            batch = collate_preference_batch(rec_list[i:i + bs], pad_id=pad_id, max_seq_len=max_seq_len)
            cs, cm, _, rs, rm, _ = batched_branch_logprobs(model, batch)
            c_sums.append(cs.detach().cpu())
            r_sums.append(rs.detach().cpu())
            c_means.append(cm.detach().cpu())
            r_means.append(rm.detach().cpu())
        all_cm = torch.cat(c_means)
        all_rm = torch.cat(r_means)
        all_cs = torch.cat(c_sums)
        all_rs = torch.cat(r_sums)
        margin = all_cm - all_rm
        out = {
            "n_pairs": len(rec_list),
            "pref_acc": float((margin > 0).to(torch.float32).mean()),
            "margin_mean": float(margin.mean()),
            "chosen_lp_mean": float(all_cm.mean()),
            "rejected_lp_mean": float(all_rm.mean()),
            "simpo_beta": float(beta),
            "simpo_gamma": float(gamma),
        }
        if ref_c_sum is not None and ref_r_sum is not None:
            rc = torch.as_tensor(ref_c_sum, dtype=torch.float32)
            rr = torch.as_tensor(ref_r_sum, dtype=torch.float32)
            dpo_m = float(dpo_beta) * ((all_cs.float() - rc) - (all_rs.float() - rr))
            out["dpo_acc"] = float((dpo_m > 0).to(torch.float32).mean())
            out["dpo_margin_mean"] = float(dpo_m.mean())
        return out
    finally:
        if was_training and hasattr(model, "train"):
            model.train()


def save_pref_checkpoint(path, model, optimizer, *, step: int, routing_report: dict,
                         extra: dict | None = None) -> Path:
    """Atomically save model weights, HybridOptimizer state (including Muon buf), step, and freeze report."""
    verify_freeze_invariants(model, routing_report)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "pref-ckpt-v1",
        "step": int(step),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "routing_report": routing_report,
        "extra": dict(extra or {}),
    }
    tmp = dest.with_name(f".{dest.name}.tmp")
    with tmp.open("wb") as fh:
        torch.save(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(dest)
    return dest


def load_pref_checkpoint(path, model, optimizer, *, map_location="cpu") -> dict:
    """Restore model weights and HybridOptimizer state (including Muon buf) and check freeze invariants."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    if payload.get("schema") != "pref-ckpt-v1":
        raise ValueError(f"unexpected checkpoint schema: {payload.get('schema')!r}")
    model.load_state_dict(payload["model_state_dict"])
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    routing_report = payload["routing_report"]
    verify_freeze_invariants(model, routing_report)
    return {
        "step": int(payload["step"]),
        "routing_report": routing_report,
        "extra": dict(payload.get("extra") or {}),
    }


def _batch_indices_for_step(n_items: int, batch_size: int, step: int, seed: int) -> list[int]:
    """Deterministic per-step index sample so checkpoint resume sees identical batches as an uninterrupted run."""
    rng = random.Random(int(seed) * 1_000_003 + int(step))
    if batch_size <= n_items:
        return rng.sample(range(n_items), batch_size)
    return [rng.randrange(n_items) for _ in range(batch_size)]


def train_preferences(
    model,
    train_records,
    *,
    steps: int,
    batch_size: int = 4,
    eval_records=None,
    objective: str = "simpo",
    muon_lr: float = 1e-4,
    adamw_lr: float | None = None,
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    weight_decay: float = 0.0,
    adamw_wd: float = 0.0,
    freeze_shared: bool = False,
    freeze_routed: bool = True,
    beta: float | None = None,
    gamma: float = 0.5,
    nll_alpha: float = 0.0,
    cfa_cache=None,
    cfa_lambda: float = 0.0,
    clip_grad_norm: float | None = 1.0,
    pad_id: int = 0,
    max_seq_len: int | None = None,
    device=None,
    seed: int = 0,
    checkpoint_dir=None,
    save_every: int = 0,
    resume_from=None,
) -> dict:
    """Resumable Stage 2 preference training loop using Hybrid Muon with checkpointing and optim_step_share."""
    tr = list(train_records)
    if not tr:
        raise ValueError("train_records must not be empty")
    if int(steps) < 1:
        raise ValueError(f"steps must be >= 1, got {steps!r}")
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
    if int(save_every) < 0:
        raise ValueError(f"save_every must be >= 0, got {save_every!r}")

    optimizer, routing_report = build_muon_pref_optimizer(
        model,
        muon_lr=muon_lr,
        adamw_lr=adamw_lr,
        momentum=momentum,
        nesterov=nesterov,
        ns_steps=ns_steps,
        weight_decay=weight_decay,
        adamw_wd=adamw_wd,
        freeze_shared=freeze_shared,
        freeze_routed=freeze_routed,
    )

    ref_train_c = ref_train_r = None
    ref_eval_c = ref_eval_r = None
    if objective != "simpo":
        ref_train_c, ref_train_r = cache_reference_logprobs(
            model, tr, batch_size=batch_size, pad_id=pad_id, max_seq_len=max_seq_len, device=device
        )
        if eval_records:
            ref_eval_c, ref_eval_r = cache_reference_logprobs(
                model, eval_records, batch_size=batch_size, pad_id=pad_id, max_seq_len=max_seq_len, device=device
            )

    start_step = 0
    prior_train_s = 0.0
    if resume_from is not None:
        resumed = load_pref_checkpoint(resume_from, model, optimizer, map_location="cpu" if device is None else device)
        start_step = int(resumed["step"])
        routing_report = resumed["routing_report"]
        prior_train_s = float(resumed["extra"].get("train_seconds", 0.0))

    eval_before = (
        evaluate_preferences(model, eval_records, batch_size=batch_size, pad_id=pad_id, max_seq_len=max_seq_len,
                             device=device, ref_c_sum=ref_eval_c, ref_r_sum=ref_eval_r)
        if eval_records else None
    )

    history: list[dict] = []
    ckpt_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
    last_ckpt: str | None = None
    t_loop0 = time.perf_counter()

    for step in range(start_step + 1, int(steps) + 1):
        idxs = _batch_indices_for_step(len(tr), int(batch_size), step, seed)
        batch = collate_preference_batch([tr[i] for i in idxs], pad_id=pad_id, max_seq_len=max_seq_len)
        rc = ref_train_c[idxs].to(device) if ref_train_c is not None and device is not None else (ref_train_c[idxs] if ref_train_c is not None else None)
        rr = ref_train_r[idxs].to(device) if ref_train_r is not None and device is not None else (ref_train_r[idxs] if ref_train_r is not None else None)
        tele = run_pref_step(
            model,
            optimizer,
            batch,
            objective=objective,
            beta=beta,
            gamma=gamma,
            nll_alpha=nll_alpha,
            ref_c_sum=rc,
            ref_r_sum=rr,
            cfa_batch=cfa_cache,
            cfa_lambda=cfa_lambda,
            clip_grad_norm=clip_grad_norm,
        )
        tele["step"] = step
        history.append(tele)
        if ckpt_dir is not None and int(save_every) > 0 and step % int(save_every) == 0:
            elapsed = prior_train_s + (time.perf_counter() - t_loop0)
            saved = save_pref_checkpoint(
                ckpt_dir / f"step_{step:06d}.pt",
                model,
                optimizer,
                step=step,
                routing_report=routing_report,
                extra={"train_seconds": elapsed, "objective": objective},
            )
            last_ckpt = str(saved)

    total_train_s = prior_train_s + (time.perf_counter() - t_loop0)
    verify_freeze_invariants(model, routing_report)
    if ckpt_dir is not None and last_ckpt != str(ckpt_dir / f"step_{int(steps):06d}.pt"):
        saved = save_pref_checkpoint(
            ckpt_dir / f"step_{int(steps):06d}.pt",
            model,
            optimizer,
            step=int(steps),
            routing_report=routing_report,
            extra={"train_seconds": total_train_s, "objective": objective},
        )
        last_ckpt = str(saved)

    eval_after = (
        evaluate_preferences(model, eval_records, batch_size=batch_size, pad_id=pad_id, max_seq_len=max_seq_len,
                             device=device, ref_c_sum=ref_eval_c, ref_r_sum=ref_eval_r)
        if eval_records else None
    )
    return {
        "steps_completed": int(steps),
        "resumed_from_step": start_step,
        "objective": objective,
        "routing_report": routing_report,
        "optimizer_summary": optimizer.summary(total_train_s),
        "eval_before": eval_before,
        "eval_after": eval_after,
        "last_checkpoint": last_ckpt,
        "history": history,
    }


def _check_records(path) -> dict:
    records = preference_record.read_records(path)
    chosen_scored = []
    rejected_scored = []
    chosen_total = []
    rejected_total = []
    for rec in records:
        for which, scored_list, total_list in (
            ("chosen", chosen_scored, chosen_total),
            ("rejected", rejected_scored, rejected_total),
        ):
            ids, mask = preference_record.branch_ids_and_mask(rec, which)
            scored_list.append(int(sum(mask)))
            total_list.append(len(ids))

    def _stats(values):
        if not values:
            return {"total": 0, "min": 0, "max": 0, "mean": 0.0}
        return {
            "total": int(sum(values)),
            "min": int(min(values)),
            "max": int(max(values)),
            "mean": float(sum(values) / len(values)),
        }

    return {
        "schema": SCHEMA,
        "pairs": len(records),
        "chosen_scored_tokens": _stats(chosen_scored),
        "rejected_scored_tokens": _stats(rejected_scored),
        "chosen_total_tokens": _stats(chosen_total),
        "rejected_total_tokens": _stats(rejected_total),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-records", metavar="JSONL", default=None,
                        help="validate a preference-pair-v1 JSONL file and print pair/token stats as JSON")
    args = parser.parse_args(argv)
    if not args.check_records:
        parser.error("--check-records <jsonl> is required")
    print(json.dumps(_check_records(args.check_records), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
