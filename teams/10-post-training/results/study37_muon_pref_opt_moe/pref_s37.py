"""Study 37: First Muon-Only MoE Preference Optimization Study for ERA V5 (#2129 preference-pair-v1 follow-up).

Compares zero-ref-VRAM, 100% Muon-only preference objectives on Qwen1.5-MoE-A2.7B-Chat:
  - SimPO (1e-5 stall check, 1e-4 WithShared, 1e-4 FreezeShared)
  - SimPO + 0.5*NLL(y_w) anti-squeezing anchor
  - SimPO + Hidden-CFA (arXiv:2611.39202, varentropy-weighted hidden anchor, zero ref VRAM)
  - Cached-Ref DPO (beta=0.1, sum log-probs matching post_adapters.py:57, zero ref VRAM)
  - Fresh independent Seed-8888 confirmation on disjoint training pairs (256..511)

Evaluates EVERY arm on BOTH:
  1. 128 disjoint held-out UltraFeedback preference pairs (accuracy, margin, chosen-logp displacement)
  2. 64x4 = 256 verifiable rl-code-v1 functional code completions via real sandboxed verifier
"""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
for _p in (
    HERE,
    STUDIES / "study31_muonh_score_centering_rlvr",
    STUDIES / "study25_muon_rlvr_seed2_cliff_esrl",
    STUDIES / "study19_esrl_moe_rlvr",
    STUDIES / "study17_rdc_moe_rlvr",
    STUDIES / "study15_qwen15moe_rlvr",
    STUDIES / "study11_moe_transfer" / "exec",
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.append(str(_p))

PREF_PINS = {
    "pref_train_512.jsonl": "7a4a99cbb8e643f09f7c5618c7dd197c9956cbf6b667d46f9087001eebd0157c",
    "pref_eval_128.jsonl": "c9104e40a0bd69177cfde02b68fe26667b71eb4fa11cd97cdc9236f69d52cfd4",
}

MAX_SEQ_LEN = 768
TRAIN_PAIRS_PER_SEED = 256
BATCH_PAIRS = 8
STEPS = TRAIN_PAIRS_PER_SEED // BATCH_PAIRS  # 32 optimizer updates
SIMPO_BETA = 2.0
SIMPO_GAMMA = 0.5
DPO_BETA = 0.1
NLL_ALPHA = 0.5
CFA_LAMBDA = 1.0
CFA_POOL_N = 128
CFA_SEQ_LEN = 128
CFA_BATCH = 4
CFA_SEED = 37100
CODE_EVAL_SEED = 7777


@dataclass(frozen=True)
class ArmPlan37:
    name: str
    seed: int
    pair_offset: int          # 0 for seed 7777 (pairs 0..255), 256 for seed 8888 (pairs 256..511)
    objective: str            # "base" | "simpo" | "simpo_nll" | "simpo_cfa" | "dpo"
    muon_lr: float
    freeze_shared: bool = True
    muon_wd: float = 0.0
    steps: int = STEPS


PHASE1: tuple[ArmPlan37, ...] = (
    ArmPlan37("Base", 7777, 0, "base", 0.0, freeze_shared=True, steps=0),
    ArmPlan37("Muon_SimPO_1e5_WithShared_s7777", 7777, 0, "simpo", 1e-5, freeze_shared=False),
    ArmPlan37("Muon_SimPO_1e4_WithShared_s7777", 7777, 0, "simpo", 1e-4, freeze_shared=False),
    ArmPlan37("Muon_SimPO_1e4_FreezeShared_s7777", 7777, 0, "simpo", 1e-4, freeze_shared=True),
    ArmPlan37("Muon_SimPO_1e4_FreezeShared_NLL_s7777", 7777, 0, "simpo_nll", 1e-4, freeze_shared=True),
    ArmPlan37("Muon_SimPO_1e4_FreezeShared_CFA_s7777", 7777, 0, "simpo_cfa", 1e-4, freeze_shared=True),
    ArmPlan37("Muon_DPO_1e4_FreezeShared_s7777", 7777, 0, "dpo", 1e-4, freeze_shared=True),
)
PHASE2_WINNER_NAME = "Muon_s37_winner_s8888"
PHASE2_CTRL_NAME = "Muon_SimPO_1e4_WithShared_s8888"
ALL_ARM_NAMES = (*(p.name for p in PHASE1), PHASE2_WINNER_NAME, PHASE2_CTRL_NAME)
REPORTS = frozenset(f"{n}.json" for n in (*ALL_ARM_NAMES, "paired", "progress", "run"))
MANIFEST = "SHA256SUMS.txt"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_pref_inputs(root: Path) -> tuple[list[dict], list[dict]]:
    for fn, expected in PREF_PINS.items():
        got = sha256_file(root / fn)
        if got != expected:
            raise ValueError(f"pref input checksum mismatch for {fn}: {got} != {expected}")
    tr = [json.loads(l) for l in (root / "pref_train_512.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ev = [json.loads(l) for l in (root / "pref_eval_128.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(tr) == 512 and len(ev) == 128
    assert {r["id"] for r in tr}.isdisjoint({r["id"] for r in ev})
    return tr, ev


def encode_pref_pair(tok, row: dict, max_len: int = MAX_SEQ_LEN) -> dict[str, Any]:
    """Encode prompt + chosen and prompt + rejected with exact response-only supervision masks."""
    if hasattr(tok, "apply_chat_template"):
        prompt_text = tok.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        prompt_text = f"User: {row['prompt']}\nAssistant: "
    p_ids = tok.encode(prompt_text, add_special_tokens=False)
    eos_id = getattr(tok, "eos_token_id", None)

    def _branch(text: str) -> tuple[list[int], int]:
        r_ids = tok.encode(text, add_special_tokens=False)
        if eos_id is not None and (not r_ids or r_ids[-1] != eos_id):
            r_ids = r_ids + [int(eos_id)]
        # Keep prompt up to max_len//2 so responses always have >= max_len//2 room
        p_cap = p_ids[: max_len // 2]
        rem = max(1, max_len - len(p_cap))
        r_cap = r_ids[:rem]
        return p_cap + r_cap, len(p_cap)

    c_ids, c_plen = _branch(row["chosen"])
    r_ids, r_plen = _branch(row["rejected"])
    return {
        "id": row["id"],
        "chosen_ids": c_ids,
        "chosen_plen": c_plen,
        "rejected_ids": r_ids,
        "rejected_plen": r_plen,
    }


def branch_logp(model: torch.nn.Module, seq_ids: list[int], prompt_len: int, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return (sum_logp, mean_logp, n_resp_tokens) over strictly response tokens [prompt_len .. L-1]."""
    ids = torch.tensor([seq_ids], dtype=torch.long, device=device)
    out = model(input_ids=ids, use_cache=False)
    logits = out.logits if hasattr(out, "logits") else out[0]
    # Shift: position t predicts token t+1
    shift_logits = logits[:, :-1, :].float()
    targets = ids[:, 1:]
    # Response tokens are indices >= prompt_len in ids -> positions >= max(0, prompt_len - 1) in shift_logits
    start = max(0, int(prompt_len) - 1)
    resp_logits = shift_logits[:, start:, :]
    resp_targets = targets[:, start:]
    n_tok = int(resp_targets.shape[1])
    if n_tok <= 0:
        raise ValueError(f"Empty response slice: len={len(seq_ids)} prompt_len={prompt_len}")
    log_probs = F.log_softmax(resp_logits, dim=-1)
    tok_lp = log_probs.gather(-1, resp_targets.unsqueeze(-1)).squeeze(-1)  # [1, n_tok]
    sum_lp = tok_lp.sum()
    mean_lp = sum_lp / float(n_tok)
    return sum_lp, mean_lp, n_tok


def simpo_pair_loss(
    chosen_mean_lp: torch.Tensor,
    rejected_mean_lp: torch.Tensor,
    *,
    beta: float = SIMPO_BETA,
    gamma: float = SIMPO_GAMMA,
    nll_alpha: float = 0.0,
) -> tuple[torch.Tensor, float]:
    """Reference-free SimPO loss (optional + nll_alpha * NLL(chosen))."""
    margin = beta * (chosen_mean_lp - rejected_mean_lp) - gamma
    loss = -F.logsigmoid(margin)
    if nll_alpha > 0.0:
        loss = loss + nll_alpha * (-chosen_mean_lp)
    return loss, float(margin.detach().item())


def dpo_pair_loss(
    chosen_sum_lp: torch.Tensor,
    rejected_sum_lp: torch.Tensor,
    ref_chosen_sum_lp: float,
    ref_rejected_sum_lp: float,
    *,
    beta: float = DPO_BETA,
) -> tuple[torch.Tensor, float]:
    """Exact cached-ref DPO loss (sum log-probs matching teams/10-post-training/adapters/post_adapters.py:57)."""
    margin = beta * ((chosen_sum_lp - ref_chosen_sum_lp) - (rejected_sum_lp - ref_rejected_sum_lp))
    loss = -F.logsigmoid(margin)
    return loss, float(margin.detach().item())


@torch.no_grad()
def build_hidden_cfa_cache_hf(
    model: torch.nn.Module,
    vocab_size: int,
    *,
    n_rows: int = CFA_POOL_N,
    seq_len: int = CFA_SEQ_LEN,
    seed: int = CFA_SEED,
    device: torch.device | str = "cuda",
    batch_size: int = 8,
) -> dict[str, Any]:
    """Offline single pass on frozen base model to cache (h_star [N,T,d], w_tilde [N,T]) for Hidden-CFA."""
    was_train = model.training
    model.eval()
    g = torch.Generator().manual_seed(seed)
    # Exclude low special token IDs [0..31] and top special range
    lo = min(32, max(0, vocab_size - 2))
    hi = max(lo + 1, vocab_size - 64 if vocab_size > 256 else vocab_size)
    anchor_ids = torch.randint(lo, hi, (n_rows, seq_len), generator=g, dtype=torch.long)

    base_mod = model.model if hasattr(model, "model") else model
    lm_head = model.lm_head
    d = int(lm_head.weight.shape[1])
    h_star_all = torch.empty((n_rows, seq_len, d), dtype=torch.float16)
    w_tilde_all = torch.empty((n_rows, seq_len), dtype=torch.float32)
    ent_sum = 0.0
    var_sum = 0.0
    tok_cnt = 0

    try:
        for s in range(0, n_rows, batch_size):
            e = min(n_rows, s + batch_size)
            ids = anchor_ids[s:e].to(device)
            out = base_mod(input_ids=ids, use_cache=False)
            h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            logits = lm_head(h).float()
            log_p = F.log_softmax(logits, dim=-1)
            p = log_p.exp()
            ent = -(p * log_p).sum(dim=-1)
            e_sq = (p * (log_p * log_p)).sum(dim=-1)
            varent = (e_sq - ent * ent).clamp_min(0.0)
            w_tilde = varent / varent.mean(dim=-1, keepdim=True).clamp_min(1e-8)

            h_star_all[s:e] = h.float().to(torch.float16).cpu()
            w_tilde_all[s:e] = w_tilde.cpu()
            ent_sum += float(ent.sum().item())
            var_sum += float(varent.sum().item())
            tok_cnt += int(ids.numel())
    finally:
        if was_train:
            model.train()

    return {
        "anchor_ids": anchor_ids,
        "h_star": h_star_all,
        "w_tilde": w_tilde_all,
        "stats": {
            "n_rows": n_rows,
            "seq_len": seq_len,
            "d_model": d,
            "mean_entropy_nats": ent_sum / max(tok_cnt, 1),
            "mean_varentropy": var_sum / max(tok_cnt, 1),
        },
    }


def hidden_cfa_loss_hf(
    model: torch.nn.Module,
    ids: torch.Tensor,
    h_star: torch.Tensor,
    w_tilde: torch.Tensor,
) -> torch.Tensor:
    """O(BTd) Hidden-CFA loss on HF causal LM (skips lm_head completely!)."""
    base_mod = model.model if hasattr(model, "model") else model
    out = base_mod(input_ids=ids, use_cache=False)
    h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    diff = h.float() - h_star.float()
    return (w_tilde.float() * (diff * diff).mean(dim=-1)).mean()


@torch.no_grad()
def eval_pref_split(
    model: torch.nn.Module,
    encoded_pairs: list[dict],
    device: torch.device | str,
    ref_scores: list[dict] | None = None,
) -> dict[str, Any]:
    """Evaluate preference accuracy, margins, and chosen/rejected logp displacement."""
    was_train = model.training
    model.eval()
    rows_out: list[dict[str, Any]] = []
    try:
        for i, item in enumerate(encoded_pairs):
            c_sum, c_mean, c_n = branch_logp(model, item["chosen_ids"], item["chosen_plen"], device)
            r_sum, r_mean, r_n = branch_logp(model, item["rejected_ids"], item["rejected_plen"], device)
            cs, cm = float(c_sum.item()), float(c_mean.item())
            rs, rm = float(r_sum.item()), float(r_mean.item())
            row = {
                "id": item["id"],
                "c_sum": cs, "c_mean": cm, "c_tok": c_n,
                "r_sum": rs, "r_mean": rm, "r_tok": r_n,
                "win_mean": 1 if cm > rm else 0,
                "win_sum": 1 if cs > rs else 0,
                "margin_mean": cm - rm,
            }
            if ref_scores is not None:
                rc, rr = ref_scores[i]["c_sum"], ref_scores[i]["r_sum"]
                rcm, rrm = ref_scores[i]["c_mean"], ref_scores[i]["r_mean"]
                dpo_m = (cs - rc) - (rs - rr)
                row["dpo_margin"] = dpo_m
                row["win_dpo"] = 1 if dpo_m > 0.0 else 0
                row["delta_c_mean"] = cm - rcm
                row["delta_r_mean"] = rm - rrm
            rows_out.append(row)
    finally:
        if was_train:
            model.train()

    n = max(len(rows_out), 1)
    summary = {
        "n_pairs": len(rows_out),
        "pref_acc_mean": sum(r["win_mean"] for r in rows_out) / n,
        "pref_acc_sum": sum(r["win_sum"] for r in rows_out) / n,
        "mean_chosen_lp": sum(r["c_mean"] for r in rows_out) / n,
        "mean_rejected_lp": sum(r["r_mean"] for r in rows_out) / n,
        "mean_margin": sum(r["margin_mean"] for r in rows_out) / n,
        "per_pair_wins_mean": [r["win_mean"] for r in rows_out],
        "per_pair_wins_dpo": [r.get("win_dpo", r["win_mean"]) for r in rows_out],
    }
    if ref_scores is not None:
        summary["pref_acc_dpo"] = sum(r["win_dpo"] for r in rows_out) / n
        summary["mean_dpo_margin"] = sum(r["dpo_margin"] for r in rows_out) / n
        summary["delta_chosen_lp"] = sum(r["delta_c_mean"] for r in rows_out) / n
        summary["delta_rejected_lp"] = sum(r["delta_r_mean"] for r in rows_out) / n
    return summary, rows_out


def paired_bootstrap_ci(vals_a: list[float], vals_b: list[float], *, n_boot: int = 2000, seed: int = 37000) -> dict[str, Any]:
    """Paired bootstrap CI for mean(vals_a) - mean(vals_b) over independent items (pairs or problems)."""
    assert len(vals_a) == len(vals_b) and len(vals_a) > 0
    n = len(vals_a)
    diffs = [float(a) - float(b) for a, b in zip(vals_a, vals_b)]
    obs = sum(diffs) / n
    gained = sum(1 for d in diffs if d > 0)
    lost = sum(1 for d in diffs if d < 0)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    return {
        "diff": obs,
        "ci_lo": boots[int(0.025 * n_boot)],
        "ci_hi": boots[int(0.975 * n_boot)],
        "gained": gained,
        "lost": lost,
        "n": n,
    }


def select_s37_winner(arms: dict[str, dict]) -> dict[str, Any]:
    """Deterministic Phase-1 winner among active 1e-4 arms (arms 2..6)."""
    base_p1 = float(arms["Base"]["code"]["pass1"])
    candidates = [p for p in PHASE1 if p.objective != "base" and p.muon_lr >= 1e-4 and p.name in arms]
    # Tier 1: preserves code pass@1 within -1.5 pp of Base, highest held-out pref_acc_mean
    tier1 = [p for p in candidates if float(arms[p.name]["code"]["pass1"]) >= base_p1 - 0.015]
    pool = tier1 if tier1 else candidates
    if not pool:
        return {"selected_arm": None, "reason": "no_candidate"}
    best = max(pool, key=lambda p: (float(arms[p.name]["pref"]["pref_acc_mean"]), float(arms[p.name]["code"]["pass1"])))
    return {
        "selected_arm": best.name,
        "selected_objective": best.objective,
        "selected_muon_lr": best.muon_lr,
        "selected_freeze_shared": best.freeze_shared,
        "reason": "tier1_code_preserved_max_pref_acc" if tier1 else "tier2_fallback_max_pref_acc",
    }


def run_study37(
    mount: Path,
    model_dir: Path,
    *,
    max_seconds: int = 2700,
    hourly_usd: float = 4.54,
    cap_usd: float = 6.00,
    commit_fn=None,
) -> dict[str, Any]:
    from muonh_learner_s31 import MuonLearner31
    from study_io import verify as verify_rl, write_report
    from train_s15 import eval_policy, make_policy, tokenize
    from train_s31 import DetailedVerifier

    started = time.monotonic()
    deadline = started + max_seconds
    source = mount / "inputs"
    out = mount / "reports"
    out.mkdir(parents=True, exist_ok=True)
    commit = commit_fn or (lambda: None)

    def save_manifest():
        paths = sorted(p for p in out.iterdir() if p.name != MANIFEST and p.is_file())
        tmp = out / ".manifest.tmp"
        tmp.write_text("".join(f"{sha256_file(p)}  {p.name}\n" for p in paths))
        tmp.replace(out / MANIFEST)
        commit()

    def write_json(name: str, obj: dict):
        (out / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
        save_manifest()

    with tempfile.TemporaryDirectory(prefix="s37-work-") as td:
        inputs = Path(td) / "inputs"
        shutil.copytree(source, inputs)
        _, held_rl = verify_rl(inputs)
        held_64 = held_rl[:64]
        pref_train_raw, pref_eval_raw = verify_pref_inputs(inputs)

        model, tok, routers = make_policy(model_dir)
        model.config.use_cache = False
        device = next(model.parameters()).device
        learner = MuonLearner31(model)
        held_64_tok = tokenize(tok, held_64)

        pref_train_enc = [encode_pref_pair(tok, r, MAX_SEQ_LEN) for r in pref_train_raw]
        pref_eval_enc = [encode_pref_pair(tok, r, MAX_SEQ_LEN) for r in pref_eval_raw]

        # 1. Precompute offline ref log-probs (for DPO & displacement tracking) + Hidden-CFA cache ONCE!
        print("[S37] Caching Base reference log-probs (train 512 + eval 128) & Hidden-CFA anchors...", flush=True)
        t_ref = time.monotonic()
        _, ref_train_rows = eval_pref_split(model, pref_train_enc, device, ref_scores=None)
        ref_eval_summary, ref_eval_rows = eval_pref_split(model, pref_eval_enc, device, ref_scores=None)
        cfa_cache = build_hidden_cfa_cache_hf(
            model, int(model.config.vocab_size), n_rows=CFA_POOL_N, seq_len=CFA_SEQ_LEN,
            seed=CFA_SEED, device=device, batch_size=8,
        )
        print(f"[S37] Offline ref + CFA cache built in {time.monotonic()-t_ref:.1f}s | base pref_acc={ref_eval_summary['pref_acc_mean']:.4f}", flush=True)

        arms_done: dict[str, dict] = {}
        # Load any previously completed arm reports on resume
        for name in ALL_ARM_NAMES:
            p = out / f"{name}.json"
            if p.is_file():
                arms_done[name] = json.loads(p.read_text())

        with closing(DetailedVerifier(inputs, (source, inputs))) as scorer:
            def eval_code(arm_name: str, eval_seed: int) -> dict[str, Any]:
                # Exact Study 24/25/31 64x4=256 held-out rl-code-v1 evaluation
                model.eval()
                res = eval_policy(model, routers, tok, scorer, held_64_tok, seed=eval_seed)
                return res

            def run_arm(plan: ArmPlan37):
                if plan.name in arms_done:
                    print(f"[S37] Skipping completed arm {plan.name}", flush=True)
                    return
                if time.monotonic() >= deadline:
                    raise TimeoutError("SOFT_STOP_DEADLINE")
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                t0 = time.monotonic()
                routing = learner.configure(
                    muon_lr=plan.muon_lr if plan.muon_lr > 0 else 1e-4,
                    freeze_shared=plan.freeze_shared,
                    optimizer_mode="muon",
                    muon_wd=plan.muon_wd,
                    ns_steps=5,
                )
                step_logs: list[dict[str, Any]] = []
                if plan.objective != "base" and plan.steps > 0:
                    model.train()
                    idx_pool = list(range(plan.pair_offset, plan.pair_offset + TRAIN_PAIRS_PER_SEED))
                    rng = random.Random(plan.seed)
                    rng.shuffle(idx_pool)
                    for step in range(1, plan.steps + 1):
                        batch_idxs = idx_pool[(step - 1) * BATCH_PAIRS : step * BATCH_PAIRS]
                        loss_sum = 0.0
                        margin_sum = 0.0
                        cfa_loss_val = 0.0
                        for bi in batch_idxs:
                            item = pref_train_enc[bi]
                            c_sum, c_mean, _ = branch_logp(model, item["chosen_ids"], item["chosen_plen"], device)
                            r_sum, r_mean, _ = branch_logp(model, item["rejected_ids"], item["rejected_plen"], device)
                            if plan.objective == "simpo":
                                lp, mg = simpo_pair_loss(c_mean, r_mean, nll_alpha=0.0)
                            elif plan.objective == "simpo_nll":
                                lp, mg = simpo_pair_loss(c_mean, r_mean, nll_alpha=NLL_ALPHA)
                            elif plan.objective == "simpo_cfa":
                                lp, mg = simpo_pair_loss(c_mean, r_mean, nll_alpha=0.0)
                            elif plan.objective == "dpo":
                                rr = ref_train_rows[bi]
                                lp, mg = dpo_pair_loss(c_sum, r_sum, rr["c_sum"], rr["r_sum"])
                            else:
                                raise ValueError(f"unknown objective {plan.objective}")
                            (lp / float(BATCH_PAIRS)).backward()
                            loss_sum += float(lp.detach().item()) / float(BATCH_PAIRS)
                            margin_sum += mg / float(BATCH_PAIRS)

                        if plan.objective == "simpo_cfa":
                            g_anc = torch.Generator().manual_seed(plan.seed * 1000 + step)
                            a_idx = torch.randint(0, CFA_POOL_N, (CFA_BATCH,), generator=g_anc)
                            a_ids = cfa_cache["anchor_ids"][a_idx].to(device)
                            a_h = cfa_cache["h_star"][a_idx].to(device)
                            a_w = cfa_cache["w_tilde"][a_idx].to(device)
                            lcfa = hidden_cfa_loss_hf(model, a_ids, a_h, a_w)
                            (CFA_LAMBDA * lcfa).backward()
                            cfa_loss_val = float(lcfa.detach().item())

                        gn, skipped = learner.update()
                        if not math.isfinite(loss_sum) or not math.isfinite(gn):
                            raise RuntimeError(f"Non-finite in {plan.name} step {step}: loss={loss_sum} gn={gn}")
                        step_logs.append({
                            "step": step, "loss": round(loss_sum, 5), "margin": round(margin_sum, 5),
                            "cfa_loss": round(cfa_loss_val, 5), "grad_norm": round(gn, 4), "zero_grad_skipped": skipped,
                        })
                    torch.cuda.empty_cache()

                t_train = time.monotonic() - t0
                disp = learner.displacement_and_freeze_report()
                assert disp["frozen_routed_sha256"]["pass"], "Routed freeze violated!"
                assert disp["frozen_shared_sha256"]["pass"], "Shared freeze violated!"

                pref_res, _ = eval_pref_split(model, pref_eval_enc, device, ref_scores=ref_eval_rows)
                code_res = eval_code(plan.name, CODE_EVAL_SEED)
                arm_report = {
                    "plan": asdict(plan),
                    "routing": routing,
                    "displacement": disp,
                    "pref": pref_res,
                    "code": code_res,
                    "train_seconds": round(t_train, 2),
                    "total_seconds": round(time.monotonic() - t0, 2),
                    "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0,
                    "step_logs": step_logs,
                }
                arms_done[plan.name] = arm_report
                write_json(plan.name, arm_report)
                print(
                    f"[S37] DONE {plan.name}: pref_acc={pref_res['pref_acc_mean']*100:.2f}% "
                    f"(dpo_acc={pref_res['pref_acc_dpo']*100:.2f}%, d_ch_lp={pref_res['delta_chosen_lp']:+.4f}) | "
                    f"code pass@1={code_res['pass1']*100:.2f}% pass@4={code_res['pass4']*100:.2f}% "
                    f"ext={code_res['extractable']*100:.1f}% syn={code_res['outcomes'].get('syntax', 0)} | "
                    f"||dW||={disp['delta_frobenius_total']:.4f} wall={arm_report['total_seconds']}s",
                    flush=True,
                )

            status = "DONE"
            stop_reason = None
            selection = None
            try:
                for p in PHASE1:
                    run_arm(p)
                selection = select_s37_winner(arms_done)
                print(f"[S37] PHASE2_SELECTION: {json.dumps(selection)}", flush=True)
                if selection.get("selected_arm"):
                    run_arm(ArmPlan37(
                        PHASE2_WINNER_NAME, 8888, 256,
                        selection["selected_objective"], selection["selected_muon_lr"],
                        freeze_shared=selection["selected_freeze_shared"],
                    ))
                    run_arm(ArmPlan37(PHASE2_CTRL_NAME, 8888, 256, "simpo", 1e-4, freeze_shared=False))
            except TimeoutError as exc:
                status, stop_reason = "STOPPED", str(exc)

            # Compute exact paired bootstrap contrasts for both pref_acc and code pass@1!
            paired = {"pref_vs_base": {}, "code_vs_base": {}, "pairwise": {}}
            if "Base" in arms_done:
                b_pref = arms_done["Base"]["pref"]["per_pair_wins_mean"]
                b_code = [float(x) / 4.0 for x in arms_done["Base"]["code"]["success_counts"]]
                for name, rep in arms_done.items():
                    if name == "Base":
                        continue
                    paired["pref_vs_base"][name] = paired_bootstrap_ci(rep["pref"]["per_pair_wins_mean"], b_pref, seed=37001)
                    c_code = [float(x) / 4.0 for x in rep["code"]["success_counts"]]
                    paired["code_vs_base"][name] = paired_bootstrap_ci(c_code, b_code, seed=37002)
                names = [n for n in ALL_ARM_NAMES if n in arms_done and n != "Base"]
                for a, b in combinations(names, 2):
                    paired["pairwise"][f"{a}__vs__{b}"] = {
                        "pref": paired_bootstrap_ci(arms_done[a]["pref"]["per_pair_wins_mean"], arms_done[b]["pref"]["per_pair_wins_mean"], seed=37003),
                        "code": paired_bootstrap_ci(
                            [float(x) / 4.0 for x in arms_done[a]["code"]["success_counts"]],
                            [float(x) / 4.0 for x in arms_done[b]["code"]["success_counts"]],
                            seed=37004,
                        ),
                    }
            write_json("paired", paired)
            run_summary = {
                "study": "study37_muon_pref_opt_moe",
                "status": status,
                "stop_reason": stop_reason,
                "selection": selection,
                "arms_completed": list(arms_done.keys()),
                "cfa_cache_stats": cfa_cache["stats"],
                "total_wall_seconds": round(time.monotonic() - started, 2),
                "projected_usd": round((time.monotonic() - started) * hourly_usd / 3600.0, 4),
            }
            write_json("run", run_summary)
            return run_summary
