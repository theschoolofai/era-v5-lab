"""Study 49: Unconfounded Norm-Gated Hidden-CFA (rho=0.5) and Stage-Order Law (SimPO -> RLVR vs RLVR -> SimPO + Q-Restore)
on 3:1 Gated DeltaNet + 256E MoE (Qwen/Qwen3.6-35B-A3B, 100% Muon-only, FreezeShared, fresh seed 9999)."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass
from itertools import combinations
import json
import math
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
for _p in (
    HERE,
    STUDIES / "study46_deltanet_s2_to_s3_composition",
    STUDIES / "study43_deltanet_rlvr_seed2_lowlr_cfa",
    STUDIES / "study42_deltanet_rlvr_hiddencfa_qrestore",
    STUDIES / "study40_deltanet_echo_amnesia_hiddencfa",
    STUDIES / "study38_deltanet_35b_muon_pref_cfa",
    STUDIES / "study28_qwen36_35b_deltanet_muon_rlvr",
    STUDIES / "study19_esrl_moe_rlvr",
    STUDIES / "study17_rdc_moe_rlvr",
    STUDIES / "study15_qwen15moe_rlvr",
    STUDIES / "study11_moe_transfer" / "exec",
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.append(str(_p))

SEED = 9999
CODE_EVAL_SEED = 9999
S2_STEPS = 24
S2_BATCH_PAIRS = 8
S2_TRAIN_PAIRS = S2_STEPS * S2_BATCH_PAIRS  # 192 pairs
S3_STEPS = 4
S3_PPS = 8
S3_K = 4
S3_MAX_NEW = 768
CFA_POOL_N = 64
CFA_SEQ_LEN = 128
CFA_BATCH = 4
CFA_SEED = 49000
ECHO_PROBE_PAIRS = 16
ECHO_SEQ_LEN = 128
MANIFEST = "SHA256SUMS.txt"


@dataclass(frozen=True)
class ArmPlan49:
    name: str
    order: str           # base | s2_then_s3 | s3_then_s2 | s3_then_s2_qrestore
    s2_lr: float = 1e-4
    s3_lr: float = 1e-4
    s3_cfa_lambda: float = 0.0
    s3_max_cfa_grad_ratio: float | None = None
    s3_anchor_ref: str = "none"  # none | base | stage2
    freeze_shared: bool = True
    partition_qkv: bool = True


ARMS_49: tuple[ArmPlan49, ...] = (
    ArmPlan49("Base_36B", "base", s2_lr=0.0, s3_lr=0.0),
    ArmPlan49("S2_PlainSimPO_to_S3_PlainRLVR", "s2_then_s3", s2_lr=1e-4, s3_lr=1e-4, s3_cfa_lambda=0.0, s3_max_cfa_grad_ratio=None, s3_anchor_ref="none"),
    ArmPlan49("S2_PlainSimPO_to_S3_FixedHCFA2", "s2_then_s3", s2_lr=1e-4, s3_lr=1e-4, s3_cfa_lambda=2.0, s3_max_cfa_grad_ratio=None, s3_anchor_ref="stage2"),
    ArmPlan49("S2_PlainSimPO_to_S3_NormGatedHCFA_rho0p5", "s2_then_s3", s2_lr=1e-4, s3_lr=1e-4, s3_cfa_lambda=2.0, s3_max_cfa_grad_ratio=0.5, s3_anchor_ref="stage2"),
    ArmPlan49("S3_RLVR_HCFA2_to_S2_PlainSimPO", "s3_then_s2", s2_lr=1e-4, s3_lr=1e-4, s3_cfa_lambda=2.0, s3_max_cfa_grad_ratio=None, s3_anchor_ref="base"),
    ArmPlan49("S3_RLVR_HCFA2_to_S2_PlainSimPO_QRestore", "s3_then_s2_qrestore", s2_lr=1e-4, s3_lr=1e-4, s3_cfa_lambda=2.0, s3_max_cfa_grad_ratio=None, s3_anchor_ref="base"),
)
ALL_ARM_NAMES = tuple(p.name for p in ARMS_49)


def _measure_cfa_grad_geometry(
    rl_grads_cpu: dict[int, torch.Tensor],
    trainable_params: list[torch.nn.Parameter],
) -> dict[str, float]:
    try:
        from rlvr_s43 import measure_cfa_grad_geometry  # type: ignore[import-not-found]
        return measure_cfa_grad_geometry(rl_grads_cpu, trainable_params)
    except ImportError:
        rl_sq = cfa_sq = tot_sq = dot = 0.0
        n_tensors = 0
        for idx, p in enumerate(trainable_params):
            if p.grad is None:
                continue
            g_tot = p.grad.detach().to("cpu", dtype=torch.float32)
            g_rl = rl_grads_cpu.get(idx)
            g_rl_f = torch.zeros_like(g_tot) if g_rl is None else g_rl.to(dtype=torch.float32)
            g_cfa = g_tot - g_rl_f
            rl_sq += float(g_rl_f.square().sum().item())
            cfa_sq += float(g_cfa.square().sum().item())
            tot_sq += float(g_tot.square().sum().item())
            dot += float((g_rl_f * g_cfa).sum().item())
            n_tensors += 1
        rl_norm = math.sqrt(max(rl_sq, 0.0))
        cfa_norm = math.sqrt(max(cfa_sq, 0.0))
        tot_norm = math.sqrt(max(tot_sq, 0.0))
        cos = dot / (rl_norm * cfa_norm) if (rl_norm > 0.0 and cfa_norm > 0.0) else 0.0
        ratio = cfa_norm / rl_norm if rl_norm > 0.0 else 0.0
        proj_tot_on_rl = (rl_sq + dot) / (rl_norm * tot_norm) if (rl_norm > 0.0 and tot_norm > 0.0) else 0.0
        return {
            "n_tensors": n_tensors,
            "rl_grad_norm": float(rl_norm),
            "cfa_scaled_grad_norm": float(cfa_norm),
            "total_grad_norm": float(tot_norm),
            "cfa_to_rl_grad_ratio": float(ratio),
            "cos_rl_cfa": float(cos),
            "cos_total_rl": float(proj_tot_on_rl),
        }


def apply_norm_gated_cfa(
    rl_grads_cpu: dict[int, torch.Tensor],
    trainable_params: list[torch.nn.Parameter],
    max_cfa_grad_ratio: float | None,
) -> dict[str, Any]:
    """Measure RL vs Hidden-CFA gradient geometry in FP32 and optionally rescale ONLY the CFA component
    so ||g_cfa||_2 <= max_cfa_grad_ratio * ||g_rl||_2 before Newton-Schulz5."""
    raw_geom = _measure_cfa_grad_geometry(rl_grads_cpu, trainable_params)
    raw_ratio = float(raw_geom["cfa_to_rl_grad_ratio"])
    if max_cfa_grad_ratio is None or max_cfa_grad_ratio <= 0.0:
        return {
            **raw_geom,
            "raw_cfa_to_rl_grad_ratio": raw_ratio,
            "applied_cfa_scale": 1.0,
            "norm_gated": False,
        }

    if raw_ratio > float(max_cfa_grad_ratio) and raw_ratio > 0.0:
        scale = float(max_cfa_grad_ratio) / raw_ratio
        with torch.no_grad():
            for idx, p in enumerate(trainable_params):
                if p.grad is None:
                    continue
                g_rl = rl_grads_cpu.get(idx)
                if g_rl is None:
                    p.grad.mul_(scale)
                else:
                    g_rl_dev = g_rl.to(device=p.grad.device, dtype=torch.float32)
                    g_tot = p.grad.detach().float()
                    g_cfa = g_tot - g_rl_dev
                    p.grad.copy_((g_rl_dev + scale * g_cfa).to(dtype=p.grad.dtype))
        eff_geom = _measure_cfa_grad_geometry(rl_grads_cpu, trainable_params)
        return {
            **eff_geom,
            "raw_cfa_to_rl_grad_ratio": raw_ratio,
            "applied_cfa_scale": round(scale, 6),
            "norm_gated": True,
        }

    return {
        **raw_geom,
        "raw_cfa_to_rl_grad_ratio": raw_ratio,
        "applied_cfa_scale": 1.0,
        "norm_gated": False,
    }


@torch.no_grad()
def apply_q_restore_from_snap(learner, snap: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Zero-training Q-Restore: roll back ONLY full-attention self_attn.q_proj.weight matrices to `snap`."""
    restored = 0
    restored_names: list[str] = []
    sq_removed = 0.0
    for name, param, master in zip(learner.active_names, learner.params, learner.masters, strict=True):
        if "self_attn.q_proj" not in name:
            continue
        ref_w = snap[name].to(device=master.device, dtype=torch.float64)
        diff = master.detach().double() - ref_w
        sq_removed += float((diff * diff).sum().item())
        master.copy_(snap[name].to(device=master.device, dtype=master.dtype))
        param.copy_(snap[name].to(device=param.device, dtype=param.dtype))
        restored += 1
        restored_names.append(name)
    assert restored > 0, "apply_q_restore_from_snap found 0 self_attn.q_proj matrices"
    return {
        "restored_matrices": restored,
        "restored_names_sample": restored_names[:4],
        "delta_frobenius_removed": round(math.sqrt(max(sq_removed, 0.0)), 6),
    }


def train_rlvr_step_s49(
    model,
    routers,
    tokenizer,
    scorer,
    learner,
    data,
    step: int,
    *,
    cfa_cache: dict[str, Any] | None = None,
    cfa_lambda: float = 0.0,
    max_cfa_grad_ratio: float | None = None,
    horizon: int = S3_MAX_NEW,
    seed: int = SEED,
) -> dict[str, Any]:
    """Exact GRPO+TIS + R3-idx step with optional zero-VRAM FP32 Norm-Gated Hidden-CFA."""
    from grpo import advantages, tis_weights
    from pref_s38 import hidden_cfa_loss_36b
    from train_s28 import (
        StudyStop,
        TEMPERATURE,
        _group_stats,
        _teacher_chunks,
        old_logprobs,
        reward_batch,
        sample_routes,
        token_loss,
    )

    started = time.monotonic()
    prompts = [prompt for _, prompt in data]
    comp, masks, trunc, batches = sample_routes(model, routers, tokenizer, prompts, seed + step, horizon)
    scores = reward_batch(scorer, tokenizer, data, comp)
    groups = []
    for index, (prompt, roll) in enumerate(zip(prompts, batches, strict=True)):
        rewards = torch.tensor([s[0] for s in scores[index * S3_K : (index + 1) * S3_K]], dtype=torch.float32)
        adv = advantages(rewards, "dr_grpo")
        if adv is not None:
            groups.append((roll, len(prompt), adv.to(model.device)))
    scan_stats = {"prompts_scanned": len(data), **_group_stats(scores)}
    rollout_tokens, rollout_trunc = int(masks.sum()), int(trunc.sum())
    rollout_seconds = time.monotonic() - started

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    epochs, tis_clip = [], None
    if groups:
        denom = torch.stack([roll.cmask.sum() for roll, _, _ in groups]).sum()
        old = old_logprobs(model, routers, groups, use_sc=False)
        tis = [tis_weights(lp, roll.rollout_lp, roll.cmask, "dr_grpo", 2.0) for lp, (roll, _, _) in zip(old, groups, strict=True)]
        tis_clipped = torch.stack([((lp - roll.rollout_lp > math.log(2)) & roll.cmask).sum() for lp, (roll, _, _) in zip(old, groups, strict=True)]).sum()
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        try:
            for epoch in (1, 2):
                aggregate = torch.zeros(4, dtype=torch.float64, device=model.device)
                for (roll, plen, adv), prev, weight in zip(groups, old, tis, strict=True):
                    for part, lp, _lp_topk, _cap, actual in _teacher_chunks(model, routers, roll, plen, capture_routes=True):
                        valid = roll.cmask[part]
                        wanted = roll.routes.ids[:, part, plen:]
                        changed = actual.ids[:, :, plen:].ne(wanted).any(-1).any(0)
                        loss, clipped = token_loss(lp, prev[part], adv[part], valid, weight[part], denom)
                        loss.backward()
                        aggregate[0] += loss.detach()
                        aggregate[1] += clipped
                        aggregate[2] += (~torch.isfinite(lp) & valid).sum()
                        aggregate[3] += (changed & valid).sum()

                cfa_val = 0.0
                grad_geom = None
                if cfa_cache is not None and cfa_lambda > 0.0:
                    rl_grads_cpu = {
                        idx: p.grad.detach().to("cpu", dtype=torch.float32)
                        for idx, p in enumerate(trainable_params)
                        if p.grad is not None
                    }
                    g_anc = torch.Generator().manual_seed(seed * 100 + step * 10 + epoch)
                    a_idx = torch.randint(0, int(cfa_cache["anchor_ids"].shape[0]), (CFA_BATCH,), generator=g_anc)
                    lcfa = hidden_cfa_loss_36b(
                        model,
                        cfa_cache["anchor_ids"][a_idx].to(model.device),
                        cfa_cache["h_star"][a_idx].to(model.device),
                        cfa_cache["w_tilde"][a_idx].to(model.device),
                    )
                    (cfa_lambda * lcfa).backward()
                    cfa_val = float(lcfa.detach().item())
                    grad_geom = apply_norm_gated_cfa(rl_grads_cpu, trainable_params, max_cfa_grad_ratio)
                    del rl_grads_cpu

                loss, clipped, bad, flips, tokens, tis_count = torch.cat((aggregate, torch.stack((denom, tis_clipped)))).tolist()
                if flips:
                    raise StudyStop("route_replay_mismatch")
                if tokens <= 0 or bad or not math.isfinite(loss):
                    raise StudyStop("nonfinite_loss_or_log_probability")
                grad_norm, skipped = learner.update()
                tis_clip = tis_count / tokens
                ep_rec: dict[str, Any] = {
                    "epoch": epoch, "loss": loss, "cfa_loss": round(cfa_val, 5), "clip_frac": clipped / tokens,
                    "grad_norm": grad_norm, "zero_grad_skipped": skipped,
                    "tokens": int(tokens), "teacher_route_flip_rate": flips / tokens,
                }
                if grad_geom is not None:
                    ep_rec["grad_geometry"] = grad_geom
                epochs.append(ep_rec)
        finally:
            if hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()

    n = len(scores)
    return {
        "step": step, "rollouts": n, "rollout_temperature": TEMPERATURE,
        **scan_stats,
        "optimizer_updates": len(epochs), "epochs": epochs,
        "rollout_pass_rate": sum(s[0] for s in scores) / n if n else 0.0,
        "rollout_extraction_rate": sum(s[2] for s in scores) / n if n else 0.0,
        "rollout_mean_tokens": rollout_tokens / n if n else 0.0,
        "rollout_truncation_rate": rollout_trunc / n if n else 0.0,
        "rollout_outcomes": dict(Counter(s[1] for s in scores)),
        "tis_clip_frac": tis_clip, "teacher_route_flip_rate": 0.0 if epochs else None,
        "rollout_score_seconds": round(rollout_seconds, 2), "seconds": round(time.monotonic() - started, 2),
    }


def summarize_grad_geometry_s49(step_logs: list[dict[str, Any]]) -> dict[str, Any] | None:
    geoms = [ep["grad_geometry"] for st in step_logs for ep in st.get("epochs", []) if "grad_geometry" in ep]
    if not geoms:
        return None
    def _avg(k: str) -> float:
        return float(sum(g[k] for g in geoms) / len(geoms))
    return {
        "n_updates": len(geoms),
        "mean_rl_grad_norm": _avg("rl_grad_norm"),
        "mean_cfa_scaled_grad_norm": _avg("cfa_scaled_grad_norm"),
        "mean_raw_cfa_to_rl_grad_ratio": _avg("raw_cfa_to_rl_grad_ratio"),
        "max_raw_cfa_to_rl_grad_ratio": max(float(g["raw_cfa_to_rl_grad_ratio"]) for g in geoms),
        "mean_eff_cfa_to_rl_grad_ratio": _avg("cfa_to_rl_grad_ratio"),
        "max_eff_cfa_to_rl_grad_ratio": max(float(g["cfa_to_rl_grad_ratio"]) for g in geoms),
        "mean_applied_cfa_scale": _avg("applied_cfa_scale"),
        "norm_gated_updates": sum(1 for g in geoms if g.get("norm_gated")),
        "mean_cos_rl_cfa": _avg("cos_rl_cfa"),
        "mean_cos_total_rl": _avg("cos_total_rl"),
    }


def run_study49(
    mount: Path,
    model_dir: Path,
    *,
    max_seconds: int = 5000,
    hourly_usd: float = 4.54,
    cap_usd: float = 8.50,
    commit_fn=None,
) -> dict[str, Any]:
    from muon_learner_s28 import MuonLearner36B
    from pipeline_s46 import load_stage2_weights_and_fresh_muon, snapshot_active_weights, stage_delta_frobenius
    from pref_s38 import (
        MAX_SEQ_LEN,
        branch_logp,
        build_hidden_cfa_cache_36b,
        deltanet_vs_fullattn_displacement,
        encode_pref_pair,
        eval_pref_split,
        paired_bootstrap_ci,
        sha256_file,
        simpo_pair_loss,
        strong_base_forgetting_breakdown,
        text_vocab_size,
        verify_pref_inputs,
    )
    from pref_s40 import build_echo_probe_tensors, compute_echo_metrics, extract_hidden_probe
    from study_io import verify as verify_rl
    from train_s28 import DetailedVerifier, eval_policy_36b, make_policy_36b, tokenize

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

    with tempfile.TemporaryDirectory(prefix="s49-work-") as td:
        inputs = Path(td) / "inputs"
        shutil.copytree(source, inputs)
        train_rl, held_rl = verify_rl(inputs)
        held_64 = held_rl[:64]
        pref_train_raw, pref_eval_raw = verify_pref_inputs(inputs)

        print("[S49] Loading Qwen/Qwen3.6-35B-A3B (3:1 Gated DeltaNet + 256E MoE, seed 9999)...", flush=True)
        model, tok, routers = make_policy_36b(model_dir, dry=False)
        model.config.use_cache = False
        device = next(model.parameters()).device
        learner = MuonLearner36B(model)

        pref_train_enc = [encode_pref_pair(tok, r, MAX_SEQ_LEN) for r in pref_train_raw[:S2_TRAIN_PAIRS]]
        pref_eval_enc = [encode_pref_pair(tok, r, MAX_SEQ_LEN) for r in pref_eval_raw]
        rng_rl = random.Random(SEED)
        train_shuffled = list(train_rl)
        rng_rl.shuffle(train_shuffled)
        rl_batches = [tokenize(tok, train_shuffled[s * S3_PPS : (s + 1) * S3_PPS]) for s in range(S3_STEPS)]
        held_64_tok = tokenize(tok, held_64)

        pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
        echo_ids, echo_mask = build_echo_probe_tensors(pref_eval_enc, n_pairs=ECHO_PROBE_PAIRS, seq_len=ECHO_SEQ_LEN, pad_id=pad_id)

        print("[S49] Caching Base pref ref log-probs, ECHO hidden states, & Base Rand Hidden-CFA anchors...", flush=True)
        t_ref = time.monotonic()
        ref_eval_summary, ref_eval_rows = eval_pref_split(model, pref_eval_enc, device, ref_scores=None)
        h_base_echo = extract_hidden_probe(model, echo_ids, device, batch_size=8)
        cfa_base = build_hidden_cfa_cache_36b(
            model, text_vocab_size(model), n_rows=CFA_POOL_N, seq_len=CFA_SEQ_LEN,
            seed=CFA_SEED, device=device, batch_size=4,
        )
        print(
            f"[S49] Base caches built in {time.monotonic()-t_ref:.1f}s | base pref={ref_eval_summary['pref_acc_mean']*100:.2f}% | cfa={cfa_base['stats']}",
            flush=True,
        )

        arms_done: dict[str, dict] = {}
        for name in ALL_ARM_NAMES:
            p = out / f"{name}.json"
            if p.is_file():
                arms_done[name] = json.loads(p.read_text())

        # Shared intermediate snapshots & fast pref+ECHO diagnostics
        s2_plain_snap: dict[str, torch.Tensor] | None = None
        s2_plain_logs: list[dict[str, Any]] = []
        s2_plain_time = 0.0
        cfa_stage2_plain: dict[str, Any] | None = None

        s3_base_snap: dict[str, torch.Tensor] | None = None
        s3_base_logs: list[dict[str, Any]] = []
        s3_base_time = 0.0

        s3_to_s2_snap: dict[str, torch.Tensor] | None = None
        s3_to_s2_logs: list[dict[str, Any]] = []
        s3_to_s2_time = 0.0

        intermediate_evals: dict[str, dict[str, Any]] = {}

        def run_simpo_steps(start_snap: dict[str, torch.Tensor] | None, tag: str) -> tuple[dict[str, Any], list[dict[str, Any]], float]:
            t0 = time.monotonic()
            if start_snap is None:
                routing = learner.configure(muon_lr=1e-4, use_muonh=False, freeze_shared=True, partition_qkv=True, muon_wd=0.0, ns_steps=5)
            else:
                routing = load_stage2_weights_and_fresh_muon(learner, start_snap, muon_lr=1e-4, freeze_shared=True, partition_qkv=True, ns_steps=5)
            step_logs: list[dict[str, Any]] = []
            model.train()
            idx_pool = list(range(S2_TRAIN_PAIRS))
            rng = random.Random(SEED)
            rng.shuffle(idx_pool)
            for step in range(1, S2_STEPS + 1):
                batch_idxs = idx_pool[(step - 1) * S2_BATCH_PAIRS : step * S2_BATCH_PAIRS]
                loss_sum, margin_sum = 0.0, 0.0
                for bi in batch_idxs:
                    item = pref_train_enc[bi]
                    _, c_mean, _ = branch_logp(model, item["chosen_ids"], item["chosen_plen"], device)
                    _, r_mean, _ = branch_logp(model, item["rejected_ids"], item["rejected_plen"], device)
                    lp, mg = simpo_pair_loss(c_mean, r_mean)
                    (lp / float(S2_BATCH_PAIRS)).backward()
                    loss_sum += float(lp.detach().item()) / float(S2_BATCH_PAIRS)
                    margin_sum += mg / float(S2_BATCH_PAIRS)
                gn, skipped = learner.update()
                if not math.isfinite(loss_sum) or not math.isfinite(gn):
                    raise RuntimeError(f"Non-finite in SimPO {tag} step {step}: loss={loss_sum} gn={gn}")
                step_logs.append({
                    "step": step, "loss": round(loss_sum, 5), "margin": round(margin_sum, 5),
                    "grad_norm": round(gn, 4), "zero_grad_skipped": skipped,
                })
            return routing, step_logs, round(time.monotonic() - t0, 2)

        def ensure_s2_plain() -> dict[str, torch.Tensor]:
            nonlocal s2_plain_snap, s2_plain_logs, s2_plain_time, cfa_stage2_plain
            if s2_plain_snap is not None:
                return s2_plain_snap
            _, s2_plain_logs, s2_plain_time = run_simpo_steps(None, "S2_PlainSimPO")
            s2_plain_snap = snapshot_active_weights(learner)
            pref_mid, _ = eval_pref_split(model, pref_eval_enc, device, ref_scores=ref_eval_rows)
            h_mid = extract_hidden_probe(model, echo_ids, device, batch_size=8)
            echo_mid = compute_echo_metrics(h_mid, h_base_echo, echo_mask, model.lm_head.weight)
            disp_mid = learner.displacement_and_freeze_report()
            t_c2 = time.monotonic()
            cfa_stage2_plain = build_hidden_cfa_cache_36b(
                model, text_vocab_size(model), n_rows=CFA_POOL_N, seq_len=CFA_SEQ_LEN,
                seed=CFA_SEED, device=device, batch_size=4,
            )
            assert torch.equal(cfa_stage2_plain["anchor_ids"], cfa_base["anchor_ids"])
            h_shift = float((cfa_stage2_plain["h_star"].float() - cfa_base["h_star"].float()).pow(2).mean().sqrt().item())
            cfa_stage2_plain["stats"]["rms_shift_from_base_h_star"] = round(h_shift, 6)
            intermediate_evals["S2_PlainSimPO"] = {
                "pref": pref_mid, "echo": echo_mid,
                "delta_frobenius_from_base": disp_mid["delta_frobenius_total"],
                "train_seconds": s2_plain_time,
                "cfa_stage2_rms_shift": round(h_shift, 6),
                "cfa_cache_seconds": round(time.monotonic() - t_c2, 2),
            }
            print(
                f"[S49] Shared S2_PlainSimPO ready ({s2_plain_time}s): pref={pref_mid['pref_acc_mean']*100:.2f}% "
                f"ECHO cm={echo_mid['common_mode_norm']:.4f} z={echo_mid['vocab_well_z']:.2f} "
                f"dW={disp_mid['delta_frobenius_total']:.4f} h_shift={h_shift:.5f}",
                flush=True,
            )
            torch.cuda.empty_cache()
            return s2_plain_snap

        with closing(DetailedVerifier(inputs, (source, inputs))) as scorer:
            def run_rlvr_stage(
                plan: ArmPlan49,
                start_snap: dict[str, torch.Tensor] | None,
                active_cfa: dict[str, Any] | None,
            ):
                t0 = time.monotonic()
                if start_snap is None:
                    routing = learner.configure(
                        muon_lr=plan.s3_lr, use_muonh=False,
                        freeze_shared=plan.freeze_shared, partition_qkv=plan.partition_qkv, muon_wd=0.0, ns_steps=5,
                    )
                else:
                    routing = load_stage2_weights_and_fresh_muon(
                        learner, start_snap, muon_lr=plan.s3_lr,
                        freeze_shared=plan.freeze_shared, partition_qkv=plan.partition_qkv, ns_steps=5,
                    )
                s3_logs = []
                for step in range(S3_STEPS):
                    st = train_rlvr_step_s49(
                        model, routers, tok, scorer, learner, rl_batches[step], step,
                        cfa_cache=active_cfa if plan.s3_cfa_lambda > 0.0 else None,
                        cfa_lambda=plan.s3_cfa_lambda,
                        max_cfa_grad_ratio=plan.s3_max_cfa_grad_ratio,
                        horizon=S3_MAX_NEW,
                        seed=SEED,
                    )
                    s3_logs.append(st)
                    gstr = ""
                    if st["epochs"] and "grad_geometry" in st["epochs"][-1]:
                        gg = st["epochs"][-1]["grad_geometry"]
                        gstr = (
                            f" raw_r={gg['raw_cfa_to_rl_grad_ratio']:.3f}"
                            f" eff_r={gg['cfa_to_rl_grad_ratio']:.3f}"
                            f" sc={gg['applied_cfa_scale']:.3f}"
                            f" cos_tot={gg['cos_total_rl']:.3f}"
                        )
                    print(
                        f"[S49] {plan.name} RLVR step {step+1}/{S3_STEPS}: mixed={st['mixed_groups']} "
                        f"upd={st['optimizer_updates']} pass={st['rollout_pass_rate']:.3f} sec={st['seconds']}{gstr}",
                        flush=True,
                    )
                torch.cuda.empty_cache()
                return routing, s3_logs, round(time.monotonic() - t0, 2)

            def ensure_s3_base_and_s2(plan: ArmPlan49) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
                nonlocal s3_base_snap, s3_base_logs, s3_base_time
                nonlocal s3_to_s2_snap, s3_to_s2_logs, s3_to_s2_time
                if s3_base_snap is None:
                    _, s3_base_logs, s3_base_time = run_rlvr_stage(plan, None, cfa_base)
                    s3_base_snap = snapshot_active_weights(learner)
                    pref_mid, _ = eval_pref_split(model, pref_eval_enc, device, ref_scores=ref_eval_rows)
                    h_mid = extract_hidden_probe(model, echo_ids, device, batch_size=8)
                    echo_mid = compute_echo_metrics(h_mid, h_base_echo, echo_mask, model.lm_head.weight)
                    disp_mid = learner.displacement_and_freeze_report()
                    intermediate_evals["S3_Base_to_RLVR_HCFA2"] = {
                        "pref": pref_mid, "echo": echo_mid,
                        "delta_frobenius_from_base": disp_mid["delta_frobenius_total"],
                        "s3_grad_geometry_summary": summarize_grad_geometry_s49(s3_base_logs),
                        "train_seconds": s3_base_time,
                    }
                    print(
                        f"[S49] Intermediate S3_Base_to_RLVR_HCFA2 ready ({s3_base_time}s): "
                        f"pref={pref_mid['pref_acc_mean']*100:.2f}% ECHO cm={echo_mid['common_mode_norm']:.4f} "
                        f"dW={disp_mid['delta_frobenius_total']:.4f}",
                        flush=True,
                    )
                if s3_to_s2_snap is None:
                    routing, s3_to_s2_logs, s3_to_s2_time = run_simpo_steps(s3_base_snap, "S3_to_S2_PlainSimPO")
                    s3_to_s2_snap = snapshot_active_weights(learner)
                else:
                    routing = load_stage2_weights_and_fresh_muon(
                        learner, s3_to_s2_snap, muon_lr=plan.s2_lr, freeze_shared=True, partition_qkv=True, ns_steps=5
                    )
                return routing, s3_base_snap

            def eval_and_save(
                plan: ArmPlan49,
                routing: dict,
                s2_logs: list,
                s3_logs: list,
                t_s2: float,
                t_s3: float,
                t_start: float,
                mid_snap: dict[str, torch.Tensor] | None,
                q_restore_info: dict[str, Any] | None = None,
            ):
                disp = learner.displacement_and_freeze_report()
                arch_disp = deltanet_vs_fullattn_displacement(learner)
                assert disp["frozen_routed_digest"]["pass"], "Routed freeze violated!"
                assert disp["frozen_shared_digest"]["pass"], "Shared freeze violated!"
                second_stage_dw = stage_delta_frobenius(learner, mid_snap) if mid_snap is not None else 0.0

                pref_res, _ = eval_pref_split(model, pref_eval_enc, device, ref_scores=ref_eval_rows)
                h_arm = extract_hidden_probe(model, echo_ids, device, batch_size=8)
                echo_res = compute_echo_metrics(h_arm, h_base_echo, echo_mask, model.lm_head.weight)
                model.eval()
                code_res = eval_policy_36b(model, routers, tok, scorer, held_64_tok, seed=CODE_EVAL_SEED)

                arm_report = {
                    "plan": asdict(plan),
                    "hardware": "one cloud GPU",
                    "seed": SEED,
                    "code_eval_seed": CODE_EVAL_SEED,
                    "routing": routing,
                    "displacement_from_base": disp,
                    "arch_displacement_from_base": arch_disp,
                    "second_stage_delta_frobenius": second_stage_dw,
                    "q_restore_info": q_restore_info,
                    "s3_grad_geometry_summary": summarize_grad_geometry_s49(s3_logs),
                    "pref": pref_res,
                    "echo": echo_res,
                    "code": code_res,
                    "s3_optimizer_updates": sum(s.get("optimizer_updates", 0) for s in s3_logs),
                    "s2_train_seconds": t_s2,
                    "s3_train_seconds": t_s3,
                    "total_seconds": round(time.monotonic() - t_start, 2),
                    "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0,
                    "s2_step_logs": s2_logs,
                    "s3_step_logs": s3_logs,
                }
                arms_done[plan.name] = arm_report
                write_json(plan.name, arm_report)
                print(
                    f"[S49] DONE {plan.name}: pref={pref_res['pref_acc_mean']*100:.2f}% "
                    f"(d_ch={pref_res['delta_chosen_lp']:+.3f} d_rj={pref_res['delta_rejected_lp']:+.3f}) | "
                    f"code p@1={code_res['pass1']*100:.2f}% ({code_res['outcomes'].get('pass',0)}/256) p@4={code_res['pass4']*100:.2f}% | "
                    f"ECHO cm={echo_res['common_mode_norm']:.4f} z={echo_res['vocab_well_z']:.2f} | "
                    f"dW_base={disp['delta_frobenius_total']:.4f} dW_st2={second_stage_dw:.4f} wall={arm_report['total_seconds']}s",
                    flush=True,
                )

            status, stop_reason = "DONE", None
            try:
                for plan in ARMS_49:
                    if plan.name in arms_done:
                        print(f"[S49] Skipping completed arm {plan.name}", flush=True)
                        continue
                    if time.monotonic() >= deadline:
                        raise TimeoutError("SOFT_STOP_DEADLINE")
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                    t_start = time.monotonic()

                    if plan.order == "base":
                        routing = learner.configure(muon_lr=1e-4, use_muonh=False, freeze_shared=True, partition_qkv=True, muon_wd=0.0, ns_steps=5)
                        eval_and_save(plan, routing, [], [], 0.0, 0.0, t_start, None)
                    elif plan.order == "s2_then_s3":
                        snap = ensure_s2_plain()
                        active_cfa = cfa_stage2_plain if plan.s3_anchor_ref == "stage2" else (cfa_base if plan.s3_anchor_ref == "base" else None)
                        routing, s3_logs, t_s3 = run_rlvr_stage(plan, snap, active_cfa)
                        eval_and_save(plan, routing, s2_plain_logs, s3_logs, s2_plain_time, t_s3, t_start, snap)
                    elif plan.order == "s3_then_s2":
                        routing, s3_snap = ensure_s3_base_and_s2(plan)
                        eval_and_save(plan, routing, s3_to_s2_logs, s3_base_logs, s3_to_s2_time, s3_base_time, t_start, s3_snap)
                    elif plan.order == "s3_then_s2_qrestore":
                        routing, s3_snap = ensure_s3_base_and_s2(plan)
                        q_info = apply_q_restore_from_snap(learner, s3_snap)
                        eval_and_save(plan, routing, s3_to_s2_logs, s3_base_logs, s3_to_s2_time, s3_base_time, t_start, s3_snap, q_restore_info=q_info)
                    else:
                        raise ValueError(f"Unknown order: {plan.order}")
            except TimeoutError as exc:
                status, stop_reason = "STOPPED", str(exc)

        paired: dict[str, Any] = {"pref_vs_base": {}, "code_vs_base": {}, "forgetting_vs_base": {}, "pairwise": {}}
        if "Base_36B" in arms_done:
            b_pref = arms_done["Base_36B"]["pref"]["per_pair_wins_mean"]
            bw_code = [c / 4.0 for c in arms_done["Base_36B"]["code"]["success_counts"]]
            b_sc = arms_done["Base_36B"]["code"]["success_counts"]
            for name in ALL_ARM_NAMES[1:]:
                if name in arms_done:
                    paired["pref_vs_base"][name] = paired_bootstrap_ci(arms_done[name]["pref"]["per_pair_wins_mean"], b_pref, seed=49001)
                    ac = [c / 4.0 for c in arms_done[name]["code"]["success_counts"]]
                    paired["code_vs_base"][name] = paired_bootstrap_ci(ac, bw_code, seed=49002)
                    paired["forgetting_vs_base"][name] = strong_base_forgetting_breakdown(arms_done[name]["code"]["success_counts"], b_sc)
            for a, b in combinations([n for n in ALL_ARM_NAMES[1:] if n in arms_done], 2):
                paired["pairwise"][f"{a}__vs__{b}"] = {
                    "pref": paired_bootstrap_ci(arms_done[a]["pref"]["per_pair_wins_mean"], arms_done[b]["pref"]["per_pair_wins_mean"], seed=49003),
                    "code": paired_bootstrap_ci([c / 4.0 for c in arms_done[a]["code"]["success_counts"]], [c / 4.0 for c in arms_done[b]["code"]["success_counts"]], seed=49004),
                }
        write_json("paired", paired)

        wall = round(time.monotonic() - started, 2)
        run_meta = {
            "study": "study49_deltanet_normgate_stage_order",
            "hardware": "one cloud GPU",
            "seed": SEED,
            "code_eval_seed": CODE_EVAL_SEED,
            "status": status,
            "stop_reason": stop_reason,
            "arms_completed": [n for n in ALL_ARM_NAMES if n in arms_done],
            "intermediate_evals": intermediate_evals,
            "cfa_base_stats": cfa_base["stats"],
            "cfa_stage2_plain_stats": cfa_stage2_plain["stats"] if cfa_stage2_plain else None,
            "total_wall_seconds": wall,
            "projected_usd": round(wall / 3600.0 * hourly_usd, 4),
        }
        write_json("run", run_meta)
        return run_meta
