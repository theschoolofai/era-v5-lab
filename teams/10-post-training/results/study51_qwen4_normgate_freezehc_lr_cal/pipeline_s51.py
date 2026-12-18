"""Study 51: Qwen4-35B-A3B FreezeHC Causal Isolation, Calibrated Muon LR (3e-5),
and Scale-Invariant FP32 NormGated-HCFA (rho=0.5) vs FixedHCFA2 (AnchorStage2)."""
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
    STUDIES / "study50_qwen4_deltanet_ple_hc",
    STUDIES / "study50_qwen4_35b_deltanet_ple_hc_muon_posttrain",
    STUDIES.parent / "rl-loop",
    STUDIES.parent / "capstone",
    STUDIES / "study49_deltanet_normgate_stage_order",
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

MODEL_REPO = "Qwen/Qwen4-35B-A3B"
MODEL_REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
SEED = 5151
CODE_EVAL_SEED = 5151
EVAL_ROWS_PRIMARY = 96
EVAL_ROWS_MATCHED64 = 64
SATURATION_STOP_PASS1 = 0.88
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
CFA_SEED = 51000
ECHO_PROBE_PAIRS = 16
ECHO_SEQ_LEN = 128
MANIFEST = "SHA256SUMS.txt"


@dataclass(frozen=True)
class ArmPlan51:
    name: str
    mode: str  # base | s2_s3
    s2_lr: float = 0.0
    s3_lr: float = 0.0
    freeze_hc: bool = True
    s3_cfa_lambda: float = 0.0
    s3_max_cfa_grad_ratio: float | None = None


ARMS_51: tuple[ArmPlan51, ...] = (
    ArmPlan51("Base_Qwen4", "base", s2_lr=0.0, s3_lr=0.0, freeze_hc=True),
    ArmPlan51(
        "S2_FreezeHC_1e4_to_S3_PlainRLVR_1e4",
        "s2_s3",
        s2_lr=1e-4,
        s3_lr=1e-4,
        freeze_hc=True,
        s3_cfa_lambda=0.0,
        s3_max_cfa_grad_ratio=None,
    ),
    ArmPlan51(
        "S2_FreezeHC_3e5_to_S3_PlainRLVR_3e5",
        "s2_s3",
        s2_lr=3e-5,
        s3_lr=3e-5,
        freeze_hc=True,
        s3_cfa_lambda=0.0,
        s3_max_cfa_grad_ratio=None,
    ),
    ArmPlan51(
        "S2_FreezeHC_3e5_to_S3_FixedHCFA2_3e5",
        "s2_s3",
        s2_lr=3e-5,
        s3_lr=3e-5,
        freeze_hc=True,
        s3_cfa_lambda=2.0,
        s3_max_cfa_grad_ratio=None,
    ),
    ArmPlan51(
        "S2_FreezeHC_3e5_to_S3_NormGatedHCFA_rho0p5_3e5",
        "s2_s3",
        s2_lr=3e-5,
        s3_lr=3e-5,
        freeze_hc=True,
        s3_cfa_lambda=2.0,
        s3_max_cfa_grad_ratio=0.5,
    ),
)
ALL_ARM_NAMES = [a.name for a in ARMS_51]


def _measure_grad_geom_s51(
    rl_grads_cpu: dict[int, torch.Tensor],
    trainable_params: list[torch.nn.Parameter],
) -> dict[str, float]:
    """Exact FP32 RL vs Hidden-CFA gradient-geometry telemetry."""
    rl_sq = 0.0
    cfa_sq = 0.0
    tot_sq = 0.0
    dot_rl_cfa = 0.0
    dot_tot_rl = 0.0
    for idx, p in enumerate(trainable_params):
        if p.grad is None:
            continue
        g_tot = p.grad.detach().to("cpu", dtype=torch.float32)
        g_rl = rl_grads_cpu.get(idx)
        if g_rl is None:
            g_cfa = g_tot
            cfa_sq += float((g_cfa * g_cfa).sum().item())
            tot_sq += float((g_tot * g_tot).sum().item())
        else:
            g_cfa = g_tot - g_rl
            rl_sq += float((g_rl * g_rl).sum().item())
            cfa_sq += float((g_cfa * g_cfa).sum().item())
            tot_sq += float((g_tot * g_tot).sum().item())
            dot_rl_cfa += float((g_rl * g_cfa).sum().item())
            dot_tot_rl += float((g_tot * g_rl).sum().item())
    rl_n = math.sqrt(max(rl_sq, 0.0))
    cfa_n = math.sqrt(max(cfa_sq, 0.0))
    tot_n = math.sqrt(max(tot_sq, 0.0))
    return {
        "rl_grad_norm": round(rl_n, 6),
        "cfa_scaled_grad_norm": round(cfa_n, 6),
        "total_grad_norm": round(tot_n, 6),
        "cfa_to_rl_grad_ratio": round(cfa_n / rl_n, 6) if rl_n > 0.0 else 0.0,
        "cos_rl_cfa": round(dot_rl_cfa / (rl_n * cfa_n), 6) if (rl_n > 0.0 and cfa_n > 0.0) else 0.0,
        "cos_total_rl": round(dot_tot_rl / (tot_n * rl_n), 6) if (tot_n > 0.0 and rl_n > 0.0) else 0.0,
    }


def apply_norm_gated_cfa_s51(
    rl_grads_cpu: dict[int, torch.Tensor],
    trainable_params: list[torch.nn.Parameter],
    max_cfa_grad_ratio: float | None,
) -> dict[str, Any]:
    """Measure RL vs Hidden-CFA gradient geometry in FP32 and optionally rescale ONLY the CFA component
    so ||g_cfa||_2 <= max_cfa_grad_ratio * ||g_rl||_2 before Muon NS5 (0.0 GiB extra GPU VRAM)."""
    raw_geom = _measure_grad_geom_s51(rl_grads_cpu, trainable_params)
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
        eff_geom = _measure_grad_geom_s51(rl_grads_cpu, trainable_params)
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


def summarize_grad_geometry_s51(step_logs: list[dict[str, Any]]) -> dict[str, Any] | None:
    geoms = [ep["grad_geometry"] for st in step_logs for ep in st.get("epochs", []) if "grad_geometry" in ep]
    if not geoms:
        return None

    def _avg(k: str) -> float:
        return float(sum(float(g[k]) for g in geoms) / len(geoms))

    return {
        "n_updates": len(geoms),
        "n_norm_gated": sum(1 for g in geoms if g.get("norm_gated")),
        "mean_rl_grad_norm": _avg("rl_grad_norm"),
        "mean_cfa_scaled_grad_norm": _avg("cfa_scaled_grad_norm"),
        "mean_raw_cfa_to_rl_grad_ratio": _avg("raw_cfa_to_rl_grad_ratio"),
        "max_raw_cfa_to_rl_grad_ratio": max(float(g["raw_cfa_to_rl_grad_ratio"]) for g in geoms),
        "mean_eff_cfa_to_rl_grad_ratio": _avg("cfa_to_rl_grad_ratio"),
        "max_eff_cfa_to_rl_grad_ratio": max(float(g["cfa_to_rl_grad_ratio"]) for g in geoms),
        "mean_applied_cfa_scale": _avg("applied_cfa_scale"),
        "mean_cos_rl_cfa": _avg("cos_rl_cfa"),
        "mean_cos_total_rl": _avg("cos_total_rl"),
    }


def train_rlvr_step_s51(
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
    """GRPO+TIS + R3-idx step with optional zero-VRAM Hidden-CFA and FP32 NormGated-HCFA on Qwen4-35B-A3B."""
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

    device = model.lm_head.weight.device
    started = time.monotonic()
    prompts = [prompt for _, prompt in data]
    comp, masks, trunc, batches = sample_routes(model, routers, tokenizer, prompts, seed + step, horizon)
    scores = reward_batch(scorer, tokenizer, data, comp)
    groups = []
    for index, (prompt, roll) in enumerate(zip(prompts, batches, strict=True)):
        rewards = torch.tensor([s[0] for s in scores[index * S3_K : (index + 1) * S3_K]], dtype=torch.float32)
        adv = advantages(rewards, "dr_grpo")
        if adv is not None:
            groups.append((roll, len(prompt), adv.to(device)))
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
                aggregate = torch.zeros(4, dtype=torch.float64, device=device)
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
                        cfa_cache["anchor_ids"][a_idx].to(device),
                        cfa_cache["h_star"][a_idx].to(device),
                        cfa_cache["w_tilde"][a_idx].to(device),
                    )
                    (cfa_lambda * lcfa).backward()
                    cfa_val = float(lcfa.detach().item())
                    grad_geom = apply_norm_gated_cfa_s51(rl_grads_cpu, trainable_params, max_cfa_grad_ratio)
                    del rl_grads_cpu

                loss, clipped, bad, flips, tokens, tis_count = torch.cat((aggregate, torch.stack((denom, tis_clipped)))).tolist()
                if flips:
                    raise StudyStop("route_replay_mismatch")
                if tokens <= 0 or bad or not math.isfinite(loss):
                    raise StudyStop("nonfinite_loss_or_log_probability")
                grad_norm, skipped = learner.update()
                tis_clip = tis_count / tokens
                ep_rec: dict[str, Any] = {
                    "epoch": epoch,
                    "loss": loss,
                    "cfa_loss": round(cfa_val, 5),
                    "clip_frac": clipped / tokens,
                    "grad_norm": grad_norm,
                    "zero_grad_skipped": skipped,
                    "tokens": int(tokens),
                    "teacher_route_flip_rate": flips / tokens,
                }
                if grad_geom is not None:
                    ep_rec["grad_geometry"] = grad_geom
                epochs.append(ep_rec)
        finally:
            if hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()

    n = len(scores)
    return {
        "step": step,
        "rollouts": n,
        "rollout_temperature": TEMPERATURE,
        **scan_stats,
        "optimizer_updates": len(epochs),
        "epochs": epochs,
        "rollout_pass_rate": sum(s[0] for s in scores) / n if n else 0.0,
        "rollout_extraction_rate": sum(s[2] for s in scores) / n if n else 0.0,
        "rollout_mean_tokens": rollout_tokens / n if n else 0.0,
        "rollout_truncation_rate": rollout_trunc / n if n else 0.0,
        "rollout_outcomes": dict(Counter(s[1] for s in scores)),
        "tis_clip_frac": tis_clip,
        "teacher_route_flip_rate": 0.0 if epochs else None,
        "rollout_score_seconds": round(rollout_seconds, 2),
        "seconds": round(time.monotonic() - started, 2),
    }


def run_study51(
    mount: Path,
    model_dir: Path,
    *,
    max_seconds: int = 4800,
    hourly_usd: float = 4.54,
    cap_usd: float = 8.00,
    commit_fn=None,
) -> dict[str, Any]:
    from muon_learner_s50 import MuonLearnerQwen4
    from pipeline_s50 import _slice_code_eval, encode_pref_pair_qwen4, make_policy_qwen4, tokenize_qwen4
    from pref_s38 import (
        MAX_SEQ_LEN,
        branch_logp,
        build_hidden_cfa_cache_36b,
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
    from train_s28 import DetailedVerifier, eval_policy_36b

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

    with tempfile.TemporaryDirectory(prefix="s51-work-") as td:
        inputs = Path(td) / "inputs"
        shutil.copytree(source, inputs)
        train_rl, held_rl = verify_rl(inputs)
        held_96 = held_rl[:EVAL_ROWS_PRIMARY]
        pref_train_raw, pref_eval_raw = verify_pref_inputs(inputs)

        print(f"[S51] Loading {MODEL_REPO}@{MODEL_REV[:10]} (FreezeHC causal isolation + LR 3e-5 + NormGated-HCFA, seed {SEED})...", flush=True)
        model, tok, routers = make_policy_qwen4(model_dir, dry=False)
        model.config.use_cache = False
        device = model.lm_head.weight.device
        learner = MuonLearnerQwen4(model)
        print(f"[S51] Loaded cleanly! Routing summary: {learner.routing_summary()}", flush=True)

        pref_train_enc = [encode_pref_pair_qwen4(tok, r, MAX_SEQ_LEN) for r in pref_train_raw[:S2_TRAIN_PAIRS]]
        pref_eval_enc = [encode_pref_pair_qwen4(tok, r, MAX_SEQ_LEN) for r in pref_eval_raw]
        rng_rl = random.Random(SEED)
        train_shuffled = list(train_rl)
        rng_rl.shuffle(train_shuffled)
        rl_batches = [tokenize_qwen4(tok, train_shuffled[s * S3_PPS : (s + 1) * S3_PPS]) for s in range(S3_STEPS)]
        held_96_tok = tokenize_qwen4(tok, held_96)

        pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
        echo_ids, echo_mask = build_echo_probe_tensors(pref_eval_enc, n_pairs=ECHO_PROBE_PAIRS, seq_len=ECHO_SEQ_LEN, pad_id=pad_id)

        print("[S51] Caching Base pref ref log-probs and ECHO hidden states...", flush=True)
        t_ref = time.monotonic()
        ref_eval_summary, ref_eval_rows = eval_pref_split(model, pref_eval_enc, device, ref_scores=None)
        h_base_echo = extract_hidden_probe(model, echo_ids, device, batch_size=8)
        print(
            f"[S51] Base caches built in {time.monotonic()-t_ref:.1f}s | base pref={ref_eval_summary['pref_acc_mean']*100:.2f}%",
            flush=True,
        )

        arms_done: dict[str, dict] = {}
        for name in ALL_ARM_NAMES:
            p = out / f"{name}.json"
            if p.is_file():
                arms_done[name] = json.loads(p.read_text())

        s2_cache: dict[str, dict[str, Any]] = {}
        intermediate_evals: dict[str, dict[str, Any]] = {}

        def run_simpo_stage(muon_lr: float, tag: str) -> tuple[dict[str, Any], list[dict[str, Any]], float]:
            t0 = time.monotonic()
            routing = learner.configure(
                muon_lr=muon_lr, freeze_shared=True, freeze_hc=True, partition_qkv=True, muon_wd=0.0, ns_steps=5
            )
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
                    loss_i, margin_i = simpo_pair_loss(c_mean, r_mean)
                    (loss_i / float(S2_BATCH_PAIRS)).backward()
                    loss_sum += float(loss_i.detach().item())
                    margin_sum += float(margin_i)
                gn, skipped = learner.update()
                step_logs.append({
                    "step": step,
                    "loss": round(loss_sum / S2_BATCH_PAIRS, 5),
                    "margin": round(margin_sum / S2_BATCH_PAIRS, 5),
                    "grad_norm": round(gn, 5),
                    "zero_grad_skipped": skipped,
                })
                if step in (1, 6, 12, S2_STEPS):
                    print(
                        f"  [{tag}] step {step}/{S2_STEPS} loss={step_logs[-1]['loss']:.4f} "
                        f"margin={step_logs[-1]['margin']:.4f} gn={gn:.4f} skip={skipped}",
                        flush=True,
                    )
            model.eval()
            return routing, step_logs, time.monotonic() - t0

        def ensure_s2(s2_lr: float) -> dict[str, Any]:
            key = f"s2_freezehc_{s2_lr:.0e}"
            if key in s2_cache:
                return s2_cache[key]
            print(f"[S51] Running {key} ({S2_STEPS} Muon steps, lr={s2_lr}, FreezeShared + FreezeHC)...", flush=True)
            _routing, logs, dt = run_simpo_stage(muon_lr=s2_lr, tag=key)
            snap = learner.snapshot_active_weights()
            fc = learner.freeze_checks()
            assert fc["routed_unchanged"] and fc["shared_unchanged"] and fc["ple_embed_unchanged"] and fc["hc_unchanged"]
            pref_s, _ = eval_pref_split(model, pref_eval_enc, device, ref_scores=ref_eval_rows)
            h_cur = extract_hidden_probe(model, echo_ids, device, batch_size=8)
            echo_m = compute_echo_metrics(h_cur, h_base_echo, echo_mask, model.lm_head.weight)
            disp = learner.displacement_by_family()
            cfa_cache = build_hidden_cfa_cache_36b(
                model,
                text_vocab_size(model),
                n_rows=CFA_POOL_N,
                seq_len=CFA_SEQ_LEN,
                seed=CFA_SEED + (100 if s2_lr >= 5e-5 else 200),
                device=device,
                batch_size=4,
            )
            intermediate_evals[key] = {
                "s2_lr": s2_lr,
                "pref_eval": pref_s,
                "echo": echo_m,
                "displacement": disp,
                "freeze_checks": fc,
                "seconds": round(dt, 2),
                "loss_step1": logs[0]["loss"],
                "loss_step6": logs[5]["loss"],
                "loss_step24": logs[-1]["loss"],
                "loss_monotone_drop": logs[-1]["loss"] < logs[0]["loss"],
                "step_logs": logs,
            }
            print(
                f"  [{key} DONE] pref={pref_s['pref_acc_mean']*100:.2f}% "
                f"loss={logs[0]['loss']:.3f}->{logs[5]['loss']:.3f}->{logs[-1]['loss']:.3f} "
                f"ECHO_cm={echo_m['common_mode_norm']:.4f} z={echo_m['vocab_well_z']:.2f} "
                f"dW={disp['total_delta_frob']:.4f} LA/SA={disp['linear_to_self_attn_sq_ratio']} ({dt:.1f}s)",
                flush=True,
            )
            entry = {"snap": snap, "logs": logs, "dt": dt, "cfa_cache": cfa_cache}
            s2_cache[key] = entry
            return entry

        def evaluate_and_record(
            plan: ArmPlan51,
            scorer,
            *,
            stage_meta: dict[str, Any],
            routing: dict[str, Any],
            t_arm: float,
            s3_logs: list[dict[str, Any]],
            s2_logs: list[dict[str, Any]],
        ) -> dict[str, Any]:
            model.eval()
            fc = learner.freeze_checks()
            assert fc["routed_unchanged"], "Routed experts changed!"
            assert fc["shared_unchanged"], "Shared expert changed under FreezeShared!"
            assert fc["ple_embed_unchanged"], "CPU PLE embedding changed!"
            assert fc["hc_unchanged"], "Hyper-connections changed under FreezeHC!"

            pref_eval, pref_rows = eval_pref_split(model, pref_eval_enc, device, ref_scores=ref_eval_rows)
            h_cur = extract_hidden_probe(model, echo_ids, device, batch_size=8)
            echo_m = compute_echo_metrics(h_cur, h_base_echo, echo_mask, model.lm_head.weight)
            code_eval = eval_policy_36b(
                model, routers, tok, scorer, held_96_tok,
                max_new=S3_MAX_NEW, rows=EVAL_ROWS_PRIMARY, seed=CODE_EVAL_SEED,
            )
            code_eval["matched64"] = _slice_code_eval(code_eval, EVAL_ROWS_MATCHED64)
            disp = learner.displacement_by_family()
            base_counts = arms_done["Base_Qwen4"]["code_eval"]["success_counts"] if "Base_Qwen4" in arms_done else code_eval["success_counts"]
            fgt = strong_base_forgetting_breakdown(code_eval["success_counts"], base_counts)
            peak_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0

            rec = {
                "arm": plan.name,
                "plan": asdict(plan),
                "hardware": "one cloud GPU",
                "model_repo": MODEL_REPO,
                "model_rev": MODEL_REV,
                "seed": SEED,
                "code_eval_seed": CODE_EVAL_SEED,
                "routing": routing,
                "freeze_checks": fc,
                "stage_meta": stage_meta,
                "s2_logs": s2_logs,
                "s3_logs": s3_logs,
                "s3_grad_geometry_summary": summarize_grad_geometry_s51(s3_logs),
                "pref_eval": pref_eval,
                "pref_rows": pref_rows,
                "echo": echo_m,
                "code_eval": code_eval,
                "forgetting_vs_base": fgt,
                "displacement": disp,
                "peak_vram_gib": peak_gib,
                "seconds": round(time.monotonic() - t_arm, 2),
            }
            write_json(plan.name, rec)
            arms_done[plan.name] = rec
            m64 = code_eval["matched64"]
            print(
                f"[S51 ARM DONE] {plan.name}: pref={pref_eval['pref_acc_mean']*100:.2f}% "
                f"code96={code_eval['pass1']*100:.2f}% (p4={code_eval['pass4']*100:.2f}%) "
                f"code64={m64['pass1']*100:.2f}% "
                f"hard_fgt={fgt['hard_forgot_ge2']} ECHO_cm={echo_m['common_mode_norm']:.4f} "
                f"vram={peak_gib}GiB ({rec['seconds']:.1f}s)",
                flush=True,
            )
            return rec

        saturation_stopped = False
        with closing(DetailedVerifier(inputs, (source, inputs))) as scorer:
            for plan in ARMS_51:
                if plan.name in arms_done:
                    print(f"[S51] Resuming: {plan.name} already complete.", flush=True)
                    if plan.name == "Base_Qwen4" and arms_done["Base_Qwen4"]["code_eval"]["pass1"] >= SATURATION_STOP_PASS1:
                        saturation_stopped = True
                        break
                    continue

                elapsed_total = time.monotonic() - started
                est_usd = elapsed_total * hourly_usd / 3600.0
                if time.monotonic() > deadline or est_usd >= cap_usd * 0.94:
                    print(f"[S51] Stopping cleanly before {plan.name}: elapsed={elapsed_total:.1f}s est=${est_usd:.2f}", flush=True)
                    break

                t_arm = time.monotonic()
                if plan.mode == "base":
                    routing = learner.configure(muon_lr=0.0, freeze_shared=True, freeze_hc=True, partition_qkv=True, ns_steps=5)
                    base_rec = evaluate_and_record(
                        plan, scorer, stage_meta={"stage": "base"}, routing=routing,
                        t_arm=t_arm, s3_logs=[], s2_logs=[],
                    )
                    if base_rec["code_eval"]["pass1"] >= SATURATION_STOP_PASS1:
                        saturation_stopped = True
                        break
                else:
                    s2 = ensure_s2(plan.s2_lr)
                    cfa_cache = s2["cfa_cache"] if plan.s3_cfa_lambda > 0.0 else None
                    routing = learner.load_snapshot_and_fresh_muon(
                        s2["snap"],
                        muon_lr=plan.s3_lr,
                        freeze_shared=True,
                        freeze_hc=True,
                        partition_qkv=True,
                        muon_wd=0.0,
                        ns_steps=5,
                    )
                    t_s3 = time.monotonic()
                    s3_logs = []
                    for st in range(S3_STEPS):
                        rec_st = train_rlvr_step_s51(
                            model,
                            routers,
                            tok,
                            scorer,
                            learner,
                            rl_batches[st],
                            st,
                            cfa_cache=cfa_cache,
                            cfa_lambda=plan.s3_cfa_lambda,
                            max_cfa_grad_ratio=plan.s3_max_cfa_grad_ratio,
                            horizon=S3_MAX_NEW,
                            seed=SEED,
                        )
                        s3_logs.append(rec_st)
                        gsum = summarize_grad_geometry_s51([rec_st])
                        gstr = (
                            f" raw_r={gsum['mean_raw_cfa_to_rl_grad_ratio']:.2f} "
                            f"eff_r={gsum['mean_eff_cfa_to_rl_grad_ratio']:.2f} "
                            f"cos_tot={gsum['mean_cos_total_rl']:.3f}"
                            if gsum
                            else ""
                        )
                        print(
                            f"  [{plan.name}] S3 step {st+1}/{S3_STEPS} upd={rec_st['optimizer_updates']} "
                            f"mixed={rec_st.get('mixed_groups', '?')} pass={rec_st['rollout_pass_rate']*100:.1f}%"
                            f"{gstr} ({rec_st['seconds']:.1f}s)",
                            flush=True,
                        )
                    evaluate_and_record(
                        plan,
                        scorer,
                        stage_meta={"s2_seconds": round(s2["dt"], 2), "s3_seconds": round(time.monotonic() - t_s3, 2)},
                        routing=routing,
                        t_arm=t_arm,
                        s3_logs=s3_logs,
                        s2_logs=s2["logs"],
                    )

        paired: dict[str, Any] = {
            "seed": SEED,
            "code_primary_problems": EVAL_ROWS_PRIMARY,
            "code_matched64_problems": EVAL_ROWS_MATCHED64,
            "pref_pairs": len(pref_eval_enc),
            "code_contrasts_96": {},
            "code_contrasts_64": {},
            "pref_contrasts": {},
        }
        done_names = [n for n in ALL_ARM_NAMES if n in arms_done]
        for a, b in combinations(done_names, 2):
            key = f"{b}__minus__{a}"
            ca = [c / float(S3_K) for c in arms_done[a]["code_eval"]["success_counts"]]
            cb = [c / float(S3_K) for c in arms_done[b]["code_eval"]["success_counts"]]
            paired["code_contrasts_96"][key] = paired_bootstrap_ci(cb, ca, n_boot=10_000, seed=SEED + 1)
            paired["code_contrasts_64"][key] = paired_bootstrap_ci(cb[:EVAL_ROWS_MATCHED64], ca[:EVAL_ROWS_MATCHED64], n_boot=10_000, seed=SEED + 2)
            pa = [float(r["win_mean"]) for r in arms_done[a]["pref_rows"]]
            pb = [float(r["win_mean"]) for r in arms_done[b]["pref_rows"]]
            paired["pref_contrasts"][key] = paired_bootstrap_ci(pb, pa, n_boot=10_000, seed=SEED + 3)
        write_json("paired", paired)

        run_rec = {
            "study": "study51_qwen4_normgate_freezehc_lr_cal",
            "hardware": "one cloud GPU",
            "model_repo": MODEL_REPO,
            "model_rev": MODEL_REV,
            "seed": SEED,
            "code_eval_seed": CODE_EVAL_SEED,
            "saturation_stopped": saturation_stopped,
            "arms_completed": done_names,
            "intermediate_evals": intermediate_evals,
            "wall_seconds": round(time.monotonic() - started, 2),
        }
        write_json("run", run_rec)
        return run_rec
