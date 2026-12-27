"""Study 43: 2-Seed Confirmation (seed=8888) of Zero-Softmax Hidden-CFA RLVR
on 3:1 Gated DeltaNet + 256E MoE (Qwen3.6-35B-A3B) vs Beyond-Chance LowLR (5e-5) Control
and lambda=1.0/2.0 Gradient-Geometry Audit."""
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

SEED = 8888
CODE_EVAL_SEED = 8888
STEPS = 4
PPS = 8
K = 4
MAX_NEW = 768
CFA_POOL_N = 64
CFA_SEQ_LEN = 128
CFA_BATCH = 4
CFA_SEED = 43000
MANIFEST = "SHA256SUMS.txt"


@dataclass(frozen=True)
class ArmPlan43:
    name: str
    mode: str  # base | rlvr | rlvr_cfa
    muon_lr: float = 1e-4
    cfa_lambda: float = 0.0
    freeze_shared: bool = True
    partition_qkv: bool = True
    steps: int = STEPS


ARMS_43: tuple[ArmPlan43, ...] = (
    ArmPlan43("Base_36B_s8888", "base", muon_lr=0.0, cfa_lambda=0.0, steps=0),
    ArmPlan43("Muon_RLVR_1e4_s8888", "rlvr", muon_lr=1e-4, cfa_lambda=0.0),
    ArmPlan43("Muon_RLVR_LowLR_5e5_s8888", "rlvr", muon_lr=5e-5, cfa_lambda=0.0),
    ArmPlan43("Muon_RLVR_HiddenCFA_lam2_s8888", "rlvr_cfa", muon_lr=1e-4, cfa_lambda=2.0),
    ArmPlan43("Muon_RLVR_HiddenCFA_lam1_s8888", "rlvr_cfa", muon_lr=1e-4, cfa_lambda=1.0),
)
ALL_ARM_NAMES = tuple(p.name for p in ARMS_43)


def measure_cfa_grad_geometry(
    rl_grads_cpu: dict[int, torch.Tensor],
    trainable_params: list[torch.nn.Parameter],
) -> dict[str, float]:
    """Compute exact ||g_rl||, ||g_cfa_scaled||, cos(g_rl, g_cfa_scaled), and ratio with 0 extra VRAM."""
    rl_sq = 0.0
    cfa_sq = 0.0
    tot_sq = 0.0
    dot = 0.0
    n_tensors = 0
    for idx, p in enumerate(trainable_params):
        if p.grad is None:
            continue
        g_tot = p.grad.detach().to("cpu", dtype=torch.float32)
        g_rl = rl_grads_cpu.get(idx)
        if g_rl is None:
            g_rl_f = torch.zeros_like(g_tot)
        else:
            g_rl_f = g_rl.to(dtype=torch.float32)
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


def train_rlvr_step_s43(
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
    horizon: int = MAX_NEW,
    seed: int = SEED,
) -> dict[str, Any]:
    """Exact GRPO+TIS + R3-idx step with optional zero-softmax Hidden-CFA and zero-VRAM gradient-geometry logging."""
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
        rewards = torch.tensor([s[0] for s in scores[index * K : (index + 1) * K]], dtype=torch.float32)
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
                    grad_geom = measure_cfa_grad_geometry(rl_grads_cpu, trainable_params)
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


def summarize_grad_geometry(step_logs: list[dict[str, Any]]) -> dict[str, Any] | None:
    geoms = [ep["grad_geometry"] for st in step_logs for ep in st.get("epochs", []) if "grad_geometry" in ep]
    if not geoms:
        return None
    def _avg(k: str) -> float:
        return float(sum(g[k] for g in geoms) / len(geoms))
    return {
        "n_updates": len(geoms),
        "mean_rl_grad_norm": _avg("rl_grad_norm"),
        "mean_cfa_scaled_grad_norm": _avg("cfa_scaled_grad_norm"),
        "mean_cfa_to_rl_grad_ratio": _avg("cfa_to_rl_grad_ratio"),
        "mean_cos_rl_cfa": _avg("cos_rl_cfa"),
        "mean_cos_total_rl": _avg("cos_total_rl"),
    }


def run_study43(
    mount: Path,
    model_dir: Path,
    *,
    max_seconds: int = 3600,
    hourly_usd: float = 4.54,
    cap_usd: float = 6.50,
    commit_fn=None,
) -> dict[str, Any]:
    from muon_learner_s28 import MuonLearner36B
    from pref_s38 import (
        build_hidden_cfa_cache_36b,
        deltanet_vs_fullattn_displacement,
        paired_bootstrap_ci,
        sha256_file,
        strong_base_forgetting_breakdown,
        text_vocab_size,
    )
    from pref_s40 import compute_echo_metrics, extract_hidden_probe
    from rlvr_s42 import build_code_echo_probe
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

    with tempfile.TemporaryDirectory(prefix="s43-work-") as td:
        inputs = Path(td) / "inputs"
        shutil.copytree(source, inputs)
        train_rl, held_rl = verify_rl(inputs)
        held_64 = held_rl[:64]

        print("[S43] Loading Qwen/Qwen3.6-35B-A3B (3:1 Gated DeltaNet + 256E MoE, SEED=8888)...", flush=True)
        model, tok, routers = make_policy_36b(model_dir, dry=False)
        model.config.use_cache = False
        device = next(model.parameters()).device
        learner = MuonLearner36B(model)

        rng_pool = random.Random(SEED)
        train_shuffled = list(train_rl)
        rng_pool.shuffle(train_shuffled)
        train_batches = [tokenize(tok, train_shuffled[s * PPS : (s + 1) * PPS]) for s in range(STEPS)]
        held_64_tok = tokenize(tok, held_64)

        pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
        echo_ids, echo_mask = build_code_echo_probe(held_64_tok, n_rows=32, seq_len=128, pad_id=pad_id)

        print("[S43] Caching Base ECHO hidden states & Rand Hidden-CFA anchors...", flush=True)
        t_ref = time.monotonic()
        h_base_echo = extract_hidden_probe(model, echo_ids, device, batch_size=8)
        cfa_cache = build_hidden_cfa_cache_36b(
            model, text_vocab_size(model), n_rows=CFA_POOL_N, seq_len=CFA_SEQ_LEN,
            seed=CFA_SEED, device=device, batch_size=4,
        )
        print(f"[S43] Offline caches built in {time.monotonic()-t_ref:.1f}s | cfa={cfa_cache['stats']}", flush=True)

        arms_done: dict[str, dict] = {}
        for name in ALL_ARM_NAMES:
            p = out / f"{name}.json"
            if p.is_file():
                arms_done[name] = json.loads(p.read_text())

        with closing(DetailedVerifier(inputs, (source, inputs))) as scorer:
            def train_rlvr(plan: ArmPlan43):
                t0 = time.monotonic()
                routing = learner.configure(
                    muon_lr=plan.muon_lr,
                    use_muonh=False,
                    freeze_shared=plan.freeze_shared,
                    partition_qkv=plan.partition_qkv,
                    muon_wd=0.0,
                    ns_steps=5,
                )
                step_logs = []
                for step in range(plan.steps):
                    st = train_rlvr_step_s43(
                        model, routers, tok, scorer, learner, train_batches[step], step,
                        cfa_cache=cfa_cache if plan.cfa_lambda > 0.0 else None,
                        cfa_lambda=plan.cfa_lambda,
                        horizon=MAX_NEW,
                        seed=SEED,
                    )
                    step_logs.append(st)
                    gstr = ""
                    if st["epochs"] and "grad_geometry" in st["epochs"][-1]:
                        gg = st["epochs"][-1]["grad_geometry"]
                        gstr = f" ratio={gg['cfa_to_rl_grad_ratio']:.3f} cos_rc={gg['cos_rl_cfa']:.3f} cos_tr={gg['cos_total_rl']:.3f}"
                    print(
                        f"[S43] {plan.name} step {step+1}/{plan.steps}: mixed={st['mixed_groups']} "
                        f"upd={st['optimizer_updates']} pass={st['rollout_pass_rate']:.3f} sec={st['seconds']}{gstr}",
                        flush=True,
                    )
                torch.cuda.empty_cache()
                return routing, step_logs, time.monotonic() - t0

            def eval_and_save(plan: ArmPlan43, routing: dict, step_logs: list, t_train: float, t_start: float):
                disp = learner.displacement_and_freeze_report()
                arch_disp = deltanet_vs_fullattn_displacement(learner)
                assert disp["frozen_routed_digest"]["pass"], "Routed freeze violated!"
                assert disp["frozen_shared_digest"]["pass"], "Shared freeze violated!"

                h_arm = extract_hidden_probe(model, echo_ids, device, batch_size=8)
                echo_res = compute_echo_metrics(h_arm, h_base_echo, echo_mask, model.lm_head.weight)
                model.eval()
                code_res = eval_policy_36b(model, routers, tok, scorer, held_64_tok, seed=CODE_EVAL_SEED)

                arm_report = {
                    "plan": asdict(plan),
                    "seed": SEED,
                    "code_eval_seed": CODE_EVAL_SEED,
                    "routing": routing,
                    "displacement": disp,
                    "arch_displacement": arch_disp,
                    "grad_geometry_summary": summarize_grad_geometry(step_logs),
                    "echo": echo_res,
                    "code": code_res,
                    "optimizer_updates": sum(s.get("optimizer_updates", 0) for s in step_logs),
                    "train_seconds": round(t_train, 2),
                    "total_seconds": round(time.monotonic() - t_start, 2),
                    "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0,
                    "step_logs": step_logs,
                }
                arms_done[plan.name] = arm_report
                write_json(plan.name, arm_report)
                print(
                    f"[S43] DONE {plan.name}: upd={arm_report['optimizer_updates']} | "
                    f"ECHO cm={echo_res['common_mode_norm']:.4f} rms={echo_res['total_rms_drift']:.4f} z={echo_res['vocab_well_z']:.2f} | "
                    f"code p@1={code_res['pass1']*100:.2f}% ({code_res['outcomes'].get('pass',0)}/256) p@4={code_res['pass4']*100:.2f}% | "
                    f"dW={disp['delta_frobenius_total']:.4f} wall={arm_report['total_seconds']}s",
                    flush=True,
                )

            status, stop_reason = "DONE", None
            try:
                for plan in ARMS_43:
                    if plan.name in arms_done:
                        print(f"[S43] Skipping completed arm {plan.name}", flush=True)
                        continue
                    if time.monotonic() >= deadline:
                        raise TimeoutError("SOFT_STOP_DEADLINE")
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                    t_start = time.monotonic()

                    if plan.mode == "base":
                        routing = learner.configure(muon_lr=1e-4, use_muonh=False, freeze_shared=True, partition_qkv=True, muon_wd=0.0, ns_steps=5)
                        eval_and_save(plan, routing, [], 0.0, t_start)
                    elif plan.mode in ("rlvr", "rlvr_cfa"):
                        routing, step_logs, t_train = train_rlvr(plan)
                        eval_and_save(plan, routing, step_logs, t_train, t_start)
                    else:
                        raise ValueError(f"Unknown mode {plan.mode}")
            except TimeoutError as exc:
                status, stop_reason = "STOPPED", str(exc)

        paired: dict[str, Any] = {"code_vs_base": {}, "forgetting_vs_base": {}, "pairwise": {}}
        if "Base_36B_s8888" in arms_done:
            bw_code = [c / 4.0 for c in arms_done["Base_36B_s8888"]["code"]["success_counts"]]
            b_sc = arms_done["Base_36B_s8888"]["code"]["success_counts"]
            for name in ALL_ARM_NAMES[1:]:
                if name in arms_done:
                    ac = [c / 4.0 for c in arms_done[name]["code"]["success_counts"]]
                    paired["code_vs_base"][name] = paired_bootstrap_ci(ac, bw_code, seed=43001)
                    paired["forgetting_vs_base"][name] = strong_base_forgetting_breakdown(arms_done[name]["code"]["success_counts"], b_sc)
            for a, b in combinations([n for n in ALL_ARM_NAMES[1:] if n in arms_done], 2):
                paired["pairwise"][f"{a}__vs__{b}"] = {
                    "code": paired_bootstrap_ci([c / 4.0 for c in arms_done[a]["code"]["success_counts"]], [c / 4.0 for c in arms_done[b]["code"]["success_counts"]], seed=43003),
                }
        write_json("paired", paired)

        wall = round(time.monotonic() - started, 2)
        run_meta = {
            "study": "study43_deltanet_rlvr_seed2_lowlr_cfa",
            "seed": SEED,
            "code_eval_seed": CODE_EVAL_SEED,
            "status": status,
            "stop_reason": stop_reason,
            "arms_completed": [n for n in ALL_ARM_NAMES if n in arms_done],
            "cfa_cache_stats": cfa_cache["stats"],
            "total_wall_seconds": wall,
            "projected_usd": round(wall / 3600.0 * hourly_usd, 4),
        }
        write_json("run", run_meta)
        return run_meta
