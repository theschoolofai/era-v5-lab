"""Study 42: Strong-Base 3:1 Gated DeltaNet RLVR Forgetting -- ECHO Circuit Audit,
NIAH-KV@4.45K, Zero-Training Q-Restore, and Zero-Softmax Hidden-CFA (lambda=2.0)."""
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

SEED = 7777
CODE_EVAL_SEED = 1234
STEPS = 4
PPS = 8
K = 4
MAX_NEW = 768
CFA_POOL_N = 64
CFA_SEQ_LEN = 128
CFA_BATCH = 4
CFA_SEED = 42000
MANIFEST = "SHA256SUMS.txt"


@dataclass(frozen=True)
class ArmPlan42:
    name: str
    mode: str  # base | rlvr | q_restore | rlvr_cfa
    muon_lr: float = 1e-4
    cfa_lambda: float = 0.0
    freeze_shared: bool = True
    partition_qkv: bool = True
    steps: int = STEPS


ARMS_42: tuple[ArmPlan42, ...] = (
    ArmPlan42("Base_36B", "base", muon_lr=0.0, cfa_lambda=0.0, steps=0),
    ArmPlan42("Muon_RLVR_Unfilt_FS_36B", "rlvr", muon_lr=1e-4, cfa_lambda=0.0),
    ArmPlan42("Muon_RLVR_Unfilt_FS_QRestore_36B", "q_restore", muon_lr=1e-4, cfa_lambda=0.0, steps=0),
    ArmPlan42("Muon_RLVR_Unfilt_FS_HiddenCFA_lam2_36B", "rlvr_cfa", muon_lr=1e-4, cfa_lambda=2.0),
)
ALL_ARM_NAMES = tuple(p.name for p in ARMS_42)


def build_code_echo_probe(held_tok: list[tuple[str, list[int]]], *, n_rows: int = 32, seq_len: int = 128, pad_id: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed [n_rows, seq_len] token and mask tensors built from held-out rl-code-v1 prompts."""
    seqs, masks = [], []
    for _, ids in held_tok[:n_rows]:
        sl = list(ids)[:seq_len]
        m = [1] * len(sl) + [0] * (seq_len - len(sl))
        sl = sl + [pad_id] * (seq_len - len(sl))
        seqs.append(sl)
        masks.append(m)
    return torch.tensor(seqs, dtype=torch.long), torch.tensor(masks, dtype=torch.bool)


def train_rlvr_step_s42(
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
) -> dict[str, Any]:
    """Exact Study 28 GRPO+TIS + R3-idx route-replay step with optional zero-softmax Hidden-CFA before learner.update()."""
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
    comp, masks, trunc, batches = sample_routes(model, routers, tokenizer, prompts, SEED + step, horizon)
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
                if cfa_cache is not None and cfa_lambda > 0.0:
                    g_anc = torch.Generator().manual_seed(SEED * 100 + step * 10 + epoch)
                    a_idx = torch.randint(0, int(cfa_cache["anchor_ids"].shape[0]), (CFA_BATCH,), generator=g_anc)
                    lcfa = hidden_cfa_loss_36b(
                        model,
                        cfa_cache["anchor_ids"][a_idx].to(model.device),
                        cfa_cache["h_star"][a_idx].to(model.device),
                        cfa_cache["w_tilde"][a_idx].to(model.device),
                    )
                    (cfa_lambda * lcfa).backward()
                    cfa_val = float(lcfa.detach().item())

                loss, clipped, bad, flips, tokens, tis_count = torch.cat((aggregate, torch.stack((denom, tis_clipped)))).tolist()
                if flips:
                    raise StudyStop("route_replay_mismatch")
                if tokens <= 0 or bad or not math.isfinite(loss):
                    raise StudyStop("nonfinite_loss_or_log_probability")
                grad_norm, skipped = learner.update()
                tis_clip = tis_count / tokens
                epochs.append({
                    "epoch": epoch, "loss": loss, "cfa_loss": round(cfa_val, 5), "clip_frac": clipped / tokens,
                    "grad_norm": grad_norm, "zero_grad_skipped": skipped,
                    "tokens": int(tokens), "teacher_route_flip_rate": flips / tokens,
                })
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


def run_study42(
    mount: Path,
    model_dir: Path,
    *,
    max_seconds: int = 2900,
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
    from pref_s40 import (
        NIAH_DEPTHS,
        NIAH_FILLER_LINES,
        NIAH_N_TASKS,
        NIAH_SEED,
        apply_q_restore,
        build_niah_tasks,
        compute_echo_metrics,
        eval_niah_36b,
        extract_hidden_probe,
    )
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

    with tempfile.TemporaryDirectory(prefix="s42-work-") as td:
        inputs = Path(td) / "inputs"
        shutil.copytree(source, inputs)
        train_rl, held_rl = verify_rl(inputs)
        held_64 = held_rl[:64]

        print("[S42] Loading Qwen/Qwen3.6-35B-A3B (3:1 Gated DeltaNet + 256E MoE)...", flush=True)
        model, tok, routers = make_policy_36b(model_dir, dry=False)
        model.config.use_cache = False
        device = next(model.parameters()).device
        learner = MuonLearner36B(model)

        rng_pool = random.Random(SEED)
        train_shuffled = list(train_rl)
        rng_pool.shuffle(train_shuffled)
        train_batches = [tokenize(tok, train_shuffled[s * PPS : (s + 1) * PPS]) for s in range(STEPS)]
        held_64_tok = tokenize(tok, held_64)

        niah_tasks = build_niah_tasks(NIAH_N_TASKS, NIAH_FILLER_LINES, NIAH_SEED)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
        echo_ids, echo_mask = build_code_echo_probe(held_64_tok, n_rows=32, seq_len=128, pad_id=pad_id)

        print("[S42] Caching Base ECHO hidden states & Rand Hidden-CFA anchors...", flush=True)
        t_ref = time.monotonic()
        h_base_echo = extract_hidden_probe(model, echo_ids, device, batch_size=8)
        cfa_cache = build_hidden_cfa_cache_36b(
            model, text_vocab_size(model), n_rows=CFA_POOL_N, seq_len=CFA_SEQ_LEN,
            seed=CFA_SEED, device=device, batch_size=4,
        )
        print(f"[S42] Offline caches built in {time.monotonic()-t_ref:.1f}s | cfa={cfa_cache['stats']}", flush=True)

        arms_done: dict[str, dict] = {}
        for name in ALL_ARM_NAMES:
            p = out / f"{name}.json"
            if p.is_file():
                arms_done[name] = json.loads(p.read_text())

        with closing(DetailedVerifier(inputs, (source, inputs))) as scorer:
            rlvr_trained_live = False

            def train_rlvr(plan: ArmPlan42):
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
                    st = train_rlvr_step_s42(
                        model, routers, tok, scorer, learner, train_batches[step], step,
                        cfa_cache=cfa_cache if plan.cfa_lambda > 0.0 else None,
                        cfa_lambda=plan.cfa_lambda,
                        horizon=MAX_NEW,
                    )
                    step_logs.append(st)
                    print(
                        f"[S42] {plan.name} step {step+1}/{plan.steps}: mixed={st['mixed_groups']} "
                        f"upd={st['optimizer_updates']} pass={st['rollout_pass_rate']:.3f} sec={st['seconds']}",
                        flush=True,
                    )
                torch.cuda.empty_cache()
                return routing, step_logs, time.monotonic() - t0

            def eval_and_save(plan: ArmPlan42, routing: dict, step_logs: list, t_train: float, t_start: float, q_restore_info: dict | None = None):
                disp = learner.displacement_and_freeze_report()
                arch_disp = deltanet_vs_fullattn_displacement(learner)
                assert disp["frozen_routed_digest"]["pass"], "Routed freeze violated!"
                assert disp["frozen_shared_digest"]["pass"], "Shared freeze violated!"

                h_arm = extract_hidden_probe(model, echo_ids, device, batch_size=8)
                echo_res = compute_echo_metrics(h_arm, h_base_echo, echo_mask, model.lm_head.weight)
                niah_res = eval_niah_36b(model, tok, niah_tasks, device, batch_size=8, max_new_tokens=16)
                model.eval()
                code_res = eval_policy_36b(model, routers, tok, scorer, held_64_tok, seed=CODE_EVAL_SEED)

                arm_report = {
                    "plan": asdict(plan),
                    "routing": routing,
                    "displacement": disp,
                    "arch_displacement": arch_disp,
                    "q_restore_info": q_restore_info,
                    "echo": echo_res,
                    "niah": niah_res,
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
                    f"[S42] DONE {plan.name}: upd={arm_report['optimizer_updates']} | "
                    f"ECHO cm={echo_res['common_mode_norm']:.4f} rms={echo_res['total_rms_drift']:.4f} z={echo_res['vocab_well_z']:.2f} | "
                    f"NIAH={niah_res['exact_strict']*100:.1f}% | "
                    f"code p@1={code_res['pass1']*100:.2f}% ({code_res['outcomes'].get('pass',0)}/256) p@4={code_res['pass4']*100:.2f}% | "
                    f"dW={disp['delta_frobenius_total']:.4f} wall={arm_report['total_seconds']}s",
                    flush=True,
                )

            status, stop_reason = "DONE", None
            try:
                for plan in ARMS_42:
                    if plan.name in arms_done:
                        print(f"[S42] Skipping completed arm {plan.name}", flush=True)
                        continue
                    if time.monotonic() >= deadline:
                        raise TimeoutError("SOFT_STOP_DEADLINE")
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                    t_start = time.monotonic()

                    if plan.mode == "base":
                        routing = learner.configure(muon_lr=1e-4, use_muonh=False, freeze_shared=True, partition_qkv=True, muon_wd=0.0, ns_steps=5)
                        eval_and_save(plan, routing, [], 0.0, t_start)
                        rlvr_trained_live = False
                    elif plan.mode == "rlvr":
                        routing, step_logs, t_train = train_rlvr(plan)
                        eval_and_save(plan, routing, step_logs, t_train, t_start)
                        rlvr_trained_live = True
                    elif plan.mode == "q_restore":
                        if not rlvr_trained_live:
                            routing, step_logs, _ = train_rlvr(ARMS_42[1])
                        else:
                            routing, step_logs = arms_done[ARMS_42[1].name]["routing"], []
                        q_info = apply_q_restore(learner)
                        eval_and_save(plan, routing, step_logs, 0.0, t_start, q_restore_info=q_info)
                        rlvr_trained_live = False
                    elif plan.mode == "rlvr_cfa":
                        routing, step_logs, t_train = train_rlvr(plan)
                        eval_and_save(plan, routing, step_logs, t_train, t_start)
                        rlvr_trained_live = False
                    else:
                        raise ValueError(f"Unknown mode {plan.mode}")
            except TimeoutError as exc:
                status, stop_reason = "STOPPED", str(exc)

        paired: dict[str, Any] = {"code_vs_base": {}, "niah_vs_base": {}, "forgetting_vs_base": {}, "pairwise": {}}
        if "Base_36B" in arms_done:
            bw_code = [c / 4.0 for c in arms_done["Base_36B"]["code"]["success_counts"]]
            bw_niah = arms_done["Base_36B"]["niah"]["per_task_exact"]
            b_sc = arms_done["Base_36B"]["code"]["success_counts"]
            for name in ALL_ARM_NAMES[1:]:
                if name in arms_done:
                    ac = [c / 4.0 for c in arms_done[name]["code"]["success_counts"]]
                    paired["code_vs_base"][name] = paired_bootstrap_ci(ac, bw_code, seed=42001)
                    paired["niah_vs_base"][name] = paired_bootstrap_ci(arms_done[name]["niah"]["per_task_exact"], bw_niah, seed=42002)
                    paired["forgetting_vs_base"][name] = strong_base_forgetting_breakdown(arms_done[name]["code"]["success_counts"], b_sc)
            for a, b in combinations([n for n in ALL_ARM_NAMES[1:] if n in arms_done], 2):
                paired["pairwise"][f"{a}__vs__{b}"] = {
                    "code": paired_bootstrap_ci([c / 4.0 for c in arms_done[a]["code"]["success_counts"]], [c / 4.0 for c in arms_done[b]["code"]["success_counts"]], seed=42003),
                    "niah": paired_bootstrap_ci(arms_done[a]["niah"]["per_task_exact"], arms_done[b]["niah"]["per_task_exact"], seed=42004),
                }
        write_json("paired", paired)

        wall = round(time.monotonic() - started, 2)
        run_meta = {
            "study": "study42_deltanet_rlvr_hiddencfa_qrestore",
            "status": status,
            "stop_reason": stop_reason,
            "arms_completed": [n for n in ALL_ARM_NAMES if n in arms_done],
            "cfa_cache_stats": cfa_cache["stats"],
            "niah_config": {"n_tasks": NIAH_N_TASKS, "filler_lines": NIAH_FILLER_LINES, "depths": list(NIAH_DEPTHS)},
            "total_wall_seconds": wall,
            "projected_usd": round(wall / 3600.0 * hourly_usd, 4),
        }
        write_json("run", run_meta)
        return run_meta
