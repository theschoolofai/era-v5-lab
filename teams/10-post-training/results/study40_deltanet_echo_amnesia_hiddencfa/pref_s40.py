"""Study 40: ECHO Common-Mode Hidden Offset, Attention Amnesia (NIAH-KV@3K), Post-Hoc Q-Restore,
and Strong Zero-Softmax Hidden-CFA (lambda=4, 10) on 3:1 Gated DeltaNet + 256E MoE."""
from __future__ import annotations

from contextlib import closing
from dataclasses import asdict, dataclass
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import random
import re
import shutil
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
    STUDIES / "study38_deltanet_35b_muon_pref_cfa",
    STUDIES / "study28_qwen36_35b_deltanet_muon_rlvr",
    STUDIES / "study19_esrl_moe_rlvr",
    STUDIES / "study17_rdc_moe_rlvr",
    STUDIES / "study15_qwen15moe_rlvr",
    STUDIES / "study11_moe_transfer" / "exec",
    STUDIES / "study37_muon_pref_opt_moe",
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.append(str(_p))

BATCH_PAIRS = 16
STEPS = 16
TRAIN_PAIRS = BATCH_PAIRS * STEPS
MAX_SEQ_LEN = 384
CFA_BATCH = 4
CFA_POOL_N = 64
CFA_SEED = 38000
CFA_SEQ_LEN = 128
CODE_EVAL_SEED = 1234
MANIFEST = "SHA256SUMS.txt"


def text_backbone(model: torch.nn.Module) -> torch.nn.Module:
    inner = getattr(model, "model", model)
    return getattr(inner, "language_model", inner)

NIAH_SEED = 40000
NIAH_N_TASKS = 32
NIAH_DEPTHS = (0.10, 0.25, 0.40, 0.55, 0.70, 0.85, 0.92, 0.98)
NIAH_FILLER_LINES = 140  # ~2,800-3,200 tokens per haystack
ECHO_PROBE_PAIRS = 16    # 32 sequences (16 chosen + 16 rejected)
ECHO_SEQ_LEN = 128


@dataclass(frozen=True)
class ArmPlan40:
    name: str
    seed: int
    objective: str  # base | simpo | q_restore | simpo_cfa
    muon_lr: float
    cfa_lambda: float = 0.0
    freeze_shared: bool = False
    partition_qkv: bool = True
    muon_wd: float = 0.0
    steps: int = STEPS


ARMS_40: tuple[ArmPlan40, ...] = (
    ArmPlan40("Base_36B", 7777, "base", 0.0, cfa_lambda=0.0, freeze_shared=True, steps=0),
    ArmPlan40("Muon_SimPO_WithShared_36B", 7777, "simpo", 1e-4, cfa_lambda=0.0, freeze_shared=False),
    ArmPlan40("Muon_SimPO_WithShared_QRestore_36B", 7777, "q_restore", 1e-4, cfa_lambda=0.0, freeze_shared=False, steps=0),
    ArmPlan40("Muon_SimPO_WithShared_HiddenCFA_lam4_36B", 7777, "simpo_cfa", 1e-4, cfa_lambda=4.0, freeze_shared=False),
    ArmPlan40("Muon_SimPO_WithShared_HiddenCFA_lam10_36B", 7777, "simpo_cfa", 1e-4, cfa_lambda=10.0, freeze_shared=False),
)
ALL_ARM_NAMES = tuple(p.name for p in ARMS_40)


def build_niah_tasks(
    n_tasks: int = NIAH_N_TASKS,
    filler_lines: int = NIAH_FILLER_LINES,
    seed: int = NIAH_SEED,
) -> list[dict[str, Any]]:
    """Deterministic synthetic Key-Value Needle-In-A-Haystack tasks across 8 depths with 4 distractors."""
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    domains = ("NORTH", "SOUTH", "EAST", "WEST", "ALPHA", "BETA", "GAMMA", "DELTA")
    for idx in range(n_tasks):
        depth = NIAH_DEPTHS[idx % len(NIAH_DEPTHS)]
        codes = rng.sample(range(100000, 999999), 5)
        target_code = str(codes[0])
        distractor_codes = [str(c) for c in codes[1:]]
        tag = f"{domains[idx % len(domains)]}-{100 + idx}"
        d_tags = [f"AUX-{idx}-{j}" for j in range(4)]

        lines = []
        for li in range(filler_lines):
            rec_id = f"LOG-{idx:02d}-{li:03d}"
            val = rng.randint(10, 99)
            lines.append(
                f"Entry {rec_id}: sector {domains[(li + idx) % len(domains)]} "
                f"telemetry nominal, queue depth {val}, checksum ok, no vault update recorded."
            )
        # Insert 4 distractor passkeys spread across haystack
        d_positions = [int(filler_lines * p) for p in (0.18, 0.36, 0.62, 0.80)]
        for dp, dt, dc in zip(d_positions, d_tags, distractor_codes, strict=True):
            lines.insert(min(dp, len(lines)), f"VAULT RECORD [{dt}]: passkey = {dc} (secondary archive).")

        # Insert target needle at exact requested depth
        ins = max(0, min(len(lines), int(round(depth * len(lines)))))
        lines.insert(ins, f"VAULT RECORD [{tag}]: passkey = {target_code} (primary verified key).")

        haystack = "\n".join(lines)
        prompt = (
            "<|im_start|>user\n"
            "Read the operational log below carefully and answer the single question at the end.\n\n"
            f"{haystack}\n\n"
            f"Question: What is the exact 6-digit passkey for VAULT RECORD [{tag}]? "
            "Reply with ONLY the 6 digits and nothing else.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n</think>\n"
        )
        tasks.append({
            "id": f"niah_{idx:02d}",
            "depth": depth,
            "tag": tag,
            "target_code": target_code,
            "distractor_codes": distractor_codes,
            "prompt": prompt,
        })
    return tasks


def score_niah_reply(reply: str, target_code: str, distractor_codes: list[str]) -> dict[str, Any]:
    nums = re.findall(r"\b\d{6}\b", reply)
    has_target = target_code in nums or target_code in reply
    has_distractor = any((d in nums or d in reply) for d in distractor_codes)
    exact_strict = bool(has_target and not has_distractor)
    return {
        "exact_strict": 1 if exact_strict else 0,
        "has_target": 1 if has_target else 0,
        "has_distractor": 1 if has_distractor else 0,
        "reply_head": reply[:64],
    }


@torch.no_grad()
def eval_niah_36b(
    model: torch.nn.Module,
    tok,
    tasks: list[dict[str, Any]],
    device: torch.device | str,
    *,
    batch_size: int = 8,
    max_new_tokens: int = 16,
) -> dict[str, Any]:
    """Greedy left-padded batched NIAH-KV evaluation."""
    model.eval()
    prev_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    t0 = time.monotonic()
    records = []
    prompt_lens = []
    try:
        for i in range(0, len(tasks), batch_size):
            batch = tasks[i : i + batch_size]
            enc = tok(
                [t["prompt"] for t in batch],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            )
            input_ids = enc["input_ids"].to(device)
            attn_mask = enc["attention_mask"].to(device)
            in_len = int(input_ids.shape[1])
            for m in attn_mask:
                prompt_lens.append(int(m.sum().item()))
            gen = model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
            )
            for j, task in enumerate(batch):
                new_ids = gen[j, in_len:].tolist()
                reply = tok.decode(new_ids, skip_special_tokens=True).strip()
                sc = score_niah_reply(reply, task["target_code"], task["distractor_codes"])
                records.append({"id": task["id"], "depth": task["depth"], **sc})
            del input_ids, attn_mask, gen
    finally:
        tok.padding_side = prev_side
        model.config.use_cache = False

    n = len(records)
    by_depth: dict[str, float] = {}
    for d in sorted({r["depth"] for r in records}):
        sub = [r["exact_strict"] for r in records if r["depth"] == d]
        by_depth[f"{d:.2f}"] = round(sum(sub) / max(len(sub), 1), 4)
    return {
        "n_tasks": n,
        "mean_prompt_tokens": round(sum(prompt_lens) / max(len(prompt_lens), 1), 1),
        "exact_strict": sum(r["exact_strict"] for r in records) / max(n, 1),
        "has_target": sum(r["has_target"] for r in records) / max(n, 1),
        "distractor_hit": sum(r["has_distractor"] for r in records) / max(n, 1),
        "by_depth": by_depth,
        "per_task_exact": [r["exact_strict"] for r in records],
        "seconds": round(time.monotonic() - t0, 2),
    }


def build_echo_probe_tensors(pref_eval_enc: list[dict], *, n_pairs: int = ECHO_PROBE_PAIRS, seq_len: int = ECHO_SEQ_LEN, pad_id: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Build fixed [2*n_pairs, seq_len] token and mask tensors from held-out preference responses."""
    seqs = []
    masks = []
    for item in pref_eval_enc[:n_pairs]:
        for key in ("chosen_ids", "rejected_ids"):
            ids = item[key][:seq_len]
            m = [1] * len(ids) + [0] * (seq_len - len(ids))
            ids = ids + [pad_id] * (seq_len - len(ids))
            seqs.append(ids)
            masks.append(m)
    return torch.tensor(seqs, dtype=torch.long), torch.tensor(masks, dtype=torch.bool)


@torch.no_grad()
def extract_hidden_probe(model: torch.nn.Module, probe_ids: torch.Tensor, device: torch.device | str, batch_size: int = 8) -> torch.Tensor:
    backbone = text_backbone(model)
    model.eval()
    chunks = []
    for i in range(0, probe_ids.shape[0], batch_size):
        sub = probe_ids[i : i + batch_size].to(device)
        h = backbone(input_ids=sub, use_cache=False).last_hidden_state.float().cpu()
        chunks.append(h)
        del sub
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def compute_echo_metrics(
    h_arm: torch.Tensor,
    h_base: torch.Tensor,
    mask: torch.Tensor,
    lm_head_weight: torch.Tensor,
) -> dict[str, float]:
    """Direct ECHO (arXiv:2610.29410) common-mode hidden offset & vocabulary-well z-score."""
    diff = (h_arm.float() - h_base.float())[mask]  # [N_tok, d]
    if diff.numel() == 0:
        return {"common_mode_norm": 0.0, "total_rms_drift": 0.0, "common_mode_energy_frac": 0.0, "vocab_well_max": 0.0, "vocab_well_z": 0.0}
    cm = diff.mean(dim=0)  # [d]
    cm_sq = float((cm * cm).sum().item())
    tot_sq = float((diff * diff).sum(dim=-1).mean().item())
    cm_norm = math.sqrt(cm_sq)
    tot_rms = math.sqrt(tot_sq)
    cm_frac = cm_sq / max(tot_sq, 1e-12) if tot_sq > 1e-12 else 0.0
    # Project common-mode offset onto output vocabulary matrix W_head
    w = lm_head_weight.detach()
    cm_dev = cm.to(device=w.device, dtype=torch.float32)
    proj = torch.matmul(w.float(), cm_dev)  # [V]
    p_mean = float(proj.mean().item())
    p_std = float(proj.std(unbiased=False).item())
    p_max = float(proj.max().item())
    z = (p_max - p_mean) / max(p_std, 1e-12) if cm_norm > 1e-9 else 0.0
    return {
        "common_mode_norm": round(cm_norm, 6),
        "total_rms_drift": round(tot_rms, 6),
        "common_mode_energy_frac": round(cm_frac, 6),
        "vocab_well_max": round(p_max, 6),
        "vocab_well_z": round(z, 4),
    }


@torch.no_grad()
def apply_q_restore(learner) -> dict[str, Any]:
    """Post-hoc Attention Amnesia fix (2606.11052): restore Full-Attention self_attn.q_proj.weight to Base at 0s train cost."""
    restored = 0
    restored_fro_sq = 0.0
    for name, param, master in zip(learner.active_names, learner.params, learner.masters, strict=True):
        if ".self_attn.q_proj.weight" in name:
            base_t = learner.initial[name]
            delta = (master.detach().float() - base_t.float()).double()
            restored_fro_sq += float((delta * delta).sum().item())
            master.copy_(base_t.to(device=master.device, dtype=master.dtype))
            param.copy_(base_t.to(device=param.device, dtype=param.dtype))
            restored += 1
    assert restored > 0, "apply_q_restore found 0 self_attn.q_proj.weight matrices"
    return {
        "restored_q_matrices": restored,
        "restored_q_delta_frobenius": round(math.sqrt(restored_fro_sq), 6),
    }


def run_study40(
    mount: Path,
    model_dir: Path,
    *,
    max_seconds: int = 3100,
    hourly_usd: float = 4.54,
    cap_usd: float = 7.00,
    commit_fn=None,
) -> dict[str, Any]:
    from muon_learner_s28 import MuonLearner36B
    from pref_s38 import (
        branch_logp,
        build_hidden_cfa_cache_36b,
        deltanet_vs_fullattn_displacement,
        encode_pref_pair,
        eval_pref_split,
        hidden_cfa_loss_36b,
        paired_bootstrap_ci,
        sha256_file,
        simpo_pair_loss,
        strong_base_forgetting_breakdown,
        text_vocab_size,
        verify_pref_inputs,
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

    with tempfile.TemporaryDirectory(prefix="s40-work-") as td:
        inputs = Path(td) / "inputs"
        shutil.copytree(source, inputs)
        _, held_rl = verify_rl(inputs)
        held_64 = held_rl[:64]
        pref_train_raw, pref_eval_raw = verify_pref_inputs(inputs)

        print("[S40] Loading Qwen/Qwen3.6-35B-A3B (3:1 Gated DeltaNet + 256E MoE)...", flush=True)
        model, tok, routers = make_policy_36b(model_dir, dry=False)
        model.config.use_cache = False
        device = next(model.parameters()).device
        learner = MuonLearner36B(model)
        held_64_tok = tokenize(tok, held_64)

        pref_train_enc = [encode_pref_pair(tok, r, MAX_SEQ_LEN) for r in pref_train_raw[:TRAIN_PAIRS]]
        pref_eval_enc = [encode_pref_pair(tok, r, MAX_SEQ_LEN) for r in pref_eval_raw]
        niah_tasks = build_niah_tasks(NIAH_N_TASKS, NIAH_FILLER_LINES, NIAH_SEED)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
        echo_ids, echo_mask = build_echo_probe_tensors(pref_eval_enc, n_pairs=ECHO_PROBE_PAIRS, seq_len=ECHO_SEQ_LEN, pad_id=pad_id)

        print("[S40] Caching Base ref log-probs, ECHO hidden states, & Rand Hidden-CFA anchors...", flush=True)
        t_ref = time.monotonic()
        _, ref_train_rows = eval_pref_split(model, pref_train_enc, device, ref_scores=None)
        ref_eval_summary, ref_eval_rows = eval_pref_split(model, pref_eval_enc, device, ref_scores=None)
        h_base_echo = extract_hidden_probe(model, echo_ids, device, batch_size=8)
        cfa_cache = build_hidden_cfa_cache_36b(
            model, text_vocab_size(model), n_rows=CFA_POOL_N, seq_len=CFA_SEQ_LEN,
            seed=CFA_SEED, device=device, batch_size=4,
        )
        print(
            f"[S40] Offline caches built in {time.monotonic()-t_ref:.1f}s | base pref={ref_eval_summary['pref_acc_mean']:.4f}",
            flush=True,
        )

        arms_done: dict[str, dict] = {}
        for name in ALL_ARM_NAMES:
            p = out / f"{name}.json"
            if p.is_file():
                arms_done[name] = json.loads(p.read_text())

        with closing(DetailedVerifier(inputs, (source, inputs))) as scorer:
            simpo_trained_live = False

            def train_simpo(plan: ArmPlan40) -> tuple[dict, list[dict[str, Any]], float]:
                t0 = time.monotonic()
                routing = learner.configure(
                    muon_lr=plan.muon_lr,
                    use_muonh=False,
                    freeze_shared=plan.freeze_shared,
                    partition_qkv=plan.partition_qkv,
                    muon_wd=plan.muon_wd,
                    ns_steps=5,
                )
                step_logs: list[dict[str, Any]] = []
                model.train()
                idx_pool = list(range(TRAIN_PAIRS))
                rng = random.Random(plan.seed)
                rng.shuffle(idx_pool)
                for step in range(1, plan.steps + 1):
                    batch_idxs = idx_pool[(step - 1) * BATCH_PAIRS : step * BATCH_PAIRS]
                    loss_sum = 0.0
                    margin_sum = 0.0
                    cfa_val = 0.0
                    for bi in batch_idxs:
                        item = pref_train_enc[bi]
                        _, c_mean, _ = branch_logp(model, item["chosen_ids"], item["chosen_plen"], device)
                        _, r_mean, _ = branch_logp(model, item["rejected_ids"], item["rejected_plen"], device)
                        lp, mg = simpo_pair_loss(c_mean, r_mean)
                        (lp / float(BATCH_PAIRS)).backward()
                        loss_sum += float(lp.detach().item()) / float(BATCH_PAIRS)
                        margin_sum += mg / float(BATCH_PAIRS)
                    if plan.objective == "simpo_cfa" and plan.cfa_lambda > 0.0:
                        g_anc = torch.Generator().manual_seed(plan.seed * 1000 + step)
                        a_idx = torch.randint(0, CFA_POOL_N, (CFA_BATCH,), generator=g_anc)
                        lcfa = hidden_cfa_loss_36b(
                            model,
                            cfa_cache["anchor_ids"][a_idx].to(device),
                            cfa_cache["h_star"][a_idx].to(device),
                            cfa_cache["w_tilde"][a_idx].to(device),
                        )
                        (plan.cfa_lambda * lcfa).backward()
                        cfa_val = float(lcfa.detach().item())
                    gn, skipped = learner.update()
                    if not math.isfinite(loss_sum) or not math.isfinite(gn):
                        raise RuntimeError(f"Non-finite in {plan.name} step {step}: loss={loss_sum} gn={gn}")
                    step_logs.append({
                        "step": step, "loss": round(loss_sum, 5), "margin": round(margin_sum, 5),
                        "cfa_loss": round(cfa_val, 5), "grad_norm": round(gn, 4), "zero_grad_skipped": skipped,
                    })
                torch.cuda.empty_cache()
                return routing, step_logs, time.monotonic() - t0

            def eval_and_save(plan: ArmPlan40, routing: dict, step_logs: list, t_train: float, t_start: float, q_restore_info: dict | None = None):
                disp = learner.displacement_and_freeze_report()
                arch_disp = deltanet_vs_fullattn_displacement(learner)
                assert disp["frozen_routed_digest"]["pass"], "Routed freeze violated!"
                assert disp["frozen_shared_digest"]["pass"], "Shared freeze violated!"

                pref_res, _ = eval_pref_split(model, pref_eval_enc, device, ref_scores=ref_eval_rows)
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
                    "pref": pref_res,
                    "echo": echo_res,
                    "niah": niah_res,
                    "code": code_res,
                    "train_seconds": round(t_train, 2),
                    "total_seconds": round(time.monotonic() - t_start, 2),
                    "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0,
                    "step_logs": step_logs,
                }
                arms_done[plan.name] = arm_report
                write_json(plan.name, arm_report)
                print(
                    f"[S40] DONE {plan.name}: pref={pref_res['pref_acc_mean']*100:.2f}% "
                    f"(d_ch={pref_res['delta_chosen_lp']:+.3f} d_rj={pref_res['delta_rejected_lp']:+.3f}) | "
                    f"ECHO cm={echo_res['common_mode_norm']:.4f} frac={echo_res['common_mode_energy_frac']:.3f} z={echo_res['vocab_well_z']:.2f} | "
                    f"NIAH={niah_res['exact_strict']*100:.1f}% ({niah_res['seconds']}s) | "
                    f"code p@1={code_res['pass1']*100:.2f}% p@4={code_res['pass4']*100:.2f}% | "
                    f"wall={arm_report['total_seconds']}s",
                    flush=True,
                )

            status, stop_reason = "DONE", None
            try:
                for plan in ARMS_40:
                    if plan.name in arms_done:
                        print(f"[S40] Skipping completed arm {plan.name}", flush=True)
                        continue
                    if time.monotonic() >= deadline:
                        raise TimeoutError("SOFT_STOP_DEADLINE")
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                    t_start = time.monotonic()

                    if plan.objective == "base":
                        routing = learner.configure(muon_lr=1e-4, use_muonh=False, freeze_shared=True, partition_qkv=True, muon_wd=0.0, ns_steps=5)
                        eval_and_save(plan, routing, [], 0.0, t_start)
                        simpo_trained_live = False
                    elif plan.objective == "simpo":
                        routing, step_logs, t_train = train_simpo(plan)
                        eval_and_save(plan, routing, step_logs, t_train, t_start)
                        simpo_trained_live = True
                    elif plan.objective == "q_restore":
                        if not simpo_trained_live:
                            # Resume safety: re-run SimPO in memory before restoring W_Q
                            routing, step_logs, _ = train_simpo(ARMS_40[1])
                        else:
                            routing, step_logs = arms_done[ARMS_40[1].name]["routing"], []
                        q_info = apply_q_restore(learner)
                        eval_and_save(plan, routing, step_logs, 0.0, t_start, q_restore_info=q_info)
                        simpo_trained_live = False
                    elif plan.objective == "simpo_cfa":
                        routing, step_logs, t_train = train_simpo(plan)
                        eval_and_save(plan, routing, step_logs, t_train, t_start)
                        simpo_trained_live = False
                    else:
                        raise ValueError(f"Unknown objective {plan.objective}")
            except TimeoutError as exc:
                status, stop_reason = "STOPPED", str(exc)

        # Compute paired bootstrap tables across all 3 endpoints!
        paired: dict[str, Any] = {"pref_vs_base": {}, "niah_vs_base": {}, "code_vs_base": {}, "forgetting_vs_base": {}, "pairwise": {}}
        if "Base_36B" in arms_done:
            bw_pref = arms_done["Base_36B"]["pref"]["per_pair_wins_mean"]
            bw_niah = arms_done["Base_36B"]["niah"]["per_task_exact"]
            bw_code = [c / 4.0 for c in arms_done["Base_36B"]["code"]["success_counts"]]
            b_sc = arms_done["Base_36B"]["code"]["success_counts"]
            for name in ALL_ARM_NAMES[1:]:
                if name in arms_done:
                    paired["pref_vs_base"][name] = paired_bootstrap_ci(arms_done[name]["pref"]["per_pair_wins_mean"], bw_pref, seed=40001)
                    paired["niah_vs_base"][name] = paired_bootstrap_ci(arms_done[name]["niah"]["per_task_exact"], bw_niah, seed=40002)
                    ac = [c / 4.0 for c in arms_done[name]["code"]["success_counts"]]
                    paired["code_vs_base"][name] = paired_bootstrap_ci(ac, bw_code, seed=40003)
                    paired["forgetting_vs_base"][name] = strong_base_forgetting_breakdown(arms_done[name]["code"]["success_counts"], b_sc)
            for a, b in combinations([n for n in ALL_ARM_NAMES[1:] if n in arms_done], 2):
                paired["pairwise"][f"{a}__vs__{b}"] = {
                    "pref": paired_bootstrap_ci(arms_done[a]["pref"]["per_pair_wins_mean"], arms_done[b]["pref"]["per_pair_wins_mean"], seed=40004),
                    "niah": paired_bootstrap_ci(arms_done[a]["niah"]["per_task_exact"], arms_done[b]["niah"]["per_task_exact"], seed=40005),
                    "code": paired_bootstrap_ci([c / 4.0 for c in arms_done[a]["code"]["success_counts"]], [c / 4.0 for c in arms_done[b]["code"]["success_counts"]], seed=40006),
                }
        write_json("paired", paired)

        wall = round(time.monotonic() - started, 2)
        run_meta = {
            "study": "study40_deltanet_echo_amnesia_hiddencfa",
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
