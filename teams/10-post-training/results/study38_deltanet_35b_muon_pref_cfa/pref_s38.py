"""Study 38: First 100% Muon-only Preference Optimization + Zero-Softmax Hidden-CFA on 3:1 Gated DeltaNet + 256E MoE (Qwen3.6-35B-A3B)."""
from __future__ import annotations

from contextlib import closing
from dataclasses import asdict, dataclass
import hashlib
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
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
for _p in (
    HERE,
    STUDIES / "study28_qwen36_35b_deltanet_muon_rlvr",
    STUDIES / "study19_esrl_moe_rlvr",
    STUDIES / "study17_rdc_moe_rlvr",
    STUDIES / "study15_qwen15moe_rlvr",
    STUDIES / "study11_moe_transfer" / "exec",
    STUDIES / "study37_muon_pref_opt_moe",
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.append(str(_p))

PREF_PINS = {
    "pref_train_512.jsonl": "7a4a99cbb8e643f09f7c5618c7dd197c9956cbf6b667d46f9087001eebd0157c",
    "pref_eval_128.jsonl": "c9104e40a0bd69177cfde02b68fe26667b71eb4fa11cd97cdc9236f69d52cfd4",
}

MAX_SEQ_LEN = 384
BATCH_PAIRS = 16
STEPS = 16
TRAIN_PAIRS = BATCH_PAIRS * STEPS  # 256
SIMPO_BETA = 2.0
SIMPO_GAMMA = 0.5
DPO_BETA = 0.1
CFA_LAMBDA = 1.0
CFA_POOL_N = 64
CFA_SEQ_LEN = 128
CFA_BATCH = 4
CFA_SEED = 38000
CODE_EVAL_SEED = 1234  # Exact Study 28 Base_36B seed!
MANIFEST = "SHA256SUMS.txt"


@dataclass(frozen=True)
class ArmPlan38:
    name: str
    seed: int
    objective: str  # base | simpo | simpo_cfa | dpo
    muon_lr: float
    freeze_shared: bool = False
    partition_qkv: bool = True
    muon_wd: float = 0.0
    steps: int = STEPS


ARMS_38: tuple[ArmPlan38, ...] = (
    ArmPlan38("Base_36B", 7777, "base", 0.0, freeze_shared=True, steps=0),
    ArmPlan38("Muon_SimPO_1e4_WithShared_36B", 7777, "simpo", 1e-4, freeze_shared=False),
    ArmPlan38("Muon_SimPO_1e4_FreezeShared_36B", 7777, "simpo", 1e-4, freeze_shared=True),
    ArmPlan38("Muon_SimPO_1e4_WithShared_HiddenCFA_36B", 7777, "simpo_cfa", 1e-4, freeze_shared=False),
    ArmPlan38("Muon_DPO_1e4_FreezeShared_36B", 7777, "dpo", 1e-4, freeze_shared=True),
)
ALL_ARM_NAMES = tuple(p.name for p in ARMS_38)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_pref_inputs(root: Path) -> tuple[list[dict], list[dict]]:
    loaded = {}
    for fn, expected in PREF_PINS.items():
        p = root / fn
        if not p.is_file():
            raise FileNotFoundError(f"Missing pinned preference file: {p}")
        got = sha256_file(p)
        if got != expected:
            raise ValueError(f"Checksum mismatch on {fn}: {got} != {expected}")
        loaded[fn] = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return loaded["pref_train_512.jsonl"], loaded["pref_eval_128.jsonl"]


def text_backbone(model: torch.nn.Module) -> torch.nn.Module:
    """Return text-only transformer backbone for both Qwen3_5MoeForConditionalGeneration and CausalLM."""
    inner = getattr(model, "model", model)
    return getattr(inner, "language_model", inner)


def text_vocab_size(model: torch.nn.Module) -> int:
    cfg = getattr(model, "config", None)
    tcfg = getattr(cfg, "text_config", cfg)
    return int(tcfg.vocab_size)


def encode_pref_pair(tok, row: dict, max_len: int = MAX_SEQ_LEN) -> dict[str, Any]:
    prompt_text = f"<|im_start|>user\n{row['prompt']}<|im_end|>\n<|im_start|>assistant\n"
    p_ids = tok.encode(prompt_text, add_special_tokens=False)
    c_ids = tok.encode(row["chosen"], add_special_tokens=False)
    r_ids = tok.encode(row["rejected"], add_special_tokens=False)
    eos = tok.eos_token_id if tok.eos_token_id is not None else 0
    if not c_ids or c_ids[-1] != eos:
        c_ids = c_ids + [eos]
    if not r_ids or r_ids[-1] != eos:
        r_ids = r_ids + [eos]
    max_p = max_len // 2
    if len(p_ids) > max_p:
        p_ids = p_ids[-max_p:]
    max_resp = max(16, max_len - len(p_ids))
    c_seq = p_ids + c_ids[:max_resp]
    r_seq = p_ids + r_ids[:max_resp]
    return {
        "id": row["id"],
        "chosen_ids": c_seq,
        "chosen_plen": len(p_ids),
        "rejected_ids": r_seq,
        "rejected_plen": len(p_ids),
    }


def branch_logp(model: torch.nn.Module, seq_ids: list[int], plen: int, device: torch.device | str):
    """Exact response-only log-prob sum and length-normalized mean (prompt excluded)."""
    ids = torch.tensor([seq_ids], dtype=torch.long, device=device)
    predictors = torch.arange(plen - 1, len(seq_ids) - 1, device=device)
    try:
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=predictors).logits[0]
    except TypeError:
        logits = model(input_ids=ids, use_cache=False).logits[0, predictors, :]
    targets = ids[0, plen:]
    lsm = F.log_softmax(logits.float(), dim=-1)
    tok_lp = lsm.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    n_tok = int(targets.numel())
    lp_sum = tok_lp.sum()
    return lp_sum, lp_sum / float(max(n_tok, 1)), n_tok


def simpo_pair_loss(c_mean: torch.Tensor, r_mean: torch.Tensor, *, beta: float = SIMPO_BETA, gamma: float = SIMPO_GAMMA):
    margin = beta * (c_mean - r_mean) - gamma
    loss = -F.logsigmoid(margin)
    return loss, float((c_mean - r_mean).detach().item())


def dpo_pair_loss(c_sum: torch.Tensor, r_sum: torch.Tensor, ref_c_sum: float, ref_r_sum: float, *, beta: float = DPO_BETA):
    margin = (c_sum - ref_c_sum) - (r_sum - ref_r_sum)
    loss = -F.logsigmoid(beta * margin)
    return loss, float(margin.detach().item())


@torch.no_grad()
def build_hidden_cfa_cache_36b(
    model: torch.nn.Module,
    vocab_size: int,
    *,
    n_rows: int = CFA_POOL_N,
    seq_len: int = CFA_SEQ_LEN,
    seed: int = CFA_SEED,
    device: torch.device | str = "cuda",
    batch_size: int = 4,
) -> dict[str, Any]:
    """Offline zero-softmax Hidden-CFA cache on random tokens for Qwen3_5MoeForConditionalGeneration."""
    g = torch.Generator().manual_seed(seed)
    anchor_ids = torch.randint(0, vocab_size, (n_rows, seq_len), generator=g, dtype=torch.long)
    backbone = text_backbone(model)
    lm_head = model.lm_head
    model.eval()
    h_chunks = []
    ve_chunks = []
    ent_sum = 0.0
    ve_sum = 0.0
    tok_count = 0
    for i in range(0, n_rows, batch_size):
        sub = anchor_ids[i : i + batch_size].to(device)
        out = backbone(input_ids=sub, use_cache=False)
        h = out.last_hidden_state.float()
        logits = lm_head(h.to(lm_head.weight.dtype)).float()
        lsm = F.log_softmax(logits, dim=-1)
        p = lsm.exp()
        ent = -(p * lsm).sum(dim=-1)
        e_sq = (p * (lsm * lsm)).sum(dim=-1)
        ve = (e_sq - ent * ent).clamp_min(0.0)
        h_chunks.append(h.to(torch.bfloat16).cpu())
        ve_chunks.append(ve.cpu())
        ent_sum += float(ent.sum().item())
        ve_sum += float(ve.sum().item())
        tok_count += int(ent.numel())
        del out, h, logits, lsm, p, ent, e_sq, ve
    h_star = torch.cat(h_chunks, dim=0)
    ve_all = torch.cat(ve_chunks, dim=0)
    mu_v = float(ve_all.mean().item())
    sd_v = float(ve_all.std(unbiased=False).item())
    w_raw = (1.0 + 0.5 * (ve_all - mu_v) / max(sd_v, 1e-6)).clamp_min(0.05)
    w_tilde = (w_raw / w_raw.mean().clamp_min(1e-8)).to(torch.float32)
    return {
        "anchor_ids": anchor_ids,
        "h_star": h_star,
        "w_tilde": w_tilde,
        "stats": {
            "n_rows": n_rows,
            "seq_len": seq_len,
            "d_model": int(h_star.shape[-1]),
            "mean_entropy_nats": round(ent_sum / max(tok_count, 1), 4),
            "mean_varentropy": round(ve_sum / max(tok_count, 1), 4),
        },
    }


def hidden_cfa_loss_36b(
    model: torch.nn.Module,
    anchor_ids: torch.Tensor,
    h_star: torch.Tensor,
    w_tilde: torch.Tensor,
) -> torch.Tensor:
    """Zero-softmax Hidden-CFA through text backbone only (skips lm_head completely!)."""
    backbone = text_backbone(model)
    h = backbone(input_ids=anchor_ids, use_cache=False).last_hidden_state.float()
    diff = h - h_star.float()
    per_tok = (diff * diff).mean(dim=-1)
    return (w_tilde.float() * per_tok).mean()


@torch.no_grad()
def eval_pref_split(model: torch.nn.Module, enc_rows: list[dict], device: torch.device | str, ref_scores: list[dict] | None = None):
    model.eval()
    rows_out = []
    for idx, item in enumerate(enc_rows):
        c_sum, c_mean, c_n = branch_logp(model, item["chosen_ids"], item["chosen_plen"], device)
        r_sum, r_mean, r_n = branch_logp(model, item["rejected_ids"], item["rejected_plen"], device)
        cs, cm = float(c_sum.item()), float(c_mean.item())
        rs, rm = float(r_sum.item()), float(r_mean.item())
        rec = {
            "id": item["id"],
            "c_sum": cs, "c_mean": cm, "c_n": c_n,
            "r_sum": rs, "r_mean": rm, "r_n": r_n,
            "margin_mean": cm - rm,
            "win_mean": 1 if cm > rm else 0,
        }
        if ref_scores is not None:
            rr = ref_scores[idx]
            dpo_m = (cs - rr["c_sum"]) - (rs - rr["r_sum"])
            rec["dpo_margin"] = dpo_m
            rec["win_dpo"] = 1 if dpo_m > 0.0 else 0
            rec["delta_c_mean"] = cm - rr["c_mean"]
            rec["delta_r_mean"] = rm - rr["r_mean"]
        rows_out.append(rec)
    n = len(rows_out)
    summary = {
        "n_pairs": n,
        "pref_acc_mean": sum(r["win_mean"] for r in rows_out) / n,
        "mean_margin": sum(r["margin_mean"] for r in rows_out) / n,
        "mean_chosen_lp": sum(r["c_mean"] for r in rows_out) / n,
        "mean_rejected_lp": sum(r["r_mean"] for r in rows_out) / n,
        "per_pair_wins_mean": [r["win_mean"] for r in rows_out],
    }
    if ref_scores is not None:
        summary["pref_acc_dpo"] = sum(r["win_dpo"] for r in rows_out) / n
        summary["mean_dpo_margin"] = sum(r["dpo_margin"] for r in rows_out) / n
        summary["delta_chosen_lp"] = sum(r["delta_c_mean"] for r in rows_out) / n
        summary["delta_rejected_lp"] = sum(r["delta_r_mean"] for r in rows_out) / n
    return summary, rows_out


@torch.no_grad()
def deltanet_vs_fullattn_displacement(learner) -> dict[str, Any]:
    """Zero-cost 3:1 architectural telemetry: Frobenius displacement split across DeltaNet vs FullAttn vs Shared."""
    from muon_learner_s28 import classify_qwen36_param

    sq_by_kind: dict[str, float] = {}
    cnt_by_kind: dict[str, int] = {}
    for name, master in zip(learner.active_names, learner.masters, strict=True):
        kind = classify_qwen36_param(name, master)
        delta = (master.detach() - learner.initial[name].float()).double()
        fro_sq = float((delta * delta).sum().item())
        sq_by_kind[kind] = sq_by_kind.get(kind, 0.0) + fro_sq
        cnt_by_kind[kind] = cnt_by_kind.get(kind, 0) + 1
    out = {}
    for k in sorted(sq_by_kind):
        out[k] = {"matrices": cnt_by_kind[k], "delta_frobenius": round(math.sqrt(sq_by_kind[k]), 6)}
    return out


def paired_bootstrap_ci(vals_a: list[float], vals_b: list[float], *, n_boot: int = 2000, seed: int = 38000) -> dict[str, Any]:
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


def strong_base_forgetting_breakdown(sc_arm: list[int], sc_base: list[int]) -> dict[str, int]:
    """Exact problem-level forgetting breakdown on the >=3/4 solved base cohort."""
    return {
        "base_solved_ge3": sum(1 for b in sc_base if b >= 3),
        "arm_solved_ge3": sum(1 for a in sc_arm if a >= 3),
        "gained_problems": sum(1 for a, b in zip(sc_arm, sc_base) if a > b),
        "lost_problems": sum(1 for a, b in zip(sc_arm, sc_base) if a < b),
        "hard_gained_ge2": sum(1 for a, b in zip(sc_arm, sc_base) if b <= 1 and (a - b) >= 2),
        "hard_forgot_ge2": sum(1 for a, b in zip(sc_arm, sc_base) if b >= 3 and (b - a) >= 2),
    }


def run_study38(
    mount: Path,
    model_dir: Path,
    *,
    max_seconds: int = 2700,
    hourly_usd: float = 4.54,
    cap_usd: float = 7.50,
    commit_fn=None,
) -> dict[str, Any]:
    from muon_learner_s28 import MuonLearner36B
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

    with tempfile.TemporaryDirectory(prefix="s38-work-") as td:
        inputs = Path(td) / "inputs"
        shutil.copytree(source, inputs)
        _, held_rl = verify_rl(inputs)
        held_64 = held_rl[:64]
        pref_train_raw, pref_eval_raw = verify_pref_inputs(inputs)

        print("[S38] Loading Qwen/Qwen3.6-35B-A3B (3:1 Gated DeltaNet + 256E MoE)...", flush=True)
        model, tok, routers = make_policy_36b(model_dir, dry=False)
        model.config.use_cache = False
        device = next(model.parameters()).device
        learner = MuonLearner36B(model)
        held_64_tok = tokenize(tok, held_64)

        pref_train_enc = [encode_pref_pair(tok, r, MAX_SEQ_LEN) for r in pref_train_raw[:TRAIN_PAIRS]]
        pref_eval_enc = [encode_pref_pair(tok, r, MAX_SEQ_LEN) for r in pref_eval_raw]

        print("[S38] Caching Base reference log-probs (train 256 + eval 128) & Rand Hidden-CFA anchors...", flush=True)
        t_ref = time.monotonic()
        _, ref_train_rows = eval_pref_split(model, pref_train_enc, device, ref_scores=None)
        ref_eval_summary, ref_eval_rows = eval_pref_split(model, pref_eval_enc, device, ref_scores=None)
        cfa_cache = build_hidden_cfa_cache_36b(
            model, text_vocab_size(model), n_rows=CFA_POOL_N, seq_len=CFA_SEQ_LEN,
            seed=CFA_SEED, device=device, batch_size=4,
        )
        print(
            f"[S38] Offline ref + Hidden-CFA cache built in {time.monotonic()-t_ref:.1f}s | "
            f"base pref_acc={ref_eval_summary['pref_acc_mean']:.4f} | cfa={cfa_cache['stats']}",
            flush=True,
        )

        arms_done: dict[str, dict] = {}
        for name in ALL_ARM_NAMES:
            p = out / f"{name}.json"
            if p.is_file():
                arms_done[name] = json.loads(p.read_text())

        with closing(DetailedVerifier(inputs, (source, inputs))) as scorer:
            def run_arm(plan: ArmPlan38):
                if plan.name in arms_done:
                    print(f"[S38] Skipping completed arm {plan.name}", flush=True)
                    return
                if time.monotonic() >= deadline:
                    raise TimeoutError("SOFT_STOP_DEADLINE")
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                t0 = time.monotonic()
                routing = learner.configure(
                    muon_lr=plan.muon_lr if plan.muon_lr > 0 else 1e-4,
                    use_muonh=False,
                    freeze_shared=plan.freeze_shared,
                    partition_qkv=plan.partition_qkv,
                    muon_wd=plan.muon_wd,
                    ns_steps=5,
                )
                step_logs: list[dict[str, Any]] = []
                if plan.objective != "base" and plan.steps > 0:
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
                            c_sum, c_mean, _ = branch_logp(model, item["chosen_ids"], item["chosen_plen"], device)
                            r_sum, r_mean, _ = branch_logp(model, item["rejected_ids"], item["rejected_plen"], device)
                            if plan.objective in ("simpo", "simpo_cfa"):
                                lp, mg = simpo_pair_loss(c_mean, r_mean)
                            elif plan.objective == "dpo":
                                rr = ref_train_rows[bi]
                                lp, mg = dpo_pair_loss(c_sum, r_sum, rr["c_sum"], rr["r_sum"])
                            else:
                                raise ValueError(f"Unknown objective {plan.objective}")
                            (lp / float(BATCH_PAIRS)).backward()
                            loss_sum += float(lp.detach().item()) / float(BATCH_PAIRS)
                            margin_sum += mg / float(BATCH_PAIRS)
                        if plan.objective == "simpo_cfa":
                            g_anc = torch.Generator().manual_seed(plan.seed * 1000 + step)
                            a_idx = torch.randint(0, CFA_POOL_N, (CFA_BATCH,), generator=g_anc)
                            lcfa = hidden_cfa_loss_36b(
                                model,
                                cfa_cache["anchor_ids"][a_idx].to(device),
                                cfa_cache["h_star"][a_idx].to(device),
                                cfa_cache["w_tilde"][a_idx].to(device),
                            )
                            (CFA_LAMBDA * lcfa).backward()
                            cfa_val = float(lcfa.detach().item())
                        gn, skipped = learner.update()
                        if not math.isfinite(loss_sum) or not math.isfinite(gn):
                            raise RuntimeError(f"Non-finite in {plan.name} step {step}: loss={loss_sum} gn={gn}")
                        step_logs.append({
                            "step": step, "loss": round(loss_sum, 5), "margin": round(margin_sum, 5),
                            "cfa_loss": round(cfa_val, 5), "grad_norm": round(gn, 4), "zero_grad_skipped": skipped,
                        })
                    torch.cuda.empty_cache()

                t_train = time.monotonic() - t0
                disp = learner.displacement_and_freeze_report()
                arch_disp = deltanet_vs_fullattn_displacement(learner)
                assert disp["frozen_routed_digest"]["pass"], "Routed freeze violated!"
                assert disp["frozen_shared_digest"]["pass"], "Shared freeze violated!"

                pref_res, _ = eval_pref_split(model, pref_eval_enc, device, ref_scores=ref_eval_rows)
                model.eval()
                code_res = eval_policy_36b(model, routers, tok, scorer, held_64_tok, seed=CODE_EVAL_SEED)
                arm_report = {
                    "plan": asdict(plan),
                    "routing": routing,
                    "displacement": disp,
                    "arch_displacement": arch_disp,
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
                    f"[S38] DONE {plan.name}: pref={pref_res['pref_acc_mean']*100:.2f}% "
                    f"(dpo={pref_res['pref_acc_dpo']*100:.2f}%, d_ch={pref_res['delta_chosen_lp']:+.4f}, d_rj={pref_res['delta_rejected_lp']:+.4f}) | "
                    f"code p@1={code_res['pass1']*100:.2f}% p@4={code_res['pass4']*100:.2f}% ext={code_res['extractable']*100:.1f}% | "
                    f"dW={disp['delta_frobenius_total']:.4f} arch={arch_disp} vram={arm_report['peak_vram_gib']}G wall={arm_report['total_seconds']}s",
                    flush=True,
                )

            status = "DONE"
            stop_reason = None
            try:
                for p in ARMS_38:
                    run_arm(p)
            except TimeoutError as exc:
                status, stop_reason = "STOPPED", str(exc)

            paired = {"pref_vs_base": {}, "code_vs_base": {}, "forgetting_vs_base": {}, "pairwise": {}}
            if "Base_36B" in arms_done:
                b_pref = arms_done["Base_36B"]["pref"]["per_pair_wins_mean"]
                b_sc = arms_done["Base_36B"]["code"]["success_counts"]
                b_code = [float(x) / 4.0 for x in b_sc]
                for name, rep in arms_done.items():
                    if name == "Base_36B":
                        continue
                    paired["pref_vs_base"][name] = paired_bootstrap_ci(rep["pref"]["per_pair_wins_mean"], b_pref, seed=38001)
                    c_sc = rep["code"]["success_counts"]
                    paired["code_vs_base"][name] = paired_bootstrap_ci([float(x) / 4.0 for x in c_sc], b_code, seed=38002)
                    paired["forgetting_vs_base"][name] = strong_base_forgetting_breakdown(c_sc, b_sc)
                names = [n for n in ALL_ARM_NAMES if n in arms_done and n != "Base_36B"]
                for a, b in combinations(names, 2):
                    paired["pairwise"][f"{a}__vs__{b}"] = {
                        "pref": paired_bootstrap_ci(arms_done[a]["pref"]["per_pair_wins_mean"], arms_done[b]["pref"]["per_pair_wins_mean"], seed=38003),
                        "code": paired_bootstrap_ci(
                            [float(x) / 4.0 for x in arms_done[a]["code"]["success_counts"]],
                            [float(x) / 4.0 for x in arms_done[b]["code"]["success_counts"]],
                            seed=38004,
                        ),
                    }
            write_json("paired", paired)
            run_summary = {
                "study": "study38_deltanet_35b_muon_pref_cfa",
                "status": status,
                "stop_reason": stop_reason,
                "arms_completed": list(arms_done.keys()),
                "cfa_cache_stats": cfa_cache["stats"],
                "total_wall_seconds": round(time.monotonic() - started, 2),
                "projected_usd": round((time.monotonic() - started) * hourly_usd / 3600.0, 4),
            }
            write_json("run", run_summary)
            return run_summary
