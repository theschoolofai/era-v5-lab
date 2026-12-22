"""Study 59 GPU Runner: Does an FP32 Master Copy Earn Its Memory Under Muon? (Study 59 locked design).

Executes 4 seeds (5911..5914) x 4 arms (Z, N, R, S; rotated order ZNRS/NRSZ/RSZN/SZNR) = 16 fits
and 25 evaluations (Base + Z, N, RR, RS, SR, SS per seed) on native dryrun2-1234 (100% Muon-only).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from tasks_s59 import (
    EXPECTED_CKPT_SHA256,
    EXPECTED_TOK_SHA256,
    SEEDS,
    DriftItem,
    TaskPair,
    build_study59_data,
    sha256_file,
)
from muon_sr_s59 import (
    LR,
    Study59MuonOptimizer,
    frozen_all_sha256,
    prepare_dr2_study59_model,
)

ARM_ORDERS: dict[int, tuple[str, ...]] = {
    5911: ("Z", "N", "R", "S"),
    5912: ("N", "R", "S", "Z"),
    5913: ("R", "S", "Z", "N"),
    5914: ("S", "Z", "N", "R"),
}
TELEMETRY_STEPS = {1, 8, 40, 80}
BOOTSTRAP_SEED = 5999
BOOTSTRAP_REPS = 20_000


def log(msg: str) -> None:
    print(f"[S59] {msg}", flush=True)


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def write_sha256sums(out_dir: Path) -> None:
    files = sorted(
        p for p in out_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt" and not p.name.endswith(".tmp")
    )
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files]
    tmp = out_dir / "SHA256SUMS.txt.tmp"
    tmp.write_text("".join(lines))
    tmp.replace(out_dir / "SHA256SUMS.txt")


def load_dr2_bundle(repo_dir: Path, adapter_yaml: Path, device: str) -> Any:
    for rel in (
        "teams/10-post-training/rl-loop",
        "teams/10-post-training/capstone",
        "teams/07-infrastructure",
    ):
        p = str(repo_dir / rel)
        if p not in sys.path:
            sys.path.insert(0, p)
    import team5_adapter as ta

    return ta.build(adapter_yaml, device=device).require_bundle()


def _forward_answer_hidden(lm: nn.Module, ids: torch.Tensor, start_pos: int, end_pos: int) -> torch.Tensor:
    valid = torch.ones_like(ids, dtype=torch.bool)
    dev_type = ids.device.type
    with torch.autocast(device_type=dev_type, dtype=torch.bfloat16):
        h = lm.hidden(ids, valid)
    return h[:, start_pos:end_pos, :]


def _capture_router_top_indices(lm: nn.Module, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run forward pass and capture argmax / top-k router indices per block (stable tie breaking)."""
    captured: list[torch.Tensor] = []
    hooks = []

    def make_hook():
        def _hook(_mod, _inp, out):
            # Router linear output [B, T, E] -> top-k indices with stable sort on ties
            # Use negative logits + stable argsort so exact ties pick lowest expert index
            logits = out.detach().float()
            # Top-2 or top-k (check blk.moe.top_k if present, else argmax top-1)
            k = min(2, logits.shape[-1])
            order = torch.argsort(-logits, dim=-1, stable=True)[..., :k]
            captured.append(order.cpu())
        return _hook

    for blk in lm.blocks:
        if hasattr(blk.moe, "router"):
            hooks.append(blk.moe.router.register_forward_hook(make_hook()))
    try:
        h = _forward_answer_hidden(lm, ids, 9, 17)
    finally:
        for hk in hooks:
            hk.remove()
    # [L, B, T, k]
    routes = torch.stack(captured, dim=0) if captured else torch.empty(0)
    return h, routes


@torch.no_grad()
def evaluate_test_and_drift(
    lm: nn.Module,
    test_pairs: list[TaskPair],
    drift_items: list[DriftItem],
    device: torch.device,
    *,
    eval_mb: int = 32,
    base_drift_hidden: torch.Tensor | None = None,
    base_test_routes: torch.Tensor | None = None,
) -> tuple[dict[str, Any], torch.Tensor | None, torch.Tensor | None]:
    """Score 512 sealed test pairs (C & R) and 512 sealed drift strings (full-vocab FP32 KL(Base||A))."""
    lm.eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    # 1. Test pairs (512 strings x 2 tasks = 1,024 sequences of len 18, score 8 answer tokens each)
    c_all = torch.tensor([p.c_ids for p in test_pairs], dtype=torch.long)
    r_all = torch.tensor([p.r_ids for p in test_pairs], dtype=torch.long)

    c_nll_list: list[float] = []
    r_nll_list: list[float] = []
    routes_chunks: list[torch.Tensor] = []

    for start in range(0, len(test_pairs), eval_mb):
        end = min(len(test_pairs), start + eval_mb)
        cb = c_all[start:end].to(device)
        rb = r_all[start:end].to(device)
        hc, rc = _capture_router_top_indices(lm, cb)
        hr, rr = _capture_router_top_indices(lm, rb)

        lc = lm.head(hc).float()
        lr_ = lm.head(hr).float()
        lpc = F.log_softmax(lc, dim=-1)
        lpr = F.log_softmax(lr_, dim=-1)
        nll_c = -lpc.gather(-1, cb[:, 10:18].unsqueeze(-1)).squeeze(-1).mean(dim=-1)
        nll_r = -lpr.gather(-1, rb[:, 10:18].unsqueeze(-1)).squeeze(-1).mean(dim=-1)
        c_nll_list.extend(nll_c.double().cpu().tolist())
        r_nll_list.extend(nll_r.double().cpu().tolist())
        if rc.numel() > 0:
            routes_chunks.append(torch.cat([rc, rr], dim=1))  # [L, 2*mb, 18, k]

    all_routes = torch.cat(routes_chunks, dim=1) if routes_chunks else None
    route_change_frac = 0.0
    if base_test_routes is not None and all_routes is not None:
        route_change_frac = float((all_routes != base_test_routes).float().mean().item())

    per_string_nll = [0.5 * (c + r) for c, r in zip(c_nll_list, r_nll_list)]

    # 2. Drift strings (512 strings of len 15, score 5 answer positions under gold prefixes -> KL(Base || A))
    d_all = torch.tensor([d.ids for d in drift_items], dtype=torch.long)
    drift_hidden_chunks: list[torch.Tensor] = []
    kl_per_string: list[float] = []
    drift_nll_per_string: list[float] = []

    for start in range(0, len(drift_items), eval_mb):
        end = min(len(drift_items), start + eval_mb)
        db = d_all[start:end].to(device)
        hd = _forward_answer_hidden(lm, db, 9, 14)  # [mb, 5, D]
        ld = lm.head(hd).float()
        logp_arm = F.log_softmax(ld, dim=-1)
        nll_d = -logp_arm.gather(-1, db[:, 10:15].unsqueeze(-1)).squeeze(-1).mean(dim=-1)
        drift_nll_per_string.extend(nll_d.double().cpu().tolist())

        if base_drift_hidden is None:
            drift_hidden_chunks.append(hd.detach().float().cpu())
            kl_per_string.extend([0.0] * (end - start))
        else:
            hb = base_drift_hidden[start:end].to(device)
            lb = lm.head(hb).float()
            logp_base = F.log_softmax(lb, dim=-1)
            p_base = logp_base.exp()
            kl_pos = (p_base * (logp_base - logp_arm)).sum(dim=-1).clamp_min(0.0)  # [mb, 5]
            kl_per_string.extend(kl_pos.double().mean(dim=-1).cpu().tolist())

    saved_drift_h = torch.cat(drift_hidden_chunks, dim=0) if drift_hidden_chunks else None

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    eval_s = time.perf_counter() - t0

    res = {
        "eval_seconds": round(eval_s, 3),
        "test_nll_mean": float(np.mean(per_string_nll)),
        "test_nll_c_mean": float(np.mean(c_nll_list)),
        "test_nll_r_mean": float(np.mean(r_nll_list)),
        "drift_kl_mean": float(np.mean(kl_per_string)),
        "drift_nll_mean": float(np.mean(drift_nll_per_string)),
        "route_change_frac_vs_base": route_change_frac,
        "test_nll_per_string": per_string_nll,
        "test_nll_c_per_string": c_nll_list,
        "test_nll_r_per_string": r_nll_list,
        "drift_kl_per_string": kl_per_string,
    }
    return res, saved_drift_h, all_routes


def compute_study59_bootstrap(
    evals: dict[str, dict[str, Any]],
    fits: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Exact PCG64(5999) 20,000-draw paired bootstrap (512 test draws, then 512 drift draws) & conjunctive gate."""
    endpoints = ("Z", "N", "RR", "RS", "SR", "SS")
    L_seed: dict[tuple[int, str], np.ndarray] = {}
    K_seed: dict[tuple[int, str], np.ndarray] = {}
    for sd in SEEDS:
        for ep in endpoints:
            ev = evals[f"{sd}_{ep}"]
            L_seed[(sd, ep)] = np.asarray(ev["test_nll_per_string"], dtype=np.float64)
            K_seed[(sd, ep)] = np.asarray(ev["drift_kl_per_string"], dtype=np.float64)

    L_pool = {ep: np.mean([L_seed[(sd, ep)] for sd in SEEDS], axis=0) for ep in endpoints}
    K_pool = {ep: np.mean([K_seed[(sd, ep)] for sd in SEEDS], axis=0) for ep in endpoints}

    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    idx_test = rng.integers(0, 512, size=(BOOTSTRAP_REPS, 512))
    idx_drift = rng.integers(0, 512, size=(BOOTSTRAP_REPS, 512))

    def boot_ci(vec: np.ndarray, idx: np.ndarray) -> tuple[float, float, float]:
        means = vec[idx].mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5], method="linear")
        return float(vec.mean()), float(lo), float(hi)

    contrast_specs = (
        ("L_Z_minus_RS", "test", "Z", "RS"),
        ("L_Z_minus_SS", "test", "Z", "SS"),
        ("L_SS_minus_RS", "test", "SS", "RS"),
        ("L_RR_minus_RS", "test", "RR", "RS"),
        ("L_SR_minus_SS", "test", "SR", "SS"),
        ("L_N_minus_Z", "test", "N", "Z"),
        ("K_RS_minus_Z", "drift", "RS", "Z"),
        ("K_SS_minus_Z", "drift", "SS", "Z"),
    )
    contrasts: dict[str, Any] = {}
    for cname, kind, a, b in contrast_specs:
        if kind == "test":
            diff_pool = L_pool[a] - L_pool[b]
            m, lo, hi = boot_ci(diff_pool, idx_test)
            per_seed = {str(sd): float((L_seed[(sd, a)] - L_seed[(sd, b)]).mean()) for sd in SEEDS}
        else:
            diff_pool = K_pool[a] - K_pool[b]
            m, lo, hi = boot_ci(diff_pool, idx_drift)
            per_seed = {str(sd): float((K_seed[(sd, a)] - K_seed[(sd, b)]).mean()) for sd in SEEDS}
        contrasts[cname] = {"mean": m, "ci95_lo": lo, "ci95_hi": hi, "by_seed": per_seed}

    arm_means = {
        ep: {
            "L_mean": float(L_pool[ep].mean()),
            "K_mean": float(K_pool[ep].mean()),
            "L_by_seed": {str(sd): float(L_seed[(sd, ep)].mean()) for sd in SEEDS},
            "K_by_seed": {str(sd): float(K_seed[(sd, ep)].mean()) for sd in SEEDS},
        }
        for ep in endpoints
    }

    # Paired fit time ratio R/Z and paired peak VRAM increase R - Z
    rz_time_ratios = [fits[f"{sd}_R"]["fit_seconds"] / max(fits[f"{sd}_Z"]["fit_seconds"], 1e-9) for sd in SEEDS]
    rz_vram_diffs = [fits[f"{sd}_R"]["peak_reserved_gib"] - fits[f"{sd}_Z"]["peak_reserved_gib"] for sd in SEEDS]
    median_rz_time = float(np.median(rz_time_ratios))
    max_rz_vram_inc = float(np.max(rz_vram_diffs))

    # Conjunctive promotion gates (Study 59 locked design)
    c_z_rs = contrasts["L_Z_minus_RS"]
    c_rr_rs = contrasts["L_RR_minus_RS"]
    c_ss_rs = contrasts["L_SS_minus_RS"]
    c_k_rs_z = contrasts["K_RS_minus_Z"]

    gates = {
        "L_Z_minus_RS_ge_0p02": c_z_rs["mean"] >= 0.02,
        "L_Z_minus_RS_lb_pos": c_z_rs["ci95_lo"] > 0.0,
        "L_Z_minus_RS_all_seeds_pos": all(v > 0.0 for v in c_z_rs["by_seed"].values()),
        "L_RR_minus_RS_lb_pos": c_rr_rs["ci95_lo"] > 0.0,
        "L_SS_minus_RS_lb_ge_0": c_ss_rs["ci95_lo"] >= 0.0,
        "K_RS_minus_Z_ub_le_0p005": c_k_rs_z["ci95_hi"] <= 0.005,
        "median_R_over_Z_time_le_1p15": median_rz_time <= 1.15,
        "max_R_minus_Z_vram_le_0p80": max_rz_vram_inc <= 0.80,
    }
    promote_rs = all(gates.values())
    return {
        "arm_means": arm_means,
        "contrasts": contrasts,
        "paired_R_over_Z_time_ratios": rz_time_ratios,
        "median_R_over_Z_time_ratio": median_rz_time,
        "paired_R_minus_Z_vram_gib": rz_vram_diffs,
        "max_R_minus_Z_vram_gib": max_rz_vram_inc,
        "gates": gates,
        "promote_RS": promote_rs,
    }


def run_study59(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t_job0 = time.time()
    deadline = float(args.deadline) if args.deadline > 0 else (t_job0 + 165 * 60)

    device = torch.device(args.device)
    log(f"Starting Study 59 on device={device} torch={torch.__version__}")

    # 1. Verify checkpoint & tokenizer SHA-256 + build sealed splits
    ckpt_sha = sha256_file(Path(args.ckpt))
    tok_sha = sha256_file(Path(args.tok))
    if ckpt_sha != EXPECTED_CKPT_SHA256:
        raise RuntimeError(f"Checkpoint SHA mismatch: {ckpt_sha}")
    if tok_sha != EXPECTED_TOK_SHA256:
        raise RuntimeError(f"Tokenizer SHA mismatch: {tok_sha}")

    data = build_study59_data(Path(args.tok))
    if not data["audit"]["pass"]:
        raise RuntimeError(f"Data audit failed: {data['audit']}")
    train_pairs: list[TaskPair] = data["train"]
    test_pairs: list[TaskPair] = data["test"]
    drift_items: list[DriftItem] = data["drift"]
    seed_perms: dict[int, list[int]] = data["seed_perms"]

    # 2. Load native DR2 model & seal initial BF16 grid W0 + frozen SHA-256
    bundle = load_dr2_bundle(Path(args.repo), Path(args.adapter), device=args.device)
    lm = bundle.model.to(device)
    trainable_names, trainable, part_sha = prepare_dr2_study59_model(lm)
    trainable_set = set(trainable_names)
    expected_frozen_sha = frozen_all_sha256(lm, trainable_set)

    w0_cpu = {n: p.detach().cpu().clone() for n, p in trainable.items()}
    code_hashes = {
        fn: sha256_file(HERE / fn)
        for fn in ("tasks_s59.py", "muon_sr_s59.py", "study_s59.py", "verify_s59.py")
        if (HERE / fn).is_file()
    }
    log(
        f"Loaded native DR2 | trainables={len(trainable_names)} (attn={sum(1 for n in trainable_names if '.attn.' in n)}, "
        f"moe={sum(1 for n in trainable_names if '.moe.experts.' in n)}) frozen_sha={expected_frozen_sha[:12]}"
    )

    def reset_to_w0() -> None:
        with torch.no_grad():
            for n, p in trainable.items():
                p.copy_(w0_cpu[n], non_blocking=False)
        lm.zero_grad(set_to_none=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

    def vram_stats() -> tuple[float, float]:
        if device.type != "cuda":
            return 0.0, 0.0
        alloc = torch.cuda.max_memory_allocated(device) / (1024.0**3)
        resv = torch.cuda.max_memory_reserved(device) / (1024.0**3)
        return float(alloc), float(resv)

    # 3. Evaluate Base ONCE
    base_eval, base_drift_h, base_test_routes = evaluate_test_and_drift(
        lm, test_pairs, drift_items, device, eval_mb=args.eval_mb
    )
    atomic_write_json(out_dir / "eval_base.json", base_eval)
    write_sha256sums(out_dir)
    log(
        f"Base eval done in {base_eval['eval_seconds']:.2f}s | test_nll={base_eval['test_nll_mean']:.5f} "
        f"(C={base_eval['test_nll_c_mean']:.5f}, R={base_eval['test_nll_r_mean']:.5f}) drift_nll={base_eval['drift_nll_mean']:.5f}"
    )

    fits: dict[str, dict[str, Any]] = {}
    evals: dict[str, dict[str, Any]] = {"base": base_eval}
    aborted_reason: str | None = None

    # 4. Run 4 seeds x 4 arms = 16 fits + 24 post-fit evaluations
    for seed in SEEDS:
        if aborted_reason:
            break
        perm = seed_perms[seed]
        for arm in ARM_ORDERS[seed]:
            if aborted_reason:
                break
            run_key = f"{seed}_{arm}"
            reset_to_w0()
            if frozen_all_sha256(lm, trainable_set) != expected_frozen_sha:
                aborted_reason = f"{run_key}_FROZEN_DRIFT_AT_RESET"
                break

            opt = Study59MuonOptimizer(trainable, arm=arm, seed=seed, lr=LR)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_fit0 = time.perf_counter()

            step1_grad_sha: str | None = None
            step1_weights_sha: str | None = None
            telemetry: list[dict[str, Any]] = []
            loss_trace: list[float] = []

            for step in range(1, args.steps + 1):
                # 16 strings x 2 tasks = 32 sequences; 4 microbatches of 4 pairs = 8 sequences
                step_idxs = perm[(step - 1) * 16 : step * 16]
                grad_accum: dict[str, torch.Tensor | None] = {n: None for n in trainable_names}
                step_loss = 0.0

                for mb in range(4):
                    mb_idxs = step_idxs[mb * 4 : (mb + 1) * 4]
                    seqs: list[tuple[int, ...]] = []
                    for pi in mb_idxs:
                        tp = train_pairs[pi]
                        seqs.append(tp.c_ids)
                        seqs.append(tp.r_ids)
                    ids_t = torch.tensor(seqs, dtype=torch.long, device=device)  # [8, 18]
                    lm.zero_grad(set_to_none=True)
                    h_ans = _forward_answer_hidden(lm, ids_t, 9, 17)  # [8, 8, D]
                    logits_fp32 = lm.head(h_ans).float()
                    logp = F.log_softmax(logits_fp32, dim=-1)
                    tgt = ids_t[:, 10:18]
                    loss_mb = -logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum() / 256.0
                    loss_mb.backward()
                    step_loss += float(loss_mb.detach().item())

                    for n, p in trainable.items():
                        if p.grad is not None:
                            g32 = p.grad.detach().float()
                            if grad_accum[n] is None:
                                grad_accum[n] = g32.clone()
                            else:
                                grad_accum[n] = grad_accum[n] + g32
                    lm.zero_grad(set_to_none=True)

                if not math.isfinite(step_loss):
                    aborted_reason = f"{run_key}_step{step}_NONFINITE_LOSS"
                    break

                if step == 1:
                    hg = hashlib.sha256()
                    for n in sorted(trainable_names):
                        hg.update(n.encode("ascii"))
                        g_t = grad_accum[n]
                        if g_t is None:
                            hg.update(b"NONE")
                        else:
                            hg.update(g_t.detach().cpu().contiguous().numpy().tobytes())
                    step1_grad_sha = hg.hexdigest()

                tel = opt.step(grad_accum, collect_telemetry=(step in TELEMETRY_STEPS))
                if step == 1:
                    step1_weights_sha = opt.weights_sha256()
                if step in TELEMETRY_STEPS:
                    tel["train_loss"] = step_loss
                    telemetry.append(tel)
                loss_trace.append(step_loss)

                _, resv_gib = vram_stats()
                if resv_gib > 20.0:
                    aborted_reason = f"{run_key}_step{step}_VRAM_EXCEEDED_{resv_gib:.2f}GiB"
                    break
                if time.time() >= deadline:
                    aborted_reason = f"{run_key}_step{step}_WALL_DEADLINE"
                    break

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            fit_s = time.perf_counter() - t_fit0
            alloc_gib, resv_gib = vram_stats()
            frozen_ok = frozen_all_sha256(lm, trainable_set) == expected_frozen_sha
            if not frozen_ok and not aborted_reason:
                aborted_reason = f"{run_key}_FROZEN_HASH_DRIFT"

            export_cast_s = 0.0
            master_immut_ok = True
            ep_scores: dict[str, float] = {}

            if not aborted_reason:
                if arm in ("Z", "N"):
                    ev, _, _ = evaluate_test_and_drift(
                        lm, test_pairs, drift_items, device,
                        eval_mb=args.eval_mb, base_drift_hidden=base_drift_h, base_test_routes=base_test_routes,
                    )
                    ep_key = f"{seed}_{arm}"
                    evals[ep_key] = ev
                    atomic_write_json(out_dir / f"eval_{ep_key}.json", ev)
                    ep_scores[arm] = ev["test_nll_mean"]
                elif arm == "R":
                    # RR = as stored (RN)
                    ev_rr, _, _ = evaluate_test_and_drift(
                        lm, test_pairs, drift_items, device,
                        eval_mb=args.eval_mb, base_drift_hidden=base_drift_h, base_test_routes=base_test_routes,
                    )
                    evals[f"{seed}_RR"] = ev_rr
                    atomic_write_json(out_dir / f"eval_{seed}_RR.json", ev_rr)
                    ep_scores["RR"] = ev_rr["test_nll_mean"]

                    # RS = fresh SR export from immutable master using step 80 Philox draws
                    m_sha_before = opt.master_sha256()
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    tc0 = time.perf_counter()
                    opt.export_from_master("SR", step=args.steps)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    export_cast_s = time.perf_counter() - tc0
                    master_immut_ok = opt.master_sha256() == m_sha_before

                    ev_rs, _, _ = evaluate_test_and_drift(
                        lm, test_pairs, drift_items, device,
                        eval_mb=args.eval_mb, base_drift_hidden=base_drift_h, base_test_routes=base_test_routes,
                    )
                    evals[f"{seed}_RS"] = ev_rs
                    atomic_write_json(out_dir / f"eval_{seed}_RS.json", ev_rs)
                    ep_scores["RS"] = ev_rs["test_nll_mean"]
                else:  # S
                    # SS = last step-80 training SR cast (as stored)
                    ev_ss, _, _ = evaluate_test_and_drift(
                        lm, test_pairs, drift_items, device,
                        eval_mb=args.eval_mb, base_drift_hidden=base_drift_h, base_test_routes=base_test_routes,
                    )
                    evals[f"{seed}_SS"] = ev_ss
                    atomic_write_json(out_dir / f"eval_{seed}_SS.json", ev_ss)
                    ep_scores["SS"] = ev_ss["test_nll_mean"]

                    # SR = RN export from immutable master
                    m_sha_before = opt.master_sha256()
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    tc0 = time.perf_counter()
                    opt.export_from_master("RN", step=args.steps)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    export_cast_s = time.perf_counter() - tc0
                    master_immut_ok = opt.master_sha256() == m_sha_before

                    ev_sr, _, _ = evaluate_test_and_drift(
                        lm, test_pairs, drift_items, device,
                        eval_mb=args.eval_mb, base_drift_hidden=base_drift_h, base_test_routes=base_test_routes,
                    )
                    evals[f"{seed}_SR"] = ev_sr
                    atomic_write_json(out_dir / f"eval_{seed}_SR.json", ev_sr)
                    ep_scores["SR"] = ev_sr["test_nll_mean"]

                if not master_immut_ok:
                    aborted_reason = f"{run_key}_MASTER_MUTATED_ON_EXPORT"

            fit_rec = {
                "seed": seed,
                "arm": arm,
                "completed_steps": len(loss_trace),
                "target_steps": args.steps,
                "fit_seconds": round(fit_s, 3),
                "export_cast_seconds": round(export_cast_s, 4),
                "peak_allocated_gib": round(alloc_gib, 4),
                "peak_reserved_gib": round(resv_gib, 4),
                "has_master": opt.masters is not None,
                "master_immutable_ok": master_immut_ok,
                "frozen_ok": frozen_ok,
                "step1_grad_sha256": step1_grad_sha,
                "step1_weights_sha256": step1_weights_sha,
                "loss_first": loss_trace[0] if loss_trace else None,
                "loss_last": loss_trace[-1] if loss_trace else None,
                "loss_trace": loss_trace,
                "telemetry": telemetry,
                "endpoint_nll": ep_scores,
                "aborted_reason": aborted_reason,
            }
            fits[run_key] = fit_rec
            atomic_write_json(out_dir / f"fit_{run_key}.json", fit_rec)
            write_sha256sums(out_dir)

            ep_str = " ".join(f"{k}={v:.4f}" for k, v in ep_scores.items())
            log(
                f"{run_key} done fit={fit_s:.1f}s exp={export_cast_s:.3f}s "
                f"vram={alloc_gib:.2f}/{resv_gib:.2f}GiB loss={fit_rec['loss_first']:.3f}->{fit_rec['loss_last']:.3f} | {ep_str}"
            )
            del opt
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # 5. Step-1 invariant audit + final paired bootstrap
    step1_audit: dict[str, Any] = {}
    for seed in SEEDS:
        ks = [f"{seed}_{a}" for a in ("Z", "N", "R", "S")]
        if all(k in fits for k in ks):
            g_hashes = {a: fits[f"{seed}_{a}"]["step1_grad_sha256"] for a in ("Z", "N", "R", "S")}
            w_hashes = {a: fits[f"{seed}_{a}"]["step1_weights_sha256"] for a in ("Z", "N", "R", "S")}
            step1_audit[str(seed)] = {
                "identical_step1_grads": len(set(g_hashes.values())) == 1,
                "first_write_Z_eq_S": w_hashes["Z"] == w_hashes["S"],
                "first_write_N_eq_R": w_hashes["N"] == w_hashes["R"],
                "grad_hashes": g_hashes,
                "weight_hashes": w_hashes,
            }

    complete = (len(fits) == 16) and (len(evals) == 25) and (aborted_reason is None)
    bootstrap = compute_study59_bootstrap(evals, fits) if complete else None

    summary = {
        "study": 59,
        "status": "complete" if complete else "aborted",
        "aborted_reason": aborted_reason,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ckpt_sha256": ckpt_sha,
        "tok_sha256": tok_sha,
        "manifest_sha256": data["manifest_sha256"],
        "partition_sha256": part_sha,
        "expected_frozen_sha256": expected_frozen_sha,
        "code_sha256": code_hashes,
        "n_trainable_matrices": len(trainable_names),
        "n_fits": len(fits),
        "n_evals": len(evals),
        "total_wall_seconds": round(time.time() - t_job0, 2),
        "step1_audit": step1_audit,
        "eval_summary": {
            k: {m: v for m, v in ev.items() if not m.endswith("_per_string")} for k, ev in evals.items()
        },
        "bootstrap": bootstrap,
    }
    atomic_write_json(out_dir / "run_summary.json", summary)
    write_sha256sums(out_dir)
    log(f"Study 59 finished status={summary['status']} wall={summary['total_wall_seconds']}s")
    return 0 if complete else 2


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Study 59 Native DR2 Muon Master vs Zero-Master SR Runner")
    p.add_argument("--repo", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tok", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--eval-mb", type=int, default=32)
    p.add_argument("--deadline", type=float, default=0.0)
    return p.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_study59(parse_args()))
