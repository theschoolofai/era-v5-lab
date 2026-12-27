"""Study 57 runner: Natural Pion (P) vs Keller-Jordan NS5 (K) vs Exact-Scale NS5 (S) on native DR2.

Strictly implements ASTRA2_STUDY57_DESIGN.md:
- 384 routed expert matrices only, 100% Muon BF16_SR (#2349), zero AdamW, all 1D/attn/shared/head/router frozen.
- FP32 momentum and polynomial arithmetic (TF32 strictly OFF); BF16 model autocast on CUDA, FP32 logits.
- 3 seeds (5711, 5712, 5713), arm order cycled KSP, SPK, PKS; 48 updates x 8 quartets x 4 prompts x 8 draws.
- Identical-state counterfactual forks (P vs S) at K steps 8, 16, 32, 48 scored on GPU-probe (256 rotated prompts).
- Live projection guard after Base eval + first 4 K updates of seed 5711 against 22 GiB / 18 CU / 3h caps.
- Atomic per-arm JSON saves + run.json + SHA256SUMS.txt + 20,000 paired bootstrap (PCG64(5799)).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from model_s57 import (
    EXPECTED_CKPT_SHA256,
    EXPECTED_TOK_SHA256,
    ExpertLoadRecorder,
    batch_to_tensors,
    compute_retention_bpb,
    forward_last_logits,
    frozen_all_sha256,
    load_dr2_bundle,
    prepare_routed_only_model,
    sampled_rl_loss,
    score_prompts_exact_J,
    sha256_file,
)
from pion_s57 import (
    LR,
    NORM_FLOOR,
    compute_ksp_directions,
    disable_tf32,
    eval_K,
    eval_P,
    sr_bf16_write,
)
from tasks_s57 import (
    EXPECTED_ANSWER_IDS,
    MASTER_SEED,
    action_uniforms_counter,
    all_rotation_prompts,
    build_quartet_splits,
    make_train_batches,
)

SEEDS = (5711, 5712, 5713)
SEED_ARM_ORDERS = {
    5711: ("K", "S", "P"),
    5712: ("S", "P", "K"),
    5713: ("P", "K", "S"),
}
FORK_STEPS = (8, 16, 32, 48)
N_UPDATES = 48

HARD_VRAM_GIB = 22.0
HARD_CU_CAP = 18.0
HARD_WALL_SECONDS = 3.0 * 3600.0


def write_json_atomic(path: Path, data: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def compute_batched_ksp(
    active_G: dict[str, torch.Tensor],
    arm: str,
    *,
    need_all_arms: bool = False,
) -> dict[str, dict[str, Any]]:
    """Fast batched FP32 K/S/P evaluation grouped by matrix shape ((768,512) and (512,768)).

    Produces identical FP32 arithmetic to per-matrix compute_ksp_directions with TF32 off.
    """
    by_shape: dict[tuple[int, int], list[str]] = {}
    for name, G in active_G.items():
        by_shape.setdefault((int(G.shape[0]), int(G.shape[1])), []).append(name)

    results: dict[str, dict[str, Any]] = {}
    for shape, names in by_shape.items():
        G_stack = torch.stack([active_G[n].float() for n in names], dim=0)  # [N, m, n]
        if not bool(torch.isfinite(G_stack).all()):
            raise FloatingPointError(f"Nonfinite G_stack on shape {shape}")
        F_G = torch.linalg.vector_norm(G_stack, dim=(-2, -1))  # [N]
        X = G_stack / F_G.clamp_min(NORM_FLOOR)[:, None, None]

        need_K = need_all_arms or arm in ("K", "S")
        need_P = need_all_arms or arm in ("S", "P")

        K_stack = eval_K(X, compute_dtype=torch.float32) if need_K else None
        P_stack = eval_P(X, compute_dtype=torch.float32) if need_P else None

        if K_stack is not None and not bool(torch.isfinite(K_stack).all()):
            raise FloatingPointError("Nonfinite K_stack")
        if P_stack is not None and not bool(torch.isfinite(P_stack).all()):
            raise FloatingPointError("Nonfinite P_stack")

        F_K = torch.linalg.vector_norm(K_stack, dim=(-2, -1)) if K_stack is not None else None
        F_P = torch.linalg.vector_norm(P_stack, dim=(-2, -1)) if P_stack is not None else None

        for i, name in enumerate(names):
            fg = float(F_G[i].item())
            fk = float(F_K[i].item()) if F_K is not None else None
            fp = float(F_P[i].item()) if F_P is not None else None
            r = None
            if fk is not None and fp is not None:
                if fk == 0.0:
                    if fp != 0.0:
                        raise FloatingPointError(f"Nonzero P (F_P={fp}) with zero K on {name}")
                    r = 0.0
                else:
                    r = fp / fk
            entry: dict[str, Any] = {"F_G": fg, "F_K": fk, "F_P": fp, "r": r}
            if need_all_arms:
                assert K_stack is not None and P_stack is not None and r is not None
                entry["K"] = K_stack[i]
                entry["P"] = P_stack[i]
                entry["S"] = r * K_stack[i]
            elif arm == "K":
                assert K_stack is not None
                entry["D"] = K_stack[i]
            elif arm == "P":
                assert P_stack is not None
                entry["D"] = P_stack[i]
            elif arm == "S":
                assert K_stack is not None and r is not None
                entry["D"] = r * K_stack[i]
            else:
                raise ValueError(f"Unknown arm {arm}")
            results[name] = entry
    return results


def global_clip_scale(trainable: dict[str, torch.nn.Parameter], cap: float = 1.0) -> tuple[float, float]:
    sq = 0.0
    for p in trainable.values():
        if p.grad is not None:
            g32 = p.grad.detach().float()
            if not bool(torch.isfinite(g32).all()):
                raise FloatingPointError("Nonfinite gradient before clip")
            sq += float((g32 * g32).sum().item())
    gn = math.sqrt(sq)
    scale = (cap / gn) if gn > cap else 1.0
    return gn, scale


def quartet_means_from_prompts(
    per_prompt_p: list[float], n_quartets: int
) -> list[float]:
    """Average 4 pairs x 4 rotations = 16 prompts per quartet into n_quartets means."""
    arr = np.asarray(per_prompt_p, dtype=np.float64)
    assert arr.size == n_quartets * 16
    return arr.reshape(n_quartets, 16).mean(axis=1).tolist()


def run_paired_bootstrap(
    arm_reports: dict[str, dict[str, Any]],
    n_quartets: int = 256,
    n_draws: int = 20000,
    seed: int = 5799,
) -> dict[str, Any]:
    """20,000 paired bootstrap replicates of 256 quartets with PCG64(5799), identical indices for P-K and P-S."""
    q_by_arm_seed: dict[str, dict[int, np.ndarray]] = {a: {} for a in ("K", "S", "P")}
    for s in SEEDS:
        for a in ("K", "S", "P"):
            rep = arm_reports[f"{s}_{a}"]
            arr = np.asarray(rep["final_quartet_J"], dtype=np.float64)
            assert arr.shape == (n_quartets,)
            q_by_arm_seed[a][s] = arr

    # Average questions, rotations, and three seeds per quartet first (in pp)
    q_mean = {a: np.mean([q_by_arm_seed[a][s] for s in SEEDS], axis=0) * 100.0 for a in ("K", "S", "P")}
    diff_PK = q_mean["P"] - q_mean["K"]
    diff_PS = q_mean["P"] - q_mean["S"]
    diff_SK = q_mean["S"] - q_mean["K"]

    rng = np.random.Generator(np.random.PCG64(seed))
    idx = rng.integers(0, n_quartets, size=(n_draws, n_quartets))

    boot_PK = diff_PK[idx].mean(axis=1)
    boot_PS = diff_PS[idx].mean(axis=1)
    boot_SK = diff_SK[idx].mean(axis=1)

    def summarize(diffs: np.ndarray, boot: np.ndarray) -> dict[str, Any]:
        lo, hi = np.percentile(boot, [2.5, 97.5], method="linear")
        return {
            "mean_pp": float(diffs.mean()),
            "sd_pp": float(diffs.std(ddof=1)),
            "ci95_lo_pp": float(lo),
            "ci95_hi_pp": float(hi),
        }

    per_seed = {}
    for s in SEEDS:
        pk_s = float((q_by_arm_seed["P"][s].mean() - q_by_arm_seed["K"][s].mean()) * 100.0)
        ps_s = float((q_by_arm_seed["P"][s].mean() - q_by_arm_seed["S"][s].mean()) * 100.0)
        sk_s = float((q_by_arm_seed["S"][s].mean() - q_by_arm_seed["K"][s].mean()) * 100.0)
        per_seed[str(s)] = {
            "K_J_pct": float(q_by_arm_seed["K"][s].mean() * 100.0),
            "S_J_pct": float(q_by_arm_seed["S"][s].mean() * 100.0),
            "P_J_pct": float(q_by_arm_seed["P"][s].mean() * 100.0),
            "P_minus_K_pp": pk_s,
            "P_minus_S_pp": ps_s,
            "S_minus_K_pp": sk_s,
        }

    return {
        "bootstrap_seed": seed,
        "n_draws": n_draws,
        "n_quartets": n_quartets,
        "pooled_J_pct": {a: float(q_mean[a].mean()) for a in ("K", "S", "P")},
        "P_minus_K": summarize(diff_PK, boot_PK),
        "P_minus_S": summarize(diff_PS, boot_PS),
        "S_minus_K": summarize(diff_SK, boot_SK),
        "per_seed": per_seed,
    }


def save_manifest(out_dir: Path, run_meta: dict[str, Any]) -> None:
    write_json_atomic(out_dir / "run.json", run_meta)
    files = [out_dir / "run.json"]
    if (out_dir / "Base.json").is_file():
        files.append(out_dir / "Base.json")
    files.extend(sorted((out_dir / "arms").glob("*.json")))
    tmp = out_dir / ".SHA256SUMS.tmp"
    lines = [f"{sha256_file(p)}  {p.relative_to(out_dir).as_posix()}\n" for p in files]
    tmp.write_text("".join(lines), encoding="utf-8")
    tmp.replace(out_dir / "SHA256SUMS.txt")


def run_study(
    *,
    repo: Path,
    adapter: Path,
    ckpt: Path,
    tok: Path,
    out_dir: Path,
    device: str = "cuda",
    n_updates: int = N_UPDATES,
    seeds: tuple[int, ...] = SEEDS,
    burn_rate_cu_hr: float = 6.0,
    eval_batch_size: int = 128,
    preflight: bool = False,
) -> dict[str, Any]:
    disable_tf32()
    t_session_start = time.perf_counter()
    use_autocast = device == "cuda"
    if use_autocast and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native BF16 CUDA device required")

    ckpt_sha = sha256_file(ckpt)
    tok_sha = sha256_file(tok)
    if ckpt_sha != EXPECTED_CKPT_SHA256 or tok_sha != EXPECTED_TOK_SHA256:
        raise ValueError(f"Hash mismatch: ckpt={ckpt_sha}, tok={tok_sha}")

    out_dir.mkdir(parents=True, exist_ok=True)
    arm_dir = out_dir / "arms"
    arm_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_dr2_bundle(repo, adapter, device=device)
    lm = bundle.model
    tokenizer = bundle.artifacts.tokenizer
    pad_id = int(bundle.spec.get("pad_id", 130726))
    ans_ids_t = torch.tensor(EXPECTED_ANSWER_IDS, dtype=torch.long, device=device)

    block_names, trainable, part_sha = prepare_routed_only_model(lm)
    trainable_set = set(block_names)
    frozen_sha_0 = frozen_all_sha256(lm, trainable_set)
    # Keep exact immutable BF16 W0 snapshot on CPU (302 MB) for exact resets between arms
    w0_cpu = {n: p.detach().cpu().clone() for n, p in trainable.items()}

    splits_data = build_quartet_splits(tokenizer, master_seed=MASTER_SEED)
    gpu_probe_prompts = all_rotation_prompts(splits_data["splits"]["gpu_probe"])
    final_prompts = all_rotation_prompts(splits_data["splits"]["final"])
    retention_items = splits_data["retention"]
    if preflight:
        gpu_probe_prompts = gpu_probe_prompts[:32]
        final_prompts = final_prompts[:32]
        retention_items = retention_items[:8]

    code_hashes = {
        fn: sha256_file(HERE / fn)
        for fn in ("tasks_s57.py", "pion_s57.py", "model_s57.py", "study_s57.py")
    }
    signature = hashlib.sha256(
        json.dumps(
            {
                "ckpt": ckpt_sha,
                "tok": tok_sha,
                "manifest": splits_data["manifest_sha256"],
                "partition": part_sha,
                "code": code_hashes,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    run_meta: dict[str, Any] = {
        "study": 57,
        "status": "RUNNING",
        "device": device,
        "hardware_label": "CPU" if device == "cpu" else "one cloud GPU",
        "signature": signature,
        "provenance": {
            "checkpoint_sha256": ckpt_sha,
            "tokenizer_sha256": tok_sha,
            "manifest_sha256": splits_data["manifest_sha256"],
            "partition_sha256": part_sha,
            "frozen_sha256_init": frozen_sha_0,
            "code_sha256": code_hashes,
        },
        "config": {
            "seeds": list(seeds),
            "arm_orders": {str(s): list(SEED_ARM_ORDERS[s]) for s in seeds},
            "n_updates": n_updates,
            "fork_steps": list(FORK_STEPS),
            "lr": LR,
            "momentum": 0.95,
            "nesterov": True,
            "grad_clip": 1.0,
            "tf32_allowed": False,
            "poly_dtype": "float32",
            "writeback": "bf16_sr_splitmix64",
        },
        "completed_arms": [],
    }

    def reset_to_w0() -> None:
        with torch.no_grad():
            for n, p in trainable.items():
                p.data.copy_(w0_cpu[n].to(device=device))
        lm.zero_grad(set_to_none=True)

    # 1. Base evaluation
    base_path = out_dir / "Base.json"
    if base_path.is_file() and not preflight:
        base_report = json.loads(base_path.read_text())
        if base_report.get("signature") != signature:
            raise ValueError("Existing Base.json signature mismatch")
        base_eval_s = float(base_report["eval_seconds"])
    else:
        reset_to_w0()
        if use_autocast:
            torch.cuda.reset_peak_memory_stats()
        tb0 = time.perf_counter()
        base_final = score_prompts_exact_J(
            lm, final_prompts, pad_id, device, batch_size=eval_batch_size, use_autocast=use_autocast
        )
        base_probe = score_prompts_exact_J(
            lm, gpu_probe_prompts, pad_id, device, batch_size=eval_batch_size, use_autocast=use_autocast
        )
        base_ret = compute_retention_bpb(
            lm, retention_items, pad_id, device, batch_size=32, use_autocast=use_autocast
        )
        base_eval_s = time.perf_counter() - tb0
        peak_gib = (torch.cuda.max_memory_allocated() / (1024**3)) if use_autocast else 0.0
        base_report = {
            "arm": "Base",
            "signature": signature,
            "final_J": base_final["J"],
            "final_legal_mass": base_final["legal_mass"],
            "final_greedy_acc": base_final["greedy_acc"],
            "final_quartet_J": quartet_means_from_prompts(base_final["per_prompt_p"], len(final_prompts) // 16)
            if not preflight
            else [],
            "gpu_probe_J": base_probe["J"],
            "retention_bpb": base_ret,
            "frozen_sha256": frozen_all_sha256(lm, trainable_set),
            "peak_vram_gib": peak_gib,
            "eval_seconds": round(base_eval_s, 3),
        }
        if not preflight:
            write_json_atomic(base_path, base_report)
    print(
        f"[S57] Base: final_J={base_report['final_J']*100:.3f}%, probe_J={base_report['gpu_probe_J']*100:.3f}%, "
        f"ret_bpb={base_report['retention_bpb']:.4f}, eval_s={base_eval_s:.2f}s, peak={base_report['peak_vram_gib']:.2f} GiB",
        flush=True,
    )

    projection_checked = preflight
    arm_reports: dict[str, dict[str, Any]] = {}

    for seed in seeds:
        train_batches = make_train_batches(splits_data["splits"]["train"], seed=seed)
        arm_order = SEED_ARM_ORDERS[seed]

        for arm in arm_order:
            arm_key = f"{seed}_{arm}"
            arm_path = arm_dir / f"{arm_key}.json"
            if arm_path.is_file() and not preflight:
                existing = json.loads(arm_path.read_text())
                if existing.get("signature") == signature and existing.get("status") == "COMPLETE":
                    arm_reports[arm_key] = existing
                    print(f"[S57] RESUME SKIP {arm_key}: final_J={existing['final_J']*100:.3f}%", flush=True)
                    continue

            print(f"[S57] BEGIN {arm_key} (updates={n_updates})", flush=True)
            reset_to_w0()
            gc.collect()
            if use_autocast:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

            m_state: dict[str, torch.Tensor] = {}
            step_logs: list[dict[str, Any]] = []
            fork_logs: list[dict[str, Any]] = []
            t_arm0 = time.perf_counter()
            first4_times: list[float] = []

            for step_idx in range(1, n_updates + 1):
                ts0 = time.perf_counter()
                batch = train_batches[step_idx - 1]
                ids, valid, lp, cp = batch_to_tensors(batch, pad_id, device)
                u_np = action_uniforms_counter(seed, step_idx, n_prompts=len(batch))

                lm.zero_grad(set_to_none=True)
                with ExpertLoadRecorder(lm) as load_rec:
                    logits = forward_last_logits(lm, ids, valid, lp, use_autocast=use_autocast)
                    loss, lmet = sampled_rl_loss(logits, ans_ids_t, cp, u_np)
                    loss.backward()
                gn, clip_scale = global_clip_scale(trainable, cap=1.0)

                # Update FP32 momentum & Nesterov G (skip zero g retaining m & W; skip exact G==0)
                active_G: dict[str, torch.Tensor] = {}
                zero_g_skips = 0
                g_cancel_skips = 0
                for name in block_names:
                    p = trainable[name]
                    if p.grad is None:
                        zero_g_skips += 1
                        continue
                    g32 = p.grad.detach().float()
                    if bool((g32 == 0).all()):
                        zero_g_skips += 1
                        continue
                    gc_blk = g32 * clip_scale
                    m_new = 0.05 * gc_blk if name not in m_state else 0.95 * m_state[name] + 0.05 * gc_blk
                    m_state[name] = m_new
                    G = 0.95 * m_new + 0.05 * gc_blk
                    if bool((G == 0).all()):
                        g_cancel_skips += 1
                        continue
                    active_G[name] = G
                lm.zero_grad(set_to_none=True)

                do_fork = (arm == "K") and (step_idx in FORK_STEPS)
                ksp_map = compute_batched_ksp(active_G, arm, need_all_arms=do_fork)

                # Identical-state counterfactual fork (P vs S) from identical pre-step W, G, m, and SR uniforms
                if do_fork:
                    saved_w = {n: trainable[n].detach().clone() for n in active_G}

                    # Fork P
                    pre_FP_sq = 0.0
                    post_FP_sq = 0.0
                    with torch.no_grad():
                        for n in active_G:
                            D_p = ksp_map[n]["P"]
                            pre_FP_sq += float((D_p * D_p).sum().item())
                            w_new = sr_bf16_write(saved_w[n], D_p, seed=seed, step=step_idx, tensor_name=n, lr=LR)
                            delta_p = (saved_w[n].float() - w_new.float()) / LR
                            post_FP_sq += float((delta_p * delta_p).sum().item())
                            trainable[n].data.copy_(w_new)
                    probe_P = score_prompts_exact_J(
                        lm, gpu_probe_prompts, pad_id, device, batch_size=eval_batch_size, use_autocast=use_autocast
                    )

                    # Restore pre-step W and Fork S
                    pre_FS_sq = 0.0
                    post_FS_sq = 0.0
                    with torch.no_grad():
                        for n in active_G:
                            D_s = ksp_map[n]["S"]
                            pre_FS_sq += float((D_s * D_s).sum().item())
                            w_new = sr_bf16_write(saved_w[n], D_s, seed=seed, step=step_idx, tensor_name=n, lr=LR)
                            delta_s = (saved_w[n].float() - w_new.float()) / LR
                            post_FS_sq += float((delta_s * delta_s).sum().item())
                            trainable[n].data.copy_(w_new)
                    probe_S = score_prompts_exact_J(
                        lm, gpu_probe_prompts, pad_id, device, batch_size=eval_batch_size, use_autocast=use_autocast
                    )

                    # Restore exact pre-step W before applying untouched K!
                    with torch.no_grad():
                        for n in active_G:
                            trainable[n].data.copy_(saved_w[n])

                    # Top-16 telemetry by F(G)
                    top16 = sorted(active_G.keys(), key=lambda n: (-ksp_map[n]["F_G"], n))[:16]
                    top16_p_ops = [float(torch.linalg.svdvals(ksp_map[n]["P"].double())[0].item()) for n in top16]
                    top16_k_ops = [float(torch.linalg.svdvals(ksp_map[n]["K"].double())[0].item()) for n in top16]
                    top16_cos = []
                    for n in top16:
                        fk, fp = ksp_map[n]["F_K"], ksp_map[n]["F_P"]
                        if fk > 0 and fp > 0:
                            top16_cos.append(float((ksp_map[n]["P"] * ksp_map[n]["K"]).sum().item()) / (fp * fk))

                    pre_FP = math.sqrt(pre_FP_sq)
                    pre_FS = math.sqrt(pre_FS_sq)
                    post_FP = math.sqrt(post_FP_sq)
                    post_FS = math.sqrt(post_FS_sq)
                    realized_ratio = post_FP / max(post_FS, 1e-30)
                    fork_rec = {
                        "step": step_idx,
                        "J_P": probe_P["J"],
                        "J_S": probe_S["J"],
                        "delta_J_P_minus_S_pp": (probe_P["J"] - probe_S["J"]) * 100.0,
                        "pre_sr_F_P": pre_FP,
                        "pre_sr_F_S": pre_FS,
                        "post_sr_F_P": post_FP,
                        "post_sr_F_S": post_FS,
                        "realized_F_ratio_P_over_S": realized_ratio,
                        "realized_ratio_in_095_105": 0.95 <= realized_ratio <= 1.05,
                        "top16_max_P_op": max(top16_p_ops) if top16_p_ops else 0.0,
                        "top16_max_K_op": max(top16_k_ops) if top16_k_ops else 0.0,
                        "top16_mean_cos_PK": float(np.mean(top16_cos)) if top16_cos else None,
                        "active_blocks": len(active_G),
                        "expert_load_total": sum(sum(r) for r in load_rec.counts),
                    }
                    fork_logs.append(fork_rec)
                    print(
                        f"  [FORK s={seed} step={step_idx:2d}] J(P')-J(S')={fork_rec['delta_J_P_minus_S_pp']:+.4f} pp | "
                        f"realized F(P)/F(S)={realized_ratio:.4f} | max_op(P)={fork_rec['top16_max_P_op']:.5f}",
                        flush=True,
                    )

                # Apply live arm update with coordinate-keyed BF16_SR
                pre_F_sq = 0.0
                post_F_sq = 0.0
                with torch.no_grad():
                    for n in active_G:
                        D_live = ksp_map[n][arm] if do_fork else ksp_map[n]["D"]
                        pre_F_sq += float((D_live * D_live).sum().item())
                        w_old = trainable[n].detach()
                        w_new = sr_bf16_write(w_old, D_live, seed=seed, step=step_idx, tensor_name=n, lr=LR)
                        delta_real = (w_old.float() - w_new.float()) / LR
                        post_F_sq += float((delta_real * delta_real).sum().item())
                        trainable[n].data.copy_(w_new)

                step_s = time.perf_counter() - ts0
                step_logs.append(
                    {
                        "step": step_idx,
                        "loss": lmet["loss"],
                        "J_batch": lmet["J_batch"],
                        "mixed_prompts": lmet["mixed_prompts"],
                        "grad_norm": gn,
                        "active_blocks": len(active_G),
                        "zero_g_skips": zero_g_skips,
                        "g_cancel_skips": g_cancel_skips,
                        "pre_sr_F": math.sqrt(pre_F_sq),
                        "post_sr_F": math.sqrt(post_F_sq),
                        "step_seconds": round(step_s, 4),
                    }
                )

                # Live projection gate after first 4 K updates of Seed 5711
                if (not projection_checked) and seed == SEEDS[0] and arm == "K":
                    first4_times.append(step_s)
                    if step_idx == 4:
                        mean_step_s = float(np.mean(first4_times))
                        peak_now = (torch.cuda.max_memory_allocated() / (1024**3)) if use_autocast else 0.0
                        proj_wall_s = (
                            (time.perf_counter() - t_session_start)
                            + 432 * mean_step_s * 1.25  # conservative 1.25x for S/P 2-branch overhead + forks
                            + 10 * base_eval_s
                            + 300.0
                        )
                        proj_cu = (proj_wall_s / 3600.0) * burn_rate_cu_hr
                        run_meta["live_projection"] = {
                            "mean_k_step_s": round(mean_step_s, 4),
                            "base_eval_s": round(base_eval_s, 3),
                            "peak_vram_gib_at_step4": round(peak_now, 3),
                            "projected_wall_s": round(proj_wall_s, 1),
                            "projected_cu": round(proj_cu, 3),
                            "burn_rate_cu_hr_used": burn_rate_cu_hr,
                            "caps": {"vram_gib": HARD_VRAM_GIB, "cu": HARD_CU_CAP, "wall_s": HARD_WALL_SECONDS},
                        }
                        print(
                            f"[S57-PROJ] step_s={mean_step_s:.3f}s, eval_s={base_eval_s:.2f}s, "
                            f"peak={peak_now:.2f} GiB, proj_wall={proj_wall_s/60:.1f} min, proj_CU={proj_cu:.2f}",
                            flush=True,
                        )
                        if peak_now > HARD_VRAM_GIB or proj_wall_s > HARD_WALL_SECONDS or proj_cu > HARD_CU_CAP:
                            run_meta["status"] = "ABORTED_CAP"
                            save_manifest(out_dir, run_meta)
                            raise RuntimeError(
                                f"Projection exceeded cap: peak={peak_now:.2f} GiB, wall={proj_wall_s:.0f}s, CU={proj_cu:.2f}"
                            )
                        projection_checked = True

            # End-of-arm step-48 evaluation (no checkpoint selection!)
            train_s = time.perf_counter() - t_arm0
            te0 = time.perf_counter()
            final_res = score_prompts_exact_J(
                lm, final_prompts, pad_id, device, batch_size=eval_batch_size, use_autocast=use_autocast
            )
            probe_res = score_prompts_exact_J(
                lm, gpu_probe_prompts, pad_id, device, batch_size=eval_batch_size, use_autocast=use_autocast
            )
            ret_bpb = compute_retention_bpb(
                lm, retention_items, pad_id, device, batch_size=32, use_autocast=use_autocast
            )
            eval_s = time.perf_counter() - te0
            frozen_after = frozen_all_sha256(lm, trainable_set)
            if frozen_after != frozen_sha_0:
                raise RuntimeError(f"Frozen parameter/buffer hash changed on {arm_key}!")
            peak_gib = (torch.cuda.max_memory_allocated() / (1024**3)) if use_autocast else 0.0

            rep = {
                "status": "COMPLETE",
                "signature": signature,
                "seed": seed,
                "arm": arm,
                "arm_order": list(arm_order),
                "n_updates": n_updates,
                "final_J": final_res["J"],
                "final_legal_mass": final_res["legal_mass"],
                "final_greedy_acc": final_res["greedy_acc"],
                "final_quartet_J": quartet_means_from_prompts(final_res["per_prompt_p"], len(final_prompts) // 16)
                if not preflight
                else [],
                "gpu_probe_J": probe_res["J"],
                "retention_bpb": ret_bpb,
                "frozen_sha256_pass": frozen_after == frozen_sha_0,
                "peak_vram_gib": round(peak_gib, 4),
                "train_seconds": round(train_s, 3),
                "eval_seconds": round(eval_s, 3),
                "mean_step_seconds": round(float(np.mean([x["step_seconds"] for x in step_logs])), 4),
                "forks": fork_logs,
                "steps": step_logs,
            }
            arm_reports[arm_key] = rep
            if not preflight:
                write_json_atomic(arm_path, rep)
                run_meta["completed_arms"] = sorted(arm_reports.keys())
                save_manifest(out_dir, run_meta)

            print(
                f"[S57] DONE {arm_key}: final_J={rep['final_J']*100:.3f}%, probe_J={rep['gpu_probe_J']*100:.3f}%, "
                f"ret_bpb={ret_bpb:.4f}, train={train_s:.1f}s, eval={eval_s:.1f}s, peak={peak_gib:.2f} GiB",
                flush=True,
            )

    if not preflight:
        boot = run_paired_bootstrap(arm_reports)
        run_meta["bootstrap"] = boot
        run_meta["status"] = "DONE"
        run_meta["total_wall_seconds"] = round(time.perf_counter() - t_session_start, 2)
        save_manifest(out_dir, run_meta)
        print(
            f"[S57] SUITE COMPLETE: K={boot['pooled_J_pct']['K']:.3f}%, S={boot['pooled_J_pct']['S']:.3f}%, "
            f"P={boot['pooled_J_pct']['P']:.3f}% | "
            f"P-K={boot['P_minus_K']['mean_pp']:+.3f} pp [{boot['P_minus_K']['ci95_lo_pp']:+.3f}, {boot['P_minus_K']['ci95_hi_pp']:+.3f}] | "
            f"P-S={boot['P_minus_S']['mean_pp']:+.3f} pp [{boot['P_minus_S']['ci95_lo_pp']:+.3f}, {boot['P_minus_S']['ci95_hi_pp']:+.3f}]",
            flush=True,
        )
    return run_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Study 57 Natural Pion DR2 runner")
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--tok", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--burn-rate-cu-hr", type=float, default=6.0)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()

    if args.preflight:
        run_study(
            repo=args.repo,
            adapter=args.adapter,
            ckpt=args.ckpt,
            tok=args.tok,
            out_dir=args.out_dir,
            device="cpu",
            n_updates=2,
            seeds=(5711,),
            eval_batch_size=16,
            preflight=True,
        )
    else:
        run_study(
            repo=args.repo,
            adapter=args.adapter,
            ckpt=args.ckpt,
            tok=args.tok,
            out_dir=args.out_dir,
            device=args.device,
            burn_rate_cu_hr=args.burn_rate_cu_hr,
            eval_batch_size=args.eval_batch_size,
            preflight=False,
        )


if __name__ == "__main__":
    main()
