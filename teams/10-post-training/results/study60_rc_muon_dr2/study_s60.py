"""Study 60 GPU Runner: Submodule Data-Clocked RC-Muon vs Static Controls under Zero-Master BF16_SR on Native DR2.

Executes 4 seeds (6011..6014) x 6 arms (C_rc, C_clock, C_lr_only, B0, B1, B2) = 24 fits (64 steps each)
and 25 evaluations (Base + 24 trained endpoints) on native dryrun2-1234 (100% Muon-only, zero AdamW,
zero-master BF16_SR #2349, dropout=0, wd=0, constant lr=0.001).

Strictly follows the Study 60 locked design:
- Dynamic arms (C_rc, C_clock, C_lr_only, B0) run BEFORE static replays (B1 matched to C_rc, B2 matched to C_clock).
- Enforces <=1% relative L1 paired sum-vector veto on B1 vs C_rc (q and mu) and B2 vs C_clock (q).
- Runs GPU BF16_SR same-word parity check against CPU before Fit #1.
- Projects total wall time after Fit #1 and aborts cleanly on deadline overrun risk (<=45 min cap).
- Computes exact paired bootstrap (20,000 replicates, PCG64 seed 60, percentile 95% CIs) and conjunctive gates.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from data_s60 import (
    EXPECTED_CKPT_SHA256,
    EXPECTED_TOK_SHA256,
    SEEDS,
    STEPS_PER_FIT,
    DriftRow,
    RouteCaptureHooks,
    SftRow,
    build_study60_data,
    collate_sft_batch,
    compute_causal_exposure_counts,
    compute_fixed_mref,
    sha256_file,
)
from rc_muon_s60 import (
    LR,
    Study60MuonOptimizer,
    frozen_all_sha256,
    fused_philox_sr_bf16,
    philox_key_u32_s60,
    prepare_dr2_study60_model,
    sr_bf16_from_u16_s60,
)

# Run dynamic arms in rotated orders across seeds, then B1 (from C_rc) and B2 (from C_clock)
DYNAMIC_ORDERS: dict[int, tuple[str, ...]] = {
    6011: ("B0", "C_clock", "C_lr_only", "C_rc"),
    6012: ("C_clock", "C_lr_only", "C_rc", "B0"),
    6013: ("C_lr_only", "C_rc", "B0", "C_clock"),
    6014: ("C_rc", "B0", "C_clock", "C_lr_only"),
}
ALL_ARMS: tuple[str, ...] = ("B0", "C_clock", "C_lr_only", "C_rc", "B1", "B2")
TELEMETRY_STEPS = {1, 8, 32, 64}
BOOTSTRAP_SEED = 60
BOOTSTRAP_REPS = 20_000


def log(msg: str) -> None:
    print(f"[S60] {msg}", flush=True)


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
        "teams/05-architecture",
    ):
        p = str(repo_dir / rel)
        if p not in sys.path:
            sys.path.insert(0, p)
    import team5_adapter as ta

    return ta.build(adapter_yaml, device=device).require_bundle()


def verify_gpu_sr_parity(device: torch.device) -> None:
    """Veto 4 GPU requirement: exact same-word BF16_SR parity between CPU and GPU before Fit #1."""
    if device.type != "cuda":
        return
    u16_cpu = torch.arange(65536, dtype=torch.int32)
    u16_gpu = u16_cpu.to(device)
    fixtures = [
        1.0 + 0.25 * (2.0**-7),
        1.0 - 0.25 * (2.0**-8),
        -1.0 - 0.75 * (2.0**-7),
        -1.0 + 0.75 * (2.0**-8),
        0.125 + 0.5 * (2.0**-10),
        -0.5,
    ]
    for val in fixtures:
        v_cpu = torch.full((65536,), val, dtype=torch.float32)
        v_gpu = v_cpu.to(device)
        out_cpu = sr_bf16_from_u16_s60(v_cpu, u16_cpu).view(torch.int16)
        out_gpu = sr_bf16_from_u16_s60(v_gpu, u16_gpu).cpu().view(torch.int16)
        if not torch.equal(out_cpu, out_gpu):
            raise RuntimeError(f"GPU/CPU BF16_SR parity mismatch on fixture {val}")

    # Also verify fused Triton Philox4x32-10 + BF16_SR matches CPU reference bit-for-bit!
    g_rng = torch.Generator().manual_seed(6004)
    v_rand = torch.randn((8, 64, 64), generator=g_rng, dtype=torch.float32) * 0.5
    v_rand[0, 0, :6] = torch.tensor(fixtures, dtype=torch.float32)
    keys = [philox_key_u32_s60(6011, i) for i in range(8)]
    k0_c = torch.tensor([k[0] for k in keys], dtype=torch.int64)
    k1_c = torch.tensor([k[1] for k in keys], dtype=torch.int64)
    for test_step in (1, 17):
        ref_cpu = fused_philox_sr_bf16(v_rand, k0_c, k1_c, step=test_step).view(torch.int16)
        got_gpu = fused_philox_sr_bf16(v_rand.to(device), k0_c.to(device), k1_c.to(device), step=test_step).cpu().view(torch.int16)
        if not torch.equal(ref_cpu, got_gpu):
            diff = int((ref_cpu != got_gpu).sum().item())
            raise RuntimeError(f"GPU fused Triton Philox+SR mismatch at step={test_step} vs CPU ref: {diff} words differ")
    log("GPU/CPU BF16_SR + fused Triton Philox same-word parity PASSED (6x65536 + 2x8x64x64)")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def evaluate_study60(
    lm: Any,
    test_rows: list[SftRow],
    drift_rows: list[DriftRow],
    device: torch.device,
    *,
    eval_mb: int = 16,
    base_drift_hiddens: list[torch.Tensor] | None = None,
    base_test_routes: list[torch.Tensor] | None = None,
) -> tuple[dict[str, Any], list[torch.Tensor] | None, list[torch.Tensor]]:
    """Evaluate answer-only test NLL (L), Indic drift NLL (D), full-vocab KL(Base||arm) (K), and route change."""
    _sync(device)
    t0 = time.perf_counter()
    lm.eval()
    dev_type = "cuda" if device.type == "cuda" else "cpu"

    hooks = RouteCaptureHooks(lm)

    # 1. Test set: answer tokens only, FP32 logits, FP64 sums, equal-source mean L = 0.5*L_code + 0.5*L_math.
    test_nll_sum_per_row: list[float] = []
    test_tok_cnt_per_row: list[int] = []
    test_source_per_row: list[str] = [r.source for r in test_rows]
    captured_test_routes: list[torch.Tensor] = []

    for start in range(0, len(test_rows), eval_mb):
        chunk = test_rows[start : start + eval_mb]
        inp, tgt, valid, s_mask, _p_mask = collate_sft_batch(chunk, device)
        hooks.clear()
        with torch.autocast(device_type=dev_type, dtype=torch.bfloat16):
            h = lm.hidden(inp, valid)
        # Capture routes on supervised answer positions for route-change check
        ch_list = hooks.get_choices()  # list of [B, L, K]
        # Stack layers -> [n_blocks, B, L, K], index by s_mask -> [n_blocks, n_s, K]
        s_routes = torch.stack([c[s_mask] for c in ch_list], dim=0).cpu()
        captured_test_routes.append(s_routes)

        # Compute FP32 logits only on S positions, then scatter back per row in FP64
        s_idx = s_mask.nonzero(as_tuple=False)
        h_s = h[s_idx[:, 0], s_idx[:, 1], :].float()
        tgt_s = tgt[s_idx[:, 0], s_idx[:, 1]]
        logits_s = lm.head(h_s).float()
        nll_s = F.cross_entropy(logits_s, tgt_s, reduction="none").double().cpu()
        row_ids = s_idx[:, 0].cpu()
        for bi in range(len(chunk)):
            m_b = row_ids == bi
            cnt_b = int(m_b.sum().item())
            sum_b = float(nll_s[m_b].sum().item())
            test_nll_sum_per_row.append(sum_b)
            test_tok_cnt_per_row.append(cnt_b)

    hooks.remove()

    route_change_frac = 0.0
    if base_test_routes is not None:
        diffs = 0
        total = 0
        for a_r, b_r in zip(captured_test_routes, base_test_routes):
            diffs += int((a_r != b_r).sum().item())
            total += int(a_r.numel())
        route_change_frac = float(diffs) / float(max(1, total))

    total_test_nll = float(sum(test_nll_sum_per_row))
    total_test_toks = int(sum(test_tok_cnt_per_row))
    code_sum = sum(s for s, src in zip(test_nll_sum_per_row, test_source_per_row) if src == "code")
    code_cnt = sum(c for c, src in zip(test_tok_cnt_per_row, test_source_per_row) if src == "code")
    math_sum = sum(s for s, src in zip(test_nll_sum_per_row, test_source_per_row) if src == "math")
    math_cnt = sum(c for c, src in zip(test_tok_cnt_per_row, test_source_per_row) if src == "math")
    test_code_nll = float(code_sum) / float(max(1, code_cnt))
    test_math_nll = float(math_sum) / float(max(1, math_cnt))
    test_token_nll = 0.5 * (test_code_nll + test_math_nll)

    # 2. Drift set (256 Indic passages, all non-padding next-token positions): D and full-vocab KL(Base||arm)
    drift_nll_sum_per_row: list[float] = []
    drift_kl_sum_per_row: list[float] = []
    drift_tok_cnt_per_row: list[int] = []
    saved_hiddens: list[torch.Tensor] = []

    for start in range(0, len(drift_rows), eval_mb):
        chunk = drift_rows[start : start + eval_mb]
        bsz = len(chunk)
        max_l = max(r.n_tokens - 1 for r in chunk)
        inp = torch.zeros((bsz, max_l), dtype=torch.long)
        tgt = torch.full((bsz, max_l), -100, dtype=torch.long)
        valid = torch.zeros((bsz, max_l), dtype=torch.bool)
        for bi, r in enumerate(chunk):
            sl = r.n_tokens - 1
            inp[bi, :sl] = torch.tensor(r.input_ids[:-1], dtype=torch.long)
            tgt[bi, :sl] = torch.tensor(r.input_ids[1:], dtype=torch.long)
            valid[bi, :sl] = True
        inp = inp.to(device)
        tgt = tgt.to(device)
        valid = valid.to(device)

        with torch.autocast(device_type=dev_type, dtype=torch.bfloat16):
            h = lm.hidden(inp, valid)

        v_idx = valid.nonzero(as_tuple=False)
        h_v = h[v_idx[:, 0], v_idx[:, 1], :].float()
        tgt_v = tgt[v_idx[:, 0], v_idx[:, 1]]
        row_ids = v_idx[:, 0].cpu()

        if base_drift_hiddens is None:
            saved_hiddens.append(h_v.detach().to(torch.bfloat16).cpu())
            # Chunk head evaluation to keep logit VRAM bounded (<1 GiB)
            nll_chunks: list[torch.Tensor] = []
            for p0 in range(0, h_v.shape[0], 512):
                p1 = min(h_v.shape[0], p0 + 512)
                lg = lm.head(h_v[p0:p1]).float()
                nll_chunks.append(F.cross_entropy(lg, tgt_v[p0:p1], reduction="none").double().cpu())
            nll_v = torch.cat(nll_chunks, dim=0)
            kl_v = torch.zeros_like(nll_v)
        else:
            hb_v = base_drift_hiddens[start // eval_mb].to(device=device, dtype=torch.float32)
            nll_chunks = []
            kl_chunks: list[torch.Tensor] = []
            for p0 in range(0, h_v.shape[0], 512):
                p1 = min(h_v.shape[0], p0 + 512)
                lg_arm = lm.head(h_v[p0:p1]).float()
                logp_arm = F.log_softmax(lg_arm, dim=-1)
                nll_c = -logp_arm.gather(-1, tgt_v[p0:p1].unsqueeze(-1)).squeeze(-1)
                lg_base = lm.head(hb_v[p0:p1]).float()
                logp_base = F.log_softmax(lg_base, dim=-1)
                p_base = logp_base.exp()
                kl_c = (p_base * (logp_base - logp_arm)).sum(dim=-1).clamp_min(0.0)
                nll_chunks.append(nll_c.double().cpu())
                kl_chunks.append(kl_c.double().cpu())
            nll_v = torch.cat(nll_chunks, dim=0)
            kl_v = torch.cat(kl_chunks, dim=0)

        for bi in range(bsz):
            m_b = row_ids == bi
            drift_tok_cnt_per_row.append(int(m_b.sum().item()))
            drift_nll_sum_per_row.append(float(nll_v[m_b].sum().item()))
            drift_kl_sum_per_row.append(float(kl_v[m_b].sum().item()))

    _sync(device)
    eval_s = time.perf_counter() - t0
    tot_d_toks = int(sum(drift_tok_cnt_per_row))
    drift_token_nll = float(sum(drift_nll_sum_per_row)) / float(max(1, tot_d_toks))
    drift_token_kl = float(sum(drift_kl_sum_per_row)) / float(max(1, tot_d_toks))

    res = {
        "eval_seconds": round(eval_s, 3),
        "test_token_nll": test_token_nll,
        "test_code_nll": test_code_nll,
        "test_math_nll": test_math_nll,
        "test_total_tokens": total_test_toks,
        "drift_token_nll": drift_token_nll,
        "drift_token_kl": drift_token_kl,
        "drift_total_tokens": tot_d_toks,
        "route_change_frac_vs_base": route_change_frac,
        "test_nll_sum_per_row": test_nll_sum_per_row,
        "test_tok_cnt_per_row": test_tok_cnt_per_row,
        "test_source_per_row": test_source_per_row,
        "drift_nll_sum_per_row": drift_nll_sum_per_row,
        "drift_kl_sum_per_row": drift_kl_sum_per_row,
        "drift_tok_cnt_per_row": drift_tok_cnt_per_row,
    }
    return res, (saved_hiddens if base_drift_hiddens is None else None), captured_test_routes


def _relative_l1_diff(a: dict[str, float], b: dict[str, float]) -> float:
    num = sum(abs(a[k] - b[k]) for k in a)
    den = sum(abs(b[k]) for k in a)
    return num / max(1e-12, den)


def compute_study60_bootstrap(
    evals: dict[str, dict[str, Any]],
    fits: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Exact PCG64(60) 20,000-rep percentile 95% CI bootstrap (stratified equal-source test L + drift D, K)."""
    t_cnt = np.asarray(evals["base"]["test_tok_cnt_per_row"], dtype=np.float64)
    t_src = evals["base"]["test_source_per_row"]
    code_idx_all = np.asarray([i for i, s in enumerate(t_src) if s == "code"], dtype=np.int64)
    math_idx_all = np.asarray([i for i, s in enumerate(t_src) if s == "math"], dtype=np.int64)
    n_code = len(code_idx_all)
    n_math = len(math_idx_all)
    n_drift = len(evals["base"]["drift_tok_cnt_per_row"])
    d_cnt = np.asarray(evals["base"]["drift_tok_cnt_per_row"], dtype=np.float64)

    L_sum: dict[tuple[int, str], np.ndarray] = {}
    D_sum: dict[tuple[int, str], np.ndarray] = {}
    K_sum: dict[tuple[int, str], np.ndarray] = {}
    for sd in SEEDS:
        for arm in ALL_ARMS:
            ev = evals[f"{sd}_{arm}"]
            L_sum[(sd, arm)] = np.asarray(ev["test_nll_sum_per_row"], dtype=np.float64)
            D_sum[(sd, arm)] = np.asarray(ev["drift_nll_sum_per_row"], dtype=np.float64)
            K_sum[(sd, arm)] = np.asarray(ev["drift_kl_sum_per_row"], dtype=np.float64)

    L_pool_sum = {a: np.mean([L_sum[(sd, a)] for sd in SEEDS], axis=0) for a in ALL_ARMS}
    D_pool_sum = {a: np.mean([D_sum[(sd, a)] for sd in SEEDS], axis=0) for a in ALL_ARMS}
    K_pool_sum = {a: np.mean([K_sum[(sd, a)] for sd in SEEDS], axis=0) for a in ALL_ARMS}

    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    idx_code = rng.integers(0, n_code, size=(BOOTSTRAP_REPS, n_code))
    idx_math = rng.integers(0, n_math, size=(BOOTSTRAP_REPS, n_math))
    idx_drift = rng.integers(0, n_drift, size=(BOOTSTRAP_REPS, n_drift))

    c_cnt = t_cnt[code_idx_all]
    m_cnt = t_cnt[math_idx_all]

    def eq_source_L(sum_vec: np.ndarray) -> float:
        return 0.5 * (
            float(sum_vec[code_idx_all].sum() / c_cnt.sum())
            + float(sum_vec[math_idx_all].sum() / m_cnt.sum())
        )

    def eq_source_boot_ci(diff_sum_vec: np.ndarray) -> tuple[float, float, float]:
        point = eq_source_L(diff_sum_vec)
        dc = diff_sum_vec[code_idx_all]
        dm = diff_sum_vec[math_idx_all]
        vc = dc[idx_code].sum(axis=1) / c_cnt[idx_code].sum(axis=1)
        vm = dm[idx_math].sum(axis=1) / m_cnt[idx_math].sum(axis=1)
        vals = 0.5 * (vc + vm)
        lo, hi = np.percentile(vals, [2.5, 97.5], method="linear")
        return point, float(lo), float(hi)

    def ratio_boot_ci(diff_sum_vec: np.ndarray, cnt_vec: np.ndarray, idx: np.ndarray) -> tuple[float, float, float]:
        point = float(diff_sum_vec.sum() / cnt_vec.sum())
        vals = diff_sum_vec[idx].sum(axis=1) / cnt_vec[idx].sum(axis=1)
        lo, hi = np.percentile(vals, [2.5, 97.5], method="linear")
        return point, float(lo), float(hi)

    arm_means = {}
    for arm in ALL_ARMS:
        arm_means[arm] = {
            "L_mean": eq_source_L(L_pool_sum[arm]),
            "L_code_mean": float(L_pool_sum[arm][code_idx_all].sum() / c_cnt.sum()),
            "L_math_mean": float(L_pool_sum[arm][math_idx_all].sum() / m_cnt.sum()),
            "D_mean": float(D_pool_sum[arm].sum() / d_cnt.sum()),
            "K_mean": float(K_pool_sum[arm].sum() / d_cnt.sum()),
            "L_by_seed": {str(sd): eq_source_L(L_sum[(sd, arm)]) for sd in SEEDS},
            "D_by_seed": {str(sd): float(D_sum[(sd, arm)].sum() / d_cnt.sum()) for sd in SEEDS},
            "K_by_seed": {str(sd): float(K_sum[(sd, arm)].sum() / d_cnt.sum()) for sd in SEEDS},
        }

    pairs = [
        ("C_clock", "B0"),
        ("C_clock", "B1"),
        ("C_clock", "B2"),
        ("C_rc", "B0"),
        ("C_rc", "B1"),
        ("C_rc", "B2"),
        ("C_rc", "C_lr_only"),
        ("C_rc", "C_clock"),
        ("C_lr_only", "B0"),
        ("B1", "B0"),
        ("B2", "B0"),
    ]
    contrasts: dict[str, Any] = {}
    for cand, rival in pairs:
        l_pt, l_lo, l_hi = eq_source_boot_ci(L_pool_sum[cand] - L_pool_sum[rival])
        d_pt, d_lo, d_hi = ratio_boot_ci(D_pool_sum[cand] - D_pool_sum[rival], d_cnt, idx_drift)
        k_pt, k_lo, k_hi = ratio_boot_ci(K_pool_sum[cand] - K_pool_sum[rival], d_cnt, idx_drift)
        l_seeds = {str(sd): eq_source_L(L_sum[(sd, cand)] - L_sum[(sd, rival)]) for sd in SEEDS}
        d_seeds = {str(sd): float((D_sum[(sd, cand)] - D_sum[(sd, rival)]).sum() / d_cnt.sum()) for sd in SEEDS}
        k_seeds = {str(sd): float((K_sum[(sd, cand)] - K_sum[(sd, rival)]).sum() / d_cnt.sum()) for sd in SEEDS}
        contrasts[f"{cand}_minus_{rival}"] = {
            "L": {"mean": l_pt, "ci95_lo": l_lo, "ci95_hi": l_hi, "by_seed": l_seeds},
            "D": {"mean": d_pt, "ci95_lo": d_lo, "ci95_hi": d_hi, "by_seed": d_seeds},
            "K": {"mean": k_pt, "ci95_lo": k_lo, "ci95_hi": k_hi, "by_seed": k_seeds},
        }

    def check_candidate(cand: str, rivals: list[str]) -> dict[str, Any]:
        time_ratios = [fits[f"{sd}_{cand}"]["fit_seconds"] / max(fits[f"{sd}_B0"]["fit_seconds"], 1e-9) for sd in SEEDS]
        vram_diffs = [fits[f"{sd}_{cand}"]["peak_allocated_gib"] - fits[f"{sd}_B0"]["peak_allocated_gib"] for sd in SEEDS]
        med_time = float(np.median(time_ratios))
        max_vram_inc = float(np.max(vram_diffs))
        c_b0 = contrasts[f"{cand}_minus_B0"]
        gates: dict[str, bool] = {
            "mean_L_gain_vs_B0_ge_0p005": (-c_b0["L"]["mean"]) >= 0.005,
            "median_time_le_1p10_B0": med_time <= 1.10,
            "max_peak_alloc_le_B0_plus_0p20": max_vram_inc <= 0.20,
            "all_finite_and_frozen_ok": all(
                fits[f"{sd}_{cand}"]["frozen_ok"] and fits[f"{sd}_{cand}"]["aborted_reason"] is None for sd in SEEDS
            ),
        }
        for riv in rivals:
            c = contrasts[f"{cand}_minus_{riv}"]
            gates[f"vs_{riv}_L_neg_4of4"] = all(v < 0.0 for v in c["L"]["by_seed"].values())
            gates[f"vs_{riv}_L_ub_lt_0"] = c["L"]["ci95_hi"] < 0.0
            gates[f"vs_{riv}_K_neg_4of4"] = all(v < 0.0 for v in c["K"]["by_seed"].values())
            gates[f"vs_{riv}_K_ub_lt_0"] = c["K"]["ci95_hi"] < 0.0
            gates[f"vs_{riv}_D_ub_le_0p005"] = c["D"]["ci95_hi"] <= 0.005
        return {
            "pass": all(gates.values()),
            "median_time_ratio_vs_B0": med_time,
            "max_alloc_diff_vs_B0_gib": max_vram_inc,
            "gates": gates,
        }

    gate_clock = check_candidate("C_clock", ["B0", "B1", "B2"])
    gate_rc = check_candidate("C_rc", ["B0", "B1", "B2", "C_lr_only"])

    winner = "B0"
    if gate_clock["pass"]:
        winner = "C_clock"
    elif gate_rc["pass"]:
        winner = "C_rc"

    return {
        "arm_means": arm_means,
        "contrasts": contrasts,
        "promotion_checks": {"C_clock": gate_clock, "C_rc": gate_rc},
        "promote": winner != "B0",
        "winner": winner,
    }


def run_study60(args: argparse.Namespace) -> int:
    t_job0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    dev_type = "cuda" if device.type == "cuda" else "cpu"

    log(f"Starting Study 60 on device={device} torch={torch.__version__}")
    verify_gpu_sr_parity(device)

    ckpt_path = Path(args.ckpt)
    tok_path = Path(args.tok)
    a4_path = Path(args.a4)
    math_path = Path(args.math)
    heldout_path = Path(args.heldout)
    heldout_src_path = Path(args.heldout_sources)
    ckpt_sha = sha256_file(ckpt_path)
    tok_sha = sha256_file(tok_path)
    if ckpt_sha != EXPECTED_CKPT_SHA256:
        raise RuntimeError(f"Checkpoint SHA mismatch: {ckpt_sha} != {EXPECTED_CKPT_SHA256}")
    if tok_sha != EXPECTED_TOK_SHA256:
        raise RuntimeError(f"Tokenizer SHA mismatch: {tok_sha} != {EXPECTED_TOK_SHA256}")

    data = build_study60_data(a4_path, math_path, heldout_path, heldout_src_path, tok_path)
    bundle = load_dr2_bundle(Path(args.repo), Path(args.adapter), str(device))
    lm = bundle.model
    trainables, _frozen = prepare_dr2_study60_model(lm)
    trainable_names = [n for n, _ in trainables]
    assert len(trainable_names) == 416, f"Expected 416 trainables, got {len(trainable_names)}"

    expected_frozen_sha = frozen_all_sha256(lm)
    # Save exact base BF16 weights on CPU for instant clean reset between fits
    base_weights_cpu = {n: p.detach().cpu().clone() for n, p in trainables}
    mref = compute_fixed_mref(lm, data["schedules"], trainable_names, device)

    code_hashes = {
        fn: sha256_file(HERE / fn)
        for fn in ("data_s60.py", "rc_muon_s60.py", "study_s60.py", "verify_s60.py")
        if (HERE / fn).exists()
    }
    log(
        f"Loaded native DR2 | trainables={len(trainable_names)} frozen_sha={expected_frozen_sha[:12]} "
        f"| train={len(data['train'])} test={len(data['test'])} drift={len(data['drift'])}"
    )

    # Base evaluation
    base_eval, base_drift_hiddens, base_test_routes = evaluate_study60(
        lm, data["test"], data["drift"], device, eval_mb=args.eval_mb
    )
    evals: dict[str, dict[str, Any]] = {"base": base_eval}
    atomic_write_json(out_dir / "eval_base.json", base_eval)
    write_sha256sums(out_dir)
    log(
        f"Base eval done in {base_eval['eval_seconds']:.2f}s | "
        f"test_nll={base_eval['test_token_nll']:.5f} drift_nll={base_eval['drift_token_nll']:.5f}"
    )

    fits: dict[str, dict[str, Any]] = {}
    replay_audit: dict[str, Any] = {}
    aborted_reason: str | None = None
    first_fit_seconds: float | None = None

    hooks = RouteCaptureHooks(lm)

    for seed in SEEDS:
        if aborted_reason is not None:
            break
        seed_schedule = data["schedules"][seed]
        # Dynamic arms first, then static replays B1 (matched to C_rc) and B2 (matched to C_clock)
        arm_order = list(DYNAMIC_ORDERS[seed]) + ["B1", "B2"]
        dynamic_exports: dict[str, dict[str, Any]] = {}

        for arm in arm_order:
            run_key = f"{seed}_{arm}"
            # Check deadline before starting next fit
            if args.deadline > 0 and time.time() > args.deadline:
                aborted_reason = f"deadline_exceeded_before_{run_key}"
                log(f"ABORT: {aborted_reason}")
                break

            # Reset all 416 trainable weights to exact base BF16 state
            with torch.no_grad():
                for n, p in trainables:
                    p.data.copy_(base_weights_cpu[n].to(device))
            lm.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)

            static_q = None
            static_mu = None
            if arm == "B1":
                static_q = dynamic_exports["C_rc"]["mean_d"]
                static_mu = dynamic_exports["C_rc"]["mean_sqrt_d"]
            elif arm == "B2":
                static_q = dynamic_exports["C_clock"]["mean_d"]
                static_mu = None

            opt = Study60MuonOptimizer(
                trainables,
                arm=arm,
                seed=seed,
                mref=mref,
                lr=LR,
                static_q=static_q,
                static_mu=static_mu,
            )

            _sync(device)
            t_fit0 = time.perf_counter()
            loss_trace: list[float] = []
            telemetry: list[dict[str, Any]] = []
            fit_err: str | None = None

            for step_idx in range(args.steps):
                step_num = step_idx + 1
                step_rows = seed_schedule[step_idx]
                inp, tgt, valid, s_mask, p_mask = collate_sft_batch(step_rows, device)

                lm.zero_grad(set_to_none=True)
                hooks.clear()
                with torch.autocast(device_type=dev_type, dtype=torch.bfloat16):
                    h = lm.hidden(inp, valid)
                s_idx = s_mask.nonzero(as_tuple=False)
                h_s = h[s_idx[:, 0], s_idx[:, 1], :].float()
                tgt_s = tgt[s_idx[:, 0], s_idx[:, 1]]
                logits_s = lm.head(h_s).float()
                loss = F.cross_entropy(logits_s, tgt_s, reduction="mean")
                if not bool(torch.isfinite(loss).item()):
                    fit_err = f"nonfinite_loss_step_{step_num}"
                    break
                loss.backward()

                choices = hooks.get_choices()
                exp_counts = compute_causal_exposure_counts(lm, inp, valid, s_mask, p_mask, trainable_names, choices)
                want_tel = step_num in TELEMETRY_STEPS
                tel = opt.step(exp_counts, collect_telemetry=want_tel)
                lv = float(loss.detach().item())
                loss_trace.append(lv)
                if want_tel:
                    tel["step"] = step_num
                    tel["train_loss"] = lv
                    telemetry.append(tel)

            _sync(device)
            fit_s = time.perf_counter() - t_fit0
            alloc_gib = float(torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
            resv_gib = float(torch.cuda.max_memory_reserved(device) / (1024**3)) if device.type == "cuda" else 0.0
            frozen_ok = frozen_all_sha256(lm) == expected_frozen_sha

            if fit_err is not None or not frozen_ok:
                aborted_reason = fit_err or f"frozen_hash_changed_{run_key}"
                log(f"ABORT: {aborted_reason}")
                break

            exp_replay = opt.export_replay_means()
            if arm in ("C_rc", "C_clock"):
                dynamic_exports[arm] = exp_replay

            # Paired sum-vector <=1% relative L1 veto for B1 vs C_rc and B2 vs C_clock
            replay_check = None
            if arm == "B1":
                q_err = _relative_l1_diff(exp_replay["q_sum"], dynamic_exports["C_rc"]["q_sum"])
                mu_err = _relative_l1_diff(exp_replay["mu_sum"], dynamic_exports["C_rc"]["mu_sum"])
                replay_check = {"q_rel_l1": q_err, "mu_rel_l1": mu_err, "pass": (q_err <= 0.01 and mu_err <= 0.01)}
                replay_audit[f"{seed}_B1_vs_C_rc"] = replay_check
                if not replay_check["pass"]:
                    aborted_reason = f"replay_sum_veto_failed_{seed}_B1(q={q_err:.4f},mu={mu_err:.4f})"
            elif arm == "B2":
                q_err = _relative_l1_diff(exp_replay["q_sum"], dynamic_exports["C_clock"]["q_sum"])
                replay_check = {"q_rel_l1": q_err, "pass": q_err <= 0.01}
                replay_audit[f"{seed}_B2_vs_C_clock"] = replay_check
                if not replay_check["pass"]:
                    aborted_reason = f"replay_sum_veto_failed_{seed}_B2(q={q_err:.4f})"

            # Evaluate endpoint at step 64
            ev_res, _, _ = evaluate_study60(
                lm,
                data["test"],
                data["drift"],
                device,
                eval_mb=args.eval_mb,
                base_drift_hiddens=base_drift_hiddens,
                base_test_routes=base_test_routes,
            )
            evals[run_key] = ev_res
            atomic_write_json(out_dir / f"eval_{run_key}.json", ev_res)

            fit_rec = {
                "seed": seed,
                "arm": arm,
                "target_steps": args.steps,
                "completed_steps": len(loss_trace),
                "fit_seconds": round(fit_s, 3),
                "peak_allocated_gib": round(alloc_gib, 4),
                "peak_reserved_gib": round(resv_gib, 4),
                "frozen_ok": frozen_ok,
                "loss_first": loss_trace[0] if loss_trace else None,
                "loss_last": loss_trace[-1] if loss_trace else None,
                "loss_trace": loss_trace,
                "ns_calls": opt.ns_calls,
                "rng_draws": opt.rng_draws,
                "telemetry": telemetry,
                "replay_check": replay_check,
                "test_token_nll": ev_res["test_token_nll"],
                "drift_token_nll": ev_res["drift_token_nll"],
                "drift_token_kl": ev_res["drift_token_kl"],
                "route_change_frac_vs_base": ev_res["route_change_frac_vs_base"],
                "aborted_reason": aborted_reason,
            }
            fits[run_key] = fit_rec
            atomic_write_json(out_dir / f"fit_{run_key}.json", fit_rec)
            write_sha256sums(out_dir)

            log(
                f"{run_key} done fit={fit_s:.1f}s eval={ev_res['eval_seconds']:.1f}s "
                f"vram={alloc_gib:.2f}/{resv_gib:.2f}GiB loss={fit_rec['loss_first']:.3f}->{fit_rec['loss_last']:.3f} | "
                f"L={ev_res['test_token_nll']:.5f} D={ev_res['drift_token_nll']:.5f} K={ev_res['drift_token_kl']:.5f}"
            )

            # Project total runtime after Fit #1 and abort on overrun risk (>45 min total including teardown)
            if first_fit_seconds is None:
                first_fit_seconds = fit_s + ev_res["eval_seconds"]
                projected_total = (time.time() - t_job0) + 23.0 * first_fit_seconds + 180.0
                log(f"Fit #1 projection: {first_fit_seconds:.1f}s/arm -> projected total {projected_total/60:.1f} min")
                if args.deadline > 0 and (time.time() + 23.0 * first_fit_seconds * 1.15) > args.deadline:
                    aborted_reason = f"projected_overrun_{projected_total:.0f}s"
                    log(f"ABORT: {aborted_reason}")
                    break

            del opt
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if aborted_reason is not None:
                break

    hooks.remove()

    complete = (len(fits) == 24) and (len(evals) == 25) and (aborted_reason is None)
    bootstrap = compute_study60_bootstrap(evals, fits) if complete else None

    summary = {
        "study": 60,
        "status": "complete" if complete else "aborted",
        "aborted_reason": aborted_reason,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ckpt_sha256": ckpt_sha,
        "tok_sha256": tok_sha,
        "a4_sha256": data["a4_sha256"],
        "heldout_sha256": data["heldout_sha256"],
        "manifest_sha256": data["manifest_sha256"],
        "expected_frozen_sha256": expected_frozen_sha,
        "code_sha256": code_hashes,
        "n_trainable_matrices": len(trainable_names),
        "n_train_rows": len(data["train"]),
        "n_test_rows": len(data["test"]),
        "n_drift_rows": len(data["drift"]),
        "n_fits": len(fits),
        "n_evals": len(evals),
        "total_wall_seconds": round(time.time() - t_job0, 2),
        "replay_audit": replay_audit,
        "eval_summary": {
            k: {m: v for m, v in ev.items() if not m.endswith("_per_row")} for k, ev in evals.items()
        },
        "bootstrap": bootstrap,
    }
    atomic_write_json(out_dir / "run_summary.json", summary)
    write_sha256sums(out_dir)
    log(f"Study 60 finished status={summary['status']} wall={summary['total_wall_seconds']}s")
    return 0 if complete else 2


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Study 60 Native DR2 RC-Muon vs Static Controls Runner")
    p.add_argument("--repo", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tok", required=True)
    p.add_argument("--a4", required=True)
    p.add_argument("--math", required=True)
    p.add_argument("--heldout", required=True)
    p.add_argument("--heldout-sources", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=STEPS_PER_FIT)
    p.add_argument("--eval-mb", type=int, default=16)
    p.add_argument("--deadline", type=float, default=0.0)
    return p.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_study60(parse_args()))
