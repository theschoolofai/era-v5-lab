"""Study 66 offline diagnostic verification, routing count capture, and Rule 6 checks.

Runs without touching the four code_sha256-locked runner files or out/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import data_s66 as data
import load_muon_s66 as mu
import study_s66 as study

DIAG_PATH = HERE / "routing_diag.json"
OUT_DIR = HERE / "out"


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    vals = x[order]
    i = 0
    while i < len(vals):
        j = i + 1
        while j < len(vals) and vals[j] == vals[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(_rankdata(a), _rankdata(b))[0, 1])


def routing_stats(sft_counts: np.ndarray, indic_counts: np.ndarray) -> dict[str, float]:
    sft = np.asarray(sft_counts, dtype=np.float64)
    ind = np.asarray(indic_counts, dtype=np.float64)
    if sft.shape != (8, 16) or ind.shape != (8, 16):
        raise ValueError("Expected (8, 16) expert count matrices")
    sft_rel = (sft / np.maximum(sft.mean(axis=1, keepdims=True), 1e-12)).ravel()
    ind_rel = (ind / np.maximum(ind.mean(axis=1, keepdims=True), 1e-12)).ravel()
    order = np.argsort(sft_rel, kind="mergesort")
    bot = order[:32]
    top = order[-32:]
    return {
        "pearson_sft_indic": float(np.corrcoef(sft_rel, ind_rel)[0, 1]),
        "spearman_sft_indic": _spearman(sft_rel, ind_rel),
        "top25_sft_mean_rel": float(sft_rel[top].mean()),
        "top25_indic_mean_rel": float(ind_rel[top].mean()),
        "bot25_sft_mean_rel": float(sft_rel[bot].mean()),
        "bot25_indic_mean_rel": float(ind_rel[bot].mean()),
        "top25_indic_over_sft": float(ind_rel[top].mean() / sft_rel[top].mean()),
        "bot25_indic_over_sft": float(ind_rel[bot].mean() / sft_rel[bot].mean()),
    }


def compute_routing_diag(
    repo_dir: Path,
    adapter_yaml: Path,
    tokenizer_path: Path,
    a4_path: Path,
    math_path: Path,
    heldout_path: Path,
    heldout_sources_path: Path,
    out_json: Path = DIAG_PATH,
    batch_size: int = 8,
) -> dict:
    """Measure 8x16 routed expert token counts on the exact 256 held-out Indic passages."""
    rows = data.build_study66_data(
        a4_path, math_path, heldout_path, heldout_sources_path, tokenizer_path
    )
    lm = study.load_dr2_bundle(repo_dir, adapter_yaml, device="cpu").model
    lm.eval()
    indic_counts = np.zeros((8, 16), dtype=np.int64)
    total_tokens = 0
    drift = rows["drift"]
    with torch.no_grad():
        for i in range(0, len(drift), batch_size):
            chunk = drift[i : i + batch_size]
            pad = torch.nn.utils.rnn.pad_sequence
            inp = pad([torch.tensor(r.input_ids[:-1]) for r in chunk], batch_first=True)
            tgt = pad(
                [torch.tensor(r.input_ids[1:]) for r in chunk],
                batch_first=True,
                padding_value=-100,
            )
            valid = tgt != -100
            with data.RouteCapture() as routes:
                lm.hidden(inp, valid)
            counts = data.route_counts(
                routes.choices, valid, valid, valid, lm.blocks[0].moe.topk
            )
            indic_counts += counts.sum(axis=0)
            total_tokens += int(valid.sum().item())
    rs = json.loads((OUT_DIR / "run_summary.json").read_text())
    sft_counts = sum(
        np.asarray(rs["calibration"][str(s)]["counts"], dtype=np.int64)
        for s in data.SEEDS
    )
    payload = {
        "ckpt_sha256": data.EXPECTED_CKPT_SHA256,
        "tok_sha256": data.EXPECTED_TOK_SHA256,
        "manifest_sha256": data.EXPECTED_MANIFEST,
        "indic_passages": len(drift),
        "indic_tokens": total_tokens,
        "indic_source": "same 256 held-out Indic passages used for K (data_s66.py:209-245)",
        "sft_source": "pooled 4-seed calibration counts from out/run_summary.json",
        "indic_counts": indic_counts.tolist(),
        "indic_counts_sha256": data.digest(indic_counts.tolist()),
        "stats": routing_stats(sft_counts, indic_counts),
    }
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


def verify_diagnostics(out_dir: Path = OUT_DIR, diag_path: Path = DIAG_PATH) -> dict:
    """Recompute routing correlation, O-vs-F tracking r, and max_mean_error from committed files."""
    rs = json.loads((out_dir / "run_summary.json").read_text())
    diag = json.loads(diag_path.read_text())
    if diag["ckpt_sha256"] != rs["ckpt_sha256"]:
        raise ValueError("routing_diag ckpt_sha256 mismatch")
    if diag["manifest_sha256"] != rs["manifest_sha256"]:
        raise ValueError("routing_diag manifest_sha256 mismatch")
    if diag["indic_counts_sha256"] != data.digest(diag["indic_counts"]):
        raise ValueError("routing_diag indic_counts_sha256 mismatch")

    sft_counts = sum(
        np.asarray(rs["calibration"][str(s)]["counts"], dtype=np.int64)
        for s in data.SEEDS
    )
    ind_counts = np.asarray(diag["indic_counts"], dtype=np.int64)
    recomputed = routing_stats(sft_counts, ind_counts)
    for k, v in recomputed.items():
        if abs(v - float(diag["stats"][k])) > 1e-12:
            raise ValueError(f"routing_diag stat mismatch on {k}")

    max_mean_err = 0.0
    r8, r64 = [], []
    for seed in data.SEEDS:
        for arm in mu.ARMS:
            fit = json.loads((out_dir / f"fit_{seed}_{arm}.json").read_text())
            for t in fit["telemetry"]:
                if arm in ("B0", "F", "R", "O"):
                    max_mean_err = max(max_mean_err, float(t["mean_error"]))
            if arm == "O":
                r8.append(float(fit["telemetry"][7]["of_correlation"]))
                r64.append(float(fit["telemetry"][63]["of_correlation"]))

    return {
        "status": "STUDY66_DIAG_PASS",
        "routing": recomputed,
        "o_vs_f_step8_mean": float(np.mean(r8)),
        "o_vs_f_step64_mean": float(np.mean(r64)),
        "max_mean_error": max_mean_err,
    }


def rule6_gradient_coverage_check() -> dict:
    """Lab Rule 6: verify identical non-zero gradient parameter lists with scaling/SR fast path OFF vs ON."""
    def run_one(fast_path: bool) -> list[str]:
        torch.manual_seed(6606)
        w_attn = torch.nn.Parameter(torch.randn(4, 4, dtype=torch.bfloat16))
        w_exp = torch.nn.Parameter(torch.randn(4, 4, dtype=torch.bfloat16))
        w_frozen = torch.nn.Parameter(torch.randn(4, dtype=torch.bfloat16), requires_grad=False)
        x = torch.randn(2, 4, dtype=torch.bfloat16)
        loss = ((x @ w_attn.t()) @ w_exp.t() + w_frozen).float().pow(2).mean()
        loss.backward()
        named = [(mu.NAMES[0], w_attn), (mu.NAMES[4], w_exp), ("norm.weight", w_frozen)]
        nonzero = sorted(
            n for n, p in named if p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
        )
        # Execute either reference uniform B0 step or load-scaled O step after backward().
        opt = mu.Study66MuonOptimizer(
            [(mu.NAMES[0], w_attn), (mu.NAMES[4], w_exp)],
            arm="O" if fast_path else "B0",
            seed=6611,
            static=np.ones((8, 16), dtype=np.int64),
        )
        opt.step(np.ones((8, 16), dtype=np.int64), 1, 1)
        return nonzero

    off_list = run_one(fast_path=False)
    on_list = run_one(fast_path=True)
    if off_list != on_list:
        raise ValueError(f"Gradient coverage mismatch: {off_list} != {on_list}")
    return {"fast_off_nonzero_grads": off_list, "fast_on_nonzero_grads": on_list, "identical": True}


def bench_philox_cpu(n_mats: int = 4, n_elems: int = 16384) -> dict:
    """Matched CPU timing: scalar Python Philox4x32-10 vs vectorized philox4x32_10_batched_u16."""
    keys = [mu.philox_key_u32_s60(6611, i) for i in range(n_mats)]
    k0 = torch.tensor([k[0] for k in keys], dtype=torch.int64)
    k1 = torch.tensor([k[1] for k in keys], dtype=torch.int64)
    step = 7

    def scalar_u16(a0: int, a1: int, st: int, idx: int) -> int:
        c0, c1 = st & 0xFFFFFFFF, (st >> 32) & 0xFFFFFFFF
        c2, c3 = idx & 0xFFFFFFFF, (idx >> 32) & 0xFFFFFFFF
        rk0, rk1 = a0 & 0xFFFFFFFF, a1 & 0xFFFFFFFF
        for _ in range(10):
            p0 = c0 * 0xD2511F53
            p1 = c2 * 0xCD9E8D57
            c0 = ((p1 >> 32) ^ c1 ^ rk0) & 0xFFFFFFFF
            c1 = p1 & 0xFFFFFFFF
            c2 = ((p0 >> 32) ^ c3 ^ rk1) & 0xFFFFFFFF
            c3 = p0 & 0xFFFFFFFF
            rk0 = (rk0 + 0x9E3779B9) & 0xFFFFFFFF
            rk1 = (rk1 + 0xBB67AE85) & 0xFFFFFFFF
        return (c0 >> 16) & 0xFFFF

    t0 = time.perf_counter()
    ref = torch.tensor(
        [[scalar_u16(a0, a1, step, j) for j in range(n_elems)] for a0, a1 in keys],
        dtype=torch.int32,
    )
    t_scalar = time.perf_counter() - t0

    # Warm once, then time vectorized call.
    mu.philox4x32_10_batched_u16(k0, k1, step=step, n_elems=n_elems)
    t1 = time.perf_counter()
    got = mu.philox4x32_10_batched_u16(k0, k1, step=step, n_elems=n_elems)
    t_vec = time.perf_counter() - t1
    exact = bool(torch.equal(ref, got))
    if not exact:
        raise ValueError("Philox CPU scalar vs vectorized mismatch")
    return {
        "shape": [n_mats, n_elems],
        "scalar_s": round(t_scalar, 4),
        "vectorized_s": round(t_vec, 4),
        "speedup_x": round(t_scalar / max(t_vec, 1e-9), 1),
        "exact_match": exact,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--repo-dir", type=Path)
    ap.add_argument("--adapter-yaml", type=Path)
    ap.add_argument("--tokenizer", type=Path)
    ap.add_argument("--a4", type=Path)
    ap.add_argument("--math-path", type=Path)
    ap.add_argument("--heldout", type=Path)
    ap.add_argument("--heldout-sources", type=Path)
    args = ap.parse_args()
    if args.compute:
        res = compute_routing_diag(
            repo_dir=args.repo_dir,
            adapter_yaml=args.adapter_yaml,
            tokenizer_path=args.tokenizer,
            a4_path=args.a4,
            math_path=args.math_path,
            heldout_path=args.heldout,
            heldout_sources_path=args.heldout_sources,
        )
        print(json.dumps(res["stats"], sort_keys=True))
    if args.verify or not (args.compute or args.bench):
        print(json.dumps(verify_diagnostics(), sort_keys=True))
    if args.bench:
        print(json.dumps({"rule6": rule6_gradient_coverage_check(), "cpu_bench": bench_philox_cpu()}, sort_keys=True))


if __name__ == "__main__":
    main()
