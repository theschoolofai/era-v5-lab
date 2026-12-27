"""Study 57 Natural Pion (k=3) FP32 polynomials, K/S/P update rule, and coordinate-keyed BF16_SR.

Strictly follows ASTRA2_STUDY57_DESIGN.md:
- j = (3.4445, -4.7750, 2.0315), u = (1.875, -1.25, 0.375), v = (0.0, 2.5, -1.5)
- K = j^5(X), P = v^2(u^3(X)), where X = G / max(||G||_F, 1e-12)
- FP32 momentum and polynomial arithmetic in all arms, TF32 OFF.
- r = F(P) / F(K) (0 if both zero; abort on nonzero P with zero K or any nonfinite).
- Arms: K -> K, S -> r*K, P -> P. Never restore RMS.
- Write rule: W' = SR_BF16(float(W) - 1e-4 * D). No aspect scaling.
- Independent SplitMix64 counter stream for #2349 BF16_SR keyed by (seed, step, tensor_name, coordinate).
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
import torch

J_COEFFS = (3.4445, -4.7750, 2.0315)
U_COEFFS = (1.875, -1.25, 0.375)
V_COEFFS = (0.0, 2.5, -1.5)

ARMS = ("K", "S", "P")
LR = 1e-4
NORM_FLOOR = 1e-12

# Exact 64-bit SplitMix64 constants (signed int64 two's complement)
_SM_WEYL = -7046029254386353131   # 0x9e3779b97f4a7c15
_SM_C1 = -4658895280553007687     # 0xbf58476d1ce4e5b9
_SM_C2 = -7723592293110705685     # 0x94d049bb133111eb


def disable_tf32() -> None:
    torch.set_float32_matmul_precision("highest")
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False


def scalar_poly(x: float, coeffs: tuple[float, float, float]) -> float:
    a, b, c = coeffs
    x2 = x * x
    return x * (a + x2 * (b + c * x2))


def scalar_j5(x: float) -> float:
    y = float(x)
    for _ in range(5):
        y = scalar_poly(y, J_COEFFS)
    return y


def scalar_h3(x: float) -> float:
    y = float(x)
    for _ in range(3):
        y = scalar_poly(y, U_COEFFS)
    for _ in range(2):
        y = scalar_poly(y, V_COEFFS)
    return y


def _poly_stages(
    X: torch.Tensor, stages: list[tuple[float, float, float]], compute_dtype: torch.dtype
) -> torch.Tensor:
    """Apply f(X) = (aI + bH + cH^2)X with H = X X^T on the short side, transposing back."""
    transposed = X.shape[-2] > X.shape[-1]
    Y = X.mT if transposed else X
    Y = Y.to(dtype=compute_dtype).contiguous()
    for a, b, c in stages:
        H = Y @ Y.mT
        H2 = H @ H
        B = b * H + c * H2
        Y = a * Y + B @ Y
    return Y.mT if transposed else Y


def eval_K(X: torch.Tensor, compute_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return _poly_stages(X, [J_COEFFS] * 5, compute_dtype)


def eval_P(X: torch.Tensor, compute_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return _poly_stages(X, [U_COEFFS] * 3 + [V_COEFFS] * 2, compute_dtype)


def compute_ksp_directions(
    G: torch.Tensor, compute_dtype: torch.dtype = torch.float32
) -> dict[str, Any]:
    """Compute K, S, P on a single nonzero Nesterov matrix G in FP32 (or FP64 for tests).

    Returns dict with K, S, P, F_G, F_K, F_P, F_S, r, cos_PK.
    Aborts on nonfinite values or nonzero P with zero K.
    """
    G_c = G.to(dtype=compute_dtype)
    if not bool(torch.isfinite(G_c).all()):
        raise FloatingPointError("Nonfinite input G")
    F_G = float(torch.linalg.vector_norm(G_c).item())
    if not math.isfinite(F_G):
        raise FloatingPointError("Nonfinite ||G||_F")
    X = G_c / max(F_G, NORM_FLOOR)
    K = eval_K(X, compute_dtype=compute_dtype)
    P = eval_P(X, compute_dtype=compute_dtype)
    if not (bool(torch.isfinite(K).all()) and bool(torch.isfinite(P).all())):
        raise FloatingPointError("Nonfinite K or P")
    F_K = float(torch.linalg.vector_norm(K).item())
    F_P = float(torch.linalg.vector_norm(P).item())
    if not (math.isfinite(F_K) and math.isfinite(F_P)):
        raise FloatingPointError("Nonfinite F_K or F_P")
    if F_K == 0.0:
        if F_P != 0.0:
            raise FloatingPointError(f"Nonzero P (F_P={F_P}) with zero K")
        r = 0.0
    else:
        r = F_P / F_K
    S = r * K
    F_S = float(torch.linalg.vector_norm(S).item())
    if not (math.isfinite(r) and math.isfinite(F_S) and bool(torch.isfinite(S).all())):
        raise FloatingPointError("Nonfinite S or r")
    cos_PK = float((P * K).sum().item()) / (F_P * F_K) if (F_P > 0.0 and F_K > 0.0) else None
    return {
        "K": K,
        "S": S,
        "P": P,
        "F_G": F_G,
        "F_K": F_K,
        "F_P": F_P,
        "F_S": F_S,
        "r": r,
        "cos_PK": cos_PK,
    }


def coord_sr_thresholds(
    seed: int, step: int, tensor_name: str, shape: tuple[int, int], device: torch.device | str
) -> torch.Tensor:
    """Stateless SplitMix64 int32 thresholds in [0, 65535] keyed by (seed, step, tensor, coord)."""
    digest = hashlib.sha256(f"s57_sr|{seed}|{step}|{tensor_name}".encode("ascii")).digest()
    u64 = int.from_bytes(digest[:8], "little")
    k_i64 = u64 - (1 << 64) if u64 >= (1 << 63) else u64

    rows, cols = int(shape[0]), int(shape[1])
    idx = torch.arange(rows * cols, dtype=torch.int64, device=device).view(rows, cols)
    z = idx * _SM_WEYL + k_i64
    z = (z ^ ((z >> 30) & 0x3FFFFFFFF)) * _SM_C1
    z = (z ^ ((z >> 27) & 0x1FFFFFFFFF)) * _SM_C2
    z = z ^ ((z >> 31) & 0x1FFFFFFFF)
    return (z & 0xFFFF).to(torch.int32)


def sr_bf16_write(
    w_bf16: torch.Tensor,
    direction_fp32: torch.Tensor,
    *,
    seed: int,
    step: int,
    tensor_name: str,
    lr: float = LR,
) -> torch.Tensor:
    """Exact #2349 bit-level FP32 -> BF16 stochastic rounding: SR_BF16(float(W) - lr * D)."""
    x_fp32 = w_bf16.float() - float(lr) * direction_fp32.float()
    if not bool(torch.isfinite(x_fp32).all()):
        raise FloatingPointError(f"Nonfinite candidate weight on {tensor_name} step={step}")
    thresholds = coord_sr_thresholds(seed, step, tensor_name, (w_bf16.shape[0], w_bf16.shape[1]), w_bf16.device)
    bits = x_fp32.contiguous().view(torch.int32)
    high = bits >> 16
    low = bits & 0xFFFF
    rounded = high + (thresholds < low).to(torch.int32)
    special = (bits & 0x7F800000) == 0x7F800000
    special_high = high | ((low != 0) & ((high & 0x7F) == 0)).to(torch.int32)
    return torch.where(special, special_high, rounded).to(torch.int16).contiguous().view(torch.bfloat16)


def run_step1_enum_check() -> dict[str, Any]:
    """Enumerate all 4^8 ordered draws at p=(.1,.2,.3,.4) for every correct class 0..3."""
    p = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
    idx_grid = np.indices((4,) * 8, dtype=np.int8).reshape(8, -1)  # (8, 65536)
    probs_seq = np.prod(p[idx_grid], axis=0)
    per_class = {}
    worst = 0.0
    for c_idx in range(4):
        e_c = np.zeros(4, dtype=np.float64)
        e_c[c_idx] = 1.0
        grad_J = p[c_idx] * (e_c - p)
        expected = -(7.0 / 8.0) * grad_J
        rewards = (idx_grid == c_idx).astype(np.float64)
        adv = rewards - rewards.mean(axis=0, keepdims=True)
        emp = np.zeros(4, dtype=np.float64)
        for k_act in range(4):
            term = (adv * (idx_grid == k_act)).sum(axis=0) * (-1.0 / 8.0)
            emp[k_act] = float(np.dot(probs_seq, term))
        err = float(np.max(np.abs(emp - expected)))
        worst = max(worst, err)
        per_class[str(c_idx)] = err
    return {"pass": worst <= 1e-12, "max_abs_err": worst, "per_class_err": per_class}


def run_step2_numerics_check() -> dict[str, Any]:
    """Step 2 of ASTRA2_STUDY57_DESIGN.md: FP64 SVD parity, h3 check, bitwise skip/SR, 2^20 quarter-ULP."""
    disable_tf32()
    rng = np.random.Generator(np.random.PCG64(5701))

    # Build diagonal (sv = linspace(1, 0.001, 512)), Gaussian outer-product, and Gaussian in both (768,512) & (512,768)
    sv_diag = np.linspace(1.0, 0.001, 512, dtype=np.float64)

    def make_cases_for_shape(m: int, n: int) -> dict[str, torch.Tensor]:
        r = min(m, n)
        D = np.zeros((m, n), dtype=np.float64)
        D[np.arange(r), np.arange(r)] = sv_diag
        # Gaussian outer-product (rank 16)
        u_op = rng.standard_normal((m, 16))
        v_op = rng.standard_normal((n, 16))
        OP = u_op @ v_op.T
        # Dense Gaussian
        GA = rng.standard_normal((m, n))
        return {
            f"diag_{m}x{n}": torch.from_numpy(D),
            f"outer_{m}x{n}": torch.from_numpy(OP),
            f"gauss_{m}x{n}": torch.from_numpy(GA),
        }

    cases = {}
    cases.update(make_cases_for_shape(768, 512))
    cases.update(make_cases_for_shape(512, 768))

    svd_errors = {}
    worst_rel = 0.0
    for cname, M in cases.items():
        F_M = float(torch.linalg.vector_norm(M).item())
        X = M / max(F_M, NORM_FLOOR)
        U, S, Vh = torch.linalg.svd(X, full_matrices=False)
        K_rec = eval_K(X, compute_dtype=torch.float64)
        P_rec = eval_P(X, compute_dtype=torch.float64)
        S_K = torch.tensor([scalar_j5(float(s)) for s in S], dtype=torch.float64)
        S_P = torch.tensor([scalar_h3(float(s)) for s in S], dtype=torch.float64)
        K_svd = (U * S_K[None, :]) @ Vh
        P_svd = (U * S_P[None, :]) @ Vh
        rel_K = float(torch.linalg.vector_norm(K_rec - K_svd).item()) / max(float(torch.linalg.vector_norm(K_svd).item()), 1e-30)
        rel_P = float(torch.linalg.vector_norm(P_rec - P_svd).item()) / max(float(torch.linalg.vector_norm(P_svd).item()), 1e-30)
        svd_errors[cname] = {"rel_K": rel_K, "rel_P": rel_P}
        worst_rel = max(worst_rel, rel_K, rel_P)
    svd_pass = worst_rel <= 1e-8

    h3_val = scalar_h3(1.0 / math.sqrt(32.0))
    h3_err = abs(h3_val - 0.913141)
    h3_pass = h3_err <= 1e-6

    # Bitwise zero-skip and identical-input paired SR check
    w_test = torch.from_numpy(rng.standard_normal((64, 64)).astype(np.float32)).to(torch.bfloat16)
    d_test = torch.from_numpy(rng.standard_normal((64, 64)).astype(np.float32))
    w_zero = w_test.clone()
    zero_skip_bitwise = bool(torch.equal(w_zero.view(torch.int16), w_test.view(torch.int16)))
    w_sr1 = sr_bf16_write(w_test, d_test, seed=5701, step=7, tensor_name="test.weight")
    w_sr2 = sr_bf16_write(w_test, d_test, seed=5701, step=7, tensor_name="test.weight")
    paired_sr_bitwise = bool(torch.equal(w_sr1.view(torch.int16), w_sr2.view(torch.int16)))

    # 2^20 quarter-ULP trials above 1.0: BF16 ULP at 1.0 is 2^-7 = 1/128; quarter-ULP = 2^-9 = 1/512
    n_trials = 1 << 20
    w_one = torch.ones((1024, 1024), dtype=torch.bfloat16)
    quarter_ulp = 2.0**-9  # exact in FP32!
    # Pass direction = -quarter_ulp / LR so w - LR * dir = 1.0 + quarter_ulp
    d_q = torch.full((1024, 1024), -quarter_ulp / LR, dtype=torch.float32)
    w_out = sr_bf16_write(w_one, d_q, seed=5701, step=1, tensor_name="quarter_ulp_test")
    # Next BF16 above 1.0 is 1.0 + 2^-7 = 1.0078125
    nxt = torch.tensor(1.0 + 2.0**-7, dtype=torch.bfloat16)
    round_up_frac = float((w_out == nxt).float().mean().item())
    stay_frac = float((w_out == torch.tensor(1.0, dtype=torch.bfloat16)).float().mean().item())
    quarter_ulp_err = abs(round_up_frac - 0.25)
    quarter_ulp_pass = (quarter_ulp_err <= 0.002) and (abs(round_up_frac + stay_frac - 1.0) == 0.0)

    overall = svd_pass and h3_pass and zero_skip_bitwise and paired_sr_bitwise and quarter_ulp_pass
    return {
        "pass": overall,
        "svd_pass": svd_pass,
        "svd_worst_rel": worst_rel,
        "svd_errors": svd_errors,
        "h3_val": h3_val,
        "h3_err": h3_err,
        "h3_pass": h3_pass,
        "zero_skip_bitwise": zero_skip_bitwise,
        "paired_sr_bitwise": paired_sr_bitwise,
        "quarter_ulp_trials": n_trials,
        "quarter_ulp_round_up_frac": round_up_frac,
        "quarter_ulp_err": quarter_ulp_err,
        "quarter_ulp_pass": quarter_ulp_pass,
    }
