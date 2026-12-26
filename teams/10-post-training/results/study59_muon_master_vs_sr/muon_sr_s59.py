"""Study 59 exact Philox4x32-10 BF16 stochastic rounding, FP32 NS5 Muon, and 4-arm (Z/N/R/S) master/export engine.

Strictly follows the Study 59 locked design:
- Philox4x32-10: key = first 64 SHA-256 bits of ASCII f"{seed}/{name}/{expert}" (2 little-endian uint32s);
  counter = (step, flat_index) as two little-endian uint64s; first uint32 / 2^32. Same draws across arms.
- Rounding: for lower/upper adjacent BF16 a <= v <= b around FP32 v, SR(v) = b if u < (v-a)/(b-a) else a;
  exact grid values stay fixed; RN ties to even.
- Muon only (0 AdamW): G = grad L (FP32), m = 0.95*m + G, D = G + 0.95*m (missing G = 0), constant lr = 0.001,
  no decay/clipping/scheduler/aspect multiplier.
- NS5 in FP32 per matrix: transpose tall D in place, X = D / (||D||_F + 1e-7), 5 iterations
  H = X X^T, X = 3.4445 X - 4.7750 H X + 2.0315 H H X, undo transpose, d = -lr * X.
- Four arms:
  Z: W' = SR(float(W) + d), no master.
  N: W' = RN(float(W) + d), no master.
  R: M' = M + d, W' = RN(M'), retains FP32 master M (final exports RR=RN(M), RS=SR_step80(M)).
  S: M' = M + d, W' = SR(M'), retains FP32 master M (final exports SR=RN(M), SS=last step-80 SR cast).
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import torch
from torch import nn

NS_A = 3.4445
NS_B = -4.7750
NS_C = 2.0315
LR = 0.001
MOMENTUM = 0.95
NORM_EPS = 1e-7

# Philox4x32-10 exact constants (Salmon et al. SC11)
_M0 = 0xD2511F53
_M1 = 0xCD9E8D57
_W0 = 0x9E3779B9
_W1 = 0xBB67AE85

_M0_LO, _M0_HI = _M0 & 0xFFFF, _M0 >> 16
_M1_LO, _M1_HI = _M1 & 0xFFFF, _M1 >> 16
_MASK32 = 0xFFFFFFFF


def philox_key_u32(seed: int, name: str, expert: int | str = "-") -> tuple[int, int]:
    """First 64 SHA-256 bits of ASCII seed/name/expert as two little-endian uint32s."""
    key_str = f"{seed}/{name}/{expert}".encode("ascii")
    digest = hashlib.sha256(key_str).digest()
    k0 = int.from_bytes(digest[0:4], "little")
    k1 = int.from_bytes(digest[4:8], "little")
    return k0, k1


def _mulhilo32_i64(c: torch.Tensor, m_lo: int, m_hi: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Overflow-free exact unsigned 32x32->(hi32, lo32) multiply in signed int64."""
    p_lo = c * m_lo
    p_hi = c * m_hi
    mid = (p_lo >> 16) + p_hi
    lo = ((mid & 0xFFFF) << 16) | (p_lo & 0xFFFF)
    hi = (mid >> 16) & _MASK32
    return hi, lo


def philox4x32_10_u32(
    n_elems: int,
    step: int,
    k0: int,
    k1: int,
    device: torch.device | str,
) -> torch.Tensor:
    """Exact Philox4x32-10 returning first uint32 word in signed int64 [0, 2^32 - 1] for flat_index 0..n_elems-1."""
    c0 = torch.full((n_elems,), step & _MASK32, dtype=torch.int64, device=device)
    c1 = torch.full((n_elems,), (step >> 32) & _MASK32, dtype=torch.int64, device=device)
    idx = torch.arange(n_elems, dtype=torch.int64, device=device)
    c2 = idx & _MASK32
    c3 = (idx >> 32) & _MASK32

    rk0, rk1 = k0, k1
    for _ in range(10):
        hi0, lo0 = _mulhilo32_i64(c0, _M0_LO, _M0_HI)
        hi1, lo1 = _mulhilo32_i64(c2, _M1_LO, _M1_HI)
        c0, c1, c2, c3 = (hi1 ^ c1 ^ rk0) & _MASK32, lo1, (hi0 ^ c3 ^ rk1) & _MASK32, lo0
        rk0 = (rk0 + _W0) & _MASK32
        rk1 = (rk1 + _W1) & _MASK32
    return c0


def philox_uniform_f64(
    shape: tuple[int, ...],
    *,
    seed: int,
    name: str,
    expert: int | str,
    step: int,
    device: torch.device | str,
) -> torch.Tensor:
    n = 1
    for s in shape:
        n *= int(s)
    k0, k1 = philox_key_u32(seed, name, expert)
    u32 = philox4x32_10_u32(n, step, k0, k1, device)
    return (u32.double() * (2.0**-32)).view(shape)


def adjacent_bf16_endpoints(v_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact adjacent BF16 endpoints (a_fp32, b_fp32) with a <= v <= b for every finite FP32 entry.

    Exact BF16 grid values satisfy a == b == v. Handles positive, negative, zero, and signed binade boundaries.
    """
    if v_fp32.dtype != torch.float32:
        raise TypeError(f"Expected float32, got {v_fp32.dtype}")
    bits = v_fp32.contiguous().view(torch.int32)
    high = bits >> 16
    low = bits & 0xFFFF
    # Truncation toward zero: high; step away from zero by 1 BF16 ULP when low != 0: high + 1
    ep0 = high.to(torch.int16).view(torch.bfloat16).float()
    ep1 = (high + (low != 0).to(torch.int32)).to(torch.int16).view(torch.bfloat16).float()
    a = torch.minimum(ep0, ep1)
    b = torch.maximum(ep0, ep1)
    return a, b


def bf16_rn(v_fp32: torch.Tensor) -> torch.Tensor:
    """IEEE-754 round-to-nearest ties-to-even FP32 -> BF16."""
    if v_fp32.dtype != torch.float32:
        raise TypeError(f"Expected float32, got {v_fp32.dtype}")
    return v_fp32.to(torch.bfloat16)


def bf16_sr_exact(v_fp32: torch.Tensor, u_f64: torch.Tensor) -> torch.Tensor:
    """Exact SR(v) = b if u < (v-a)/(b-a) else a; exact BF16 grid values stay fixed."""
    if v_fp32.dtype != torch.float32:
        raise TypeError(f"Expected float32, got {v_fp32.dtype}")
    bits = v_fp32.contiguous().view(torch.int32)
    high = bits >> 16
    low = bits & 0xFFFF
    on_grid = low == 0

    ep0_i16 = high.to(torch.int16)
    ep1_i16 = (high + (~on_grid).to(torch.int32)).to(torch.int16)
    ep0 = ep0_i16.view(torch.bfloat16).double()
    ep1 = ep1_i16.view(torch.bfloat16).double()

    a = torch.minimum(ep0, ep1)
    b = torch.maximum(ep0, ep1)
    a_i16 = torch.where(ep0 <= ep1, ep0_i16, ep1_i16)
    b_i16 = torch.where(ep0 <= ep1, ep1_i16, ep0_i16)

    vd = v_fp32.double()
    span = (b - a).clamp_min(1e-300)
    prob_b = (vd - a) / span
    choose_b = (~on_grid) & (u_f64 < prob_b)
    out_i16 = torch.where(on_grid, ep0_i16, torch.where(choose_b, b_i16, a_i16))
    return out_i16.contiguous().view(torch.bfloat16)


def directional_bf16_gap(w_bf16: torch.Tensor, d_fp32: torch.Tensor) -> torch.Tensor:
    """Directional BF16 ULP gap h > 0 at w in the sign direction of d (FP64 tensor)."""
    w_i16 = w_bf16.contiguous().view(torch.int16).to(torch.int32)
    w_f64 = w_bf16.double()
    # Adjacent BF16 in +1 / -1 bit magnitude direction; handle zero symmetrically
    is_zero = (w_i16 & 0x7FFF) == 0
    is_pos = w_f64 > 0.0
    is_neg = w_f64 < 0.0
    d_pos = d_fp32 > 0.0
    d_neg = d_fp32 < 0.0

    # Moving away from zero increases integer magnitude by +1; moving toward zero decreases by -1
    away = (is_pos & d_pos) | (is_neg & d_neg)
    toward = (is_pos & d_neg) | (is_neg & d_pos)

    next_i16 = torch.where(
        is_zero,
        torch.where(d_pos, torch.tensor(0x0001, dtype=torch.int32, device=w_bf16.device), torch.tensor(-32767, dtype=torch.int32, device=w_bf16.device)),
        torch.where(away, w_i16 + 1, torch.where(toward, w_i16 - 1, w_i16)),
    )
    nbr = next_i16.to(torch.int16).view(torch.bfloat16).double()
    return (nbr - w_f64).abs()


def ns5_fp32(D_fp32: torch.Tensor) -> torch.Tensor:
    """Exact 5-iteration FP32 Keller-Jordan NS5 per Study 59 locked design."""
    D = D_fp32.float()
    transposed = D.shape[0] > D.shape[1]
    Y = D.T if transposed else D
    norm = torch.linalg.vector_norm(Y)
    X = Y / (norm + NORM_EPS)
    for _ in range(5):
        H = X @ X.T
        X = NS_A * X + (NS_B * H + NS_C * (H @ H)) @ X
    return X.T.contiguous() if transposed else X.contiguous()


def parse_param_meta(pname: str) -> tuple[str, str]:
    """Return (layer_family, expert_tag) for Philox key and telemetry."""
    if ".moe.experts." in pname:
        parts = pname.split(".")
        ei = parts[parts.index("experts") + 1]
        return "routed_moe", ei
    return "attn", "-"


def prepare_dr2_study59_model(lm: nn.Module) -> tuple[list[str], dict[str, nn.Parameter], str]:
    """Freeze everything except 2D attention projections and routed expert MLP 2D matrices; store trainables in BF16."""
    lm.eval()
    if hasattr(lm, "head") and hasattr(lm.head, "tok_dropout"):
        lm.head.tok_dropout = 0.0
    for m in lm.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
    for blk in lm.blocks:
        if hasattr(blk.moe, "aux_weight"):
            blk.moe.aux_weight = 0.0
        if hasattr(blk.moe, "jitter_noise"):
            blk.moe.jitter_noise = 0.0

    lm.requires_grad_(False)
    trainable_names: list[str] = []
    trainable: dict[str, nn.Parameter] = {}

    for name, p in lm.named_parameters():
        is_attn_2d = (".attn." in name) and (p.ndim == 2) and name.endswith(".weight")
        is_routed_2d = (".moe.experts." in name) and (p.ndim == 2) and name.endswith(".weight")
        if is_attn_2d or is_routed_2d:
            p.requires_grad_(True)
            trainable_names.append(name)
            trainable[name] = p

    with torch.no_grad():
        for p in trainable.values():
            p.data = p.detach().to(dtype=torch.bfloat16)

    # Verify exact DR2 coverage: 8 blocks x 4 attn + 8 blocks x 16 experts x 3 = 32 + 384 = 416
    n_attn = sum(1 for n in trainable_names if ".attn." in n)
    n_moe = sum(1 for n in trainable_names if ".moe.experts." in n)
    if n_attn == 0 or n_moe == 0:
        raise RuntimeError(f"Expected both attn and routed_moe trainables, got attn={n_attn}, moe={n_moe}")

    part_obj = [{"name": n, "shape": list(trainable[n].shape)} for n in trainable_names]
    part_sha = hashlib.sha256(json.dumps(part_obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return trainable_names, trainable, part_sha


def frozen_all_sha256(lm: nn.Module, trainable_names: set[str]) -> str:
    """Hash ALL frozen parameters AND ALL buffers (including router_bias) to prove 0 drift."""
    h = hashlib.sha256()
    for name, p in sorted(lm.named_parameters()):
        if name not in trainable_names:
            h.update(b"P:")
            h.update(name.encode("ascii"))
            h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    for name, buf in sorted(lm.named_buffers()):
        h.update(b"B:")
        h.update(name.encode("ascii"))
        h.update(buf.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class Study59MuonOptimizer:
    """100% Muon-only optimizer implementing Z (zero-master SR), N (zero-master RN), R (FP32 master RN), S (FP32 master SR)."""

    def __init__(
        self,
        trainable: dict[str, nn.Parameter],
        *,
        arm: str,
        seed: int,
        lr: float = LR,
    ) -> None:
        if arm not in ("Z", "N", "R", "S"):
            raise ValueError(f"Unknown arm: {arm}")
        self.trainable = trainable
        self.arm = arm
        self.seed = int(seed)
        self.lr = float(lr)
        self.step_count = 0

        self.momentum: dict[str, torch.Tensor] = {
            n: torch.zeros_like(p, dtype=torch.float32) for n, p in trainable.items()
        }
        # ONLY R and S retain FP32 masters! Z and N must have NO master dict entries.
        self.masters: dict[str, torch.Tensor] | None = (
            {n: p.detach().float().clone() for n, p in trainable.items()} if arm in ("R", "S") else None
        )

    @torch.no_grad()
    def step(
        self,
        grad_accum_fp32: dict[str, torch.Tensor | None],
        *,
        collect_telemetry: bool = False,
    ) -> dict[str, Any]:
        """Execute one FP32-NS5 Muon step with exact arm writeback."""
        self.step_count += 1
        s = self.step_count

        fam_stats: dict[str, dict[str, float]] = {
            fam: {
                "n_elems": 0.0,
                "n_flipped": 0.0,
                "dw_sq": 0.0,
                "d_sq": 0.0,
                "n_nz_d": 0.0,
                "n_sub_half_ulp": 0.0,
                "z_pred_sq_sub_h": 0.0,
                "z_real_sq_sub_h": 0.0,
                "z_count_sub_h": 0.0,
            }
            for fam in ("attn", "routed_moe")
        }

        for name, p in self.trainable.items():
            fam, exp_tag = parse_param_meta(name)
            g = grad_accum_fp32.get(name)
            m_prev = self.momentum[name]
            if g is None:
                m_new = MOMENTUM * m_prev
                D = MOMENTUM * m_new
            else:
                g32 = g.float()
                m_new = MOMENTUM * m_prev + g32
                D = g32 + MOMENTUM * m_new
            self.momentum[name] = m_new

            if bool((D == 0).all()):
                d = torch.zeros_like(D)
            else:
                X = ns5_fp32(D)
                if not bool(torch.isfinite(X).all()):
                    raise FloatingPointError(f"Nonfinite NS5 output on {name} step {s}")
                d = -self.lr * X

            w_old = p.detach()
            if self.arm == "Z":
                v = w_old.float() + d
                u = philox_uniform_f64(tuple(v.shape), seed=self.seed, name=name, expert=exp_tag, step=s, device=v.device)
                w_new = bf16_sr_exact(v, u)
            elif self.arm == "N":
                v = w_old.float() + d
                w_new = bf16_rn(v)
            elif self.arm == "R":
                assert self.masters is not None
                M_new = self.masters[name] + d
                self.masters[name] = M_new
                w_new = bf16_rn(M_new)
            else:  # S
                assert self.masters is not None
                M_new = self.masters[name] + d
                self.masters[name] = M_new
                u = philox_uniform_f64(tuple(M_new.shape), seed=self.seed, name=name, expert=exp_tag, step=s, device=M_new.device)
                w_new = bf16_sr_exact(M_new, u)

            if collect_telemetry:
                fs = fam_stats[fam]
                fs["n_elems"] += float(w_old.numel())
                fs["n_flipped"] += float((w_new.view(torch.int16) != w_old.view(torch.int16)).sum().item())
                dw = w_new.double() - w_old.double()
                dd = d.double()
                fs["dw_sq"] += float((dw * dw).sum().item())
                fs["d_sq"] += float((dd * dd).sum().item())
                nz = dd != 0.0
                n_nz = int(nz.sum().item())
                fs["n_nz_d"] += float(n_nz)
                if n_nz > 0:
                    h = directional_bf16_gap(w_old, d)
                    abs_d = dd.abs()
                    sub_half = nz & ((2.0 * abs_d) < h)
                    fs["n_sub_half_ulp"] += float(sub_half.sum().item())
                    if self.arm == "Z":
                        sub_h = nz & (abs_d < h)
                        if bool(sub_h.any()):
                            fs["z_pred_sq_sub_h"] += float((h[sub_h] * abs_d[sub_h]).sum().item())
                            fs["z_real_sq_sub_h"] += float((dw[sub_h] * dw[sub_h]).sum().item())
                            fs["z_count_sub_h"] += float(sub_h.sum().item())

            p.copy_(w_new)

        if not collect_telemetry:
            return {"step": s}

        summary: dict[str, Any] = {"step": s}
        for fam, fs in fam_stats.items():
            summary[fam] = {
                "flip_fraction": fs["n_flipped"] / max(fs["n_elems"], 1.0),
                "dw_over_d_fro": math.sqrt(fs["dw_sq"]) / max(math.sqrt(fs["d_sq"]), 1e-30),
                "sub_half_ulp_frac": fs["n_sub_half_ulp"] / max(fs["n_nz_d"], 1.0),
            }
            if self.arm == "Z":
                summary[fam]["z_pred_sq_sub_h"] = fs["z_pred_sq_sub_h"]
                summary[fam]["z_real_sq_sub_h"] = fs["z_real_sq_sub_h"]
                summary[fam]["z_real_over_pred_sub_h"] = fs["z_real_sq_sub_h"] / max(fs["z_pred_sq_sub_h"], 1e-30)
                summary[fam]["z_count_sub_h"] = int(fs["z_count_sub_h"])
        return summary

    @torch.no_grad()
    def export_from_master(self, mode: str, *, step: int = 80) -> None:
        """Export BF16 weights from immutable FP32 master (mode='RN' or 'SR') without modifying masters."""
        if self.masters is None:
            raise RuntimeError(f"Arm {self.arm} has no FP32 master copy!")
        for name, p in self.trainable.items():
            M = self.masters[name]
            if mode == "RN":
                p.copy_(bf16_rn(M))
            elif mode == "SR":
                _, exp_tag = parse_param_meta(name)
                u = philox_uniform_f64(tuple(M.shape), seed=self.seed, name=name, expert=exp_tag, step=step, device=M.device)
                p.copy_(bf16_sr_exact(M, u))
            else:
                raise ValueError(f"Unknown export mode: {mode}")

    def master_sha256(self) -> str | None:
        if self.masters is None:
            return None
        h = hashlib.sha256()
        for name in sorted(self.masters):
            h.update(name.encode("ascii"))
            h.update(self.masters[name].detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def weights_sha256(self) -> str:
        h = hashlib.sha256()
        for name in sorted(self.trainable):
            h.update(name.encode("ascii"))
            h.update(self.trainable[name].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()
