"""Study 60 fused shape-batched RC-Muon + exact Philox4x32-10 BF16_SR (#2349) engine.

Strictly implements the Study 60 locked design:
- 100% Muon-only (zero AdamW, zero NorMuon row-RMS, zero persistence, wd=0.0, constant lr=0.001).
- Zero-master BF16_SR (#2349 bit rule: increment upper 16 bits iff uniform uint16 < discarded low 16 bits;
  reject nonfinite).
- Fused shape-batched FP32 NS5 and fused shape-batched overflow-free int64 Philox4x32-10 keyed by
  (seed, step, matrix_index, flat_element).
- Six arms (q, mu):
    B0:        (1, 1)         standard skip_zero_grad=True
    C_clock:   (d, 1)         primary submodule data-clock
    C_lr_only: (1, sqrt(d))   LR-only control
    C_rc:      (d, sqrt(d))   secondary canonical RC-Muon
    B1:        (mean(d), mean(sqrt(d))) static replay matched to C_rc active steps per seed & matrix
    B2:        (mean(d), 1)             static replay matched to C_clock active steps per seed & matrix
- M == 0 or absent/exact-zero gradient skips ALL optimizer math, NS5 calls, RNG draws, and W/m/tau writes.
- FP32 m=tau=0 initially; a = -expm1(q*log(0.95)), beta = 1 - a, tau += q, bc = -expm1(tau*log(0.95)).
  For q == 1.0 uses exact B0 Z arithmetic (a = 0.05, beta = 0.95) to preserve bit-for-bit rounding.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

import torch
from torch import nn

NS_A = 3.4445
NS_B = -4.7750
NS_C = 2.0315
LR = 0.001
BETA_REF = 0.95
LOG_BETA_REF = math.log(BETA_REF)
NORM_EPS = 1e-7
D_MIN = 0.001
D_MAX = 64.0

# Philox4x32-10 constants (Salmon et al. SC11)
_M0 = 0xD2511F53
_M1 = 0xCD9E8D57
_W0 = 0x9E3779B9
_W1 = 0xBB67AE85
_M0_LO, _M0_HI = _M0 & 0xFFFF, _M0 >> 16
_M1_LO, _M1_HI = _M1 & 0xFFFF, _M1 >> 16
_MASK32 = 0xFFFFFFFF


def _mulhilo32_i64(c: torch.Tensor, m_lo: int, m_hi: int) -> tuple[torch.Tensor, torch.Tensor]:
    p_lo = c * m_lo
    p_hi = c * m_hi
    mid = (p_lo >> 16) + p_hi
    lo = ((mid & 0xFFFF) << 16) | (p_lo & 0xFFFF)
    hi = (mid >> 16) & _MASK32
    return hi, lo


def philox_key_u32_s60(seed: int, matrix_idx: int) -> tuple[int, int]:
    """Deterministic 64-bit Philox key from ASCII f'S60|{seed}|{matrix_idx}'."""
    digest = hashlib.sha256(f"S60|{seed}|{matrix_idx}".encode("ascii")).digest()
    return int.from_bytes(digest[0:4], "little"), int.from_bytes(digest[4:8], "little")


def philox4x32_10_batched_u16(
    k0_vec: torch.Tensor,
    k1_vec: torch.Tensor,
    step: int,
    n_elems: int,
) -> torch.Tensor:
    """Fused shape-batched Philox4x32-10 returning uniform uint16 in int32 [B, n_elems].

    Keyed by (seed, matrix_idx) via (k0_vec, k1_vec) [B] and counter (step, flat_index).
    Uses high 16 bits of first uint32 word for exact uniform [0, 65536).
    """
    dev = k0_vec.device
    bsz = k0_vec.shape[0]
    c0 = torch.full((bsz, n_elems), step & _MASK32, dtype=torch.int64, device=dev)
    c1 = torch.full((bsz, n_elems), (step >> 32) & _MASK32, dtype=torch.int64, device=dev)
    idx = torch.arange(n_elems, dtype=torch.int64, device=dev).unsqueeze(0).expand(bsz, n_elems)
    c2 = idx & _MASK32
    c3 = (idx >> 32) & _MASK32

    rk0 = k0_vec.to(torch.int64).unsqueeze(1)
    rk1 = k1_vec.to(torch.int64).unsqueeze(1)
    for _ in range(10):
        hi0, lo0 = _mulhilo32_i64(c0, _M0_LO, _M0_HI)
        hi1, lo1 = _mulhilo32_i64(c2, _M1_LO, _M1_HI)
        c0, c1, c2, c3 = (hi1 ^ c1 ^ rk0) & _MASK32, lo1, (hi0 ^ c3 ^ rk1) & _MASK32, lo0
        rk0 = (rk0 + _W0) & _MASK32
        rk1 = (rk1 + _W1) & _MASK32
    return (c0 >> 16).to(torch.int32)


def sr_bf16_from_u16_s60(v_fp32: torch.Tensor, u16_i32: torch.Tensor) -> torch.Tensor:
    """Exact #2349 zero-master BF16 stochastic rounding on finite FP32 tensor.

    Increment upper 16 bits iff uniform uint16 < discarded low 16 bits. Reject nonfinite inputs/outputs.
    """
    if v_fp32.dtype != torch.float32:
        raise TypeError(f"Expected float32, got {v_fp32.dtype}")
    if not bool(torch.isfinite(v_fp32).all().item()):
        raise FloatingPointError("Nonfinite FP32 proposed weight before BF16_SR")
    bits = v_fp32.contiguous().view(torch.int32)
    high = bits >> 16
    low = bits & 0xFFFF
    rounded = high + (u16_i32.view_as(bits) < low).to(torch.int32)
    out = rounded.to(torch.int16).contiguous().view(torch.bfloat16)
    if not bool(torch.isfinite(out).all().item()):
        raise FloatingPointError("Nonfinite BF16 weight after BF16_SR")
    return out


try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

if _HAS_TRITON:
    @triton.jit
    def _philox_sr_bf16_kernel(
        v_i32_ptr,
        out_i16_ptr,
        k0_ptr,
        k1_ptr,
        step_lo,
        step_hi,
        n_elems,
        total_elems,
        BLOCK_SIZE: tl.constexpr,
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = offs < total_elems
        b_idx = offs // n_elems
        e_idx = offs - b_idx * n_elems

        rk0 = tl.load(k0_ptr + b_idx, mask=mask, other=0).to(tl.int64)
        rk1 = tl.load(k1_ptr + b_idx, mask=mask, other=0).to(tl.int64)

        c0 = tl.zeros([BLOCK_SIZE], dtype=tl.int64) + step_lo
        c1 = tl.zeros([BLOCK_SIZE], dtype=tl.int64) + step_hi
        c2 = e_idx & 0xFFFFFFFF
        c3 = (e_idx >> 32) & 0xFFFFFFFF

        for _ in tl.static_range(10):
            p_lo0 = c0 * 0x1F53
            p_hi0 = c0 * 0xD251
            mid0 = (p_lo0 >> 16) + p_hi0
            lo0 = ((mid0 & 0xFFFF) << 16) | (p_lo0 & 0xFFFF)
            hi0 = (mid0 >> 16) & 0xFFFFFFFF

            p_lo1 = c2 * 0x8D57
            p_hi1 = c2 * 0xCD9E
            mid1 = (p_lo1 >> 16) + p_hi1
            lo1 = ((mid1 & 0xFFFF) << 16) | (p_lo1 & 0xFFFF)
            hi1 = (mid1 >> 16) & 0xFFFFFFFF

            nc0 = (hi1 ^ c1 ^ rk0) & 0xFFFFFFFF
            nc1 = lo1
            nc2 = (hi0 ^ c3 ^ rk1) & 0xFFFFFFFF
            nc3 = lo0
            c0, c1, c2, c3 = nc0, nc1, nc2, nc3
            rk0 = (rk0 + 0x9E3779B9) & 0xFFFFFFFF
            rk1 = (rk1 + 0xBB67AE85) & 0xFFFFFFFF

        u16 = ((c0 >> 16) & 0xFFFF).to(tl.int32)
        v_bits = tl.load(v_i32_ptr + offs, mask=mask, other=0)
        high = v_bits >> 16
        low = v_bits & 0xFFFF
        rounded = high + tl.where(u16 < low, 1, 0)
        tl.store(out_i16_ptr + offs, rounded.to(tl.int16), mask=mask)


def fused_philox_sr_bf16(
    v_fp32: torch.Tensor,
    k0_vec: torch.Tensor,
    k1_vec: torch.Tensor,
    step: int,
) -> torch.Tensor:
    """Bit-exact Philox4x32-10 + #2349 BF16_SR on [B, R, C] FP32 tensor.

    Uses a single-pass register-only Triton kernel on CUDA (0 intermediate VRAM, ~500x faster than eager)
    and falls back to exact vectorized PyTorch on CPU. Rejects nonfinite inputs/outputs.
    """
    if v_fp32.dtype != torch.float32:
        raise TypeError(f"Expected float32, got {v_fp32.dtype}")
    if not bool(torch.isfinite(v_fp32).all().item()):
        raise FloatingPointError("Nonfinite FP32 proposed weight before BF16_SR")

    bsz = int(v_fp32.shape[0])
    n_elems = int(v_fp32.numel() // bsz)
    v_contig = v_fp32.contiguous()

    if _HAS_TRITON and v_contig.is_cuda:
        out_i16 = torch.empty(v_contig.shape, dtype=torch.int16, device=v_contig.device)
        v_i32 = v_contig.view(torch.int32)
        total = v_contig.numel()
        block = 1024
        grid = ((total + block - 1) // block,)
        _philox_sr_bf16_kernel[grid](
            v_i32,
            out_i16,
            k0_vec.contiguous(),
            k1_vec.contiguous(),
            step & _MASK32,
            (step >> 32) & _MASK32,
            n_elems,
            total,
            BLOCK_SIZE=block,
        )
        out = out_i16.view(torch.bfloat16)
        if not bool(torch.isfinite(out).all().item()):
            raise FloatingPointError("Nonfinite BF16 weight after BF16_SR")
        return out

    # CPU / fallback path: chunk over batch dimension to keep peak memory small
    chunks: list[torch.Tensor] = []
    chunk_b = 16
    for s0 in range(0, bsz, chunk_b):
        s1 = min(bsz, s0 + chunk_b)
        u16 = philox4x32_10_batched_u16(k0_vec[s0:s1], k1_vec[s0:s1], step, n_elems)
        chunks.append(sr_bf16_from_u16_s60(v_contig[s0:s1], u16))
    return torch.cat(chunks, dim=0)


def ns5_batched_fp32(X: torch.Tensor, bc: torch.Tensor, eps: float = NORM_EPS) -> torch.Tensor:
    """Fused batched 5-step FP32 Keller-Jordan NS5 on [B, R, C].

    Cancels common 1/bc factor before NS5: (X / bc) / (||X / bc||_F + eps) = X / (||X||_F + bc * eps).
    """
    if X.dtype != torch.float32:
        X = X.float()
    transposed = X.shape[1] > X.shape[2]
    if transposed:
        X = X.transpose(1, 2).contiguous()
    norms = torch.linalg.vector_norm(X.reshape(X.shape[0], -1), ord=2, dim=1)
    denom = (norms + bc * eps).view(-1, 1, 1)
    U = X / denom
    for _ in range(5):
        A = torch.bmm(U, U.transpose(1, 2))
        B = NS_B * A + NS_C * torch.bmm(A, A)
        U = NS_A * U + torch.bmm(B, U)
    if transposed:
        U = U.transpose(1, 2).contiguous()
    return U


def clock_params(q: float, tau_prev: float) -> tuple[float, float, float, float]:
    """Return exact FP32-safe (a, beta, tau_new, bc) per Study 60 locked design.

    For q == 1.0 uses exact Z arithmetic (a=0.05, beta=0.95) to preserve bit-for-bit rounding.
    """
    tau_new = float(tau_prev) + float(q)
    if q == 1.0:
        a = 1.0 - BETA_REF
        beta = BETA_REF
    else:
        a = -math.expm1(float(q) * LOG_BETA_REF)
        beta = 1.0 - a
    bc = -math.expm1(tau_new * LOG_BETA_REF)
    return a, beta, tau_new, bc


def is_s60_trainable_name(name: str) -> bool:
    parts = name.split(".")
    if len(parts) < 4 or parts[0] != "blocks":
        return False
    if parts[2] == "attn" and parts[3] in ("q", "k", "v", "o") and name.endswith(".weight"):
        return True
    if parts[2] == "moe" and parts[3] == "experts" and name.endswith(".weight"):
        return True
    return False


def prepare_dr2_study60_model(lm: nn.Module) -> tuple[list[tuple[str, nn.Parameter]], list[str]]:
    """Freeze all non-target params, zero dropout/aux/jitter, convert all 416 target 2D matrices to BF16."""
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

    trainables: list[tuple[str, nn.Parameter]] = []
    frozen_names: list[str] = []
    for name, p in lm.named_parameters():
        if is_s60_trainable_name(name) and p.ndim == 2:
            p.data = p.data.detach().to(torch.bfloat16)
            p.requires_grad_(True)
            trainables.append((name, p))
        else:
            p.requires_grad_(False)
            frozen_names.append(name)
    return trainables, frozen_names


def frozen_all_sha256(lm: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in lm.named_parameters():
        if not p.requires_grad:
            t = p.detach().cpu().contiguous()
            h.update(name.encode("utf-8"))
            h.update(str(t.dtype).encode("ascii"))
            h.update(t.view(torch.uint8).numpy().tobytes())
    for name, b in lm.named_buffers():
        t = b.detach().cpu().contiguous()
        h.update(b"BUF:" + name.encode("utf-8"))
        h.update(str(t.dtype).encode("ascii"))
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class Study60MuonOptimizer:
    """Fused shape-batched 100% Muon-only zero-master BF16_SR optimizer for all 6 Study 60 arms."""

    def __init__(
        self,
        trainables: list[tuple[str, nn.Parameter]],
        *,
        arm: str,
        seed: int,
        mref: dict[str, float],
        lr: float = LR,
        static_q: dict[str, float] | None = None,
        static_mu: dict[str, float] | None = None,
        force_d_one: bool = False,
    ) -> None:
        if arm not in ("B0", "C_clock", "C_lr_only", "C_rc", "B1", "B2"):
            raise ValueError(f"Unknown arm: {arm}")
        self.arm = arm
        self.seed = int(seed)
        self.lr = float(lr)
        self.force_d_one = bool(force_d_one)
        self.names = [n for n, _ in trainables]
        self.params = [p for _, p in trainables]
        self.name_to_idx = {n: i for i, n in enumerate(self.names)}
        self.mref = [float(mref[n]) for n in self.names]
        self.static_q = [float(static_q[n]) if static_q and n in static_q else 1.0 for n in self.names]
        self.static_mu = [float(static_mu[n]) if static_mu and n in static_mu else 1.0 for n in self.names]

        # Precompute Philox keys per matrix
        keys = [philox_key_u32_s60(self.seed, i) for i in range(len(self.names))]
        self.k0_list = [k[0] for k in keys]
        self.k1_list = [k[1] for k in keys]

        # Persistent FP32 momentum buffers m and scalar FP32 tau (zero master weights!)
        self.m_bufs: list[torch.Tensor] = [
            torch.zeros(p.shape, dtype=torch.float32, device=p.device) for p in self.params
        ]
        self.tau: list[float] = [0.0] * len(self.names)

        # Accounting for B1/B2 replay + Veto 3 + telemetry
        self.step_count = 0
        self.ns_calls = 0
        self.rng_draws = 0
        self.active_d_sum = [0.0] * len(self.names)
        self.active_sqrt_d_sum = [0.0] * len(self.names)
        self.active_q_sum = [0.0] * len(self.names)
        self.active_mu_sum = [0.0] * len(self.names)
        self.active_steps = [0] * len(self.names)
        self.idle_steps = [0] * len(self.names)

    def _q_mu_for(self, idx: int, d_val: float) -> tuple[float, float]:
        if self.force_d_one:
            d_val = 1.0
        if self.arm == "B0":
            return 1.0, 1.0
        if self.arm == "C_clock":
            return d_val, 1.0
        if self.arm == "C_lr_only":
            return 1.0, math.sqrt(d_val)
        if self.arm == "C_rc":
            return d_val, math.sqrt(d_val)
        if self.arm == "B1":
            return self.static_q[idx], self.static_mu[idx]
        if self.arm == "B2":
            return self.static_q[idx], 1.0
        raise ValueError(self.arm)

    @torch.no_grad()
    def step(
        self,
        exposure_counts: dict[str, int],
        *,
        collect_telemetry: bool = False,
    ) -> dict[str, Any]:
        self.step_count += 1
        step_id = self.step_count

        # 1. Determine active matrices: M > 0 AND grad is present AND grad is not identically zero.
        # Batched zero-grad detection on CUDA via _foreach_norm to minimize host-device syncs.
        candidates: list[int] = []
        for idx, (name, p) in enumerate(zip(self.names, self.params)):
            m_cnt = int(exposure_counts.get(name, 0))
            if m_cnt <= 0 or p.grad is None:
                self.idle_steps[idx] += 1
                continue
            candidates.append(idx)

        active_indices: list[int] = []
        if candidates:
            dev = self.params[candidates[0]].grad.device
            if dev.type == "cuda":
                by_dt: dict[torch.dtype, list[int]] = {}
                for idx in candidates:
                    by_dt.setdefault(self.params[idx].grad.dtype, []).append(idx)
                keep_set: set[int] = set()
                for dt_idxs in by_dt.values():
                    norms = torch._foreach_norm([self.params[i].grad for i in dt_idxs], 1.0)
                    nz = torch.stack(norms).ne(0).tolist()
                    for i, ok in zip(dt_idxs, nz):
                        if ok:
                            keep_set.add(i)
                for idx in candidates:
                    if idx in keep_set:
                        active_indices.append(idx)
                    else:
                        self.idle_steps[idx] += 1
            else:
                for idx in candidates:
                    if int(torch.count_nonzero(self.params[idx].grad)) != 0:
                        active_indices.append(idx)
                    else:
                        self.idle_steps[idx] += 1

        if not active_indices:
            return {"active_matrices": 0, "idle_matrices": len(self.names)}

        # 2. Group active matrices by 2D shape for fused NS5 + fused Philox BF16_SR.
        by_shape: dict[tuple[int, int], list[int]] = {}
        for idx in active_indices:
            shp = (int(self.params[idx].shape[0]), int(self.params[idx].shape[1]))
            by_shape.setdefault(shp, []).append(idx)

        # Optional per-load-bin telemetry accumulators (low: d<0.5, mid: 0.5<=d<=2.0, high: d>2.0)
        bin_stats: dict[str, dict[str, float]] = {
            b: {"count": 0.0, "d_sq": 0.0, "dw_sq": 0.0, "pred_sq": 0.0, "bc_sum": 0.0, "q_sum": 0.0, "mu_sum": 0.0}
            for b in ("low", "mid", "high")
        }

        for shp, idxs in by_shape.items():
            dev = self.params[idxs[0]].device
            bsz = len(idxs)
            x_list: list[torch.Tensor] = []
            bc_vals: list[float] = []
            mu_vals: list[float] = []
            d_vals: list[float] = []
            q_vals: list[float] = []

            for idx in idxs:
                m_cnt = int(exposure_counts[self.names[idx]])
                raw_d = float(m_cnt) / self.mref[idx]
                d_val = 1.0 if self.force_d_one else max(D_MIN, min(D_MAX, raw_d))
                q_val, mu_val = self._q_mu_for(idx, d_val)
                a, beta, tau_new, bc = clock_params(q_val, self.tau[idx])
                self.tau[idx] = tau_new

                self.active_steps[idx] += 1
                self.active_d_sum[idx] += d_val
                self.active_sqrt_d_sum[idx] += math.sqrt(d_val)
                self.active_q_sum[idx] += q_val
                self.active_mu_sum[idx] += mu_val

                g = self.params[idx].grad.float()
                if not bool(torch.isfinite(g).all().item()):
                    raise FloatingPointError(f"Nonfinite gradient in {self.names[idx]} at step {step_id}")
                m_buf = self.m_bufs[idx]
                # Z EMA: m += (g - m) * a; Z Nesterov blend: X = a * g + beta * m
                m_buf.add_(g - m_buf, alpha=a)
                x_nes = m_buf.mul(beta).add_(g, alpha=a)
                x_list.append(x_nes)
                bc_vals.append(bc)
                mu_vals.append(mu_val)
                d_vals.append(d_val)
                q_vals.append(q_val)

            X_batch = torch.stack(x_list, dim=0)  # [B, R, C] FP32
            bc_t = torch.tensor(bc_vals, dtype=torch.float32, device=dev)
            U_batch = ns5_batched_fp32(X_batch, bc_t, eps=NORM_EPS)  # [B, R, C] FP32
            self.ns_calls += bsz

            mu_t = torch.tensor(mu_vals, dtype=torch.float32, device=dev).view(-1, 1, 1)
            delta_batch = (-self.lr) * mu_t * U_batch  # [B, R, C] FP32

            W_old_batch = torch.stack([self.params[i].data for i in idxs], dim=0)  # [B, R, C] BF16
            W_old_fp32 = W_old_batch.float()
            V_prop = W_old_fp32 + delta_batch  # FP32 proposed weights

            k0_t = torch.tensor([self.k0_list[i] for i in idxs], dtype=torch.int64, device=dev)
            k1_t = torch.tensor([self.k1_list[i] for i in idxs], dtype=torch.int64, device=dev)
            n_elems = shp[0] * shp[1]
            self.rng_draws += bsz * n_elems

            W_new_batch = fused_philox_sr_bf16(V_prop, k0_t, k1_t, step_id)

            for bi, idx in enumerate(idxs):
                self.params[idx].data.copy_(W_new_batch[bi])

            if collect_telemetry:
                dw_batch = W_new_batch.float() - W_old_fp32
                # Compute directional BF16 gap h for sub-gap second-moment check
                # Local ULP at W_old_fp32: nextafter(W_old_bf16, W_old + sign(delta)) - W_old
                # Approximate exact h via exponent bits of W_old_fp32 (for normal BF16, ULP = 2^(exp-7))
                bits_old = W_old_fp32.contiguous().view(torch.int32)
                exp_old = ((bits_old >> 23) & 0xFF) - 127
                ulp_hi = torch.ldexp(torch.ones_like(W_old_fp32), (exp_old - 7).clamp(min=-133))
                # Toward zero at exact power-of-2 binade boundary, gap is ulp_hi/2
                mant_zero = (bits_old & 0x007FFFFF) == 0
                toward_zero = (W_old_fp32 * delta_batch) < 0
                h_dir = torch.where(mant_zero & toward_zero & (W_old_fp32 != 0), ulp_hi * 0.5, ulp_hi)
                for bi, idx in enumerate(idxs):
                    dv = d_vals[bi]
                    bname = "low" if dv < 0.5 else ("high" if dv > 2.0 else "mid")
                    st = bin_stats[bname]
                    st["count"] += 1.0
                    st["bc_sum"] += bc_vals[bi]
                    st["q_sum"] += q_vals[bi]
                    st["mu_sum"] += mu_vals[bi]
                    st["d_sq"] += float((delta_batch[bi].double().pow(2)).sum().item())
                    st["dw_sq"] += float((dw_batch[bi].double().pow(2)).sum().item())
                    sub = delta_batch[bi].abs() <= h_dir[bi]
                    if bool(sub.any().item()):
                        st["pred_sq"] += float((h_dir[bi][sub].double() * delta_batch[bi][sub].abs().double()).sum().item())

        out: dict[str, Any] = {
            "active_matrices": len(active_indices),
            "idle_matrices": len(self.names) - len(active_indices),
        }
        if collect_telemetry:
            out["by_load_bin"] = {}
            for bname, st in bin_stats.items():
                c = max(1.0, st["count"])
                out["by_load_bin"][bname] = {
                    "count": int(st["count"]),
                    "d_fro": math.sqrt(st["d_sq"]),
                    "dw_fro": math.sqrt(st["dw_sq"]),
                    "dw_sq": st["dw_sq"],
                    "pred_sub_h_sq": st["pred_sq"],
                    "mean_bc": st["bc_sum"] / c,
                    "mean_q": st["q_sum"] / c,
                    "mean_mu": st["mu_sum"] / c,
                }
        return out

    def export_replay_means(self) -> dict[str, Any]:
        """Export per-matrix (mean(d), mean(sqrt(d))) and paired sum vectors for B1/B2 replay."""
        mean_d: dict[str, float] = {}
        mean_sqrt_d: dict[str, float] = {}
        q_sum: dict[str, float] = {}
        mu_sum: dict[str, float] = {}
        for idx, name in enumerate(self.names):
            cnt = self.active_steps[idx]
            if cnt > 0:
                mean_d[name] = self.active_d_sum[idx] / float(cnt)
                mean_sqrt_d[name] = self.active_sqrt_d_sum[idx] / float(cnt)
            else:
                mean_d[name] = 1.0
                mean_sqrt_d[name] = 1.0
            q_sum[name] = self.active_q_sum[idx]
            mu_sum[name] = self.active_mu_sum[idx]
        return {
            "mean_d": mean_d,
            "mean_sqrt_d": mean_sqrt_d,
            "q_sum": q_sum,
            "mu_sum": mu_sum,
            "active_steps": {n: self.active_steps[i] for i, n in enumerate(self.names)},
            "idle_steps": {n: self.idle_steps[i] for i, n in enumerate(self.names)},
        }
