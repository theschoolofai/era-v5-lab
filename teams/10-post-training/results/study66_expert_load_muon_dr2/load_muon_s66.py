"""Active-step Muon with per-expert step sizes and exact #2349 BF16 stochastic rounding."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
import torch
from torch import nn

NS_A = 3.4445
NS_B = -4.7750
NS_C = 2.0315
LR = 0.001
BETA_REF = 0.95
LOG_BETA_REF = math.log(BETA_REF)
NORM_EPS = 1e-7
ARMS = ("B0", "G", "E", "F", "R", "O")

# Philox4x32-10 constants (Salmon et al. SC11)
_M0 = 0xD2511F53
_M1 = 0xCD9E8D57
_W0 = 0x9E3779B9
_W1 = 0xBB67AE85
_M0_LO, _M0_HI = _M0 & 0xFFFF, _M0 >> 16
_M1_LO, _M1_HI = _M1 & 0xFFFF, _M1 >> 16
_MASK32 = 0xFFFFFFFF


def _mulhilo32_i64(
    c: torch.Tensor, m_lo: int, m_hi: int
) -> tuple[torch.Tensor, torch.Tensor]:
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
    c1 = torch.full(
        (bsz, n_elems), (step >> 32) & _MASK32, dtype=torch.int64, device=dev
    )
    idx = (
        torch.arange(n_elems, dtype=torch.int64, device=dev)
        .unsqueeze(0)
        .expand(bsz, n_elems)
    )
    c2 = idx & _MASK32
    c3 = (idx >> 32) & _MASK32

    rk0 = k0_vec.to(torch.int64).unsqueeze(1)
    rk1 = k1_vec.to(torch.int64).unsqueeze(1)
    for _ in range(10):
        hi0, lo0 = _mulhilo32_i64(c0, _M0_LO, _M0_HI)
        hi1, lo1 = _mulhilo32_i64(c2, _M1_LO, _M1_HI)
        c0, c1, c2, c3 = (
            (hi1 ^ c1 ^ rk0) & _MASK32,
            lo1,
            (hi0 ^ c3 ^ rk1) & _MASK32,
            lo0,
        )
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
        offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(
            tl.int64
        )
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

    Uses a single-pass register-only Triton kernel on CUDA (no intermediate draws)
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


def ns5_batched_fp32(
    X: torch.Tensor, bc: torch.Tensor, eps: float = NORM_EPS
) -> torch.Tensor:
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


def is_s60_trainable_name(name: str) -> bool:
    parts = name.split(".")
    if len(parts) < 4 or parts[0] != "blocks":
        return False
    if (
        parts[2] == "attn"
        and parts[3] in ("q", "k", "v", "o")
        and name.endswith(".weight")
    ):
        return True
    if parts[2] == "moe" and parts[3] == "experts" and name.endswith(".weight"):
        return True
    return False


def prepare_dr2_study66_model(
    lm: nn.Module,
) -> tuple[list[tuple[str, nn.Parameter]], list[str]]:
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
    if [n for n, _ in trainables] != NAMES or frozen_all_sha256(lm) != FROZEN:
        raise ValueError("Unexpected trainable list or frozen parameters")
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


FROZEN = "855773c7bd92ed87cb2bda6fc30c0e25f65e2f26b60dd76f16577d7ede45e189"
NAMES = [
    f"blocks.{layer}.{suffix}.weight"
    for layer in range(8)
    for suffix in (
        [f"attn.{proj}" for proj in "qkvo"]
        + [
            f"moe.experts.{e}.{proj}"
            for e in range(16)
            for proj in ("gate", "up", "down")
        ]
    )
]


def load_scores(counts):
    c = np.asarray(counts, dtype=np.float64)
    if c.shape != (8, 16) or not np.isfinite(c).all() or (c < 0).any():
        raise ValueError("Invalid route counts")
    den = c.sum(1, keepdims=True)
    p = np.divide(16 * c, den, where=den > 0, out=np.ones_like(c))
    forward = np.sqrt(np.clip(p, 0.25, 4))
    return p, forward


def static_scores(counts):
    p, forward = load_scores(counts)
    reverse = np.empty_like(p)
    np.put_along_axis(
        reverse, np.argsort(p, axis=1, kind="stable"), np.sort(forward)[:, ::-1], axis=1
    )
    return p, forward, reverse


def audit_static(counts):
    p, f, r = static_scores(counts)
    cov_f, cov_r = [
        ((p - 1) * (w - w.mean(axis=1, keepdims=True))).mean(1) for w in (f, r)
    ]
    if (
        p.std() < 0.30
        or not (cov_f > 0).all()
        or not (cov_r < 0).all()
        or not np.array_equal(np.sort(f), np.sort(r))
    ):
        raise ValueError("Static load veto")
    return dict(
        cv=float(p.std()),
        cov_f=cov_f.tolist(),
        cov_r=cov_r.tolist(),
        same_multiset=True,
    )


SHRINK = 0.8518
# Matrix order within a block is q,k,v,o then gate,up,down for each expert.
ATTENTION = np.arange(416) % 52 < 4
LAYERS = np.arange(416) // 52
EXPERT = (np.arange(416) % 52 - 4) // 3


def exposures(live, prefix, supervised):
    counts = np.repeat(np.asarray(live), 3, axis=1)
    attn = np.full((8, 4), prefix)
    attn[-1, [0, 3]] = supervised
    return np.concatenate([attn, counts], axis=1).ravel()


class Scaling:
    def __init__(self, arm, static):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.p, self.forward, self.reverse = static_scores(static)
        self.ema = np.zeros((8, 16), dtype=np.float64)
        ranks = np.argsort(np.argsort(self.p, axis=1, kind="stable"), axis=1)
        self.quartile = ranks[LAYERS, EXPERT] // 4
        self.quartile[ATTENTION] = -1

    def raw(self):
        if self.arm == "O":
            return load_scores(self.ema)[1]
        if self.arm == "F":
            return self.forward
        if self.arm == "R":
            return self.reverse
        return np.full_like(self.p, SHRINK if self.arm in ("G", "E") else 1.0)

    def advance(self, live, active):
        # Read only history for O. The current forward determines eligibility, not raw scores.
        w = self.raw()
        attn = SHRINK if self.arm == "G" else 1.0
        mu = np.where(ATTENTION, attn, w[LAYERS, EXPERT])
        routed = active & ~ATTENTION
        errors = []
        cast = []
        sizes = []
        for layer in range(8):
            mask = routed & (LAYERS == layer)
            sizes.append(int(mask.sum()))
            if not sizes[-1]:
                continue
            target = SHRINK if self.arm in ("G", "E") else 1.0
            if self.arm in ("F", "R", "O"):
                mu[mask] /= mu[mask].mean()
            errors.append(abs(mu[mask].mean() - target))
            cast.append(
                abs(mu[mask].astype(np.float32).mean(dtype=np.float64) - target)
            )
        mean_error = float(max(errors, default=0))
        cast_error = float(max(cast, default=0))
        if mean_error > 1e-12 or cast_error > 1e-7 or not np.isfinite(mu).all():
            raise ValueError("Active-set mean mismatch")
        corr = None
        if self.arm == "O":
            if w.std() and self.forward.std():
                corr = float(np.corrcoef(w.ravel(), self.forward.ravel())[0, 1])
            self.ema = 0.9 * self.ema + 0.1 * live
        mean_sq = float(np.mean(mu[routed] ** 2)) if routed.any() else 0.0
        return mu, dict(
            q=1.0,
            attention_mu=attn,
            active_by_layer=sizes,
            mean_error=mean_error,
            cast_error=cast_error,
            mean_mu2=mean_sq,
            of_correlation=corr,
            rms_shift=math.sqrt(mean_sq) - 1 if routed.any() else None,
        )


class Study66MuonOptimizer:
    """Shape-batched, zero-master Muon with an active-step clock."""

    def __init__(self, trainables, *, arm, seed, static):
        self.ids = np.array([NAMES.index(n) for n, p in trainables])
        self.params = [p for _, p in trainables]
        if len(set(self.ids)) != len(self.params) or any(
            p.ndim != 2 or p.dtype != torch.bfloat16 for p in self.params
        ):
            raise ValueError("Invalid trainables")
        self.scale = Scaling(arm, static)
        self.m_bufs = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]
        self.tau = [0.0] * len(self.params)
        self.keys = torch.tensor(
            [philox_key_u32_s60(seed, i) for i in range(len(self.params))],
            dtype=torch.int64,
        )
        self.step_count = self.ns_calls = self.rng_draws = 0

    @torch.no_grad()
    def step(self, live, prefix, supervised):
        self.step_count += 1
        exp = exposures(live, prefix, supervised)
        active = np.zeros(416, dtype=bool)
        present = [i for i, p in enumerate(self.params) if p.grad is not None]
        if present:
            norms = (
                torch.stack(
                    torch._foreach_norm(
                        [self.params[i].grad for i in present], float("inf")
                    )
                )
                .float()
                .cpu()
                .numpy()
            )
            if not np.isfinite(norms).all():
                raise FloatingPointError("Nonfinite gradient")
            idx = self.ids[present]
            active[idx] = (norms > 0) & (exp[idx] > 0)
        mu, stats = self.scale.advance(live, active)
        stats.update(
            step=self.step_count,
            active_matrices=int(active.sum()),
            active_bits=np.packbits(active).tobytes().hex(),
            live=live.tolist(),
        )
        by_shape = {}
        for i in np.flatnonzero(active[self.ids]).tolist():
            by_shape.setdefault(self.params[i].shape, []).append(i)
        norms_sq = np.zeros((416, 2))
        for shape, indices in by_shape.items():
            # Bound scratch space even if every expert is active.
            chunk = max(1, 16_777_216 // shape.numel())
            for start in range(0, len(indices), chunk):
                ids = indices[start : start + chunk]
                norms_sq[self.ids[ids]] = self._update(ids, mu[self.ids[ids]])
        quartiles = []
        for q in range(4):
            mask = active & (self.scale.quartile == q)
            proposed, realized = np.sqrt(norms_sq[mask].sum(axis=0))
            quartiles.append(
                dict(
                    n=int(mask.sum()),
                    proposed=float(proposed),
                    realized=float(realized),
                )
            )
        return dict(stats, quartiles=quartiles)

    def _update(self, ids, mu):
        params = [self.params[i] for i in ids]
        dev = params[0].device
        grads = torch.stack([p.grad for p in params]).float()
        momentum = torch.stack([self.m_bufs[i] for i in ids])
        a = 1.0 - BETA_REF
        momentum.add_(grads - momentum, alpha=a)
        torch._foreach_copy_([self.m_bufs[i] for i in ids], list(momentum.unbind()))
        x = momentum.mul_(BETA_REF).add_(grads, alpha=a)
        del grads
        for i in ids:
            self.tau[i] += 1.0
        bc = torch.tensor(
            [-math.expm1(self.tau[i] * LOG_BETA_REF) for i in ids],
            dtype=torch.float32,
            device=dev,
        )
        direction = ns5_batched_fp32(x, bc)
        self.ns_calls += len(ids)
        delta = (
            (-LR)
            * torch.as_tensor(mu, dtype=torch.float32, device=dev).view(-1, 1, 1)
            * direction
        )
        old = torch.stack(params).float()
        keys = self.keys[ids].T.contiguous().to(dev)
        new = fused_philox_sr_bf16(old + delta, keys[0], keys[1], self.step_count)
        self.rng_draws += new.numel()
        torch._foreach_copy_(params, list(new.unbind()))
        return (
            torch.stack(
                [x.square().sum((1, 2)) for x in (delta, new.float() - old)], dim=1
            )
            .cpu()
            .numpy()
        )
