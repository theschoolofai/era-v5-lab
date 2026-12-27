"""Study 70 Muon with per-expert step sizes and exact #2349 BF16 stochastic rounding."""

from __future__ import annotations

import hashlib
import math

import numpy as np
import torch

NS_A = 3.4445
NS_B = -4.7750
NS_C = 2.0315
LR = 0.0001
BETA_REF = 0.95
NORM_EPS = 1e-7
WD = 0.1
DECAY = 1 - LR * WD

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
except ImportError:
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
    *,
    deferred=None,
) -> torch.Tensor:
    """Bit-exact Philox4x32-10 + #2349 BF16_SR on [B, R, C] FP32 tensor.

    Uses a single-pass register-only Triton kernel on CUDA (no intermediate draws)
    and falls back to exact vectorized PyTorch on CPU. Rejects nonfinite inputs/outputs.
    """
    if v_fp32.dtype != torch.float32:
        raise TypeError(f"Expected float32, got {v_fp32.dtype}")
    if deferred is not None:
        deferred.append(torch.isfinite(v_fp32).all())
    elif not bool(torch.isfinite(v_fp32).all().item()):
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
        if deferred is not None:
            deferred.append(torch.isfinite(out).all())
        elif not bool(torch.isfinite(out).all().item()):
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


def match_gain(target, norm):
    if not all(math.isfinite(x) and x > 0 for x in (target, norm)):
        raise ValueError("Invalid step norm")
    g = target / norm
    if not math.isfinite(g) or g <= 0:
        raise ValueError("Invalid gain")
    return g


ARMS = ("B0", "P", "C", "O", "U", "F", "S")
FAN = 0.9322151039


class Scaling:
    def __init__(self, arm, layers, experts):
        if arm not in ARMS:
            raise ValueError("arm")
        self.arm = arm
        self.ema = np.zeros((layers, experts))
        self.ratio = np.ones_like(self.ema)

    def factors(self, counts, alpha=None):
        if (
            counts.shape != self.ema.shape
            or counts.dtype.kind not in "iu"
            or np.any(counts < 0)
        ):
            raise ValueError("traffic")
        active = counts > 0
        den = self.ema.sum(1, keepdims=True)
        e = counts.shape[1]
        p = np.divide(e * self.ema, den, where=den > 0, out=np.ones_like(self.ema))
        w = np.sqrt(np.clip(p, 0.25, 4))
        a = np.ones_like(w)
        if self.arm == "S":
            p = self.next_ratio(counts)
            a = np.clip(np.sqrt(p), 0.5, 2.0)
        elif self.arm not in ("B0", "U"):
            total = (w * active).sum(1, keepdims=True)
            np.divide(w * active.sum(1, keepdims=True), total, out=a, where=active)
        clipped = (p < 0.25) | (p > 4)
        self.clipped_mass = (
            float(counts[clipped].sum() / max(counts.sum(), 1))
            if self.arm not in ("B0", "U")
            else 0.0
        )
        self.clipped = (
            float(np.mean((p < 0.25) | (p > 4))) if self.arm not in ("B0", "U") else 0.0
        )
        attention = {"P": 0.69, "U": 0.69, "S": FAN, "F": FAN}.get(self.arm, 1.0)
        return attention if alpha is None else alpha, a

    def next_ratio(self, c):
        den = c.sum(1, keepdims=True)
        r = np.divide(c * c.shape[1], den, out=np.ones_like(self.ratio), where=den > 0)
        return 0.9 * self.ratio + 0.1 * r

    def after_write(self, counts):
        self.ema = 0.9 * self.ema + 0.1 * counts
        self.ratio = self.next_ratio(counts)


def ns5(x):
    if x.dtype != torch.bfloat16:
        raise TypeError("BF16 direction")
    transpose = x.shape[-2] > x.shape[-1]
    if transpose:
        x = x.mT
    x = x / (torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True) + NORM_EPS)
    for _ in range(5):
        gram = x @ x.mT
        x = NS_A * x + (NS_B * gram + NS_C * (gram @ gram)) @ x
    return x.mT if transpose else x


def entries(model):
    """Physical views use expert-major gate/up pairs and a separate down stack."""
    e = model.config.num_experts
    model.requires_grad_(False)
    blocks = []
    for i, layer in enumerate(model.model.layers):
        start = i * (4 + 3 * e)
        attention = [getattr(layer.self_attn, k + "_proj").weight for k in "qkvo"]
        for j, p in enumerate(attention):
            if p.ndim != 2:
                raise ValueError("attention")
            blocks.append((p, i, [start + j], None))
        experts = layer.mlp.experts
        gate, down = experts.gate_up_proj, experts.down_proj
        if (
            down.ndim != 3
            or down.shape[0] != e
            or gate.shape != (e, 2 * down.shape[2], down.shape[1])
        ):
            raise ValueError("expert layout")
        for param, projs in [(gate, [0, 1]), (down, [2])]:
            ids = [start + 4 + 3 * j + k for j in range(e) for k in projs]
            blocks.append((param, i, ids, np.repeat(np.arange(e), len(projs))))
    for p, *_ in blocks:
        if not p.is_contiguous() or p.dtype != torch.bfloat16:
            raise ValueError("precision/layout")
        p.requires_grad_(True)
    return blocks


def frozen(model):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            h.update(name.encode())
            h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy())
    return h.hexdigest()


def view(p, n):
    return p.view(n, -1, p.shape[-1])


class Muon:
    def __init__(self, model, arm, seed):
        self.blocks = entries(model)
        self.scale = Scaling(arm, len(model.model.layers), model.config.num_experts)
        self.matrices = sum(len(b[2]) for b in self.blocks)
        self.momentum = [torch.zeros_like(p) for p, *_ in self.blocks]
        self.keys = torch.tensor(
            [philox_key_u32_s60(seed, i) for i in range(self.matrices)],
            device=model.device,
            dtype=torch.int64,
        )
        self.step_count = 0
        self.chunks = []
        for (p, layer, ids, expert), buf in zip(
            self.blocks, self.momentum, strict=True
        ):
            n = len(ids)
            size = max(1, (1 << 24) // (p.numel() // n))
            for j in range(0, n, size):
                sl = slice(j, j + size)
                self.chunks.append(
                    (
                        p,
                        n,
                        sl,
                        layer,
                        None
                        if expert is None
                        else torch.as_tensor(expert[sl], device=model.device),
                        view(buf, n)[sl],
                        self.keys[ids[sl]].T.contiguous(),
                    )
                )

    @torch.no_grad()
    def coverage(self):
        norms = torch.cat(
            [view(p.grad, len(ids)).abs().amax((1, 2)) for p, _, ids, _ in self.blocks]
        )
        return int(((norms > 0) & norms.isfinite()).sum())

    @torch.no_grad()
    def step(self, counts, target=None, weighted=None, alpha=None):
        if (target is not None) != (self.scale.arm == "C"):
            raise ValueError("P target required only on C")
        self.step_count += 1
        attn, a = self.scale.factors(counts, alpha)
        scales = torch.as_tensor(
            np.concatenate([[attn], a.ravel()]),
            dtype=torch.float32,
            device=self.keys.device,
        )
        energies = []
        staged = []
        # Reuse gradient storage for BF16 NS5 outputs until C has its global norm.
        for p, n, sl, layer, expert, buf, keys in self.chunks:
            grad = view(p.grad, n)[sl]
            buf.lerp_(grad, 1 - BETA_REF)
            grad.lerp_(buf, BETA_REF)
            grad.copy_(ns5(grad))
            coef = (
                scales[:1]
                if expert is None
                else scales[1:].view(a.shape)[layer, expert]
            )
            delta = grad.float() * (-LR * coef[:, None, None])
            energies.append(delta.square_().sum())
            staged.append((view(p, n)[sl], grad, coef, keys, expert is None))
        raw = math.sqrt(float(torch.stack(energies).double().sum()))
        if not math.isfinite(raw) or raw <= 0:
            raise FloatingPointError("invalid norm")
        g = 1.0 if target is None else match_gain(target, raw)
        energy = [[], []]
        motion = []
        finite = []
        for param, direction, coef, keys, is_attention in staged:
            delta = direction.float() * (-LR * coef[:, None, None])
            if target is not None:
                delta.mul_(g)
            energy[int(not is_attention)].append(delta.square().sum())
            old = param.float()
            new = fused_philox_sr_bf16(
                old * DECAY + delta, *keys, self.step_count, deferred=finite
            )
            motion.append((new.float() - old).square_().sum())
            param.copy_(new)
        if not torch.stack(finite).all():
            raise FloatingPointError("nonfinite SR")
        ea, er, m = [float(torch.stack(v).double().sum()) for v in (*energy, motion)]
        norm = math.sqrt(ea + er)
        error = 0.0 if target is None else abs(norm / target - 1)
        if error >= 1e-5 or not math.isfinite(norm + m):
            raise FloatingPointError("control or SR motion")
        self.scale.after_write(counts)
        excess = (
            0.0
            if weighted is None
            else float(np.mean((weighted * ((g * a) ** 2 - 1)).sum(1)))
        )
        return {
            "norm": norm,
            "raw": raw,
            "g": g,
            "error": error,
            "attention": ea,
            "routed": er,
            "realized": math.sqrt(m),
            "clip": self.scale.clipped,
            "clipped_mass": self.scale.clipped_mass,
            "cv": float(np.mean(counts.std(1) / counts.mean(1))),
            "weighted_excess": excess,
        }


class Traffic:
    """Observe only while the caller is inside the original forward."""

    def __init__(self, model):
        self.e = model.config.num_experts
        self.k = model.config.num_experts_per_tok
        self.layers = len(model.model.layers)
        self.live = None
        self.force = False
        self.capture = False
        self.handles = [
            block.mlp.gate.register_forward_hook(self.hook(i))
            for i, block in enumerate(model.model.layers)
        ]
        self.reset()

    def reset(self):
        self.records = []
        self.routes = {}
        self.live = None

    def hook(self, i):
        def observe(module, inputs, out):
            logits, weights, ids = out
            if self.force:
                ids = torch.arange(ids.numel(), device=ids.device).view_as(ids) % self.e
                weights = torch.full_like(weights, 1 / self.k)
            if self.capture:
                self.routes[i] = ids.detach()
            if self.live is not None:
                mask = self.live[int(i == self.layers - 1)].reshape(-1, 1)
                index = ids.reshape(-1)
                hits = ids.new_zeros(self.e).scatter_add_(
                    0, index, mask.expand_as(ids).long().flatten()
                )
                mass = weights.new_zeros(self.e, dtype=torch.float32).scatter_add_(
                    0, index, (weights.detach().float().square() * mask).flatten()
                )
                self.records.append((i, hits, mass, mask.sum()))
            return logits, weights, ids

        return observe

    def finish(self, microbatches):
        if [x[0] for x in self.records] != list(range(self.layers)) * microbatches:
            raise ValueError("missing or repeated exposure")

        def total(j):
            return (
                torch.stack([r[j] for r in self.records])
                .view(microbatches, self.layers, -1)
                .sum(0)
                .cpu()
                .numpy()
            )

        hits, mass, t = map(total, (1, 2, 3))
        if (t <= 0).any() or not np.array_equal(hits.sum(1, keepdims=True), self.k * t):
            raise ValueError("exposure")
        return hits, mass / t
