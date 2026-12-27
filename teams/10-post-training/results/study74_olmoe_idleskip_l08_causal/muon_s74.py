"""Study 74 Muon with per-expert step sizes and exact #2349 BF16 stochastic rounding."""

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


Q = math.sqrt((0.50**2 + 0.88**2) / 2.0)
SCHEDULE = {
    f"{arm}_{skip}": ((0.69, 0.69) if arm in "AP" else (1.0, 1.0))
    for skip in (0, 1)
    for arm in "BARP"
}
SCHEDULE.update(Q=(Q, Q), E=(0.50, 0.88), J=(0.88, 0.50))
FIELDS = (
    "zero",
    "warm",
    "zero_hit",
    "hit_zero",
    "warm_idle",
    "cold_idle",
    "skipped",
    "changed_idle",
    "changed_zero",
    "changed_state_zero",
    "survived",
    "state_l2_sq",
    "proposed",
    "other_zero",
    "changed_warm_idle",
    "skipped_state_l2_sq",
)
ARMS = tuple(SCHEDULE)


class Scaling:
    def __init__(self, arm, layers, experts):
        if arm not in ARMS or layers < 2 or layers % 2:
            raise ValueError("arm or depth")
        self.arm = arm
        self.attention = np.repeat(SCHEDULE[arm], layers // 2)
        self.ema = np.zeros((layers, experts))

    def factors(self, counts):
        """Use prior exposure only. Current hits define the normalization set."""
        if (
            counts.shape != self.ema.shape
            or counts.dtype.kind not in "iu"
            or np.any(counts < 0)
        ):
            raise ValueError("traffic")
        active = counts > 0
        den = self.ema.sum(1, keepdims=True)
        p = np.divide(
            counts.shape[1] * self.ema, den, where=den > 0, out=np.ones_like(self.ema)
        )
        w = np.sqrt(np.clip(p, 0.25, 4))
        a = np.ones_like(w)
        if self.arm[0] not in "BA":
            total = (w * active).sum(1, keepdims=True)
            np.divide(w * active.sum(1, keepdims=True), total, out=a, where=active)
        clipped = ((p < 0.25) | (p > 4)) & (self.arm[0] not in "BA")
        self.clipped_mass = float(counts[clipped].sum() / max(counts.sum(), 1))
        self.clipped = float(clipped.mean())
        return self.attention, a

    def after_write(self, counts):
        self.ema = 0.9 * self.ema + 0.1 * counts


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
        self.skip = arm.endswith("_1")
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
        self.cumulative = [0.0, 0.0]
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
    def step(self, counts, weighted=None):
        attn, a = self.scale.factors(counts)
        self.step_count += 1
        scales = torch.as_tensor(
            np.concatenate([attn, a.ravel()]),
            dtype=torch.float32,
            device=self.keys.device,
        )
        routed = scales[len(attn) :].view(a.shape)
        energy = [[], []]
        quarter = [[] for _ in range(4)]
        hit = torch.as_tensor(counts, device=self.keys.device)
        telemetry = [[] for _ in attn]
        motion = []
        finite = []
        masks = [
            view(p.grad, n)[sl].abs().amax((1, 2)) == 0 for p, n, sl, *_ in self.chunks
        ]
        # Transfer one small bitmap per step. Mixed banks never store to idle slices.
        bitmap = torch.cat(masks).cpu().numpy() if self.skip else None
        cursor = 0
        for (p, n, sl, layer, expert, buf, keys), zero in zip(
            self.chunks, masks, strict=True
        ):
            param = view(p, n)[sl]
            grad = view(p.grad, n)[sl]
            live = None
            if self.skip and bitmap[cursor : cursor + len(zero)].any():
                live = torch.as_tensor(
                    np.flatnonzero(~bitmap[cursor : cursor + len(zero)]),
                    device=grad.device,
                )
            cursor += len(zero)
            warm = buf.abs().amax((1, 2)) > 0
            idle = torch.zeros_like(zero) if expert is None else hit[layer, expert] == 0
            skip = zero & self.skip
            previous = buf.clone()
            if live is None:
                buf.lerp_(grad, 1 - BETA_REF)
            elif live.numel():
                buf.index_copy_(
                    0,
                    live,
                    buf.index_select(0, live).lerp_(
                        grad.index_select(0, live), 1 - BETA_REF
                    ),
                )
            grad.lerp_(buf, BETA_REF)
            coef = (
                scales[layer : layer + 1] if expert is None else routed[layer, expert]
            )
            delta = ns5(grad).float() * (-LR * coef[:, None, None])
            if self.skip:
                delta.masked_fill_(skip[:, None, None], 0)
            delta_sq = delta.square().sum()
            if expert is None:
                quarter[4 * layer // len(attn)].append(delta_sq)
            # Squared optimizer displacement, before common decay and rounding.
            energy[int(expert is not None)].append(delta_sq)
            old = param.float()
            new = fused_philox_sr_bf16(
                old * DECAY + delta, *keys, self.step_count, deferred=finite
            )
            if self.skip:
                new = torch.where(skip[:, None, None], param, new)
            # Chunks have at most 2**24 elements. Avoid int64 element buffers.
            changed = (new.view(torch.int16) != param.view(torch.int16)).sum(
                (1, 2), dtype=torch.int32
            )
            state = (previous.view(torch.int16) != buf.view(torch.int16)).sum(
                (1, 2), dtype=torch.int32
            )
            dstate = (previous.float() - buf.float()).square_().sum((1, 2))
            proposed = (delta != 0).sum((1, 2), dtype=torch.int32)
            survives = ((delta != 0) & (new != param)).sum((1, 2), dtype=torch.int32)
            metrics = (
                zero,
                warm,
                idle,
                ~idle & zero,
                idle & zero & warm,
                idle & zero & ~warm,
                skip,
                changed * idle,
                changed * zero,
                state * zero,
                survives,
                dstate,
                proposed,
                zero & ~(idle & warm),
                changed * idle * zero * warm,
                dstate * skip,
            )
            telemetry[layer].append(torch.stack([v.sum().double() for v in metrics]))
            motion.append((new.float() - old).square_().sum())
            if live is None:
                param.copy_(new)
            elif live.numel():
                param.index_copy_(0, live, new.index_select(0, live))
        if not torch.stack(finite).all():
            raise FloatingPointError("nonfinite SR")
        ea, er, m = [float(torch.stack(v).double().sum()) for v in (*energy, motion)]
        norm = math.sqrt(ea + er)
        if not math.isfinite(norm + m):
            raise FloatingPointError("invalid update")
        self.cumulative[0] += ea
        self.cumulative[1] += er
        self.scale.after_write(counts)
        return {
            "hits": counts.tolist(),
            "layer": torch.stack([torch.stack(v).sum(0) for v in telemetry]).tolist(),
            "quarters": [
                float(torch.stack(v).double().sum()) if v else 0.0 for v in quarter
            ],
            "norm": norm,
            "attention": ea,
            "routed": er,
            "attention_total": self.cumulative[0],
            "routed_total": self.cumulative[1],
            "realized": math.sqrt(m),
            "clip": self.scale.clipped,
            "clipped_mass": self.scale.clipped_mass,
            "cv": float(np.mean(counts.std(1) / counts.mean(1).clip(min=1e-12))),
            "weighted_excess": 0.0
            if weighted is None
            else float(np.mean((weighted * (a**2 - 1)).sum(1))),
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
        self.diagnostic = None
        self.reset()

    def reset(self):
        self.records = []
        self.routes = {}
        self.live = None

    def hook(self, i):
        def observe(module, inputs, out):
            logits, weights, ids = out
            if self.diagnostic is not None and self.diagnostic.mask is not None:
                self.diagnostic.add(i, module, inputs[0], logits, ids)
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


class Diagnostics:
    """Sufficient statistics pooled over valid tokens, including batch boundaries."""

    def __init__(self):
        self.rows = {}
        self.mask = None
        self.proposed = {}

    @torch.no_grad()
    def add(self, i, module, h, logits, ids):
        e = logits.size(-1)
        k = ids.size(-1)
        z = logits.float()
        p = z.softmax(-1)
        top = p.topk(k + 1, dim=-1).values
        mask = self.mask.reshape(-1, 1).float()
        proposal = self.proposed.pop(i, ids)

        def hits(indices):
            return z.new_zeros(e).scatter_add_(
                0, indices.flatten(), mask.expand_as(indices).flatten()
            )

        vals = [
            mask.sum(),
            (torch.nn.functional.normalize(h.reshape(len(z), -1).float()) * mask).sum(
                0
            ),
            (p * mask).sum(0),
            (z * mask).sum(0),
            hits(proposal),
            hits(ids),
            ((top[:, k - 1] - top[:, k]) * mask[:, 0]).sum(),
            ((proposal != ids).any(-1) * mask[:, 0]).sum(),
        ]
        if i not in self.rows:
            self.rows[i] = (module, vals)
        else:
            for old, v in zip(self.rows[i][1], vals, strict=True):
                old.add_(v)

    @torch.no_grad()
    def report(self):
        rows = []
        for i, (module, (n, u, p, z, pro, dis, margin, changed)) in sorted(
            self.rows.items()
        ):
            w = module.weight.float()
            norm = u.norm()
            k = module.top_k
            align = (w @ (u / norm.clamp_min(1e-30))).norm() / w.norm().clamp_min(1e-30)
            rows.append(
                torch.cat(
                    [
                        torch.stack(
                            [
                                n,
                                (norm.square() - n) / (n * (n - 1)).clamp_min(1),
                                (p.max() - p.min()) / n,
                                (z.max() - z.min()) / n,
                                len(p) * pro.max() / (k * n),
                                len(p) * dis.max() / (k * n),
                                margin / n,
                                changed,
                                align,
                                norm * w.norm(),
                            ]
                        ),
                        pro,
                        dis,
                    ]
                )
            )
        report = {}
        for i, row in zip(sorted(self.rows), torch.stack(rows).tolist(), strict=True):
            n, rho, offset, raw, a, b, margin, changed, align, den, *hits = row
            report[str(i)] = {
                "n": n,
                "rho": rho if n > 1 else None,
                "offset": offset,
                "raw_range": raw,
                "overload_proposed": a,
                "overload": b,
                "margin": margin,
                "changed_ids": changed,
                "alignment": align if den else None,
                "kappa": None,
                "router_delta": 0,
                "proposed": hits[: len(hits) // 2],
                "dispatched": hits[len(hits) // 2 :],
            }
        return report
