"""Active-step Muon with per-expert step sizes and exact #2349 BF16 stochastic rounding."""

from __future__ import annotations

import hashlib
import math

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
WD = 0.1
NUMEL = np.array(([262144, 65536, 65536, 262144] + [393216] * 48) * 8)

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
    chunk_b = 2
    for s0 in range(0, bsz, chunk_b):
        s1 = min(bsz, s0 + chunk_b)
        u16 = philox4x32_10_batched_u16(k0_vec[s0:s1], k1_vec[s0:s1], step, n_elems)
        chunks.append(sr_bf16_from_u16_s60(v_contig[s0:s1], u16))
    return torch.cat(chunks, dim=0)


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
    return bool(
        parts[2] == "moe" and parts[3] == "experts" and name.endswith(".weight")
    )


def prepare(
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


# Matrix order within a block is q,k,v,o then gate,up,down for each expert.
ATTENTION = np.arange(416) % 52 < 4
LAYERS = np.arange(416) // 52
EXPERT = (np.arange(416) % 52 - 4) // 3


def exposures(live, prefix, supervised):
    counts = np.repeat(np.asarray(live), 3, axis=1)
    attn = np.full((8, 4), prefix)
    attn[-1, [0, 3]] = supervised
    return np.concatenate([attn, counts], axis=1).ravel()


def check_counts(counts):
    x = np.asarray(counts)
    if x.shape != (8, 16) or x.dtype.kind not in "iu" or (x < 0).any():
        raise ValueError("Invalid traffic")
    return x


def zeropower_batched(
    G: torch.Tensor, steps: int = 5, eps: float = 1e-7
) -> torch.Tensor:
    """Approximate orthogonal factor U V^T for a stack G[n, rows, cols] of same-shape 2D matrices."""
    a, b, c = NS_A, NS_B, NS_C
    dtype = torch.bfloat16
    X = G.to(dtype)
    transpose = X.size(1) > 0 and X.size(1) > X.size(2)
    if transpose:
        X = X.transpose(1, 2)
    X = X / (X.flatten(1).norm(dim=1)[:, None, None] + eps)
    for _ in range(steps):
        A = X @ X.transpose(1, 2)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.transpose(1, 2) if transpose else X


def ns5(group):
    # Some CPU builds serialize large BF16 bmm calls. Keep the native
    # arithmetic and distribute independent shape batches across workers.
    if group.is_cuda or group.numel() < 1000000:
        return zeropower_batched(group)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(6) as pool:
        return torch.cat(list(pool.map(zeropower_batched, group.chunk(6))))


ARMS = ("B0", "P", "BR", "PR")
REPLAY = ("BR", "PR")
no_grad = torch.no_grad


def factors(history, chat, arm):
    if arm not in ARMS:
        raise ValueError("arm")
    if arm in ("B0", "BR"):
        return np.ones(416)
    active = check_counts(chat) > 0
    w = load_scores(history)[1]
    a = np.divide(
        w * active.sum(1, keepdims=True),
        (w * active).sum(1, keepdims=True),
        where=active,
        out=np.ones_like(w),
    )
    return np.where(ATTENTION, 0.69, a[LAYERS, EXPERT])


def bits(t):
    return hashlib.sha256(
        t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


class Muon:
    """Only active matrices obtain state. Canonical indices survive compaction."""

    skip_zero_grad = True

    def __init__(self, train, seed, arm, tiny=False):
        self.arm = arm
        self.params = {NAMES.index(n): p for n, p in train}
        if (
            arm not in ARMS
            or not self.params
            or len(self.params) != len(train)
            or len(set(self.params.values())) != len(train)
            or any(
                p.dtype != torch.bfloat16 or p.ndim != 2 for p in self.params.values()
            )
        ):
            raise ValueError("scope")
        if not tiny and (
            list(self.params) != list(range(416))
            or [p.numel() for p in self.params.values()] != NUMEL.tolist()
        ):
            raise ValueError("DR2 scope")
        self.H = np.zeros((8, 16))
        self.state = {}
        self.step_count = 0
        self.device = train[0][1].device
        self.keys = torch.tensor(
            [philox_key_u32_s60(seed, i) for i in range(416)], device=self.device
        )

    def idle(self, i):
        p = self.params[i]
        b = self.state.get(i)
        return [i, p._version, bits(p), None if b is None else [b._version, bits(b)]]

    @no_grad()
    def step(self, chat, replay, draws=None):
        chat, replay = map(check_counts, (chat, replay))
        enabled = chat + (replay if self.arm in REPLAY else 0)
        allowed = np.where(
            ATTENTION, enabled.sum(1)[LAYERS] > 0, enabled[LAYERS, EXPERT] > 0
        )
        present = [i for i, p in self.params.items() if p.grad is not None]
        norms = np.zeros(416)
        if present:
            norms[present] = (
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
            raise FloatingPointError("gradient")
        live = np.flatnonzero(norms > 0).tolist()
        if not allowed[live].all():
            raise ValueError("off-mask gradient")
        self.step_count += 1
        groups = {}
        for i in live:
            p = self.params[i]
            if i not in self.state:
                self.state[i] = torch.zeros_like(p)
            groups.setdefault(p.shape, []).append(i)
        skipped = sorted(set(self.params) - set(live))
        before = self.idle(skipped[self.step_count % len(skipped)]) if skipped else None
        mult = factors(self.H, chat, self.arm)
        self.last_mult = mult
        writes = []
        checks = []
        scales = torch.as_tensor(mult, dtype=torch.float32, device=self.device)
        for (r, c), indices in groups.items():
            chunk = max(1, 12582912 // (r * c))
            for offset in range(0, len(indices), chunk):
                ids = indices[offset : offset + chunk]
                ps = [self.params[i] for i in ids]
                bufs = [self.state[i] for i in ids]
                grads = [p.grad for p in ps]
                torch._foreach_lerp_(bufs, grads, 1.0 - BETA_REF)
                u = ns5(torch.stack(torch._foreach_lerp(grads, bufs, BETA_REF)))
                alpha = -LR * math.sqrt(max(1.0, r / c))
                w = torch.stack(ps).float().mul_(1.0 - LR * WD)
                # Scalar alpha exactly matches the reference add_ for the unit control.
                if np.all(mult[ids] == 1):
                    w.add_(u.float(), alpha=alpha)
                else:
                    scaled = torch.addcmul(
                        w, u.float(), scales[ids, None, None] * alpha
                    )
                    w = torch.where(
                        scales[ids, None, None] == 1,
                        w.add_(u.float(), alpha=alpha),
                        scaled,
                    )
                if draws is None:
                    keys = self.keys[ids].T
                    nxt = fused_philox_sr_bf16(w, *keys, self.step_count)
                else:
                    nxt = sr_bf16_from_u16_s60(
                        w, torch.stack([draws[i] for i in ids]).int()
                    )
                checks.append(torch.isfinite(nxt).all())
                torch._foreach_copy_(ps, list(nxt.unbind()))
                writes.extend(ids)
        if checks and not torch.stack(checks).all():
            raise FloatingPointError("write")
        if before and self.idle(before[0]) != before:
            raise ValueError("idle mutation")
        if sorted(writes) != live:
            raise ValueError("write set")
        self.H = 0.9 * self.H + 0.1 * chat
        return {
            "active": len(live),
            "exposure": np.flatnonzero(allowed).tolist(),
            "gradient": live,
            "writes": sorted(writes),
            "state": sorted(self.state),
            "idle": before,
            "chat": chat.tolist(),
            "replay": replay.tolist(),
        }


def parity(device):
    device = torch.device(device)
    if device.type == "cuda" and not _HAS_TRITON:
        raise RuntimeError("fused kernel missing")
    draws = torch.arange(65536, dtype=torch.int32)
    for val in (
        1.001953125,
        0.9990234375,
        -1.005859375,
        -0.9970703125,
        0.12548828125,
        -0.5,
    ):
        v = torch.full((65536,), val)
        ref = (
            (v.view(torch.int32) >> 16) + (draws < (v.view(torch.int32) & 65535)).int()
        ).short()
        got = sr_bf16_from_u16_s60(v.to(device), draws.to(device))
        if not torch.equal(ref, got.cpu().view(torch.int16)):
            raise ValueError("SR parity")
    keys = torch.tensor([philox_key_u32_s60(7311, i) for i in (0, 13, 415)]).T
    x = torch.randn((3, 128, 512), generator=torch.Generator().manual_seed(73))
    for t in (1, 183, 243):
        if not torch.equal(
            fused_philox_sr_bf16(x, *keys, t),
            fused_philox_sr_bf16(x.to(device), *keys.to(device), t).cpu(),
        ):
            raise ValueError("Philox parity")
    return 65536
