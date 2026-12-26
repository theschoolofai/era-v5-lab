from __future__ import annotations

import hashlib
import math

import numpy as np
import torch
from torch import nn

NS_COEFFS = (3.4445, -4.7750, 2.0315)
LR = 1e-4
MOMENTUM = 0.95
NORM_EPS = 1e-7
CLIP_LO = math.log(0.5)
CLIP_HI = math.log(1.5)
PPO_EPS = 0.2

import re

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


def philox_key_u32(seed: int, matrix_idx: int) -> tuple[int, int]:
    """Deterministic 64-bit Philox key from ASCII f'S64|{seed}|{matrix_idx}'."""
    digest = hashlib.sha256(f"S64|{seed}|{matrix_idx}".encode("ascii")).digest()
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


def sr_bf16_from_u16(v_fp32: torch.Tensor, u16_i32: torch.Tensor) -> torch.Tensor:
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
except (ImportError, OSError):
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

    Uses a single-pass register-only Triton kernel on CUDA without materializing random words in global memory
    and falls back to exact vectorized PyTorch on CPU. Rejects nonfinite inputs/outputs.
    """
    if v_fp32.dtype != torch.float32:
        raise TypeError(f"Expected float32, got {v_fp32.dtype}")
    if not bool(torch.isfinite(v_fp32).all().item()):
        raise FloatingPointError("Nonfinite FP32 proposed weight before BF16_SR")

    if v_fp32.is_cuda and not _HAS_TRITON:
        raise RuntimeError("Triton required for CUDA")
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
        chunks.append(sr_bf16_from_u16(v_contig[s0:s1], u16))
    return torch.cat(chunks, dim=0)


def compute_group_advantages(rewards: torch.Tensor) -> torch.Tensor:
    """rewards: [G, K] -> A_i = (r_i - p) / sqrt(p*(1-p) + 1e-8) in FP64 -> FP32."""
    r = rewards.double()
    p = r.mean(dim=-1, keepdim=True)
    denom = torch.sqrt(p * (1.0 - p) + 1e-8)
    adv = (r - p) / denom
    # Exact zero for unanimous groups
    unanimous = r.max(dim=-1, keepdim=True).values == r.min(dim=-1, keepdim=True).values
    adv = torch.where(unanimous, torch.zeros_like(adv), adv)
    return adv.to(dtype=rewards.dtype if rewards.is_floating_point() else torch.float32)


def compute_rlsd_multipliers(
    delta: torch.Tensor,
    valid_mask: torch.Tensor,
    adv: torch.Tensor,
    step: int,
    *,
    arm: str,
    seed: int = 0,
    problem_ids: list[int] | None = None,
    draw_ids: list[int] | None = None,
) -> torch.Tensor:
    """Compute token credit multipliers m_it for G, S, D, or P.

    delta: [N, T] detached log pi_b(y|Q,ref,y_<t) - b_it
    valid_mask: [N, T] bool (True on valid response tokens incl. EOS, False on prompt/pad)
    adv: [N] scalar group advantage A_i
    step: 1..24
    """
    if arm not in {"S", "P", "D", "G"} or not 1 <= step <= 24:
        raise ValueError("invalid arm or update")
    N, _T = delta.shape
    if arm == "G":
        return torch.where(
            valid_mask, torch.ones_like(delta), torch.zeros_like(delta)
        ).detach()

    lam = (25.0 - float(step)) / 24.0
    # Mask non-valid entries BEFORE arithmetic so NaN padding never leaks
    safe_delta = torch.where(
        valid_mask, delta.double(), torch.zeros_like(delta, dtype=torch.float64)
    )
    sign_a = torch.sign(adv.double())[:, None]  # +1, -1, or 0
    clipped = torch.clamp(sign_a * safe_delta, CLIP_LO, CLIP_HI)
    u = (1.0 - lam) + lam * torch.exp(clipped)
    u = torch.where(valid_mask, u, torch.zeros_like(u))

    lengths = valid_mask.sum(dim=-1, keepdim=True).clamp_min(1).double()
    mean_u = u.sum(dim=-1, keepdim=True) / lengths
    q = torch.where(valid_mask, u / mean_u.clamp_min(1e-30), torch.zeros_like(u))

    if arm == "P":
        q_out = torch.zeros_like(q)
        for i in range(N):
            idx = torch.where(valid_mask[i])[0]
            L = int(idx.numel())
            if L <= 1:
                q_out[i, idx] = q[i, idx]
            else:
                pid = problem_ids[i] if problem_ids is not None else i
                did = draw_ids[i] if draw_ids is not None else 0
                shift = stream_randint(1, L, "perm", seed, (step - 1) // 12, pid, did)
                vals = q[i, idx]
                q_out[i, idx] = torch.roll(vals, shifts=shift, dims=0)
        q = q_out

    return q.to(dtype=delta.dtype).detach()


def rlsd_surrogate_loss(
    logp_theta: torch.Tensor,
    logp_b: torch.Tensor,
    valid_mask: torch.Tensor,
    adv: torch.Tensor,
    mult: torch.Tensor,
    *,
    denom_responses: float = 64.0,
) -> torch.Tensor:
    """Compute -(1/denom_responses) sum_i (1/L_i) sum_t min(rho*H, clip(rho, 0.8, 1.2)*H).

    Masks padding BEFORE arithmetic so NaN/Inf in padded positions cannot contaminate loss or grads.
    """
    zero_l = torch.zeros_like(logp_theta)
    zero_b = torch.zeros_like(logp_b)
    safe_l = torch.where(valid_mask, logp_theta, zero_l)
    safe_b = torch.where(valid_mask, logp_b.detach(), zero_b)
    safe_m = torch.where(valid_mask, mult.detach(), torch.zeros_like(mult))

    rho = torch.exp(safe_l - safe_b)
    H = (adv.detach()[:, None] * safe_m).detach()
    surr1 = rho * H
    surr2 = torch.clamp(rho, 1.0 - PPO_EPS, 1.0 + PPO_EPS) * H
    tok_obj = torch.where(
        valid_mask, torch.minimum(surr1, surr2), torch.zeros_like(surr1)
    )

    lengths = valid_mask.sum(dim=-1).clamp_min(1).to(dtype=logp_theta.dtype)
    per_resp = tok_obj.sum(dim=-1) / lengths
    return -per_resp.sum() / float(denom_responses)


def ns5_bf16(Z_bf16: torch.Tensor) -> torch.Tensor:
    """Exact 5-iteration BF16 Keller-Jordan NS5 per the locked design."""
    transposed = Z_bf16.shape[-2] > Z_bf16.shape[-1]
    Y = Z_bf16.mT if transposed else Z_bf16
    # FP32 norm, then BF16 X = BF16(Z / (norm_F(Z) + 1e-7))
    norm = torch.linalg.vector_norm(Y.float(), dim=(-2, -1), keepdim=True)
    X = (Y.float() / (norm + NORM_EPS)).to(torch.bfloat16).contiguous()
    a, b, c = NS_COEFFS
    for _ in range(5):
        V = X @ X.mT
        X = a * X + (b * V + c * (V @ V)) @ X
    return X.mT if transposed else X


class StrictMuonOnlyBF16SR:
    """100% Muon-only BF16_SR optimizer on attention + individual expert 2D weights (0 AdamW, 0 masters)."""

    def __init__(self, model: nn.Module, *, seed: int, lr: float = LR):
        self.model = model
        self.seed = int(seed)
        self.lr = float(lr)
        self.step_count = 0

        # Freeze forbidden parameters first; allow ONLY attention & individual expert 2D weights
        self.entries: list[
            tuple[str, torch.Tensor]
        ] = []  # (logical_name, 2D view/param)
        self.banks: list[
            tuple[str, nn.Parameter, list[tuple[str, torch.Tensor]], bool]
        ] = []
        self.frozen_names: list[str] = []

        physical = set()
        logical = set()
        layers = model.config.num_hidden_layers
        experts = model.config.num_experts
        expected_ids = {
            (i, -1, proj) for i in range(layers) for proj in ("q", "k", "v", "o")
        } | {
            (i, e, proj)
            for i in range(layers)
            for e in range(experts)
            for proj in ("gate", "up", "down")
        }

        for name, p in model.named_parameters():
            individual = re.fullmatch(
                r"model\.layers\.\d+\.(?:self_attn\.[qkvo]_proj|mlp\.experts\.\d+\.(?:gate|up|down)_proj)\.weight",
                name,
            )
            packed = re.fullmatch(
                r"model\.layers\.\d+\.mlp\.experts\.(gate_up_proj|down_proj)", name
            )
            if not individual and not packed:
                p.requires_grad_(False)
                self.frozen_names.append(name)
                continue
            if p.dtype != torch.bfloat16 or p.ndim != (3 if packed else 2):
                raise ValueError(f"Bad projection {name}")
            p.requires_grad_(True)
            physical.add(id(p))
            layer = int(name.split(".")[2])
            if individual:
                components = name.split(".")
                expert = -1 if components[3] == "self_attn" else int(components[5])
                logical.add((layer, expert, components[-2].removesuffix("_proj")))
                self.entries.append((name, p))
            else:
                both = packed[1] == "gate_up_proj"
                if both and p.shape[1] % 2:
                    raise ValueError("odd packed gate/up projection")
                logical.update(
                    (layer, i, proj)
                    for i in range(p.shape[0])
                    for proj in (("gate", "up") if both else ("down",))
                )
                views = self._bank_views(name, p.detach(), both)
                self.entries.extend(views)
                self.banks.append((name, p, views, both))
        owners = {id(p) for _, p in self.entries if isinstance(p, nn.Parameter)}
        owners.update(id(p) for _, p, _, _ in self.banks)
        assert (
            owners == physical == {id(p) for p in model.parameters() if p.requires_grad}
        )
        expected = model.config.num_hidden_layers * (4 + 3 * model.config.num_experts)
        if len(self.entries) != expected or logical != expected_ids:
            raise ValueError("incomplete expert or attention inventory")
        self.keys = {
            n: philox_key_u32(self.seed, i) for i, (n, _) in enumerate(self.entries)
        }
        # BF16 momentum M_0 = 0 per logical 2D matrix
        self.momentum: dict[str, torch.Tensor] = {
            lname: torch.zeros_like(w, dtype=torch.bfloat16)
            for lname, w in self.entries
        }
        # Group logical entries by exact 2D shape for fast batched GPU NS5
        self.by_shape: dict[tuple[int, int], list[tuple[str, torch.Tensor]]] = {}
        for lname, w in self.entries:
            self.by_shape.setdefault((int(w.shape[0]), int(w.shape[1])), []).append(
                (lname, w)
            )

    @staticmethod
    def _bank_views(
        name: str, bank: torch.Tensor, is_gate_up: bool
    ) -> list[tuple[str, torch.Tensor]]:
        out: list[tuple[str, torch.Tensor]] = []
        for ei, exp_mat in enumerate(bank.unbind(0)):
            if is_gate_up:
                g_view, u_view = exp_mat.chunk(2, dim=0)
                out.append((f"{name}.e{ei}.gate", g_view))
                out.append((f"{name}.e{ei}.up", u_view))
            else:
                out.append((f"{name}.e{ei}.down", exp_mat))
        return out

    def frozen_sha256(self):
        params = dict(self.model.named_parameters())
        return {
            n: hashlib.sha256(
                params[n].detach().contiguous().view(torch.uint8).cpu().numpy()
            ).hexdigest()
            for n in self.frozen_names
        }

    @torch.no_grad()
    def step(self, *, probe_only=False) -> None:
        """Execute one BF16 Muon + #2349 BF16_SR update across all trainable 2D matrices.

        Applies even to zero-gradient matrices with momentum per the locked design.
        """
        # Preflight executes the same kernels without committing a fit step.
        s = self.step_count + 1

        # Build gradient map for all logical 2D entries
        grad_map: dict[str, torch.Tensor | None] = {}
        for lname, w in self.entries:
            if isinstance(w, nn.Parameter):
                grad_map[lname] = w.grad
        for bname, bank_p, views, is_gu in self.banks:
            if bank_p.grad is None:
                for lname, _ in views:
                    grad_map[lname] = None
            else:
                g_views = self._bank_views(bname, bank_p.grad.detach(), is_gu)
                for (lname, _), (_, gw) in zip(views, g_views):
                    grad_map[lname] = gw

        for group in self.by_shape.values():
            for start in range(0, len(group), 8):
                entries = group[start : start + 8]
                weights = torch.stack([p for _, p in entries])
                grads = torch.stack(
                    [
                        grad_map[n] if grad_map[n] is not None else torch.zeros_like(p)
                        for n, p in entries
                    ]
                ).float()
                mom = torch.stack([self.momentum[n] for n, p in entries]).float()
                mom = (0.95 * mom + 0.05 * grads).bfloat16()
                z = (0.05 * grads + 0.95 * mom.float()).bfloat16()
                update = ns5_bf16(z)
                keys = torch.tensor(
                    [self.keys[n] for n, p in entries], device=weights.device
                )
                new = fused_philox_sr_bf16(
                    weights.float() - self.lr * update.float(), *keys.T, s
                )
                if probe_only:
                    continue
                for (n, p), m, w in zip(entries, mom, new):
                    p.copy_(w)
                    self.momentum[n].copy_(m)
        if not probe_only:
            self.step_count = s
            self.model.zero_grad(set_to_none=True)


def generator(*parts):
    key = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return np.random.Generator(np.random.Philox(int.from_bytes(key, "little")))


def stream_randint(low, high, *parts):
    return int(generator(*parts).integers(low, high))


def sr_fixture():
    bits = [
        0,
        -2147483648,
        1,
        -2147483647,
        0x3F800000,
        0x3F803FFF,
        -1082114048,
        65535,
        65536,
        0x3F80FFFF,
        -1082130431,
    ]
    return (
        torch.tensor(bits * 95, dtype=torch.int32).view(torch.float32).reshape(1, 1, -1)
    )


def scalar_sr_bits(bits, matrix_idx, step, index, seed=6420):
    """Independent unsigned Python Philox4x32-10 and #2349, returning BF16 bits."""
    mask = (1 << 32) - 1
    raw = hashlib.sha256(f"S64|{seed}|{matrix_idx}".encode()).digest()
    key = int.from_bytes(raw[:8], "little")
    a, b, c, d = step & mask, step >> 32, index & mask, index >> 32
    for r in range(10):
        k = (key + r * 0x9E3779B9) & mask
        l = ((key >> 32) + r * 0xBB67AE85) & mask
        hi_a, lo_a = divmod(a * 0xD2511F53, 1 << 32)
        hi_c, lo_c = divmod(c * 0xCD9E8D57, 1 << 32)
        a, b, c, d = hi_c ^ b ^ k, lo_c, hi_a ^ d ^ l, lo_a
    upper, remainder = divmod(bits & mask, 65536)
    return upper + int((a >> 16) < remainder)


SR_SHAPES = ((4, 13, 29), (4, 1024, 773), (4, 2048, 2048))


def verify_sr_fixture(shape, device):
    batch, rows, cols = shape
    n = rows * cols
    keys = torch.tensor([philox_key_u32(6420, i) for i in range(batch)], device=device)
    # Check every bit. Large banks have exact BF16 interiors (no random
    # dependence) and scalar-oracled, nontrivial probes across every block.
    positions = (
        np.arange(n)
        if n < 4096
        else np.unique(
            np.concatenate(
                [
                    np.arange(256),
                    np.arange(n - 256, n),
                    np.arange(1023, n, 1024),
                    np.arange(1024, n, 1024),
                    np.arange(509, n, 1024),
                ]
            )
        )
    )
    patterns = np.array(
        [
            0,
            0x80000000,
            1,
            0x80000001,
            0x7FFFFF,
            0x807FFFFF,
            0x00010000,
            0x80010000,
            0x3F800000,
            0xBF800000,
            0x3F808000,
            0xBF808000,
            0x3F80FFFF,
            0xBF800001,
            0x3F804000,
            0xBF80C000,
            0x3F7FFFFF,
        ],
        dtype=np.uint32,
    )
    probes = np.resize(patterns, positions.size)
    bits = np.full((batch, n), 0x3F800000, dtype=np.uint32)
    bits[:, positions] = probes
    x = torch.from_numpy(bits.view(np.float32)).reshape(shape).to(device)
    for step in (1, 17):
        expected = np.full((batch, n), 0x3F80, dtype=np.uint16)
        for i in range(batch):
            expected[i, positions] = [
                scalar_sr_bits(v, i, step, j)
                for j, v in zip(positions.tolist(), probes.tolist())
            ]
        actual = fused_philox_sr_bf16(x, *keys.T, step)
        if not np.array_equal(
            actual.view(torch.int16).cpu().numpy().view(np.uint16).reshape(batch, n),
            expected,
        ):
            raise ValueError(f"stochastic rounding parity failed: {shape} step={step}")


def verify_gpu_sr_parity():
    if not _HAS_TRITON or not torch.cuda.is_available():
        raise RuntimeError("GPU Triton parity requires CUDA")
    for shape in SR_SHAPES:
        verify_sr_fixture(shape, "cuda")
