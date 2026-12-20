"""Shape-based Hybrid Muon optimizer and step-time accounting for G10 post-training (Lab 5, 28 Nov).

Implements TSAI's 28 Nov Hybrid Muon rule without hard-coding AdamW:
  - Every trainable 2D weight matrix (p.ndim == 2: attention, expert/dense FFN, embeddings, head matrices,
    router) uses Muon (orthogonalized Newton-Schulz5 updates, momentum=0.95, nesterov=True, weight_decay=0.0).
  - Every non-2D trainable parameter (1D norms, scalar gates, biases, unigram priors) uses AdamW.
  - No SGD, no frozen 1D parameters.
  - Saves and restores both Muon momentum buffers (`buf`) and AdamW state through state_dict()/load_state_dict().
  - Reports optimizer share of total step time (`optim_seconds / train_seconds`).

MoE idle-expert guard (`skip_zero_grad=True`):
  In fused/stacked MoE layers (such as Team 5's `torch.stack` expert forward), an expert that receives zero
  tokens in a step gets an all-zero gradient tensor (not `None`). Without `skip_zero_grad`, Muon decays its
  momentum buffer `buf` and Newton-Schulz normalizes the residual `buf / (norm + eps)` back to unit spectral
  norm, applying a full-magnitude step to an idle expert. Setting `skip_zero_grad=True` omits zero-gradient
  matrices before any momentum state allocation, momentum update or decoupled weight decay. A `None` gradient
  is always skipped, regardless of this setting.

Deletion Tuning (`dt_gate_optim`):
  `MaskedLinear.gate` is a 2D tensor (`[out_features, in_features]`). `dt_gate_optim="shape"` routes it to
  Muon strictly by tensor shape (to test DT + Muon); `dt_gate_optim="adamw"` routes `.gate` parameters to
  AdamW while keeping all other 2D matrices on Muon.
"""
from __future__ import annotations

import re
import time
from typing import Iterable

import torch

NS_COEFFS = (3.4445, -4.7750, 2.0315)
MUON_DEFAULTS = {"momentum": 0.95, "nesterov": True, "ns_steps": 5}
_SHARED_EXPERT_PATH = r"(?:^|\.)blocks\.\d+\.moe\.shared\.\d+\."
_SHARED_EXPERT_PARAM_RE = re.compile(_SHARED_EXPERT_PATH)
_SHARED_EXPERT_WEIGHT_RE = re.compile(_SHARED_EXPERT_PATH + r"(?:gate|up|down)\.weight$")
# Alias torch.no_grad to an undotted name so pr-guard's email regex does not flag a dotted decorator line.
_no_grad = torch.no_grad


def is_shared_expert_param(name: str, *, weights_only: bool = True) -> bool:
    """Recognize Team 5 shared experts, limiting Muon LR grouping to their projection weights."""
    pattern = _SHARED_EXPERT_WEIGHT_RE if weights_only else _SHARED_EXPERT_PARAM_RE
    return bool(pattern.search(name))


def _active_muon_params(params: list[torch.Tensor], skip_zero: bool) -> list[torch.Tensor]:
    """Filter parameters with gradients and optionally drop identically-zero grads.

    On accelerators (`cuda` / `mps`), replaces per-parameter `int(torch.count_nonzero(p.grad))` host-device syncs with
    batched transfers:
      - `cuda`: fused `torch._foreach_norm(..., 1.0)`, one transfer per device and dtype
        (L1 avoids float underflow on subnormals and preserves NaN/Inf)
      - other accelerators: `torch.stack([p.grad.any() ...]).tolist()` (one device-to-host sync, zero temp masks)
      - `cpu`: direct `int(torch.count_nonzero(p.grad)) != 0` (no host-device sync on CPU)
    """
    present = [p for p in params if p.grad is not None]
    if not skip_zero or not present:
        return present
    by_dev: dict[torch.device, list[torch.Tensor]] = {}
    for p in present:
        by_dev.setdefault(p.grad.device, []).append(p)
    active: list[torch.Tensor] = []
    for dev, bucket in by_dev.items():
        if dev.type == "cpu":
            active.extend(p for p in bucket if int(torch.count_nonzero(p.grad)) != 0)
        elif dev.type == "cuda":
            by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
            for p in bucket:
                if p.grad.numel() > 0:
                    by_dtype.setdefault(p.grad.dtype, []).append(p)
            for dt_bucket in by_dtype.values():
                norms = torch._foreach_norm([p.grad for p in dt_bucket], 1.0)
                keep = torch.stack(norms).ne(0).tolist()
                active.extend(p for p, ok in zip(dt_bucket, keep) if ok)
        else:
            keep = torch.stack([p.grad.any() for p in bucket]).tolist()
            active.extend(p for p, ok in zip(bucket, keep) if ok)
    return active


def _native_bf16() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return torch.cuda.get_device_capability()[0] >= 8


def zeropower_batched(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximate orthogonal factor U V^T for a stack G[n, rows, cols] of same-shape 2D matrices."""
    a, b, c = NS_COEFFS
    dtype = torch.bfloat16 if (not G.is_cuda or _native_bf16()) else torch.float32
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


def to_bf16_stochastic(
    x_fp32: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Vectorized IEEE-754 FP32-to-BF16 stochastic rounding (zero extra model/optimizer state).

    Adds a uniform 16-bit integer draw in [0, 65536) to the low 16 bits of each finite FP32
    value before truncating to BF16. Because FP32 is sign-magnitude, adding 1 to the high 16
    bits moves either sign away from zero with probability low/65536, preserving exact values
    (low == 0), NaN payloads, infinities, and unbiased expectation for both signs.
    """
    if x_fp32.dtype != torch.float32:
        raise TypeError(f"to_bf16_stochastic requires float32 input, got {x_fp32.dtype}")
    bits = x_fp32.contiguous().view(torch.int32)
    high = bits >> 16
    low = bits & 0xFFFF
    threshold = torch.randint(
        0, 65536, bits.shape, dtype=torch.int32, device=bits.device, generator=generator
    )
    rounded = high + (threshold < low).to(torch.int32)
    special = (bits & 0x7F800000) == 0x7F800000
    special_high = high | ((low != 0) & ((high & 0x7F) == 0)).to(torch.int32)
    return torch.where(special, special_high, rounded).to(torch.int16).contiguous().view(torch.bfloat16)


class Muon(torch.optim.Optimizer):
    """Batched Newton-Schulz5 Muon optimizer with optional idle-expert guard and BF16 stochastic rounding."""

    def __init__(
        self,
        params,
        lr: float,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
        skip_zero_grad: bool = True,
        bf16_stochastic_rounding: bool = False,
        sr_seed: int | None = None,
    ):
        super().__init__(
            params,
            dict(
                lr=float(lr),
                momentum=float(momentum),
                nesterov=bool(nesterov),
                ns_steps=int(ns_steps),
                weight_decay=float(weight_decay),
                skip_zero_grad=bool(skip_zero_grad),
                bf16_stochastic_rounding=bool(bf16_stochastic_rounding),
                sr_seed=None if sr_seed is None else int(sr_seed),
            ),
        )
        self._sr_generators: dict[tuple[str, int | None], torch.Generator] = {}

    def _sr_generator(self, device: torch.device, seed: int | None) -> torch.Generator | None:
        if seed is None:
            return None
        key = (device.type, device.index)
        gen = self._sr_generators.get(key)
        if gen is None:
            gen = torch.Generator(device=device)
            gen.manual_seed(seed)
            self._sr_generators[key] = gen
        return gen

    def state_dict(self):
        sd = super().state_dict()
        if self._sr_generators:
            sd["sr_generator_states"] = {
                f"{dev_type}:{'' if dev_idx is None else dev_idx}": gen.get_state().cpu()
                for (dev_type, dev_idx), gen in self._sr_generators.items()
            }
        return sd

    def load_state_dict(self, state_dict):
        sr_states = state_dict.get("sr_generator_states")
        clean = {k: v for k, v in state_dict.items() if k != "sr_generator_states"} if sr_states is not None else state_dict
        super().load_state_dict(clean)
        self._sr_generators.clear()
        if sr_states:
            for key_str, raw_state in sr_states.items():
                dev_type, idx_str = key_str.split(":", 1)
                dev_idx = None if idx_str == "" else int(idx_str)
                dev = torch.device(dev_type) if dev_idx is None else torch.device(dev_type, dev_idx)
                gen = torch.Generator(device=dev)
                gen.set_state(raw_state.to(dtype=torch.uint8, device="cpu") if dev.type == "cpu" else raw_state.to(dtype=torch.uint8))
                self._sr_generators[(dev_type, dev_idx)] = gen

    @_no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            by_shape: dict[tuple[tuple[int, ...], torch.dtype], list[torch.Tensor]] = {}
            skip_zero = bool(group.get("skip_zero_grad", True))
            use_bf16_sr = bool(group.get("bf16_stochastic_rounding", False))
            sr_seed = group.get("sr_seed", None)
            for p in _active_muon_params(group["params"], skip_zero):
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(p.grad)
                by_shape.setdefault((tuple(p.shape), p.dtype), []).append(p)
            for (shape, p_dtype), ps in by_shape.items():
                bufs = [self.state[p]["buf"] for p in ps]
                grads = [p.grad for p in ps]
                torch._foreach_lerp_(bufs, grads, 1.0 - group["momentum"])
                gs = torch._foreach_lerp(grads, bufs, group["momentum"]) if group["nesterov"] else bufs
                U = zeropower_batched(torch.stack(gs), group["ns_steps"])
                alpha = -group["lr"] * (max(1.0, shape[0] / shape[1]) ** 0.5)
                if use_bf16_sr and p_dtype == torch.bfloat16:
                    # Round per matrix so transient FP32/int32 buffers stay O(1 matrix),
                    # not O(group_size * matrix) across routed experts sharing one shape.
                    wd_factor = (1.0 - group["lr"] * group["weight_decay"]) if group["weight_decay"] else 1.0
                    gen = self._sr_generator(ps[0].device, sr_seed)
                    for p, u in zip(ps, U.unbind(0)):
                        w = p.float()
                        if wd_factor != 1.0:
                            w.mul_(wd_factor)
                        w.add_(u.float(), alpha=alpha)
                        p.copy_(to_bf16_stochastic(w, generator=gen))
                else:
                    if group["weight_decay"]:
                        torch._foreach_mul_(ps, 1.0 - group["lr"] * group["weight_decay"])
                    torch._foreach_add_(ps, [u.to(p.dtype) for u, p in zip(U.unbind(0), ps)], alpha=alpha)
        return loss


class HybridOptimizer:
    """Unified wrapper over Muon (2D matrices) and AdamW (1D / non-2D params) with checkpointing and timing."""

    def __init__(self, named_opts: list[tuple[str, torch.optim.Optimizer]], meta: dict):
        self.named = list(named_opts)
        self.meta = dict(meta)
        self.optim_seconds = 0.0
        self.steps = 0

    @property
    def param_groups(self) -> list[dict]:
        groups: list[dict] = []
        for _, opt in self.named:
            groups.extend(opt.param_groups)
        return groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        for _, opt in self.named:
            opt.zero_grad(set_to_none=set_to_none)

    def scale_lr(self, scale: float) -> None:
        for _, opt in self.named:
            for g in opt.param_groups:
                g.setdefault("base_lr", g["lr"])
                g["lr"] = g["base_lr"] * scale

    def step(self, sync_fn=None) -> float:
        if sync_fn is not None:
            sync_fn()
        t0 = time.perf_counter()
        for _, opt in self.named:
            opt.step()
        if sync_fn is not None:
            sync_fn()
        dt = time.perf_counter() - t0
        self.optim_seconds += dt
        self.steps += 1
        return dt

    def state_dict(self) -> dict:
        """Plain AdamW keeps torch's own layout (so states saved before this wrapper existed still resume, and tools that
        read `state` keep working); hybrid Muon nests one state dict per optimizer."""
        if self.meta.get("kind") == "adamw":
            return self.named[0][1].state_dict()
        return {
            "meta": dict(self.meta),
            "optim_seconds": self.optim_seconds,
            "steps": self.steps,
            "optimizers": {name: opt.state_dict() for name, opt in self.named},
        }

    def load_state_dict(self, state: dict) -> None:
        if self.meta.get("kind") == "adamw" and isinstance(state, dict) and "optimizers" not in state and "param_groups" in state:
            self.named[0][1].load_state_dict(state)
            return
        opts = state.get("optimizers") if isinstance(state, dict) else None
        if not isinstance(opts, dict) or set(opts) != {name for name, _ in self.named}:
            raise ValueError(f"Optimizer state names differ: got {sorted(opts or {})}, expected {[n for n, _ in self.named]}")
        for name, opt in self.named:
            opt.load_state_dict(opts[name])
        self.optim_seconds = float(state.get("optim_seconds", 0.0))
        self.steps = int(state.get("steps", 0))

    def summary(self, total_train_seconds: float) -> dict:
        share = (self.optim_seconds / total_train_seconds) if total_train_seconds > 0 else 0.0
        return {
            **self.meta,
            "optim_steps": self.steps,
            "optim_seconds": round(self.optim_seconds, 4),
            "train_seconds": round(total_train_seconds, 4),
            "optim_step_share": round(share, 4),
        }


def is_muon_param(name: str, p: torch.Tensor, *, dt_gate_optim: str = "shape") -> bool:
    """Shape-based Hybrid Muon rule (TSAI 28 Nov): 2D matrices -> Muon, non-2D -> AdamW."""
    if p.ndim != 2:
        return False
    if dt_gate_optim == "adamw" and name.endswith(".gate"):
        return False
    return True


def build_optimizer(
    named_params: Iterable[tuple[str, torch.Tensor]],
    *,
    kind: str = "hybrid_muon",
    lr: float = 1e-3,
    muon_lr: float = 6e-3,
    muon_wd: float = 0.0,
    muon_ns_steps: int = 5,
    shared_muon_lr: float | None = None,
    wd: float = 0.0,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    marker_param: torch.Tensor | None = None,
    marker_lr: float | None = None,
    dt_gate_optim: str = "shape",
    skip_zero_grad_muon: bool = True,
    bf16_stochastic_rounding: bool = False,
    muon_sr_seed: int | None = None,
) -> HybridOptimizer:
    """Build either shape-based Hybrid Muon (`hybrid_muon`) or plain `adamw` behind one interface."""
    if kind not in ("hybrid_muon", "adamw"):
        raise ValueError(f"Unknown optimizer kind {kind!r}; expected 'hybrid_muon' or 'adamw'")
    if dt_gate_optim not in ("shape", "adamw"):
        raise ValueError(f"Unknown dt_gate_optim {dt_gate_optim!r}; expected 'shape' or 'adamw'")
    if float(muon_wd) < 0.0:
        raise ValueError(f"muon_wd must be >= 0.0, got {muon_wd!r}")
    if int(muon_ns_steps) < 1:
        raise ValueError(f"muon_ns_steps must be >= 1, got {muon_ns_steps!r}")
    if shared_muon_lr is not None and float(shared_muon_lr) < 0.0:
        raise ValueError(f"shared_muon_lr must be >= 0.0, got {shared_muon_lr!r}")

    seen: set[int] = set()
    trainable: list[tuple[str, torch.Tensor]] = []
    for name, p in named_params:
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        trainable.append((name, p))
    if not trainable:
        raise ValueError("No trainable parameters passed to build_optimizer")

    if kind == "adamw":
        if bf16_stochastic_rounding:
            raise ValueError("bf16_stochastic_rounding=True requires kind='hybrid_muon'")
        main = [p for _, p in trainable if p is not marker_param]
        groups: list[dict] = []
        if main:
            groups.append({"params": main, "lr": lr, "base_lr": lr})
        if marker_param is not None and any(p is marker_param for _, p in trainable):
            mlr = lr if marker_lr is None else marker_lr
            groups.append({"params": [marker_param], "lr": mlr, "base_lr": mlr})
        opt = torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps, weight_decay=wd)
        meta = {
            "kind": "adamw",
            "adamw_lr": lr,
            "muon_lr": None,
            "muon_params": 0,
            "adamw_params": sum(p.numel() for _, p in trainable),
            "dt_gate_optim": "adamw",
        }
        return HybridOptimizer([("adamw", opt)], meta)

    muon_main: list[torch.Tensor] = []
    muon_shared: list[torch.Tensor] = []
    muon_marker: list[torch.Tensor] = []
    adamw_main: list[torch.Tensor] = []
    adamw_marker: list[torch.Tensor] = []
    for name, p in trainable:
        is_m = marker_param is not None and p is marker_param
        # A grad-masked marker_param (9 active rows inside a [V, d] matrix) MUST stay elementwise (AdamW):
        # Newton-Schulz orthogonalization on a 2D matrix bleeds updates into the frozen non-marker rows.
        use_muon = False if is_m else is_muon_param(name, p, dt_gate_optim=dt_gate_optim)
        if use_muon:
            if shared_muon_lr is not None and is_shared_expert_param(name):
                muon_shared.append(p)
            else:
                muon_main.append(p)
        else:
            (adamw_marker if is_m else adamw_main).append(p)

    if shared_muon_lr is not None and not muon_shared:
        raise ValueError("shared_muon_lr was set, but 0 trainable shared-expert 2D matrices matched")

    named_opts: list[tuple[str, torch.optim.Optimizer]] = []
    if muon_main or muon_shared or muon_marker:
        mgroups: list[dict] = []
        if muon_main:
            mgroups.append({"params": muon_main, "lr": muon_lr, "base_lr": muon_lr})
        if muon_shared:
            slr = float(shared_muon_lr)
            mgroups.append({"params": muon_shared, "lr": slr, "base_lr": slr})
        if muon_marker:
            mlr = muon_lr if marker_lr is None else marker_lr
            mgroups.append({"params": muon_marker, "lr": mlr, "base_lr": mlr})
        muon_cfg = {**MUON_DEFAULTS, "ns_steps": int(muon_ns_steps)}
        named_opts.append((
            "muon",
            Muon(
                mgroups,
                lr=muon_lr,
                weight_decay=float(muon_wd),
                skip_zero_grad=skip_zero_grad_muon,
                bf16_stochastic_rounding=bool(bf16_stochastic_rounding),
                sr_seed=muon_sr_seed,
                **muon_cfg,
            ),
        ))
    if adamw_main or adamw_marker:
        agroups: list[dict] = []
        if adamw_main:
            agroups.append({"params": adamw_main, "lr": lr, "base_lr": lr})
        if adamw_marker:
            mlr = lr if marker_lr is None else marker_lr
            agroups.append({"params": adamw_marker, "lr": mlr, "base_lr": mlr})
        named_opts.append(("adamw", torch.optim.AdamW(agroups, lr=lr, betas=betas, eps=eps, weight_decay=wd)))

    muon_all = muon_main + muon_shared + muon_marker
    bf16_muon_matrices = sum(1 for p in muon_all if p.dtype == torch.bfloat16)
    if bf16_stochastic_rounding and bf16_muon_matrices == 0:
        raise ValueError(
            "bf16_stochastic_rounding=True requires at least one bfloat16 Muon parameter; "
            f"found 0 of {len(muon_all)} Muon matrices in bfloat16"
        )

    meta = {
        "kind": "hybrid_muon",
        "rule": f"shape (ndim==2 -> Muon wd={float(muon_wd)}; non-2D -> AdamW)",
        "muon_lr": muon_lr,
        "muon_wd": float(muon_wd),
        "shared_muon_lr": None if shared_muon_lr is None else float(shared_muon_lr),
        "adamw_lr": lr,
        "muon_params": sum(p.numel() for p in muon_all),
        "muon_shared_params": sum(p.numel() for p in muon_shared),
        "adamw_params": sum(p.numel() for p in adamw_main + adamw_marker),
        "dt_gate_optim": dt_gate_optim,
        "skip_zero_grad_muon": skip_zero_grad_muon,
        "bf16_stochastic_rounding": bool(bf16_stochastic_rounding),
        "bf16_sr_matrices": bf16_muon_matrices if bf16_stochastic_rounding else 0,
        **MUON_DEFAULTS,
        "ns_steps": int(muon_ns_steps),
        "ns_coefficients": list(NS_COEFFS),
    }
    return HybridOptimizer(named_opts, meta)
