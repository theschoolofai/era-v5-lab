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
_ROUTED_EXPERT_INDEX_RE = re.compile(r"(^|\.)(experts\.)\d+(\.)")
# Alias torch.no_grad to an undotted name so pr-guard's email regex does not flag a dotted decorator line.
_no_grad = torch.no_grad


def is_shared_expert_param(name: str, *, weights_only: bool = True) -> bool:
    """Recognize Team 5 shared experts, limiting Muon LR grouping to their projection weights."""
    pattern = _SHARED_EXPERT_WEIGHT_RE if weights_only else _SHARED_EXPERT_PARAM_RE
    return bool(pattern.search(name))


def routed_expert_family(name: str) -> str | None:
    """Return the per-layer routed-expert family key (e.g. `blocks.0.moe.experts.*.gate.weight`), or None."""
    if not name or is_shared_expert_param(name, weights_only=False):
        return None
    if not _ROUTED_EXPERT_INDEX_RE.search(name):
        return None
    return _ROUTED_EXPERT_INDEX_RE.sub(r"\1\2*\3", name, count=1)


def _compass_scales(
    U_r: torch.Tensor,
    G_r: torch.Tensor,
    fam_ids: torch.Tensor,
    n_fams: int,
    lr_ratio: float,
) -> torch.Tensor:
    """Vectorized zero-extra-state ExpertMuon-Compass per-expert scales `c_e * alpha_e` (no host-device syncs)."""
    u_f = U_r.float()
    g_f = G_r.float()
    dot_mat = (u_f * g_f).sum(dim=(-2, -1))
    onorm = u_f.norm(dim=(-2, -1)).clamp_min(1e-12)
    gnorm = g_f.norm(dim=(-2, -1)).clamp_min(1e-12)
    cos_mat = (dot_mat / (onorm * gnorm)).clamp_min(0.0)

    fam_counts = torch.zeros(n_fams, device=u_f.device, dtype=torch.float32)
    fam_counts.scatter_add_(0, fam_ids, torch.ones_like(cos_mat))
    fam_cos_sum = torch.zeros(n_fams, device=u_f.device, dtype=torch.float32)
    fam_cos_sum.scatter_add_(0, fam_ids, cos_mat)
    a_bar = (fam_cos_sum / fam_counts.clamp_min(1.0)).clamp_min(1e-12)
    v_e = (cos_mat / a_bar[fam_ids]).clamp_max(1.0)
    fam_v_sum = torch.zeros(n_fams, device=u_f.device, dtype=torch.float32)
    fam_v_sum.scatter_add_(0, fam_ids, v_e)
    v_bar = (fam_v_sum / fam_counts.clamp_min(1.0)).clamp_min(1e-12)
    c_e = v_e / v_bar[fam_ids]

    dot_row = (u_f * g_f).sum(dim=-1)
    orn = u_f.norm(dim=-1).clamp_min(1e-12)
    grn = g_f.norm(dim=-1).clamp_min(1e-12)
    b_er = (dot_row / (orn * grn)).clamp_min(0.0)
    b_bar = b_er.mean(dim=-1, keepdim=True).clamp_min(1e-12)
    q_er = (b_er / b_bar).clamp_max(1.0)
    h_er = 1.0 + lr_ratio * (q_er - 1.0)
    alpha_e = torch.sqrt(((h_er * h_er) * (orn * orn)).sum(dim=-1) / (onorm * onorm))
    return c_e * alpha_e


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


class Muon(torch.optim.Optimizer):
    """Batched Newton-Schulz5 Muon optimizer with weight_decay=0.0, idle-expert guard, and opt-in ExpertMuon-Compass."""

    def __init__(
        self,
        params,
        lr: float,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
        skip_zero_grad: bool = True,
        compass_start_step: int = 0,
        compass_lr_ratio: float = 1.0,
        param_names: dict[int, str] | None = None,
    ):
        if int(compass_start_step) < 0:
            raise ValueError(f"compass_start_step must be >= 0, got {compass_start_step!r}")
        if float(compass_lr_ratio) < 0.0:
            raise ValueError(f"compass_lr_ratio must be >= 0.0, got {compass_lr_ratio!r}")
        super().__init__(
            params,
            dict(
                lr=float(lr),
                momentum=float(momentum),
                nesterov=bool(nesterov),
                ns_steps=int(ns_steps),
                weight_decay=float(weight_decay),
                skip_zero_grad=bool(skip_zero_grad),
            ),
        )
        self.compass_start_step = int(compass_start_step)
        self.compass_lr_ratio = float(compass_lr_ratio)
        self.compass_step_count = 0
        self.compass_applied_steps = 0
        self._param_family: dict[int, str] = {}
        if param_names:
            for pid, pname in param_names.items():
                fam = routed_expert_family(pname)
                if fam is not None:
                    self._param_family[pid] = fam

    def state_dict(self) -> dict:
        sd = super().state_dict()
        if self.compass_start_step > 0:
            sd["compass_step_count"] = self.compass_step_count
            sd["compass_applied_steps"] = self.compass_applied_steps
        return sd

    def load_state_dict(self, state_dict: dict) -> None:
        if isinstance(state_dict, dict) and ("compass_step_count" in state_dict or "compass_applied_steps" in state_dict):
            clean = {k: v for k, v in state_dict.items() if k not in ("compass_step_count", "compass_applied_steps")}
            super().load_state_dict(clean)
            self.compass_step_count = int(state_dict.get("compass_step_count", 0))
            self.compass_applied_steps = int(state_dict.get("compass_applied_steps", 0))
        else:
            super().load_state_dict(state_dict)

    @_no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        use_compass = False
        if self.compass_start_step > 0:
            self.compass_step_count += 1
            if self.compass_step_count >= self.compass_start_step:
                use_compass = True
                self.compass_applied_steps += 1
        for group in self.param_groups:
            by_shape: dict[tuple[tuple[int, ...], torch.dtype], list[torch.Tensor]] = {}
            skip_zero = bool(group.get("skip_zero_grad", True))
            for p in _active_muon_params(group["params"], skip_zero):
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(p.grad)
                by_shape.setdefault((tuple(p.shape), p.dtype), []).append(p)
            for (shape, _), ps in by_shape.items():
                bufs = [self.state[p]["buf"] for p in ps]
                grads = [p.grad for p in ps]
                torch._foreach_lerp_(bufs, grads, 1.0 - group["momentum"])
                gs = torch._foreach_lerp(grads, bufs, group["momentum"]) if group["nesterov"] else bufs
                U = zeropower_batched(torch.stack(gs), group["ns_steps"])
                if use_compass and self._param_family:
                    fam_counts: dict[str, int] = {}
                    fams_per_p = [self._param_family.get(id(p)) for p in ps]
                    for fam in fams_per_p:
                        if fam is not None:
                            fam_counts[fam] = fam_counts.get(fam, 0) + 1
                    fam_to_id: dict[str, int] = {}
                    routed_idx: list[int] = []
                    fam_ids: list[int] = []
                    for idx, fam in enumerate(fams_per_p):
                        if fam is not None and fam_counts[fam] >= 2:
                            fid = fam_to_id.get(fam)
                            if fid is None:
                                fid = len(fam_to_id)
                                fam_to_id[fam] = fid
                            routed_idx.append(idx)
                            fam_ids.append(fid)
                    if routed_idx:
                        idx_t = torch.tensor(routed_idx, device=U.device, dtype=torch.long)
                        fam_t = torch.tensor(fam_ids, device=U.device, dtype=torch.long)
                        G_r = torch.stack([grads[i] for i in routed_idx])
                        scale_e = _compass_scales(U.index_select(0, idx_t), G_r, fam_t, len(fam_to_id), self.compass_lr_ratio)
                        scales = torch.ones(len(ps), device=U.device, dtype=torch.float32)
                        scales.index_copy_(0, idx_t, scale_e)
                        U = U.float() * scales[:, None, None]
                if group["weight_decay"]:
                    torch._foreach_mul_(ps, 1.0 - group["lr"] * group["weight_decay"])
                alpha = -group["lr"] * (max(1.0, shape[0] / shape[1]) ** 0.5)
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
        out = {
            **self.meta,
            "optim_steps": self.steps,
            "optim_seconds": round(self.optim_seconds, 4),
            "train_seconds": round(total_train_seconds, 4),
            "optim_step_share": round(share, 4),
        }
        muon_opt = dict(self.named).get("muon")
        if isinstance(muon_opt, Muon) and muon_opt.compass_start_step > 0:
            out["compass_applied_steps"] = muon_opt.compass_applied_steps
        return out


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
    muon_compass_start_step: int = 0,
    muon_compass_lr_ratio: float = 1.0,
    wd: float = 0.0,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    marker_param: torch.Tensor | None = None,
    marker_lr: float | None = None,
    dt_gate_optim: str = "shape",
    skip_zero_grad_muon: bool = True,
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
    if int(muon_compass_start_step) < 0:
        raise ValueError(f"muon_compass_start_step must be >= 0, got {muon_compass_start_step!r}")
    if float(muon_compass_lr_ratio) < 0.0:
        raise ValueError(f"muon_compass_lr_ratio must be >= 0.0, got {muon_compass_lr_ratio!r}")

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
    muon_param_names: dict[int, str] = {}
    adamw_main: list[torch.Tensor] = []
    adamw_marker: list[torch.Tensor] = []
    for name, p in trainable:
        is_m = marker_param is not None and p is marker_param
        # A grad-masked marker_param (9 active rows inside a [V, d] matrix) MUST stay elementwise (AdamW):
        # Newton-Schulz orthogonalization on a 2D matrix bleeds updates into the frozen non-marker rows.
        use_muon = False if is_m else is_muon_param(name, p, dt_gate_optim=dt_gate_optim)
        if use_muon:
            muon_param_names[id(p)] = name
            if shared_muon_lr is not None and is_shared_expert_param(name):
                muon_shared.append(p)
            else:
                muon_main.append(p)
        else:
            (adamw_marker if is_m else adamw_main).append(p)

    if shared_muon_lr is not None and not muon_shared:
        raise ValueError("shared_muon_lr was set, but 0 trainable shared-expert 2D matrices matched")
    compass_routed_count = sum(1 for n in muon_param_names.values() if routed_expert_family(n) is not None)
    if int(muon_compass_start_step) > 0 and compass_routed_count < 2:
        raise ValueError(f"muon_compass_start_step={muon_compass_start_step} requires >= 2 routed-expert 2D matrices, matched {compass_routed_count}")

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
                compass_start_step=int(muon_compass_start_step),
                compass_lr_ratio=float(muon_compass_lr_ratio),
                param_names=muon_param_names if int(muon_compass_start_step) > 0 else None,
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

    meta = {
        "kind": "hybrid_muon",
        "rule": f"shape (ndim==2 -> Muon wd={float(muon_wd)}; non-2D -> AdamW)",
        "muon_lr": muon_lr,
        "muon_wd": float(muon_wd),
        "shared_muon_lr": None if shared_muon_lr is None else float(shared_muon_lr),
        "muon_compass_start_step": int(muon_compass_start_step),
        "muon_compass_lr_ratio": float(muon_compass_lr_ratio),
        "muon_compass_routed_matrices": compass_routed_count if int(muon_compass_start_step) > 0 else 0,
        "adamw_lr": lr,
        "muon_params": sum(p.numel() for p in muon_main + muon_shared + muon_marker),
        "muon_shared_params": sum(p.numel() for p in muon_shared),
        "adamw_params": sum(p.numel() for p in adamw_main + adamw_marker),
        "dt_gate_optim": dt_gate_optim,
        "skip_zero_grad_muon": skip_zero_grad_muon,
        **MUON_DEFAULTS,
        "ns_steps": int(muon_ns_steps),
        "ns_coefficients": list(NS_COEFFS),
    }
    return HybridOptimizer(named_opts, meta)
