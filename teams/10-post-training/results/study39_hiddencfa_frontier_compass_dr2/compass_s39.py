"""Study 39: Zero-extra-state ExpertMuon-Compass (arXiv:2610.04140) Muon subclass with warmup gating."""
from __future__ import annotations

import math
import re
import torch


def make_compass_muon_cls(base_muon_cls):
    """Build a zero-extra-state ExpertMuon-Compass subclass of hybrid_optim.Muon.

    Applies family alignment c_e and row-alignment radius alpha_e ONLY to routed expert
    parameter families (grouped by `(non_digit_name, shape)` with >= 2 active experts)
    once `step_count >= compass_start_step`. Shared experts and non-expert matrices take
    exact standard Muon steps. Zero extra per-parameter state tensors!
    """
    import hybrid_optim as ho

    class CompassMuon(base_muon_cls):
        def __init__(self, *args, param_names: dict[int, str] | None = None, compass_start_step: int = 1, lr_ratio: float = 1.0, **kwargs):
            super().__init__(*args, **kwargs)
            self._param_names = dict(param_names or {})
            self.compass_start_step = int(compass_start_step)
            self.compass_lr_ratio = float(lr_ratio)
            self.compass_step_count = 0
            self.compass_applied_steps = 0
            self.last_compass_stats: dict[str, float] = {}

        @torch.no_grad()
        def step(self, closure=None):
            self.compass_step_count += 1
            if self.compass_step_count < self.compass_start_step:
                return super().step(closure)

            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()

            self.compass_applied_steps += 1
            c_all: list[float] = []
            a_all: list[float] = []

            for group in self.param_groups:
                skip_zero = bool(group.get("skip_zero_grad", True))
                lr = float(group["lr"])
                mom = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])
                wd = float(group.get("weight_decay", 0.0))

                present = [p for p in group["params"] if p.grad is not None]
                if not present:
                    continue
                if skip_zero:
                    if present[0].grad.device.type == "cuda":
                        norms = torch._foreach_norm([p.grad for p in present], 1.0)
                        keep = torch.stack(norms).ne(0).tolist()
                        active = [p for p, ok in zip(present, keep) if ok]
                    else:
                        active = [p for p in present if int(torch.count_nonzero(p.grad)) != 0]
                else:
                    active = present
                if not active:
                    continue

                # Partition active params into routed expert families vs plain shape buckets
                routed_fams: dict[tuple[str, tuple[int, ...], torch.dtype], list[torch.Tensor]] = {}
                plain_buckets: dict[tuple[tuple[int, ...], torch.dtype], list[torch.Tensor]] = {}
                for p in active:
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(p.grad)
                    pname = self._param_names.get(id(p), "")
                    if ".moe.experts." in pname and p.ndim == 2:
                        fam_key = re.sub(r"\.experts\.\d+\.", ".experts.*.", pname)
                        routed_fams.setdefault((fam_key, tuple(p.shape), p.dtype), []).append(p)
                    else:
                        plain_buckets.setdefault((tuple(p.shape), p.dtype), []).append(p)

                # Standard Muon step on non-routed matrices (and singleton active routed experts)
                for key, ps in list(routed_fams.items()):
                    if len(ps) < 2:
                        plain_buckets.setdefault((key[1], key[2]), []).extend(ps)
                        del routed_fams[key]

                for (shape, _dtype), ps in plain_buckets.items():
                    bufs = [self.state[p]["buf"] for p in ps]
                    grads = [p.grad for p in ps]
                    torch._foreach_lerp_(bufs, grads, 1.0 - mom)
                    gs = torch._foreach_lerp(grads, bufs, mom) if nesterov else bufs
                    U = ho.zeropower_batched(torch.stack(gs), ns_steps)
                    if wd:
                        torch._foreach_mul_(ps, 1.0 - lr * wd)
                    alpha = -lr * math.sqrt(max(1.0, shape[0] / shape[1]))
                    torch._foreach_add_(ps, [u.to(p.dtype) for u, p in zip(U.unbind(0), ps)], alpha=alpha)

                # Zero-extra-state ExpertMuon-Compass step on routed expert families
                for (_non_digit, shape, _dtype), ps in routed_fams.items():
                    bufs = [self.state[p]["buf"] for p in ps]
                    grads = [p.grad for p in ps]
                    torch._foreach_lerp_(bufs, grads, 1.0 - mom)
                    gs = torch._foreach_lerp(grads, bufs, mom) if nesterov else bufs
                    U = ho.zeropower_batched(torch.stack(gs), ns_steps).float()
                    G = torch.stack([g.float() for g in grads])

                    dot_mat = (U * G).sum(dim=(-2, -1))
                    onorm = U.norm(dim=(-2, -1)).clamp_min(1e-12)
                    gnorm = G.norm(dim=(-2, -1)).clamp_min(1e-12)
                    cos_mat = (dot_mat / (onorm * gnorm)).clamp_min(0.0)
                    a_bar = cos_mat.mean().clamp_min(1e-12)
                    v_e = (cos_mat / a_bar).clamp_max(1.0)
                    c_e = v_e / v_e.mean().clamp_min(1e-12)

                    dot_row = (U * G).sum(dim=-1)
                    orn = U.norm(dim=-1).clamp_min(1e-12)
                    grn = G.norm(dim=-1).clamp_min(1e-12)
                    b_er = (dot_row / (orn * grn)).clamp_min(0.0)
                    b_bar = b_er.mean(dim=-1, keepdim=True).clamp_min(1e-12)
                    q_er = (b_er / b_bar).clamp_max(1.0)
                    h_er = 1.0 + self.compass_lr_ratio * (q_er - 1.0)
                    alpha_e = torch.sqrt(((h_er * h_er) * (orn * orn)).sum(dim=-1) / (onorm * onorm))

                    scale_e = c_e * alpha_e  # [E_act]
                    c_all.extend(c_e.tolist())
                    a_all.extend(alpha_e.tolist())

                    if wd:
                        torch._foreach_mul_(ps, 1.0 - lr * wd)
                    base_alpha = -lr * math.sqrt(max(1.0, shape[0] / shape[1]))
                    U_scaled = U * scale_e[:, None, None]
                    torch._foreach_add_(ps, [u.to(p.dtype) for u, p in zip(U_scaled.unbind(0), ps)], alpha=base_alpha)

            if c_all:
                self.last_compass_stats = {
                    "n_routed_scaled": len(c_all),
                    "c_e_mean": sum(c_all) / len(c_all),
                    "alpha_e_mean": sum(a_all) / len(a_all),
                    "applied_steps": self.compass_applied_steps,
                }
            return loss

    return CompassMuon
