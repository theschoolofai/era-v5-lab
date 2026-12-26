"""Study 54 Phase B: zero-memory BF16 stochastic rounding Muon learner for Qwen3.6-35B-A3B."""
from __future__ import annotations

import math
import time
import torch

import hybrid_optim as ho
from muon_learner_s28 import (
    MuonLearner36B,
    fast_frozen_digest,
)

ROUNDING_MODES = ("fp32_master", "bf16_rtn", "bf16_sr")


def to_bf16_stochastic(
    x_fp32: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """IEEE-754 unbiased FP32-to-BF16 stochastic rounding (delegates to PR #2349 when present)."""
    fn = getattr(ho, "to_bf16_stochastic", None)
    if fn is not None:
        return fn(x_fp32, generator=generator)
    if x_fp32.dtype != torch.float32:
        raise TypeError(f"to_bf16_stochastic requires float32 input, got {x_fp32.dtype}")
    bits = x_fp32.contiguous().view(torch.int32)
    high = bits >> 16
    low = bits & 0xFFFF
    threshold = torch.randint(
        65536, bits.shape, dtype=torch.int32, device=bits.device, generator=generator
    )
    rounded = high + (threshold < low).to(torch.int32)
    special = (bits & 0x7F800000) == 0x7F800000
    special_high = high | ((low != 0) & ((high & 0x7F) == 0)).to(torch.int32)
    return torch.where(special, special_high, rounded).to(torch.int16).contiguous().view(torch.bfloat16)


def _apply_writeback_with_diag(
    ps: list[torch.Tensor],
    us_f32: list[torch.Tensor],
    *,
    alpha: float,
    wd_factor: float,
    rounding_mode: str,
    generator: torch.Generator | None,
    accum_dot: torch.Tensor,
    accum_ideal: torch.Tensor,
    accum_actual: torch.Tensor,
    accum_moved: torch.Tensor,
) -> int:
    """Update parameter slices in-place and accumulate device-side diagnostics with zero per-slice syncs."""
    total = 0
    for p, u in zip(ps, us_f32, strict=True):
        w0 = p.detach().float().clone()
        w_target = w0.mul(wd_factor).add(u, alpha=alpha)
        ideal_d = w_target - w0
        if rounding_mode == "fp32_master":
            if p.dtype != torch.float32:
                raise TypeError(f"fp32_master requires float32 parameter, got {p.dtype}")
            p.copy_(w_target)
            actual_d = p.detach() - w0
            accum_moved.add_((actual_d != 0).sum(dtype=torch.int64))
        elif rounding_mode == "bf16_rtn":
            if p.dtype != torch.bfloat16:
                raise TypeError(f"bf16_rtn requires bfloat16 parameter, got {p.dtype}")
            w_before = p.detach().clone()
            p.copy_(w_target.to(torch.bfloat16))
            actual_d = p.detach().float() - w0
            accum_moved.add_((p.detach() != w_before).sum(dtype=torch.int64))
        elif rounding_mode == "bf16_sr":
            if p.dtype != torch.bfloat16:
                raise TypeError(f"bf16_sr requires bfloat16 parameter, got {p.dtype}")
            w_before = p.detach().clone()
            p.copy_(to_bf16_stochastic(w_target, generator=generator))
            actual_d = p.detach().float() - w0
            accum_moved.add_((p.detach() != w_before).sum(dtype=torch.int64))
        else:
            raise ValueError(f"Unknown rounding_mode: {rounding_mode}")
        accum_dot.add_((actual_d * ideal_d).sum(dtype=torch.float64))
        accum_ideal.add_((ideal_d * ideal_d).sum(dtype=torch.float64))
        accum_actual.add_((actual_d * actual_d).sum(dtype=torch.float64))
        total += p.numel()
    return total


class PartitionedSRMuonOptimizer(ho.Muon):
    """Zero-extra-state Partitioned Muon with selectable fp32_master / bf16_rtn / bf16_sr writeback."""

    def __init__(
        self,
        params,
        *,
        lr: float,
        rounding_mode: str,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
        skip_zero_grad: bool = True,
        param_partitions: dict[int, tuple[int, ...]] | None = None,
        sr_seed: int | None = None,
    ):
        if rounding_mode not in ROUNDING_MODES:
            raise ValueError(f"rounding_mode must be in {ROUNDING_MODES}, got {rounding_mode!r}")
        super().__init__(
            params,
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
            skip_zero_grad=skip_zero_grad,
        )
        self.rounding_mode = rounding_mode
        self.param_partitions = dict(param_partitions or {})
        self.sr_seed = sr_seed
        self._sr_gens: dict[torch.device, torch.Generator] = {}
        self.last_step_stats: dict[str, float] = {}

    def _get_sr_generator(self, device: torch.device) -> torch.Generator | None:
        if self.rounding_mode != "bf16_sr" or self.sr_seed is None:
            return None
        gen = self._sr_gens.get(device)
        if gen is None:
            gen = torch.Generator(device=device)
            gen.manual_seed(int(self.sr_seed))
            self._sr_gens[device] = gen
        return gen

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        first_dev = None
        for group in self.param_groups:
            if group["params"]:
                first_dev = group["params"][0].device
                break
        if first_dev is None:
            return loss
        if first_dev.type == "cuda":
            torch.cuda.synchronize(first_dev)
        t0 = time.perf_counter()

        accum_dot = torch.zeros((), dtype=torch.float64, device=first_dev)
        accum_ideal = torch.zeros((), dtype=torch.float64, device=first_dev)
        accum_actual = torch.zeros((), dtype=torch.float64, device=first_dev)
        accum_moved = torch.zeros((), dtype=torch.int64, device=first_dev)
        total = 0

        for group in self.param_groups:
            skip_zero = bool(group.get("skip_zero_grad", True))
            lr = float(group["lr"])
            mom = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_steps = int(group["ns_steps"])
            wd = float(group["weight_decay"])
            wd_factor = 1.0 - lr * wd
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
            by_key: dict[tuple[tuple[int, ...], torch.dtype, tuple[int, ...] | None], list[torch.Tensor]] = {}
            for p in active:
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p.grad)
                parts = self.param_partitions.get(id(p))
                by_key.setdefault((tuple(p.shape), p.dtype, parts), []).append(p)

            for (_, _, parts), ps in by_key.items():
                bufs = [self.state[p]["buf"] for p in ps]
                grads = [p.grad for p in ps]
                torch._foreach_lerp_(bufs, grads, 1.0 - mom)
                gs = torch._foreach_lerp(grads, bufs, mom) if nesterov else bufs
                gen = self._get_sr_generator(ps[0].device)
                if not parts or len(parts) <= 1:
                    U = ho.zeropower_batched(torch.stack(gs), ns_steps).float()
                    shape = ps[0].shape
                    alpha = -lr * (max(1.0, shape[0] / shape[1]) ** 0.5)
                    total += _apply_writeback_with_diag(
                        ps, list(U.unbind(0)), alpha=alpha, wd_factor=wd_factor,
                        rounding_mode=self.rounding_mode, generator=gen,
                        accum_dot=accum_dot, accum_ideal=accum_ideal,
                        accum_actual=accum_actual, accum_moved=accum_moved,
                    )
                else:
                    if sum(parts) != ps[0].shape[0]:
                        raise ValueError(f"Partition sum {sum(parts)} != rows {ps[0].shape[0]}")
                    cur = 0
                    for rows in parts:
                        g_slice = torch.stack([g.narrow(0, cur, rows) for g in gs])
                        U = ho.zeropower_batched(g_slice, ns_steps).float()
                        p_slices = [p.narrow(0, cur, rows) for p in ps]
                        alpha = -lr * (max(1.0, rows / ps[0].shape[1]) ** 0.5)
                        total += _apply_writeback_with_diag(
                            p_slices, list(U.unbind(0)), alpha=alpha, wd_factor=wd_factor,
                            rounding_mode=self.rounding_mode, generator=gen,
                            accum_dot=accum_dot, accum_ideal=accum_ideal,
                            accum_actual=accum_actual, accum_moved=accum_moved,
                        )
                        cur += rows

        # Single device-to-host sync for all step diagnostics
        dot_sum, ideal_sq, actual_sq, moved = torch.stack(
            (accum_dot, accum_ideal, accum_actual, accum_moved.to(torch.float64))
        ).tolist()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.last_step_stats = {
            "delta_survival_ratio": (dot_sum / ideal_sq) if ideal_sq > 0.0 else 1.0,
            "frac_weights_moved": (moved / total) if total > 0 else 0.0,
            "ideal_step_fro": math.sqrt(ideal_sq),
            "actual_step_fro": math.sqrt(actual_sq),
            "optim_step_ms": elapsed_ms,
        }
        return loss


class PrecisionMuonLearner36B(MuonLearner36B):
    """Drop-in Study 54B learner comparing fp32_master vs zero-master bf16_rtn / bf16_sr."""

    def __init__(self, model: torch.nn.Module):
        self.rounding_mode: str = "fp32_master"
        self.sr_seed: int | None = None
        self.step_diagnostics: list[dict[str, float]] = []
        self.master_bytes_allocated: int = 0
        super().__init__(model)

    @torch.no_grad()
    def configure(
        self,
        *,
        muon_lr: float,
        rounding_mode: str = "fp32_master",
        sr_seed: int | None = None,
        use_muonh: bool = False,
        freeze_shared: bool = True,
        partition_qkv: bool = True,
        muon_wd: float = 0.0,
        ns_steps: int = 5,
    ) -> dict:
        if use_muonh:
            raise ValueError("Study 54 Phase B uses plain Partitioned Muon (use_muonh=False)")
        if rounding_mode not in ROUNDING_MODES:
            raise ValueError(f"Unknown rounding_mode: {rounding_mode!r}")
        self.muon_lr = float(muon_lr)
        self.rounding_mode = rounding_mode
        self.sr_seed = sr_seed
        self.use_muonh = False
        self.freeze_shared = bool(freeze_shared)
        self.partition_qkv = bool(partition_qkv)
        self.zero_grad_skipped_total = 0
        self.step_diagnostics = []
        self.active_names = []
        self.params = []
        self.masters = []
        self.master_bytes_allocated = 0
        part_map: dict[int, tuple[int, ...]] = {}

        for name, _, p in self.all_selectable:
            p.copy_(self.initial[name])
            p.grad = None
            p.requires_grad_(False)

        chosen = self.core_named if self.freeze_shared else self.all_selectable
        opt_params: list[torch.nn.Parameter] = []
        for name, _, p in chosen:
            p.requires_grad_(True)
            self.active_names.append(name)
            self.params.append(p)
            if rounding_mode == "fp32_master":
                master = torch.nn.Parameter(self.initial[name].float().clone())
                self.masters.append(master)
                self.master_bytes_allocated += master.numel() * master.element_size()
                target = master
            else:
                if p.dtype != torch.bfloat16:
                    raise TypeError(f"{rounding_mode} expects bfloat16 model parameter {name}, got {p.dtype}")
                target = p
            opt_params.append(target)
            if self.partition_qkv and name in self.qkv_partitions_by_name:
                part_map[id(target)] = self.qkv_partitions_by_name[name]

        self.optimizer = PartitionedSRMuonOptimizer(
            opt_params,
            lr=self.muon_lr,
            rounding_mode=rounding_mode,
            momentum=0.95,
            nesterov=True,
            ns_steps=int(ns_steps),
            weight_decay=float(muon_wd),
            skip_zero_grad=True,
            param_partitions=part_map,
            sr_seed=sr_seed,
        )
        return self.routing_summary()

    def routing_summary(self) -> dict:
        opt_params = self.masters if self.rounding_mode == "fp32_master" else self.params
        return {
            "optimizer": f"muon_partitioned_{self.rounding_mode}",
            "rounding_mode": self.rounding_mode,
            "buf_dtype": "float32" if self.rounding_mode == "fp32_master" else "bfloat16",
            "use_muonh": False,
            "freeze_shared": self.freeze_shared,
            "partition_qkv": self.partition_qkv,
            "partitioned_qkv_matrices": len(self.optimizer.param_partitions) if self.optimizer else 0,
            "muon_lr": self.muon_lr,
            "muon_matrices": len(opt_params),
            "muon_params": sum(m.numel() for m in opt_params),
            "master_bytes_allocated": int(self.master_bytes_allocated),
            "shared_matrices_frozen": len(self.shared_named) if self.freeze_shared else 0,
            "adamw_matrices": 0,
            "adamw_params": 0,
            "routed_tensors_frozen": len(self.routed_named),
            "skip_zero_grad": True,
            "momentum": 0.95,
            "nesterov": True,
            "ns_steps": int(self.optimizer.param_groups[0]["ns_steps"]),
            "weight_decay": float(self.optimizer.param_groups[0]["weight_decay"]),
        }

    @torch.no_grad()
    def update(self) -> tuple[float, int]:
        if self.rounding_mode == "fp32_master":
            for param, master in zip(self.params, self.masters, strict=True):
                master.grad = None if param.grad is None else param.grad.float()
                param.grad = None
            targets = self.masters
        else:
            targets = self.params

        grad_norm = float(torch.nn.utils.clip_grad_norm_(targets, 1.0, error_if_nonfinite=True).item())
        grads = [t.grad for t in targets if t.grad is not None]
        skipped = sum(1 for t in targets if t.grad is None)
        if grads:
            if grads[0].device.type == "cuda":
                norms = torch._foreach_norm(grads, 1.0)
                skipped += int(torch.stack(norms).eq(0).sum().item())
            else:
                skipped += sum(1 for g in grads if int(torch.count_nonzero(g)) == 0)
        self.zero_grad_skipped_total += skipped

        self.optimizer.step()
        stats = dict(self.optimizer.last_step_stats)
        self.optimizer.zero_grad(set_to_none=True)
        if self.rounding_mode == "fp32_master":
            for param, master in zip(self.params, self.masters, strict=True):
                param.copy_(master)
        self.step_diagnostics.append(stats)
        return grad_norm, skipped

    @torch.no_grad()
    def precision_summary(self) -> dict:
        diags = self.step_diagnostics
        n = len(diags)
        policy_sq = 0.0
        master_sq = 0.0
        nonzero = 0
        for idx, (name, param) in enumerate(zip(self.active_names, self.params, strict=True)):
            base = self.initial[name].double()
            pd = param.detach().double() - base
            psq = float((pd * pd).sum().item())
            policy_sq += psq
            if psq > 0.0:
                nonzero += 1
            if self.rounding_mode == "fp32_master":
                md = self.masters[idx].detach().double() - base
                master_sq += float((md * md).sum().item())
            else:
                master_sq += psq
        routed_after = fast_frozen_digest(self.routed_named)
        shared_after = fast_frozen_digest([(n_, p_) for n_, _, p_ in self.shared_named])
        return {
            "rounding_mode": self.rounding_mode,
            "buf_dtype": "float32" if self.rounding_mode == "fp32_master" else "bfloat16",
            "steps_logged": n,
            "master_bytes_allocated": int(self.master_bytes_allocated),
            "mean_delta_survival_ratio": (sum(d["delta_survival_ratio"] for d in diags) / n) if n else None,
            "mean_frac_weights_moved": (sum(d["frac_weights_moved"] for d in diags) / n) if n else None,
            "mean_ideal_step_fro": (sum(d["ideal_step_fro"] for d in diags) / n) if n else None,
            "mean_actual_step_fro": (sum(d["actual_step_fro"] for d in diags) / n) if n else None,
            "mean_optim_step_ms": (sum(d["optim_step_ms"] for d in diags) / n) if n else None,
            "policy_delta_frobenius_total": math.sqrt(policy_sq),
            "master_delta_frobenius_total": math.sqrt(master_sq),
            "nonzero_delta_matrices": nonzero,
            "zero_grad_skipped_total": int(self.zero_grad_skipped_total),
            "frozen_routed_digest": {
                "before": self.routed_digest_before,
                "after": routed_after,
                "pass": routed_after == self.routed_digest_before,
            },
            "frozen_shared_digest": {
                "before": self.shared_digest_before,
                "after": shared_after,
                "enforced": self.freeze_shared,
                "pass": (not self.freeze_shared) or (shared_after == self.shared_digest_before),
            },
        }
