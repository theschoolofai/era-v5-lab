"""Batched Muon writeback and stochastic FP32-to-BF16 conversion for Study 54."""
from __future__ import annotations

import hashlib
import math
import re
import time
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

# Bundled Study 26 and 39 implementations supply the pinned Keller and Compass paths.
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from compass_s39 import make_compass_muon_cls
from muonh_s26 import make_study26_muon

DIAGNOSTIC_STEPS = (1, 2, 10, 30, 61, 120, 180, 243)
MODES = {"fp32_master": torch.float32, "bf16_rtn": torch.bfloat16, "bf16_sr": torch.bfloat16}


def to_bf16_stochastic(
    x_fp32: torch.Tensor, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Round to the adjacent BF16 endpoints with probabilities given by the low 16 bits."""
    if x_fp32.dtype != torch.float32:
        raise TypeError("stochastic conversion requires FP32 input")
    bits = x_fp32.view(torch.int32)
    high = bits >> 16
    low = bits & 0xffff
    # Adding one to the upper word moves either sign toward greater magnitude.
    # A uniform integer threshold gives an exactly low / 65536 probability.
    threshold = torch.randint(65536, bits.shape, dtype=torch.int32,
                              device=bits.device, generator=generator)
    rounded = high + (threshold < low)
    special = (bits & 0x7f800000) == 0x7f800000
    # Keep sign and retained NaN payload, and prevent truncation to infinity.
    special_high = high | ((low != 0) & ((high & 0x7f) == 0))
    return torch.where(special, special_high, rounded).to(torch.int16).contiguous().view(torch.bfloat16)


class _MixedStorageLinear(nn.Linear):
    def forward(self, input):
        # The pinned greedy decoder uses FP32 arithmetic outside autocast.
        # Promote only a projection's operands for that operation.
        if input.dtype != self.weight.dtype and not torch.is_autocast_enabled(input.device.type):
            bias = None if self.bias is None else self.bias.to(input.dtype)
            return F.linear(input, self.weight.to(input.dtype), bias)
        return super().forward(input)


@torch.no_grad()
def prepare_muon_weights(model, weights, rounding_mode):
    """Cast the selected Muon matrices in place before building the optimizer."""
    dtype = MODES[rounding_mode]
    selected = {id(p) for p in weights}
    for p in weights:
        if not p.requires_grad or p.ndim != 2 or p.grad is not None:
            raise ValueError("expected trainable 2D Muon weights with no gradients")
        p.data = p.detach().to(dtype=dtype)
    if dtype == torch.bfloat16:
        for layer in model.modules():
            if type(layer) is nn.Linear and id(layer.weight) in selected:
                layer.__class__ = _MixedStorageLinear


class BF16SRMuon:
    """Extend Study 53's Study26 + Compass optimizer with selectable storage/writeback."""

    @classmethod
    def attach(cls, muon, native, *, param_names, rounding_mode, arm_seed,
               compass_start_step=61, diagnostic_steps=DIAGNOSTIC_STEPS):
        """Keep the pinned builder's optimizer groups and extend its Muon instance."""
        compass = make_compass_muon_cls(type(muon))
        muon.__class__ = type("Study54Muon", (cls, compass), {})
        muon._configure(native, param_names, rounding_mode, arm_seed,
                        compass_start_step, diagnostic_steps)
        return muon

    @classmethod
    def build(cls, native, params, *, param_names=None, rounding_mode, arm_seed,
              compass_start_step=61, diagnostic_steps=DIAGNOSTIC_STEPS, **kwargs):
        """Build a standalone optimizer with the same update path for tests and preflight."""
        muon = make_study26_muon(native)(params, **kwargs)
        return cls.attach(muon, native, param_names=param_names or {},
                          rounding_mode=rounding_mode, arm_seed=arm_seed,
                          compass_start_step=compass_start_step, diagnostic_steps=diagnostic_steps)

    def _configure(self, native, param_names, mode, seed, compass_start_step, diagnostic_steps):
        self._native = native
        self._param_names = dict(param_names)
        self.rounding_mode = mode
        self.compass_start_step = compass_start_step
        self.compass_lr_ratio = 1.0
        self.compass_step_count = 0
        self.compass_applied_steps = 0
        self.last_compass_stats = {}
        self._diagnostic_steps = frozenset(diagnostic_steps)
        self._diagnostics = {}
        self._pending_diagnostics = {}
        self._pending_timings = []
        self._step_ms = 0.0
        self._training_peak_bytes = 0
        self.training_metrics = {}
        params = [p for group in self.param_groups for p in group["params"]]
        dtype = MODES[mode]
        if any(p.dtype != dtype or p.ndim != 2 or not p.requires_grad for p in params):
            raise ValueError("Muon weights must be prepared before optimizer construction")
        self._device = params[0].device
        if any(p.device != self._device for p in params):
            raise ValueError("Study 54 uses one device per optimizer")
        self._numel = sum(p.numel() for p in params)
        self._seed = int.from_bytes(
            hashlib.sha256(f"{seed}:{mode}".encode()).digest()[:8], "little"
        ) & ((1 << 63) - 1)
        self._rng = torch.Generator(device=self._device) if mode == "bf16_sr" else None
        self._families = {
            id(p): re.sub(r"\.experts\.\d+\.", ".experts.*.", param_names[id(p)])
            for p in params if ".moe.experts." in param_names.get(id(p), "")
        }

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if self._device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(torch.cuda.current_stream(self._device))
        else:
            start = time.perf_counter()

        step = self.compass_step_count + 1
        collect = step in self._diagnostic_steps
        # Delegate unchanged writeback on the common oracle/control path.
        if self.rounding_mode != "bf16_sr" and not collect:
            super().step()
        else:
            self._step_with_writeback(step, collect)

        if self._device.type == "cuda":
            end.record(torch.cuda.current_stream(self._device))
            self._pending_timings.append((step, start, end))
        else:
            ms = (time.perf_counter() - start) * 1000
            self._step_ms += ms
            if collect:
                self._pending_diagnostics[step][1] = ms
        return loss

    def _step_with_writeback(self, step, collect):
        self.compass_step_count = step
        compass = step >= self.compass_start_step
        self.compass_applied_steps += int(compass)
        if self._rng is not None:
            self._rng.manual_seed((self._seed + step) & ((1 << 63) - 1))

        metrics = []
        compass_stats = []
        for group in self.param_groups:
            active = [p for p in group["params"] if p.grad is not None]
            if active and group["skip_zero_grad"]:
                norms = torch._foreach_norm([p.grad for p in active], 1.0)
                keep = torch.stack(norms).ne(0).tolist()
                active = [p for p, use in zip(active, keep) if use]
            buckets = {}
            for p in active:
                if "buf" not in self.state[p]:
                    self.state[p]["buf"] = torch.zeros_like(p.grad)
                key = (self._families.get(id(p)) if compass else None, tuple(p.shape))
                buckets.setdefault(key, []).append(p)
            plain = {shape: ps for (family, shape), ps in buckets.items() if family is None}
            routed = []
            for (family, shape), ps in buckets.items():
                if family is None:
                    continue
                if len(ps) == 1:
                    plain.setdefault(shape, []).extend(ps)
                else:
                    routed.append((shape, ps))
            for is_routed, entries in ((False, plain.items()), (True, routed)):
                for shape, ps in entries:
                    grads = [p.grad for p in ps]
                    bufs = [self.state[p]["buf"] for p in ps]
                    mom = group["momentum"]
                    torch._foreach_lerp_(bufs, grads, 1.0 - mom)
                    gs = torch._foreach_lerp(grads, bufs, mom) if group["nesterov"] else bufs
                    direction = self._native.zeropower_batched(torch.stack(gs), group["ns_steps"])
                    if is_routed:
                        direction, stats = self._compass_direction(direction, grads)
                        compass_stats.append(stats)

                    lr = group["lr"]
                    decay = 1.0 - lr * group["weight_decay"]
                    alpha = -lr * math.sqrt(max(1.0, shape[0] / shape[1]))
                    if collect or self._rng is not None:
                        old = torch.stack(ps).float()
                        candidate = old.mul(decay).add_(direction.float(), alpha=alpha)
                    if self._rng is None:
                        if group["weight_decay"]:
                            torch._foreach_mul_(ps, decay)
                        torch._foreach_add_(ps, [u.to(ps[0].dtype) for u in direction.unbind()], alpha=alpha)
                    else:
                        rounded = to_bf16_stochastic(candidate, self._rng)
                        torch._foreach_copy_(ps, list(rounded.unbind()))
                    if collect:
                        actual = torch.stack(ps).float().sub_(old)
                        delta = candidate.sub_(old)
                        metrics.append(torch.stack(((actual * delta).sum(dtype=torch.float64),
                                                    delta.square().sum(dtype=torch.float64),
                                                    actual.square().sum(dtype=torch.float64),
                                                    actual.count_nonzero())))
        if compass_stats:
            sums = torch.stack(compass_stats).sum(0)
            # The base class exposes scalar Compass stats. Read these only at reporting.
            self._last_compass_tensor = sums
        if collect:
            total = torch.stack(metrics).sum(0) if metrics else torch.zeros(4, device=self._device)
            self._pending_diagnostics[step] = [total, None]

    def _compass_direction(self, update, grads):
        u, g = update.float(), torch.stack(grads).float()
        product = u * g
        un = u.norm(dim=(-2, -1)).clamp_min(1e-12)
        gn = g.norm(dim=(-2, -1)).clamp_min(1e-12)
        cos = (product.sum(dim=(-2, -1)) / (un * gn)).clamp_min(0.0)
        v = (cos / cos.mean().clamp_min(1e-12)).clamp_max(1.0)
        c = v / v.mean().clamp_min(1e-12)
        un_rows = u.norm(dim=-1).clamp_min(1e-12)
        gn_rows = g.norm(dim=-1).clamp_min(1e-12)
        row_cos = (product.sum(dim=-1) / (un_rows * gn_rows)).clamp_min(0.0)
        q = (row_cos / row_cos.mean(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_max(1.0)
        h = 1.0 + self.compass_lr_ratio * (q - 1.0)
        a = (((h * h) * (un_rows * un_rows)).sum(dim=-1) / (un * un)).sqrt()
        stats = torch.stack((c.sum(), a.sum(), u.new_tensor(u.size(0))))
        return u * (c * a)[:, None, None], stats

    def _flush_telemetry(self):
        if self._pending_timings:
            self._pending_timings[-1][2].synchronize()
            for step, start, end in self._pending_timings:
                ms = start.elapsed_time(end)
                self._step_ms += ms
                if step in self._pending_diagnostics:
                    self._pending_diagnostics[step][1] = ms
            self._pending_timings.clear()
        for step, (totals, ms) in self._pending_diagnostics.items():
            dot, delta_sq, actual_sq, moved = totals.tolist()
            denom = math.sqrt(delta_sq * actual_sq)
            self._diagnostics[step] = {
                "step": step, "delta_survival_ratio": dot / delta_sq if delta_sq else 0.0,
                "frac_weights_moved": moved / self._numel,
                "step_cos_vs_fp32": dot / denom if denom else 0.0,
                "update_fro": math.sqrt(actual_sq), "intended_update_fro": math.sqrt(delta_sq),
                "optim_step_ms": ms,
                **self._dtypes(),
            }
        self._pending_diagnostics.clear()
        if hasattr(self, "_last_compass_tensor"):
            c, a, count = self._last_compass_tensor.tolist()
            self.last_compass_stats = {"n_routed_scaled": int(count), "c_e_mean": c / count,
                                       "alpha_e_mean": a / count, "applied_steps": self.compass_applied_steps}

    def _dtypes(self):
        params = [p for group in self.param_groups for p in group["params"]]
        param_dtypes = {p.dtype for p in params}
        grad_dtypes = {p.grad.dtype for p in params if p.grad is not None}
        buf_dtypes = {state["buf"].dtype for state in self.state.values()}
        expected = {MODES[self.rounding_mode]}
        if param_dtypes != expected or grad_dtypes - expected or buf_dtypes - expected:
            raise RuntimeError("stored parameter, gradient, or momentum dtype differs")
        if any(set(state) != {"buf"} for state in self.state.values()):
            raise RuntimeError("unexpected Muon optimizer state")
        return {"param_dtype": str(next(iter(param_dtypes))),
                "grad_dtype": str(next(iter(grad_dtypes))) if grad_dtypes else None,
                "buf_dtype": str(next(iter(buf_dtypes))) if buf_dtypes else None}

    def diagnostics(self):
        self._flush_telemetry()
        return list(self._diagnostics.values())

    def telemetry(self):
        rows = self.diagnostics()
        return {"diagnostic_steps": rows, **self._dtypes(),
                "optim_step_ms": self._step_ms / max(1, self.compass_step_count),
                **{f"mean_{key}": sum(row[key] for row in rows) / max(1, len(rows))
                   for key in ("delta_survival_ratio", "frac_weights_moved", "step_cos_vs_fp32")}}

    def training_peak_bytes(self):
        if self._device.type == "cuda":
            return max(self._training_peak_bytes, torch.cuda.max_memory_allocated(self._device))
        return 0

    def state_dict(self):
        self._flush_telemetry()
        return {**super().state_dict(), "study54": {
            "seed": self._seed, "mode": self.rounding_mode, "step": self.compass_step_count,
            "applied": self.compass_applied_steps, "step_ms": self._step_ms,
            "diagnostics": self._diagnostics.copy(), "compass_stats": self.last_compass_stats.copy(),
            "training_metrics": self.training_metrics.copy(), "training_peak_bytes": self.training_peak_bytes(),
        }}

    def load_state_dict(self, state_dict):
        info = state_dict["study54"]
        if (info["seed"], info["mode"]) != (self._seed, self.rounding_mode):
            raise ValueError("Study 54 checkpoint arm differs")
        super().load_state_dict({k: v for k, v in state_dict.items() if k != "study54"})
        self.compass_step_count = info["step"]
        self.compass_applied_steps = info["applied"]
        self._step_ms = info["step_ms"]
        self.training_metrics = info["training_metrics"].copy()
        self._training_peak_bytes = info["training_peak_bytes"]
        self._diagnostics = info["diagnostics"].copy()
        self.last_compass_stats = info["compass_stats"].copy()
        self._pending_diagnostics.clear()
        self._pending_timings.clear()
        self.__dict__.pop("_last_compass_tensor", None)
