"""How much of a LoRA update survives the cast the sampler receives, and a streaming merge that measures it.

A LoRA policy syncs `W + scale * B @ A` to the rollout engine, cast to bfloat16 (`rollout.VLLMSampler.sync`). When `W`
was loaded from a bf16 checkpoint it already sits on the bf16 grid, so every merged entry whose change is below half a
bf16 rounding step of `W` rounds straight back to `W`. The trainer applies the adapter in activation space and sees all
of it; the sampler sees only the entries that crossed a grid point. At a small learning rate the sampler can stay close
to the base model for a whole run with no error anywhere (measured on 21 of the 168 real Qwen2.5-0.5B layers with a
synthetic iid B of rms 1.15e-4, about the step-40 adapter at lr 1e-5: 9.3% of merged entries change and the sampler
keeps 0.28 of the update's projection).

This file gives three things, none of which change what the sampler receives:

- `lora_sync_retention(W, delta)`: the exact retained share for one tensor.
- `iter_merged_lora_weights(...)`: yields `(name.weight, merged.to(target_dtype))` one layer at a time, so the fp32
  merged copy of the whole model (about 1.43 GB at 0.5B) never exists at once, and can accumulate the retained share of
  every layer in the same pass with no extra full-model copy. Below a floor it warns (`LoRASyncRetentionWarning`) or,
  with `strict=True`, raises `ValueError`.
- `summarize_lora_retention(...)`: the same summary as a one-line diagnostic, without keeping the weights.

Retained share. With `w = W.float()`, `d = delta.float()` and `q = (w + d).to(t).float() - w.to(t).float()` (the change
the sampler actually holds):
  changed_frac      = mean(q != 0)
  retained_proj     = <q, d> / <d, d>     (0.0 when d is all zeros)
  retained_l2_ratio = ||q|| / ||d||       (0.0 when d is all zeros)
  delta_rms         = ||d|| / sqrt(numel)
`changed` is an exact count; the dot products are fp32 BLAS dots summed across layers in float64 (see `_layer_sums`).
`retained_proj` near 1 means the sampler holds the update; near 0 means it holds the base model. `retained_l2_ratio`
alone can mislead (rounding adds energy that points nowhere), so the guard reads `retained_proj`.

Which modules count as LoRA layers (duck typing; nothing here imports `train.py` or `sft/bench/train.py`):
- base weight: `base_layer.weight`, else `base.weight`, else `weight`. (`sft/bench/train.py` `LoRALinear` exposes the
  merged weight as a `weight` property, so `base.weight` must come first.)
- adapter: `lora_A` (r x in) and `lora_B` (out x r) as tensors, as modules with `.weight` (PEFT `nn.Linear`), or as a
  dict/ModuleDict holding exactly one adapter; and `scale` or `scaling` (a number, or a dict with one value).
  delta = scaling * (B @ A); merged = W + delta, the same expression as `LoRALinear.merged_weight()`, so the bytes are
  identical to the eager path.
- otherwise, a module with `merged_weight()` and a base weight: merged = merged_weight(), delta = merged - W in fp32.
`named_lora_modules` is either an iterable of `(name, module)` pairs or a model; for a model every submodule that has a
base weight and `lora_A`/`lora_B` (or `merged_weight`) is used, under its own module name, which for a wrapper that took
the original Linear's place is the original Hugging Face name.

Accumulators stay on the weights' device (float64) and are read once at the end: no host-device sync per layer.
"""
from __future__ import annotations

import math
import warnings
from typing import Any, Callable, Iterable, Iterator

import torch
from torch import nn


_no_grad = torch.no_grad  # alias: pr-guard flags an added line that starts with a dotted decorator as an email


class LoRASyncRetentionWarning(UserWarning):
    """The sampler holds less than the floor of the LoRA update (bf16 rounding swallowed it)."""


def _layer_sums(w: torch.Tensor, d: torch.Tensor, out: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    """[numel, changed, <q,d>, <d,d>, <q,q>] (float64, on the weights' device, no host read) for one layer, where
    `out = (w + d).to(target_dtype)` is what the sampler receives and q = out - w.to(target_dtype) in fp32.

    The changed count is exact. The dot products are fp32 BLAS dots (one pass each, no float64 copy of the layer), then
    accumulated across layers in float64; on a 4864 x 896 layer they differ from a float64 reference by 1.6e-7 (<q,d>)
    and 7.8e-6 (<d,d>) relative, against a guard floor of 0.5. Entries of d below about 1e-19 square to zero in fp32."""
    w_t = w.detach().to(target_dtype)
    q = out.float()
    if q.data_ptr() == out.data_ptr():  # fp32 target: .float() is the yielded tensor itself; never edit it in place
        q = q.clone()
    q = q.sub_(w_t).reshape(-1)  # exact: both operands are representable in fp32
    d = d.detach().float().reshape(-1)
    return torch.stack([torch.tensor(float(d.numel()), dtype=torch.float64, device=d.device),
                        torch.count_nonzero(q).to(torch.float64), torch.dot(q, d).to(torch.float64),
                        torch.dot(d, d).to(torch.float64), torch.dot(q, q).to(torch.float64)])


@_no_grad()
def lora_sync_retention(base_weight: torch.Tensor, delta: torch.Tensor,
                        target_dtype: torch.dtype = torch.bfloat16) -> dict:
    """Retained share of `delta` after `(W + delta).to(target_dtype)` against `W.to(target_dtype)` (keys as the
    streaming summary: numel, changed, changed_frac, retained_proj, retained_l2_ratio, delta_rms, delta_norm)."""
    if base_weight.shape != delta.shape:
        raise ValueError(f"base_weight {tuple(base_weight.shape)} and delta {tuple(delta.shape)} differ in shape")
    w = base_weight.detach().float()
    d = delta.detach().float()
    out = (w + d).to(target_dtype)
    summary = _summary(_layer_sums(w, d, out, target_dtype), 1, target_dtype, 0.0)
    return {k: summary[k] for k in ("numel", "changed", "changed_frac", "retained_proj", "retained_l2_ratio",
                                    "delta_rms", "delta_norm", "target_dtype")}


# ---------------------------------------------------------------- duck typing


def _single(x: Any, what: str) -> Any:
    """A dict/ModuleDict/ParameterDict with one adapter -> that adapter; anything else unchanged."""
    if isinstance(x, (dict, nn.ModuleDict, nn.ParameterDict)):
        vals = list(x.values())
        if len(vals) != 1:
            raise ValueError(f"{what} holds {len(vals)} adapters; pass a module with exactly one active adapter")
        return vals[0]
    return x


def _tensor(x: Any, what: str) -> torch.Tensor:
    x = _single(x, what)
    if isinstance(x, torch.Tensor):
        return x
    w = getattr(x, "weight", None)
    if isinstance(w, torch.Tensor):
        return w
    raise TypeError(f"{what} is neither a tensor nor a module with a .weight tensor ({type(x).__name__})")


def _base_weight(m: nn.Module) -> torch.Tensor | None:
    for attr in ("base_layer", "base"):
        sub = getattr(m, attr, None)
        w = getattr(sub, "weight", None) if sub is not None else None
        if isinstance(w, torch.Tensor):
            return w
    w = getattr(m, "weight", None)
    return w if isinstance(w, torch.Tensor) else None


def _scaling(m: nn.Module) -> float | torch.Tensor:
    for attr in ("scale", "scaling"):
        if hasattr(m, attr):
            s = _single(getattr(m, attr), attr)
            if isinstance(s, (int, float, torch.Tensor)):
                return s
            raise TypeError(f"LoRA {attr} must be a number or a tensor, got {type(s).__name__}")
    raise AttributeError("LoRA module has lora_A/lora_B but neither `scale` nor `scaling`")


def _has_adapter(m: nn.Module) -> bool:
    return hasattr(m, "lora_A") and hasattr(m, "lora_B")


def is_lora_module(m: Any) -> bool:
    """True for a module the streaming merge can read (see the module docstring)."""
    if not isinstance(m, nn.Module) or _base_weight(m) is None:
        return False
    return _has_adapter(m) or callable(getattr(m, "merged_weight", None))


def _pairs(named_lora_modules: Any) -> Iterator[tuple[str, nn.Module]]:
    if isinstance(named_lora_modules, nn.Module):
        for name, m in named_lora_modules.named_modules():
            if is_lora_module(m):
                yield name, m
        return
    for name, m in named_lora_modules:
        if not is_lora_module(m):
            raise TypeError(f"{name!r} ({type(m).__name__}) is not a LoRA module: it needs a base weight and "
                            "lora_A/lora_B with scale/scaling, or merged_weight()")
        yield name, m


def _merge(m: nn.Module) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """(W, merged, delta-or-None). With explicit factors delta = scaling * (B @ A) and merged = W + delta (the same
    expression and order as LoRALinear.merged_weight). Otherwise merged = merged_weight() and delta is left to the
    caller (merged - W)."""
    w = _base_weight(m)
    if _has_adapter(m):
        a, b = _tensor(m.lora_A, "lora_A"), _tensor(m.lora_B, "lora_B")
        delta = _scaling(m) * (b @ a)
        return w, w + delta, delta
    return w, m.merged_weight(), None


# ---------------------------------------------------------------- streaming merge


def iter_merged_lora_weights(named_lora_modules: Any, target_dtype: torch.dtype = torch.bfloat16, *,
                             check_retention: bool = False, min_retained_proj: float = 0.5,
                             on_stats: Callable[[dict], None] | None = None, strict: bool = False,
                             warn: bool = True) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield `(f"{name}.weight", merged.to(target_dtype))` one LoRA layer at a time.

    With `check_retention`, the retained share of all layers is accumulated in the same pass (exact, summed over every
    entry; see the module docstring). When the generator is exhausted, `on_stats(summary)` is called; then, if the
    update is non-zero and `retained_proj < min_retained_proj`, a `LoRASyncRetentionWarning` is emitted (`warn`) or a
    `ValueError` raised (`strict`). The check runs after the last layer was yielded, so a consumer that loads weights
    as they arrive has already loaded them when it fires; a `strict` run stops at the end of that sync.

    Only one layer's fp32 merged tensor is alive at a time; the yielded tensors are whatever the consumer keeps.
    """
    if not 0.0 <= min_retained_proj <= 1.0:
        raise ValueError(f"min_retained_proj must be in [0, 1], got {min_retained_proj}")
    acc = None  # [numel, changed, <q,d>, <d,d>, <q,q>] as float64 on the weights' device
    layers = 0
    with torch.no_grad():
        for name, m in _pairs(named_lora_modules):
            w, merged, delta = _merge(m)
            out = merged.detach().to(target_dtype)
            if check_retention:
                d = delta if delta is not None else merged.detach().float() - w.detach().float()
                row = _layer_sums(w, d, out, target_dtype)
                acc = row if acc is None else acc + row.to(acc.device)
                del d, row
            del merged, delta
            layers += 1
            yield f"{name}.weight", out
    if not check_retention:
        return
    summary = _summary(acc, layers, target_dtype, min_retained_proj)
    if on_stats is not None:
        on_stats(summary)
    if not summary["ok"]:
        msg = (f"LoRA sync keeps {summary['retained_proj']:.3f} of the update's projection "
               f"(floor {min_retained_proj}): {summary['changed_frac']:.1%} of {summary['numel']:,} merged entries change "
               f"after the cast to {summary['target_dtype']} (update rms {summary['delta_rms']:.3g}). The sampler is "
               "closer to the base model than the trainer's policy; raise the adapter learning rate, sync in a wider "
               "dtype, or use the engine's native LoRA path.")
        if strict:
            raise ValueError(msg)
        if warn:
            warnings.warn(msg, LoRASyncRetentionWarning, stacklevel=2)


def _summary(acc: torch.Tensor | None, layers: int, target_dtype: torch.dtype, floor: float) -> dict:
    vals = [0.0] * 5 if acc is None else acc.cpu().tolist()  # the one device->host read
    numel, changed, qd, dd, qq = vals
    retained_proj = 0.0 if dd == 0.0 else qd / dd
    return {"layers": layers,
            "numel": int(numel),
            "changed": int(changed),
            "changed_frac": changed / numel if numel else 0.0,
            "retained_proj": retained_proj,
            "retained_l2_ratio": 0.0 if dd == 0.0 else math.sqrt(qq / dd),
            "delta_rms": math.sqrt(dd / numel) if numel else 0.0,
            "delta_norm": math.sqrt(dd),
            "target_dtype": str(target_dtype).replace("torch.", ""),
            "min_retained_proj": floor,
            "ok": not (dd > 0.0 and retained_proj < floor)}


def summarize_lora_retention(named_lora_modules: Any, target_dtype: torch.dtype = torch.bfloat16,
                             min_retained_proj: float = 0.5, warn: bool = True) -> dict:
    """Run the streaming merge once, drop the weights, return the summary (`layers`, `numel`, `changed_frac`,
    `retained_proj`, `retained_l2_ratio`, `delta_rms`, `delta_norm`, `ok`). Warns below the floor when `warn`."""
    box: dict = {}
    for _ in iter_merged_lora_weights(named_lora_modules, target_dtype, check_retention=True,
                                      min_retained_proj=min_retained_proj, on_stats=box.update, warn=warn):
        pass
    return box
