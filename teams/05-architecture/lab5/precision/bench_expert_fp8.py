"""Benchmark bf16 against fp8 (per-tensor, rowwise, block scaling) for MoE expert matmuls.

Finds, per expert shape, the number of tokens per expert from which fp8 is faster than bf16 on forward + backward with
every cast counted. Two families of arms, each against its own bf16 baseline:

  single expert    one SwiGLU expert (gate, up, down; no bias) on M tokens, bf16 autocast, fp32 master weights.
     bf16                 nn.Linear under torch.autocast(bfloat16)                        family baseline
     fp8_tensorwise       torchao Float8LinearConfig "tensorwise": one dynamic scale per tensor
     fp8_rowwise          torchao "rowwise": per row of the left operand, per column of the right
     fp8_rowwise_gw_hp    torchao "rowwise_with_gw_hp": rowwise, weight-gradient GEMM in bf16
     fp8_blockwise        torchao blockwise prototype (1x128 activations, 128x128 weights), when available

  grouped experts  G = experts / 8 experts in one grouped GEMM per matrix, M tokens each. Compute capability 9.0.
     grouped_bf16         torch._grouped_mm                                                family baseline
     grouped_fp8          torchao.prototype.moe_training._scaled_grouped_mm

Measurement: torch.compile(dynamic=False) with the dynamo cache reset per token count; warm-up before timing; CUDA
events per repetition with one synchronisation per batch; a 256 MiB L2 flush before each repetition, outside the timed
window; arms interleaved in shuffled order over several rounds; median, p10 and p90; profiler kernel time as a second
metric; a win requires speedup > 1 + --win-margin at that M and at every larger M measured.

Ablations of the single-expert family (each applies to every arm, bf16 included):
  --per-linear-compile   compile gate, up and down separately instead of the whole expert as one graph, so the fp8 cast
                         of x is not shared between gate and up and nothing fuses across the linears
  --bf16-weights         bf16 weights instead of fp32 master weights cast inside the step

Usage:
  python teams/05-architecture/lab5/precision/bench_expert_fp8.py --preflight --out out/preflight
  python teams/05-architecture/lab5/precision/bench_expert_fp8.py --smoke-cpu --out out/smoke
  python teams/05-architecture/lab5/precision/bench_expert_fp8.py --accuracy-only --out out/accuracy
  python teams/05-architecture/lab5/precision/bench_expert_fp8.py --out out/sweep
  python teams/05-architecture/lab5/precision/bench_expert_fp8.py --per-linear-compile --out out/per_linear

Outputs in --out: rows.csv, rows.jsonl, quant_error.csv (simulated rounding, accuracy only), env.json, summary.md.

fp8 GEMMs need compute capability 8.9 (L4, L40S) or 9.0 (H100, H200). Arms that cannot run on the installed hardware
or library version are written as skipped rows with the reason.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import shapes as shp  # noqa: E402

FP8_MAX = 448.0  # float8_e4m3fn
SINGLE_ARMS = ("bf16", "fp8_tensorwise", "fp8_rowwise", "fp8_rowwise_gw_hp", "fp8_blockwise")
GROUPED_ARMS = ("grouped_bf16", "grouped_fp8")
ARMS = SINGLE_ARMS + GROUPED_ARMS
BASELINE = {**{a: "bf16" for a in SINGLE_ARMS}, **{a: "grouped_bf16" for a in GROUPED_ARMS}}
DEFAULT_M = (128, 256, 512, 1024, 2048, 4096, 8192, 16384)
DEFAULT_DESIGNS = ("dryrun2", "A1", "B3", "qwen3_30b", "dsv3")
EP = 8                      # experts are split over one node of 8 GPUs (the brief's planning assumption)
GROUPED_MAX_ROWS = 262144   # G x M cap for the grouped family (keeps the fp32 input under ~4.3 GB at d = 4096)
L2_FLUSH_BYTES = 256 * 2**20


# ----------------------------------------------------------------------------------------------- modules


class Expert(nn.Module):
    """One SwiGLU expert, the same math as harness/week2/model.py SwiGLU (bias=False)."""

    def __init__(self, d: int, h: int):
        super().__init__()
        self.gate = nn.Linear(d, h, bias=False)
        self.up = nn.Linear(d, h, bias=False)
        self.down = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class GroupedExperts(nn.Module):
    """G SwiGLU experts run as one grouped GEMM per matrix. fp32 master weights, cast to bf16 inside the step."""

    def __init__(self, g: int, d: int, h: int, mm):
        super().__init__()
        self.w_gate = nn.Parameter(torch.randn(g, h, d) / math.sqrt(d))
        self.w_up = nn.Parameter(torch.randn(g, h, d) / math.sqrt(d))
        self.w_down = nn.Parameter(torch.randn(g, d, h) / math.sqrt(h))
        self.mm = mm

    def forward(self, x, offs):
        bf = torch.bfloat16
        xb = x.to(bf)
        # B operands are [G, K, N] views of the [G, N, K] weights (column-major per group), the layout grouped GEMMs take
        gte = self.mm(xb, self.w_gate.to(bf).transpose(-2, -1), offs)
        up = self.mm(xb, self.w_up.to(bf).transpose(-2, -1), offs)
        return self.mm(F.silu(gte) * up, self.w_down.to(bf).transpose(-2, -1), offs)


# ----------------------------------------------------------------------------------------------- arms


def capability(device: torch.device) -> tuple[int, int]:
    return torch.cuda.get_device_capability(device) if device.type == "cuda" else (0, 0)


def arm_unavailable(arm: str, device: torch.device) -> str:
    """'' when the arm can be attempted on this device, else the reason it cannot."""
    if arm == "bf16":
        return ""
    if device.type != "cuda":
        return "no CUDA device"
    cap = capability(device)
    if arm.startswith("grouped") and cap < (9, 0):
        return f"grouped GEMM needs compute capability 9.0, this GPU is {cap[0]}.{cap[1]}"
    if arm.startswith("fp8") and cap < (8, 9):
        return f"compute capability {cap[0]}.{cap[1]} < 8.9 has no fp8 tensor cores"
    return ""


def fp8_supported(device: torch.device) -> tuple[bool, str]:
    why = arm_unavailable("fp8_tensorwise", device)
    return (not why), why


def make_single(arm: str, base: nn.Module) -> nn.Module:
    """A deep copy of `base` converted for a single-expert arm. Raises with a reason when the arm is unavailable."""
    mod = copy.deepcopy(base)
    if arm == "bf16":
        return mod
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training
    if arm in ("fp8_tensorwise", "fp8_rowwise", "fp8_rowwise_gw_hp"):
        recipe = {"fp8_tensorwise": "tensorwise", "fp8_rowwise": "rowwise",
                  "fp8_rowwise_gw_hp": "rowwise_with_gw_hp"}[arm]
        return convert_to_float8_training(mod, config=Float8LinearConfig.from_recipe_name(recipe))
    if arm == "fp8_blockwise":
        return _blockwise(mod)
    raise ValueError(arm)


def _blockwise(mod: nn.Module) -> nn.Module:
    """DeepSeek-V3 style 1x128 / 128x128 block scaling from torchao's prototype, if this build has it. Its location and
    constructor have moved between releases, so the known spellings are tried and the failure is reported, not guessed."""
    from torchao.prototype.blockwise_fp8_training.linear import Float8BlockwiseLinear  # type: ignore
    errors = []
    for name in ("gate", "up", "down"):
        lin, new = getattr(mod, name), None
        for build in (lambda: Float8BlockwiseLinear.from_float(lin),
                      lambda: Float8BlockwiseLinear(lin.in_features, lin.out_features, bias=False)):
            try:
                new = build()
                break
            except Exception as exc:  # pragma: no cover - depends on the environment
                errors.append(f"{type(exc).__name__}: {exc}")
        if new is None:
            raise RuntimeError("Float8BlockwiseLinear could not be built: " + " | ".join(errors[-2:]))
        if new.weight.data_ptr() != lin.weight.data_ptr():
            with torch.no_grad():
                new.weight.copy_(lin.weight)
        setattr(mod, name, new)
    return mod


def grouped_mm_fn(arm: str):
    if arm == "grouped_bf16":
        return lambda a, b, offs: torch._grouped_mm(a, b, offs=offs, out_dtype=torch.bfloat16)
    from torchao.prototype.moe_training import _scaled_grouped_mm  # type: ignore
    return lambda a, b, offs: _scaled_grouped_mm(a, b, offs=offs, out_dtype=torch.bfloat16)


# ----------------------------------------------------------------------------------------------- simulated rounding


def fake_fp8(x: torch.Tensor, granularity: str, block: int = 128) -> torch.Tensor:
    """Quantize x to float8_e4m3fn with the given scale granularity and dequantize back to float32 (rounding only).

    granularity: "tensor" (one scale), "row" (one per row), "tile" (1 x block along the last dim), "block"
    (block x block). Dims are zero-padded to a multiple of `block` for tile / block and cropped back.
    """
    x = x.float()
    if granularity == "tensor":
        return _qdq(x, x.abs().amax())
    if granularity == "row":
        return _qdq(x, x.abs().amax(dim=-1, keepdim=True))
    if granularity not in ("tile", "block"):
        raise ValueError(granularity)
    rows, cols = x.shape
    xp = F.pad(x, (0, (-cols) % block, 0, (-rows) % block if granularity == "block" else 0))
    R, C = xp.shape
    if granularity == "tile":
        v = xp.view(R, C // block, block)
        out = _qdq(v, v.abs().amax(dim=-1, keepdim=True)).view(R, C)
    else:
        v = xp.view(R // block, block, C // block, block)
        out = _qdq(v, v.abs().amax(dim=(1, 3), keepdim=True)).view(R, C)
    return out[:rows, :cols]


def _qdq(x: torch.Tensor, amax: torch.Tensor) -> torch.Tensor:
    scale = FP8_MAX / amax.clamp(min=1e-12)
    return (x * scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float() / scale


RECIPE_GRANULARITY = {  # recipe: (activation granularity, weight granularity)
    "tensorwise": ("tensor", "tensor"),
    "rowwise": ("row", "row"),
    "blockwise_1x128_128x128": ("tile", "block"),
}


def quant_error_rows(m: int, d: int, h: int, seed: int = 0, outlier_frac: float = 0.002,
                     outlier_scale: float = 50.0) -> list[dict]:
    """Relative error ||Y_q - Y|| / ||Y|| of Y = X @ W.T when X and W are fp8-rounded per recipe. X has a few outlier
    channels, the pattern that hurts per-tensor scales in LLM activations. Synthetic: accuracy indication only."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(m, d, generator=g)
    n_out = max(1, int(round(outlier_frac * d)))
    x[:, torch.randperm(d, generator=g)[:n_out]] *= outlier_scale
    w = torch.randn(h, d, generator=g) / math.sqrt(d)
    y = x @ w.T
    rows = []
    for recipe, (ga, gw) in RECIPE_GRANULARITY.items():
        yq = fake_fp8(x, ga) @ fake_fp8(w, gw).T
        rows.append({"M": m, "d": d, "h": h, "recipe": recipe, "act_scale": ga, "weight_scale": gw,
                     "outlier_channels": n_out, "outlier_scale": outlier_scale,
                     "rel_error_Y": float((yq - y).norm() / y.norm()), "kind": "simulated"})
    return rows


# ----------------------------------------------------------------------------------------------- timing


def time_steps(steps: dict, device: torch.device, warmup: int, reps: int, rounds: int, flush: bool,
               seed: int) -> dict:
    """{arm: [ms per repetition]} for every step, arms interleaved in a shuffled order per round (do_bench style)."""
    for fn in steps.values():
        for _ in range(warmup):
            fn()
    times = {a: [] for a in steps}
    rng = random.Random(seed)
    cuda = device.type == "cuda"
    cache = torch.empty(L2_FLUSH_BYTES, dtype=torch.int8, device=device) if (cuda and flush) else None
    if cuda:
        torch.cuda.synchronize(device)
    for _ in range(rounds):
        order = list(steps)
        rng.shuffle(order)
        for arm in order:
            fn = steps[arm]
            if cuda:
                ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
                for s, e in ev:
                    if cache is not None:
                        cache.zero_()
                    s.record()
                    fn()
                    e.record()
                torch.cuda.synchronize(device)
                times[arm] += [s.elapsed_time(e) for s, e in ev]
            else:
                for _ in range(reps):
                    t0 = time.perf_counter()
                    fn()
                    times[arm].append((time.perf_counter() - t0) * 1e3)
    return times


def kernel_ms(fn, device: torch.device, n: int = 5):
    """Mean GPU kernel time per step (sum of CUDA kernel durations from the profiler), or None if unavailable."""
    if device.type != "cuda":
        return None
    try:
        from torch.autograd import DeviceType
        from torch.profiler import ProfilerActivity, profile
        torch.cuda.synchronize(device)
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(n):
                fn()
            torch.cuda.synchronize(device)
        us = sum(e.time_range.elapsed_us() for e in prof.events() if e.device_type == DeviceType.CUDA)
        return us / n / 1e3
    except Exception:
        return None


def peak_mib(fn, device: torch.device):
    """Transient memory of one step: peak allocated during the step minus what was allocated before it."""
    if device.type != "cuda":
        return float("nan")
    torch.cuda.synchronize(device)
    before = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    fn()
    torch.cuda.synchronize(device)
    return (torch.cuda.max_memory_allocated(device) - before) / 2**20


def _pct(xs, q):
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def _rel(a, b) -> float:
    a, b = a.float(), b.float()
    den = b.norm()
    return float((a - b).norm() / den) if den > 0 else float((a - b).norm())


# ----------------------------------------------------------------------------------------------- cases


def _prepare(mod, compile_, per_linear=False):
    """The callable to time. Whole module compiled as one graph, or (per_linear) each child linear compiled alone."""
    if not compile_:
        return mod
    if not per_linear:
        return torch.compile(mod, dynamic=False)
    for name in ("gate", "up", "down"):
        setattr(mod, name, torch.compile(getattr(mod, name), dynamic=False))
    return mod


def _skip_reason(arm: str, device: torch.device, failed: dict) -> str:
    """'' when the arm should be attempted; otherwise why it is skipped (hardware, or an earlier failure)."""
    why = arm_unavailable(arm, device)
    if not why and arm in failed:
        why = f"failed at a smaller M: {failed[arm]}"
    return why


def _failure(arm: str, exc: Exception, failed: dict) -> str:
    """The skip reason for an exception. Non-memory failures are remembered so later token counts skip the arm."""
    reason = f"{type(exc).__name__}: {str(exc).splitlines()[0][:180] if str(exc) else ''}"
    if "out of memory" not in reason.lower():
        failed[arm] = reason
    return reason


def build_single_cases(base, arms, m, device, compile_, seed, failed=None, per_linear=False, bf16_weights=False):
    """Per arm: a step closure plus correctness numbers. Returns (cases, skipped_rows).

    per_linear: compile each linear alone (see _prepare). bf16_weights: weights held in bf16, not fp32 master weights.
    """
    failed = {} if failed is None else failed
    d = base.gate.in_features
    g = torch.Generator().manual_seed(seed)
    x0 = torch.randn(m, d, generator=g).to(device)
    go = torch.randn(m, d, generator=g).to(device)
    ref_mod = copy.deepcopy(base).to(device).float()
    xr = x0.clone().requires_grad_(True)
    ref_mod(xr).backward(go)
    ref = {"y": ref_mod(x0).detach(), "dx": xr.grad.detach(), "dw": ref_mod.gate.weight.grad.detach()}
    go_bf = go.to(torch.bfloat16)
    cases, skipped = {}, []
    for arm in arms:
        why = _skip_reason(arm, device, failed)
        if why:
            skipped.append((arm, why))
            continue
        try:
            mod = make_single(arm, base).to(device)
            if bf16_weights:
                mod = mod.to(torch.bfloat16)
            fn = _prepare(mod, compile_, per_linear)
            x = x0.clone().requires_grad_(True)

            def step(mod=mod, fn=fn, x=x):
                mod.zero_grad(set_to_none=True)
                x.grad = None
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    y = fn(x)
                y.backward(go_bf if y.dtype == torch.bfloat16 else go)
                return y

            cases[arm] = _check(mod, step, x, ref, [mod.gate, mod.up, mod.down], lambda m_: m_.gate.weight)
        except Exception as exc:
            skipped.append((arm, _failure(arm, exc, failed)))
    return cases, skipped


def build_grouped_cases(design, arms, m, device, compile_, seed, failed=None):
    failed = {} if failed is None else failed
    d, h, e = shp.DESIGNS[design][0], shp.DESIGNS[design][1], shp.DESIGNS[design][2]
    grp = max(1, e // EP)
    cases, skipped = {}, []
    unavailable = {a: _skip_reason(a, device, failed) for a in arms}
    if all(unavailable.values()):
        return cases, list(unavailable.items()), grp
    if grp * m > GROUPED_MAX_ROWS:
        return cases, [(a, unavailable[a] or f"G x M = {grp * m} > {GROUPED_MAX_ROWS} rows cap") for a in arms], grp
    g = torch.Generator().manual_seed(seed)
    x0 = torch.randn(grp * m, d, generator=g).to(device)
    go = torch.randn(grp * m, d, generator=g).to(device).to(torch.bfloat16)
    offs = torch.arange(1, grp + 1, device=device, dtype=torch.int32) * m
    torch.manual_seed(seed)
    master = GroupedExperts(grp, d, h, mm=None)
    ref = None
    for arm in arms:
        if unavailable[arm]:
            skipped.append((arm, unavailable[arm]))
            continue
        try:
            if ref is None:
                ref = _grouped_reference(master, x0, go, m, device)
            mod = copy.deepcopy(master).to(device)
            mod.mm = grouped_mm_fn(arm)
            fn = _prepare(mod, compile_)
            x = x0.clone().requires_grad_(True)

            def step(mod=mod, fn=fn, x=x):
                mod.zero_grad(set_to_none=True)
                x.grad = None
                y = fn(x, offs)
                y.backward(go)
                return y

            cases[arm] = _check(mod, step, x, ref, [mod], lambda m_: m_.w_gate)
        except Exception as exc:
            skipped.append((arm, _failure(arm, exc, failed)))
    return cases, skipped, grp


def _grouped_reference(master, x0, go, m, device):
    """fp32 loop over the groups: the exact answer the grouped kernels approximate."""
    mod = copy.deepcopy(master).to(device).float()
    x = x0.clone().requires_grad_(True)
    ys = []
    for i in range(mod.w_gate.shape[0]):
        xi = x[i * m:(i + 1) * m]
        ys.append((F.silu(xi @ mod.w_gate[i].T) * (xi @ mod.w_up[i].T)) @ mod.w_down[i].T)
    y = torch.cat(ys)
    y.backward(go.float())
    return {"y": y.detach(), "dx": x.grad.detach(), "dw": mod.w_gate.grad.detach()}


def _check(mod, step, x, ref, coverage_modules, weight_of):
    """Three fresh passes (they also warm up / compile): errors vs fp32, non-finite counts, gradient coverage.

    `nonfinite_per_pass` counts non-finite values in Y, dX and dW for each pass, so a fault confined to the first
    (compiling) call or to one tensor can be told apart from a persistent one. Errors are taken from the last pass.
    """
    per_pass = []
    for _ in range(3):
        y = step()
        per_pass.append([int((~torch.isfinite(t.float())).sum()) if t is not None else 0
                         for t in (y, x.grad, weight_of(mod).grad)])
    nonfinite = sum(map(sum, per_pass))
    uncovered = sorted(n for mm in coverage_modules for n, p in mm.named_parameters()
                       if p.requires_grad and (p.grad is None or float(p.grad.abs().max()) == 0.0))
    w_grad = weight_of(mod).grad
    return {
        "step": step,
        "rel_err_Y": _rel(y.detach(), ref["y"]),
        "rel_err_dX": _rel(x.grad, ref["dx"]),
        "rel_err_dW_gate": _rel(w_grad, ref["dw"]) if w_grad is not None else float("nan"),
        "nonfinite": nonfinite,
        # per pass "Y/dX/dW" counts, e.g. "0/0/1024;0/0/0;0/0/0" = only the first call's weight gradient
        "nonfinite_per_pass": ";".join("/".join(map(str, p)) for p in per_pass),
        "grad_uncovered": ";".join(uncovered),
    }


# ----------------------------------------------------------------------------------------------- sweep


def sweep(designs, ms, arms, device, warmup, reps, rounds, compile_, flush, seed, kernel_time=True,
          retry_failed=False, per_linear=False, bf16_weights=False) -> list[dict]:
    rows = []
    failed: dict = {}   # arm -> reason; an arm that failed for a non-memory reason is not rebuilt at later M
    single = [a for a in arms if a in SINGLE_ARMS]
    grouped = [a for a in arms if a in GROUPED_ARMS]
    compile_ = compile_ and device.type == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False   # the fp32 reference must be true fp32
    dynamo = None
    if compile_:
        import torch._dynamo as dynamo
        for key in ("recompile_limit", "cache_size_limit"):   # renamed across torch releases
            if hasattr(dynamo.config, key):
                setattr(dynamo.config, key, max(64, getattr(dynamo.config, key)))
    for name in designs:
        d, h = shp.DESIGNS[name][0], shp.DESIGNS[name][1]
        torch.manual_seed(seed)
        base = Expert(d, h)
        for m in ms:
            for family, fam_arms in (("single", single), ("grouped", grouped)):
                if not fam_arms:
                    continue
                if dynamo is not None:
                    dynamo.reset()   # fresh cache: no recompile-limit fallback, no dynamic-shape kernels
                if retry_failed:
                    failed.clear()
                if family == "single":
                    cases, skipped, grp = (*build_single_cases(base, fam_arms, m, device, compile_, seed, failed,
                                                                per_linear, bf16_weights), 1)
                else:
                    cases, skipped, grp = build_grouped_cases(name, fam_arms, m, device, compile_, seed, failed)
                common = {"design": name, "M": m, "d": d, "h": h, "family": family, "experts_in_step": grp,
                          "variant": variant_name(per_linear, bf16_weights) if family == "single" else "grouped"}
                for arm, why in skipped:
                    rows.append({**common, "arm": arm, "status": "skipped", "reason": why})
                if not cases:
                    continue
                times = time_steps({a: c["step"] for a, c in cases.items()}, device, warmup, reps, rounds, flush,
                                   seed)
                flops = shp.expert_flops(m, d, h) * grp
                med = {a: statistics.median(t) for a, t in times.items()}
                for arm, c in cases.items():
                    base_arm = BASELINE[arm]
                    k_ms = kernel_ms(c["step"], device) if kernel_time else None
                    # A row with non-finite outputs or gradients is recorded but never counts as a result.
                    status = "ok" if c["nonfinite"] == 0 else "invalid_nonfinite"
                    r = {**common, "arm": arm, "status": status, "baseline": base_arm, "compiled": compile_,
                         "median_ms": med[arm], "p10_ms": _pct(times[arm], 0.1), "p90_ms": _pct(times[arm], 0.9),
                         "n_timed": len(times[arm]), "tflops": flops / (med[arm] * 1e-3) / 1e12,
                         "speedup": (med[base_arm] / med[arm]) if base_arm in med else None,
                         "kernel_ms": k_ms, "peak_mib": peak_mib(c["step"], device),
                         **{k: v for k, v in c.items() if k != "step"}}
                    rows.append(r)
                for r in rows[-len(cases):]:
                    if r.get("kernel_ms") is not None:
                        kb = next((q.get("kernel_ms") for q in rows[-len(cases):] if q["arm"] == r["baseline"]), None)
                        r["kernel_speedup"] = (kb / r["kernel_ms"]) if kb else None
                    print(f"{name:10s} M={m:6d} {r['arm']:18s} {r['median_ms']:8.3f} ms  "
                          f"{(r['speedup'] or float('nan')):5.2f}x  kernel {(r.get('kernel_speedup') or float('nan')):5.2f}x  "
                          f"errY={r['rel_err_Y']:.2e} nonfinite={r['nonfinite']}", flush=True)
                del cases
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    return rows


def variant_name(per_linear: bool, bf16_weights: bool) -> str:
    """Label of the single-expert variant: how it is compiled and which weight dtype it holds."""
    return f"{'per_linear' if per_linear else 'whole_expert'}_{'bf16' if bf16_weights else 'fp32'}_weights"


def preflight(device: torch.device, arms, compile_: bool, seed: int = 1234) -> list[dict]:
    """One tiny step (d = h = 256, M = 256) per arm: which arms run here, and whether their outputs are finite."""
    if compile_ and device.type == "cuda":
        import torch._dynamo as dynamo
        dynamo.reset()
    torch.manual_seed(seed)
    base = Expert(256, 256)
    single = [a for a in arms if a in SINGLE_ARMS]
    grouped = [a for a in arms if a in GROUPED_ARMS]
    cases, skipped = build_single_cases(base, single, 256, device, compile_ and device.type == "cuda", seed)
    shp.DESIGNS.setdefault("preflight", (256, 256, 16, 2, 2, "preflight shape"))
    gcases, gskipped, _ = build_grouped_cases("preflight", grouped, 256, device, compile_ and device.type == "cuda", seed)
    out = [{"arm": a, "status": "runs" if c["nonfinite"] == 0 else "non-finite",
            "detail": c["nonfinite_per_pass"]} for a, c in {**cases, **gcases}.items()]
    out += [{"arm": a, "status": "unavailable", "detail": why} for a, why in skipped + gskipped]
    return sorted(out, key=lambda r: ARMS.index(r["arm"]))


def crossover(rows: list[dict], margin: float = 0.02) -> list[dict]:
    """Per (design, arm): the smallest M from which the arm beats its baseline by more than `margin` at every larger M."""
    out = []
    for design, arm in sorted({(r["design"], r["arm"]) for r in rows if r["arm"] not in ("bf16", "grouped_bf16")}):
        rs = sorted((r for r in rows if r["design"] == design and r["arm"] == arm and r["status"] == "ok"),
                    key=lambda r: r["M"])
        if not rs:
            reason = next((r.get("reason", "") for r in rows if r["design"] == design and r["arm"] == arm), "")
            out.append({"design": design, "arm": arm, "crossover_M": None, "note": f"not run: {reason}"})
            continue
        cross = next((rs[i]["M"] for i in range(len(rs))
                      if all((r.get("speedup") or 0) > 1.0 + margin for r in rs[i:])), None)
        best = max(rs, key=lambda r: r.get("speedup") or 0)
        note = f"best {best.get('speedup') or 0:.2f}x at M={best['M']}"
        if cross is not None:
            note = f"wins from M={cross}; {note}"
        invalid = sorted(r["M"] for r in rows
                         if r["design"] == design and r["arm"] == arm and r["status"] == "invalid_nonfinite")
        if invalid:
            note += f"; non-finite at M={','.join(map(str, invalid))} (excluded)"
        out.append({"design": design, "arm": arm, "crossover_M": cross, "note": note})
    return out


def load_rows(dirs) -> tuple[list[dict], list[dict], list[dict]]:
    """Rows, simulated-rounding rows and environments from earlier --out directories, for --merge.

    Rows written before non-finite rows were marked invalid are re-marked here, so they never count as results.
    """
    rows, qrows, envs = [], [], []
    for d in map(Path, dirs):
        for line in (d / "rows.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") == "ok" and r.get("nonfinite", 0) > 0:
                r["status"] = "invalid_nonfinite"
            rows.append({**r, "source": d.name})
        if (d / "quant_error.csv").exists():
            with open(d / "quant_error.csv", newline="", encoding="utf-8") as f:
                qrows += [{**q, "rel_error_Y": float(q["rel_error_Y"])} for q in csv.DictReader(f)]
        if (d / "env.json").exists():
            envs.append({"source": d.name, **json.loads((d / "env.json").read_text(encoding="utf-8"))})
    return rows, qrows, envs


# ----------------------------------------------------------------------------------------------- outputs


def environment(device: torch.device) -> dict:
    env = {"python": platform.python_version(), "torch": torch.__version__, "device": str(device),
           "platform": platform.platform()}
    try:
        import torchao
        env["torchao"] = torchao.__version__
    except Exception:
        env["torchao"] = None
    if device.type == "cuda":
        env["gpu"] = torch.cuda.get_device_name(device)
        env["capability"] = ".".join(map(str, capability(device)))
        env["cuda"] = torch.version.cuda
        env["arch_list"] = torch.cuda.get_arch_list()
        try:
            env["nvidia_smi"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,power.limit,clocks.max.sm,driver_version", "--format=csv,noheader"],
                text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            env["nvidia_smi"] = None
    try:
        env["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True,
                                                    stderr=subprocess.DEVNULL).strip()
    except Exception:
        env["git_commit"] = None
    return env


def write_outputs(out: Path, rows: list[dict], qrows: list[dict], env: dict, margin: float = 0.02,
                  settings: dict | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "env.json").write_text(json.dumps({**env, "settings": settings or {}}, indent=2), encoding="utf-8")
    fields = sorted({k for r in rows for k in r}) or ["status"]
    with open(out / "rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(out / "rows.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    if qrows:
        with open(out / "quant_error.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(qrows[0]))
            w.writeheader()
            w.writerows(qrows)
    f8 = lambda v, fmt: (format(v, fmt) if isinstance(v, (int, float)) and v == v else "-")  # noqa: E731
    lines = ["# fp8 expert-matmul sweep", "", f"Environment: `{json.dumps(env)}`", "",
             f"Settings: `{json.dumps(settings or {})}`", "",
             "Measured on the device above. Speedup = baseline median ms / arm median ms (event time, L2 flushed); "
             "kernel speedup uses profiler GPU kernel time. single = one expert, grouped = experts/8 experts in one "
             "grouped GEMM.", "",
             f"## Crossover (smallest M from which the arm beats its baseline by > {margin:.0%} at every larger M)", "",
             "| design | arm | crossover M | note |", "|---|---|---:|---|"]
    for c in crossover(rows, margin):
        lines.append(f"| {c['design']} | {c['arm']} | {c['crossover_M'] or '-'} | {c['note']} |")
    lines += ["", "## Rows", "",
              "| design | family | M | arm | status | median ms (p10-p90) | speedup | kernel speedup | TFLOP/s | "
              "peak MiB | rel err Y | rel err dW | non-finite | uncovered |",
              "|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in sorted(rows, key=lambda r: (r["design"], r.get("family", ""), r["M"], r["arm"])):
        if r["status"] == "skipped":
            lines.append(f"| {r['design']} | {r.get('family', '')} | {r['M']} | {r['arm']} | skipped: {r.get('reason', '')} "
                         "| | | | | | | | | |")
            continue
        lines.append(
            f"| {r['design']} | {r['family']} | {r['M']} | {r['arm']} | {r['status']} | {r['median_ms']:.3f} "
            f"({r['p10_ms']:.3f}-{r['p90_ms']:.3f}) | {f8(r.get('speedup'), '.2f')} | {f8(r.get('kernel_speedup'), '.2f')} "
            f"| {r['tflops']:.1f} | {f8(r['peak_mib'], '.0f')} | {r['rel_err_Y']:.2e} | {f8(r['rel_err_dW_gate'], '.2e')} "
            f"| {r['nonfinite']} | {r['grad_uncovered'] or '-'} |")
    if qrows:
        lines += ["", "## Simulated fp8 rounding error of X @ W.T (synthetic outlier activations; accuracy only)", "",
                  "| design | seed | M | d | h | recipe | rel error Y |", "|---|---:|---:|---:|---:|---|---:|"]
        for q in qrows:
            lines.append(f"| {q.get('design', '')} | {q.get('seed', '')} | {q['M']} | {q['d']} | {q['h']} | "
                         f"{q['recipe']} | {q['rel_error_Y']:.3e} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------------------------- main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="bf16 vs fp8 expert matmul sweep (design task 8)")
    ap.add_argument("--out", required=True, help="output directory (created if missing)")
    ap.add_argument("--designs", default=",".join(DEFAULT_DESIGNS), help=f"comma list of {list(shp.DESIGNS)}")
    ap.add_argument("--m", default=",".join(map(str, DEFAULT_M)), help="comma list of tokens per expert")
    ap.add_argument("--arms", default=",".join(ARMS), help=f"comma list of {list(ARMS)}")
    ap.add_argument("--warmup", type=int, default=10, help="untimed steps per arm (includes compile)")
    ap.add_argument("--reps", type=int, default=20, help="timed repetitions per arm per round")
    ap.add_argument("--rounds", type=int, default=3, help="interleaved rounds (arms shuffled each round)")
    ap.add_argument("--win-margin", type=float, default=0.02, help="speedup must exceed 1 + this to count as a win")
    ap.add_argument("--no-compile", action="store_true", help="eager (unfused casts); default compiles on GPU")
    ap.add_argument("--no-flush", action="store_true", help="skip the L2 flush between repetitions")
    ap.add_argument("--no-kernel-time", action="store_true", help="skip the profiler kernel-time pass")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--smoke-cpu", action="store_true",
                    help="CPU only, tiny shapes, bf16 timing + simulated rounding")
    ap.add_argument("--accuracy-only", action="store_true",
                    help="CPU, no timing: simulated fp8 rounding error per recipe at each design's expert shape, 2 seeds")
    ap.add_argument("--merge", nargs="+", metavar="DIR",
                    help="no run: combine earlier --out directories (same device and settings) into one summary")
    ap.add_argument("--preflight", action="store_true",
                    help="no sweep: one tiny step per arm to show which arms run on this GPU and library versions")
    ap.add_argument("--per-linear-compile", action="store_true",
                    help="ablation: compile gate, up and down separately (x cast to fp8 once per linear)")
    ap.add_argument("--bf16-weights", action="store_true",
                    help="ablation: hold weights in bf16 instead of fp32 master weights cast inside the step")
    ap.add_argument("--retry-failed", action="store_true",
                    help="rebuild an arm at every M even after it failed for a non-memory reason")
    args = ap.parse_args(argv)

    if args.preflight:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        env = environment(device)
        print(json.dumps(env, indent=2))
        report = preflight(device, [a for a in args.arms.split(",") if a], not args.no_compile, args.seed)
        for r in report:
            print(f"{r['arm']:18s} {r['status']:12s} {r['detail']}")
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "preflight.json").write_text(json.dumps({"env": env, "arms": report}, indent=2),
                                                       encoding="utf-8")
        return 0

    designs = [s for s in args.designs.split(",") if s]
    arms = [a for a in args.arms.split(",") if a]

    if args.merge:
        rows, qrows, envs = load_rows(args.merge)
        keys = {(e.get("gpu"), e.get("torch"), e.get("torchao"), json.dumps(e.get("settings"), sort_keys=True))
                for e in envs}
        if len(keys) > 1:
            ap.error(f"--merge needs runs from one device and one settings block, got {len(keys)}: {sorted(keys)}")
        env = {k: v for k, v in envs[0].items() if k not in ("source", "settings")} if envs else {}
        env["merged_from"] = [e["source"] for e in envs]
        write_outputs(Path(args.out), rows, qrows, env, args.win_margin, envs[0].get("settings") if envs else {})
        print(f"merged {len(args.merge)} runs ({len(rows)} rows) into {args.out}/summary.md")
        return 0

    if args.accuracy_only:
        env = environment(torch.device("cpu"))
        qrows = [{**q, "design": n, "seed": s} for n in designs for s in (args.seed, args.seed + 1)
                 for q in quant_error_rows(1024, shp.DESIGNS[n][0], shp.DESIGNS[n][1], seed=s)]
        write_outputs(Path(args.out), [], qrows, env, args.win_margin, {"mode": "accuracy-only"})
        for q in qrows:
            print(f"{q['design']:10s} seed={q['seed']} {q['recipe']:26s} rel_error_Y={q['rel_error_Y']:.3e}")
        return 0

    if args.smoke_cpu:
        device = torch.device("cpu")
        shp.DESIGNS.setdefault("smoke", (128, 128, 16, 2, 2, "tiny CPU smoke shape"))
        designs, ms, warmup, reps, rounds = ["smoke"], [64, 256], 1, 3, 1
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ms = [int(s) for s in args.m.split(",") if s]
        warmup, reps, rounds = args.warmup, args.reps, args.rounds
    bad = [a for a in arms if a not in ARMS] + [d for d in designs if d not in shp.DESIGNS]
    if bad:
        ap.error(f"unknown arm or design: {bad}")
    for fam in (SINGLE_ARMS, GROUPED_ARMS):          # every family needs its baseline to report speedups
        if any(a in fam for a in arms) and fam[0] not in arms:
            arms.append(fam[0])

    env = environment(device)
    settings = {"warmup": warmup, "reps": reps, "rounds": rounds, "compile": not args.no_compile,
                "l2_flush": not args.no_flush, "win_margin": args.win_margin, "seed": args.seed, "ep": EP,
                "variant": variant_name(args.per_linear_compile, args.bf16_weights)}
    print(json.dumps(env))
    rows = sweep(designs, ms, arms, device, warmup, reps, rounds, not args.no_compile, not args.no_flush, args.seed,
                 kernel_time=not args.no_kernel_time, retry_failed=args.retry_failed,
                 per_linear=args.per_linear_compile, bf16_weights=args.bf16_weights)
    qrows = [{**q, "design": n, "seed": args.seed}
             for n in designs for q in quant_error_rows(64 if args.smoke_cpu else 512, shp.DESIGNS[n][0],
                                                        shp.DESIGNS[n][1], seed=args.seed)]
    write_outputs(Path(args.out), rows, qrows, env, args.win_margin, settings)
    print(f"wrote {args.out}/rows.csv, rows.jsonl, quant_error.csv, env.json, summary.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
