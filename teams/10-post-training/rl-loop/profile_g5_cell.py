#!/usr/bin/env python3
"""Profile one R1 generation cell on the G5 model: where do the milliseconds per decoded token go? (G10-5)

    python teams/10-post-training/rl-loop/profile_g5_cell.py --adapter-config adapter.yaml --device cuda \\
        --prompt-tokens 300 --cap 256 --profile-steps 64 --out profile_g5_cell.json

R1's Stage B runs `TeamFiveBackend.generate` -> `Bundle.sample(ids, 1, cap, 0, None)`: one prompt, batch 1, greedy, at most 1024 new
tokens. #1305 measured 34.1 tok/s with the default path (the whole growing sequence is re-run for every new token) and saw no speed-up
from `kv_cache` (rl-loop/g5_decode.py), so the time looked like per-step overhead. This script runs one such cell through the same
`Bundle.sample`, with `kv_cache` off and on, and reports for each path:
  - the cell: generated tokens, wall seconds, tokens per second, milliseconds per token (after one warm-up call, device synchronised);
  - a torch profiler trace of a short run (--profile-steps new tokens): the device busy time against the wall time, the number of kernel
    launches and of host-device synchronisations per token, the share of time in each part of the model (embedding, attention, MoE,
    norms, head, sampling and the rest) and the ten ops with the most device time and the ten with the most host time.
The prompt is a fixed public sentence repeated to the asked length and passed through the bundle's own chat template, so the cell has the
sequence length of a real Stage B cell without needing the benchmark's sources. Greedy decoding of this checkpoint runs to the cap, as R1 did.
Hardware is reported by type only ("1 GPU, N GB" or "CPU"). Nothing of the prompt text is written.
"""
from __future__ import annotations

import argparse, contextlib, json, re, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SENTENCE = "The committee reviewed the proposal and asked for a clearer plan with measured results before the next meeting."
PARTS = (("embedding", r"embed"), ("attention", r"attn|attention"), ("moe", r"moe|expert|router|ffn"), ("norm", r"norm|\bn1\b|\bn2\b|\.n1|\.n2"),
         ("head", r"head|unembed|lm_head"))


def hardware_type(device: str) -> str:
    import torch
    if str(device).startswith("cuda") and torch.cuda.is_available():
        return f"1 GPU, {round(torch.cuda.get_device_properties(device).total_memory / 2**30)} GB"
    return "CPU"


def sync(device: str) -> None:
    import torch
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def part_of(name: str) -> str | None:
    for part, pattern in PARTS:
        if re.search(pattern, name):
            return part
    return None


@contextlib.contextmanager
def annotate(model):
    """Wrap the top-most module of each part (embedding, attention, MoE, norm, head) in a profiler range named g5/<part>."""
    from torch.profiler import record_function
    stacks, handles, hooked = {}, [], []
    for name, mod in model.named_modules():
        part = part_of(name) if name else None
        if part is None or any(name.startswith(h + ".") for h in hooked):
            continue
        hooked.append(name)

        def pre(m, args, part=part, key=id(mod)):
            ctx = record_function(f"g5/{part}"); ctx.__enter__(); stacks.setdefault(key, []).append(ctx)

        def post(m, args, out, key=id(mod)):
            stacks[key].pop().__exit__(None, None, None)

        handles += [mod.register_forward_pre_hook(pre), mod.register_forward_hook(post)]
    try:
        yield hooked
    finally:
        for h in handles:
            h.remove()


def cell_ids(bundle, tokens: int, effort: str = "1k") -> list[int]:
    """Chat-template prefix of a user turn made of the fixed sentence, as long as `tokens` (shortest repeat count that reaches it)."""
    n = 1
    while True:
        ids = bundle.encode_generation_prefix([{"role": "user", "content": " ".join([SENTENCE] * n)}], effort=effort)
        if len(ids) >= tokens or n > 4096:
            return list(ids)
        n += max(1, (tokens - len(ids)) // 20)


def time_cell(bundle, ids: list[int], cap: int, device: str) -> dict:
    import torch
    sync(device)
    t0 = time.perf_counter()
    seq, cmask, reason = bundle.sample(ids, 1, cap, 0.0, None)
    sync(device)
    s = time.perf_counter() - t0
    n = int(cmask.sum())
    return dict(generated_tokens=n, seconds=round(s, 3), tok_per_s=round(n / s, 2), ms_per_token=round(1000 * s / n, 2), stop=reason[0])


def trace(bundle, ids: list[int], steps: int, device: str, top: int = 10) -> dict:
    """torch profiler over a run of `steps` new tokens; per-token device busy time, launches, syncs and part shares."""
    import torch
    from torch.profiler import ProfilerActivity, profile
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if str(device).startswith("cuda") else [])
    sync(device)
    with annotate(bundle.model), profile(activities=acts) as prof:
        t0 = time.perf_counter()
        _, cmask, _ = bundle.sample(ids, 1, steps, 0.0, None)
        sync(device)
        wall = time.perf_counter() - t0
    n = max(int(cmask.sum()), 1)
    dev_time = lambda e: getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0))
    dev_total = lambda e: getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0))
    avg = prof.key_averages()
    ops = [e for e in avg if not e.key.startswith("g5/")]
    busy_us = sum(dev_time(e) for e in ops)
    launches = sum(e.count for e in ops if getattr(e, "device_type", None) is not None and "DeviceType.CUDA" in str(e.device_type))
    syncs = sum(e.count for e in ops if e.key in ("aten::item", "aten::_local_scalar_dense", "cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaMemcpyAsync"))
    parts = {e.key[3:]: dict(host_ms_per_token=round(e.cpu_time_total / 1000 / n, 3), device_ms_per_token=round(dev_total(e) / 1000 / n, 3), calls=e.count) for e in avg if e.key.startswith("g5/")}
    row = lambda e: dict(op=e.key, calls=e.count, device_ms_per_token=round(dev_time(e) / 1000 / n, 3), host_ms_per_token=round(e.self_cpu_time_total / 1000 / n, 3))
    out = dict(steps=n, wall_ms_per_token=round(1000 * wall / n, 2), device_busy_ms_per_token=round(busy_us / 1000 / n, 3),
               device_busy_share=round(busy_us / 1e6 / wall, 3) if wall else None, kernel_launches_per_token=round(launches / n, 1),
               host_device_syncs_per_token=round(syncs / n, 2), parts=parts,
               top_by_device=[row(e) for e in sorted(ops, key=dev_time, reverse=True)[:top]],
               top_by_host=[row(e) for e in sorted(ops, key=lambda e: e.self_cpu_time_total, reverse=True)[:top]])
    out["bound"] = ("host-bound (the device is idle most of the time: launch and Python overhead)" if out["device_busy_share"] is not None and str(device).startswith("cuda") and out["device_busy_share"] < 0.5
                    else "device-bound" if str(device).startswith("cuda") else "CPU run: all time is host time")
    return out


def run(bundle, device: str, prompt_tokens: int, cap: int, profile_steps: int, warmup: int = 1) -> dict:
    ids = cell_ids(bundle, prompt_tokens)
    if len(ids) + cap > bundle.spec["block_size"]:
        raise SystemExit(f"prompt {len(ids)} + cap {cap} exceeds block_size {bundle.spec['block_size']}")
    result = dict(hardware=hardware_type(device), prompt_tokens=len(ids), cap=cap, profile_steps=profile_steps, paths={})
    for name, kv in (("no_cache", False), ("kv_cache", True)):
        bundle.kv_cache = kv
        for _ in range(warmup):
            bundle.sample(ids, 1, min(8, cap), 0.0, None)
        result["paths"][name] = dict(cell=time_cell(bundle, ids, cap, device), trace=trace(bundle, ids, profile_steps, device))
    bundle.kv_cache = False
    return result


def to_markdown(r: dict) -> str:
    L = [f"# One R1 generation cell on the G5 model ({r['hardware']})", "",
         f"Batch 1, greedy, prompt {r['prompt_tokens']} tokens, cap {r['cap']}; trace over {r['profile_steps']} new tokens.", "",
         "| Path | tokens | seconds | tok/s | ms/token | device busy ms/token | busy share | kernel launches/token | syncs/token | bound |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, p in r["paths"].items():
        c, t = p["cell"], p["trace"]
        L.append(f"| {name} | {c['generated_tokens']} | {c['seconds']} | {c['tok_per_s']} | {c['ms_per_token']} | {t['device_busy_ms_per_token']} | {t['device_busy_share']} | {t['kernel_launches_per_token']} | {t['host_device_syncs_per_token']} | {t['bound']} |")
    for name, p in r["paths"].items():
        L += ["", f"## {name}: share of one decoded token", "", "| part | host ms/token | device ms/token | calls |", "|---|---|---|---|"]
        L += [f"| {k} | {v['host_ms_per_token']} | {v['device_ms_per_token']} | {v['calls']} |" for k, v in sorted(p["trace"]["parts"].items(), key=lambda kv: -kv[1]["host_ms_per_token"])]
        L += ["", f"{name}: ten ops with the most device time", "", "| op | calls | device ms/token | host ms/token |", "|---|---|---|---|"]
        L += [f"| `{o['op']}` | {o['calls']} | {o['device_ms_per_token']} | {o['host_ms_per_token']} |" for o in p["trace"]["top_by_device"]]
        L += ["", f"{name}: ten ops with the most host time", "", "| op | calls | device ms/token | host ms/token |", "|---|---|---|---|"]
        L += [f"| `{o['op']}` | {o['calls']} | {o['device_ms_per_token']} | {o['host_ms_per_token']} |" for o in p["trace"]["top_by_host"]]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--adapter-config", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--prompt-tokens", type=int, default=300)
    ap.add_argument("--cap", type=int, default=256)
    ap.add_argument("--profile-steps", type=int, default=64)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(HERE))
    import team5_adapter as ta
    result = ta.build(a.adapter_config, device=a.device)
    bundle = ta.require_learning_ready(result)
    r = run(bundle, a.device, a.prompt_tokens, a.cap, a.profile_steps)
    a.out.write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8")
    a.out.with_suffix(".md").write_text(to_markdown(r), encoding="utf-8")
    print(to_markdown(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
