"""Team 5 Task 7. Run --help. All changes are benchmark-local."""
import argparse
from contextlib import ExitStack, nullcontext
from functools import partial
import gc
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import random
import shutil
import statistics as stats
import subprocess
import sys
import tempfile
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from gradient_coverage import audit
import numpy as np
import torch

PIN = "faf2730060c498969a83179a692da50856354dfa"
HERE = Path(__file__).resolve().parent
ARMS = ("baseline", "qkv")
RTOL, ATOL = 1e-4, 1e-5


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup(repo, tmp):
    commit = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    if commit != PIN:
        raise ValueError(f"Expected {PIN}, found {commit}")
    subprocess.run(["git", "-C", repo, "diff", "--quiet", "HEAD", "--", "teams"], check=True)
    team = repo / "teams/05-architecture"
    sys.path.insert(0, str(team / "harness"))
    from week2.config import load_runtime
    rel = Path("teams/05-architecture/harness/week2/model.py")
    dst = tmp / rel
    dst.parent.mkdir(parents=True)
    shutil.copy(repo / rel, dst)
    subprocess.run(["git", "apply", str(HERE / "qkv.patch")], cwd=tmp, check=True)
    spec = importlib.util.spec_from_file_location("week2.task7_model", dst)
    patched = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(patched)
    cfg = load_runtime(team / "configs/arms/dryrun2.yaml")
    path = repo / "teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz"
    with np.load(path, allow_pickle=False) as table:
        data = (table["bytes"], table["lengths"])
    return cfg, data, patched.LanguageModel, sha(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build(arm, seed, cfg, data, candidate, device):
    from week2.model import LanguageModel
    from week2.optim import Muon, Optimizers, MUON
    seed_all(seed)
    model_type = candidate if arm == "qkv" else LanguageModel
    m = model_type(dict(cfg["model"], attn_impl="sdpa" if arm == "sdpa" else "eager"), *data).to(device)
    for block in m.blocks:
        block.moe.task7_fuse_gate_up = arm == "gate_up"
    groups = {1: [], 2: []}
    for name, p in m.named_parameters():
        if p.ndim not in groups or not p.requires_grad:
            raise ValueError(f"Review unexpected group or frozen parameter: {name}, {p.shape}")
        groups[p.ndim].append(p)
    o = cfg["optim"]
    opt = Optimizers([
        ("muon", Muon(groups[2], lr=o["muon_lr"], weight_decay=0.0, **MUON)),
        ("adamw", torch.optim.AdamW(groups[1], lr=o["lr"], betas=o["betas"],
                                    eps=o["eps"], weight_decay=o["weight_decay"])),
    ])
    return m, opt


def batches(seed, batch, length, vocab, count, cuda):
    generator = torch.Generator().manual_seed(seed + 10000)
    result = []
    for _ in range(count):
        doc = torch.randint(0, vocab, (batch, length + 1), generator=generator)
        x, y = doc[:, :-1].contiguous().clone(), doc[:, 1:].contiguous().clone()
        for i in range(batch):
            end = int(torch.randint(max(1, length // 2), length + 1, (), generator=generator))
            x[i, end:] = 0
            y[i, end:] = -100
        n = int(y.ne(-100).sum())
        result.append((x.pin_memory() if cuda else x, y.pin_memory() if cuda else y, n))
    return result


def step(m, opt, inp, cfg, index, device, trace=False):
    from train_week2 import scored_ntp_loss
    from week2.optim import lr_scale, set_lr_scale
    label = torch.profiler.record_function if trace else lambda name: nullcontext()
    x, y, n = inp
    with label("task7.transfer"):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
    opt.zero_grad()
    m.clear_router_bias_load()
    with label("task7.forward_loss"):
        loss = scored_ntp_loss(m, x, y) / n
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("Nonfinite loss")
    with label("task7.backward"):
        loss.backward()
    m.update_router_bias()
    with label("task7.clip"):
        grad_norm = torch.nn.utils.clip_grad_norm_(m.parameters(), cfg["run"]["grad_clip"],
                                                   error_if_nonfinite=True)
    with label("task7.optimizer"):
        set_lr_scale(opt, lr_scale(index, cfg["run"]["steps"], cfg["optim"]))
        opt.step()
    return loss.detach(), grad_norm.detach()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def cpu_copy(t):
    return t.detach().to("cpu", copy=True)


def snapshot(m, opt, loss, norm):
    result = {"loss": cpu_copy(loss), "gradient_norm_before_clip": cpu_copy(norm)}
    for name, p in m.named_parameters():
        result["weight/" + name] = cpu_copy(p)
        if p.grad is not None:
            result["clipped_grad/" + name] = cpu_copy(p.grad)
        for optname, sub in opt.named:
            for k, v in sub.state.get(p, {}).items():
                if torch.is_tensor(v):
                    result[f"{optname}/{name}/{k}"] = cpu_copy(v)
    for name, buf in m.named_buffers():
        if name.endswith("router_bias"):
            result["router/" + name] = cpu_copy(buf)
    return result


def compare(ref, cur):
    if ref.keys() != cur.keys():
        raise AssertionError("State keys or gradient presence differ")
    worst, failed = {}, []
    for k, expected in ref.items():
        val = cur[k]
        category = k.split("/")[0]
        diff = float((val - expected).abs().max())
        if diff > worst.get(category, {}).get("abs", -1):
            worst[category] = {"abs": diff if np.isfinite(diff) else None, "name": k}
        if not torch.allclose(expected, val, rtol=RTOL, atol=ATOL):
            failed.append(k)
    return {"pass": not failed, "failed": failed, "max_abs_by_group": worst,
            "rtol": RTOL, "atol": ATOL}


def correctness(build_arm, inputs, cfg, seed, device, arms):
    ref, checks = None, {}
    for arm in arms:
        m, opt = build_arm(arm, seed)
        seed_all(seed + 20)
        loss, norm = step(m, opt, inputs[0], cfg, 1, device)
        cur = snapshot(m, opt, loss, norm)
        if ref is None:
            ref = cur
        checks[arm] = compare(ref, cur)
        if arm == "baseline":
            # Serialize buffers, weights and RNG after step 1; compare the next update.
            with tempfile.TemporaryFile() as f:
                torch.save({"model": m.state_dict(), "optimizer": opt.state_dict(),
                            "cpu_rng": torch.get_rng_state(),
                            "gpu_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None}, f)
                expected = snapshot(m, opt, *step(m, opt, inputs[1], cfg, 2, device))
                del m, opt
                f.seek(0)
                saved = torch.load(f, weights_only=True, map_location="cpu")
                m, opt = build_arm(arm, seed)
                m.load_state_dict(saved["model"], strict=True)
                opt.load_state_dict(saved["optimizer"])
                torch.set_rng_state(saved["cpu_rng"])
                if device.type == "cuda":
                    torch.cuda.set_rng_state(saved["gpu_rng"])
                del saved
                restored = snapshot(m, opt, *step(m, opt, inputs[1], cfg, 2, device))
                checks["baseline_resume"] = compare(expected, restored)
                del expected, restored
        del m, opt, cur
        gc.collect()
    return checks


def timed(arm, seed, build_arm, inputs, cfg, device, warmup, steps):
    m, opt = build_arm(arm, seed)
    seed_all(seed + 20)
    records = []
    for i, inp in enumerate(inputs[:warmup + steps]):
        sync(device)
        if i == warmup and device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        loss, norm = step(m, opt, inp, cfg, i + 1, device)
        sync(device)
        elapsed = time.perf_counter() - start
        if i >= warmup:
            records.append(dict(seconds=elapsed, positions=inp[0].numel(), scored=inp[2],
                                loss=float(loss), grad_norm=float(norm)))
    peak = torch.cuda.max_memory_allocated() if device.type == "cuda" else None
    total = sum(r["seconds"] for r in records)
    return dict(seed=seed, arm=arm, median_ms=1000 * stats.median(r["seconds"] for r in records),
                positions_s=sum(r["positions"] for r in records) / total,
                scored_tokens_s=sum(r["scored"] for r in records) / total,
                peak_allocated_bytes=peak, steps=records)


def trace_step(arm, seed, build_arm, inputs, cfg, device, out):
    from trace_summary import summarize
    from unittest.mock import patch
    import train_week2
    m, opt = build_arm(arm, seed)
    seed_all(seed + 20)
    step(m, opt, inputs[0], cfg, 1, device)
    sync(device)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    # Attach ranges only to the traced pass. They do not affect benchmark timing.
    with ExitStack() as stack:
        # Decorate only this profiled pass; keep upstream arithmetic and scored-token selection.
        ranges = [(m.head, "forward", "task7.kas_head_forward"),
                                 (train_week2, "token_nll", "task7.token_nll_forward")]
        if arm == "qkv":
            ranges.extend((block.attn, "project_qkv", "task7.qkv_projection") for block in m.blocks)
        for obj, attr, label in ranges:
            original = getattr(obj, attr)
            def marked(*args, original=original, label=label, **kwargs):
                with torch.profiler.record_function(label):
                    return original(*args, **kwargs)
            stack.enter_context(patch.object(obj, attr, marked))
        for block in m.blocks:
            contexts = []
            def before(module, args, contexts=contexts):
                region = torch.profiler.record_function("task7.attention")
                region.__enter__()
                contexts.append(region)
            def after(module, args, output, contexts=contexts):
                contexts.pop().__exit__(None, None, None)
            stack.callback(block.attn.register_forward_pre_hook(before).remove)
            stack.callback(block.attn.register_forward_hook(after).remove)
        with torch.profiler.profile(activities=activities) as prof:
            with torch.profiler.record_function("task7.step"):
                step(m, opt, inputs[1], cfg, 2, device, trace=True)
                sync(device)
    path = out / (arm + ".trace.json")
    prof.export_chrome_trace(str(path))
    trace = json.loads(path.read_text())
    summary = summarize(trace, device.type)
    calls = sum(event.get("ph") == "X" and event.get("cat") == "user_annotation" and event.get("name") == "task7.qkv_projection"
                for event in trace["traceEvents"])
    expected = len(m.blocks) if arm == "qkv" else 0
    if calls != expected:
        raise RuntimeError(f"Expected {expected} QKV projection calls, traced {calls}")
    summary["combined_qkv_forward_calls"] = calls
    summary["traced_scored_tokens"] = inputs[1][2]
    summary["traced_input_positions"] = inputs[1][0].numel()
    with path.open("rb") as src, gzip.open(str(path) + ".gz", "wb") as dst:
        shutil.copyfileobj(src, dst)
    path.unlink()
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--size", choices=["smoke", "pilot"], default="pilot")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--seeds", nargs="+", type=int, default=[1234, 1235])
    p.add_argument("--length", type=int, default=None)
    p.add_argument("--only-baseline", action="store_true")
    p.add_argument("--audit-only", action="store_true", help="Only run Rule 6 gradient coverage")
    args = p.parse_args()
    if min(args.steps, args.warmup) < 1 or len(set(args.seeds)) != len(args.seeds):
        p.error("Use positive step counts and distinct seeds")
    if args.length is not None and args.length < 2:
        p.error("length must be at least two")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable; turn on a notebook accelerator or explicitly use --device cpu")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Some embedding_bag CUDA backward paths use atomics. Record tolerances and direct comparisons.
    arms = ARMS[:1] if args.only_baseline else ARMS
    small = args.size == "smoke"
    length = args.length or (8 if small else 128)
    with tempfile.TemporaryDirectory() as tmp:
        cfg, data, candidate, table_sha = setup(args.repo.resolve(), Path(tmp))
        m = cfg["model"]
        m.update(n_embd=32 if small else 256, n_head=4 if small else 8, n_kv_head=2,
                 n_layer=1 if small else 4, block_size=length)
        m["moe"].update(num_experts=4 if small else 16, ffn_hidden=64 if small else 768)
        batch = 1
        build_arm = partial(build, cfg=cfg, data=data, candidate=candidate, device=device)
        probe, _ = build_arm("baseline", args.seeds[0])
        groups = {n: "Muon" if t.ndim == 2 else "AdamW" for n, t in probe.named_parameters()}
        manifest = dict(repo_commit=PIN, device=str(device), gpu=torch.cuda.get_device_name() if device.type=="cuda" else None,
                        cpu=platform.machine(), torch_version=str(torch.__version__), cuda=torch.version.cuda,
                        python=sys.version, numpy=np.__version__, seeds=args.seeds, precision="float32; TF32 disabled",
                        parameters=sum(t.numel() for t in probe.parameters()), model=m, optimizer=cfg["optim"],
                        param_assignment=groups, run=dict(microbatch=batch, sequence_length=length,
                        num_microbatches=1, warmup_steps=args.warmup, timed_steps=args.steps, grad_clip=cfg["run"]["grad_clip"],
                        schedule_total_steps=cfg["run"]["steps"], cpu_threads=1),
                        raw_table_file_sha256=table_sha, prior=probe.prior_identity,
                        workload="fixed synthetic shifted IDs; padded tails; public p1536 bytes and prior",
                        source_hashes={f: sha(HERE / f) for f in ("profile_qkv.py","trace_summary.py","qkv.patch","gradient_coverage.py")},
                        args=sys.argv, checks="one paired update per seed plus strict baseline resume")
        del probe, _
        save(out / "manifest.json", manifest)
        coverage = {}
        for seed in args.seeds:
            first = batches(seed, batch, length, len(data[0]), 1, device.type == "cuda")[0]
            coverage[seed] = audit(build_arm, first, seed, device, arms, seed_all)
            coverage[seed]["first_batch_sha256"] = hashlib.sha256(
                first[0].numpy().tobytes() + first[1].numpy().tobytes()).hexdigest()
            save(out / "gradient_coverage.json", coverage)
        if not all(result["passed"] for result in coverage.values()):
            raise SystemExit("Rule 6 failed. See gradient_coverage.json before reporting speed.")
        if args.audit_only:
            print("Gradient coverage passed for seeds", args.seeds, flush=True)
            return
        rows, gates, traces = [], {}, {}
        for i, seed in enumerate(args.seeds):
            inputs = batches(seed, batch, length, len(data[0]), max(args.warmup + args.steps, 2), device.type=="cuda")
            manifest.setdefault("input_sha256", {})[seed] = hashlib.sha256(b"".join(
                t.numpy().tobytes() for x, y, _ in inputs for t in (x, y))).hexdigest()
            save(out / "manifest.json", manifest)
            if i == 0:
                for arm in arms:
                    traces[arm] = trace_step(arm, seed, build_arm, inputs, cfg, device, out)
                    save(out / "profile.json", traces)
            gates[seed] = correctness(build_arm, inputs, cfg, seed, device, arms)
            save(out / "checks.json", gates)
            for arm in (arms if i % 2 == 0 else tuple(reversed(arms))):
                row = timed(arm, seed, build_arm, inputs, cfg, device, args.warmup, args.steps)
                rows.append(row)
                save(out / "timings.json", rows)
                print(seed, arm, round(row["median_ms"], 2), "ms", flush=True)
    lines = ["# Task 7 measured results", "", f"Device: {device}. Pin: {PIN}. Synthetic inputs; FP32.",
             "", "| Seed | Arm | Median step ms | Positions/s | Scored tokens/s | Peak allocated MiB | Step speedup | Paired update |",
             "|---:|---|---:|---:|---:|---:|---:|---|"]
    for row in rows:
        base = next(r for r in rows if r["seed"] == row["seed"] and r["arm"] == "baseline")
        mem = row["peak_allocated_bytes"]
        lines.append("| {} | {} | {:.2f} | {:.1f} | {:.1f} | {} | {:.3f}× | {} |".format(
            row["seed"], row["arm"], row["median_ms"], row["positions_s"], row["scored_tokens_s"],
            f"{mem/2**20:.1f}" if mem is not None else "N/A", base["median_ms"]/row["median_ms"],
            "pass" if gates[row["seed"]][row["arm"]]["pass"] else "FAIL"))
    passed = all(g["pass"] for group in gates.values() for g in group.values())
    captured = device.type != "cuda" or all(v.get("device_activity_captured") for v in traces.values())
    lines += ["", "Rule 6 gradient coverage passed for each measured arm and seed (gradient_coverage.json).", f"All numerical checks including benchmark-local resume passed: {passed}.",
              "Review profile.json for the optimizer share and trace breakdown. Inspect all failed checks before interpretation.",
              "Checkpoint I/O, evaluation, distributed communication and data preparation are outside the timed window."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    if not passed or not captured:
        raise SystemExit("Evidence saved. At least one correctness or profiler coverage check failed.")


if __name__ == "__main__":
    main()
