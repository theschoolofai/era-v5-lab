"""Interleaved training-step comparisons using the Task 7 runners."""
import argparse
import gc
import gzip
import hashlib
import itertools
import json
import random
import statistics
import tempfile
import time
from pathlib import Path

import torch
import profile_step as base
import profile_qkv as qkv

ARMS = ("baseline", "gate_up", "qkv", "sdpa")
WARMUP = 16
BLOCK_STEPS = 2


def schedule(seed):
    orders = list(itertools.permutations(ARMS))
    random.Random(seed).shuffle(orders)
    return orders


def run_seed(seed, out, cfg, vocab, factories, device, smoke):
    orders = schedule(seed)
    warmup = 4 if smoke else WARMUP
    if smoke:
        orders = orders[:2]
    inputs = base.batches(seed, 1, cfg["model"]["block_size"], vocab,
                          warmup + len(orders) * BLOCK_STEPS, True)

    def build(arm, init_seed):
        return factories[arm](init_seed)

    folder = out / str(seed)
    folder.mkdir()
    digest = hashlib.sha256()
    for x, y, _ in inputs:
        for tensor in (x, y):
            digest.update(tensor.numpy().tobytes())
    base.save(folder / "schedule.json", dict(seed=seed, input_sha256=digest.hexdigest(),
              warmup=warmup, timed_orders=orders, steps_per_block=BLOCK_STEPS))
    coverage = base.audit(build, inputs[0], seed, device, ARMS, base.seed_all)
    base.save(folder / "gradient_coverage.json", coverage)
    checks = base.correctness(build, inputs, cfg, seed, device, ARMS)
    base.save(folder / "checks.json", checks)
    if not coverage["passed"] or not all(c["pass"] for c in checks.values()):
        raise RuntimeError("Correctness or gradient coverage failed; inspect the saved evidence.")

    if seed == 1234:
        profiles = {}
        for arm in ARMS:
            tracer = qkv if arm in ("baseline", "qkv") else base
            profiles[arm] = tracer.trace_step(arm, seed, build, inputs, cfg, device, folder)
        if not all(p["device_activity_captured"] for p in profiles.values()):
            raise RuntimeError("Missing GPU activity in trace")
        with gzip.open(folder / "sdpa.trace.json.gz", "rt") as f:
            events = json.load(f)["traceEvents"]
        base.save(folder / "sdpa_trace_events.json", [
            {k: e.get(k) for k in ("name", "cat", "ph", "ts", "dur")}
            for e in events if e.get("ph") == "X" and "scaled_dot_product" in e.get("name", "")
        ])
        base.save(folder / "profile.json", profiles)

    states = {arm: build(arm, seed) for arm in ARMS}
    rows = []

    def record(arm, index, block, position):
        # Replay the same per-step random stream and batch for every arm.
        base.seed_all(seed * 10000 + index)
        inp = inputs[index]
        base.sync(device)
        start = time.perf_counter()
        loss, norm = base.step(*states[arm], inp, cfg, index + 1, device)
        base.sync(device)
        ms = (time.perf_counter() - start) * 1000
        rows.append(dict(arm=arm, step=index + 1, block=block, position=position,
                         ms=ms, scored=inp[2], positions=inp[0].numel(),
                         loss=float(loss), grad_norm=float(norm)))

    for i in range(warmup):
        for position in range(len(ARMS)):
            record(ARMS[(position + i) % len(ARMS)], i, 0, position + 1)
    torch.cuda.reset_peak_memory_stats()
    for block, order in enumerate(orders, 1):
        for position, arm in enumerate(order, 1):
            for j in range(BLOCK_STEPS):
                record(arm, warmup + (block - 1) * BLOCK_STEPS + j, block, position)
        base.save(folder / "timings.json", rows)
    summary = {}
    paired = {}
    for arm in ARMS:
        data = [r for r in rows if r["arm"] == arm and r["block"]]
        times = [r["ms"] for r in data]
        summary[arm] = dict(median_ms=statistics.median(times), sd_ms=statistics.stdev(times),
                            scored_tokens_s=1000 * sum(r["scored"] for r in data) / sum(times))
        paired[arm] = [statistics.mean(r["ms"] for r in data if r["block"] == b) -
                       statistics.mean(r["ms"] for r in rows if r["block"] == b and r["arm"] == "baseline")
                       for b in range(1, len(orders) + 1)]
    base.save(folder / "summary.json", dict(arms=summary, candidate_minus_eager_block_ms=paired,
              peak_bytes_all_four_models_resident=torch.cuda.max_memory_allocated()))
    return summary, paired


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seeds = [1234] if args.smoke else [1234, 1235]
    with tempfile.TemporaryDirectory() as tmp:
        cfg, data, gate, table_sha = base.setup(args.repo.resolve(), Path(tmp)/"gate")
        _, _, combined, _ = qkv.setup(args.repo.resolve(), Path(tmp)/"qkv")
        model = cfg["model"]
        model.update(n_embd=32 if args.smoke else 256, n_head=4 if args.smoke else 8,
                     n_kv_head=2, n_layer=1 if args.smoke else 4, block_size=8 if args.smoke else 128)
        model["moe"].update(num_experts=4 if args.smoke else 16, ffn_hidden=64 if args.smoke else 768)
        from functools import partial
        factories = {a: partial(qkv.build if a == "qkv" else base.build, a, cfg=cfg, data=data,
                                candidate=combined if a == "qkv" else gate, device=device) for a in ARMS}
        names = ("profile_interleaved.py", "profile_step.py", "profile_qkv.py", "gradient_coverage.py",
                 "trace_summary.py", "gate_up.patch", "qkv.patch")
        base.save(args.out / "manifest.json", dict(repo_commit=base.PIN, gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), cuda=torch.version.cuda, precision="fp32", seeds=seeds,
                  model=model, optimizer=cfg["optim"], raw_table_sha256=table_sha, microbatch=1,
                  workload="seeded synthetic token IDs with padding", smoke=args.smoke,
                  source_sha256={n:base.sha(Path(__file__).resolve().parent/n) for n in names}))
        report = ["# Interleaved comparison", "",
                  "Block differences are candidate minus eager in ms. Negative values favor the candidate.", "",
                  "| Seed | Arm | Median step ms | Step SD ms | Scored tokens/s | Median block difference ms | Block difference range ms |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for seed in seeds:
            summary, paired = run_seed(seed, args.out, cfg, len(data[0]), factories, device, args.smoke)
            for arm, s in summary.items():
                d = paired[arm]
                report.append(f"| {seed} | {arm} | {s['median_ms']:.2f} | {s['sd_ms']:.2f} | "
                              f"{s['scored_tokens_s']:.1f} | {statistics.median(d):.2f} | {min(d):.2f} to {max(d):.2f} |")
            gc.collect()
            torch.cuda.empty_cache()
        (args.out/"REPORT.md").write_text("\n".join(report)+"\n")


if __name__ == "__main__":
    main()
