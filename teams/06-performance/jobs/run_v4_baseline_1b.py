"""Lab 5 design task 1(b): time the V4 body + KAS v2 head (models/v4_kas.py), one seed per process.

    PYTHONPATH=. python jobs/run_v4_baseline_1b.py --seed 1234 --out results/v4_1b/kas_s1234.json
    PYTHONPATH=. python jobs/run_v4_baseline_1b.py --seed 1234 --head dense --out results/v4_1b/dense_s1234.json
    ... key=value overrides any key of configs/v4_baseline_1b.yaml, e.g. data.batch=4 model.shape.hidden_size=2048

Reports the three #888 rates from perfkit.bench.throughput_rates (scored tokens/s is the headline), the tokens per step,
peak memory, and the loss parts. Also the lab rule 6 gradient coverage after the first step (trainable parameters whose
gradient is None or all zero). Step time is the median of the timed steps; every step is synchronised.

Training follows V4's DeepSpeed bf16 mode: the V4 body holds bf16 weights, the optimizer steps fp32 master copies
(AdamW, V4's betas/eps, clip 1.0), and the master values are copied back after every step. The KAS head is fp32.
Not yet: bpb on Team 5's heldout_v1 (needs the p1536 data path); the p1536 mixture loader (synthetic ids until then).
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.v4_kas import V4KAS, explain_no_grad  # noqa: E402
from perfkit.bench import throughput_rates  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "v4_baseline_1b.yaml"


def set_key(cfg: dict, dotted: str, raw: str):
    *path, last = dotted.split(".")
    node = cfg
    for k in path:
        node = node.setdefault(k, {})
    node[last] = yaml.safe_load(raw)


def git(*args):
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()
    except Exception:
        return "unknown"


def pkg_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


class MasterAdamW:
    """AdamW on fp32 master copies of the bf16 parameters (fp32 parameters are stepped in place), as DeepSpeed bf16."""

    def __init__(self, params, o: dict):
        self.pairs = []                       # (model param, master param)
        for p in params:
            if not p.requires_grad:
                continue
            master = p if p.dtype == torch.float32 else p.detach().float().clone().requires_grad_(True)
            self.pairs.append((p, master))
        self.clip = float(o["grad_clip"])
        self.opt = torch.optim.AdamW([m for _, m in self.pairs], lr=float(o["lr"]), betas=tuple(o["betas"]),
                                     eps=float(o["eps"]), weight_decay=float(o["weight_decay"]), fused=True)

    def zero_grad(self):
        for p, m in self.pairs:
            p.grad = None
            m.grad = None

    def step(self):
        for p, m in self.pairs:
            if m is not p:
                m.grad = None if p.grad is None else p.grad.float()
        torch.nn.utils.clip_grad_norm_([m for _, m in self.pairs], self.clip)
        self.opt.step()
        with torch.no_grad():
            for p, m in self.pairs:
                if m is not p:
                    p.copy_(m)


def grad_coverage(model) -> list:
    """Lab rule 6: trainable parameters whose gradient is None or all zero, after one forward and backward."""
    return [n for n, p in model.named_parameters()
            if p.requires_grad and (p.grad is None or not bool(p.grad.detach().ne(0).any()))]


def grad_report(uncovered: list) -> dict:
    """Rule 6 record: every parameter without a gradient, with its reason; passed when none is unexplained."""
    explained, unexplained = explain_no_grad(uncovered)
    reasons = {}
    for n, r in explained.items():
        reasons.setdefault(r, []).append(n)
    return {"uncovered_count": len(uncovered), "explained": [{"reason": r, "params": ps} for r, ps in reasons.items()],
            "unexplained": unexplained, "passed": not unexplained}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--head", choices=("kas_v2", "dense"), default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("overrides", nargs="*", help="key=value")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    for kv in a.overrides:
        k, v = kv.split("=", 1)
        set_key(cfg, k, v)
    if a.head:
        cfg["model"]["head"] = a.head
    assert torch.cuda.is_available(), "V4's DeltaNet (fla) and GSA kernels need CUDA"
    if cfg["data"]["source"] != "synthetic":
        raise NotImplementedError("only data.source=synthetic until the p1536 mixture loader lands (PR-A)")
    dev = torch.device("cuda")
    mc, dc, rc = cfg["model"], cfg["data"], cfg["run"]

    torch.manual_seed(a.seed)
    model = V4KAS(head=mc["head"], shape=mc["shape"], vocab_size=mc["vocab_size"], kas_prior=mc["kas_prior"],
                  ce_chunks=mc["ce_chunks"]).to(dev).body_to(torch.bfloat16).train()
    opt = MasterAdamW(model.parameters(), cfg["optim"])
    total, _ = model.param_counts()
    head_params = sum(p.numel() for p in model.head.parameters())

    B, T = int(dc["batch"]), int(dc["seq"])
    g = torch.Generator().manual_seed(a.seed + 1)
    ids = torch.randint(0, mc["vocab_size"], (B, T + 2), generator=g).to(dev)
    scored = B * T                                       # NTP targets; no padding, no mask (one window per row)
    from models.kas_v2 import load_kas_table
    _, lengths = load_kas_table(mc["vocab_size"])
    scored_bytes = float(torch.as_tensor(lengths)[ids[:, 1:-1].cpu()].sum())

    torch.cuda.reset_peak_memory_stats(dev)
    times, losses, parts_first, uncovered = [], [], None, None
    steps, warmup = int(rc["steps"]), int(rc["warmup"])
    for i in range(warmup + steps):
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        _, loss, parts = model(ids)
        loss.backward()
        if i == 0:
            uncovered = grad_coverage(model)
            parts_first = {k: float(v) for k, v in parts.items()}
        opt.step()
        opt.zero_grad()
        torch.cuda.synchronize(dev)
        dt = time.perf_counter() - t0
        losses.append(float(loss.detach()))
        if i >= warmup:
            times.append(dt)
    srt = sorted(times)
    step_ms = srt[len(srt) // 2] * 1e3
    rates = throughput_rates(step_ms, positions_per_step=B * T, scored_tokens_per_step=scored,
                             scored_bytes_per_step=scored_bytes)
    result = {
        "check": "v4_baseline_1b", "status": "bring-up (synthetic ids, reduced shape; not the official 1(b) number)",
        "head": mc["head"], "seed": a.seed, "batch": B, "seq": T,
        "tokens_per_step": {"positions": B * T, "scored_tokens": scored, "scored_bytes": scored_bytes},
        "step_ms_median": round(step_ms, 2), "step_ms_min": round(srt[0] * 1e3, 2), "timed_steps": steps,
        **{k: round(v, 1) for k, v in rates.items()},
        "peak_mem_GiB": round(torch.cuda.max_memory_allocated(dev) / 2**30, 3),
        "params_total": total, "params_head": head_params,
        "loss_first": losses[0], "loss_last": losses[-1], "loss_parts_first_step": parts_first,
        "grad_coverage": grad_report(uncovered),
        "config": cfg, "v4": model.provenance, "v4_shape": {k: getattr(model.v4_cfg, k) for k in mc["shape"]},
        "env": {"device": torch.cuda.get_device_name(dev), "torch": torch.__version__, "cuda": torch.version.cuda,
                "python": platform.python_version(), "triton": pkg_version("triton"),
                "flash-linear-attention": pkg_version("flash-linear-attention")},
        "git_sha": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no", "--", ".")),
        "command": " ".join([sys.executable] + sys.argv),
    }
    text = json.dumps(result, indent=2)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text + "\n")
    return 0 if result["grad_coverage"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
