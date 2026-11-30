"""Cost of route replay on Team 5's b_small geometry (4 layers, width 128, 16 routed experts top-2 + 1 shared,
vocab 131072), random weights, one repeatable command.

    PYTHONDONTWRITEBYTECODE=1 python teams/10-post-training/rl-loop/bench_team5_route_replay.py [--device cpu|mps|cuda]
        [--before path/to/older/team5_route_replay.py] [--batch 8] [--seq 128] [--repeats 8] [--threads 4]

Arms, same model, same input, same routes (taken from a copy whose router has 10% noise, so some routes flip):
    natural      Team 5's forward, no wrapper (what the trainer runs today)
    after        this module: replay, count_flips on, device counters, routes placed at __enter__
    before       optional: an older module with the same RouteReplay(model, "replay", routes) API, for a matched
                 before/after (pass --before)
Reported per arm: forward ms (no_grad, eval) and forward+backward ms (train), median and min over --repeats after
warmup, synchronised, arms interleaved within each repeat; host reads during one forward (Tensor.item/tolist/numpy/__int__/__float__/__bool__/__index__,
counted by patching); records kept after 25 forwards; constructor ms; output identity (sha256 of the passthrough
output bytes against natural, and max abs and relative-norm difference of after vs before replay outputs).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import team5_route_replay as R  # noqa: E402

B_SMALL = {"activation": "swiglu", "position": "rope", "rope_theta": 10000.0, "rotary_fraction": 1.0, "norm_eps": 1e-05,
           "mtp_weight": 0.0, "moe": {"bias": False, "bias_gamma": 0.0, "num_experts": 16, "top_k": 2,
                                      "num_shared": 1, "dispatch": "loop", "ffn_hidden": 256},
           "embedding": "ke1", "attn_impl": "eager", "mtp": False, "reversible": False, "ce_impl": "torch",
           "vocab_size": 131072, "block_size": 256, "n_layer": 4, "n_head": 4, "n_kv_head": 2, "n_embd": 128,
           "ke_max_pos": 32}
HOST_READS = ("item", "tolist", "numpy", "__int__", "__float__", "__bool__", "__index__")


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def timed_interleaved(fns: dict, dev, repeats, warmup=2) -> dict:
    """Every repeat runs every arm once, in a rotated order, so all arms see the same background load."""
    names = list(fns)
    for _ in range(warmup):
        for n in names:
            fns[n]()
    sync(dev)
    ts = {n: [] for n in names}
    for r in range(repeats):
        for n in names[r % len(names):] + names[:r % len(names)]:
            t0 = time.perf_counter()
            fns[n]()
            sync(dev)
            ts[n].append(1000 * (time.perf_counter() - t0))
    return {n: {"median_ms": round(statistics.median(v), 3), "min_ms": round(min(v), 3)} for n, v in ts.items()}


class HostReadCounter:
    def __enter__(self):
        self.n, self._orig = 0, {}
        for name in HOST_READS:
            orig = getattr(torch.Tensor, name)
            self._orig[name] = orig

            def wrapped(t, *a, _o=orig, **k):
                self.n += 1
                return _o(t, *a, **k)

            setattr(torch.Tensor, name, wrapped)
        return self

    def __exit__(self, *exc):
        for name, orig in self._orig.items():
            setattr(torch.Tensor, name, orig)
        return False


def load_module(path):
    spec = importlib.util.spec_from_file_location("route_replay_before", path)
    mod = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--before", default=None)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    t5 = R.load_team5_model_module()
    g = torch.Generator().manual_seed(0)
    rows = torch.randint(0, 255, (B_SMALL["vocab_size"], 16), generator=g).to(torch.uint8)
    lengths = torch.randint(1, 17, (B_SMALL["vocab_size"],), generator=g)
    torch.manual_seed(0)
    model = t5.LanguageModel(B_SMALL, rows, lengths).to(dev).eval()
    ids = torch.randint(0, B_SMALL["vocab_size"], (a.batch, a.seq), generator=g).to(dev)
    valid = torch.ones_like(ids, dtype=torch.bool)
    other = copy.deepcopy(model)
    with torch.no_grad():
        for _, moe in R.moe_modules(other):
            moe.router.weight.mul_(1 + 0.1 * torch.randn(moe.router.weight.shape, generator=g).to(dev))
        with R.RouteReplay(other, "record") as rec:
            other.hidden(ids, valid)
    routes = {i: r.cpu() for i, r in rec.last_routes().items()}
    del other
    mods = {"after": R}
    if a.before:
        mods["before"] = load_module(a.before)

    res = {"config": {"device": a.device, "batch": a.batch, "seq": a.seq, "repeats": a.repeats, "threads": a.threads,
                      "torch": torch.__version__, "machine": platform.machine(), "platform": platform.platform(),
                      "before": a.before}}
    with torch.no_grad():
        nat_out = model.hidden(ids, valid)
        with R.RouteReplay(model, "record"):
            pass_out = model.hidden(ids, valid)
    res["passthrough_sha256_equal_natural"] = (hashlib.sha256(nat_out.cpu().numpy().tobytes()).hexdigest()
                                               == hashlib.sha256(pass_out.cpu().numpy().tobytes()).hexdigest())

    def fwd_natural():
        model.eval()
        with torch.no_grad():
            model.hidden(ids, valid)

    def fb_natural():
        model.train()
        model.zero_grad(set_to_none=True)
        model.hidden(ids, valid).float().square().mean().backward()

    def scope_for(M):
        if M is R:
            return lambda: M.RouteReplay(model, "replay", routes, allow_reuse=True)
        return lambda: M.RouteReplay(model, "replay", routes)

    def fwd_step(scope):                         # what a trainer does per chunk: build, enter, forward, exit
        def run():
            model.eval()
            with torch.no_grad(), scope():
                model.hidden(ids, valid)
        return run

    def fb_step(scope):
        def run():
            model.train()
            model.zero_grad(set_to_none=True)
            with scope():
                model.hidden(ids, valid).float().square().mean().backward()
        return run

    fwd_fns, fb_fns = {"natural": fwd_natural}, {"natural": fb_natural}
    for name, M in mods.items():
        fwd_fns[name], fb_fns[name] = fwd_step(scope_for(M)), fb_step(scope_for(M))
    t_fwd = timed_interleaved(fwd_fns, dev, a.repeats)
    t_fb = timed_interleaved(fb_fns, dev, a.repeats)
    model.eval()
    res["natural"] = {"forward": t_fwd["natural"], "forward_backward": t_fb["natural"]}
    with HostReadCounter() as c:
        fwd_natural()
    res["natural"]["host_reads_per_forward"] = c.n

    outs = {}
    for name, M in mods.items():
        scope = scope_for(M)
        r = {"forward": t_fwd[name], "forward_backward": t_fb[name]}
        model.eval()
        with torch.no_grad(), scope() as sc:
            with HostReadCounter() as c:
                outs[name] = model.hidden(ids, valid)
            r["host_reads_per_forward"] = c.n
            for _ in range(24):
                model.hidden(ids, valid)
            r["records_after_25_forwards"] = len(sc.records)
            r["flip_overall"] = round(sc.flip_stats()["overall"], 4)
        t0 = time.perf_counter()
        for _ in range(50):
            scope()
        r["constructor_ms"] = round(1000 * (time.perf_counter() - t0) / 50, 3)
        res[name] = r
    if "before" in outs:
        a_, b_ = outs["after"].cpu().double(), outs["before"].cpu().double()
        res["after_vs_before_max_abs_diff"] = float((a_ - b_).abs().max())
        res["after_vs_before_rel_norm_diff"] = float((a_ - b_).norm() / b_.norm())
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
