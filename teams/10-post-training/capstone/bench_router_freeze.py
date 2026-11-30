"""Timing for the frozen-router `full` arm and the G5 routing capture (capstone/sft_g5.py, rl-loop/routing.py).

    python capstone/bench_router_freeze.py --adapter-config A.yaml --rows 8 --seq 256 --reps 10 --device cpu

On the adapter's Team 5 model, same random tokens for every arm, interleaved repetitions, medians:
  step_router_trained  one full-FT step (forward, backward, clip, AdamW) with the routers trainable (the old `full`)
  step_router_frozen   the same step with the routers frozen (the new default `full`)
  forward_plain        one eval forward, no hooks (what --log-routing off costs: nothing is registered)
  forward_record       the same forward inside routing.record (the --log-routing probe, per forward)
  shift_metrics        routing.routing_shift on the recorded [L, N, E] (once per run)
Synthetic token ids only: no dataset text.
"""
from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "rl-loop")]
import hybrid_optim as ho  # noqa: E402
import sft_g5  # noqa: E402

import routing  # noqa: E402
import team5_adapter as ta  # noqa: E402


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--adapter-config", type=Path, required=True)
    p.add_argument("--rows", type=int, default=8)
    p.add_argument("--seq", type=int, default=256)
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--device", default="cpu")
    a = p.parse_args(argv)
    torch.manual_seed(0)
    base = ta.build(a.adapter_config, device=a.device).require_bundle().model
    vocab = base.spec["vocab_size"]
    ids = torch.randint(0, vocab, (a.rows, a.seq), generator=torch.Generator().manual_seed(1)).to(a.device)
    valid = torch.ones_like(ids, dtype=torch.bool)

    arms = {}
    for name, train_router in (("step_router_trained", True), ("step_router_frozen", False)):
        lm = copy.deepcopy(base)
        info = sft_g5.apply_method(lm, "full", argparse.Namespace(train_router=train_router))
        opt = ho.build_optimizer(lm.named_parameters(), kind="adamw", lr=1e-4, wd=0.0, betas=(0.9, 0.95), eps=1e-8)
        params = [q for q in lm.parameters() if q.requires_grad]
        arms[name] = (lm, opt, params, info["trainable"])

    def step(lm, opt, params):
        lm.train()
        logits = lm(ids, valid)
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, vocab).float(), ids[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    lm_eval = copy.deepcopy(base).eval()

    def fwd_plain():
        with torch.no_grad():
            lm_eval(ids, valid)

    store_holder = {}

    def fwd_record():
        with torch.no_grad(), routing.record(lm_eval) as store:
            lm_eval(ids, valid)
        store_holder["w"] = torch.stack(store)

    times = {k: [] for k in ("step_router_trained", "step_router_frozen", "forward_plain", "forward_record")}
    for name, (lm, opt, params, _) in arms.items():  # warmup
        step(lm, opt, params)
    fwd_plain()
    fwd_record()
    for _ in range(a.reps):  # interleaved, so drift hits every arm alike
        for name, (lm, opt, params, _) in arms.items():
            _sync(a.device)
            t = time.perf_counter()
            step(lm, opt, params)
            _sync(a.device)
            times[name].append(time.perf_counter() - t)
        for name, fn in (("forward_plain", fwd_plain), ("forward_record", fwd_record)):
            _sync(a.device)
            t = time.perf_counter()
            fn()
            _sync(a.device)
            times[name].append(time.perf_counter() - t)
    w = store_holder["w"]
    w2 = w.roll(1, dims=-1)  # a different routing of the same shape, so every metric does real work
    shift = []
    for _ in range(a.reps):
        t = time.perf_counter()
        routing.routing_shift(w, w2)
        shift.append(time.perf_counter() - t)
    out = {"device": a.device, "rows": a.rows, "seq": a.seq, "reps": a.reps, "torch": torch.__version__,
           "threads": torch.get_num_threads(), "moe_layers": len(routing.g5_moe_modules(base)),
           "routing_shape": list(w.shape),
           "trainable": {k: v[3] for k, v in arms.items()},
           "median_ms": {k: round(1e3 * statistics.median(v), 2) for k, v in times.items()},
           "min_ms": {k: round(1e3 * min(v), 2) for k, v in times.items()},
           "shift_metrics_median_ms": round(1e3 * statistics.median(shift), 3)}
    out["record_overhead_pct"] = round(100 * (out["median_ms"]["forward_record"] / out["median_ms"]["forward_plain"] - 1), 1)
    out["frozen_vs_trained_step_pct"] = round(
        100 * (out["median_ms"]["step_router_frozen"] / out["median_ms"]["step_router_trained"] - 1), 1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
