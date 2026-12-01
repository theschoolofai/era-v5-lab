"""CPU benchmark: eager LoRA merge (all layers in fp32, then cast) vs the streaming merge in lora_sync_guard.

Workload: Qwen2.5-0.5B LoRA shapes (24 blocks x q/k/v/o/gate/up/down = 168 layers, 357.8M merged values), base W in
fp32 on the bf16 grid (as when loaded from a bf16 checkpoint), lora_A at the LoRA init, lora_B iid with rms --b-rms,
scale 2 (alpha 32, r 16). The consumer is the list comprehension in `rollout.VLLMSampler.sync`
(`[(n, p.detach().to(torch.bfloat16).contiguous()) for n, p in named]`), so the numbers include what the sampler keeps.

Modes (each in a fresh subprocess so peak RSS is its own):
  eager        PR #199 `lora_merged_weights`: a list of every fp32 merged tensor, then the sync cast.
  stream       iter_merged_lora_weights(check_retention=False) fed to the same sync.
  stream_check iter_merged_lora_weights(check_retention=True): adds the exact retained-share pass.
Reported per mode: median wall time of --reps syncs after one warm-up; peak bytes of tensors alive at once during one
sync (counted by a dispatch mode, deterministic), what the sync keeps, and the transient beyond that; peak RSS added by
the first sync (noisy on macOS, shown for reference); and SHA-256 over the (name, bytes) of every tensor the sampler
would receive. The three hashes must be equal.

  python rl-loop/bench_lora_sync_guard.py               # full 0.5B shapes, about 2.5 GB peak for eager
  python rl-loop/bench_lora_sync_guard.py --blocks 2    # smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import resource
import statistics
import subprocess
import sys
import time
import warnings
import weakref
from pathlib import Path

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lora_sync_guard as lsg  # noqa: E402

HIDDEN, INTER, KV, R, ALPHA = 896, 4864, 128, 16, 32  # Qwen2.5-0.5B: hidden, MLP, kv heads x head_dim; LoRA r, alpha
SHAPES = {"q_proj": (HIDDEN, HIDDEN), "k_proj": (KV, HIDDEN), "v_proj": (KV, HIDDEN), "o_proj": (HIDDEN, HIDDEN),
          "gate_proj": (INTER, HIDDEN), "up_proj": (INTER, HIDDEN), "down_proj": (HIDDEN, INTER)}


class BenchLoRA(nn.Module):
    """Layout of sft/bench/train.py LoRALinear (base Linear, lora_A r x in, lora_B out x r, scale)."""

    def __init__(self, out_f, in_f, b_rms, gen):
        super().__init__()
        self.base = nn.Linear(in_f, out_f, bias=False)
        with torch.no_grad():  # in place, so building the model leaves little freed headroom under the RSS peak
            self.base.weight.normal_(0.0, 0.02, generator=gen)
            self.base.weight.copy_(self.base.weight.to(torch.bfloat16))
        self.lora_A = nn.Parameter((torch.rand(R, in_f, generator=gen) * 2 - 1) / math.sqrt(in_f))
        self.lora_B = nn.Parameter(torch.randn(out_f, R, generator=gen) * b_rms)
        self.scale = ALPHA / R

    def merged_weight(self):
        return self.base.weight + self.scale * (self.lora_B @ self.lora_A)


def build(blocks, b_rms, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [(f"model.layers.{i}.{k}", BenchLoRA(o, n, b_rms, g)) for i in range(blocks) for k, (o, n) in SHAPES.items()]


def sync_like_rollout(named):  # rollout.VLLMSampler.sync without the engine
    return [(n, p.detach().to(torch.bfloat16).contiguous()) for n, p in named]


def eager_named(mods):  # PR #199 lora_merged_weights
    return [(f"{name}.weight", m.merged_weight()) for name, m in mods]


class PeakTensorBytes(TorchDispatchMode):
    """Peak bytes of tensor storages allocated by aten ops while active, alive at the same time. A storage is counted
    when an op returns a tensor that does not alias an input, and released when the last tensor viewing it is
    collected. Deterministic, unlike RSS on macOS (memory compression hides pages). Slow: used for one sync only."""

    def __init__(self):
        super().__init__()
        self.live, self.refs, self.cur, self.peak = {}, {}, 0, 0

    def _drop(self, key):
        self.refs[key] -= 1
        if self.refs[key] == 0:
            self.cur -= self.live.pop(key)
            del self.refs[key]

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        inputs = {t.untyped_storage().data_ptr() for t in tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)}
        for t in tree_leaves(out):
            if not isinstance(t, torch.Tensor):
                continue
            key = t.untyped_storage().data_ptr()
            if key in inputs and key not in self.live:
                continue  # a view or in-place result of a tensor allocated before tracking started
            if key not in self.live:
                self.live[key], self.refs[key] = t.untyped_storage().nbytes(), 0
                self.cur += self.live[key]
                self.peak = max(self.peak, self.cur)
            self.refs[key] += 1
            weakref.finalize(t, self._drop, key)
        return out


def maxrss_bytes():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == "darwin" else r * 1024


def digest(weights):
    h = hashlib.sha256()
    for n, t in weights:
        h.update(n.encode())
        h.update(t.contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def run_mode(mode, blocks, b_rms, reps):
    torch.manual_seed(0)
    mods = build(blocks, b_rms)
    stats = {}

    def once():
        if mode == "eager":
            return sync_like_rollout(eager_named(mods))
        return sync_like_rollout(lsg.iter_merged_lora_weights(mods, torch.bfloat16, check_retention=mode == "stream_check",
                                                              on_stats=stats.update))

    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore", lsg.LoRASyncRetentionWarning)
        rss0 = maxrss_bytes()
        first = once()
        rss1 = maxrss_bytes()
        sha = digest(first)
        kept = sum(t.untyped_storage().nbytes() for _, t in first)
        del first
        with PeakTensorBytes() as tracker:
            first = once()
        assert digest(first) == sha
        sent = sum(t.numel() * t.element_size() for _, t in first)
        numel = sum(t.numel() for _, t in first)
        del first
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            w = once()
            times.append(time.perf_counter() - t0)
            del w
    return {"mode": mode, "layers": len(mods), "numel": numel, "sent_bytes": sent, "sha256": sha,
            "peak_tensor_mb": round(tracker.peak / 2**20, 1), "kept_by_sync_mb": round(kept / 2**20, 1),
            "transient_mb": round((tracker.peak - kept) / 2**20, 1), "peak_rss_added_mb": round((rss1 - rss0) / 2**20, 1), "median_s": round(statistics.median(times), 4),
            "times_s": [round(t, 4) for t in times], "retention": stats or None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blocks", type=int, default=24)
    ap.add_argument("--b-rms", type=float, default=1.15e-4)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--threads", type=int, default=0, help="torch.set_num_threads (0 = leave the default)")
    ap.add_argument("--modes", default="eager,stream,stream_check")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--_child", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    if a._child:
        print(json.dumps(run_mode(a._child, a.blocks, a.b_rms, a.reps)))
        return
    rows = []
    for mode in a.modes.split(","):
        cmd = [sys.executable, __file__, "--_child", mode, "--blocks", str(a.blocks), "--b-rms", str(a.b_rms),
               "--reps", str(a.reps), "--threads", str(a.threads)]
        out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1]
        rows.append(json.loads(out))
    meta = {"torch": torch.__version__, "python": platform.python_version(), "machine": platform.machine(),
            "platform": platform.platform(), "threads": a.threads or torch.get_num_threads(), "blocks": a.blocks,
            "b_rms": a.b_rms, "reps": a.reps}
    print(json.dumps(meta))
    print(f"{'mode':13s} {'layers':>6s} {'Mvalues':>8s} {'median_s':>9s} {'peak_tensor_MB':>15s} {'kept_MB':>8s} "
          f"{'transient_MB':>13s} {'rss_added_MB':>13s}  sha256[:16]")
    for r in rows:
        print(f"{r['mode']:13s} {r['layers']:6d} {r['numel'] / 1e6:8.1f} {r['median_s']:9.4f} {r['peak_tensor_mb']:15.1f} "
              f"{r['kept_by_sync_mb']:8.1f} {r['transient_mb']:13.1f} {r['peak_rss_added_mb']:13.1f}  {r['sha256'][:16]}")
    by = {r["mode"]: r for r in rows}
    if "eager" in by and "stream" in by:
        print(f"stream vs eager: {by['eager']['median_s'] / by['stream']['median_s']:.2f}x time, "
              f"peak tensor bytes {by['eager']['peak_tensor_mb']:.0f} -> {by['stream']['peak_tensor_mb']:.0f} MB "
              f"(transient beyond what the sync keeps {by['eager']['transient_mb']:.0f} -> {by['stream']['transient_mb']:.0f} MB)")
    if "stream" in by and "stream_check" in by:
        print(f"check_retention overhead: {by['stream_check']['median_s'] / by['stream']['median_s']:.2f}x of stream")
        print("retention:", json.dumps({k: by["stream_check"]["retention"][k] for k in
                                        ("changed_frac", "retained_proj", "retained_l2_ratio", "delta_rms", "ok")}))
    shas = {r["sha256"] for r in rows}
    print("sha256 identical across modes:", len(shas) == 1, sorted(shas)[0] if len(shas) == 1 else sorted(shas))
    if a.json:
        a.json.write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
    if len(shas) != 1:
        sys.exit(1)


if __name__ == "__main__":
    main()
