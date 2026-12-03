"""Time and memory of the KAS v2 head on a unit list: forward, cross-entropy and backward, at the run's shape.

The head's cost does not depend on trained weights, so random hidden states are enough. Run it once per unit list
(p1536, 262k, ...) on the same GPU as the training runs; with each run's median step time from ``metrics.jsonl`` this
gives the head's share of the step. One table row per list.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HARNESS = Path(__file__).resolve().parents[3] / "05-architecture" / "harness"
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))
from week2.kas_v2 import KASCodec, KASHead  # noqa: E402


def bench(table, width, tokens, device, repeats=10, warmup=3, chunk=None):
    with np.load(table, allow_pickle=False) as z:
        rows, lengths = torch.from_numpy(z["bytes"].copy()), torch.from_numpy(z["lengths"].astype(np.int64))
    codec = KASCodec()
    head = KASHead(rows, lengths, width, codec).to(device)
    codec.to(device)
    g = torch.Generator(device="cpu").manual_seed(0)
    hidden = torch.randn(tokens, width, generator=g).to(device).requires_grad_(True)
    targets = torch.randint(0, len(lengths), (tokens,), generator=g).to(device)
    cuda = device.type == "cuda"

    def step():
        parts = range(0, tokens, chunk or tokens)
        loss = sum(F.cross_entropy(head(hidden[s : s + (chunk or tokens)]).float(),
                                   targets[s : s + (chunk or tokens)], reduction="sum") for s in parts) / tokens
        loss.backward()
        head.zero_grad(set_to_none=True)
        hidden.grad = None

    for _ in range(warmup):
        step()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
    times = []
    for _ in range(repeats):
        if cuda:
            torch.cuda.synchronize()
        t = time.perf_counter()
        step()
        if cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    times.sort()
    return {
        "table": str(table),
        "vocab": len(lengths),
        "width": width,
        "tokens": tokens,
        "chunk": chunk,
        "device": str(device),
        "gpu": torch.cuda.get_device_name() if cuda else None,
        "head_parameters": sum(p.numel() for p in head.parameters()),
        "ms_median": 1000 * times[len(times) // 2],
        "ms_min": 1000 * times[0],
        "peak_extra_mb": (torch.cuda.max_memory_allocated() - base) / 2**20 if cuda else None,
        "logits_mb_fp32": tokens * len(lengths) * 4 / 2**20,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--table", type=Path, action="append", required=True, help="raw table .npz; repeat per list")
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--tokens", type=int, default=8192, help="positions per optimizer step (batch x context)")
    p.add_argument("--chunk", type=int, help="score the head this many positions at a time")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    rows = [bench(t, a.width, a.tokens, torch.device(a.device), a.repeats, chunk=a.chunk) for t in a.table]
    text = json.dumps(rows, indent=2)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n", encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
