"""modal run modal_guard.py (or, on any CUDA GPU: python guard_overhead.py --out guard_overhead.jsonl)

GPU cost of the two idle-expert guards in one Muon step, at dry run 2's expert count and at a design-A1-like count.

Arms: the Muon class of the A7x branch (on Deepjyoti Saha's g5-lab5-router) in four modes, see ARMS below.
The #919 guard is p.grad.count_nonzero() == 0 per matrix (one host sync each); the row masks run on the device.
Parameters: n_layers x (num_experts x [gate h x w, up h x w, down w x h] + router E x w); a fixed share of experts idle
(all-zero gradient), the rest random. Timed with CUDA events over whole optimizer steps, median of 20 after 5 warm-up.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "harness"))           # inside the Modal image
if len(Path(__file__).resolve().parents) > 4:                                   # in the repository
    sys.path.insert(1, str(Path(__file__).resolve().parents[4] / "harness"))
import hashlib  # noqa: E402

import week2.optim as week2_optim  # noqa: E402
from week2.optim import MUON, Muon  # noqa: E402

OPTIM_SHA256 = hashlib.sha256(Path(week2_optim.__file__).read_bytes()).hexdigest()



def build(n_layers, experts, w, h, idle_share, device, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    params, routers = [], []
    n_idle = int(round(idle_share * experts))
    for _ in range(n_layers):
        for e in range(experts):
            for shape in ((h, w), (h, w), (w, h)):
                p = torch.nn.Parameter(torch.randn(shape, generator=g).mul_(0.02).to(device))
                p.grad = torch.zeros(shape, device=device) if e < n_idle else torch.randn(shape, generator=g).to(device)
                params.append(p)
        r = torch.nn.Parameter(torch.randn(experts, w, generator=g).mul_(0.02).to(device))
        rg = torch.randn(experts, w, generator=g)
        rg[:n_idle] = 0.0                      # idle router rows: exactly zero, as with moe.gate_over_chosen
        r.grad = rg.to(device)
        params.append(r)
        routers.append(r)
    return params, routers


ARMS = {
    "base (main)": dict(),
    "A6 guard (#919)": dict(skip_zero_grad=True),
    "A7 guard + row mask on every matrix (bb78dd5e)": dict(skip_zero_grad=True, mask_idle_rows=True),
    "A7x guard + exact row mask on routers only": dict(skip_zero_grad=True, mask_idle_rows="exact", routers=True),
}


def time_arm(arm, cfg, device):
    params, routers = build(**cfg, device=device)
    kw = dict(ARMS[arm])
    if kw.pop("routers", False):
        kw["row_mask_params"] = routers
    opt = Muon(params, lr=0.006, **MUON, **kw)
    for _ in range(5):
        opt.step()
    torch.cuda.synchronize()
    ms = []
    for _ in range(20):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        opt.step()
        b.record()
        torch.cuda.synchronize()
        ms.append(a.elapsed_time(b))
    peak = torch.cuda.max_memory_allocated() / 2**30
    return statistics.median(ms), min(ms), max(ms), peak


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="guard_overhead.jsonl")
    a = ap.parse_args()
    dev = torch.device("cuda")
    cases = {
        "dryrun2-like (8 layers, 16 experts, 512/768)": dict(n_layers=8, experts=16, w=512, h=768, idle_share=0.125),
        "A1-like experts (1 of 32 layers, 128 experts, 3072/768)": dict(n_layers=1, experts=128, w=3072, h=768,
                                                                         idle_share=0.125),
        "sync count only (16 layers x 128 experts, small 64/64 matrices)": dict(n_layers=16, experts=128, w=64, h=64,
                                                                                 idle_share=0.125),
    }
    with open(a.out, "w") as f:
        for name, cfg in cases.items():
            for arm in ARMS:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                try:
                    med, lo, hi, peak = time_arm(arm, cfg, dev)
                    row = {"step_ms_median": round(med, 3), "min": round(lo, 3), "max": round(hi, 3),
                           "peak_gib": round(peak, 2)}
                except torch.OutOfMemoryError:
                    row = {"error": "out of memory", "gpu_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)}
                row = {"case": name, "arm": arm, **row, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "optim_py_sha256": OPTIM_SHA256,
                       "matrices": cfg["n_layers"] * (3 * cfg["experts"] + 1)}
                print(json.dumps(row), flush=True)
                f.write(json.dumps(row) + "\n")
                import gc
                gc.collect()
                torch.cuda.empty_cache()
