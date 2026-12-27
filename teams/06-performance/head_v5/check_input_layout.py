"""KASInput layout="d_width" against the default layout on one device (TSAI 10 Dec 16:24, item 1: same result, at 8,192 / 16,384 /
32,768 tokens per call). Two KASInput built from the same seed (bit-equal weights, transposed), the same ids and output gradient:
forward() and forward_bags() outputs and the input-weight gradients compared, with the max abs / rel difference and the stated
tolerance. It also times both layouts' forward + backward (median of --iters after --warm). That is a timing of this module only,
not a speed claim: TSAI's item 5 (the matched bench on the final config) decides that. Every size is an input with no default.

  python head_v5/check_input_layout.py --device cuda --V 1288064 --width 4096 --tokens 8192,16384,32768 --bag-size 16 \
      --param-dtype float32 --iters 20 --warm 5 --seed 0 --out input_layout.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

from head_v5 import embedding_head as eh  # noqa: E402

TOL = {"float32": dict(rtol=1e-5, atol=1e-6), "bfloat16": dict(rtol=2e-2, atol=2e-3)}


def build_pair(V, width, dtype, device, seed):
    g = torch.Generator().manual_seed(seed)
    lens = torch.randint(1, eh.MAX_POS + 1, (V,), generator=g)
    rows = torch.randint(0, 256, (V, eh.MAX_POS), generator=g, dtype=torch.uint8)
    out = []
    for layout in ("width_d", "d_width"):
        torch.manual_seed(seed)
        m = eh.KASInput(rows, lens, width, eh.KASCodec.onehot8192(), layout=layout).to(device=device, dtype=dtype)
        object.__setattr__(m, "codec", m.codec.to(device))
        out.append(m.train())
    return out


def diff(x, y):
    x, y = x.detach().double(), y.detach().double()
    a = (x - y).abs().max().item()
    return {"max_abs": a, "max_rel": a / max(y.abs().max().item(), 1e-30), "bit_equal": bool(torch.equal(x, y))}


def compare(a, b, fn_a, fn_b, gout, tol):
    for m in (a, b):
        m.zero_grad(set_to_none=True)
    ya, yb = fn_a(), fn_b()
    ya.backward(gout)
    yb.backward(gout)
    out, grad = diff(yb, ya), diff(b.table_dw.grad.t(), a.projection.weight.grad)
    ok = (torch.allclose(yb.float(), ya.float(), **tol)
          and torch.allclose(b.table_dw.grad.t().float(), a.projection.weight.grad.float(), **tol))
    return {"output": out, "grad": grad, "pass": bool(ok)}


def timed(fn, gout, m, iters, warm, sync):
    def step():
        m.zero_grad(set_to_none=True)
        fn().backward(gout)
    for _ in range(warm):
        step()
    sync()
    ts = []
    for _ in range(iters):
        t = time.perf_counter()
        step()
        sync()
        ts.append((time.perf_counter() - t) * 1000)
    return round(statistics.median(ts), 3)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, t in (("--device", str), ("--V", int), ("--width", int), ("--tokens", str), ("--bag-size", int),
                 ("--iters", int), ("--warm", int), ("--seed", int), ("--out", str)):
        ap.add_argument(k, type=t, required=True)
    ap.add_argument("--param-dtype", required=True, choices=("float32", "bfloat16"))
    a = ap.parse_args(argv)
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda but no CUDA")
    dev = torch.device(a.device)
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)
    dtype = getattr(torch, a.param_dtype)
    old, new = build_pair(a.V, a.width, dtype, a.device, a.seed)
    assert torch.equal(new.table_dw, old.projection.weight.t()) and new._bag_identity_codec()
    tol = TOL[a.param_dtype]
    rows = []
    for M in [int(x) for x in a.tokens.split(",")]:
        g = torch.Generator().manual_seed(a.seed + M)
        ids = torch.randint(0, a.V, (M,), generator=g).to(dev)
        gout = torch.randn(M, a.width, generator=g).to(dev, dtype)
        nb = M // a.bag_size
        bags = ids[: nb * a.bag_size].reshape(1, nb, a.bag_size)
        bag_len = torch.randint(0, a.bag_size + 1, (1, nb), generator=g).to(dev)
        gbag = torch.randn(1, nb, a.width, generator=g).to(dev, dtype)
        r = {"tokens": M,
             "forward": compare(old, new, lambda: old(ids), lambda: new(ids), gout, tol),
             "forward_bags": compare(old, new, lambda: old.forward_bags(bags, bag_len), lambda: new.forward_bags(bags, bag_len), gbag, tol),
             "fwd_bwd_ms": {"width_d": timed(lambda: old(ids), gout, old, a.iters, a.warm, sync),
                            "d_width": timed(lambda: new(ids), gout, new, a.iters, a.warm, sync)}}
        rows.append(r)
        print(json.dumps(r), flush=True)
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "embedding_head.py")
    rec = {"values_used": {"V": a.V, "width": a.width, "tokens": a.tokens, "bag_size": a.bag_size, "param_dtype": a.param_dtype,
                           "iters": a.iters, "warm": a.warm, "seed": a.seed, "codec": "onehot8192", "rows": "random"},
           "tolerance": tol, "all_pass": all(r["forward"]["pass"] and r["forward_bags"]["pass"] for r in rows),
           "env": {"device": a.device, "torch": torch.__version__, "python": platform.python_version(),
                   "gpu": (f"one cloud GPU ({round(torch.cuda.get_device_properties(0).total_memory / 2**30)} GB)"
                           if dev.type == "cuda" else None),
                   "embedding_head_sha256": hashlib.sha256(open(src, "rb").read()).hexdigest()},
           "results": rows}
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: rec[k] for k in ("values_used", "tolerance", "all_pass", "env")}))
    if not rec["all_pass"]:
        raise SystemExit("FAIL: d_width differs from width_d beyond the stated tolerance")


if __name__ == "__main__":
    main()
