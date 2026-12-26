"""How much of KASInput forward + backward is the lookup-table rebuild (KE2 note, 9 Dec 23:19). Measurement only: it changes nothing.

KASInput.forward (head_v5/embedding_head.py) builds the byte lookup table on every call, from Phi, G and the projection weight
(two einsums, [MAX_POS*256, width]), and then reads it with one embedding_bag. With the decided codec (onehot8192: G and Phi are
identities) that table is the projection weight with its axes reordered. For one tokens-per-call M this times, median of --iters
after --warm, each as forward + backward:
  full     KASInput.forward(ids), backward from a fixed random output gradient (the real path);
  rebuild  the two einsums alone, as forward() writes them, backward from a random table gradient;
  direct   the same table as a reshape + permute of the weight (reference only, identity codec): what a fast path could cost.
And two whole-forward variants for the identity codec, forward + backward like `full`, same output and gradients (tested):
  inplace     no table: the embedding_bag reads the projection weight's transpose (a view) with remapped indices
              (table row p*256 + b is weight column b*32 + p);
  stored_t    the same, but from a separate [D, width] contiguous parameter: what storing the projection transposed would cost
              (reference only: a layout change, not a drop-in).
`rebuild_share` = rebuild / full. Every size is an input with no default (TSAI rule, 6 Dec). Write --out JSON with the values used.

  python head_v5/time_input_rebuild.py --device cuda --V 1288064 --width 4096 --tokens 8192,16384,32768 \
      --param-dtype float32 --iters 20 --warm 5 --seed 0 --out input_rebuild.json          (one cloud GPU)
  python head_v5/time_input_rebuild.py --device cpu --V 500 --width 64 --tokens 64,128 \
      --param-dtype float32 --iters 2 --warm 1 --seed 0 --out /tmp/x.json                   (CPU: only checks that it runs)
--tables DIR (optional): a dictionary package's tables folder for the real byte rows; default random rows (lengths 1..32). The
rebuild does not read the rows; only the embedding_bag in `full` does.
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
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from head_v5 import embedding_head as eh  # noqa: E402


def rebuild_lookup(module: eh.KASInput) -> torch.Tensor:
    """The lookup table exactly as KASInput.forward builds it (same ops, same dtype rule)."""
    C, L = module.codec.C, eh.MAX_POS
    w = module.projection.weight.float() if module.projection.weight.dtype == torch.bfloat16 else module.projection.weight
    rotated = torch.einsum("pk,dck->pcd", module.codec.Phi.to(w.dtype), w.reshape(-1, C, L))
    return torch.einsum("bc,pcd->pbd", module.codec.G.to(w.dtype), rotated).reshape(L * 256, -1)


def direct_lookup(module: eh.KASInput) -> torch.Tensor:
    """The same table for an identity codec (G = I_256, Phi = I_32): row p*256 + b is weight[:, b*32 + p]."""
    C, L = module.codec.C, eh.MAX_POS
    w = module.projection.weight.float() if module.projection.weight.dtype == torch.bfloat16 else module.projection.weight
    return w.reshape(-1, C, L).permute(2, 1, 0).reshape(L * C, -1)


def _bag_inputs(module: eh.KASInput, ids: torch.Tensor):
    """indices into a [D, width] table (row b*32 + p for byte b at position p), offsets and 1/sqrt(len) weights, as forward()."""
    flat = ids.reshape(-1)
    rows, lengths = module.rows[flat], module.lengths[flat]
    pos = torch.arange(rows.shape[1], device=ids.device)
    valid = pos[None, :] < lengths[:, None]
    indices = (rows.long() * eh.MAX_POS + pos[None, :])[valid]
    offsets = F.pad(lengths.cumsum(0), (1, 0))
    return indices, offsets, lengths


def inplace_forward(module: eh.KASInput, ids: torch.Tensor, table_t: torch.Tensor | None = None) -> torch.Tensor:
    """forward() for the identity codec without building a table. table_t: a [D, width] table (default: the transpose
    view of the projection weight, float32 as forward() computes in)."""
    w = module.projection.weight
    if table_t is None:
        table_t = (w.float() if w.dtype == torch.bfloat16 else w).t()
    indices, offsets, lengths = _bag_inputs(module, ids)
    with torch.autocast(device_type=ids.device.type, enabled=False):
        scales = lengths.to(table_t.dtype).rsqrt().repeat_interleave(lengths)
        out = F.embedding_bag(indices, table_t, offsets, mode="sum", per_sample_weights=scales, include_last_offset=True)
    e = out.reshape(*ids.shape, module.projection.out_features).to(w.dtype)
    return module._residual(e)


def is_identity_codec(module: eh.KASInput) -> bool:
    g, phi = module.codec.G, module.codec.Phi
    return (g.shape == (256, 256) and torch.equal(g, torch.eye(256, device=g.device, dtype=g.dtype))
            and torch.equal(phi, torch.eye(eh.MAX_POS, device=phi.device, dtype=phi.dtype)))


def build(V: int, width: int, dtype: torch.dtype, device: str, seed: int, tables: str | None = None) -> eh.KASInput:
    if tables:
        import pickle
        tbs = pickle.load(open(os.path.join(tables, "units_bytes.pkl"), "rb"))
        inv = np.fromfile(os.path.join(tables, "inv.u32"), dtype="<u4")
        rows = np.zeros((len(inv), eh.MAX_POS), np.uint8)
        lens = np.zeros(len(inv), np.int64)
        for b in range(len(inv)):
            x = tbs[int(inv[b])]
            n = min(len(x), eh.MAX_POS)
            rows[b, :n] = np.frombuffer(x[:n], np.uint8)
            lens[b] = max(n, 1)
        rows, lens = torch.from_numpy(rows), torch.from_numpy(lens)
    else:
        g = torch.Generator().manual_seed(seed)
        lens = torch.randint(1, eh.MAX_POS + 1, (V,), generator=g)
        rows = torch.randint(0, 256, (V, eh.MAX_POS), generator=g, dtype=torch.uint8)
    torch.manual_seed(seed)
    m = eh.KASInput(rows, lens, width, eh.KASCodec.onehot8192()).to(device=device, dtype=dtype)
    object.__setattr__(m, "codec", m.codec.to(device))
    return m.train()


def time_arms(m: eh.KASInput, M: int, iters: int, warm: int, seed: int) -> dict:
    dev = m.projection.weight.device
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, m.rows.shape[0], (M,), generator=g).to(dev)
    width = m.projection.out_features
    gout = torch.randn(M, width, generator=g).to(dev, m.projection.weight.dtype)
    gtab = torch.randn(eh.MAX_POS * 256, width, generator=g).to(dev, torch.float32)

    def full():
        m.zero_grad(set_to_none=True)
        m(ids).backward(gout)

    def rebuild():
        m.zero_grad(set_to_none=True)
        rebuild_lookup(m).backward(gtab)

    def direct():
        m.zero_grad(set_to_none=True)
        direct_lookup(m).backward(gtab)

    def inplace():
        m.zero_grad(set_to_none=True)
        inplace_forward(m, ids).backward(gout)

    w = m.projection.weight
    stored = torch.nn.Parameter((w.float() if w.dtype == torch.bfloat16 else w).detach().t().contiguous())

    def stored_t():
        stored.grad = None
        inplace_forward(m, ids, stored).backward(gout)

    out = {"tokens": M}
    for name, fn in (("full", full), ("rebuild", rebuild), ("direct", direct), ("inplace", inplace), ("stored_t", stored_t)):
        for _ in range(warm):
            fn()
        sync()
        ts = []
        for _ in range(iters):
            t = time.perf_counter()
            fn()
            sync()
            ts.append((time.perf_counter() - t) * 1000)
        out[f"{name}_ms"] = round(statistics.median(ts), 3)
        out[f"{name}_ms_min_max"] = [round(min(ts), 3), round(max(ts), 3)]
    out["rebuild_share"] = round(out["rebuild_ms"] / out["full_ms"], 4) if out["full_ms"] else None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", required=True)
    ap.add_argument("--V", type=int, required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--tokens", required=True, help="comma-separated tokens per call")
    ap.add_argument("--param-dtype", required=True, choices=("float32", "bfloat16"))
    ap.add_argument("--iters", type=int, required=True)
    ap.add_argument("--warm", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tables", default=None, help="optional: real byte rows from a dictionary package's tables folder")
    a = ap.parse_args(argv)
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda but no CUDA")
    m = build(a.V, a.width, getattr(torch, a.param_dtype), a.device, a.seed, a.tables)
    assert is_identity_codec(m), "the bench compares against the identity-codec table; this codec is not the identity"
    with torch.no_grad():
        same = torch.equal(rebuild_lookup(m), direct_lookup(m))
    rows = []
    for M in [int(x) for x in a.tokens.split(",")]:
        try:
            rows.append(time_arms(m, M, a.iters, a.warm, a.seed))
        except torch.cuda.OutOfMemoryError:
            rows.append({"tokens": M, "oom": True})
            torch.cuda.empty_cache()
        print(json.dumps(rows[-1]), flush=True)
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "embedding_head.py")
    rec = {
        "values_used": {"V": m.rows.shape[0], "width": a.width, "tokens": a.tokens, "param_dtype": a.param_dtype,
                        "iters": a.iters, "warm": a.warm, "seed": a.seed, "rows": "tables" if a.tables else "random",
                        "codec": "onehot8192"},
        "rebuild_equals_direct": same,
        "env": {"device": a.device, "torch": torch.__version__, "python": platform.python_version(),
                "gpu": (f"one cloud GPU ({round(torch.cuda.get_device_properties(0).total_memory / 2**30)} GB)"
                        if a.device == "cuda" else None),
                "embedding_head_sha256": hashlib.sha256(open(src, "rb").read()).hexdigest()},
        "results": rows}
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: rec[k] for k in ("values_used", "rebuild_equals_direct", "env")}))


if __name__ == "__main__":
    main()
