#!/usr/bin/env python3
"""TSAI's dry run 2 checkpoint (checkpoint.pt, run dryrun2-1234) -> model.safetensors for the G12 flow, with G5's model hash checked.

    python export_dryrun2_checkpoint.py --checkpoint checkpoint.pt --out inputs/dryrun2-1234/model.safetensors \\
        --expect-sha 8d1600b278a3d8e15c3d7af408a86e7c47acd987a899bf5eeee6b2c72192eb47

checkpoint.pt is a torch file {model, optimizer, step, run_id, ...}. It also holds NumPy RNG state, so `weights_only=True` needs those NumPy
globals allowed; nothing else is allowed and a file that needs another global is refused (no unpickling of arbitrary code).
G5's model hash (teams/05-architecture/harness/train_week2.py `model_hash`) is recomputed from the checkpoint's model dict and again from the
written safetensors file; both must equal --expect-sha (summary.json `final_model_sha256`), or the exit code is 1. The file has no metadata,
so the same checkpoint always gives the same file bytes. Needs torch, numpy, safetensors.
"""
from __future__ import annotations

import argparse
import hashlib
import sys


def model_hash(state_dict) -> str:
    """Same bytes as G5's model_hash: sha256 over the sorted items of name, dtype, shape and the raw values."""
    h = hashlib.sha256()
    for name, value in sorted(state_dict.items()):
        h.update(name.encode())
        h.update(str(value.dtype).encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_checkpoint(path: str) -> dict:
    import numpy as np
    import numpy._core.multiarray as multiarray
    import torch

    allowed = [multiarray._reconstruct, multiarray.scalar, np.ndarray, np.dtype,
               type(np.dtype("float64")), type(np.dtype("uint32")), type(np.dtype("int64"))]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def export(checkpoint: str, out: str, expect_sha: str | None) -> dict:
    from safetensors.torch import load_file, save_file

    ck = load_checkpoint(checkpoint)
    sd = ck["model"]
    from_pt = model_hash(sd)
    # No metadata: safetensors writes its metadata keys in varying order, so the same weights would give different file bytes each time.
    save_file({k: v.contiguous() for k, v in sd.items()}, out)
    from_st = model_hash(load_file(out))
    return {"run_id": ck.get("run_id"), "step": ck.get("step"), "tensors": len(sd), "parameters": sum(v.numel() for v in sd.values()),
            "model_hash_checkpoint": from_pt, "model_hash_safetensors": from_st, "expected": expect_sha,
            "match": from_pt == from_st and (expect_sha is None or from_pt == expect_sha)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-sha", help="summary.json final_model_sha256 (64 hex)")
    a = ap.parse_args(argv)
    r = export(a.checkpoint, a.out, a.expect_sha)
    for k, v in r.items():
        print(f"{k}: {v}")
    print("MATCH" if r["match"] else "MISMATCH")
    return 0 if r["match"] else 1


if __name__ == "__main__":
    sys.exit(main())
