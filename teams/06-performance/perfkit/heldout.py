"""G5 heldout_v1 bits per byte for G6 models: the official held-out for Lab 5 bpb (Raj, 28 Nov).

Scores the way G5 scores (teams/05-architecture/harness/week2/evaluation.py and scoring.py):

  * the file is G5's heldout_v1.jsonl, checked against the sha256 in teams/05-architecture/results/heldout_v1.sha256,
    and each document is bound to its slice by heldout_v1_sources.jsonl (same id, same order, same text sha256);
  * each document is cut into windows of at most T targets; the first input is BOS (first window) or the token before
    the window, so every text token is a target once and BOS is never one (G5 DocumentWindows);
  * bpb = summed next-token NLL (nats) / ln 2 / original UTF-8 bytes, summed within a slice before dividing; the token
    byte lengths must add up to the original bytes (byte conservation), else it stops;
  * groups: English = en, code = code, Indic = the plain mean of the 11 Indic slice bpbs; three-group = the mean of the
    three. math and sci are scored and reported, not grouped (as G5).

The model's own loss (mean over the scored targets of a batch, fp32 logits) times the target count gives the batch's
summed NLL, so this works with every ce_impl, including the memory-bounded ones; batches never mix slices.

  python -B perfkit/heldout.py --repo-root ../.. [--checkpoint ...] overrides   # a fresh model (smoke) or a checkpoint
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.gpt import IGNORE_INDEX  # noqa: E402

INDIC = ("hi", "bn", "ta", "te", "kn", "ml", "mr", "gu", "pa", "or", "as")
SLICES = ("en", "code", "math", "sci", *INDIC)
HELDOUT_DIR = Path("teams/05-architecture/heldout_v1")
HELDOUT_SHA = Path("teams/05-architecture/results/heldout_v1.sha256")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_heldout_v1(repo_root) -> dict:
    """Records [(id, text, slice)] of heldout_v1, after the checks G5 makes. repo_root: a class-repo checkout."""
    root = Path(repo_root)
    data = root / HELDOUT_DIR / "data" / "heldout_v1.jsonl"
    sources = root / HELDOUT_DIR / "data" / "heldout_v1_sources.jsonl"
    raw = data.read_bytes()
    want = (root / HELDOUT_SHA).read_text().split()[0]
    got = _sha256(raw)
    if got != want:
        raise ValueError(f"heldout_v1.jsonl sha256 {got} != {want} ({HELDOUT_SHA})")
    docs = [json.loads(line) for line in raw.decode("utf8").splitlines() if line.strip()]
    rows = [json.loads(line) for line in sources.read_text(encoding="utf8").splitlines() if line.strip()]
    if len(rows) != len(docs):
        raise ValueError("heldout_v1: source/document count mismatch")
    out, seen = [], set()
    for doc, row in zip(docs, rows):
        i = doc.get("id")
        if not isinstance(i, str) or not i or i in seen:
            raise ValueError("heldout_v1: unique nonempty string ids required")
        seen.add(i)
        if row.get("id") != i:
            raise ValueError(f"heldout_v1: source id/order mismatch at {i}")
        if row.get("text_sha256") != _sha256(doc["text"].encode("utf8")):
            raise ValueError(f"heldout_v1: source text hash mismatch at {i}")
        if row.get("slice") not in SLICES:
            raise ValueError(f"heldout_v1: unknown slice {row.get('slice')!r}")
        out.append((i, doc["text"], row["slice"]))
    report = root / HELDOUT_DIR / "heldout_report.json"
    meta = json.loads(report.read_text()) if report.exists() else {}
    return {"records": out, "sha256": got, "documents": len(out),
            "fingerprint_set_id": meta.get("fingerprint_set_id"), "report_status": meta.get("status")}


def heldout_windows(records, encode, byte_len, T: int, bos: int) -> list:
    """[(slice, inputs, targets)] windows of at most T targets per document (G5 rule); checks byte conservation."""
    out = []
    for i, text, sl in records:
        ids = np.asarray(encode(text), dtype=np.int64)
        if int(byte_len[ids].sum()) != len(text.encode("utf8")):
            raise ValueError(f"heldout_v1: token bytes do not add up to the text bytes in {i} (byte conservation)")
        for s in range(0, len(ids), T):
            tgt = ids[s:s + T]
            prev = bos if s == 0 else int(ids[s - 1])
            out.append((sl, np.concatenate([[prev], tgt[:-1]]).astype(np.int64), tgt))
    return out


def group_metrics(bpbs: dict) -> dict:
    """G5 scoring.group_metrics: English, code, the plain mean of the 11 Indic slices, and their mean."""
    missing = {"en", "code", *INDIC} - bpbs.keys()
    if missing:
        raise ValueError(f"heldout_v1: missing slices {sorted(missing)}")
    indic = math.fsum(bpbs[k] for k in INDIC) / len(INDIC)
    return {"english_bpb": bpbs["en"], "code_bpb": bpbs["code"], "indic_mean_bpb": indic,
            "three_group_bpb": math.fsum([bpbs["en"], bpbs["code"], indic]) / 3}


@torch.no_grad()
def score(model, windows, T: int, batch_size: int, device, autocast, pad: int = 0) -> dict:
    """Summed NLL per slice from the model's mean loss x target count; batches hold one slice each."""
    was = model.training
    model.eval()
    nats, tokens = {}, {}
    try:
        by = {}
        for sl, x, y in windows:
            by.setdefault(sl, []).append((x, y))
        for sl, rows in by.items():
            parts = []
            for k in range(0, len(rows), batch_size):
                chunk = rows[k:k + batch_size]
                x = np.full((len(chunk), T), pad, dtype=np.int64)
                y = np.full((len(chunk), T), IGNORE_INDEX, dtype=np.int64)
                for r, (xi, yi) in enumerate(chunk):
                    x[r, :len(yi)], y[r, :len(yi)] = xi, yi
                n = int((y != IGNORE_INDEX).sum())
                with autocast():
                    loss = model(torch.from_numpy(x).to(device), torch.from_numpy(y).to(device))[1]
                if getattr(model.cfg, "mtp", False):     # the returned loss is ntp + mtp: score next-token only
                    loss = model.loss_parts["ntp"]
                v = float(loss.float()) * n
                if not math.isfinite(v):
                    raise ValueError("heldout_v1: nonfinite NLL")
                parts.append(v)
                tokens[sl] = tokens.get(sl, 0) + n
            nats[sl] = math.fsum(parts)
    finally:
        model.train(was)
    return {"nats": nats, "tokens": tokens}


def bpb_report(nats: dict, tokens: dict, slice_bytes: dict) -> dict:
    """Per-slice and aggregate bpb (nats summed within a slice / ln 2 / its original UTF-8 bytes) and the groups."""
    slices = {sl: {"bpb": nats[sl] / math.log(2) / slice_bytes[sl], "nll_nats": nats[sl],
                   "utf8_bytes": slice_bytes[sl], "scored_tokens": tokens[sl]} for sl in sorted(nats)}
    total = math.fsum(nats.values())
    out = {"bpb": total / math.log(2) / sum(slice_bytes.values()), "nll_nats": total,
           "utf8_bytes": sum(slice_bytes.values()), "scored_tokens": sum(tokens.values()), "slices": slices}
    out.update(group_metrics({sl: v["bpb"] for sl, v in slices.items()}))
    return out


def evaluate(s, held: dict, encode, byte_len, bos: int) -> dict:
    """heldout_v1 bpb of a perfkit bench build s (s.core, s.loader.T, s.loader.B, s.device, s.autocast)."""
    T = s.loader.T
    windows = heldout_windows(held["records"], encode, byte_len, T, bos)
    slice_bytes = {}
    for _, text, sl in held["records"]:
        slice_bytes[sl] = slice_bytes.get(sl, 0) + len(text.encode("utf8"))
    r = score(s.core, windows, T, s.loader.B, s.device, s.autocast)
    out = bpb_report(r["nats"], r["tokens"], slice_bytes)
    out.update({"heldout": "heldout_v1", "heldout_sha256": held["sha256"], "documents": held["documents"],
                "windows": len(windows), "T": T, "fingerprint_set_id": held["fingerprint_set_id"]})
    return out


def main(argv=None):
    from models.config import load_config
    from perfkit import bench as B
    from dataio.tokenizer import BrahmicTokenizer

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    ap.add_argument("--repo-root", default=str(ROOT.parents[1]), help="class-repo checkout with teams/05-architecture")
    ap.add_argument("--checkpoint", default=None, help="state_dict to load into the model (default: fresh weights)")
    ap.add_argument("--out", default=None)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, list(a.overrides) + ["data.source=synthetic"])
    s = B.build(cfg, B.pick_device(cfg["run"]["device"]))
    if a.checkpoint:
        s.core.load_state_dict(torch.load(a.checkpoint, map_location=s.device))
    tok = BrahmicTokenizer(cfg["data"]["tokenizer_path"])
    byte_len = np.array([len(b) for b in tok.raw_token_bytes()], dtype=np.int64)
    bos = tok.spec["model"]["vocab"]["<|begin_of_text|>"]
    res = evaluate(s, load_heldout_v1(a.repo_root), tok.encode, byte_len, bos)
    text = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(text)
    print(f"bpb {res['bpb']:.5f} | three-group {res['three_group_bpb']:.5f} | en {res['english_bpb']:.5f} | "
          f"code {res['code_bpb']:.5f} | indic {res['indic_mean_bpb']:.5f} | {res['scored_tokens']} tokens")


if __name__ == "__main__":
    main()
