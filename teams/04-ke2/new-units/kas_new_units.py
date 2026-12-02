"""KE2 design task 3 (Lab 5): new units from bytes on Team 5's model.

Loads a checkpoint of Team 5's LanguageModel (head_mode kas_v2), adds new units to the vocabulary
with no training step, and measures how many examples in context a new unit needs before it ranks
first. Each new unit gets its input row and its output score from its bytes alone (the KAS codec);
its learned per-unit values (unigram prior, rank-64 correction row) are 0.

Probe: "<prefix><unit><suffix>" shown N times, then "<prefix>"; for N in 0, 1, 2, 5, 10 it reports
top-1 / top-10 / top-100 shares and the median rank. Ranks are tie-aware (rank = number of units
scored >= the new unit), so a unit cannot rank first by a tie. Prompts of one N have the same
length, so they run in batches with no padding.

    python kas_new_units.py --config <resolved_config.json | arm.yaml> --checkpoint <ckpt.pt> \\
        --table <raw_table_P32.npz> --tokenizer <tokenizer.json> --units <units.json> --out out.json

units.json: {"sets": {"<name>": ["<hex bytes>", ...], ...}} (exact bytes; at most 32 each, the KAS
limit). The checkpoint is Team 5's native checkpoint ({"model": state_dict, ...}) or a bare
state_dict. Everything runs in eval mode, so vocabulary dropout is off.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TEAMS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEAMS / "05-architecture" / "harness"))
from week2.config import load_runtime  # noqa: E402  (Team 5's harness, unchanged)
from week2.model import LanguageModel  # noqa: E402

SHOTS = (0, 1, 2, 5, 10)
MAX_BYTES = 32


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_table(path):
    """Team 4's format-v2 raw byte table, with its content hash checked (as Team 5's Artifacts)."""
    with np.load(path, allow_pickle=False) as z:
        if int(z["format_version"]) != 2 or str(z["kind"]) != "raw":
            raise ValueError("expected a format-v2 RAW table")
        rows, lengths, pos_dim = z["bytes"].copy(), z["lengths"].copy(), int(z["pos_dim"])
        recorded, tok_sha = str(z["table_sha256"]), str(z["tokenizer_sha256"])
    h = hashlib.sha256(f"ke2-table-v2|raw|{pos_dim}|".encode())
    h.update(np.ascontiguousarray(rows).tobytes())
    h.update(np.ascontiguousarray(lengths).tobytes())
    if h.hexdigest() != recorded:
        raise ValueError("table content hash mismatch")
    return rows, lengths, {"table_sha256": recorded, "tokenizer_sha256": tok_sha}


def load_config(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf8")) if path.suffix == ".json" else load_runtime(path)


def unit_rows(units):
    """Pad each unit's bytes to MAX_BYTES; reject units the KAS head cannot hold."""
    rows = np.zeros((len(units), MAX_BYTES), dtype=np.uint8)
    lengths = np.zeros(len(units), dtype=np.int64)
    for i, u in enumerate(units):
        if not 1 <= len(u) <= MAX_BYTES:
            raise ValueError(f"unit {i} has {len(u)} bytes; KAS holds 1 to {MAX_BYTES}")
        rows[i, :len(u)] = np.frombuffer(u, dtype=np.uint8)
        lengths[i] = len(u)
    return rows, lengths


def extend_vocab(model, units):
    """Append new units to the KAS input and head in place; returns their ids.

    Every byte-built buffer is rebuilt exactly as KASInput/KASHead build it. Learned parameters
    of existing ids are untouched; the new ids get unigram 0 and a correction row of 0.
    """
    head, emb = model.head, model.embedding
    if type(head).__name__ != "KASHead":
        raise ValueError("new units need the KAS head (head_mode: kas_v2)")
    new_rows, new_lengths = unit_rows(units)
    dev = emb.rows.device
    rows = torch.cat([emb.rows, torch.from_numpy(new_rows).to(dev)])
    lengths = torch.cat([emb.lengths, torch.from_numpy(new_lengths).to(dev)])
    v0 = len(emb.rows)
    emb.rows, emb.lengths = rows, lengths
    valid = torch.arange(rows.shape[1], device=dev)[None, :] < lengths[:, None]
    indices = torch.arange(rows.shape[1], device=dev)[None, :] * 256 + rows.long()
    head.indices = indices[valid]
    head.offsets = F.pad(lengths.cumsum(0), (1, 0))
    head.lengths = lengths
    head.scales = lengths.double().rsqrt().repeat_interleave(lengths)
    with torch.no_grad():
        n = len(units)
        head.unigram = nn.Parameter(torch.cat([head.unigram, head.unigram.new_zeros(n)]))
        head.tok_u = nn.Parameter(torch.cat([head.tok_u, head.tok_u.new_zeros(n, head.tok_u.shape[1])]))
    head.out_features = len(rows)
    return list(range(v0, v0 + len(units)))


def build(cfg, table_rows, table_lengths, checkpoint, device):
    model = LanguageModel(cfg["model"], table_rows, table_lengths)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = dict(state.get("model", state) if isinstance(state, dict) else state)
    folded = None
    if "head.tok_keep" in state:
        # Checkpoints from teams/04-ke2/src/units/run_units.py: its head is Team 5's KASHead with a fixed 0/1
        # multiplier tok_keep on tok_u (all ones for the "plain" method). Folding it into tok_u gives the same logits.
        keep = state.pop("head.tok_keep")
        state["head.tok_u"] = state["head.tok_u"] * keep.to(state["head.tok_u"].dtype)
        folded = {"tok_keep_rows_kept": int(keep.sum()), "rows": int(keep.numel())}
    report = model.load_state_dict(state, strict=True)
    return model.to(device).eval(), {"missing": list(report.missing_keys),
                                     "unexpected": list(report.unexpected_keys), "tok_keep_folded": folded}


def probe(model, ids, first_ids, prefix, suffix, device, batch):
    """Tie-aware rank of each new id after N in-context examples, for N in SHOTS."""
    ranks = {n: [] for n in SHOTS}
    beats = 0
    with torch.no_grad():
        for n in SHOTS:
            for i in range(0, len(ids), batch):
                tb = ids[i:i + batch]
                seqs = torch.tensor([(prefix + [t] + suffix) * n + prefix for t in tb], device=device)
                logits = model(seqs, torch.ones_like(seqs, dtype=torch.bool))[:, -1].float()
                p = F.softmax(logits, -1)
                pt = p.gather(1, torch.tensor(tb, device=device)[:, None])
                ranks[n] += (p >= pt).sum(1).tolist()
                if n == 10 and first_ids is not None:
                    pf = p.gather(1, torch.tensor(first_ids[i:i + batch], device=device)[:, None])
                    beats += int((pt > pf).sum())
    table = {}
    for n, r in ranks.items():
        r = np.array(r)
        table[str(n)] = {"top1_pct": round(float((r <= 1).mean() * 100), 1),
                         "top10_pct": round(float((r <= 10).mean() * 100), 1),
                         "top100_pct": round(float((r <= 100).mean() * 100), 1),
                         "median_rank": int(np.median(r))}
    return table, beats


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--tokenizer", required=True, help="the p1536 tokenizer.json (sha256 checked against the table)")
    ap.add_argument("--units", required=True)
    ap.add_argument("--prefix", default="I am using")
    ap.add_argument("--suffix", default=".")
    ap.add_argument("--batch", type=int, default=40)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()

    from tokenizers import Tokenizer
    rows, lengths, table_id = load_table(a.table)
    if sha256_file(a.tokenizer) != table_id["tokenizer_sha256"]:
        raise ValueError("tokenizer.json is not the tokenizer of this table")
    tok = Tokenizer.from_file(a.tokenizer)
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    known = {rows[i, :int(lengths[i])].tobytes() for i in range(len(rows))}

    cfg = load_config(a.config)
    model, load_report = build(cfg, rows, lengths, a.checkpoint, a.device)
    spec = json.loads(Path(a.units).read_text(encoding="utf8"))
    sets = {k: [bytes.fromhex(h) for h in v] for k, v in spec["sets"].items()}
    for name, units in sets.items():
        clash = [u for u in units if u in known]
        if clash:
            raise ValueError(f"set {name}: {len(clash)} units already in the vocabulary")
    all_units = [u for units in sets.values() for u in units]
    if len(set(all_units)) != len(all_units):
        raise ValueError("a unit appears twice across the sets")
    new_ids = extend_vocab(model, all_units)
    prefix, suffix = enc(a.prefix), enc(a.suffix)

    res = {"config": str(a.config), "checkpoint": Path(a.checkpoint).name, "table": table_id,
           "units_sha256": sha256_file(a.units), "prompt": [a.prefix, a.suffix], "shots": list(SHOTS),
           "load": load_report, "vocab": [len(rows), model.head.out_features], "sets": {}}
    k = 0
    for name, units in sets.items():
        ids = new_ids[k:k + len(units)]
        k += len(units)
        firsts = []
        for u in units:
            pieces = enc(u.decode("utf8", errors="strict"))
            firsts.append(pieces[0] if pieces else None)
        firsts = None if any(f is None for f in firsts) else firsts
        table, beats = probe(model, ids, firsts, prefix, suffix, a.device, a.batch)
        lens = [len(u) for u in units]
        res["sets"][name] = {"n": len(units), "bytes_min_max": [min(lens), max(lens)],
                             "beats_first_piece_at_10": [beats, len(units)] if firsts else None,
                             "by_shots": table}
    res["wall_s"] = round(time.time() - t0, 1)
    if a.device.startswith("cuda"):
        res["peak_gpu_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)

    for name, r in res["sets"].items():
        print(f"[{name}] {r['n']} units, {r['bytes_min_max'][0]}-{r['bytes_min_max'][1]} bytes")
        print(f"{'N shown':>8}{'top-1':>8}{'top-10':>8}{'top-100':>9}{'median rank':>13}")
        for n, t in r["by_shots"].items():
            print(f"{n:>8}{t['top1_pct']:>7.1f}%{t['top10_pct']:>7.1f}%{t['top100_pct']:>8.1f}%{t['median_rank']:>13,}")
        if r["beats_first_piece_at_10"]:
            print("beats its first piece at N=10: {}/{}".format(*r["beats_first_piece_at_10"]))
    print("KAS_NEW_UNITS_JSON " + json.dumps(res))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
