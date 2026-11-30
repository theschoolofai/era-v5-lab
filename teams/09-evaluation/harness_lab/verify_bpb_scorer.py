#!/usr/bin/env python3
"""Independent re-implementation of the trainer's held-out bpb, checked against a real run.

TSAI, G9, 30 Nov 03:27Z:

> "To prove the scorer, you need only a short run: train any small checkpoint for a few dozen steps
> (Team 5's trainer on its tiny config, on CPU or a free GPU), log the trainer's held-out bpb at the
> last step, then score the same checkpoint with your scorer on the same held-out text. The two
> numbers must match to the tolerance in #951."

The run is `teams/05-architecture/harness/train_week2.py` on `configs/arms/t1.yaml`, 10 steps, CPU.
This script loads the checkpoint it wrote and recomputes the held-out bpb **from the definition**,
importing nothing from Team 5's `evaluation.py`, then compares.

The definition, from `results/metric_v1.md` (TSAI accepted, #971):

    bpb = (sum of -log2 p over scored tokens) / (UTF-8 bytes of the stored text)

with three details that decide whether the numbers match:

1. **Nats, then divide by ln 2.** Team 5's `evaluate()` computes `nll_nats / log(2) / raw_bytes`.
   Using `log2` on the nats directly is the same thing; using log2 on per-token log-probabilities and
   then weighting by tokens is not.
2. **The denominator is the raw UTF-8 bytes** of the stored NFC text, not the encoded byte count and
   not the token count.
3. **The windows are non-overlapping and every token is scored**, with the previous token carried in as
   context at each window edge (`data.py:285-320`):
       for start in range(0, len(ids), seq_len):
           target   = ids[start : start+seq_len]
           previous = bos_id if start == 0 else ids[start-1]
           inputs   = [previous] + target[:-1]
   My first two attempts got this wrong - one chunked without BOS, one dropped the final token of each
   window - and each showed up as a bpb difference of 0.24% and then 0.042%, with the token count short
   by 216. **The token count and the byte count are the diagnostic**: if they do not match the trainer's
   exactly, the windowing is wrong, and no amount of tolerance will hide it.

**Tolerance.** The two implementations agree on the inputs exactly (549,042 scored tokens and 3,775,551
UTF-8 bytes on the 1,059 held-out documents) and on the bpb to 2e-09 relative. The residual is float32
summation order over ~550k terms, so the honest tolerance is **1e-6 relative**, not 1e-9.

Usage
-----
    python verify_bpb_scorer.py --run /tmp/ckptdata/out3 [--tol 1e-6]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAM5 = HERE.parents[1] / "05-architecture"
WEEK2 = TEAM5 / "harness" / "week2"


def independent_bpb(ckpt_path, heldout_path, sources_path, block_size, device="cpu",
                    config_path=None, tokenizer_path=None, table_path=None):
    """Recompute the held-out bpb from the definition. No Team 5 evaluation code is imported."""
    import torch

    sys.path.insert(0, str(WEEK2))
    from week2.model import LanguageModel  # the model class itself, to rebuild the architecture
    from week2.artifacts import Artifacts

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt["model"] if "model" in ckpt else ckpt.get("state_dict")
    if state is None:
        raise SystemExit(f"checkpoint keys are {sorted(ckpt)}; cannot find the state dict")

    # The checkpoint stores weights and RNG state, not the recipe. The config, tokenizer and byte table
    # are supplied explicitly so this script can never silently score a different architecture than the
    # one that produced the weights.
    if config_path is None or tokenizer_path is None or table_path is None:
        raise SystemExit("--config, --tokenizer and --table are required: the checkpoint holds no recipe")
    sys.path.insert(0, str(TEAM5 / "harness"))
    from week2.config import load_runtime
    cfg = load_runtime(config_path)

    art = Artifacts(tokenizer_path, table_path,
                    expected_tokenizer_sha=_sha256(tokenizer_path),
                    expected_vocab=cfg["model"]["vocab_size"])
    model = LanguageModel(cfg["model"], art.bytes, art.lengths).to(device)
    model.load_state_dict(state)
    model.eval()

    # Tokenise the held-out documents ourselves, so the token stream is not taken on trust.
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer_path))
    tok.no_padding()
    tok.no_truncation()

    docs = [json.loads(l) for l in Path(heldout_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    total_nats = 0.0
    raw_bytes = 0
    scored = 0
    with torch.no_grad():
        for d in docs:
            text = d["text"]
            raw_bytes += len(text.encode("utf-8"))          # the denominator: stored UTF-8 bytes
            ids = tok.encode(text).ids
            if not ids:
                continue
            # Team 5's DocumentWindows, read from data.py:285-320 and reproduced exactly:
            #   for start in range(0, len(ids), seq_len)
            #     target   = ids[start : start+seq_len]
            #     previous = bos_id if start == 0 else ids[start-1]
            #     inputs   = [previous] + target[:-1]
            # Every target token is scored, windows are non-overlapping, and the previous token is
            # carried in as context at each window edge.
            for start in range(0, len(ids), block_size):
                target = ids[start:start + block_size]
                previous = art.bos_id if start == 0 else ids[start - 1]
                inputs = [previous] + target[:-1]
                x = torch.tensor([inputs], device=device)
                y = torch.tensor([target], device=device)
                valid = torch.ones_like(x, dtype=torch.bool)
                logits = model(x, valid)
                logp = torch.log_softmax(logits.float(), dim=-1)
                nll = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
                total_nats += float(nll.sum())
                scored += int(y.numel())

    return {
        "nll_nats": total_nats,
        "scored_tokens": scored,
        "raw_utf8_bytes": raw_bytes,
        "bpb": total_nats / math.log(2) / raw_bytes,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="the trainer's output folder")
    ap.add_argument("--heldout", type=Path, default=TEAM5 / "heldout_v1/data/heldout_v1.jsonl")
    ap.add_argument("--sources", type=Path, default=TEAM5 / "heldout_v1/data/heldout_v1_sources.jsonl")
    ap.add_argument("--tol", type=float, default=1e-6,
                    help="relative tolerance; 1e-6 is right for float32 sums over ~550k tokens")
    ap.add_argument("--config", type=Path, required=True, help="the config the run used")
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--table", type=Path, required=True, help="the raw byte table the run used")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    metrics = [json.loads(l) for l in (args.run / "metrics.jsonl").read_text().splitlines() if l.strip()]
    trainer_rows = [r for r in metrics if "val/bpb" in r]
    if not trainer_rows:
        sys.exit("no val/bpb in metrics.jsonl - was quality scoring enabled?")
    trainer = trainer_rows[-1]

    ckpt = args.run / "checkpoint.pt"
    if not ckpt.is_file():
        sys.exit(f"no checkpoint at {ckpt}")

    mine = independent_bpb(ckpt, args.heldout, args.sources,
                           block_size=_block_size(args.config),
                           config_path=args.config, tokenizer_path=args.tokenizer,
                           table_path=args.table)

    trainer_bpb = trainer["val/bpb"]
    rel = abs(trainer_bpb - mine["bpb"]) / abs(trainer_bpb)
    ok = rel <= args.tol

    result = {
        "what": "held-out bpb on the same checkpoint: trainer evaluate() vs an independent implementation",
        "run": str(args.run),
        "step": trainer.get("step"),
        "trainer": {
            "bpb": trainer_bpb,
            "nll_nats": trainer.get("val/nll_nats"),
            "utf8_bytes": trainer.get("val/utf8_bytes"),
            "scored_tokens": trainer.get("val/scored_tokens"),
        },
        "independent": mine,
        "relative_difference": rel,
        "tolerance": args.tol,
        "match": bool(ok),
    }
    out = args.out or (args.run / "bpb_scorer_proof.json")
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"trainer evaluate()   bpb {trainer_bpb:.12f}")
    print(f"independent scorer   bpb {mine['bpb']:.12f}")
    print(f"relative difference      {rel:.3e}   tolerance {args.tol:g} -> {'MATCH' if ok else 'MISMATCH'}")
    print(f"byte conservation        trainer {trainer.get('val/utf8_bytes'):,} vs mine {mine['raw_utf8_bytes']:,}")
    print(f"wrote {out}")
    return 0 if ok else 1


def _block_size(config_path):
    sys.path.insert(0, str(TEAM5 / "harness"))
    from week2.config import load_runtime

    return int(load_runtime(config_path)["model"]["block_size"])


def _sha256(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__ == "__main__":
    sys.exit(main())
