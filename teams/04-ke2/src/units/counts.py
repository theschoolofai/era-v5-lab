"""Count every id of a tokenizer on a training JSONL file, in Team 3's counts format (#719).

The counts serve two purposes in the unit experiments: the KAS head's unigram prior, and the line between seen,
rare and unseen units (a unit is unseen if its count on the training text is 0, rare if below m). Counting the
model's own training text, not the tokenizer's training text, is what makes "unseen" mean unseen by the model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HARNESS = Path(__file__).resolve().parents[3] / "05-architecture" / "harness"
SRC = Path(__file__).resolve().parents[1]
for _p in (HARNESS, SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from week2.artifacts import Artifacts  # noqa: E402
from week2.data import read_texts  # noqa: E402

from units.stage2 import Stage2Artifacts, is_stage2  # noqa: E402
from units.unitvocab import UnitVocab, holdout_mask, sha256_file  # noqa: E402


def load_artifacts(tokenizer, table, tokenizer_sha=None, base=None, rewrite=None):
    """Team 5's Artifacts for a single tokenizer; Stage2Artifacts for a Team 3 two-stage list (needs base)."""
    if is_stage2(json.loads(Path(tokenizer).read_text(encoding="utf8"))):
        if base is None:
            raise ValueError("A two-stage unit list needs --base (the p1536 tokenizer.json)")
        return Stage2Artifacts(tokenizer, base, table, expected_sha=tokenizer_sha, rare_spelling=rewrite)
    with np.load(table, allow_pickle=False) as z:
        vocab = int(z["lengths"].shape[0])
    sha = tokenizer_sha or sha256_file(tokenizer)
    a = Artifacts(tokenizer, table, expected_tokenizer_sha=sha, expected_vocab=vocab)
    # A unit list built on p1536 keeps p1536's normalizer: the table then rebuilds the normalized text.
    a.normalize_input = a.tokenizer.normalizer is not None
    return a


def count_file(artifacts, path, encode=None):
    encode = encode or artifacts.encode
    counts = np.zeros(len(artifacts.lengths), dtype=np.int64)
    docs = raw = 0
    for text in read_texts(path):
        ids = encode(text)
        np.add.at(counts, np.asarray(ids, dtype=np.int64), 1)
        docs += 1
        raw += len(text.encode("utf8"))
    return counts, docs, raw


def counts_spec(artifacts, counts, docs, raw, source_path, eos_token="<|endoftext|>"):
    """Team 3's #719 layout, which Team 5's ``week2.unigram.load_counts`` verifies."""
    decoder = artifacts.tokenizer.get_added_tokens_decoder()
    specials = sorted(i for i, t in decoder.items() if t.special)
    eos = artifacts.tokenizer.token_to_id(eos_token)
    if eos is None or eos not in specials:
        raise ValueError(f"{eos_token} must be a special token of this tokenizer")
    total = [int(n) for n in counts]
    return {
        "_comment": "Token counts of the model's training text, made by teams/04-ke2/src/units/counts.py.",
        "tokenizer_sha256": artifacts.tokenizer_sha,
        "vocab_size": len(total),
        "special_ids": specials,
        "eos_id": eos,
        "summary": {
            "tokens": sum(total),
            "ids_seen": sum(n > 0 for n in total),
            "ids_zero": sum(n == 0 for n in total),
            "special_ids_seen": sum(total[i] > 0 for i in specials),
            "docs": docs,
        },
        "sources": {
            Path(source_path).name: {
                "sha256": sha256_file(source_path),
                "bytes": raw,
                "docs": docs,
                "tokens": sum(total),
            }
        },
        "total": total,
    }


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--base", type=Path, help="p1536 tokenizer.json, for a two-stage unit list")
    p.add_argument("--holdout-frac", type=float, default=0.0, help="as given to run_units.py")
    p.add_argument("--holdout-seed", type=int, default=0)
    p.add_argument("--train-data", type=Path, required=True, help="training JSONL (id/text), as given to the trainer")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    rewrite = None
    if a.holdout_frac:
        if a.base is None:
            raise SystemExit("--holdout-frac needs --base")
        v = UnitVocab(a.tokenizer, a.base)
        mask = holdout_mask(v.vocab_size, v.base_size, a.holdout_frac, a.holdout_seed)
        rewrite = {int(i): v.spelling[int(i)] for i in np.flatnonzero(mask)}
        if not v.stage2:
            raise SystemExit("--holdout-frac is implemented for two-stage lists only")
    art = load_artifacts(a.tokenizer, a.table, base=a.base, rewrite=rewrite)
    counts, docs, raw = count_file(art, a.train_data)
    spec = counts_spec(art, counts, docs, raw, a.train_data)
    a.out.write_text(json.dumps(spec) + "\n", encoding="utf8")
    s = spec["summary"]
    print(json.dumps({"out": str(a.out), "sha256": sha256_file(a.out), **{k: s[k] for k in s}}, indent=2))


if __name__ == "__main__":
    main()
