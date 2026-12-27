"""Why heldout_shards.py calls the normalizer once per document: the tokenizers normalizer takes one string at a time, and one call
on all texts joined by NUL (a starter that composes with nothing; p1536's normalizer is NFC and 15 Replace rules of plain strings,
none with NUL) gives the same result but is no faster. On every text of heldout_v1, 15 rounds alternating, with the stand-in's NFC
and the released p1536 tokenizer's normalizer. Run from the repo root:
python3 teams/01-data-a/jobs/logs/2026-12-15-heldout-shards/scripts/normalize_timing.py"""
import json
import statistics
import time
from pathlib import Path

from tokenizers import Tokenizer, normalizers

SET = Path("teams/05-architecture/heldout_v1/data/heldout_v1.jsonl")
P1536 = "teams/03-tokenizer/release/tokenizer.json"
texts = [json.loads(line)["text"] for line in SET.read_text(encoding="utf-8").splitlines()]
assert not any("\x00" in t for t in texts)
print(f"{SET.name}: {len(texts):,} texts, {sum(map(len, texts)):,} characters")
for name, n in (("stand-in NFC", normalizers.NFC()), (f"p1536 ({P1536})", Tokenizer.from_file(P1536).normalizer)):
    per, one = [], []
    for _ in range(15):
        t = time.perf_counter()
        each = [n.normalize_str(x) for x in texts]
        per.append(time.perf_counter() - t)
        t = time.perf_counter()
        joined = n.normalize_str("\x00".join(texts)).split("\x00")
        one.append(time.perf_counter() - t)
        assert joined == each, "one call differs from one call per document"
    print(f"{name}: same result; per document median {statistics.median(per):.3f} s (best {min(per):.3f}), "
          f"one call on the joined texts median {statistics.median(one):.3f} s (best {min(one):.3f})")
