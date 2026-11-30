r"""doc_ids of the RL math pool whose question is also a problem in nvidia/Nemotron-SFT-Math-v4 (Team 10's ask, #914).

    python -I teams/01-data-a/post_training/tools/sft_overlap_ids.py <rl_math_pool_v1.parquet> <out.json>

Inputs: the delivered pool parquet (build_rl_math_pool.py), and prepare_pool.py's docs.parquet of the pool's source
(omr_rl: nvidia/Nemotron-RL-math-OpenMathReasoning train.jsonl @219bf017) and of Nemotron-SFT-Math-v4 (sftmath_v4,
@84d42ad0, its 12 train parquet files, column "problem"), under ~/Workspace/era-v5-data/g1-pt/pools/.
Match rule (prepare_pool.py's norm_key): the question lowercased, runs of whitespace made one space, then sha1; exact
match only, so this is a lower bound. A pool row is matched through its doc_id to its source row's key (the pool's
cleaning changed no question: "cleaned_changed": 0 in its summary.json).
Writes <out.json>: the rule, the two sources with revisions, the delivered parquet's sha256 and rows, counts by
answer type, and the doc_ids (sorted). No question text.
"""
import hashlib, json, sys
from pathlib import Path

import pyarrow.parquet as pq

POOLS = Path.home() / "Workspace" / "era-v5-data" / "g1-pt" / "pools"
SOURCES = {
    "rl_pool_source": {"repo": "nvidia/Nemotron-RL-math-OpenMathReasoning",
                       "revision": "219bf0170cd87cd5db2bbf33715ce9ea43a2c59c", "files": ["train.jsonl"],
                       "file_sha256": "cdcf89edb4c9f3047687d0272f70b96cf84bb74dcd7966dad0cd7c721bd91823"},
    "sft": {"repo": "nvidia/Nemotron-SFT-Math-v4", "revision": "84d42ad0cb960f07f951b9baa9ed2b46a5a18c66",
            "files": [f"data/train-{i:05d}-of-00012.parquet" for i in range(12)], "column": "problem"},
}


def overlap(pool_rows, source_keys, sft_keys):
    """[(doc_id, answer_type)] of pool rows whose source question key is in sft_keys, sorted by doc_id."""
    return sorted((r["doc_id"], r["answer_type"]) for r in pool_rows if source_keys.get(r["doc_id"]) in sft_keys)


def main(argv=None):
    pool_path, out = (Path(x) for x in (argv or sys.argv[1:]))
    pool = pq.read_table(pool_path, columns=["doc_id", "answer_type"]).to_pylist()
    src = pq.read_table(POOLS / "omr_rl" / "docs.parquet", columns=["doc_id", "norm_key_sha1"]).to_pylist()
    sft = set(pq.read_table(POOLS / "sftmath_v4" / "docs.parquet", columns=["norm_key_sha1"]).column(0).to_pylist())
    keys = {r["doc_id"]: r["norm_key_sha1"] for r in src}
    missing = [r["doc_id"] for r in pool if r["doc_id"] not in keys]
    if missing:
        sys.exit(f"{len(missing)} pool doc_ids are not in the source pool, e.g. {missing[:3]}")
    hits = overlap(pool, keys, sft)
    by_type = {}
    for _, t in hits:
        by_type[t] = by_type.get(t, 0) + 1
    rec = {
        "what": "doc_ids of rl-math-omr-aops-v1 whose question is also a problem in nvidia/Nemotron-SFT-Math-v4; "
                "drop them from RL if SFT trains on Nemotron-SFT-Math-v4",
        "rule": "exact match of the normalised question: lowercased, runs of whitespace made one space, sha1 "
                "(prepare_pool.py norm_key); a lower bound",
        "pool": {"pack_id": "rl-math-omr-aops-v1", "parquet_sha256": hashlib.sha256(pool_path.read_bytes()).hexdigest(),
                 "rows": len(pool)},
        "sources": SOURCES, "sft_unique_problems": len(sft),
        "overlap_rows": len(hits), "overlap_by_answer_type": dict(sorted(by_type.items())),
        "doc_ids": [d for d, _ in hits],
    }
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("overlap_rows", "overlap_by_answer_type")}), rec["pool"]["parquet_sha256"][:8])
    return 0


if __name__ == "__main__":
    sys.exit(main())
