"""Write one made-up indic3 dictionary shard (ids only, no text) of about 2^26 tokens, as shard_writer.py --dictionary lays
it out, for timing check_dictionary_shard.py. Vectorised: no Python loop over documents or tokens.

    python3 -I make_dictionary_shard.py <repo> <out folder> [tokens]
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
n_target = int(sys.argv[3]) if len(sys.argv) > 3 else (1 << 26) - 4096
INDIC3, P1536 = "12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584", "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"
VOCAB, EOS, BLOCK, LOW = 1_287_967, 130_822, 130_725, (36, 128512, 128601, 129279, 129411, 129994, 130173, 130174, 130226)
SID, PART = "ind-hi-test-train-000000", "train/ind-hi-test/part-00000.parquet"
out.mkdir(parents=True, exist_ok=False)
rng = np.random.default_rng(14)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


lens = rng.integers(2, 4000, size=n_target // 2000 + 64)  # text + EOS
lens = lens[:np.searchsorted(np.cumsum(lens), n_target, side="right")]
n_docs, n = len(lens), int(lens.sum())
# ordinary ids: p1536 below the block (minus its 9 special ids) and the dictionary's units and forced rows (131,072 up)
ids = np.where(rng.random(n) < 0.3, rng.integers(0, BLOCK, n), rng.integers(131_072, VOCAB, n)).astype("<u4")
ids[np.isin(ids, LOW)] = 11
idx = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
ids[idx[1:] - 1] = EOS
header = np.zeros(256, dtype="<i4")
header[:3] = [20261025, 2, n]
header[3:11] = np.frombuffer(bytes.fromhex(INDIC3), dtype="<i4")
with open(out / f"{SID}.bin", "wb") as f:
    f.write(header.tobytes())
    ids.tofile(f)
np.save(out / f"{SID}.idx.npy", idx)
pq.write_table(pa.table({"doc_id": np.char.add(f"{SID}_d", np.arange(n_docs).astype(str)), "input_part": [PART] * n_docs,
                         "input_row": np.arange(n_docs), "n_tokens": lens}), out / f"{SID}.docs.parquet")
zero = dict.fromkeys(("secret", "empty", "special", "roundtrip", "oversize"), 0)
(out / f"{SID}.quality_report.json").write_text(json.dumps(
    {"shard_id": SID, "first_row": 0, "rows_read": n_docs, "docs_in_shard": n_docs, "left_out": zero,
     "left_out_docs": {k: [] for k in zero}, "upstream": {"input_part": PART}}))
dedup = {"remove_list_sha256": "d" * 64, "remove_list_rows": 0, "overlap": {"code_sha256": "a" * 64}, "settings": {},
         "code_sha256": "b" * 64}
(out / "cleaning_pipeline.json").write_text(json.dumps(
    {"clean_py_sha256": sha(repo / "teams/01-data-a/spec_v1_1/clean.py"),
     "f2_set_sha256": "2826a3b883210c653979103c09ce1c79e40fc4f7034b54027f2836482370d22a", "dedup": dedup}))
man = json.loads((repo / "teams/01-data-a/shards/shard_manifest_v1.template.json").read_text())
man.update({"dataset_version": "test", "shard_id": SID, "tokenizer_sha256": P1536, "pack_id": "ind-hi-test", "language": "hi",
            "domain": "web", "capability_lane": "indic", "license": "test-licence", "license_source": "test", "split": "train",
            "payload_uri": f"{SID}.bin", "payload_sha256": sha(out / f"{SID}.bin"), "payload_bytes": 1024 + 4 * n,
            "index_uri": f"{SID}.idx.npy", "index_sha256": sha(out / f"{SID}.idx.npy"), "doc_count": n_docs, "token_count": n,
            "inputs_sha256": "1" * 64, "cleaning_pipeline_sha256": sha(out / "cleaning_pipeline.json"),
            "sample_metadata_uri": f"{SID}.docs.parquet", "sample_metadata_sha256": sha(out / f"{SID}.docs.parquet"),
            "quality_report_uri": f"{SID}.quality_report.json", "quality_report_sha256": sha(out / f"{SID}.quality_report.json"),
            "created_by": "2" * 40, "dictionary_sha256": INDIC3, "encoder_sha256": "e" * 64})
(out / f"{SID}.json").write_text(json.dumps(man, indent=1))
print(f"{SID}: {n_docs:,} docs, {n:,} tokens, {(out / f'{SID}.bin').stat().st_size:,} bytes, top id {int(ids.max()):,}")
