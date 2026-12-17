#!/bin/bash
# FINISH ONE PACK (TSAI lead, 15 Dec 2026). Runs finish_data_a.py (plan, then finish) for ONE pack on a local copy of its store.
# Why per pack: the finish step hashes every file of a local copy of the store, so 19 TB cannot be finished at once; each pack has its own sealed queue.
# env (all required): PY (worker python)  PACK  STORE (local folder with done/ and out/ of this pack)  QUEUE  SAMPLE (verify_sample.json)  OUTDIR (receipts)
#   DICT_DIR ENCODER BYTE_TABLE_DIR  SCRIPT_COMMIT (40 hex, the code the nodes ran)   S3_PREFIX (optional: s3://<bucket>/<prefix of the store root, ending in /corpus/shared or /corpus/private>)
# Run from the repository root. Exit 0 only if the finish step said complete.
set -euo pipefail
: "${PY:?}" "${PACK:?}" "${STORE:?}" "${QUEUE:?}" "${SAMPLE:?}" "${OUTDIR:?}" "${DICT_DIR:?}" "${ENCODER:?}" "${BYTE_TABLE_DIR:?}" "${SCRIPT_COMMIT:?}"
mkdir -p "$OUTDIR"
CFG=$($PY -I - "$PACK" "$STORE" "$QUEUE" "$SAMPLE" "$OUTDIR" "$SCRIPT_COMMIT" "${S3_PREFIX:-}" <<'PYEOF'
import json, os, re, sys
from pathlib import Path
pack, store, queue, sample, outdir, commit, s3 = sys.argv[1:8]
repo = Path.cwd().resolve(); out = Path(outdir).resolve()
assert re.fullmatch(r"[0-9a-f]{40}", commit)
pins = dict(json.loads((repo/"teams/02-data-b/pipeline/pins_v1.json").read_text())["pins"]); pins["script_commit"] = commit
(out/"expect_pins.json").write_text(json.dumps(pins, indent=2))
r2b = json.loads((repo/"teams/01-data-a/jobs/2026-12-05-r2b-global-dedup-sharded/global_dedup_sharded.json").read_text())
r2b.update(store=str(Path(store).resolve()), queue=str(Path(queue).resolve()), out=str(out/"r2b-output"))
(out/"r2b.json").write_text(json.dumps(r2b, indent=2))
d = Path(os.environ["DICT_DIR"]).resolve()
cfg = {"store": str(Path(store).resolve()), "queue": str(Path(queue).resolve()), "r2b_config": str(out/"r2b.json"),
       "run_of_record": str(repo/"teams/01-data-a/jobs/2026-12-07-corpus-v1-stream-v14/run_of_record"), "expect_pins": str(out/"expect_pins.json"),
       "pack_table": str(repo/"teams/01-data-a/shards/pack_table.json"), "verify_sample": str(Path(sample).resolve()), "out": str(out/"finish"), "s3": s3 or None,
       "shards": {"tokenizer": None, "dictionary": str(d), "encoder": str(Path(os.environ["ENCODER"]).resolve()), "threads": 2,
                  "byte_table": str(Path(os.environ["BYTE_TABLE_DIR"]).resolve()),
                  "byte_table_sha256": "5e8ba0108010c3c75944ad357e0763da610daf3d7240885ed3a0f08db58b1edb", "tokenizer_sha256": pins["dictionary_sha256"],
                  "vocab_size": 1287967, "eos_id": 130822, "special_start": 130725, "special_end": 131072, "forced_rows": 12, "forced_start": 1131072,
                  "forced_placeholders": str(d/"MANIFEST.json")}}
(out/"finish.json").write_text(json.dumps(cfg, indent=2)); print(out/"finish.json")
PYEOF
)
$PY -I teams/01-data-a/pipeline/finish_data_a.py --config "$CFG" --plan > "$OUTDIR/plan.txt"
$PY -I teams/01-data-a/pipeline/finish_data_a.py --config "$CFG" | tee "$OUTDIR/finish.txt"
grep -q "complete" "$OUTDIR/finish.txt"
