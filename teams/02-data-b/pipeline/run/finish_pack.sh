#!/bin/bash
# FINISH ONE PACK (TSAI lead, 15 Dec 2026; rewritten after the 17 Dec review, FL-005). Runs finish_data_a.py (plan, then finish) for ONE pack on a local copy of its store.
# Why per pack: the finish step hashes every file of a local copy of the store, so 19 TB cannot be finished at once; each pack has its own sealed queue.
# env (all required): PY (worker python)  PACK  STORE (local folder with done/ and out/ of this pack)  QUEUE  SAMPLE (verify_sample.json)  OUTDIR (receipts)
#   DICT_DIR ENCODER BYTE_TABLE_DIR  SCRIPT_COMMIT (40 hex, the code the nodes ran)   S3_PREFIX (s3://<bucket>/<prefix of the store root, ending in /corpus/shared or /corpus/private>)
#   FINISH_PROFILE: production (default; S3_PREFIX is REQUIRED and only completion s3_verified passes) or rehearsal (S3_PREFIX may be empty; local_only passes and says so)
# Run from the repository root. Exit 0 only if the receipt says complete AND, in production, s3_verified.
set -euo pipefail
: "${PY:?}" "${PACK:?}" "${STORE:?}" "${QUEUE:?}" "${SAMPLE:?}" "${OUTDIR:?}" "${DICT_DIR:?}" "${ENCODER:?}" "${BYTE_TABLE_DIR:?}" "${BYTE_TABLE_SHA256:?set BYTE_TABLE_SHA256: the same pin the workers use (start_workers.sh)}" "${SCRIPT_COMMIT:?}"
PROFILE=${FINISH_PROFILE:-production}
case "$PROFILE" in
  production) [ -n "${S3_PREFIX:-}" ] || { echo "refused: FINISH_PROFILE=production needs S3_PREFIX: a finish without the remote read-back is not a production handover" >&2; exit 2; };;
  rehearsal) ;;
  *) echo "refused: FINISH_PROFILE=$PROFILE is not production or rehearsal" >&2; exit 2;;
esac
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
                  "byte_table_sha256": os.environ["BYTE_TABLE_SHA256"], "tokenizer_sha256": pins["dictionary_sha256"],
                  "vocab_size": 1287967, "eos_id": 130822, "special_start": 130725, "special_end": 131072, "forced_rows": 12, "forced_start": 1131072,
                  "forced_placeholders": str(d/"MANIFEST.json")}}
import ast   # the finisher's own list of config keys: write `view` (null: the per-pack finish skips the freeze) only when the finisher declares it, so this works before and after #2267
src = (repo/"teams/01-data-a/pipeline/finish_data_a.py").read_text()
keys = next((ast.literal_eval(n.value) for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "KEYS" for t in n.targets)), ())
if "view" in keys:
    cfg["view"] = None
(out/"finish.json").write_text(json.dumps(cfg, indent=2)); print(out/"finish.json")
PYEOF
)
# a receipt from an earlier invocation never counts: it is removed first, and the finisher's own exit code is checked (it used to be masked with `|| true` and a stale receipt then passed)
rm -f "$OUTDIR/finish/finish_receipt.json"
$PY -I teams/01-data-a/pipeline/finish_data_a.py --config "$CFG" --plan > "$OUTDIR/plan.txt"
set +e; $PY -I teams/01-data-a/pipeline/finish_data_a.py --config "$CFG" > "$OUTDIR/finish.txt" 2>&1; frc=$?; set -e
tail -n 20 "$OUTDIR/finish.txt"
[ "$frc" -eq 0 ] || { echo "the finisher failed (exit $frc): no receipt is accepted for this invocation" >&2; exit "$frc"; }
[ -f "$OUTDIR/finish/finish_receipt.json" ] || { echo "the finisher wrote no finish_receipt.json" >&2; exit 1; }
# the receipt decides, not a word in the log (a "complete" in any line of the output used to pass)
$PY -I teams/02-data-b/pipeline/run/finish_fetch.py receipt --file "$OUTDIR/finish/finish_receipt.json" $([ "$PROFILE" = rehearsal ] && echo --rehearsal)
