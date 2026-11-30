#!/usr/bin/env bash
# D3 sample proof. Run from the repository root in Git Bash with the .venv active (it has torch and tokenizers):
#   bash out/d3_draft/proof/proof.sh 2>&1 | tee out/d3_draft/proof/proof.log
# Each step stops the script if it fails. About 10 minutes on a laptop; nothing is committed.
set -euo pipefail
P=out/d3_draft/proof; R=out/pipeline/d3-freeze-proof; T=teams/03-tokenizer/release/tokenizer.json; M=$P/pack_metadata.json
PY="python -I"
echo "== 1. the gate, before tokenizing"
$PY out/d3_draft/pipeline/freeze_check.py --tokenizer $T --pack-table $M --run-config $P/run.json --out $P/freeze_before.json
echo "== 2. G3's check of the tokenizer file"
# G3's SHA256SUMS holds the repository's (LF) files; a Windows checkout has CRLF, so check those files in LF form here,
# then run G3's script and accept from it only its "repo file" sha256 lines (the CRLF ones); any other FAIL stops the proof.
$PY - <<'PYEOF'
import hashlib, sys
from pathlib import Path
team = Path("teams/03-tokenizer"); bad = []
for line in (team / "release/SHA256SUMS").read_text(encoding="utf-8").splitlines():
    h, f = line.split()
    if f != "release/tokenizer.json" and hashlib.sha256((team / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != h:
        bad.append(f)
print(f"G3 SHA256SUMS, repository files in LF form: {'all match' if not bad else 'MISMATCH ' + str(bad)}")
sys.exit(1 if bad else 0)
PYEOF
set +e; $PY teams/03-tokenizer/release/verify_release.py $T > $P/g3_verify_release.log 2>&1; set -e
cat $P/g3_verify_release.log
$PY - "$P/g3_verify_release.log" <<'PYEOF'
import sys
lines = open(sys.argv[1], encoding="utf-8").read().splitlines()
other = [l for l in lines if l.strip().startswith("FAIL") and not l.strip().startswith("FAIL repo file")]
tok = any(l.strip().startswith("ok   tokenizer.json") for l in lines)
print("G3 checks other than the CRLF repo-file hashes:", "all ok" if tok and not other else f"FAILED {other}")
sys.exit(0 if tok and not other else 1)
PYEOF
echo "== 3. the pipeline on the 1% slice, through shards and reconcile"
$PY teams/01-data-a/pipeline/run_pipeline.py --config $P/run.json
echo "== 4. the shard stage again, same inputs, into another folder"
RAYON_NUM_THREADS=1 $PY teams/01-data-a/shards/run_shards.py --input $R/final --manifest $R/pipeline_manifest.json \
  --tokenizer $T --dataset-version sample --pack-table $M --split all --validation-fraction 1.0 --validation-seed 20261101 \
  --workers 1 --out $P/shards_again
echo "== 5. byte-identical? (every file of both shard folders)"
$PY - "$R/shards" "$P/shards_again" <<'PYEOF'
import hashlib, sys
from pathlib import Path
a, b = (Path(x) for x in sys.argv[1:3])
fa = {p.relative_to(a).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in a.rglob("*") if p.is_file()}
fb = {p.relative_to(b).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in b.rglob("*") if p.is_file()}
shard = lambda d: {k: v for k, v in d.items() if not k.endswith("shards_summary.json")}  # the summary has times
sa, sb = shard(fa), shard(fb)
same = sum(sa[k] == sb.get(k) for k in sa)
print(f"{same} of {len(sa)} files byte-identical; only in one folder: {sorted(set(sa) ^ set(sb))[:5]}")
sys.exit(0 if same == len(sa) == len(sb) else 1)
PYEOF
echo "== 6. every manifest carries the frozen values (both folders)"
$PY out/d3_draft/pipeline/freeze_check.py --tokenizer $T --pack-table $M --run-config $P/run.json --manifests $R/shards --out $P/freeze_manifests.json
$PY out/d3_draft/pipeline/freeze_check.py --tokenizer $T --pack-table $M --run-config $P/run.json --manifests $P/shards_again --out $P/freeze_manifests_again.json
echo "== 7. the shard writer's own verification"
$PY teams/01-data-a/shards/verify_shards.py --out $R/shards --manifest $R/pipeline_manifest.json --tokenizer $T --pack-table $M
echo "== done: all steps passed"
