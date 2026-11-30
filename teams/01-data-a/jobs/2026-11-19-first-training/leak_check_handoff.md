# Corpus-v1 B4 leak integration and completed-run verification

Owner: Vijay Patil (job integration); Smita Sasindran (#994 checker).

## Review and dependency

Reviewed #994 at `973474f5b5560413c659b9211421086928906283`, based on main
`d3fb672bc4c5ffdea4678571683f53397ab6f6f3` (historical review). #994 is now merged.
[TSAI approved](https://github.com/theschoolofai/era-v5-lab/pull/994#pullrequestreview-6102045595)
subject to a corpus-v1 runtime/worker estimate and a tracked generator follow-up.
The checker independently reads the shard artifacts, checks doc IDs, exact token
sequences and decoded-text H1 keys, and refuses inconsistent inputs. Near-duplicate
H2/H3 removal stays with dedup. No dependency on #898.

1. **Job integration (VP):** `prepare_run.py` now emits `"leak": {"workers": 16}`
   after `reconcile`. The full and production configs end at leak; the clean-only
   config still stops at clean. Generator tests cover full and 33-pack scopes;
   the job integration test exercises both success and a planted leak using the
   generated policy and real ledger/shard/reconcile/leak stages. Upstream clean,
   overlap and dedup are synthetic adopted fixtures; F2 is a test stand-in.
2. **Dependency and revalidation (VP):** the original integration evidence used
   #994's head. #994, the dedup fix (#1005) and D3 freeze gate (#1029) are now
   merged. Revalidate this follow-up against the final combined revision before
   executing a future job or standalone verification. A local
   passing synthetic test does not establish production readiness or a B4 pass.
3. **Completed-run verification (VP + TSAI, pending):** TSAI has confirmed in G1
   chat that corpus-v1 execution is complete. Propose the standalone procedure
   below against its completed artifacts after successful sharding/reconciliation.
   TSAI must confirm
   the actual run ID, immutable shard set, tokenizer, checked code revision,
   output location, worker/memory allocation and runtime window before execution.
   Execution completion does not establish a B4 pass; this change records no
   standalone-check authorization, result or retroactive run amendment.
4. **Production evidence (TSAI executes; VP records):** return the coverage,
   hashes, exit code, per-level leak counts, elapsed time and peak memory. Update
   the #937 B4 row only after the actual run's artifacts pass these checks.

## Runtime and resources

Use **16 leak workers**, separately from F2's worker setting, on the requested
32-vCPU/64-GiB host. The stage is sequential after reconciliation; these are not
16 additional workers running concurrently with F2. Keep the shard-writer default
size (about 67M tokens maximum per full shard) for these estimates.

[SS's measured benchmark](../logs/2026-11-29-b4-leak-check/README.md) processed
364,807,161 train + validation tokens in 49–51 seconds with 16 workers on an
8-core/16-thread Ryzen 7 6800H, with `RAYON_NUM_THREADS=1`; unset Rayon took 44 s.
The largest shard alone took about 40 s. The design projects 40–75 seconds per
billion tokens on the requested 32-vCPU host (about 1–2 h for 100B), but that host
and corpus-v1's actual shard set have **not** been measured. Do not assume that
projection is the job's capacity bound.

For scheduling, use the slower measured rate rounded up to **150 s per billion
train + validation tokens**, add 60 s for startup, then reserve twice that time:

`reserved_seconds = 2 * (60 + 150 * total_tokens / 1_000_000_000)`

| Total tokens in both sets | Measured-rate estimate incl. startup | Reserved wall time |
|---|---:|---:|
| 1B | 3.5 min | 7 min |
| 10B | 26 min | 52 min |
| 100B | 251 min | 502 min |

These are projections, not actual production measurements. Before scheduling,
sum `token_count` for every written shard manifest, including validation, and
record the actual numeric estimate. Include the reserve in the whole-job
720-minute limit; if elapsed work + remaining stages + reserve exceeds that
limit, agree a revised allocation with TSAI before starting. For a standalone
check following the completed job, obtain a separate confirmed runtime window.
Remote storage throughput, shard size and validation document counts may dominate;
a small corpus still incurs the largest-shard and startup floor.

Measured workers were under 0.5 GB each (single-worker peak was 0.63 GB), but the
parent retains validation key maps and match pairs. This is not a corpus-v1 RAM
bound. Keep 64 GiB available to the stage, measure the parent plus all workers on
a representative pilot, and confirm the full validation map fits with margin.
If it does not, reduce workers/reassess memory with TSAI; lowering workers does
not shrink the parent map. Record any changed worker count and recompute time.

## Proposed procedure for the completed run — pending TSAI confirmation

Prefer an independent read-only check after that run has completed shard
verification, inventory accounting and reconciliation, using **its produced
train and validation shards**. Do not restart cleaning or regenerate the completed
run merely to acquire this setting. Repository config changes do not alter its
recorded execution. Use only an immutable folder that is no longer being written.

After #994 and the job follow-up land and their final revision is revalidated,
TSAI supplies the actual absolute paths. From that checked-out repository:

```bash
RUN=/absolute/path/to/the/actual/corpus-v1-run
TOKENIZER=/absolute/path/to/its/frozen/p1536/tokenizer.json
LEAK_OUT=/absolute/path/to/a/new/corpus-v1-leak-check
# Confirm this fresh output path and the worker/time/memory allocation first.
test ! -e "$LEAK_OUT" || exit 2
python -I teams/01-data-a/shards/leak_check.py \
  --train "$RUN/shards" --validation "$RUN/shards" \
  --tokenizer "$TOKENIZER" --out "$LEAK_OUT" --workers 16
# Capture the exit status immediately in the returned execution log.
```

CLI exit 0 means no exact leaks; 1 means leaks (retain diagnostic artifacts);
2 means refusal, not a valid check. A nonzero result blocks B4 acceptance.
The standalone CLI does not compare coverage with `shards_summary.json` as the
pipeline stage does. After exit 0, run this explicit coverage check too:

```bash
python - "$RUN" "$LEAK_OUT" <<'PY'
import json
import sys
from pathlib import Path
run, out = map(Path, sys.argv[1:])
shards = json.loads((run / 'shards/shards_summary.json').read_text())
leak = json.loads((out / 'leak_summary.json').read_text())
expected = {s['shard_id'] for p in shards['parts'].values()
            if p['status'] == 'written' for s in p['shards']}
if not leak['passed'] or not expected or expected != set(leak['shards']):
    raise SystemExit('B4 failed: leak result or written-shard coverage mismatch')
for sid in sorted(expected):
    manifest = json.loads((run / 'shards' / (sid + '.json')).read_text())
    checked = leak['shards'][sid]
    if checked['payload_sha256'] != manifest['payload_sha256']:
        raise SystemExit('B4 failed: shard payload changed: ' + sid)
    if checked['set'] != manifest['split']:
        raise SystemExit('B4 failed: shard split changed: ' + sid)
    if (checked['tokens'], checked['docs']) != (manifest['token_count'], manifest['doc_count']):
        raise SystemExit('B4 failed: shard counts changed: ' + sid)
print('B4 written-shard coverage passed:', len(expected))
print('train + validation tokens:', sum(v['tokens'] for v in leak['sets'].values()))
PY
```

Freeze the source folder throughout checking and evidence capture. Return the
actual execution revision and checked revision, command/environment, tokenizer,
input manifest/inventory/config hashes, shard summary and reconciliation hashes,
`leak_summary.json`, `leaks.csv`, their hashes, both shard-list hashes, coverage
result, elapsed time and aggregate peak memory. The checker verifies payload,
index and metadata hashes; keep raw/token files in job storage. Its summary does
not record worker count, so preserve the exact command and execution log. Keep
these standalone results linked to the original run; do not rewrite its pipeline
manifest to imply the optional stage ran inside it.

An in-pipeline resume from `leak` is an alternative only if TSAI confirms the
exact config/manifest and retained outputs are compatible with the final runner;
do not assume that for the completed run. New runs generated after dependency
landing execute the stage normally and record it in `pipeline_manifest.json`.

B4 completion here covers this run's two splits. D4 mix manifests and mix-level
cross-run checks remain separate work, even though the CLI can compare shard
sets from different runs. No such mix check has been enabled or executed here.
