# prd4 — production acquisition and conversion

Owner: Narasimha. Branch: `g1-b2-prd4-production-conversion`, for a PR to `patilvijay23/era-v5-lab`
`g1-b2-production-readiness`.
Sprint starting commit: `afa7eb4263e08917c9e2c156bbe90709454a4f1b`.
Implementation parent: `d425d76fc51cd1bf66cebc1a5844bf2948e29532` (integration branch head when work began).
Implementation revision: use the commit containing this delivery; no self-hash. The evidence below was
produced from these files:

| File | SHA-256 |
|---|---|
| `production_conversion.py` | `4ccfcdfce5f6c5a00cd3cfb2b9c1d4c57b881295f883898c6ddc46b17459ac2c` |
| `production_conversion_bench.py` | `13bffbaaeb66e2bca8992e19df5c23134a8269e9d52e4046d87e9fe676938e05` |
| `tests/test_production_conversion.py` | `bf03a9770c6bf3631e8a71ad04a78df84b37dd9e0dc38b2e0c686dcd96d74ba0` |

No existing file is changed. Production configurations (`pipeline/clean.json`, `shards/pack_table.json`, the
cleaner, `sources.json`), Vijay's contracts and every other onboarding module are unchanged; a test pins their
hashes around a run. No source is acquired, accepted or admitted by this delivery.

Interface summary for prd5/prd6 — inputs, outputs, guarantees and open decisions: [HANDOFF.md](HANDOFF.md).

## What it adds

`production_conversion.py`, one runner with four commands:

| Command | What it does |
|---|---|
| `plan` | Metadata only. Lists a pinned Hub revision's assets (path, size, SHA-256 from the LFS oid; non-LFS files stay unresolved) or a local folder's (hashed, with Parquet footer rows), in the shape of the execution request's `sources[].assets`. Held sources are refused before any request. |
| `acquire` | Downloads the request's pinned assets with bounded range reads into a local staging root, verifies each SHA-256, and moves it into place. Resumable per asset; the request's `transfer_limit_bytes` caps the whole call. |
| `run` | Converts staged assets into pipeline Parquet parts, per-part attribution sidecars, quarantine lists, a report and the contract manifest. |
| `verify` | Re-checks a finished output from its files alone. |

Reused, not copied: `onboarding.py` (`validate_registry`, `extract_text` NFC, `doc_id`, hashing, `write_json`),
`adapters.py` (`RangeFile`, `TransferBudget`, `hub_url`, `render_record`, `hub_token`),
`inventory_intake.pretraining_blocker`, `output_safety`, `pipeline/arrowtools.batch_rows` (footer-bounded batch
sizes) and `pipeline/runlock.exclusive` (one writer per output folder).

### Inputs

- **Execution request** (Vijay's `contracts/execution-request.schema.json`, validated as is). Every value the run
  needs must be resolved: null resources, revisions, asset hashes, volume limits or `outputs.root` are refused as
  pending, never read as unlimited. Only `selection: proposed` sources convert; volume unit `documents` only.
- **Registry** in the existing `sources.json` format (`validate_registry`): text mapping (adapters `text`,
  `messages`, `commit`), metadata, status.
- **Staged assets** under `<assets-root>/<pack_id>/<asset path>`: Parquet, JSONL, `.jsonl.gz`, `.jsonl.zst`.

Modes follow the converter's existing gates: fixture sources need `--allow-fixture`; candidate sources need
`--allow-candidate-test` and at most 100,000 documents per run; accepted sources need an approved request with
every decision reference, which the draft v1 schema cannot express, so production runs stay blocked.

### Output layout

```
<outputs.root>/
  .gitignore                                   ignore boundary (output_safety.protect_raw_directory)
  train/<pack>/part-<asset:5><seq:7>.parquet   doc_id, pack_id, text, lang_label — strings, non-null, zstd
  provenance/index.json                        per-part sidecar list = the manifest's document_provenance
  provenance/train/<pack>/part-….jsonl         one attribution record per document, in part row order
  quarantine/train/<pack>/part-….jsonl         rejected rows: ordinal, reason code, text-free detail
  conversion_report.json                       accounting, settings, code hashes, resources, timings
  conversion_manifest.json                     written last — the run's commit point
  _checkpoint/                                 state, plan, one record per committed part
```

Only data parts are Parquet, so `build_inventory.py` and the clean stage, which scan or list `*.parquet`, see
nothing else. Part names match the sharder's `part-[0-9]+\.parquet`.

## Completion criteria

| Criterion | How | Evidence |
|---|---|---|
| Bounded-memory conversion | Row-group reads in footer-bounded batches (`arrowtools.batch_rows`), output row groups flushed at fixed rows/bytes, per-process peak-RSS guard (fails closed, resumable), bounded workers | `test_memory_guard_fails_closed`; benchmark peak RSS |
| Interruption/resume without duplicates | Parts staged under per-process temp names, moved into place, then a checkpoint record; resume re-hashes committed parts and redoes the rest; a killed parent's pool workers stop before their next commit | SIGKILL tests (inline and 3-worker pool), corrupted-part redo, benchmark recovery |
| Idempotent reruns | A finished output with the same configuration returns `already_complete` and writes nothing; another configuration is refused | `test_finished_run_is_idempotent_and_refuses_other_configuration` |
| Stable IDs across batch sizes and workers | IDs are the existing provisional upstream-path scheme (`sha256-source-revision-split-pack-upstream-path-row-v2-provisional`); part and row-group boundaries depend only on `part_rows` and row-group settings | Identical IDs, records and **bytes** for batch 1/7/1000 × workers 1/2/3; identical IDs and records across part sizes |
| Compatible output schema | Draft `conversion-manifest.schema.json` validated on every run; the pipeline's own `clean_manifest.validate` accepts the manifest; records pass the dispatch bundle and the real `clean_job.py` unchanged, with 38 existing controls | `test_fixture_conversion_meets_contracts`, `test_converted_parts_pass_the_real_clean_job_through_dispatch` |
| Traceable provenance | Per-part sidecars keyed and ordered by `doc_id`; `verify` recomputes every `doc_id` from source, revision, split, pack, asset path and row ordinal | `test_verify_detects_tampering` |
| Every input row accounted for | written + quarantined = rows read, per asset; quarantine above `--max-quarantine-fraction` (default 0) fails the run | `test_quarantine_accounts_for_every_row_and_fails_closed`, JSONL bad-line test |
| Unapproved sources blocked | `pretraining_blocker` before any read; explicit mode flags; candidate volume cap; production blocked; outputs refused under `results/`, overlapping the assets, or in a non-empty folder; production pack table never written | Guard tests (held source, modes, pending/inconsistent requests, output safety, hash mismatch) |

## Results

**Tests** ([tests.txt](tests.txt)): `485 passed` for `teams/01-data-a/onboarding/tests`, i.e. the 449 existing
tests (unchanged; same count at the parent commit in this environment) plus 36 in
`test_production_conversion.py`. Environment: Python 3.12.11, PyArrow 23.0.1, pytest 9.1.1, the cleaner's pinned
ftfy/tree-sitter, `huggingface_hub` and `jsonschema` from `onboarding/requirements.txt`.

**Benchmark** ([benchmark/benchmark.md](benchmark/benchmark.md), [benchmark.json](benchmark/benchmark.json)):
synthetic text, Apple arm64, 12 CPUs. Each conversion ran as its own process.

| Scenario | Result |
|---|---|
| 4 Parquet assets, 600,000 docs, 652 MiB text | 1 worker ≈ 27k docs/s (29 MiB/s); 2 workers ≈ 50k; 4 workers ≈ 72–75k docs/s (78–82 MiB/s) |
| Determinism | All six worker/batch settings produced **byte-identical** parts and provenance |
| Storage | 652 MiB text → 138 MiB Parquet (zstd) + 123 MiB sidecars for 600k docs |
| Peak memory | 420–495 MiB per converting process; the parent of a pool stays at ~66 MiB |
| One 75k-row row group (323 MiB text) | pre-buffered read 557 MiB peak; streamed 8 MiB buffer 508 MiB, same speed |
| `.jsonl.zst`, 150,000 docs | ≈ 25.5k docs/s, 380 MiB peak |
| Recovery | SIGKILL of a 4-worker run after 31 of 120 parts; resume reused 32, finished 600,000 docs, verified, identical to the uninterrupted run |

Observations for the execution request:

- `batch_rows` barely changes speed or memory. Peak memory is set by the **output row-group buffer** (default
  50,000 rows / 64 MiB of text, held as Python strings before each flush) plus the input row group. Lower
  `--row-group-rows`/`--row-group-mib` to cut per-worker memory, then benchmark again; these settings change
  output bytes, so they are part of the run fingerprint.
- Workers scale close to linearly up to 4 on this machine. Size `workers` × ~0.5 GiB at the current settings
  for `memory_limit_mib`.
- Streaming reads (`--read-buffer-mib 8`) help single large row groups slightly and cost nothing here.
- Sidecars are about as large as the Parquet text; they are local attribution data and are not shipped to Git.

## Commands

From `teams/01-data-a/onboarding`, in an environment with `requirements.txt` installed:

```bash
# 1. Resolve assets for the execution request (metadata only)
python production_conversion.py plan --hub-id <owner/dataset> --revision <40-hex> --prefix <subset/> --out plan.json
python production_conversion.py plan --local <folder> --out plan.json

# 2. Acquire pinned assets (blocked for fixtures; candidates need --allow-candidate-test)
python production_conversion.py acquire --request request.json --registry registry.json \
    --assets-root <staging, outside the repository> --allow-candidate-test

# 3. Convert; rerun with --resume after any interruption
python production_conversion.py run --request request.json --registry registry.json --assets-root <staging> \
    --implementation-revision "$(git rev-parse HEAD)" --allow-candidate-test \
    [--resume] [--read-buffer-mib 8] [--row-group-rows 50000 --row-group-mib 64] [--max-quarantine-fraction 0]

# 4. Re-check a finished output
python production_conversion.py verify --out <outputs.root>

# Tests and benchmark
python -m pytest tests/test_production_conversion.py -q
python production_conversion_bench.py --work <fresh folder outside the repository> \
    --results results/production-readiness/prd4/benchmark
```

Recovery procedure: after a crash or kill, run the same `run` command with `--resume`. Committed parts are
re-hashed and kept, anything else is redone. `workers`, `batch_rows`, `memory_limit_mib` and
`transfer_limit_bytes` may change on resume; any other change to the request, registry, code or writer settings is
refused. A finished output is never rewritten.

## For interface agreement (Kunal, Vijay)

Conforms to the draft contracts as committed; nothing in `contracts/` is changed. Points to settle:

1. **Sidecar shape.** The draft manifest has one `document_provenance` object. Here it points at
   `provenance/index.json`, which lists one sidecar per part (rows, SHA-256, asset and row range). One sidecar per
   part keeps files bounded and resume part-level; please confirm or amend the schema.
2. **Heldout.** The draft admits `train` only, while the first-training job requires a train and a heldout part
   per pack. A heldout policy (for example deterministic by `doc_id`) needs a TSAI decision before the runner
   writes `heldout/`.
3. **`url`/`source` columns.** `pipeline/attribution_v1_task.md` records that corpus-v2 staging keeps `url` and
   `source` in the parts. They are in the sidecar today; adding nullable columns changes the agreed four-column
   schema.
4. **`lang_label`.** Copied from registry `metadata.language` (as `onboarding.convert` does). Production packs use
   coarse labels (`code`, `en`, `hi`); candidate catalogs use values such as `ada`. Agree the convention with
   dispatch.
5. **Request fields the runner keeps outside the schema:** row-group rows/bytes, read buffer and quarantine limit
   are command-line settings recorded in the report (and, where they change bytes, the fingerprint).
   `input_manifest_sha256` is the request file's SHA-256, as in `synthetic_handoff.py`.

## Limitations

- Benchmarks use synthetic text and a local fixture source; no authorized upstream inputs were converted.
- `acquire` and remote `plan` are exercised only against an in-process fake of the Hub; the tree API's pagination
  and LFS fields follow the Hub's documented responses but were not run live. Acquisition resumes per asset,
  not within a partially downloaded file.
- The memory guard checks peak RSS between batches (macOS/Linux); it fails closed but is not a hard cap.
- A JSONL asset is one sequential unit (no parallelism within it); Parquet units split at row-group boundaries.
- Volume unit `input_bytes`, heldout output and production mode are not supported (see above).
- IDs keep the provisional scheme; canonical ID adoption remains open.
