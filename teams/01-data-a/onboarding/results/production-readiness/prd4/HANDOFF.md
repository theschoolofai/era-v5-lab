# prd4 handoff — for Kunal (prd5) and Vijay (prd6)

The prd4 runner converts staged B2 candidate assets into pipeline Parquet, resumably and within a memory budget.
This page is the interface: what it reads, what it writes, what it guarantees, and four decisions it needs.
Full evidence and commands are in [README.md](README.md).

```
Vijay: execution request ─┐
registry (sources.json)   ├─► production_conversion.py  plan · acquire · run · verify ─► output root ─► Kunal: dispatch
staged assets             ┘        refuses held, unapproved, pending (null) or mismatched inputs
```

## Vijay — what the runner reads from the execution request

`contracts/execution-request.schema.json` is used unchanged and validated on every run.

| Field | How the runner uses it |
|---|---|
| `sources[].source_id`, `pack_id`, `revision` | Must match the registry entry; `pretraining_blocker` runs before any read |
| `sources[].assets[]` (`path`, `sha256`) | Every asset is hashed against its pin before conversion. `plan` produces this list from a Hub revision (LFS SHA-256, no download) or a local folder |
| `sources[].selection` | Only `proposed` converts; `pending`/`withheld` are refused |
| `sources[].volume` | `documents` only; the limit is taken from the assets in listed order; a shortfall is reported |
| `resources.part_rows` | Part boundaries (part of the run fingerprint) |
| `resources.batch_rows`, `workers`, `memory_limit_mib` | Read batch, process pool size, per-process peak-RSS guard; may change on `--resume` |
| `resources.transfer_limit_bytes` | Caps `acquire` across all assets |
| `outputs.root` | Must be absolute, empty or a resumable run, outside `results/` and the asset root |
| `outputs.conversion_manifest` | `null` or `conversion_manifest.json` |
| `decision_references`, `status` | Production mode (accepted sources) needs an approved request with every reference; the v1 schema is draft-only, so production stays blocked |

Any `null` the run needs is refused as pending, never read as unlimited.

**Returned for your gates.** `conversion_report.json` binds the run: `execution_request_sha256`, `registry_sha256`,
`implementation_revision`, code SHA-256s, the fingerprint, per-asset row accounting (documents, quarantined by
reason), writer settings, resources and measured performance. The manifest's `input_manifest_sha256` is the
request file's SHA-256, as in `synthetic_handoff.py`.

**Measured sizing** (synthetic, 12-CPU arm64; [benchmark](benchmark/benchmark.md)): ~27k docs/s per worker,
~75k docs/s with 4 workers; ~0.5 GiB peak per converting process at the default 50k-row / 64 MiB output row
groups; 652 MiB of text became 138 MiB Parquet plus 123 MiB local sidecars.

## Kunal — what the runner writes

```
<outputs.root>/
  train/<pack>/part-<asset:5><seq:7>.parquet   the data
  provenance/index.json                        sidecar list (the manifest's document_provenance)
  provenance/train/<pack>/part-….jsonl         attribution, one line per document, same order as the part
  quarantine/train/<pack>/part-….jsonl         rejected rows: ordinal + reason, no text
  conversion_report.json
  conversion_manifest.json                     written last; if it exists, the run is complete
```

**Parquet parts.** Exactly `doc_id, pack_id, text, lang_label`, all `string`, no nulls, zstd.
`text` is NFC only (indentation, joiners and compatibility characters kept) and **uncleaned**.
`lang_label` is copied from the registry's `metadata.language`. Only data parts are Parquet, so
`build_inventory.py` and `clean_manifest.validate` see nothing else.

**Manifest** (`contracts/conversion-manifest.schema.json`, validated on every run):

```json
{"schema_version": 1, "candidate_only": true,
 "doc_id_scheme": "sha256-source-revision-split-pack-upstream-path-row-v2-provisional",
 "implementation_revision": "<40-hex>", "input_manifest_sha256": "<request SHA-256>",
 "shards": [{"path": "train/<pack>/part-000000000000.parquet", "split": "train", "pack_id": "<pack>",
             "rows": 50000, "bytes": 11534123, "sha256": "<64-hex>"}],
 "total_docs": 600000,
 "document_provenance": {"path": "provenance/index.json", "rows": 600000, "sha256": "<64-hex>"}}
```

**Sidecar line**: `{"doc_id", "pack_id", "upstream_row_ordinal", "metadata": {url, license, repo_name, path, …}}`.
`provenance/index.json` adds, per part: source, revision, upstream split, asset path and SHA-256, upstream row range,
rows and sidecar hash.

**Guarantees you can test against** (`python production_conversion.py verify --out <root>` checks all of them):

- part rows = sidecar rows, same `doc_id` order; `total_docs` = sum of part rows
- `doc_id` unique; each one re-derives from source, revision, split, pack, asset path and row ordinal
- upstream row ranges of an asset never overlap; documents + quarantined = rows read, per asset
- identical IDs, records **and bytes** for any `batch_rows`/`workers`, and after a kill and `--resume`
  (`part_rows` changes part bytes, never IDs or records)

**Downstream already exercised.** A test feeds converted parts through `production_dispatch_bundle.py` into the real
`pipeline/clean_job.py` with the isolated candidate cleaner and all 38 existing controls; the pipeline's
`clean_manifest.validate` accepts the manifest with `expected_parts = {"train": <parts>}`.

## Decisions needed

| # | Question | Proposal | Who |
|---|---|---|---|
| 1 | Sidecar shape: the draft has one `document_provenance` file | Keep the index of per-part sidecars (bounded files, part-level resume); amend the schema text to say so | Vijay, Kunal |
| 2 | Heldout: the draft admits `train` only, but the first-training job needs a train and a heldout part per pack | TSAI picks a policy; the runner can then assign heldout deterministically from `doc_id` | Vijay → TSAI |
| 3 | `url`/`source`: `pipeline/attribution_v1_task.md` says corpus-v2 parts keep them | Add nullable `url`, `source` columns, or confirm the sidecar is enough | Vijay, Kunal |
| 4 | `lang_label`: production uses `code`/`en`/`hi`; candidate catalogs use e.g. `ada` | Use the production pack-table convention; keep parser labels in routing | Kunal |
| 5 | Settings outside the request schema: output row-group rows/bytes, read buffer, quarantine limit | Add to `resources` once benchmarks on authorized inputs fix the values | Vijay |

## Try it

```bash
cd teams/01-data-a/onboarding
python -m pytest tests/test_production_conversion.py -q        # 36 tests, synthetic, ~20 s
python production_conversion.py --help
```
