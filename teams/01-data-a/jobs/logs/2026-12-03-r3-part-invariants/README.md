# T01 R3: per-part invariants and S3 read-back before raw deletion (3 Dec 2026)

TSAI, 3 Dec, item 3: "Invariant checker per part: rows in = kept + dropped per reason; tokens in shards = sum of
per-document tokens; read back every shard from S3 and compare sha256 before raw data is deleted."

The review repository (`era-v5-review-team-01`) holds no file for this stage, so both pieces are standalone modules in
the team folder with a function interface, as the delivery rules ask:

| File | Interface |
|---|---|
| [`pipeline/part_invariants.py`](../../../pipeline/part_invariants.py) | `check(clean_dir, ledger_dir, shards_dir) -> report`; CLI `--run <run> --out <dir>` |
| [`pipeline/s3_readback.py`](../../../pipeline/s3_readback.py) | `plan(shards_dir, s3, layout, check_local)`, `verify(shards_dir, s3, client=, dry_run=)`, `gate(receipt, shards_dir)`; CLI `--shards --s3 --out [--dry-run]`, `--gate` |
| [`pipeline/tests/test_part_invariants.py`](../../../pipeline/tests/test_part_invariants.py) | 16 CPU tests on a made-up run, with a fake S3 client |

Both read only what the stages already write: `clean_job.py` reports, `ledger.py`'s ledger, `run_shards.py`'s
`shards_summary.json` and the shard files. Neither changes any stage. Outputs hold counts, IDs and hashes, never text.

## What is checked

**Rows, per raw part:** rows in = rows written to shards + rows dropped, with every reason named:
- `clean:<rule id>`: from the part's cleaning report;
- `dedup:removed`, `f2:dropped`, `f2:error`: from the ledger's `final` column, checked against the stage columns and
  `final_part`;
- `shard:<why>`: left out by the writer (secret, empty, special, roundtrip, oversize), or `not_sharded`, from
  `shards_summary.json`.

Two sources must agree at each step:
- report and ledger: rows in, and the cleaner's drops;
- the report's drops per rule must add up to its drop count. The cleaner stops at the first drop, so each dropped
  document has exactly one rule;
- ledger and shard summary: rows that reached the final part, `rows_in_part` and `rows_read`;
- summary: docs written + left out = rows read.

**Tokens, per part and per shard:**
- per part: the summary's tokens = the sum of its shard entries = the sum of `n_tokens` over the part's rows in the
  shards' `docs.parquet`, with matching doc counts;
- per shard: manifest `token_count` = sum of `n_tokens` = `.bin` header count = (file size − 1,024) / 4 = the index's
  last offset, and `doc_count` = docs rows = index entries − 1. Only the 1 KiB header and the memory-mapped index are
  read, never the payload.

**S3 read-back:** every shard that `shards_summary.json` lists as written is read back, as 5 objects:
- the manifest, compared with the local file's sha256;
- `.bin`, `.idx.npy`, `.docs.parquet` and the quality report, each against the sha256 in its manifest, and the `.bin`
  also against `payload_bytes`.

`shards_summary.json` and `cleaning_pipeline.json` are read back too. Objects are streamed and hashed in memory with
`--workers` threads. Expected hashes come from the local folder the writer made, never from S3.

The receipt sets `raw_deletion_allowed` only when all of these hold:
- the run was not a dry run;
- every written shard is covered;
- every object matched its sha256 and size.

The step that deletes raw data runs `--gate` first. It refuses unless the receipt allows deletion and still describes
the local shard folder: same summary sha256, same manifest-list sha256, same shard set.

## Evidence

Hardware: one laptop, CPU only (Windows, Python 3.12.7, pyarrow 23.0.1, numpy 2.4.3). No network was used.

**Tests**

```
$ python -m pytest -q teams/01-data-a/pipeline/tests/test_part_invariants.py
................                                                         [100%]
16 passed in 7.06s
```

The 16 tests:
- **part invariants:**
  - a valid run passes, with every drop named;
  - it fails when the drops per rule don't add up;
  - when report and ledger disagree on rows in;
  - when a shard's tokens ≠ its per-document tokens;
  - when the summary's tokens ≠ its shards;
  - when a final row is neither written nor left out;
  - on an inconsistent ledger row;
  - on a missing or unlisted shard;
  - the CLI writes its outputs and exits 1 on a failure;
- **S3 read-back:**
  - a full read-back allows deletion;
  - a changed byte, a missing object or a short object blocks it;
  - a dry run needs no network and never allows deletion;
  - the gate refuses after the shards change;
  - the `pack-split` key layout and `--check-local`;
  - a bad URI is refused.

Full pipeline suite on this Windows laptop: `857 passed, 40 failed` on this branch; `841 passed, 40 failed` on main
(`17450ab3`) on the same machine. The same 40 tests fail on both (29 in `test_clean_job.py`, 11 in
`test_run_pipeline.py`); they are Windows-only, e.g. `resource.RUSAGE_CHILDREN` (POSIX only) and H3's path checks. The
16 new tests account for the difference; R3 adds no failure.

On 4 Dec the branch was rebased onto main `d5d32e74` (R1, R2 and R4 had landed). R3 adds only new files and changes no
stage, and the formats it reads did not change. The 16 tests pass again, and the real run below gives the same result.

**A real local pipeline run**

The run is `run_pipeline.py` on a subset of sample v0: 38 packs, 86 parts, 48 shards. It went through the cleaner,
dedup, F2, ledger, reconcile and the shard stage, with the p1536 tokenizer.

```
$ python -I teams/01-data-a/pipeline/part_invariants.py --run <run> --out <out>
{
 "ok": true,
 "parts": 86,
 "parts_failed": 0,
 "shards": 48,
 "rows_in": 21225,
 "written_docs": 14002,
 "written_tokens": 14546589,
 "dropped": {"clean:<52 rule ids>": 512, "dedup:removed": 1, "f2:dropped": 24, "shard:not_sharded": 6641, "shard:secret": 45}
}
```

The counts follow one chain:
- 21,225 rows in = 14,002 written + 512 + 1 + 24 + 6,641 + 45;
- 20,688 kept by the ledger = 14,002 written + 45 left out as secret + 6,641 held-out rows not sharded.

Every number agrees with the stages' own summaries, which were computed separately:
- the cleaning job: input 21,225, drop 512;
- the ledger: kept 20,688, removed by dedup 1, dropped by F2 24;
- the reconcile: 14,002 in shards;
- `shards_summary.json`: 14,002 docs and 14,546,589 tokens.

The run takes a few seconds.

```
$ python -I teams/01-data-a/pipeline/s3_readback.py --shards <run>/shards --s3 s3://example-bucket/corpus-v2/shards \
      --out dry.json --dry-run --check-local
{"dry_run": true, "counts": {"shards": 48, "objects": 242, "ok": 0, "failed": 0, "bytes": 59115385},
 "verified": false, "raw_deletion_allowed": false}                                    exit 0

$ python -I teams/01-data-a/pipeline/s3_readback.py --gate dry.json --shards <run>/shards
{"raw_deletion_allowed": false, "problems": ["the receipt is from a dry run", "the receipt does not allow deletion",
 "242 object(s) not read back with the expected sha256, ..."]}                       exit 1
```

The dry run planned 242 objects: 48 shards × 5 objects, plus the summary and `cleaning_pipeline.json`. With
`--check-local`, every local file's sha256 matched its manifest.

## What TSAI runs (needs AWS; not run here)

```
python -I teams/01-data-a/pipeline/s3_readback.py --shards <run>/shards --s3 s3://<bucket>/<prefix> --out receipt.json \
       --workers 16 [--layout pack-split]
python -I teams/01-data-a/pipeline/s3_readback.py --gate receipt.json --shards <run>/shards && <delete raw parts>
```

It uses boto3 with its default credential chain; no keys are read or written. **The real S3 read-back has not been
run.** Only the dry run and the fake-client tests have. The S3 verification stays pending until TSAI's log exists.

## Limits

- Ledger mode B, one row per raw document, is required: `ledger.py --raw`, as `run_pipeline.py` runs it.
- A held-out part sharded with `--validation-fraction` gets its unsharded remainder counted as
  `shard:not_in_slice`. The made-up tests do not cover that path.
- The S3 check streams whole objects. At 256 MiB per shard and 1T tokens, that is about 4 TB to read back. With
  `--workers` it is network-bound on TSAI's side; the throughput there is not measured here.
