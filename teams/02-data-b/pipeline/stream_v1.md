# T02 R1: streaming pipeline orchestrator (stream_v1)

TSAI's production-readiness task 1 for Team 2 (3 Dec) asks for a streaming pipeline orchestrator:
- a queue of parts;
- per-part state and done markers in S3;
- an idempotent restart;
- the download of part N+1 overlapping the processing of part N;
- raw data deleted only after a verified upload;
- an idle shutdown.

It uses Team 1's stages, and its rehearsal runs on sample-1pct. The review repository (era-v5-review-team-02) holds no
file for this, so it is a standalone module with a function interface and CPU tests, as TSAI's delivery rules say.

## How it works

| TSAI's point | In `stream_v1.py` |
|---|---|
| queue of parts | A JSON-lines file, one part per line: `{"part", "files": [{"name", "url", "bytes", "sha256"}]}`. `make-queue` builds it from T02 R2's file list (#1295, `source_list_v1_files.csv`, one part per Hub file at its pinned revision) or from a folder's `SHA256SUMS` (sample-1pct: one part per shard). The file is read again when the parts in hand are done, so parts can be added while it runs. |
| per-part state and done markers in S3 | `state/<part>.json` (status, attempt, outputs, error) and `done/<part>.json`, in the store: a local folder or `s3://bucket/prefix` (boto3, with credentials from the environment only). |
| idempotent restart | A part with a done marker is skipped. A part without one starts again from the download, and its leftover work folder is cleared. The done marker is written last, after every upload is verified. |
| download N+1 while processing N | One background thread downloads the next part, and checks each file's bytes and sha256, while the stages run on the current one. At most two parts are on local disk. |
| delete raw only after verified upload | Each output is uploaded, then read back from the store: S3's own `ChecksumSHA256` (sent with the upload, read with `head_object`), or the file itself in a local store. The raw files and local outputs are deleted only when every output of the part matches. |
| idle shutdown | When no part is left for `--idle-shutdown` seconds, the run stops, and runs `--on-idle` (for example a shutdown command) if one is given. |
| Team 1's stages | The stages are commands from a JSON file, run in order with `{in}`, `{out}`, `{part}`, `{python}` and `{here}` filled in. `stages_team1_template.json` gives Team 1's per-part commands: `clean_job.py`, `run_f2_v3.py` and `run_shards.py`. |
| AWS | `--dry-run` prints the plan: parts, bytes, stages and store keys. It reads and writes nothing; tested. |

## Rehearsal on sample-1pct (TSAI's zip, sha256 `59fa869f…`, 80 shards)

The rehearsal stage is `check_shard_v1.py`. Team 1's `verify_shards.py` needs the run's pipeline manifest and the
`.docs.parquet` files, and sample-1pct ships neither. For each shard, the stage checks the sha256 values against the
shard's manifest, the `.bin` header and size, the index (int64, from 0 to `token_count`, strictly increasing), and one
EOS at the end of every document and nowhere else. It writes the checked shard and a report as its output.

```bash
python3 -I teams/02-data-b/pipeline/stream_v1.py make-queue --sha256sums <sample-1pct folder> --out queue.jsonl
python3 -I teams/02-data-b/pipeline/stream_v1.py run --queue queue.jsonl \
    --stages teams/02-data-b/pipeline/stages_sample1pct.json --store store --work work --idle-shutdown 0 --poll 0
```

| Run | Result |
|---|---|
| queue | 80 parts, 240 files |
| first run | done 80, failed 0; 4.8 s on one Apple-silicon CPU; 80 done markers; 10,322,352 tokens checked, 0 problems; nothing left in the work folder |
| the same command again | done 0, skipped 80; the store is unchanged |
| killed (SIGKILL) after 30 done markers | 2 work folders left: the part being processed and the one being downloaded |
| the same command again | done 50, skipped 30; 80 done markers; the work folder is empty |
| one real Hub file over https (a 67,566-byte `cadj-commits` file of corpus v1, at its pinned revision) | downloaded, sha256 checked, processed, uploaded and verified |
| `--dry-run` on the queue of #1223 group 1 (Punjabi and Assamese, 19 files) to `s3://…` | the plan printed; nothing read or written |

## Not done here (needs a decision or a run on TSAI's side)

- **Team 1's cross-part stages.** Overlap, H3 and dedup compare parts with one another, so they do not run per part.
  In a stream they run once over the cleaned parts' hashes (the clean job's `text_hash`, #898), or over an incremental
  index. That is Team 1's and TSAI's decision, and the template leaves those stages out.
- **The production stage commands** need a Data A run folder (`cfg/clean.json`, `pipeline_manifest.json`) and the
  pinned tokenizer: TSAI runs them.
- **One part at a time**, plus one download ahead. To go faster, run several instances on separate queues: two
  instances on the same queue could both do one part. That would be wasted work, though not a wrong result, because
  the outputs and markers are the same.
- **S3 uploads of up to 5 GiB** (one PUT). A bigger output is refused with a clear error. A multipart upload's checksum
  is not the file's sha256, so it is not used.
- **An interrupted download restarts from byte 0.**

## Tests

`cd teams/02-data-b/pipeline && python3 test_stream_v1.py`: 14 CPU tests on tiny shards in a temporary folder (no
network, no AWS). They cover:
- every part done, every upload verified, the raw files deleted;
- a second run redoes nothing;
- a run killed during a download resumes;
- a wrong sha256 fails only its part;
- a failing stage keeps the raw files and writes no done marker;
- the next download starts before the current part is done;
- the idle shutdown runs `--on-idle`;
- parts added to the queue while idle are picked up;
- a stage command may hold braces;
- the dry run reads and writes nothing;
- the queue from R2's file list builds the Hub URL at the pin;
- the S3 store, end to end with a stub client that checks `ChecksumSHA256`;
- the shard check finds a missing EOS.

## Files

| File | What |
|---|---|
| `stream_v1.py` | the orchestrator (standard library; boto3 only for an `s3://` store) |
| `check_shard_v1.py` | the rehearsal stage (numpy) |
| `stages_sample1pct.json` | the rehearsal's stage list |
| `stages_team1_template.json` | Team 1's per-part stages, to fill in and run on TSAI's side |
| `test_stream_v1.py` | 14 tests |
