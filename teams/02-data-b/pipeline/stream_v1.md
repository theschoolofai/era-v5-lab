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
| queue of parts | A JSON-lines file, one part per line: `{"part", "worker", "files": [{"name", "url", "bytes", "sha256"}]}` (`worker`: the part's worker class, T02 R9). `make-queue` builds it from T02 R2's file list (#1295, `source_list_v1_files.csv`, one part per Hub file at its pinned revision) or from a folder's `SHA256SUMS` (sample-1pct: one part per shard). The file is read again when the parts in hand are done, so parts can be added while it runs (each part once: a part id that appears twice stops the run). |
| per-part state and done markers in S3 | `state/<part>.json` (status, attempt, outputs, error) and `done/<part>.json`, in the store: a local folder or `s3://bucket/prefix` (boto3, with credentials from the environment only). |
| idempotent restart | A part with a done marker is skipped. A part without one starts again from the download, and its leftover stage outputs are cleared; its `raw/` folder is kept, so a partial download resumes. The done marker is written last, after every upload is verified. |
| download N+1 while processing N | One background thread downloads the next part, and checks each file's bytes and sha256, while the stages run on the current one. At most two parts are on local disk. |
| delete raw only after verified upload | Each output is uploaded, then read back from the store: S3's own `ChecksumSHA256` (sent with the upload, read with `head_object`), or the file itself in a local store. The raw files and local outputs are deleted when every output of the part matches, and when the part is given up (T02 R9). Only the outputs on the stages file's `upload` list are uploaded (T02 R9). |
| idle shutdown | When no part is left for `--idle-shutdown` seconds, the run stops, and runs `--on-idle` (for example a shutdown command) if one is given. |
| Team 1's stages | The stages are commands from a JSON file, run in order with `{in}`, `{out}`, `{part}`, `{python}` and `{here}` filled in. `stages_team1_template.json` gives Team 1's per-part commands: `clean_job.py`, `f2_part.py` (fingerprint set v3.2, `6d579bdf`; the shards stage's provenance refuses `run_f2_v3.py`'s set v3) and `run_shards.py`. |
| AWS | `--dry-run` prints the plan: parts, bytes, stages and store keys. It reads and writes nothing; tested. |

## Rehearsal on sample-1pct (TSAI's zip, sha256 `59fa869f…`, 80 shards)

The rehearsal stage is `check_shard_v1.py`. Team 1's `verify_shards.py` needs the run's pipeline manifest and the
`.docs.parquet` files, and sample-1pct ships neither. For each shard, the stage checks the sha256 values against the
shard's manifest, the `.bin` header and size, the index (int64, from 0 to `token_count`, strictly increasing), and one
EOS at the end of every document and nowhere else. It writes the checked shard and a report as its output.

```bash
# since T02 R9: once per worker class (sample-1pct holds tsai-only packs too: code-*, en-dclm, en-nemotroncc*)
for c in shared:shared tsai-only:private; do
  python3 -I teams/02-data-b/pipeline/stream_v1.py make-queue --sha256sums <sample-1pct folder> \
      --worker-class ${c%%:*} --out queue-${c%%:*}.jsonl
  python3 -I teams/02-data-b/pipeline/stream_v1.py run --queue queue-${c%%:*}.jsonl --worker-class ${c%%:*} \
      --stages teams/02-data-b/pipeline/stages_sample1pct.json --store store/corpus/${c##*:} --work work-${c%%:*} \
      --idle-shutdown 0 --poll 0
done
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

This rehearsal ran before T02 R9. Since R9, `stages_sample1pct.json` uploads only the check report (`*.check.json`):
the check stage copies the shard to its output, and those copies have the downloaded files' sha256, which the upload
refuses.

## Not done here (needs a decision or a run on TSAI's side)

- **Team 1's cross-part stages.** Overlap, H3 and dedup compare parts with one another, so they do not run per part.
  In a stream they run once over the cleaned parts' hashes (the clean job's `text_hash`, #898), or over an incremental
  index. That is Team 1's and TSAI's decision, and the template leaves those stages out.
- **The production stage commands** need a Data A run folder (`cfg/clean.json`, `pipeline_manifest.json`) and the
  pinned tokenizer: TSAI runs them.
- **One part at a time**, plus one download ahead, in each worker. To go faster, run several workers on the same queue
  and store, each with its own `--worker-id`: the part claims (below) keep them from doing the same part.
- **S3 uploads of up to 5 GiB** (one PUT). A bigger output is refused with a clear error. A multipart upload's checksum
  is not the file's sha256, so it is not used.

## Download retries with HTTP Range resume (TSAI's condition 3 on #1297)

The largest raw file is 26.66 GB, so a download that fails must continue where it stopped.
- **Resume.** An http(s) file is fetched with `fetch_resumable(url, dest, expected_bytes)`. If `dest` already holds
  part of the file, the request is `Range: bytes=<size>-` and the answer is appended (206). If the server ignores
  Range (200), the file is written again from byte 0. A 206 whose `Content-Range` does not start at the asked byte, or
  a 416 for a partial file, restarts the file. A local path is copied as before.
- **Retries.** A network error (reset, timeout, `URLError`, a short body), a 5xx or a 429 is retried after a wait that
  doubles from 2 s up to 60 s, from the bytes already on disk. A 4xx other than 416 and 429 (a 404, for example) fails
  at once. `--download-attempts N` (default 8) counts only consecutive tries that added no bytes: a try that wrote
  bytes resets the count, so a big file over a poor link still finishes. A full disk or a permission error is not
  retried.
- **Restart of the process.** The part's `raw/` folder is kept when the part starts again (a file in it that is not one
  of the part's files is deleted), so after a SIGKILL during a
  download the next run continues from the bytes on disk. A raw file that is already complete with the right sha256 is
  not fetched again. After a resume, the bytes and sha256 are checked as before. If the check fails after a resumed
  download, the file is deleted and fetched once more from byte 0 before the error is raised, because a resumed file
  can join two versions of the file at the server.
- **Bound of the loop.** Each try ends with an error, a short body or success. A try that leaves more bytes on disk
  than the one before resets the count. When a server ignores Range, each try starts at byte 0, so the count resets only
  if a try gets further than the last: a file that always drops at the same place fails after `--download-attempts`
  tries, and one whose drop point moves later keeps going until it is whole.
- **One failed download does not fail the run.** A part whose download still fails is marked failed and the run goes on
  with the next parts. `--part-retries N` (default 2) puts a part whose download failed back, to be tried again after
  the other parts, up to N more times in the same run; then it counts as failed. A part whose stage or upload fails is
  counted failed at once and is not tried again in the run (a stage that fails will fail again). The counts are
  `done`, `failed` (after the last try), `skipped` (already done) and `claimed_elsewhere`.

## Part claiming (TSAI's condition 4 on #1297)

Two workers on the same queue and store do not process the same part, as long as each worker's claim stays live (the
TTL and heartbeat rules below). If a claim does lapse, the worker that lost it stops at its next renewal, so the part
is never finished twice, though the work done up to then is wasted.
- **Claim.** Before a part is downloaded, the worker puts `claims/<part>.json` with a conditional put that fails if
  the key exists (`If-None-Match: *` on S3; a hard link on a local store). A part with a done marker is skipped before
  any claim.
- **The claim object:** `{"part", "worker", "run" (a random id of the process), "at" (UTC), "expires" (epoch seconds),
  "status": "claimed" | "released"}`.
- **Taking over.** If the claim exists, it is taken only when its status is `released`, or `expires` has passed, or it
  is this worker's own id (a restarted worker). The takeover is a put that carries the claim's etag (`If-Match`), so
  when two workers try at once, only one wins. Taking over a claim of the worker's own id that has not expired is
  logged as a warning: it is a restart of this worker, or a second process with the same id. Otherwise the part is
  "claimed elsewhere": it is skipped in this pass, it is not counted as failed, nothing is written for it, and it is
  looked at again in the next pass (the done marker or the claim's expiry decides).
- **Renewal.** The claim is renewed (a put with its own etag and a new `expires`) after the download, when the loop
  picks the part up (a downloaded part can wait behind the one being processed), after the stages (just before the
  upload), and once more right before the done marker is written. A done marker must stay after the last renewal. If a
  renewal fails, another worker took the part because the claim had run out: this worker stops on that part, writes no
  done marker, deletes the part's local folder and logs it. (If the outputs were already uploaded, they stay in the
  store: they are the same bytes the other worker will write.) The upload also stops before each file if the claim is
  no longer held. A put that was refused or failed is not taken to mean "lost" at once: the put may have applied while
  its answer was lost. The claim is read, and if its worker, run and status are ours, the put is tried once more with the
  etag read. A claim with our worker id but another run is not ours. The etag of our own write is kept from the store's
  answer (S3's `ETag`, or the sha256 of the bytes on a local store), and the claim is read back only when the store
  gives none.
- **Heartbeat.** A background thread also renews every claim this worker holds, every ttl/4 seconds, with one lock per
  part (the same lock is taken when a part is forgotten) so its renewals and the loop's do not race. It stops when the
  run ends. A part that is done is no longer renewed. So the TTL does not have to cover the longest phase (the download of the 26.66 GB file): it has to cover a
  gap in the heartbeat, which is a store outage of up to about three quarters of the TTL. A process that hangs
  without exiting (a stage that never ends) keeps its claim; kill it. Stuck S3 calls are bounded: `S3Store` makes a
  separate client for the claim calls, with `connect_timeout` 5 s, `read_timeout` 15 s and 3 attempts in all (`max_attempts` 2 retries), so a stuck claim call ends within about a minute (an injected
  client is used for both), so one stuck claim call ends in seconds and does not stall the heartbeat.
- **End.** A part whose download fails for the last time, or whose stage or upload fails, has its claim released, so
  another worker can try it. A part that is done keeps its claim, and its done marker is what skips it.
- **Flags.** `--worker-id`, `--claim-ttl` (seconds, default 240, must be more than 0).
- **Worker ids.** Use one `--work` folder per worker. Without `--worker-id`, the id is a random id made once and kept
  in `<work>/.worker-id`, so a worker that is killed and restarted with the same command takes back its own claims at
  once. Two live workers must not share an id or a work folder. If a worker is replaced on another machine or folder
  (a preempted instance), give each slot a stable `--worker-id` in the launcher. Never bake a `--work` folder with its
  `.worker-id` into a machine or container image (every copy would share one id); otherwise pass `--worker-id` per slot; with a new id, the parts the dead
  worker held wait for its claims to expire, at most `--claim-ttl` seconds after its last heartbeat.
- **Idle shutdown with parts held by others.** When the run stops idle, it logs each part that is not done and is held
  by another worker, with the claim's expiry, and the summary line shows the count and the first expiry. These parts
  are `claimed_elsewhere`; so done + failed + skipped + claimed_elsewhere does not exceed the queue. A dead worker's
  parts are taken over only by a worker that is still running when the claim expires, so `--idle-shutdown` should be
  longer than `--claim-ttl`. That is needed, but it is not enough: if the last holder dies late in a survivor's idle
  window, the survivor stops with that part still held. The part is then listed in the summary ("claimed by another
  worker N", with the claim's expiry), and a worker must be run again. The command line prints a warning, not an error,
  when `--idle-shutdown` is not longer than `--claim-ttl` (the defaults, 300 s and 240 s, do not give the warning).
- **IAM permissions for the worker's role** on the bucket and prefix: `s3:PutObject` (conditional writes use it),
  `s3:GetObject`, and `s3:ListBucket`. Without `s3:ListBucket`, a read or HEAD of a missing key answers 403, not 404,
  and the worker cannot tell "no claim" from "no access". No keys go in the code or the arguments.
- **boto3.** The conditional writes need `IfMatch` and `IfNoneMatch` on `PutObject`: botocore >= 1.35.69. `S3Store`
  checks the client's model at start and stops with a clear error if they are missing.
- **Errors.** An error from the claim step itself (a 503 or a 403 on the claim put, for example) writes no state. The
  part is asked for again on the next pass; after 3 passes it counts as failed (`FAILED to claim <part>` is logged), so
  a run in which every claim fails exits with 1. A store without `get_json_etag`, `put_json_if_absent` and
  `replace_json_if` is refused at the start with a `TypeError`.
- `--dry-run` prints, for each part, the claim it would make: `claims/<part>.json` with `If-None-Match`.

## Store guard (T02 R9, TSAI's review of 4 Dec)

TSAI found two ways for data to reach the wrong place. Both are refused now, and tested in both directions.
- **A tsai-only source on a shared store.** `make-queue` tags every queue line with its worker class (`"worker":
  "shared"` or `"tsai-only"`), from the `worker` column of `source_list_v1.csv` (next to the file list, or
  `--sources`). A pack that is not in the source list, or a worker value that is neither, is refused. A
  `--sha256sums` queue needs `--worker-class` and holds only that class's shards (a shard's class is its pack's in the
  source list; the others are counted as left out), so sample-1pct is queued once per class. `run` needs `--worker-class shared|tsai-only`
  and a store whose key prefix (after the bucket) contains exactly one of `/corpus/shared/` (shared) and
  `/corpus/private/` (tsai-only); an S3 prefix with an empty, `.` or `..` segment is refused, and a local folder is
  resolved first (symlinks, `..`). Before the store is opened, and before `--dry-run` prints anything, the run is
  refused (exit 2, `refused: …` on stderr) if the store is not the class's, if any queue line has another class or
  none (a queue made before R9), or if a line's pack has another class in the repository's `source_list_v1.csv` (a
  queue tag edited by hand, or made with another `--sources`). Part ids must be file names and appear once. The queue
  is checked again each time the loop reads it, so a line added later stops the run before that part is claimed; the
  claims the run holds then are released, and the run exits 2 without running `--on-idle`. TSAI's case: `make-queue
  --pack code-go` writes 24 parts with `worker class: tsai-only 24`, and `run --store s3://…/corpus/shared/
  --worker-class shared`, with or without `--dry-run`, is refused.
- **Raw bytes in the store.** The stages file has an `upload` list and a `skip` list of file-name patterns: a fixed
  name, or `*` and a fixed ending. A stages file without `upload` is refused, and so is a pattern that matches any
  name (`*`, `*.*`) or holds a space. Of the last stage's output, the files that match `upload` are uploaded (to
  `out/<part>/<relative path>`); the files that match only `skip` are left out (listed in the log and in the part's
  state, `left_out`); any other file, a symlink, or anything that is not a regular file fails the part before anything
  is uploaded, so a list that misses an output shows up at once instead of losing the file. Before anything is
  uploaded, every file to upload is checked against the sha256 of the part's downloaded files (from the queue, or, for
  a source that publishes none, such as HPLT, computed right after the download, before any stage runs): if one is
  the same, the part fails and nothing of it is uploaded.
  - Team 1 template: `upload` is what `run_shards.py` writes in streaming mode: the shard files (`*.bin`,
    `*.idx.npy`, `*.docs.parquet`), the JSON files (shard manifest, quality report, part manifest,
    `cleaning_pipeline.json`, `shards_summary.json`), and the MinHash signature files that R2's global dedup reads
    (`*.sig.npy`, `*.csig.npy`, `*.docs.npz`, `*.code.npy`, `*.wsh.npy`, `*.numd.npy`, from `part_signature.py`).
    `skip`: `*.dump.md`, a readable dump of documents (Team 1 and TSAI may move it to `upload`). A test checks the
    list against Team 1's streamed part of record (`jobs/2026-12-04-corpus-v1-stream-v13`).
  - sample-1pct rehearsal: the check stage copies the shard to its output, so only the check report is uploaded
    (`*.check.json`), and the copies are on `skip`.
  - TSAI's case, a stage that copies its input: with `*.bin, *.json` the raw `rawfile.txt` is on neither list (the
    part fails, nothing is uploaded); with `*.txt` it is on the list but has the download's sha256 (refused, nothing
    is uploaded).
- **The raw files of a part given up are deleted.** When a part counts as failed for good (a stage or upload error,
  the last download try, or the claim step failing 3 times), its raw files and stage outputs are deleted; its stage
  logs (`<NN>-<stage>.log`, which the error names) stay. While a failed download may still be retried in the run, its
  `raw/` is kept, so the retry resumes with a Range request. A part that has a done marker (from any worker) has its
  local folder deleted when the run comes to it.

What the guard does not do: it trusts the `worker` column of the repository's source list and the store prefix; if
`stream_v1.py` runs without the repository's `supply/source_list_v1.csv` next to its folder (a warning is logged), or a
part id is of neither form (`<pack>--<file>`, `<pack>-<split>-<6 digits>`), only the queue tag is checked; the
bucket's own access rules (who may write `/corpus/private/`) are on TSAI's side. A stage that changes the raw bytes in
any way (compresses or re-encodes them) is not caught by the sha256 check; the upload list is what keeps such files
out, so it should name only the stage's real output types.

## Tests

`cd teams/02-data-b/pipeline && python3 test_stream_v1.py`: 173 CPU tests on tiny shards in a temporary
folder (no network except a server on 127.0.0.1, no AWS). They cover:
- every part done, every upload verified, the raw files deleted;
- a second run redoes nothing;
- a run killed during a download resumes;
- a wrong sha256 fails only its part;
- a failing stage writes no done marker, is not tried again and has its raw files and outputs deleted (its log
  stays);
- the next download starts before the current part is done;
- the idle shutdown runs `--on-idle`;
- parts added to the queue while idle are picked up;
- a stage command may hold braces;
- the dry run reads and writes nothing;
- the queue from R2's file list builds the Hub URL at the pin;
- the S3 store, end to end with a stub client that checks `ChecksumSHA256`;
- the shard check finds a missing EOS;
- downloads against a local http server with injected faults: a dropped connection and the resume with the right Range
  offsets (byte-identical file, no byte sent twice), a server that ignores Range, 503 and 429, a 404 that fails at once,
  the no-progress limit, progress resetting the count, a 416, a wrong `Content-Range`, a sha256 mismatch after a resume
  (one fetch from zero), a restart from a partial raw file, a complete raw file not fetched again;
- one failing download in a run: the other parts finish, `--part-retries` retries it after them, and it ends failed or done;
- claims on a local store and on the S3 stub client (which honours `If-None-Match` and `If-Match` with ETags): create
  twice, a stale etag, racing writers (one wins), a live, expired, released and own claim, renewal, a lost claim stops
  the part without a done marker, release on the last failure;
- two workers in two threads on one queue and one store (local, and the S3 stub): every part is processed once and has
  a done marker;
- the worker id kept in the work folder: a killed worker restarted with the same command (no `--worker-id`) takes back
  its claim and finishes every part; the heartbeat keeps a claim live through a stage longer than the TTL, and does not
  race the loop's renewals; a claim lost during the download, the stages or after the upload removes the local files;
  the idle exit lists the parts held by others; the counts never exceed the queue; an error in the claim step writes no
  state and counts as failed after 3 passes; a stale file in `raw/` is not uploaded; `forget()` waits for a renewal in
  progress; a renewal whose answer was lost, and one whose read-back failed, is not reported as lost, while a claim of
  another run with the same worker id is; the upload stops when the claim is lost; the S3 stub's 409 retry, a replace of
  a missing key, the botocore check and the separate claims client; a network read error of any kind (SSL, `ENETRESET`)
  is retried with the right Range;
- T02 R9: make-queue tags each part with its pack's worker class and refuses an unknown pack or class; a tsai-only
  queue is refused on a shared store and a shared queue on a private one (run, dry run, the command line), and so is a
  mixed queue, a queue line without a class, a store with neither or both class folders, and a worker class that is not
  the store's; each class runs on its own store; a tsai-only line added while the run goes on stops it before that part
  is claimed, and the claims held then are released; a queue tag that disagrees with the repository's source list is
  refused (both id forms); part ids must be file names and unique; S3 prefixes are read after the bucket, with no
  empty, `.` or `..` segment, and local ones resolved (symlink, `..`, relative); on the real file lists, every pack
  has a class and `--pack code-go` gives 24 tsai-only parts, refused on a shared store; only the outputs on the
  upload list are uploaded, those on the skip list are recorded in `left_out`, and an output on neither list, or a
  symlink, fails the part with nothing uploaded; a copy of the input is refused by its sha256 even under an allowed
  name; a file with no published sha256 is hashed before the stages run; bad lists are refused; the two stages files
  have valid lists; a `--sha256sums` queue holds only its class's shards (real pack ids) and each class runs on its
  own store; the Team 1 template uploads every file of Team 1's streamed part of record and the MinHash
  files; a failed download's raw file is kept for its retries and deleted when the part is given up, also after
  failed claims; a part done elsewhere loses its leftover raw files.

## Files

| File | What |
|---|---|
| `stream_v1.py` | the orchestrator (standard library; boto3 only for an `s3://` store) |
| `check_shard_v1.py` | the rehearsal stage (numpy) |
| `stages_sample1pct.json` | the rehearsal's stage list and upload list |
| `stages_team1_template.json` | Team 1's per-part stages and upload list, to fill in and run on TSAI's side |
| `test_stream_v1.py` | 173 tests |
