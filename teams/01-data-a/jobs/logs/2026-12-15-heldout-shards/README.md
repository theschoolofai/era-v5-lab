# T01 for T05: the held-out set as validation shards with the dictionary's encoder (15 Dec 2026)

#2047: on a dictionary run the trainer encodes the held-out text with `tokenizer.json`, not with the encoder that writes the
training shards. Team 5 (part 2) asked Team 1 for `heldout_v1` written as shards with the final dictionary's unit encoder.
`shards/shard_writer.py` cannot take that file: it writes one part of a pipeline run and checks it back through the run's
`pipeline_manifest.json` (`provenance.load` refuses any other input). This adds a writer for a fixed held-out set that reuses
the writer's dictionary mode.

## What changed, against main `e4eb028a`

- `teams/01-data-a/shards/heldout_shards.py` (new):
  - reads a `.jsonl` of `{"id", "text"}` in one pyarrow pass. The file's sha256 must be `--input-sha256`. Each line must have
    exactly those two fields, both strings, and an id may not be empty or repeated;
  - encodes with `shard_writer.py`'s dictionary mode: `UnitTokenizer` over the dictionary's tables (with its golden-id check at
    start), the p1536 normalizer inside the dictionary, and the pinned byte table to decode;
  - writes every document, in file order, or nothing. A document that `shard_writer.py` would leave out (key-like string, empty,
    over `--max-doc-bytes` or `--tokens`, a special id inside, ids that are not the normalized text) stops the run. The message
    names each such document by id and reason. A held-out set is fixed, so it is never changed quietly;
  - output: `<set>-validation-<n>.{bin,idx.npy,docs.parquet,json}` in `shard_writer.py`'s layout, and `heldout_manifests.json`,
    the manifest list in the format of Team 9's shard contract (`val_bpb/shard_contract.py`, `--manifest-list`);
  - each manifest has `capability_lane` and `language`, from `--lane` and `--language` (default `heldout` and `mixed`). Team 6's
    `read_shards` (`dataio/mixture/shards.py`), which the trainer's `--heldout-shards` (#2093) reads through, refuses a manifest
    without them (Team 5's check on #2107); so does Team 9's `val_bpb.py --shards` (`check_lanes`: for a pack outside the pack
    table, one lane on every shard). `heldout` is not one of the six training lanes (`pack_table.LANES`), so a mix that selects
    by lane never takes the held-out set;
  - prints the wall time of each stage to stderr at the end (the stage table below).
- `teams/01-data-a/shards/tests/test_heldout_shards.py` (new): 29 tests on the stand-in dictionary, byte table and encoder of
  `shards/tests/dictionary_stand_in.py`. The main test runs with and without `--rt-check`; the shards are read through both
  Team 9's shard contract and Team 6's `read_shards`.
- No existing file changes.

## What the shards hold (Team 5's list on #2047)

| Asked | In the shards |
|---|---|
| `heldout_v1.jsonl` with the dictionary's unit encoder | `UnitTokenizer` (KE2's `supertok_enc serve unit`) over `--dictionary`; manifest `dictionary_sha256`, `encoder_sha256`, `tokenizer_sha256` (the p1536 file inside the dictionary, as the writer records it) |
| each document's `id` as `doc_id` in `sample_metadata` | `docs.parquet`: `doc_id` (the input's `id`) and `input_row` (its line, from 0), in file order |
| the manifest records the input file's sha256 | `heldout_input` (file name), `heldout_input_sha256`, `heldout_docs` (documents in the whole set) |
| `n_bytes`, `n_raw_bytes` | per document: `n_bytes` (UTF-8 bytes of the normalized text, which its ids decode to) and `n_raw_bytes` (the text as stored); also `n_tokens` (EOS included) and `n_chars` |
| EOS at the end of each document | `--eos-id` after each document; no other special or reserved id inside one |
| header slots 3-10 hold `dictionary_sha256` | yes, written before `payload_sha256` is taken |
| (Team 5's check on #2107) `capability_lane`, `language`, which Team 6's `read_shards` needs | `--lane`, `--language`; default `heldout`, `mixed` |

## Runs

| What | Result | Time |
|---|---|---|
| the new tests ([`run.txt`](run.txt)) | 29 passed | 7.52 s |
| the new tests with the writer's dictionary-mode, encoder-client, byte-table and writer tests ([`tests.txt`](tests.txt)) | 201 passed | 113.28 s |
| 13 deliberate breaks of the script, one at a time ([`mutations.txt`](mutations.txt), [`scripts/mutations.py`](scripts/mutations.py)) | the tests fail on each of the 13 | 6.2 to 8.4 s each |
| `heldout_shards.py` on the real `heldout_v1.jsonl`, stand-in dictionary and encoder, `--rt-check`, twice from a cold start ([`e2e_run.log`](e2e_run.log), [`scripts/e2e.sh`](scripts/e2e.sh), [`scripts/stand_in.py`](scripts/stand_in.py)) | exit 0; 1,059 docs in 1 shard, 3,776,610 tokens; the same 5 files both runs | 3.92 s and 4.18 s |
| the normalizer once a document against once on all texts joined, 15 rounds ([`normalize_timing.txt`](normalize_timing.txt), [`scripts/normalize_timing.py`](scripts/normalize_timing.py)) | the same result; one call is no faster (Speed below) | |

- The 13 breaks: no key-like check; no special-id check; no byte-for-byte compare; the encoder's byte count or its flag
  ignored; a document that would be left out dropped rather than stopping the run; no input sha256 check; no repeated-id
  check; the EOS left off; input rows out of order; no `heldout_input_sha256`; no `dictionary_sha256` in the header; no
  `capability_lane` or `language` in the manifest.
- The end-to-end check ([`scripts/stand_in.py`](scripts/stand_in.py) `check`) reads the shards through Team 9's shard
  contract: the pinned manifest list, the binding to the dictionary and encoder, and the structure. It loads them through Team
  6's `read_shards` (verify `full`: the pins, each `.bin` sha256, the index, each EOS) and `doc_tables`. It also checks that
  every line of the file is in the shards once, in file order, that each document's `n_bytes` is the bytes of its ids in the
  byte table (what Team 9's `ShardWindows` requires), and the manifest's input sha256 and document count.
- No document of `heldout_v1` stops the run: none has a key-like string, and every one round-trips, by the script's own
  compare and by the encoder's check (`--rt-check`, as in the production command).
- The stand-in gives every byte of this text its own id: 3,776,610 tokens = 3,775,551 text bytes + 1,059 EOS. So this run
  checks reading, order, layout and manifests at full size, not ids that span several bytes; the tests cover those (the
  stand-in's word rows such as ` w1`, and the `<EMAIL>` placeholder). The ids are not production ids.
- `tests.txt` runs the new tests with the tests of the code they reuse (the writer, its dictionary mode, the encoder client and
  the byte table). The other shard tests are not run: no existing file changes.

The runs were on one laptop, CPU, Python 3.12.10 (pytest 9.1.1, numpy 2.4.3, pyarrow 23.0.1, tokenizers 0.23.1). Nothing was
downloaded.

## Speed

- 1,059 documents, 3.8 MB of text: about 4 s a run (`real`), of which 2.4 to 2.6 s are the script's stages and the rest is
  Python's start and imports. The encode stage is the stand-in encoder, a Python script; the real encoder is Rust.
- Stage table, from the script's own timer ([`e2e_run.log`](e2e_run.log)):

  | Stage | Run 1 | Run 2 |
  |---|---|---|
  | read (argument checks, input sha256, the `.jsonl` in one pyarrow pass) | 0.45 s | 0.51 s |
  | dictionary (dictionary, byte table, tokenizer) | 0.00 s | 0.00 s |
  | pre-checks (key-like, empty, oversize) | 0.22 s | 0.27 s |
  | encode (the encoder's start and golden-id check, one batch, the replies into arrays) | 1.47 s | 1.19 s |
  | normalize | 0.16 s | 0.11 s |
  | checks (empty, special, oversize, round trip) | 0.14 s | 0.17 s |
  | write (shard, index, metadata, manifests) | 0.12 s | 0.11 s |
  | total | 2.57 s | 2.37 s |
  | `real` (with Python's start and imports) | 3.92 s | 4.18 s |

- Every check runs once on whole arrays: the special-id check with `np.isin` on all ids, the round trip as one byte table
  decode of all ids against all normalized text, and the key-like check as one regex pass over the texts joined by newlines.
  Each finding is mapped back to its document with `np.searchsorted`.
- **No Python loops over tokens or pairs:** yes. **Over documents:** two passes, and no more.
  - The encoder client (`supertok_serve`, on main) returns one reply per document, so `unpack()` reads them into arrays once.
  - The p1536 normalizer (`tokenizers`) takes one string at a time. One call on all texts joined by NUL gives the same result
    but is no faster ([`normalize_timing.txt`](normalize_timing.txt)): with p1536's normalizer, median 0.261 s a document at a
    time against 0.323 s in one call (best 0.199 s against 0.292 s); with the stand-in's NFC, 0.117 s against 0.137 s. So the
    call per document stays.
  - The other loops are over the five stop reasons, the two names `--lane` and `--language`, or shards.
- **Static audit** ([`grep_audit.txt`](grep_audit.txt), [`scripts/grep_audit.sh`](scripts/grep_audit.sh)): no torch, no
  host-device sync calls. The `.tolist()` and `nonzero` hits are numpy on the CPU: document numbers for the stop message.
- **CUDA sync check:** TODO on CUDA (nothing here runs on a GPU).

## Commands

From the repository root:

    python3 -m pytest teams/01-data-a/shards/tests/test_heldout_shards.py -q -rfs --durations=5 -p no:cacheprovider
    python3 teams/01-data-a/jobs/logs/2026-12-15-heldout-shards/scripts/mutations.py
    teams/01-data-a/jobs/logs/2026-12-15-heldout-shards/scripts/grep_audit.sh
    python3 teams/01-data-a/jobs/logs/2026-12-15-heldout-shards/scripts/normalize_timing.py
    teams/01-data-a/jobs/logs/2026-12-15-heldout-shards/scripts/e2e.sh out/heldout-e2e teams/05-architecture/heldout_v1/data/heldout_v1.jsonl 21c6e4b2df8dae9d69e254f4a00fc934d2a3c70f0675065a03724299d94312bb 2>&1 | tee teams/01-data-a/jobs/logs/2026-12-15-heldout-shards/e2e_run.log

`e2e_run.log` shows each command exactly as it was run. `out/heldout-e2e` is a work folder that `e2e.sh` empties and refills.

The run with the final dictionary, on a host with the worker bundle's dictionary, byte table and encoder
(`pipeline/WORKER_README_top1m.md`), with the values of the shards stage in `teams/02-data-b/pipeline/stages_top1m.json`:

    python3 -I teams/01-data-a/shards/heldout_shards.py \
        --input teams/05-architecture/heldout_v1/data/heldout_v1.jsonl \
        --input-sha256 21c6e4b2df8dae9d69e254f4a00fc934d2a3c70f0675065a03724299d94312bb \
        --dictionary <DICT_DIR> --encoder <ENCODER_BINARY> --threads <THREADS> \
        --byte-table <BYTE_TABLE_DIR> --byte-table-sha256 <BYTE_TABLE_SHA256> \
        --vocab-size 1287967 --eos-id 130822 \
        --tokenizer-sha256 12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584 \
        --special-start 130725 --special-end 131072 --rt-check \
        --script-commit <the commit the bundle was built from> --out <new folder>

The bundle has no `.git`, so `--script-commit` names the commit (each manifest's `created_by`), as for `stream_v1.py`. In a
git checkout with no uncommitted changes to tracked files, leave it out: the checkout's HEAD is used.

## Commit 3 (16 Dec): the commit each shard names, and `--tokens` within 2^26

Each manifest's `created_by` came from `git rev-parse HEAD` with its exit code unread, so outside a git checkout (an unpacked
worker bundle) it was `""`, and the shard auditors fail a shard without a full commit hash (the review of #2227, which makes
`check_dictionary_shard.py` audit these shards). `--tokens` took any value from 2, while the auditors fail a shard of more
than 2^26 tokens and more than one document.

- `--script-commit <40 hex>` is `created_by`; without it, the checkout's HEAD, refused when a tracked file has changes that are
  not committed (`script_commit_of`, as `stream_v1.py`'s). Without either, the run stops before it reads the set.
- `--tokens` is 2 to 2^26; the default stays 2^26. A shard written from a git checkout is the same as before.
- The tests' `argv()` gives `--script-commit`, so they do not depend on the checkout's git state; 7 new cases.

| Run (copies of `1fc069a0` without `.git`) | `1fc069a0` | commit 3 |
|---|---|---|
| `test_heldout_shards.py` ([`tests.txt`](tests.txt)) | 35 failed, 1 passed (no `--script-commit`) | 36 passed |
| with #2227's auditor: its held-out tests and the dictionary auditor tests | | 92 passed |
| `heldout_v1.jsonl`, stand-in, no `--script-commit` ([`e2e_commit3.log`](e2e_commit3.log)) | exit 0, `created_by: ""` | exit 1 before it reads the set, naming `--script-commit` |
| the same with `--script-commit`, twice | | exit 0, 3.48 s and 3.23 s (script stages 2.13 s, 1.89 s); `created_by` the commit; `stand_in.py check` and #2227's auditor pass (42 PASS, 0 FAIL; set 4 PASS) |

## Not covered

- The run with the final dictionary and encoder is smitasasindran's (16 Dec, #2107's comment and #2216's
  `evidence/14b-heldout-v1.txt`), from a git checkout. The stand-in's normalizer is NFC only; the real run applies the
  dictionary's own p1536 normalizer, and the round-trip check covers it.
- `audit/check_shard.py` and `shards/verify_shards.py` check a pipeline run's shards: its cleaning record, quality report and
  pack fields, which a held-out set does not have. These shards are checked against Team 9's shard contract and Team 6's
  `read_shards` instead.
- The trainer's reader (`--heldout-shards`, #2093) is Team 5's.
- The CUDA sync check (TODO on CUDA).
