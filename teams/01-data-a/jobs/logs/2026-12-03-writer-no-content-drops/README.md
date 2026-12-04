# Shard writer: keys only, no drops for what a document says about e-mail (evidence)

Branch `g1-w5-writer-no-content-drops`, merged with upstream main `59770483` (4 Dec 2026). That main holds the merged cleaner v1.3 (#1342):
`teams/01-data-a/spec_v1_3/clean.py`, SHA-256 `5136c82d1fdd663fcbe40dea96f7fa641acde2c9b45df4e9107fc5ed22d9a45a`, pinned in `pipeline/clean.json`.
Counts and document IDs only, no text, no address, no key.

## Why

`shards/shard_writer.py` left a document out as `secret` when its text matched an e-mail or a key pattern. The e-mail half is a decision about
content, and content is the cleaner's. It dropped whole documents for addresses the cleaner kept on purpose (role mailboxes, example domains, ssh and
git logins, an organisation's contact address): on sample v0, 3,247 of the 1.41 M documents cleaner v1.2 keeps. Cleaner v1.3 now masks every address
as `<EMAIL>` and every key as `<SECRET>` on every pack, so the e-mail check has nothing left to do.

What this PR does to the writer: the e-mail pattern is gone, and `SECRET` is replaced by `KEY_PATTERN`, the five key patterns (AWS, PEM private key header,
GitHub token, `sk-`, Slack) of the old check. A document that matches one is still left out as `secret`, as a backstop in case a key gets past the cleaner
(Vijay Patil's change, made after TSAI put the PR on hold). The other drops are unchanged: `empty`, `special`, `roundtrip`, `oversize`, `not_in_slice`.

## Input

Four real parts of sample v0 (`week-2/train/`), cleaned by `spec_v1_3/clean.py`, then written by both writers with the real p1536 tokenizer and the
frozen writer arguments (`--vocab-size 131072 --eos-id 130822 --special-start 130725 --tokenizer-sha256 e6b93a93...`):

| Part | Rows | Kept by the cleaner |
|---|---:|---:|
| `math-megamath/part-00000` | 17,647 | 15,099 |
| `en-nemotroncc/part-00001` | 23,043 | 22,195 |
| `code-js-ts/part-00001` | 31,978 | 30,957 |
| `code-python/part-00000` | 55,143 | 53,419 |

The base writer is the one of upstream main `59770483` (e-mail and keys), the branch writer is this branch's (keys only).

## Commands (from the repository root)

```
git worktree add ../writer-base 59770483
python teams/01-data-a/jobs/logs/2026-12-03-writer-no-content-drops/real_part_check.py --base-repo ../writer-base \
    --tokenizer week-3/tokenizer.json --work <an empty folder> --workers 6 \
    --out teams/01-data-a/jobs/logs/2026-12-03-writer-no-content-drops/real_part_check.json \
    week-2/train/math-megamath/part-00000.parquet week-2/train/en-nemotroncc/part-00001.parquet \
    week-2/train/code-js-ts/part-00001.parquet week-2/train/code-python/part-00000.parquet
python -m pytest teams/01-data-a/shards/tests teams/01-data-a/pipeline/tests/test_reconcile_shards.py -q   # tests.txt
python -I teams/01-data-a/jobs/logs/2026-12-03-writer-no-content-drops/writer_left_out_audit.py \
    teams/01-data-a/spec_v1_3/clean.py ../writer-base/teams/01-data-a/shards/shard_writer.py week-3/tokenizer.json \
    teams/01-data-a/jobs/logs/2026-12-03-writer-no-content-drops/writer_left_out_by_pack.json 8 \
    week-2/train/*/*.parquet week-2/heldout/*/*.parquet                                                  # the audit table
```

For each part `real_part_check.py` cleans every document, builds a finished synthetic pipeline run over the kept documents (the shard tests'
`make_run`; dedup and F2 remove nothing), runs the base writer and this branch's writer on it, and compares them.

`writer_left_out_audit.py` cleans every row of sample v0, takes the old writer's `SECRET` pattern from the base writer, and counts (per pack) the kept
documents it would have left out, split into e-mail only, key only and both. The documents that hold a special-token string and the documents that encode
to no tokens come from the same pass.

## Environment

| Item | Value |
|---|---|
| Python | 3.12.15 (`era5` conda env); tokenizers 0.23.3, pyarrow 23.0.1, numpy 2.4.3 |
| Tokenizer | `week-3/tokenizer.json`, sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b` (the frozen p1536) |
| `spec_v1_3/clean.py` | `5136c82d1fdd663fcbe40dea96f7fa641acde2c9b45df4e9107fc5ed22d9a45a` |
| Base writer (`59770483`) | `03fa5e02bfe756485ef7964e33dd321bee95f04e237eed4c43e8d93ded4c4532` |
| This branch's writer | `50f67f8ef533fe0fcb796d88807b48aecc54a4b320881cb646ecb2a7a94301c5` |
| `real_part_check.py` | `b34cb4ccc9ce02482702af1e9cf0590b26ab3cc8e7b3dc894f77bdb1b90e6189` |
| `writer_left_out_audit.py` | `1c9bd3a5e04d0297a3319e0dd4752370f36ecb74377eb1e1f937cf240fdd7a55` |

## Results on four real parts (`real_part_check.json`)

| Part | Docs in shards, base | Docs in shards, branch | Base `secret` | Branch `secret` | Base `special` | Branch `special` |
|---|---:|---:|---:|---:|---:|---:|
| math-megamath-00000 | 15,099 | 15,099 | 0 | 0 | 0 | 0 |
| en-nemotroncc-00001 | 22,195 | 22,195 | 0 | 0 | 0 | 0 |
| code-js-ts-00001 | 30,957 | 30,957 | 0 | 0 | 0 | 0 |
| code-python-00000 | 53,412 | 53,412 | 0 | 0 | 7 | 7 |
| **Total** | 121,663 | 121,663 | 0 | 0 | 7 | 7 |

- With cleaner v1.3 the two writers write the same documents on these four parts: no document is only in one of them, and the token ids of all
  121,663 documents they share are identical (`common_docs_with_different_tokens`: 0 in all four).
- The old check left out 0 of these documents. With cleaner v1.2 on the same four parts it left out 327 as `secret` (math-megamath 49, en-nemotroncc 265,
  code-js-ts 2, code-python 11), measured earlier. The difference is the cleaner, not the writer: v1.3 masks those addresses and keys.
- The 7 `special` documents in code-python are still left out by both writers: the cleaner has no rule for special-token strings, and the writer's
  `special` drop stays as the intended protection.
- The `empty`, `special`, `roundtrip` and `oversize` lists are the same for both writers (`same_empty_special_roundtrip_oversize_lists`: true).
- The branch's quality report has a `secret` key (`branch_report_has_secret_key`: true, the count is 0): the backstop is there and finds nothing.
- The script also checks that what only the branch writes is what the base left out as `secret` and the branch does not
  (`only_in_branch_equals_base_secret_minus_branch_secret`: true) and that the branch's `secret` list is within the base's
  (`branch_secret_is_a_subset_of_base_secret`: true). Both are true trivially here, as all the lists are empty.

## What would reach the writer on all of sample v0 (`writer_left_out_by_pack.json`)

All 86 parts of sample v0 (1,444,766 rows), cleaned by v1.3. The cleaner keeps 1,412,267 documents. How many of them would the old check have left out?

| Packs | Kept docs | Old check dropped, v1.3 | E-mail only | Key only | Both | (v1.2, earlier run) |
|---|---:|---:|---:|---:|---:|---:|
| English (4 packs) | 421,000 | 1 | 1 | 0 | 0 | 2,656 |
| cadj-commits | 75,579 | 4 | 4 | 0 | 0 | 299 |
| cadj-stackexchange | 41,805 | 1 | 1 | 0 | 0 | 48 |
| cadj-notebooks | 15,732 | 0 | 0 | 0 | 0 | 1 |
| code (6 packs) | 469,777 | 0 | 0 | 0 | 0 | 69 |
| math and sci (3 packs) | 47,949 | 0 | 0 | 0 | 0 | 113 |
| Indic (22 packs) | 340,425 | 0 | 0 | 0 | 0 | 61 |
| **Total** | 1,412,267 | **6** | 6 | 0 | 0 | 3,247 |

(The v1.2 column is `writer_left_out_by_pack_cleaner_v1_2.json`, the same pass with cleaner v1.2: 3,222 e-mail only, 24 key only, 1 both.)

- No kept document holds a key pattern after cleaning with v1.3 (key only 0, both 0), so the key backstop would leave out nothing on sample v0.
  That the backstop works is shown by its unit test (`test_key_backstop_leaves_out_credentials_without_matching_email`), not by this run.
- The old check would still leave out 6 documents, all e-mail only (cadj-commits 4, cadj-stackexchange 1, en-fineweb-edu 1). The branch writer writes them with
  the address in them. I looked at the shape of the 6 matches (letters and digits only, no text): 5 are an address with a hyphen and a digit or a colon right
  after it, and 1 has an address glued to the Korean word before it. The e-mail card of v1.3 does not match either (it needs a boundary
  before the address and no hyphen or word character after it), so the cleaner leaves them. 6 of 1,412,267 documents.
- Other counts from the same pass: 9 kept documents hold a special-token string (code-python 8, cadj-notebooks 1) and 4 encode to no tokens (code-cpp 1,
  code-java 1, code-js-ts 2). The writer leaves both groups out.

## Tests

`tests.txt`: the shard tests and the reconcile tests (command above), 288 passed. The tests that changed with this PR are in `test_shard_writer.py`
(an empty doc is still left out; `test_key_backstop_leaves_out_credentials_without_matching_email`; a doc with an address is written and decodes back
to its text) and in `test_run_shards.py` (a part of empty texts is `all_left_out`; `test_a_part_whose_texts_hold_addresses_is_written_whole`).
Addresses and keys in the tests are built at run time, so no address or key sits in the repository.

## What this does not show

- Four parts for the before-and-after, not the whole sample, and train parts only. A heldout part (sliced or not) is covered by the existing slice tests,
  not here. The audit table covers all 86 parts.
- The key backstop is not exercised by real documents: no kept document of sample v0 holds a key after v1.3. Its unit test builds the keys at run time.
- None of the four parts holds a document that encodes to no tokens, so the `empty` drop is checked by its unit test only.
- The run is synthetic around real documents: provenance, dedup and F2 are the shard tests' stand-ins and remove nothing.
- Special-token strings are not handled by the cleaner. They stay a writer drop (`special`), a few documents in a corpus-sized run.

## Files

`README.md`, `tests.txt`, `real_part_check.py`, `real_part_check.json` (doc IDs and counts, 3 KB), `writer_left_out_audit.py`,
`writer_left_out_by_pack.json` (counts per pack, v1.3), `writer_left_out_by_pack_cleaner_v1_2.json` (the same with cleaner v1.2, for comparison).
