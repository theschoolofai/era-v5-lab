# Shard writer: no drops for what a document says (evidence)

> These measurements come from the initial draft with the full content check removed.
> The current draft restores the key-only backstop and records matches as secret.
> The earlier shard counts describe that historical run. PR #1276 remains on hold
> for the all-pack cleaner pin, unknown-pack rejection, six pack registrations and
> TSAI's email policy ruling.

Branch `g1-w5-writer-no-content-drops`, base `0bcb6764` (upstream main, 2 Dec 2026).

## Why

`shards/shard_writer.py` left a document out as `secret` when its text matched an e-mail or key pattern. That is a
decision about content, and content is the cleaner's. It dropped whole documents for addresses the cleaner keeps on purpose
(role mailboxes, `test.com` and `email.com` addresses, ssh and git logins, an organisation's contact address). On sample v0 the
writer dropped 3,479 of 1.41 M cleaned documents this way; in the corpus-v1 first-training run, 6,005 of 4.07 M.
The change removes only that check. The other drops stay: `empty` (nothing to train on), `special` (a special-token id cannot
go into a shard), `roundtrip`, `oversize` and `not_in_slice`. Nothing stops a part.

## Input

Four real parts of sample v0 (`week-2/train/`), cleaned by `spec_v1_1/clean.py` (unchanged, sha256 below), then written by both
writers with the real p1536 tokenizer:

| Part | Rows | Kept by the cleaner |
|---|---:|---:|
| `math-megamath/part-00000` | 17,647 | 15,099 |
| `en-nemotroncc/part-00001` | 23,043 | 22,195 |
| `code-js-ts/part-00001` | 31,978 | 30,957 |
| `code-python/part-00000` | 55,143 | 53,419 |

## Commands (from the repository root)

```
git worktree add ../writer-base 0bcb6764
python teams/01-data-a/jobs/logs/2026-12-03-writer-no-content-drops/real_part_check.py --base-repo ../writer-base \
    --tokenizer week-3/tokenizer.json --work <an empty folder> --workers 4 \
    --out teams/01-data-a/jobs/logs/2026-12-03-writer-no-content-drops/real_part_check.json \
    week-2/train/math-megamath/part-00000.parquet week-2/train/en-nemotroncc/part-00001.parquet \
    week-2/train/code-js-ts/part-00001.parquet week-2/train/code-python/part-00000.parquet
python -m pytest teams/01-data-a/shards/tests teams/01-data-a/pipeline/tests/test_reconcile_shards.py -q   # tests.txt
```

For each part the script cleans every document, builds a finished synthetic pipeline run over the kept documents (the shard
tests' `make_run`; dedup and F2 remove nothing), runs the base writer and this branch's writer on it, and compares them.
It prints IDs and counts only.

## Environment

| Item | Value |
|---|---|
| Python | 3.12.15 (`era5` conda env); tokenizers 0.23.3, pyarrow 23.0.1, numpy 2.4.3 |
| Tokenizer | `week-3/tokenizer.json`, sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b` (the frozen p1536) |
| `spec_v1_1/clean.py` (not changed) | `b9e78f73ec5b4a892d978e7bfc1759fa05e9386054a626e5645e6dce49b58d10` |
| Base writer (`0bcb6764`) | `5bb72cec14521c42e3a8b305ec475e0decd1f5c1cd8d6bf50fa41ea627427d66` |
| This branch's writer | `0d720b5888f48e86dccbaed038e9e0c14eaa3de6888fe7a10ea4b6a0c4d1129c` |
| `real_part_check.py` | `4349b4424123da41aae8bf624d688f2711180abaa4e5845af9175a7de0bf16c0` |

## Results (`real_part_check.json`)

| Part | Docs in shards, base | Docs in shards, branch | Base `secret` | Branch `secret` | Base `special` | Branch `special` |
|---|---:|---:|---:|---:|---:|---:|
| math-megamath-00000 | 14,890 | 15,099 | 209 | none | 0 | 0 |
| en-nemotroncc-00001 | 21,930 | 22,195 | 265 | none | 0 | 0 |
| code-js-ts-00001 | 30,955 | 30,957 | 2 | none | 0 | 0 |
| code-python-00000 | 53,401 | 53,412 | 11 | none | 7 | 7 |
| **Total** | 121,176 | 121,663 | 487 | none | 7 | 7 |

- The documents only the branch writes (487) are exactly the documents the base writer left out as `secret`, in every part
  (`only_in_branch_equals_base_secret_list`: true for all four).
- No document the base writer wrote is missing from the branch's shards (`docs_missing_from_branch`: empty).
- The token ids of every document both writers write are identical (`common_docs_with_different_tokens`: 0 in all four;
  121,176 documents compared by sha256 of their ids).
- The `empty`, `special`, `roundtrip` and `oversize` lists are the same for both writers (`same_empty_special_roundtrip_oversize_lists`: true).
  The 7 `special` documents in code-python are still left out: the cleaner has no rule for special-token strings yet.
- The branch's quality report has no `secret` key (`branch_report_has_secret_key`: false). `LEFT_OUT` is now
  `("empty", "special", "roundtrip", "oversize")`; `reconcile_shards.py` still accepts `secret` for shards written before this change.

## Tests

`tests.txt`: the shard tests and the reconcile tests (command above). The tests changed in `test_shard_writer.py` (an empty doc is
still left out; a doc with an address or an AWS-key shape is now written, and the address doc decodes back to its text; the 19-doc batch test) and
in `test_run_shards.py` (a part of empty texts is `all_left_out`; a part whose texts hold addresses is written whole).
Addresses and keys in the tests are built at run time, so no address or key sits in the repository.

## What this does not show

- Four parts, not the whole sample, and train parts only. A heldout part (sliced or not) is covered by the existing slice tests, not here.
- None of the four parts holds a document that encodes to no tokens, so the `empty` drop is checked by its unit test only (the sample has 4 such documents, in code-cpp, code-java and code-js-ts).
- The run is synthetic around real documents: provenance, dedup and F2 are the shard tests' stand-ins and remove nothing.
- The documents that now reach the shards still hold the addresses and keys the cleaner keeps. Removing them is the cleaner's follow-up
  (the conditions are listed in the PR description); this change does not make the corpus safer by itself, it stops the writer from
  deciding what text is allowed.

## Files

`README.md`, `tests.txt`, `real_part_check.py`, `real_part_check.json` (doc IDs and counts, 14 KB).
