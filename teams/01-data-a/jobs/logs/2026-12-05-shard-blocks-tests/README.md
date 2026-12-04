# T01: tests for the shard-number blocks of #1422 (5 Dec 2026)

TSAI's #1422 gives every streamed queue part a block of 16 shard numbers:
- the queue gives each part `first_shard`, its place in the pack times 16;
- the shards stage runs `run_shards.py --first-shard {first_shard} --max-shards 16`;
- `shard_writer.py` takes `--max-shards`, with its existing `--index` as the first shard.

These are Team 1's writer-side tests, in one new file: `teams/01-data-a/shards/tests/test_shard_blocks.py`.

The runs were on one laptop, CPU, Python 3.12.10 (pytest 9.1.1, pyarrow 23.0.1, tokenizers 0.23.1, numpy 2.4.3). They used #1422's head, `f5ccb5fe`, with this file added. On main without #1422 the file fails, because there is no `--first-shard`.

| Run | Result | Time |
|---|---|---|
| `test_shard_blocks.py` ([`run.txt`](run.txt)) | 6 passed, 7 xfailed | 5.12 s (wall 5.88 s) |
| with `test_run_shards.py` and `test_streaming_provenance.py` ([`tests.txt`](tests.txt)) | 123 passed, 2 skipped (Linux only), 7 xfailed, 0 failed | 249.5 s (wall 250.2 s) |

## Speed

| Stage (`--durations=0`, [`run.txt`](run.txt)) | Time |
|---|---:|
| the module's one synthetic pipeline run (setup) | 1.47 s |
| a run stopped inside a block, then run again (publish; payload) | 0.34 s; 0.33 s |
| a part fills its block exactly; one more shard is refused | 0.22 s |
| two streamed workers verify and reconcile | 0.13 s |
| a rerun with another block (xfail) | 0.12 s |
| the last six-digit block | 0.08 s |
| a block outside six-digit numbers (xfail, 3 cases) | 0.06 s each |
| a refused part leaves its finished shards (xfail) | 0.05 s |
| the stage files (3 cases, 2 xfail) | 0.02 s or less |

The first version of the file took 35.2 s, for two reasons:
- it built one synthetic run per test, at 0.9 s each;
- it wrote in forked processes with G6's 131k-vocab baseline tokenizer, at 1.3–2.7 s a run.

Now one synthetic run serves the whole module, and every run writes in this process with `test_streaming_provenance.py`'s small dictionary. The child process and the baseline tokenizer stay covered by `test_run_shards.py`.

- **No Python loops over rows, documents, tokens or pairs.** The only loops are assertion comprehensions over at most 3 docs, 6 shards, 3 stage files or 2 workers.
- **Static audit:** the grep for host-device sync calls has no hits.
- **CUDA sync check:** TODO on CUDA. These tests have no GPU code.

## The tests

**Pass (6):**
- a part that fills its block exactly is written, and one more shard is refused, with the block named in the reason;
- `--max-shards` counts a part's shards, not the pack's;
- a run stopped inside a block restarts from the block (two cases: stopped while writing a shard, and before its manifest is published);
- the last six-digit block (from 999,984) is written and verified;
- two streamed workers with blocks 0 and 16 (`--no-f2`) both verify and reconcile without renaming;
- every stage file that runs `run_shards.py` passes `--first-shard {first_shard}` and `--max-shards` equal to `stream_v1.SHARD_BLOCK`. `stages_team1_template.json` passes.

**Strict xfails (7):** these mark the gaps in Team 1's review of #1422. Each fails today. Once a gap is fixed, its test reports XPASS, which strict mode makes a failure, so the marker has to be removed.
- `stages_fw2_part_nof2.json` and `stages_fw2_part_f2.json` (#1410) pass neither flag;
- a refused part leaves its finished shards (review point 2);
- a rerun with another block is not refused (point 3);
- a negative block, or one past 999,999, is not refused before anything is written (point 4, 3 cases).
