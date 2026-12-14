# Tokenizer step: what happens when it breaks during the run

Team 3 (Tokenizer). For the data run of Lab 7: every part goes source, clean, encode, shard, verify. This page is about the encode step
(encoder v2 on the indic3 dictionary) and the checks around it. It says, for each way the step can break, what the code does by itself,
what the person on watch does, and what evidence goes to G3 and CAP. It is written before the run on purpose: a fix before the run is
cheap, and the same fix after a failed run costs the run (Lab 7, section 1).

The rule is the one for a car that breaks down on a highway:

1. **Notice.** A check sees it: a warning light, not a passenger who wonders why the car is slow.
2. **Pull over safely.** Stop only the broken part. The other parts go on, and nothing half written is kept.
3. **Hazard lights.** Say what stopped, where and why, in the part's status and reason, so the next person does not have to guess.
4. **Keep the passengers.** Work that passed its checks stays. A resume does not redo it and does not count it twice.
5. **Call for help with the location.** Report the command, the output, the part and the hashes, so the author can repeat it.
6. **Do not drive on with the warning light on.** A step that is wrong for every document is not "done with no output".

## The pins every encode step must match

| What | Pin | Checked by |
|---|---|---|
| Dictionary | `v5p-top1m-indic3-forced6-2026-12-06`, dictionary_sha256 `12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584` | `tokenize_stage.Dictionary` (manifest digest, every file's size and sha256) |
| Encoder v2 binary | sha256 `f88045b1…1b44` | the part manifest records it (`encoder_binary_sha`); the canary needs the pinned encoder (#1826) |
| Golden ids | `golden_ids.sha256` `5aeabfd2…` | `UnitTokenizer.selfcheck()` at start: a different build, or tables it reads wrong, stops here |
| Plain byte table | `byte_table.sha256` | `byte_table.ByteTable.load` with `--byte-table-sha256` |
| V, EOS | 1,287,967 rows (head pads to 1,288,064), EOS 130,822 | `Dictionary`, the writer's `--vocab-size` and `--eos-id` |

## Ways the step can break, and what should happen

| # | What breaks | What the code does now | What the person on watch does |
|---|---|---|---|
| 1 | A node has another encoder build or other tables | `selfcheck()` refuses before any document: golden ids differ | Do not restart the part on that node. Report the node's binary sha256 and the dictionary_sha256 it loaded. Put the pinned binary back from the pinned checkout. |
| 2 | The encoder exits (codes 2, 3, 4) or dies (killed, out of memory) | `ServeError` with the exit meaning and the end of its stderr; the part is `failed`, its shards are cleared, the run goes on | Read the part's reason. Exit 3 (an id outside the table) or 4 (V disagrees) means the tables are wrong: as #1. Out of memory: check `--max-doc-bytes` and the node's memory, then rerun the part. |
| 3 | The encoder stalls on one batch: no exit, no reply | On main: the writer waits on the pipe for ever and the paid node does nothing. With #1848 (open): `--encode-timeout`, default 600 s per sub-batch of at most 64 MiB, kills the worker and the part fails with the batch size | Rerun the part once. If it stalls again at the same place, it is one document: report the part and the batch size to G3, and leave the part out until Team 3 has found the document. |
| 4 | Every document, or a large share, fails the round trip | On main: the documents are left out one by one with reason `roundtrip`; a part where all are left out ends as `all_left_out`, which counts as done, and a part with 30% left out writes its shards with no alarm. With #1854 (open): `--max-roundtrip-share`, default 0.01 once 20 have failed, fails the part with the count and the share | Read the reason. The encoder, its tables or the byte table do not fit: as #1. Never raise the share to make a part pass. |
| 5 | A few documents fail the round trip | Left out with reason `roundtrip`, listed by doc_id in the part's quality report; the shard holds only documents whose bytes are the normalized text | Nothing during the run. After it, Team 3 reads the listed doc_ids (counts only in public files) and says whether the encoder or the text is at fault. |
| 6 | A special id inside a document, or an id at or above V | Left out (`special`) or the worker refuses the batch (`vocab_size`); the verifier refuses a shard with either | As #1 when it is more than a few documents. |
| 7 | A document is very large | Left out before encoding (`oversize`, with n_bytes; `--max-doc-bytes`, 32 MiB) | Nothing. The count is in the part's settings and report. |
| 8 | The encoder works but is slower than planned | Nothing stops: the run is only slower | Compare tokens per core-hour with the plan (Lab 7, section 10). A node far slower than the others: check its threads (`--threads`) and its load before blaming the encoder. |
| 9 | One hash stands for two tokenizers | Fixed by #1788: each tokenizer has its own field | Check that a shard's `tokenizer_sha256` and its dictionary sha are the pinned ones before a part is counted. |

## What to report, each time

In G3 first (cross-team findings: G3, then CAP > G), in short lines:

- the part (pack, split, part file) and its status and reason as `run_shards.py` recorded them;
- the command, and the encoder binary sha256 and dictionary_sha256 the part manifest records;
- the counts from the part's quality report (left out by reason), never document text;
- what was done: rerun, left out, or waiting for Team 3.

## What this page does not cover

- The clean step, the queue, the transfer and the budget: Teams 1, 2, 7 and TSAI own them, and Lab 7 lists their fixes.
- Training itself: a shard that passed `verify_shards.py` is the end of the tokenizer's part.
- Wall times: the numbers above come from tests and from the sample-1pct run (`encoder_checks/results_dict_indic3_sample1pct.md`, 0 round-trip failures in 11,200 documents); the first real node gives the real ones.
