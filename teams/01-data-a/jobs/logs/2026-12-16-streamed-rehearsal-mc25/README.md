# T01: streamed rehearsal on 25 open PRs merged together (16 Dec 2026)

A re-run of the [13 Dec streamed rehearsal](../2026-12-13-streamed-rehearsal/README.md) on the merge candidate
`rh-mc25`, against the 14-point check list that @kunal2016 wrote for it. **All 14 checks pass, with one finding**
(check 14: the auditor named in the list does not fit held-out shards).

- **Same bytes as 13 Dec:** the `.bin` and `.idx.npy` of P1 and of P2's four parts are byte-identical to 13 Dec's (runs E2E-1 and
  E), across the move of the cleaner pin. Three of P2's parts were stopped partway and restarted, and give the same bytes too
  (`evidence/same_as_13dec.csv`).
- **Faster sub-part downloads (#2081):** the same sub-part went from 140 s to 5.8 s (check 4).

This is a test of a merge candidate, not of main, and not a data run.

## Setup

| | |
|---|---|
| Code | `rh-mc25` at `79d51febf589668b150fa6d9b8205f3cec6057ed` (github.com/kunal2016/era-v5-lab): main `b4838a31` with 25 open PRs: #1882 #2079 #2081 #2082 #2125 #2202 #2138 #2090 #2137 #2139 #2141 #2143 #2168 #2169 #2182 #2188 #2107 #2116 #2128 #2110 #2140 #2195 #1878 #1847 #2075 |
| Machine | 8 vCPU, 16 GB RAM, 70 GB disk |
| Dictionary, encoder, byte table | TSAI's indic3 archive of 8 Dec: dictionary `12940dda…`, encoder `f88045b1…`, byte table `5e8ba010…`; golden check ok |
| Cleaner | `spec_v1_5/clean.py` at `3ca19182…` (#1878); 13 Dec ran `caabce25…`, an earlier pin of the same file |
| Store | local folder (`"s3": null`), MinHash off |

## Runs

| Run | What | Parts | Rows in | Rows kept by the cleaner | Tokens |
|---|---|---|---|---|---|
| P1 | `ind-sa-fw2`, the whole file, `run_second_pack.sh` | 1 | 21,453 | 20,808 | 35,254,762 |
| P2 | `math-finemath`, 4 sub-parts of at most 134,217,728 bytes, `start_workers.sh start 2`, stopped partway and started again | 4 | 152,680 | 139,718 | 97,397,008 |
| P3 | `cadj-commits`, the 10 smallest files, `run_second_pack.sh` | 10 | 11 | 11 | 1,769 |

P2's shards hold 139,717 documents: the shard writer leaves out one empty document (`evidence/p2/part_invariants.csv`), as it
did on 13 Dec.

P4 (one `code-*` part) was not run: `bigcode/starcoderdata` is gated.

## Checks

| # | Check | Result | Details |
|---|---|---|---|
| 1 | Bootstrap (#2075) | ok | `worker_bootstrap_top1m.sh` works from the 8 Dec archive. Closes finding 4 of 13 Dec |
| 2 | Queue with `FREE_KB` (#1981) | ok | All 4 sub-parts kept; estimated need 3.8 GB, about 9 x each sub-part. On 13 Dec, 5 of 37 were kept (finding 9) |
| 3 | Disk warning (#1882) | ok | No warning when the disk is big enough, with 1 and 2 workers. The warning itself was not triggered |
| 4 | Download (#2081) | ok | Three fresh downloads of 132 to 133 MB: 5.8 s, 6.3 s and 7.3 s, so 18 to 23 MB/s. The 5.8 s one is the same sub-part that took 140 s on 13 Dec, at about 1 MB/s (finding 8), on another machine |
| 5 | Parts | ok | 15 of 15 done, 0 failed, no timeouts. The `.bin` and `.idx.npy` of P1 and of P2's four parts are byte-identical to 13 Dec's (runs E2E-1 and E), so the move of the cleaner pin changes nothing in these parts (`evidence/same_as_13dec.csv`) |
| 6 | Switched-off rules (#2182) | ok | The part's report names DA-B4-001, DA-D3-005 and DA-D6-001; `job_summary.json` lists all six of the cleaner's. 0 rows for them in `rule_counts.csv` and `rule_examples.csv` |
| 7 | commitpackft sidecars (#2169) | ok | `license`, `repos`, `new_file` and `commit` on all 11 documents; `source_parent` on 7 of 7 single-repository commits. `verify_shards.py --require-lineage`: 0 problems on the one part with a kept sample |
| 8 | Shard auditor and strict reader (#2090, #2137, #2139, #2141) | ok | `check_dictionary_shard.py` and `read_shards_strict.py` exit 0 on 15 of 15 parts |
| 9 | Audit replay (#2188) | ok | 98 of 98 documents `replay_ok`, no `FileNotFoundError` |
| 10 | Stop and restart (#2079) | ok | Two workers stopped partway through their parts in 2.06 s, 0 zombies. The three parts they held were claimed again and finished, each as attempt `-002` in one attempt folder, and their shards are the same bytes as on 13 Dec |
| 11 | Store listing (#2082) | ok | After the restart every part was taken and finished; none skipped or done twice |
| 12 | `finish_data_a.py` | ok | `complete`, `local_only` on P1, P2 and P3: `store_check` and `verify_shards` pass, also on split parts. The dedup steps (MinHash off) and the S3 read-back are skipped by design |
| 13 | Frozen view (#2128) | ok | `freeze`, `check` and `pins` exit 0; the printed `DICTIONARY_SHA` and `TOKENIZER_SHA` match the run's |
| 14 | Held-out shards (#2107) | ok, finding 1 | The real `heldout_v1` with the final dictionary and encoder: 1,059 documents, 373,938 tokens, 1.83 s. It passes Team 9's shard contract and loads through Team 6's `read_shards`. #2107 listed this run as not done |

## Finding

1. **The shard auditor does not fit held-out shards.** `check_dictionary_shard.py` on `heldout_shards.py`'s output gives 7 PASS
   and 1 FAIL, `KeyError: 'quality_report_uri'`: a held-out shard has no quality report. The shard is fine, and #2107 says to
   check these shards with Team 9's shard contract and Team 6's `read_shards` instead. Agreed in review: the auditor will recognise
   held-out shards by `heldout_input_sha256` in their manifest, in a PR of its own.

   **Update, 18 Dec 2026** (the record above is the 16 Dec run, unchanged). That PR is #2227. On 17 Dec, a follow-up audit
   ran on `rh-mc25` at `80de1a15`, which includes #2227, and passed. `check_dictionary_shard.py` exits 0 on all three
   held-out sets, each with 42 PASS, 0 FAIL, 0 NOT CHECKED:
   - the real `heldout_v1` shards from the 16 Dec run, unchanged;
   - the 10-line test set from the same run, which gave the `KeyError` above;
   - `heldout_v1` written again on `80de1a15`: 1,059 documents, 373,938 tokens, as on 16 Dec.

   Evidence: `evidence/2026-12-17/`; results also in
   [this PR's comment of 17 Dec](https://github.com/theschoolofai/era-v5-lab/pull/2216#issuecomment-7800749097).

## Limits

- Small scale: 15 parts on one machine with a local store. No S3 upload or read-back, and MinHash off.
- Check 7 rests on 11 documents, because the 10 smallest files are tiny.
- #2169's starcoderdata fields and #2182's two code rules are not tested (P4).
- Not reached by this run, or covered by tests only: #2168, #2143, #2195, #2116, #2110, #1847, #2140, #2138, #2202.
- If a PR changes before it merges, its result here is for the version in `79d51feb`.

## Evidence

Ids, counts, hashes and logs only; no document text. The machine's home folder is written as `~`.

| File | Check |
|---|---|
| `00-head.txt` | the commit that ran |
| `01-bootstrap.txt` to `14b-heldout-v1.txt` | the saved output of each check, by number |
| `same_as_13dec.csv` | 5: sha256 of P1's and P2's token and index files, this run and 13 Dec |
| `p1/`, `p3/` | `run.txt` (`run_second_pack.sh`), `ke2-w1.log` (the worker), `finish.txt` (12) |
| `p2/` | the two workers' logs, worker 2's log from before the stop (worker 1 had written nothing yet), `part_invariants.csv`, `finish.txt` (12) |
| `2026-12-17/` | the follow-up held-out audit (finding 1, update of 18 Dec): `00-head.txt` (the commit), `14-old-shards.txt` (the 16 Dec real and test shards), `14-heldout-v1.txt` (`heldout_v1` written again and audited) |
