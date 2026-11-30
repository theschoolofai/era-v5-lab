# D3 gate on corpus-v1's production shards (30 Nov 2026)

`freeze_check.py` (this PR's head) on the manifests and `shards_summary.json` of TSAI's corpus-v1 upload (the 103
manifests, 103 quality reports, `shards_summary.json` and `cleaning_pipeline.json`, fetched from TSAI's link table;
the shard payloads were not needed). Scope: TSAI's 33 staged packs. The report holds file names, hashes and counts
only; no link and no document text.

```bash
python -I teams/01-data-a/pipeline/freeze_check.py \
    --run-config teams/01-data-a/jobs/logs/2026-11-29-d3-freeze/job/run.json \
    --packs teams/01-data-a/jobs/2026-11-19-first-training/staged_packs_33.json \
    --manifests <corpus-v1 shard folder> --out out/freeze/corpus_v1.json
```

| Item | Result |
|---|---|
| 1. tokenizer hash | PASS, 11 of 11 (p1536 `e6b93a93…` in every pin, and the run config's tokenizer) |
| 2. dictionary | PASS, 10 of 10 |
| 3. pack table rows | PASS, 34 of 34 (33 packs, and the run config names its table) |
| 4. licence rows | PASS, 34 of 34 (33 packs on `licence_table.md@ecb9a27d`, and `shards/pack_table.json` pins the same commit as `approved_inputs.json`) |
| 5. mix | PASS, 7 of 7 (split all, fraction 1.0, seed 20261101, real tokenizer, dataset_version corpus-v1) |
| manifests | **PASS, 110 of 110**: `shards_summary.json` (run `first-training-v1`) has the frozen run's settings; 66 of 66 parts written; all 33 packs have shards; all 103 manifests present, none extra or malformed, each with the frozen tokenizer, eos, pack fields, licence and `dataset_version` corpus-v1 |

`freeze_sha256` `242c31d4…` (the 33-pack scope; the job config over all 38 packs of `approved_inputs.json` gives
`2f1831ba…`). So nothing in corpus-v1 has to be tokenized again for D3's five items.

File: `freeze_corpus_v1.json` (the full report).
