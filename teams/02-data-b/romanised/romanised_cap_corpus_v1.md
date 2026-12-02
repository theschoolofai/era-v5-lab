# Romanised cap and code-mixing on corpus v1 (30 Nov 2026)

Lab 5 task 3 on the full corpus: the same `cap_shards.py`, thresholds
(`codemix_thresholds_v1.json`, sha256 `485044ff…`) and word list, on the 22 corpus-v1 Indic train shards (21 staged
packs, 1,310,700 documents, 713,181,479 tokens with EOS; p1536). Every shard matched its manifest; all four packs that
had no sample-v0 shard (ml, or, ta-fw2, ta-sangraha-s) are in. Outputs: `romanised_token_share_v4.csv` and
`codemix_share_v2.csv` (ids and counts only).

## Result

- **Romanised (the cap): 10 documents, 10,921 tokens (0.0015%). Nothing is dropped.** Highest cap share: kn 0.0103%
  (3 docs), gu 0.0032% (2), te 0.0024% (1); ml, mr, sa and ta 0. The cap is 1% per language.
- **Code-mixed with English:** 32,373 documents (2.47%), 22,018,961 tokens (3.09%). Highest ml 4.88% of tokens and mr
  4.61%; lowest sa 1.90%. By pack, `ind-hi-fw2` is highest (6.97%). Kept and labelled `code_mixed`.
- **English-heavy:** 2,485 documents, 2,971,081 tokens (0.42%); ml 1.19%, ta 0.92%, gu 0.75%.
- **Other Latin-script text:** 290 documents, 456,685 tokens (0.06%); 167 of them in `ind-kn-sangraha-v` (1.47% of its
  tokens), as in v3.
- Romanised segments inside other documents: 2,199 documents, 225,083 tokens (0.032%), for scale only.
- Tokens with a Latin letter: 1.29% of all Indic tokens.

| lang | docs | tokens | romanised docs (tokens) | cap share | dropped | code_mixed docs, tokens (share) | english_heavy tokens (share) | latin_other tokens (share) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bn | 83,960 | 66,403,173 | 1 (264) | 0.0004% | 0 | 2,009, 1,608,111 (2.42%) | 170,838 (0.26%) | 13,280 (0.02%) |
| gu | 91,060 | 75,820,794 | 2 (2,438) | 0.0032% | 0 | 3,132, 2,260,228 (2.98%) | 571,050 (0.75%) | 108 (0.00%) |
| hi | 580,609 | 134,542,579 | 2 (76) | 0.0001% | 0 | 5,477, 3,760,134 (2.79%) | 69,246 (0.05%) | 6,698 (0.01%) |
| kn | 84,930 | 62,471,324 | 3 (6,442) | 0.0103% | 0 | 2,745, 1,696,543 (2.72%) | 183,549 (0.29%) | 282,848 (0.45%) |
| ml | 75,095 | 66,119,701 | 0 (0) | 0.0000% | 0 | 4,697, 3,227,333 (4.88%) | 784,349 (1.19%) | 47,583 (0.07%) |
| mr | 93,733 | 65,928,044 | 0 (0) | 0.0000% | 0 | 5,265, 3,036,136 (4.61%) | 165,558 (0.25%) | 9,173 (0.01%) |
| or | 134,721 | 65,328,447 | 1 (245) | 0.0004% | 0 | 3,959, 1,903,928 (2.91%) | 155,931 (0.24%) | 27,843 (0.04%) |
| sa | 20,707 | 54,681,523 | 0 (0) | 0.0000% | 0 | 476, 1,037,101 (1.90%) | 34,913 (0.06%) | 83 (0.00%) |
| ta | 71,512 | 60,675,345 | 0 (0) | 0.0000% | 0 | 2,169, 1,610,710 (2.65%) | 560,064 (0.92%) | 8,706 (0.01%) |
| te | 74,373 | 61,210,549 | 1 (1,456) | 0.0024% | 0 | 2,444, 1,878,737 (3.07%) | 275,583 (0.45%) | 60,363 (0.10%) |
| **all** | **1,310,700** | **713,181,479** | **10 (10,921)** | **0.0015%** | **0** | **32,373, 22,018,961 (3.09%)** | **2,971,081 (0.42%)** | **456,685 (0.06%)** |

Compared with v3 (sample-v0 shards, 18 packs incl. hplt): romanised 2 to 10 documents, cap share 0.0035% to 0.0015%;
code-mixed 3.43% to 3.09% of tokens; English-heavy 0.19% to 0.42%; other Latin 0.04% to 0.06%. The raw-part estimate for
ml (7.31% of documents code-mixed before cleaning) came down to 6.25% in the shard.

## Command

From a folder that holds `cap_shards.py`, `doc_detector.py`, `detector.py` and `codemix_thresholds_v1.json` (numpy and
pyarrow; `test_cap_shards.py` passes there):

```bash
ARROW_DEFAULT_MEMORY_POOL=system python3 -I cap_shards.py --shards-dir <corpus-v1 shards> --tokenizer <p1536 tokenizer.json> \
    --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b \
    --thresholds codemix_thresholds_v1.json --out-dir corpus_v1
```

Wall time 483.7 s on one core (0.68 s per million tokens). Last lines:

```
thresholds codemix_thresholds_v1.json sha256 485044ff56a8276756930c1113fd043c8e5f79618ee71afb97cdde00467e0543; 35158 documents not native; 0 dropped by the cap
wall time 483.5 s
```

`romanised_token_share_v3.csv`, `codemix_share_v1.csv` and `script_mix_labels.csv` from `corpus_v1/` are committed as
`romanised_token_share_v4.csv`, `codemix_share_v2.csv` and `script_mix_labels_v4.csv` (35,158 rows: 32,373 code_mixed,
2,485 english_heavy, 290 latin_other, 10 romanised, all `cap` = `keep`; columns `pack_id`, `doc_id` (corpus-v1 ids,
`<pack_id>_<8 digits>`), `script_mix`, `n_tokens`, `cap`; ids and counts only; sha256 `015e6e18baf89fc00c11ca4d324e3b020e61fba05f56a874b28bc6877517222a`).
