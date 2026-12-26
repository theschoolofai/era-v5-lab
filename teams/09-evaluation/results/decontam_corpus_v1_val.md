# Decontamination check of the corpus-v1 validation shards

Team 9 (Evaluation). The shard check (`check_shards.py`, #755) on the corpus-v1 validation set, before training starts.

**Result: 0 flagged documents and 0 canary hits in all 33 validation shards (40,958 documents, 37,438,072 tokens), on
fingerprint set v2.**

- **Owner:** `Nisarg189`. Assigned by the Team 9 lead in G9 (26 Nov). Second check: `Sagar063` (section below).
- **Shards:** the 33 corpus-v1 validation shards in TSAI's corpus-v1 link table (G1, 30 Nov: 103 shards, 70 train and
  33 validation). The train shards are not in this check.
- **Chain:** [`fetch_shards.py`](../decontam/fetch_shards.py) (download, each file checked against its manifest) →
  [`check_shards.py`](../decontam/check_shards.py), which runs [`decode_shard.py`](../decontam/decode_shard.py) (p1536) →
  [`decontam_check.py`](../decontam/decontam_check.py) (full set: no `--benchmarks`, `--tags` or `--exclude`) and
  [`canary_scan.py`](../decontam/canary_scan.py).
- **Repo commit:** `b9419514` (main). The decontam folder is unchanged on main up to `7c142847`.
  `code_sha256` in every shard result: `3caedb55c6944f94b1a9791f72df223e844279c05486e3dc0a7106ada06eea55` (the check code
  at that commit plus tokenizers 0.23.3, Python 3.12.4). A second run of `check_shards.py` at `7c142847` gives the same
  table, row for row.
- **Tokenizer:** frozen p1536, sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`. Every shard's
  manifest names it.
- **Fingerprint set:** v2, `set_sha256 2826a3b883210c653979103c09ce1c79e40fc4f7034b54027f2836482370d22a`, scope `full set`.
  This is the `check_shards.py` default and the set that every manifest names as `decontam_set_sha256`.
- **Canaries:** 4 checked on every shard (`era-v5-lab`, `gpqa_diamond`, `hle`, `terminal_bench_2`).
- **Run:** 1 Dec 2026, laptop CPU (Apple Silicon, 14 cores, 24 GB), `--jobs 10`.

## Per shard

| # | shard_id | payload_sha256 | docs | tokens | flagged | canary hits |
|---:|---|---|---:|---:|---:|---:|
| 1 | `cadj-commits-validation-000000` | `b88bafdc4e5fdf7858ce866bab80f4195745ee4527631aa2d57b609e1649b415` | 3,255 | 806,296 | 0 | 0 |
| 2 | `cadj-notebooks-validation-000000` | `e499d3df1dbc0be63bb540e419a0af2b233a887adfb598edd05880092cb0ca87` | 674 | 1,639,899 | 0 | 0 |
| 3 | `cadj-stackexchange-validation-000000` | `e337fc4c22d1e4726b6e30e3bdacff4d9b35e790685f4bcd9d5e781394dac5a2` | 1,635 | 1,217,631 | 0 | 0 |
| 4 | `code-cpp-validation-000000` | `c685565d0aa56c7070eab841fa339f054a31cab13f02d5398afd0bd8cd40c262` | 2,411 | 6,021,313 | 0 | 0 |
| 5 | `code-go-validation-000000` | `54c827d9199b2f5795997d7411c66e97e3e14522ff72db7173c708fbe6a8785e` | 3,244 | 3,000,266 | 0 | 0 |
| 6 | `code-java-validation-000000` | `f7e711aa44e0e28c555cc7a35e968c931d9ed295f417b720a72ab226807ba301` | 3,376 | 3,217,482 | 0 | 0 |
| 7 | `code-js-ts-validation-000000` | `a1990b1add28eabb0f805234967566c3f40ddf07527269f2a254f5be9b8fc2e1` | 4,644 | 3,424,456 | 0 | 0 |
| 8 | `code-python-validation-000000` | `6370a9c807b2552d2262305ae8bdd73e12a3083e72990c03cc86c14b0aed39ed` | 2,792 | 3,438,729 | 0 | 0 |
| 9 | `code-rust-validation-000000` | `7b5d8b25b839a8e04e22226c48e07b89050b07c78ba4070ed4bba5010743cc12` | 2,381 | 3,406,564 | 0 | 0 |
| 10 | `en-fineweb-edu-validation-000000` | `808b0313d76ba250fcd3c39c4c398a7422ea3003d63fe057f8b7f3e333bb58d9` | 2,893 | 2,897,998 | 0 | 0 |
| 11 | `ind-bn-fw2-validation-000000` | `73fe305a9683fd00e729d002ff97c234aaa0f37f20768fb8f39c803ffba65edb` | 432 | 278,422 | 0 | 0 |
| 12 | `ind-bn-sangraha-v-validation-000000` | `fb9c377c45f5856ca028e9b2d21f5f84c26c254828683c0daf739894298cc79d` | 397 | 348,731 | 0 | 0 |
| 13 | `ind-gu-fw2-validation-000000` | `be866e6647ee736f4d4f2566968751fcf6af0be366f5a9fdca128cd1e73a1f65` | 953 | 696,766 | 0 | 0 |
| 14 | `ind-hi-fw2-validation-000000` | `463a2d5ffa372ae5359ff5c5a6c17a39c75743776497ff981310bef037e65270` | 520 | 359,086 | 0 | 0 |
| 15 | `ind-hi-indiccorp-validation-000000` | `2f1462442133775240a7e09114989833fe07d4b0cc0a67011206a08edec03cdc` | 4,341 | 351,924 | 0 | 0 |
| 16 | `ind-hi-sangraha-s-validation-000000` | `42c08ce5d1c26c94a955a40318ac6344edb35e8874e7db54b40d00d5caec4f5c` | 323 | 258,986 | 0 | 0 |
| 17 | `ind-hi-sangraha-v-validation-000000` | `0d3d4ebc2290f5b23160e23dacd84d869c0c6b4b5e4e3561fc723609a951b10c` | 475 | 282,370 | 0 | 0 |
| 18 | `ind-kn-fw2-validation-000000` | `ae199d78c1d112f3356a3d5041758135df2a026825d7bd6b31edaf6becb00041` | 325 | 209,898 | 0 | 0 |
| 19 | `ind-kn-sangraha-s-validation-000000` | `db7099f00e9779e2fe1b35cb113854bda1c44e0cfcba8e96562677e38da4a854` | 212 | 179,251 | 0 | 0 |
| 20 | `ind-kn-sangraha-v-validation-000000` | `6e574b98105464b64bc2035a9bc8fb32d381d5aa28f4d0a11166ba1c3b7098c5` | 350 | 183,999 | 0 | 0 |
| 21 | `ind-ml-fw2-validation-000000` | `e8dde4a728e57d235d6f18737148064d37189cb42a781d14f82a79094da79c88` | 740 | 573,508 | 0 | 0 |
| 22 | `ind-mr-fw2-validation-000000` | `01d784fd6c2e2d3dba8225419eff209320943cd54e4f69ce24a57b46471ebd95` | 379 | 409,125 | 0 | 0 |
| 23 | `ind-mr-sangraha-v-validation-000000` | `68a07e96d5d42b51aac0b8f164880375a36a47ce7c87107d24a8bfd209a09f83` | 508 | 308,226 | 0 | 0 |
| 24 | `ind-or-fw2-validation-000000` | `af885967c061fa4faf14840f68313393ff3993b94a0d761a4911fe038a0c4143` | 1,312 | 623,794 | 0 | 0 |
| 25 | `ind-sa-fw2-validation-000000` | `58cd348cc410fcbf6ff260eba4a5ed6e98f59327d62ff50694be717ba853f95b` | 224 | 1,060,921 | 0 | 0 |
| 26 | `ind-ta-fw2-validation-000000` | `a280334a6f937b5cdfc689c20eceaa27653b45e5108f2a6b1d1cd2b1240c184a` | 232 | 184,970 | 0 | 0 |
| 27 | `ind-ta-sangraha-s-validation-000000` | `53c261a98dfa68e44897a000d290a7c286365b7d87bd5df855ef76377afd5776` | 144 | 156,350 | 0 | 0 |
| 28 | `ind-ta-sangraha-v-validation-000000` | `d280f463bd97edee0fa67cf6a4ed2fcd2b6057ce31c46b5f94e3155dd5c83fb3` | 259 | 196,284 | 0 | 0 |
| 29 | `ind-te-fw2-validation-000000` | `1740a5b76c6ebfca16d2812cc34166da8c322eb2691c29bb89cefe38619394fb` | 230 | 232,315 | 0 | 0 |
| 30 | `ind-te-sangraha-s-validation-000000` | `863df9e69f20f39084278383a78ed55441c84cd2582b963b865a46cbed1d1967` | 172 | 171,527 | 0 | 0 |
| 31 | `ind-te-sangraha-v-validation-000000` | `c3d8718185a6a8cb97aaaf35af0295f4976a8551f6ba59227994d2d17c5c90d7` | 332 | 217,124 | 0 | 0 |
| 32 | `math-megamath-validation-000000` | `51626340177b8aeff530d42b5717776215f3ab418d9cb84933c02e7484b5437f` | 559 | 565,799 | 0 | 0 |
| 33 | `sci-finepdfs-validation-000000` | `4f7d81f5a6bc52923f92422f11525238aaaa900209e72d00769bda5bd0a88383` | 234 | 518,062 | 0 | 0 |
| | **total (33 shards)** | | **40,958** | **37,438,072** | **0** | **0** |

Every shard decoded as `split: validation`, `dataset_version: corpus-v1`. Every shard result has 0 flagged documents and
0 canary hits, and the run exited with code 0.

## Hits

**None** on fingerprint set v2. No benchmark item ID, document ID or offset to report.

## Checks on the result

1. **Shard files match the manifests.** `fetch_shards.py` checked each downloaded file against the sha256 in its
   manifest: 33 of 33 shards, 154 MB. `decode_shard.py` then checked each shard against its manifest and the writer's
   rules (payload, index and docs sha256, document and token counts, EOS id `130822`, tokenizer sha256). Separately,
   the sha256 of every `.bin`, `.idx.npy` and `.docs.parquet` was computed again: all 99 match. The `payload_sha256`,
   docs and tokens in the table above match the manifest of every shard (33 of 33). The 33 shard IDs are exactly the
   33 validation shards in the link table.
2. **Same total as TSAI.** TSAI's corpus-v1 notice (G1, 30 Nov, with the link table) gives 33 validation shards and
   37,438,072 tokens, the same as this table. The 70 train shards (3,614,152,087 tokens) plus this total give the
   3,651,590,159 tokens in the link table header.
3. **The decode is exact.** All 40,958 decoded documents were encoded again with p1536: every one gives exactly the
   token IDs in its `.bin` (final EOS excluded). Every document ends with EOS `130822`, no document is empty, and the
   `doc_id` order matches each `.docs.parquet`. This covers every document, not a sample.
4. **Planted leaks are caught.** In a copy of a decoded shard (`ind-gu-fw2-validation-000000`, 953 documents), text
   from 4 benchmark items (GSM8K, MMLU, MILU, FLORES-200) was put into 4 documents and the lab canary into a fifth.
   `decontam_check.py` (v2) flagged the GSM8K, MILU and FLORES-200 documents and the canary document, each with the
   planted item, and nothing else. `canary_scan.py` found the canary in the planted document only. The MMLU plant was
   the question alone (10 words). The same question is in two MMLU items (500 and 1324), so the set drops it as a shared
   short text, by design (`fpset.py`, `SHORT_MIN`). The same item with its answer choices is flagged (13 n-grams, 59%
   coverage). The copy was then deleted.
5. **The chain finds matches on the real text.** The same run with fingerprint set v3
   (`set_sha256 db85c9a070ced3efe6ef9d798ca32be3133671de516083c2adef0d6106b89150`, merged in #909) flags 5 documents
   (next section).
6. **Second check.** `Sagar063` ran the same chain on the same 33 shards. The row-by-row compare is in the section below.

## Fingerprint set v3 (for information)

Same shards, same code, `--fingerprints teams/09-evaluation/fingerprints/v3`: 33 shards, 40,958 docs, 37,438,072 tokens,
**5 flagged**, 0 canary hits, 33 s with `--jobs 10`.

| doc_id | MATH items (grams / item grams, coverage) |
|---|---|
| `code-cpp_00222903` | `math:test:1631` (2 / 157, 1.3%), `math:test:1313` (2 / 183, 1.1%) |
| `code-cpp_00223002` | `math:test:1490` (2 / 100, 2.0%), `math:test:1308` (2 / 105, 1.9%) |
| `code-cpp_00223191` | `math:test:1490` (2 / 100, 2.0%), `math:test:1308` (2 / 105, 1.9%) |
| `code-cpp_00223669` | `math:test:1940` (2 / 156, 1.3%) |
| `math-megamath_00071072` | `math:test:1490` (2 / 100, 2.0%), `math:test:1308` (2 / 105, 1.9%) |

**Decision: keep all 5. They are false positives (Team 9 lead, 1 Dec).**

MATH is new in v3. In each of the 5 documents, the matched span is a plain C nested loop
(`for (int i = 0; i < N; i++) { for (int j = 0; j < N; j++)`). In each of the 5 MATH items, the only `for (int i` and
`for (int j` loops are inside the Asymptote (`[asy]`) drawing code. So the 5 are false positives, not leaks. v3 is
frozen and is not changed here.

Leaving `[asy]` out of the MATH n-grams would remove these 5, but it is not a general fix. On #1148 a Team 9 member
tested it on 600 math SFT rows: no flag changed there, because those collisions are shared LaTeX, not drawing code. The
coverage here (1.1% to 2.0%) supports that PR's point: a gate on `coverage`, not on any single hit, is TSAI's call.

## Second check (`Sagar063`)

An independent run of the same chain on the same 33 shards: a separate download, another machine and an older commit
of the check code. **Result: the same table as above, row for row.**

- **Download:** `get_corpus_v1.py` (#1051) from the same link table: 33 of 33 validation shards. Every shard file
  (`.json`, `.bin`, `.idx.npy`, `.docs.parquet`, `.quality_report.json`) and `cleaning_pipeline.json` was checked
  against the sha256 its manifest pins: all match (167 files, 151.5 MB).
- **Shard files, checked again:** `check_test_pack.py` (#1051) on the same folder passes every check on all 33 shards:
  file sha256 against the manifest, `.bin` header and size, index, `docs.parquet` columns and rows, EOS `130822` at
  every document end and nowhere inside, tokenizer sha256, and the decoded tokens give `n_bytes` for every one of the
  40,958 documents.
- **Repo commit:** main of 30 Nov (merged into the #1051 branch as `7ee68d43`), older than `b9419514`. Between the two,
  main changed 5 of the check's Python files (`check_shards.py`, `decontam_check.py`, `fpset.py`, `registry.py`,
  `build_fingerprints.py`; 35 lines in all) plus the tests, `README.md` and `benchmarks.toml`. So `code_sha256`
  differs: `c81b718ae108a971073ec4749d0c2cfdceea8bfeccfc32ae3bd0e2c1b2ad5806` (tokenizers 0.23.3, Python 3.14.4).
- **Tokenizer:** frozen p1536, `e6b93a93…`. **Fingerprint set:** v2, `set_sha256 2826a3b8…`, scope `full set` (the
  default). **Canaries:** 4 checked on every shard.
- **Run:** 30 Nov 2026, 23:59 IST, Windows PC (CPU), `--jobs 4`, 95 s; no `--compare`. Exit code 0.

| # | shard_id | payload_sha256 | docs | tokens | flagged | canary hits |
|---:|---|---|---:|---:|---:|---:|
| 1 | `cadj-commits-validation-000000` | `b88bafdc4e5fdf7858ce866bab80f4195745ee4527631aa2d57b609e1649b415` | 3,255 | 806,296 | 0 | 0 |
| 2 | `cadj-notebooks-validation-000000` | `e499d3df1dbc0be63bb540e419a0af2b233a887adfb598edd05880092cb0ca87` | 674 | 1,639,899 | 0 | 0 |
| 3 | `cadj-stackexchange-validation-000000` | `e337fc4c22d1e4726b6e30e3bdacff4d9b35e790685f4bcd9d5e781394dac5a2` | 1,635 | 1,217,631 | 0 | 0 |
| 4 | `code-cpp-validation-000000` | `c685565d0aa56c7070eab841fa339f054a31cab13f02d5398afd0bd8cd40c262` | 2,411 | 6,021,313 | 0 | 0 |
| 5 | `code-go-validation-000000` | `54c827d9199b2f5795997d7411c66e97e3e14522ff72db7173c708fbe6a8785e` | 3,244 | 3,000,266 | 0 | 0 |
| 6 | `code-java-validation-000000` | `f7e711aa44e0e28c555cc7a35e968c931d9ed295f417b720a72ab226807ba301` | 3,376 | 3,217,482 | 0 | 0 |
| 7 | `code-js-ts-validation-000000` | `a1990b1add28eabb0f805234967566c3f40ddf07527269f2a254f5be9b8fc2e1` | 4,644 | 3,424,456 | 0 | 0 |
| 8 | `code-python-validation-000000` | `6370a9c807b2552d2262305ae8bdd73e12a3083e72990c03cc86c14b0aed39ed` | 2,792 | 3,438,729 | 0 | 0 |
| 9 | `code-rust-validation-000000` | `7b5d8b25b839a8e04e22226c48e07b89050b07c78ba4070ed4bba5010743cc12` | 2,381 | 3,406,564 | 0 | 0 |
| 10 | `en-fineweb-edu-validation-000000` | `808b0313d76ba250fcd3c39c4c398a7422ea3003d63fe057f8b7f3e333bb58d9` | 2,893 | 2,897,998 | 0 | 0 |
| 11 | `ind-bn-fw2-validation-000000` | `73fe305a9683fd00e729d002ff97c234aaa0f37f20768fb8f39c803ffba65edb` | 432 | 278,422 | 0 | 0 |
| 12 | `ind-bn-sangraha-v-validation-000000` | `fb9c377c45f5856ca028e9b2d21f5f84c26c254828683c0daf739894298cc79d` | 397 | 348,731 | 0 | 0 |
| 13 | `ind-gu-fw2-validation-000000` | `be866e6647ee736f4d4f2566968751fcf6af0be366f5a9fdca128cd1e73a1f65` | 953 | 696,766 | 0 | 0 |
| 14 | `ind-hi-fw2-validation-000000` | `463a2d5ffa372ae5359ff5c5a6c17a39c75743776497ff981310bef037e65270` | 520 | 359,086 | 0 | 0 |
| 15 | `ind-hi-indiccorp-validation-000000` | `2f1462442133775240a7e09114989833fe07d4b0cc0a67011206a08edec03cdc` | 4,341 | 351,924 | 0 | 0 |
| 16 | `ind-hi-sangraha-s-validation-000000` | `42c08ce5d1c26c94a955a40318ac6344edb35e8874e7db54b40d00d5caec4f5c` | 323 | 258,986 | 0 | 0 |
| 17 | `ind-hi-sangraha-v-validation-000000` | `0d3d4ebc2290f5b23160e23dacd84d869c0c6b4b5e4e3561fc723609a951b10c` | 475 | 282,370 | 0 | 0 |
| 18 | `ind-kn-fw2-validation-000000` | `ae199d78c1d112f3356a3d5041758135df2a026825d7bd6b31edaf6becb00041` | 325 | 209,898 | 0 | 0 |
| 19 | `ind-kn-sangraha-s-validation-000000` | `db7099f00e9779e2fe1b35cb113854bda1c44e0cfcba8e96562677e38da4a854` | 212 | 179,251 | 0 | 0 |
| 20 | `ind-kn-sangraha-v-validation-000000` | `6e574b98105464b64bc2035a9bc8fb32d381d5aa28f4d0a11166ba1c3b7098c5` | 350 | 183,999 | 0 | 0 |
| 21 | `ind-ml-fw2-validation-000000` | `e8dde4a728e57d235d6f18737148064d37189cb42a781d14f82a79094da79c88` | 740 | 573,508 | 0 | 0 |
| 22 | `ind-mr-fw2-validation-000000` | `01d784fd6c2e2d3dba8225419eff209320943cd54e4f69ce24a57b46471ebd95` | 379 | 409,125 | 0 | 0 |
| 23 | `ind-mr-sangraha-v-validation-000000` | `68a07e96d5d42b51aac0b8f164880375a36a47ce7c87107d24a8bfd209a09f83` | 508 | 308,226 | 0 | 0 |
| 24 | `ind-or-fw2-validation-000000` | `af885967c061fa4faf14840f68313393ff3993b94a0d761a4911fe038a0c4143` | 1,312 | 623,794 | 0 | 0 |
| 25 | `ind-sa-fw2-validation-000000` | `58cd348cc410fcbf6ff260eba4a5ed6e98f59327d62ff50694be717ba853f95b` | 224 | 1,060,921 | 0 | 0 |
| 26 | `ind-ta-fw2-validation-000000` | `a280334a6f937b5cdfc689c20eceaa27653b45e5108f2a6b1d1cd2b1240c184a` | 232 | 184,970 | 0 | 0 |
| 27 | `ind-ta-sangraha-s-validation-000000` | `53c261a98dfa68e44897a000d290a7c286365b7d87bd5df855ef76377afd5776` | 144 | 156,350 | 0 | 0 |
| 28 | `ind-ta-sangraha-v-validation-000000` | `d280f463bd97edee0fa67cf6a4ed2fcd2b6057ce31c46b5f94e3155dd5c83fb3` | 259 | 196,284 | 0 | 0 |
| 29 | `ind-te-fw2-validation-000000` | `1740a5b76c6ebfca16d2812cc34166da8c322eb2691c29bb89cefe38619394fb` | 230 | 232,315 | 0 | 0 |
| 30 | `ind-te-sangraha-s-validation-000000` | `863df9e69f20f39084278383a78ed55441c84cd2582b963b865a46cbed1d1967` | 172 | 171,527 | 0 | 0 |
| 31 | `ind-te-sangraha-v-validation-000000` | `c3d8718185a6a8cb97aaaf35af0295f4976a8551f6ba59227994d2d17c5c90d7` | 332 | 217,124 | 0 | 0 |
| 32 | `math-megamath-validation-000000` | `51626340177b8aeff530d42b5717776215f3ab418d9cb84933c02e7484b5437f` | 559 | 565,799 | 0 | 0 |
| 33 | `sci-finepdfs-validation-000000` | `4f7d81f5a6bc52923f92422f11525238aaaa900209e72d00769bda5bd0a88383` | 234 | 518,062 | 0 | 0 |
| | **total (33 shards)** | | **40,958** | **37,438,072** | **0** | **0** |

### Row-by-row compare with the first check

| Field | Rows equal (of 33) | Differences |
|---|---:|---|
| `shard_id` and row order | 33 | none |
| `payload_sha256` | 33 | none |
| docs | 33 | none |
| tokens | 33 | none |
| flagged | 33 (all 0) | none |
| canary hits | 33 (all 0) | none |

Both runs report the same `set_sha256` (v2) and `tokenizer_sha256`, and the same totals: 40,958 documents, 37,438,072
tokens, 0 flagged, 0 canary hits. Only `code_sha256` differs (an older commit of the check code, above), and the
results do not. The bits-per-byte run on the same 33 shards in #1051 agrees too: 37,397,114 scored tokens plus 40,958
end-of-document tokens (not scored) = 37,438,072.

## Speed

| step | time | notes |
|---|---:|---|
| `fetch_shards.py` (33 shards, 132 files, 154 MB) | 27 s | network bound |
| `check_shards.py`, fingerprint set v2 | 28 s | `--jobs 10`, 254 s CPU |
| `check_shards.py`, fingerprint set v3 | 33 s | `--jobs 10`, 297 s CPU |
| encode again, all 40,958 documents (check 3) | 4.6 s | one process, `encode_batch_fast` |

No code changes in this PR, so no new cost.

## Notes

- Not in this check: the 70 train shards, and overlap between validation and train documents (that is a dedup
  question for Data A, not a benchmark leak).
- Decoded text was deleted after the checks (`--keep-text` was used only for checks 3 and 4). Nothing from `<work>` is committed. The shard links
  are not repeated here.
- A zero on v2 is the expected result: TSAI ran the F2 (benchmark leak) step with v2 before sharding (each manifest
  names `decontam_set_sha256` = the v2 `set_sha256` above). This check is the independent test of that step.
- Reproduce:

```bash
python teams/09-evaluation/decontam/fetch_shards.py val_links.tsv --out <shards>   # the 33 validation rows of the link table
python teams/09-evaluation/decontam/check_shards.py <shards> --tokenizer <p1536>/tokenizer.json --work <dir> --jobs 10 \
    --fingerprints teams/09-evaluation/fingerprints/v2
# v3, for information
python teams/09-evaluation/decontam/check_shards.py <shards> --tokenizer <p1536>/tokenizer.json --work <dir-v3> --jobs 10 \
    --fingerprints teams/09-evaluation/fingerprints/v3
```
