# Decontamination check of the corpus-v1 validation shards

Team 9 (Evaluation). The shard check (`check_shards.py`, #755) on the corpus-v1 validation set, before training starts.

**Result: 0 flagged documents and 0 canary hits in all 33 validation shards (40,958 documents, 37,438,072 tokens), on
fingerprint set v2.**

- **Owner:** `Nisarg189`. Assigned by the Team 9 lead in G9 (30 Nov). Second check: `Sagar063` (section below).
- **Shards:** the 33 corpus-v1 validation shards in TSAI's corpus-v1 link table (G1, 30 Nov: 103 shards, 70 train and
  33 validation). The train shards are not in this check.
- **Chain:** [`fetch_shards.py`](../decontam/fetch_shards.py) (download, each file checked against its manifest) →
  [`check_shards.py`](../decontam/check_shards.py), which runs [`decode_shard.py`](../decontam/decode_shard.py) (p1536) →
  [`decontam_check.py`](../decontam/decontam_check.py) (full set: no `--benchmarks`, `--tags` or `--exclude`) and
  [`canary_scan.py`](../decontam/canary_scan.py).
- **Repo commit:** `b9419514` (main). The decontam folder is unchanged on main up to `7c142847`.
  `code_sha256` in every shard result: `3caedb55c6944f94b1a9791f72df223e844279c05486e3dc0a7106ada06eea55`.
- **Tokenizer:** frozen p1536, sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`. Every shard's
  manifest names it.
- **Fingerprint set:** v2, `set_sha256 2826a3b883210c653979103c09ce1c79e40fc4f7034b54027f2836482370d22a`, scope `full set`.
  This is the `check_shards.py` default and the set that every manifest names as `decontam_set_sha256`.
- **Canaries:** 4 checked on every shard: the lab canary and the benchmark canaries of set v2, the same 4 as in
  `decontam_shards.md`.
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
   docs and tokens in the table above match the manifest of every shard (33 of 33).
2. **Same total as TSAI.** 37,438,072 tokens is the validation total in TSAI's link table and in the G1 corpus-v1
   token count. The 70 train shards (3,614,152,087 tokens) plus this total give the 3,651,590,159 tokens of the table
   header.
3. **The chain finds matches on this text.** The same run with fingerprint set v3
   (`set_sha256 db85c9a070ced3efe6ef9d798ca32be3133671de516083c2adef0d6106b89150`, merged in #909) flags 5 documents
   (next section). So the chain reads the decoded text and reports hits. A zero on v2 is not a broken run.
4. **Second check.** `Sagar063` ran the same chain on the same 33 shards. The row-by-row compare is in the section below.

## Fingerprint set v3 (for information)

Same shards, same code, `--fingerprints teams/09-evaluation/fingerprints/v3`: 33 shards, 40,958 docs, 37,438,072 tokens,
**5 flagged**, 0 canary hits, 33 s with `--jobs 10`.

| shard_id | flagged doc_ids |
|---|---|
| `code-cpp-validation-000000` | `code-cpp_00222903`, `code-cpp_00223002`, `code-cpp_00223191`, `code-cpp_00223669` |
| `math-megamath-validation-000000` | `math-megamath_00071072` |

All 5 match MATH test items that are new in v3 (1308, 1313, 1490, 1631 and 1940). Each document shares only 2
n-grams with its item (1 to 2% of the item). The matched span is a plain C nested loop,
`for (int i = 0; i < N; i++) { for (int j = 0; j < N; j++)`, which is also in the Asymptote (`[asy]`) drawing code of
those MATH items. So the 5 are false positives, not leaks. v3 is frozen and is not changed here. A possible fix for
v3.1: leave the `[asy]` code out of the MATH n-grams.

## Second check (`Sagar063`)

To be added by the second checker: the same table from an independent run, and a row-by-row compare with the table
above (`payload_sha256`, docs, tokens, flagged, canary hits).

## Speed

| step | time | notes |
|---|---:|---|
| `fetch_shards.py` (33 shards, 132 files, 154 MB) | 27 s | network bound |
| `check_shards.py`, fingerprint set v2 | 28 s | `--jobs 10`, 254 s CPU |
| `check_shards.py`, fingerprint set v3 | 33 s | `--jobs 10`, 297 s CPU |

No code changes in this PR, so no new cost.

## Notes

- Decoded text was deleted by `check_shards.py` after each shard. Nothing from `<work>` is committed. The shard links
  are not repeated here.
- A zero on v2 is the expected result: TSAI ran the F2 (benchmark leak) step with v2 before sharding (each manifest
  names `decontam_set_sha256` = the v2 `set_sha256` above). This check is the independent test of that step.
- Reproduce:

```bash
python teams/09-evaluation/decontam/fetch_shards.py val_links.tsv --out <shards>   # the 33 validation rows of the link table
python teams/09-evaluation/decontam/check_shards.py <shards> --tokenizer <p1536>/tokenizer.json --work <dir> --jobs 10
# v3, for information
python teams/09-evaluation/decontam/check_shards.py <shards> --tokenizer <p1536>/tokenizer.json --work <dir-v3> --jobs 10 \
    --fingerprints teams/09-evaluation/fingerprints/v3
```
