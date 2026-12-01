# F2 harm validation of fingerprints v3

This validates fingerprint set v3 (`set_sha256` `db85c9a070ced3efe6ef9d798ca32be3133671de516083c2adef0d6106b89150`, #909
head `b2033519`, frozen by TSAI on 1 Dec 2026) on Data A's diagnosis gold. The method is the one
[`v2_validation.json`](v2_validation.json) used on 11 Nov. v2 is rerun on today's gold as the baseline.

v3 is not on main and not adopted. `spec_v1/f2_rule.py` and `spec_v1/run_f2.py` still pin v2, and this validation
changes neither.

## Result

| | v2 (`2826a3b8…`), rerun | v3 (`db85c9a0…`) |
|---|---|---|
| Benchmarks in the set | 20 | 35 |
| Supported packs that PASS | 31 / 31 | 31 / 31 |
| Gold documents | 4,137 | 4,137 |
| Gold documents dropped by F2 alone | 1 | 2 |
| Wall time, cold start, set load included | 37.1 s | 41.8 s |
| Maximum resident set size | 1,037.8 MiB | 1,173.1 MiB |

Every pack's allowance is `max(1, floor(gold / 100))`. PASS does not mean zero harm.

- **The one new drop under v3** is `ind-hi-indiccorp` gold document `2ee5c4ef826ba696`, 1 of 425 (allowance 4).
  - All four of its hits are at character offset 364, on `indic_xparaphrase` items from that benchmark's **train**
    split.
  - Their coverage is 0.25 (`train:7550`, 3 of 12 grams), 0.214 (`train:7551`), 0.071 (`train:6152`) and 0.071
    (`train:6153`).
  - No reader has reviewed the document yet.
- **Unchanged from 11 Nov:** `en-fineweb-edu` gold document `dabaf841592d630e` (`milu:test:19374`, coverage 0.07).
  v2 and v3 both drop it.
- **On every other pack**, v3 drops no gold document that v2 keeps. "Clean then F2" gives the same results under both
  sets, except for that `ind-hi-indiccorp` document.

## How it was run

[`tools/validate_f2_set.py`](../../../tools/validate_f2_set.py) runs
[`spec_v1/validate/validate_f2.py`](../../../spec_v1/validate/validate_f2.py) unchanged. It sets `f2_rule`'s `SET` and
`SET_SHA256` in memory to the set under test, and `f2_rule.fingerprints()` still checks the set's `SHA256SUMS`
against them. Each report adds the pin it used as `pin_override`.

- **Packs:** the 31 diagnosis packs `validate_f2.py` reads. Their sha256 are the same as in `v2_validation.json`.
- **Gold:** `teams/01-data-a/gold` and `teams/02-data-b/gold`. Two files have changed since 11 Nov: `ind-bn-sangraha-v`
  went from 137 to 145 documents, and `ind-hi-fw2` from 218 to 185, so the total went from 4,162 to 4,137. That is why
  v2 is rerun.
- **Code and sets:** this repository's `spec_v1`, `harmtest` and gold at `e5f2997b`, with #909's `teams/09-evaluation`
  (decontam and both sets) at `b2033519`, given as `--tree`. Once #909 merges, the repository itself is the tree.

```
python3 -m pytest teams/01-data-a/tests/tools/test_validate_f2_set.py -q -p no:cacheprovider
/usr/bin/time -l python3 -I teams/01-data-a/tools/validate_f2_set.py --tree <copy> --set v3 \
  --set-sha256 db85c9a070ced3efe6ef9d798ca32be3133671de516083c2adef0d6106b89150 \
  --packs <diagnosis packs> --out teams/01-data-a/results/spec_v1/f2/v3_validation.json
```

The v2 run is the same command with `--set v2`, `--set-sha256 2826a3b8…` and `--out …/v2_validation_rerun.json`. The
logs are in [`jobs/logs/2026-12-01-f2-v3-validation/`](../../../jobs/logs/2026-12-01-f2-v3-validation/). The reports
hold ids, item ids, coverage and offsets, and no text.

## Limits

- "Clean then F2" uses spec v1's `clean.py`, as the v2 validation did, not the production cleaner `spec_v1_1/clean.py`.
- This is diagnosis gold only. Neither the tokenizer sample nor corpus-v1's shards were checked against v3.
- The times and memory are from one laptop, CPU only.
