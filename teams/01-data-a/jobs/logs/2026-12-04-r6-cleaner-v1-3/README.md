# T01 R6 evidence: cleaner v1.3 (keys on every pack, unknown packs refused, six packs registered)

Cleaner: `spec_v1_3/clean.py`, SHA-256 `cd901ab640669560dd9b1e92612c7bd0da9df241ae1e5207b7c7eb8cc1742768`, built from
`spec_v1_3/sheets/specv1_3.md` (commit `a37e9f7c`). It is pinned in `pipeline/clean.json` and `spec_v1_3/README_clean.md`.
The v1.2 cleaner (`spec_v1_1/clean.py`, `d2fc1ee5…`) is the baseline and is not changed. IDs and counts only; no text, no key.

| File | What it is |
|---|---|
| [`tests.txt`](tests.txt) | Full verbose test output of the four suites, with tree-sitter 0.26.0 and tree-sitter-language-pack 1.22.1 |
| [`harm.txt`](harm.txt) | Gold harm of v1.3 on the 38 sample packs, against v1.2 |
| [`compare_v1_2_v1_3.txt`](compare_v1_2_v1_3.txt) | v1.2 and v1.3 on every document of the 38 sample packs |
| [`real_part_keys.txt`](real_part_keys.txt) | v1.2 and v1.3 on four real parts |

## Tests (`tests.txt`)

Run on the branch rebased onto main `640dc179` (#1340), with `spec_v1_3/clean.py` unchanged. Each suite on its own, because `spec_v1_1/tests` and `tests/spec_v1` have files with the same names.

| Suite | Result |
|---|---|
| `spec_v1_3/tests` | 2025 passed, 17 subtests passed |
| `spec_v1_1/tests` | 2050 passed, 26 subtests passed |
| `pipeline/tests` | 1002 passed, 2 skipped (Windows-only) |
| `ke2/tests` | 141 passed |

`spec_v1_1/tests` ran without `test_speed_equivalence_round4_f1.py` and `..._indic.py`: they are two untracked local files, not in the
repository. clean.py raises when a rule hits code and `tree_sitter_language_pack` is missing, so the code-rule tests run the parser.

## Gold harm (`harm.txt`)

```bash
python -I teams/01-data-a/spec_v1_3/scripts/run_current_harm.py --packs <the 38 sample pack Parquets> --out <folder>
```

The script is `spec_v1_1/scripts/run_current_harm.py` with the paths of v1.3, and it also runs the shared key rule.

- 33 packs have a gold set (4,768 gold documents). `DA-E3-005` alone changes 0 and drops 0 of them, with 0 errors.
- Every other rule, and `clean()` as a whole, gives the same result as v1.2 on all 33 packs, doc_id for doc_id.
- The same four packs are over the 1% limit as with v1.2 (en-nemotroncc, math-finemath, sci-finepdfs, ind-te-sangraha-v). This is not from the key rule.
- Five packs have no gold file, so gold cannot test them: `cadj-notebooks`, `cadj-stackexchange`, `ind-ml-fw2`, `ind-or-fw2`, `ind-ta-sangraha-s`.

## Every sample document (`compare_v1_2_v1_3.txt`)

```bash
python -I teams/01-data-a/spec_v1_3/scripts/compare_v1_2_v1_3.py --packs <the 38 sample pack Parquets>
```

19,000 documents (500 in each of the 38 packs). All 19,000 are identical: no key is in the sample packs, so the key rule touches none.

## Four real parts (`real_part_keys.txt`)

```bash
python -I teams/01-data-a/spec_v1_3/scripts/real_part_keys.py --out result.json <part.parquet> ...
```

Parts: `train/math-megamath/part-00000`, `train/en-nemotroncc/part-00001`, `train/code-js-ts/part-00001`, `train/code-python/part-00000`
(127,811 rows).

- v1.2 and v1.3 give the same output on 127,807 of them. The 4 that differ are all in code-python: a PEM header with no END line.
  v1.2 keeps the header; v1.3 masks it, and the base64 line after it in one document. The text after it is kept (13, 17, 17 and 204 characters removed).
- Cleaned text holding one of the shard writer's five key patterns: v1.2 4, v1.3 0, in all four parts.
- In math-megamath 00000 (49 documents) and en-nemotroncc 00001 (265), which the old writer left out as `secret`, no kept document holds a key pattern
  after cleaning with v1.2 or v1.3. Those documents were e-mail only, and e-mail handling is not changed in R6.
- The first version of the card cut a PEM header with no END line to the end of the text and removed up to 15,887 characters of these
  four documents. This run found it; the fix is commit `a37e9f7c` and test `test_a_pem_header_named_in_code_is_masked_and_the_code_after_it_is_kept`.

## Not covered

- Gold cannot test the key rule on the five packs without a gold file. The sample comparison and the unit tests (one key of each type on all 38 packs) are what covers them.
- The key rule changes nothing in the sample packs, so these runs show that it does no harm there; the unit tests show that it masks.
