# T01 R6 evidence: cleaner v1.3 (keys on every pack, unknown packs refused, six packs registered)

Cleaner: `spec_v1_3/clean.py`, SHA-256 `f9cd1f19c1e7ab69bed719cd8d03e4a837a979b5df2c3f53dcbcf63325e3f434`, built from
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
| `spec_v1_3/tests` | 2037 passed, 17 subtests passed |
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

19,000 documents (500 in each of the 38 packs). 18,995 are identical. The other 5 (code-go 1, code-java 1, code-js-ts 2, code-rust 1) differ only
in the placeholder: `DA-E3-003` or `DA-E3-004` masked a key there, and v1.3 writes `<SECRET>` where v1.2 wrote `EXAMPLE_SECRET`. With that one string
mapped, all 19,000 are equal: the key rule `DA-E3-005` changes none, since no key is in the sample packs beyond what the code rules already mask.

## Four real parts (`real_part_keys.txt`)

```bash
python -I teams/01-data-a/spec_v1_3/scripts/real_part_keys.py --out result.json <part.parquet> ...
```

Parts: `train/math-megamath/part-00000`, `train/en-nemotroncc/part-00001`, `train/code-js-ts/part-00001`, `train/code-python/part-00000`
(127,811 rows).

- v1.2 and v1.3 give the same output on 127,724 of them. 87 differ, all in the two code packs. 83 differ only in the placeholder (code-js-ts 27,
  code-python 56): `DA-E3-003` or `DA-E3-004` masked a key and v1.3 writes `<SECRET>` where v1.2 wrote `EXAMPLE_SECRET`. The other 4 are the key rule,
  all in code-python: a PEM header with no END line. v1.2 keeps the header; v1.3 masks it, and the base64 line after it in one document. The text after
  it is kept (23, 23, 19 and 216 characters removed). No document differs for any other reason.
- Cleaned text holding one of the shard writer's five key patterns: v1.2 4, v1.3 0, in all four parts.
- In math-megamath 00000 (49 documents) and en-nemotroncc 00001 (265), which the old writer left out as `secret`, no kept document holds a key pattern
  after cleaning with v1.2 or v1.3. Those documents were e-mail only, and e-mail handling is not changed in R6.
- The first version of the card cut a PEM header with no END line to the end of the text and removed up to 15,887 characters of these
  four documents. This run found it; the fix is commit `a37e9f7c` and test `test_a_pem_header_named_in_code_is_masked_and_the_code_after_it_is_kept`.

## The placeholder (TSAI, review of #1342)

v1.3 first wrote `EXAMPLE_SECRET` (14 bytes) for a masked key, from `DA-E3-003`, `DA-E3-004` and `DA-E3-005`. It now writes `<SECRET>`, exactly 8 bytes,
from all of them (commit "one placeholder for every masked key"). Test file `test_clean_v1_3.py`, section "the placeholder":
- 8 forms of key on all 38 packs through `clean()`: the placeholder is there once, in place of the key, and neither the old string nor any part of the
  key is left. A document another rule drops is not tested (on some Indic packs and sci-finepdfs a Latin key drops it), and neither is ind-sa-fw2, where
  `DB-H3-001` deletes a Latin line of 25 or more characters before the key rule runs.
- 7 forms inside code on every code pack (seed, assigned value, Pusher, Stripe, SendGrid, JWT, AWS) through `clean()`.
- The old string is in neither `clean.py` nor the sheet. The placeholder is not matched again (idempotent).
- One difference from v1: a key used as a name (`<key> = "<value>"`) no longer makes the value a secret, because `>` ends the name. Test `test_e4_a_masked_key_used_as_a_name_no_longer_makes_the_name_word`.
- `DA-B4-009`'s `<KEY>` to `EXAMPLE_KEY` and `<PASSWORD>` to `EXAMPLE_PASSWORD` are privacy markers already in the text, not masked keys. They are not changed.

## Not covered

- Gold cannot test the key rule on the five packs without a gold file. The sample comparison and the unit tests (one key of each type on all 38 packs) are what covers them.
- The key rule changes nothing in the sample packs, so the sample runs show that it does no harm there; the unit tests show that it masks. The real-part run shows it on 4 code-python documents.
