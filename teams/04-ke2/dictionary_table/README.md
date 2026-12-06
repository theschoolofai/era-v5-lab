# KE2's byte table for the final dictionary (T04, 6 Dec 2026)

The final dictionary is `v5p-top1m-indic3-forced6-2026-12-06` (TSAI's draft #1510): `dictionary_sha256` `12940dda…`,
1,287,967 rows (the head pads to 1,288,064), EOS 130,822. Its archive waits for the licence check. Team 4 said it would add
the build command for KE2's byte table the day the file is public: this folder is that command, tested on stand-ins of the
same layout until then.

| File | What it is |
|---|---|
| `build_dictionary_table.py` | Checks an unpacked dictionary package, then writes KE2's byte table (`ke2.tables.ByteTable`, one row per id) and a record of the checks |
| `make_stand_in_dictionary.py` | A stand-in package with #1510's layout and files (not the real dictionary) |
| `stand_in_check.py` | The builder at full size (1,287,967 rows) on two stand-ins, with its time and peak memory |
| `../tests/test_build_dictionary_table.py` | 15 CPU tests |
| `../tests/data/manifest_1510_indic3.json` | #1510's `docs/MANIFEST.json` of the real dictionary (sha256 `04d13221…`, as in #1510's `SHA256SUMS`) |
| `results/` | The stand-in check |

## On the real package, the day it is public

```
sha256sum top1m-v5p-top1m-indic3-forced6-2026-12-06.tar.gz      # 6a97af18… (#1510's README)
tar -xzf top1m-v5p-top1m-indic3-forced6-2026-12-06.tar.gz
python teams/04-ke2/dictionary_table/build_dictionary_table.py \
    --dictionary top1m-v5p-top1m-indic3-forced6-2026-12-06 --out <folder>
```

It refuses any package whose `dictionary_sha256` is not `12940dda…` unless `--expect-dictionary-sha256` names another.

## What it checks

Before anything is written (a failure stops it and names the file or row):
- **P1** `MANIFEST.json`'s `dictionary_sha256` is the sha256 of its body: the manifest without `dictionary_sha256` and
  `built_with_encoder_sha256`, as JSON with sorted keys and no spaces. The module that defines it (`tokenize_stage`) is not
  published (#1510: TO CONFIRM); this rule gives `12940dda…` from #1510's own manifest, and a test pins that.
- **P2** every file the manifest lists has its bytes and sha256. **P3** `tokenizer_p1536.json` is the frozen p1536
  (`e6b93a93…`). **P4** `meta.json`'s V, NG and forced rows match the manifest, and `inv.u32` is the identity (the id
  space is dictionary order).
- **P5** `units_bytes.pkl` is a list of byte strings, read with an unpickler that refuses every class and function, so the
  file cannot run code. (Team 6's `head_v5/time_exact.py` reads it with plain `pickle.load`.)
- **R1** every row is 1 to 32 bytes (the KAS head's `MAX_POS`). **R2** the forced rows (1,131,072 to 1,131,083) are the
  placeholders' UTF-8, in order.

Reported, not refused, because the production head reads `units_bytes.pkl` and the table follows it byte for byte:
- **N1** rows 0 to 131,071 against KE2's frozen p1536 table (`results/tables/p1536-s0/raw_table_P32.npz`, content sha256
  `21072027…`, the table of the bf16 codes and of dry run 2): equal, or each difference counted, special tokens apart.
- **N2** rows that are one zero byte, and ids whose row is another id's (they get one KAS code).
- **N3** the EOS row: whether it is `<|endoftext|>`, and how many other ids share it.

## What it writes

- `raw_table_P32.npz`: `bytes` uint8 (V, 32) and `lengths` int16 (V,), one row per id and no padding (the head pads to
  1,288,064). It is a `ByteTable` of kind `raw` whose `tokenizer_sha256` field holds the `dictionary_sha256`:
  `ByteTable.load(path, tokenizer_sha256="12940dda…")` takes it, and refuses it for the p1536 tokenizer. It is loaded back
  and compared row by row with the package after it is written.
- `dictionary_table.json`: the layout, the checks, N1 to N3, the row-length counts, and the table's content sha256 and file
  sha256.

## The stand-in check (`results/stand_in_check.json`)

Two stand-ins of the final layout: 131,072 p1536 rows, 1,000,000 units (25 of them equal to a p1536 row, as the real
dictionary has such rows), the 12 forced rows, 156,883 extra rows.

| Stand-in | Layout = the final dictionary's | p1536 rows = the frozen table | EOS row | Build |
|---|---|---|---|---|
| plain | yes: units 131,072 to 1,131,071, forced 1,131,072 to 1,131,083, extra 1,131,084 to 1,287,966; head 1,288,064 | 131,072 of 131,072 | `<|endoftext|>`, its own | 4.6 s, 234 MiB peak memory |
| special tokens as one zero byte | yes | 130,716; the 356 others are the special tokens | one zero byte, shared with 356 other ids | 4.5 s, 235 MiB peak memory |

## The tests (`results/test_dictionary_table_cpu.log`)

15 tests: the digest rule gives #1510's `12940dda…` from #1510's manifest; a package gives a table with its rows, one per
id, bound to its `dictionary_sha256` and refused for p1536; the same package gives the same table; the final pin refuses
any other dictionary; a changed file, a missing file or a changed manifest is refused before anything is written; `meta.json`,
`inv.u32` and the tokenizer must match; a pickle that names a function is refused, and so is one that is not a list; an old
protocol pickle gives the same table; a row over 32 bytes, an empty row and a wrong forced row are refused by id; special
tokens as a zero byte are reported, not refused.

Nine deliberate breaks of `build_dictionary_table.py` were each caught: the unhashed keys hashed too (1 test fails); files
not checked against the manifest (1); every pickle class allowed (1); rows of 0 or 33 bytes allowed (2); the forced rows
looked for one id late (6); the table padded to the head's rows (5); the table bound to p1536 instead of the dictionary
(5); the differences from the frozen table not counted (1); `inv.u32` not checked (1).

## Open

1. **The special tokens' bytes in the real package are not known here.** #1510's dump writes rows 0 to 131,071 from
   `v5.data.tokenizer_p1536.token_bytes`, which is not published, and turns any empty row into one zero byte. If the 356
   special tokens come out that way, rows 0 to 131,071 differ from KE2's frozen table in those 356 rows, and EOS shares its
   row, so its KAS code, with 356 other ids. The builder reports N1 and N3; what to do then is TSAI's call.
2. **Team 3's D5 check** (`teams/03-tokenizer/encoder_checks/dict_checks.py`) reads this table's `bytes` and `lengths`,
   but expects 1,131,084 rows and a TSV dictionary; the final dictionary has 1,287,967 rows and ships `units_bytes.pkl`.

## Commands (from the lab root)

```
python -B -m pytest -p no:cacheprovider -q teams/04-ke2/tests/test_build_dictionary_table.py
python -B teams/04-ke2/dictionary_table/stand_in_check.py --json teams/04-ke2/dictionary_table/results/stand_in_check.json
```

They need numpy and pytest; the stand-ins need `teams/03-tokenizer/release/tokenizer.json` and KE2's committed frozen table.
