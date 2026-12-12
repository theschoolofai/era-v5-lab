# Dictionary recipe: how the final dictionary is built and checked (KE2, 6 Dec 2026)

This folder is the draft of one pull request that publishes the recipe for the final dictionary `v5p-top1m-indic3-forced6-2026-12-06` (`dictionary_sha256` 12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584, 1,287,967 rows, EOS id 130,822). It holds scripts, the encoder source, the manifest and the golden files. It does not hold the dictionary archive (110,426,139 bytes, sha256 6a97af187e332ba5f6a24a97c372bf62fc88524001cac106c6ee3d6a0de00714) or any binary, and it holds no licence table: both wait for the licence check.

Every command below was copied from a script header or from the build scripts that were run. Anything that could not be confirmed from the files is marked TO CONFIRM. There is no invented output in this file.

## The id space (one block, final)
- ids 0 to 131,071: the 131,072 p1536 tokenizer rows, unchanged (EOS `<|endoftext|>` is id 130,822, all 356 specials keep their ids);
- ids 131,072 to 1,131,071: the 1,000,000 learned units in training-count order;
- ids 1,131,072 to 1,131,083: the 12 forced placeholder rows, in this order: `<EMAIL>` 1131072, `<PHONE>` 1131073, `<ADDRESS>` 1131074, `<NAME>` 1131075, `<ID>` 1131076, `<SECRET>` 1131077, then the same six with one leading space: ` <EMAIL>` 1131078, ` <PHONE>` 1131079, ` <ADDRESS>` 1131080, ` <NAME>` 1131081, ` <ID>` 1131082, ` <SECRET>` 1131083;
- ids 1,131,084 to 1,287,966: the 156,883 extra Indic rows (Devanagari 40,000, Bengali-Assamese 20,000, Gurmukhi 13,742, Gujarati 13,606, Odia 15,022, Tamil 13,517, Telugu 14,607, Kannada 14,506, Malayalam 11,883), ascending unit order;
- V = 131,072 + 1,000,000 + 12 + 156,883 = 1,287,967. Padded to a multiple of 128 for the head: 1,288,064 rows. No row is longer than 32 bytes.

## Layout
- `builder/`: `build_tok_v5p.py` (merge rounds over the build text), `dump_tables.py` (encoder tables of the base dictionary), `dump_tables_indic3.py` (the table dump of the final dictionary: base rows plus the extra Indic rows, dictionary-order id space).
- `package/`: `build_final_indic3.sh` (the full recipe for the final package), `package_dictionary.sh`, `make_dictionary_manifest.py`, `unit_encode_forced_ref.py` (the slow Python reference encoder).
- `encoder/`: Rust crate `supertok_enc` (`Cargo.toml`, `Cargo.lock`, `src/`, `tests/` with the golden tests; the 11 forced-row test texts (about 17 MB, built from the build text) are NOT in the PR, only their names, sizes and sha256 in `tests/forced_files.sha256` and `tests/forced_files.sizes`).
- `golden/`: `golden_in.jsonl` (21,417 bytes, sha256 b0af9f42711ff109b5931a98c3d5acffa5c178843ebd20af4e9b58a1738435cf) and `golden_ids.sha256` (content 5aeabfd2528340985b087838253fea76e52a5a604ecb9406e18255fb4e628b98: the sha256 of the uint32 ids the encoder writes for `golden_in.jsonl`, EOS off).
- `docs/`: `MANIFEST.json`, `spec.json`, `SHA256SUMS` of the final package and `variant_rule.json` (the rule that chose the extra Indic rows).

## Environment variables the scripts read (no path of any machine is inside the scripts)
`TOKENIZER_P1536` (the frozen p1536 tokenizer.json, sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b), `SRC` (folder of the base build: `spec.json`, `units.tsv`, `merges.npz`, `units_full.tsv`), `V5_SRC` (folder with the `v5` python package, used for `v5.data.tokenizer_p1536.token_bytes`), `SUPERTOK_ENC` and `ENC_DIR` (the encoder binary and folder for the golden tests), `ROOT` (the build text), `TABLES`, `SRC_DIR`, `DATA_DIR` (reference encoder and golden tests).

## Step 1. Build the base units
`builder/build_tok_v5p.py`, parameters from environment variables: `CAP` (byte cap 32), `ROUNDS` (300), `MM` (6,000 merges per round), `T_LONG` (24), `OUT`, `ROOT`, `TOKENIZER_P1536`. Values recorded in the production build: 300 merge rounds, byte cap 32, 8,454,290 atoms in the final tables, the atom regex in `docs/spec.json`; the dictionary keeps the top 1,000,000 units by training count. TO CONFIRM: the exact pack list and megabytes per pack of the build text (1,338.2 MB over 35 packs, listed per domain in INDIC_QUOTA_PLAN_5Dec.md) and the exact environment of the production run; the run line itself was not kept in a file.

## Step 2. Tables, package twice, compare (one script)
```bash
PY=python3 SRC=<base build folder> TOKENIZER_P1536=<tokenizer_p1536.json> V5_SRC=<folder with the v5 package> \
PROD_PKG=<unpacked base package> PIPELINE_DIR=package ENCODER=<supertok_enc binary> \
bash package/build_final_indic3.sh <workdir>
```
It runs `builder/dump_tables_indic3.py` with FLOOR=20000 DEV=40000 BEN=20000 (rule in `docs/variant_rule.json`: the seven scripts Gurmukhi, Gujarati, Odia, Tamil, Telugu, Kannada and Malayalam are raised to a floor of 20,000 kept rows each, Devanagari gets +40,000 and Bengali-Assamese +20,000 by training count, rows of 32 bytes or fewer), writes `spec.json` with the corrected `row_layout` sentence, and runs `package/package_dictionary.sh` twice into two folders; the two archives and the two `.dictionary_sha256` files must be equal (`cmp`). The final package was built this way on 6 Dec 2026 and the check printed TWICE_SAME_ARCHIVE and TWICE_SAME_DICT_SHA. What the package script does: it copies the nine table files, writes the golden ids with the encoder's own `docs` mode, writes `MANIFEST.json` through `make_dictionary_manifest.py`, verifies the package as a worker does (it imports `Dictionary` and `UnitTokenizer` from the data pipeline's `tokenize_stage` module, which is not in this folder: TO CONFIRM where that module is published) and builds a deterministic archive (sorted names, fixed mtime, gzip -n). TO CONFIRM: the script that first wrote `uni.txt` (the Unicode class tables); the build reuses the file of the base package. The same tables built three times gave the same archive (INDIC_VARIANT_RESULTS_5Dec.md).

## Step 3. Build the encoder
`cargo build --release` in `encoder/` (crate `supertok_enc` 0.1.0, edition 2021, dependencies in `Cargo.toml`, versions fixed by `Cargo.lock`). TO CONFIRM: the Rust toolchain version. The final manifest records `built_with_encoder_sha256` f88045b11fb765172cebb7c0cab4eb6e5d8eb6fd4eb9b3b952010834359b1b44 (encoder v2, with the long-lived `serve` mode); the dictionary sha does not depend on the binary.

## Step 4. Golden checks
`golden/golden_ids.sha256` must equal the sha256 of the ids the encoder writes: `supertok_enc docs unit <tokenizer_p1536.json> golden/golden_in.jsonl <out.bin> 2 <tables dir>`, then `sha256sum out.bin`. Further tests in `encoder/tests/`: `golden_docs.py`, `golden_serve.py`, `golden_p1536_layout.py` (run with the environment variables above) and the Python reference `package/unit_encode_forced_ref.py` against the Rust encoder on the forced-row test texts listed in `encoder/tests/forced_files.sha256` (TO CONFIRM: where those texts are published, or a small replacement set written by hand, and the exact command line of each test: see the `usage:` line at the top of each file).

## MANIFEST format
`MANIFEST.json` keys: `dictionary_version`, `vocab_size` (1,287,967), `eos_token_id` (130,822), `id_space`, `forced_placeholders` (the 12 strings), `files` (sha256 and size of every shipped file), `sources` (sha256 and size of `units.tsv` and `merges.npz`, which are not shipped) and `built_with_encoder_sha256` (outside the hashed body). `dictionary_sha256` is the sha256 of the canonical manifest body.

## Forced rows
Matched first, leftmost, optional single leading space, never merged. See DICT_FACTS_FOR_TEAM3_6Dec.md for the encoder behaviour.
Packaging requirement for any tokenizer.json export (tested 6 Dec 2026 against Team 5's `raw_token_bytes` and Team 4's `raw_bytes_for_id`, and against the Hugging Face library): write every row as a vocabulary piece at its own id in the byte-level alphabet (the space byte is U+0120), the forced rows included, so the six leading-space rows (ids 1131078 to 1131083, bytes 8, 8, 10, 7, 5, 9) are "\u0120<EMAIL>" and so on; the six without a space are "<EMAIL>" and so on (7, 7, 9, 6, 4, 8 bytes). Do NOT write forced rows as added tokens: the library renumbers an added token that has no vocabulary entry (to 1202471 and up) and a loader reads an added token as literal utf-8 (an added token with U+0120 in its content has the wrong bytes). A plain space in a vocabulary piece is a loader error. `package/check_exports.py` checks bytes and ids.

## Step 5. Exports for the teams that read the bytes of every id
- `package/export_byte_table.py UNITS_BYTES.pkl OUTDIR` writes the plain byte table (`byte_table_lengths.u8`, `byte_table_bytes.bin`, `byte_table_offsets.u32`, `byte_table.sha256`; sha256 of the final dictionary's three files in `docs/byte_table.sha256`). `load_byte_table(dir)` in the same file reads it with numpy only. Team 4's table builder and Team 5's head and embedding read this table; the pickle `units_bytes.pkl` stays an internal build file.
- `package/export_tokenizer_json.py BYTE_TABLE_DIR BASE_TOKENIZER_P1536.json OUTDIR` writes a tokenizer.json for the 1,202,479 distinct row strings (base pieces, new pieces in the byte-level alphabet at their own ids, the 8 forced rows without a duplicate included as vocabulary pieces, form A: the Hugging Face library renumbers added tokens, so forced rows are not written as added tokens) and `duplicate_rows.tsv` for the 85,488 rows that repeat the bytes of an earlier row (a tokenizer.json cannot hold two ids for one string).
- `package/check_exports.py BYTE_TABLE_DIR EXPORT_DIR TEAM5_RAW_VOCAB_PY TEAM4_SRC_DIR` runs the real `raw_token_bytes` of Team 5 and `raw_bytes_for_id` of Team 4 on every id with an entry and compares with the byte table. Result on the final dictionary: 1,202,479 ids checked, 0 byte mismatches against each loader, 0 ids that differ between the file and the Hugging Face library, 85,488 duplicates listed by design.
- Derivation and regeneration (nothing here is pinned in the manifest): the three byte-table files and `duplicate_rows.tsv` are derived from `tables/units_bytes.pkl` of the final package, whose sha256 is in `MANIFEST.json`, by the two export scripts. `dictionary_sha256` stays 12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584 and is not changed by them. To regenerate and compare with `docs/byte_table.sha256`:
```bash
python3 package/export_byte_table.py <package>/tables/units_bytes.pkl <out_bt>
python3 package/export_tokenizer_json.py <out_bt> <tokenizer_p1536.json> <out_tj>
python3 package/check_exports.py <out_bt> <out_tj> <teams/05-architecture/harness/week2/raw_vocab.py> <teams/04-ke2/src>
sha256sum <out_bt>/byte_table_*     # must equal docs/byte_table.sha256
sha256sum <out_tj>/duplicate_rows.tsv   # adf36a81e97edbc4fb9f19b8b68ba56eb6d3aee6f8f07ae40af43f7b9c678640
```
`docs/duplicate_rows.tsv` (85,488 lines, 1,144,732 bytes) is in the PR; `tokenizer.json` (about 37 MB, sha256 6d1970efb898b226e08aa1bf80126a4a480836f5f2e32c3df3e46aa88f607a0f as produced on 6 Dec 2026) and the three `.bin`/`.u8`/`.u32` byte-table files (about 22 MB) are release files after the licence check, not in the PR. The units_bytes.pkl is an internal build file and is never loaded by readers (a pickle runs code when loaded).

## Digests in the shards (confirmed by TSAI on 6 Dec 2026, formula from `tokenize_stage.manifest_digest`)
- `dictionary_sha256` = sha256 of the canonical JSON of `MANIFEST.json` without its own `dictionary_sha256` and without `built_with_encoder_sha256` (the encoder build is information, not part of the dictionary): `hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()` with the default `ensure_ascii`. `package/make_dictionary_manifest.py` writes it; any loader recomputes it and refuses a mismatch. Final value 12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584.
- The shard `.bin` header is 256 little-endian int32 (1,024 bytes): slot 0 magic 20261025, slot 1 version 2, slot 2 the token count, SLOTS 3 TO 10 (bytes 12 to 43) the 32 raw bytes of the digest, in order, read back as eight little-endian int32 (`np.asarray(header[3:11], "<i4").tobytes().hex()` equals the 64-hex-digit sha), slots 11 to 255 zero. For this dictionary the digest in slots 3 to 10 is the `dictionary_sha256` above (today the same slots hold the tokenizer.json sha256 in the manifest field `tokenizer_sha256`; the value of that field becomes the dictionary sha).
- The encoder's sha256 (f88045b11fb765172cebb7c0cab4eb6e5d8eb6fd4eb9b3b952010834359b1b44) goes into each part manifest next to it. It is NOT in the header (version 2 has no free slot; slots 11 to 255 must stay zero). TO CONFIRM: the name of that manifest field (suggested `encoder_sha256`).

## Two more golden tests (6 Dec 2026, run on the final dictionary tables with encoder v2, sha256 f88045b1...)
1. Reserved ids (`encoder/tests/golden_serve.py`): the encoder never writes an id from 130,725 to 131,071 (the p1536 special and reserved range; EOS 130,822 is inside it) for ordinary text. The test feeds the literal text of all 347 special tokens and `<|endoftext|>` inside 80 documents through `docs unit` and through `serve`, and asserts that no id of that range appears (with the EOS argument the only allowed one is the EOS appended as the last entry of a document). Run result: no reserved id in 6,237 ids of 80 documents; `SERVE_GOLDEN_PASS 80 documents`.
2. Round-trip flag of `serve ... check` (`encoder/tests/golden_serve_check.py`, input `golden/golden_serve_check_in.jsonl`, expected `golden/golden_serve_check.json`): the reply uses magic 0x53544b32 and each document record has a trailing u32, 1 when the bytes of the emitted ids equal the normalised text; the test asserts the magic, that all 20 flags are 1 (English, 9 Indic scripts, CJK, emoji, combining marks, code, placeholders, `<|endoftext|>`, an empty document, a 400-character word), that the ids equal those of plain `serve`, and that the sha256 of the ids equals the golden (357 ids, efdf967d960992551e16a37d23eeadb5f3e0433555be4c3738cc7debaa2b92be). Run result: `SERVE_CHECK_GOLDEN_PASS`. G1 can use this flag instead of the tokenizers decode.
Command lines: `SUPERTOK_ENC=<binary> TOKENIZER_P1536=<tokenizer_p1536.json> TABLES=<tables dir with units_bytes.pkl> GOLDEN_DIR=golden python3 encoder/tests/golden_serve_check.py` (add `write` to regenerate the golden) and the same variables plus `ENC_DIR=<encoder folder>` for `golden_serve.py` (which also reads the forced-row test texts listed in `encoder/tests/forced_files.sha256`, not in this PR).

## Not in this PR
The dictionary archive, the encoder binary, the 11 forced-row test texts and the licence table of the build text. Each is published after the licence check, with its sha256 recorded here.

## Rules for this PR
