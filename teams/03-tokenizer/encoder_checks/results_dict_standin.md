# Checks on the encoder with the production dictionary (Lab 6, Team 3)

**Result: PASS** on a stand-in dictionary (ours, not KE2’s) and the reference encoder. Dictionary sha256 `548a19178e736c95b0b4c2d6d34ddf5a9c3f7d8bba1b49ec70abd22148224d49`; p1536 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`; tokenizers 0.23.3, CPU.

| check | result | detail |
|---|---|---|
| D1 dictionary sha256 starts with 457fea39 | NOTE | 548a19178e736c95… (stand-in, not KE2's) |
| D2 ids 131,072.. contiguous; rows == 1,131,084 | PASS | 1,000,000 units + 12 placeholders + 131,072 = 1,131,084 rows |
| D3 specials and EOS: no unit uses a special or non-base id; EOS row unchanged | PASS | 356 special ids in p1536, 0 units use one |
| D4 every unit >= 2 base ids; no repeated group | PASS | 0 short, 0 repeated |
| N1 NOTE: row bytes above 131,072 | NOTE | longest 96 bytes; 12,739 rows above 32 (p1536's longest, KAS MAX_POS) |
| N2 NOTE: placeholder rows | NOTE | 1131072 '<EMAIL>', 1131073 '<PHONE>', 1131074 '<ADDRESS>', 1131075 '<SECRET>', 1131076 'EXAMPLE_SECRET', 1131077 'EXAMPLE_PASSWORD', 1131078 'EXAMPLE_KEY', 1131079 'AUTHOR', 1131080 'user@example.com', 1131081 '<NAME>', 1131082 '<KEY>', 1131083 '<PASSWORD>' |
| D5 byte table row == p1536 / join of base bytes / placeholder text | PASS | 1,131,084 rows, 0 broken |
| E1 round trip: bytes(encode(x)) == normalizer(x); ids < rows; no special id | PASS | 11,223 docs in 37 packs: 0 round-trip, 0 out-of-range, 0 special |
| E2 units expanded == p1536 ids | PASS | 11,223/11,223 docs |
| E3 determinism: encode_batch == encode == fresh process | PASS | id stream sha256 a1ea18db2f22ff16… |
| N3 NOTE: p1536 tokens / tokens | NOTE | 1.980x overall (briefing: about 1.67x with KE2's dictionary) |

The stand-in is the 1,000,000 most frequent 2- and 3-grams of p1536 ids in sample-1pct (`--build-stand-in`, same sha256 on every build) plus cleaner v1.3's 12 mask strings. It is built from the same documents it is tested on, so the ratios below are in-sample and say nothing about KE2's dictionary. What this run shows: the checks run at the production size (1,131,084 rows) in about a minute on CPU.

| pack | docs | p1536 tokens | tokens | p1536 / tokens |
|---|---:|---:|---:|---:|
| fixture | 23 | 360 | 259 | 1.39 |
| cadj-commits | 753 | 329,763 | 153,217 | 2.152 |
| cadj-notebooks | 157 | 340,879 | 157,241 | 2.168 |
| cadj-stackexchange | 416 | 361,859 | 184,656 | 1.96 |
| code-cpp | 550 | 957,943 | 422,823 | 2.266 |
| code-go | 769 | 742,584 | 334,664 | 2.219 |
| code-java | 848 | 814,265 | 362,845 | 2.244 |
| code-js-ts | 1,179 | 910,201 | 419,574 | 2.169 |
| code-python | 733 | 830,757 | 390,763 | 2.126 |
| code-rust | 587 | 841,098 | 367,242 | 2.29 |
| en-dclm | 606 | 749,977 | 435,451 | 1.722 |
| en-fineweb-edu | 718 | 729,898 | 424,522 | 1.719 |
| ind-bn-fw2 | 108 | 55,803 | 35,816 | 1.558 |
| ind-bn-sangraha-v | 100 | 74,411 | 48,718 | 1.527 |
| ind-gu-fw2 | 231 | 174,118 | 107,718 | 1.616 |
| ind-hi-fw2 | 139 | 81,472 | 45,125 | 1.805 |
| ind-hi-hplt | 86 | 79,027 | 43,563 | 1.814 |
| ind-hi-indiccorp | 1,111 | 98,626 | 56,072 | 1.759 |
| ind-hi-sangraha-s | 75 | 43,246 | 23,452 | 1.844 |
| ind-hi-sangraha-v | 146 | 77,100 | 43,304 | 1.78 |
| ind-kn-fw2 | 78 | 45,378 | 30,992 | 1.464 |
| ind-kn-sangraha-s | 53 | 42,277 | 26,345 | 1.605 |
| ind-kn-sangraha-v | 87 | 56,048 | 38,349 | 1.462 |
| ind-ml-fw2 | 191 | 153,873 | 102,010 | 1.508 |
| ind-mr-fw2 | 115 | 76,166 | 49,529 | 1.538 |
| ind-mr-sangraha-v | 123 | 64,279 | 41,455 | 1.551 |
| ind-or-fw2 | 340 | 158,212 | 99,170 | 1.595 |
| ind-sa-fw2 | 60 | 246,181 | 122,751 | 2.006 |
| ind-ta-fw2 | 69 | 54,887 | 37,555 | 1.462 |
| ind-ta-sangraha-s | 44 | 44,996 | 27,231 | 1.652 |
| ind-ta-sangraha-v | 69 | 41,128 | 27,799 | 1.479 |
| ind-te-fw2 | 56 | 48,308 | 30,147 | 1.602 |
| ind-te-sangraha-s | 45 | 123,149 | 65,389 | 1.883 |
| ind-te-sangraha-v | 87 | 86,743 | 55,184 | 1.572 |
| math-finemath | 270 | 313,591 | 152,607 | 2.055 |
| math-megamath | 143 | 162,021 | 82,710 | 1.959 |
| sci-finepdfs | 58 | 300,888 | 161,189 | 1.867 |
