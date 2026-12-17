# G3 tokenizer card: p1536 (frozen) and the final dictionary (indic3)

> 15 Dec: the main run reads its token ids from the **final dictionary, indic3** (`v5p-top1m-indic3-forced6-2026-12-06`, V = 1,287,967), written by **encoder v2**. Its rows 0 to 131,071 are p1536, unchanged. Section 0 below has its pins, its layout and Team 3's checks. Sections 1 to 8 describe p1536, the base layer, and stay as they were.

> 15 Nov: TSAI froze p1536 (e6b93a93…a64b), replacing C3 from Gate 2 (#443). Token ids are identical and eos stays 130822. p1536 mean Indic FLORES is −24.81% (#436). The C3 sections below are kept for history.

Frozen at Gate 2 (#340, #443). Token ids never change without a TSAI approval.
Cite this card with the sha below. Every number links to the PR or file it comes from.

| Field | Value |
|---|---|
| Name | p1536 |
| File | `tokenizer.json` (8 MB, not in the repo: over pr-guard's 5 MB limit) |
| sha256 | `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b` |
| Pinned in | `release/SHA256SUMS` (#504) |
| Rebuild | `train/rebuild_cand.py` (p1536); TSAI rebuilt it and got the same sha |
| Type | byte-level BPE, Hugging Face `tokenizers` format |
| Base | BrahmicTokenizer-131K (`theschoolofai/BrahmicTokenizer-131K`, commit `7dfcf398`) |
| Owners | Team 3 Tokenizer. Card: @rjvim |

## 0. The final dictionary: indic3

The training shards of the main run carry indic3 ids. They are written by encoder v2 (the production encoder, run by Team 1's shard writer) from the dictionary below. p1536 (sections 1 to 8) is its first 131,072 rows.

### 0.1 Pins

The same values as `encoder_checks/dict_checks.py` on main (#1509), listed in `encoder_checks/README_indic3_validation.md`. Check any copy against them.

| Field | Value |
|---|---|
| Version | `v5p-top1m-indic3-forced6-2026-12-06` |
| dictionary_sha256 (MANIFEST digest) | `12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584` |
| Rows (V) | 1,287,967 (ids 0 to 1,287,966). The output head pads to 1,288,064 |
| EOS | 130,822, the same id as p1536 |
| Encoder v2 binary (Linux x86_64) | `f88045b11fb765172cebb7c0cab4eb6e5d8eb6fd4eb9b3b952010834359b1b44` |
| Plain byte table | `byte_table_lengths.u8` `41559201…`, `byte_table_bytes.bin` `fec73056…`, `byte_table_offsets.u32` `b3c8fc19…` |
| Golden ids (`golden_in.jsonl`, EOS off) | `5aeabfd2528340985b087838253fea76e52a5a604ecb9406e18255fb4e628b98` |
| Recipe | #1510 (open): builder, packaging, the Rust encoder source and golden tests |
| Files | not in the repo. TSAI shares the archive (dictionary, byte table, encoder v2) by a signed link that expires; ask TSAI for a fresh one. Check it with its `BUNDLE_SHA256SUMS.txt` and `dictionary/SHA256SUMS` |

### 0.2 Layout

| Ids | Rows | What |
|---|---:|---|
| 0 to 131,071 | 131,072 | p1536, unchanged: EOS 130,822 and the 356 specials keep their ids (check D3) |
| 131,072 to 1,131,071 | 1,000,000 | dictionary units, each 1 to 32 bytes (check D6) |
| 1,131,072 to 1,131,083 | 12 | the forced rows, in a fixed order (check D7) |
| 1,131,084 to 1,287,966 | 156,883 | extra Indic rows per script, as `variant_rule.json`: Devanagari 40,000, Bengali/Assamese 20,000, Gurmukhi 13,742, Gujarati 13,606, Odia 15,022, Tamil 13,517, Telugu 14,607, Kannada 14,506, Malayalam 11,883 (check D8) |

Things to know:
- **Duplicate rows.** 85,488 ids repeat the bytes of an earlier row, so the dictionary has 1,202,479 distinct row strings (check D10; the list is `duplicate_rows.tsv` in #1510). A Hugging Face `tokenizer.json` of the dictionary can hold each string once only.
- **Encode with encoder v2.** Text encoded with an HF `tokenizer.json` does not give the ids encoder v2 writes above p1536. Tools that score text by its ids must refuse a tokenizer above 131,072 ids or take encoder v2's ids (Team 9 since #1945; Team 12's `quantize_eval.py` in #2066).
- **Byte table.** The plain byte table (lengths, bytes, offsets) has the same rows as the dictionary (check D5). Read it, not a pickle.

### 0.3 Team 3's checks: all PASS

| Check | Result | PR |
|---|---|---|
| Pins in `dict_checks.py`: version, digest, encoder v2, V, forced and extra rows, byte table | merged | #1509 |
| `dict_checks.py` on the released archive with encoder v2: D1 to D10, E1, E3 to E6 | PASS, 0 failed (`encoder_checks/results_dict_indic3_encoder.md`) | #1707 |
| The same with sample-1pct: encoder v2 round trip per pack (E1) | PASS (`encoder_checks/results_dict_indic3_sample1pct.md`) | #1722 |
| Release validation: checksums, dictionary, encoder and corpus checks in one run | PASS, 0 failed (`encoder_checks/results_indic3_release_validation.md`) | #1753 |
| What to do when the encode step breaks during the run | runbook (`RUN_BREAKDOWN.md`) | #1855 |

Not yet: the held-out round-trip checks C2/C3 need sample v0, which is private (#1753, section 7). The rechecks on the main run's own shards follow when the main run writes them.

### 0.4 Unigram counts

`counts/` holds p1536's counts (131,072 ids), for the KAS log-prior. The final dictionary's counts file is made by Team 4's `teams/04-ke2/src/unigram_counts.py` (#2012) in the same format, once TSAI names the shards to count (#1989).

## 1. How to load (p1536)

```python
import hashlib
from tokenizers import Tokenizer

p = "release/tokenizer.json"
assert hashlib.sha256(open(p, "rb").read()).hexdigest().startswith("e6b93a93")
tok = Tokenizer.from_file(p)
ids = tok.encode("नमस्ते दुनिया", add_special_tokens=False).ids + [130822]  # eos per doc
```

- Load the file directly. G6's `BrahmicTokenizer` class pins the baseline sha (`01d968a7…`) and will not load it.
- `transformers`: put `release/tokenizer_config.json` and `release/special_tokens_map.json` (#407) next to `tokenizer.json`, then `AutoTokenizer.from_pretrained("release/")`.
- Do not add your own NFC/NFKC step. The normalizer is inside `tokenizer.json`.

## 2. Vocabulary

| Item | Value |
|---|---|
| Vocab size | 131,072 (ids 0 to 131,071). Embedding size 131,072 |
| Normal BPE tokens | 130,716 |
| Special tokens | 356 (`special: true` in `added_tokens`) |
| Merges | 130,460 |
| Byte tokens | ids 0 to 255 (any byte sequence encodes, no `<unk>` in practice) |
| Max token length | 32 bytes (G4 check, #372) |
| Cross-script merges | none (baseline rule kept) |
| Raw-byte collisions | 0 at P=32/64 (G4, Avnish, #372) |

How C3 was built (`train/c3_s0_manifest.json`, #195):
1. **o200k swap** (#166): 13,850 base tokens that were never used in the usage audit were replaced with English and code tokens from o200k. English and code got back to baseline level.
2. **slots_v2**: per-script merge budget, chosen on held-out FineWeb-2 text, not on FLORES.
3. **normalizer v1** (#134), see section 3.
4. **Text mix** `mix_s0.json`: Devanagari from corpus60 + sample v0; Gu, Or from sample v0; other scripts from corpus60. Sample v0 has no Pa or As text.

C1 (swap only) −16.28%, C2 (+slots) −16.47% and C3 −17.10% mean Indic all passed. C3 was picked for the best Indic mean (`freeze_report.md`).

## 3. Normalizer (v1, #134)

Runs inside `tokenizer.json`, before pre-tokenization.

| Rule | Why |
|---|---|
| NFC | NFD input cost +2 to +4% tokens on Bn, Ta, Ml, Or |
| Malayalam old chillu (consonant + virama + ZWJ) → atomic chillu (ൻ ർ ൽ ൾ ൺ ൿ) | −5% tokens on Malayalam |
| Bengali / Gurmukhi nukta re-join (e.g. য + ় → য়) | one form for the same letter |

Things to know:
- `decode(encode(x)) == normalizer(x)`, not always `x`. Bn/Pa nukta text and Ml old chillu come back in the normalized form. Round-trip checks must compare against the normalized text.
- Other tools that drop the normalizer get different ids on that text. llama.cpp GGUF (#427, G12): ids match once the normalizer is applied first. One known gap remains: llama.cpp's pre-tokenizer treats ASCII case classes differently, which changed 9 tokens on 1 Cyrillic line in the test set. Accepted for Gate 2.
- ZWJ/ZWNJ are kept (no stripping).

## 4. Special tokens

Source of truth: `added_tokens` in `tokenizer.json`. Roles: `release/SPECIAL_TOKENS.md` (#407).

| Role / use | Token | Id |
|---|---|---|
| **eos** (end of every document in pretraining shards) | `<\|endoftext\|>` | 130822 |
| bos (not added by default) | `<\|begin_of_text\|>` | 130725 |
| pad | `<\|pad\|>` | 130726 |
| unk (never emitted by byte-level BPE) | `<\|unk\|>` | 130727 |
| Chat turn start | `<\|im_start\|>` | 129994 |
| Chat turn end (turn marker, not eos) | `<\|im_end\|>` | 130816 |
| Tool call open / close | `<\|tool_call\|>` / `<\|/tool_call\|>` | 130773 / 130825 |
| Tool result open / close | `<\|tool_result\|>` / `<\|/tool_result\|>` | 130774 / 130826 |
| Think open / close | `<\|think\|>` / `<\|/think\|>` | 130823 / 130824 |
| Old baseline eos (special, no role, do not use) | `<\|end_of_text\|>` | 36 |

Reserved blocks (same ids as v0, #107):

| Ids | Block | State |
|---|---|---|
| 130822 to 130885 | `g10_slot_00..63` | 00 to 04 used (rows above, #173); 05 to 63 free for Team 10 |
| 130886 to 130917 | `lang_slot_00..31` | free (no language tags in shards v0) |
| 130918 to 130949 | `ctrl_slot_00..31` | free |
| 130950 to 131071 | `reserved_128..249` | free |

Rules:
- `add_bos_token` and `add_eos_token` are false. The shard writer appends 130822 itself.
- Filling a free slot means renaming the string only: same id, `special: true` kept, and a TSAI approval after the freeze.
- Literal special strings in raw text (for example `<|im_start|>` inside web or code text) are turned into special ids by HF `tokenizers`. Shard writers must check that no special id appears inside a document, only the final eos.
- Chat format and vLLM parser check: `results/chat_format_check.md` (Task 5). TODO: link when merged.

## 5. Scores per language

### 5.1 FLORES-200 fertility (tokens per whitespace word, dev+devtest, no BOS)

Harness: `harness/run_harness.py` (#276, #305). Baseline = BrahmicTokenizer-131K. Lower is better.

| Lang | Baseline | C3 | Change | Reproduced by |
|---|---|---|---|---|
| Odia (Or) | 4.1287 | 2.4861 | −39.78% | Deepjyoti Saha |
| Punjabi (Pa) | 2.5955 | 2.0129 | −22.45% | Raghav Tayal |
| Marathi (Mr) | TODO | TODO | −18.58% | Rahul Uniyal |
| Tamil (Ta) | 3.1166 | 2.5927 | −16.81% | Stephen Raj Arokiasamy |
| Kannada (Kn) | 3.2734 | 2.7469 | −16.08% | Vijay Patil |
| Telugu (Te) | 3.0292 | 2.5531 | −15.72% | Pritish Nayak |
| Malayalam (Ml) | 3.4738 | 3.0324 | −12.71% | Stephen Raj Arokiasamy |
| Gujarati (Gu) | TODO | TODO | −2.9% | |
| Hindi, Bengali, Assamese, other rows | TODO | TODO | TODO | |
| **Mean Indic (12)** | **2.8355** | **2.3505** | **−17.10%** | all rows match COMPARE.md |
| English (En) | 1.2352 | 1.2334 | −0.15% | |

TODO before merge: copy the missing rows from `COMPARE.md` (C3 sample-v0 section).

C3 beats the baseline on all 12 FLORES Indic languages. Every rotator number above matches COMPARE.md exactly (max abs diff 0.0000).

### 5.2 Code and other suites

| Suite | Metric | Baseline | C3 | Change |
|---|---|---|---|---|
| HumanEval | tokens per char | 0.2951 | 0.2953 | +0.07% |
| MBPP | tokens per char | 0.3195 | 0.3203 | +0.25% |
| IN22-Gen (#390, Nitin) | fertility | 3.0792 | 2.5990 | −15.6% |
| FineWeb-2 held-out check split (mean Indic) | fertility | | | −17.54% |
| FineWeb-2 Telugu web (189 docs, Pritish) | fertility | 2.9790 | 2.5237 | −15.28% |

### 5.3 Model-side scores (TODO, from TSAI)

| Item | Value |
|---|---|
| bits per byte (TSAI bpb test, Gate 2) | TODO: TSAI number |
| Per-language bpb | TODO |

### 5.4 Yardsticks (not candidates)

| Tokenizer | Telugu FLORES | English | Note |
|---|---|---|---|
| C3 | 2.5531 | 1.2334 | |
| Sarvam-1 | 2.1321 | | leads C3 on Te by 16.5% on FLORES, 6.2% on web text |
| Vemana (Udgam Labs, Te only) | 1.73 (#366) | 2.31 | Telugu-only vocab, +87% on English |

No outside tokenizer passes the bar: every one that beats C3 on Indic (Gemma-4, Sarvam-30B, Sarvam-1) is at least 13% worse on code (`freeze_report.md`).

## 6. Speed and round trip

| Check | Result | Source |
|---|---|---|
| Round trip, held-out text, 38 packs, 13,154 docs | 0 failures (normalizer changed 406 docs, expected) | #305, Riya |
| Round trip on the returned token shards, 1,000 docs per domain | 1,000 docs, 1 domains, 5 shards: 0 failures (ids, EOS, normal form) | Task 4, `results/roundtrip_shards.md` |
| Encode speed, 1 CPU core, 1 GB per domain | TODO: Task 3, `results/speed_v1.md` | |
| Speed vs BrahmicTokenizer-131K | TODO: rotation R1/R2 files | rotation members |

## 7. Known limits

- **Training text:** sample v0 has no Pa or As, so those scripts' merges come from corpus60.
- **Gujarati check split:** about 2.5% line overlap with the training sample, so Gu held-out gains may be slightly optimistic. FLORES Gu is unaffected.
- **Dravidian:** still the largest gap to Indic-specialised tokenizers (Te 2.55 vs Sarvam-1 2.13). 31 to 43% of Dravidian tokens start with a matra or virama (`tokenizer-weakspots` analysis). Next work, if TSAI allows a change: C4 plan.
- **Normalizer outside HF:** tools that skip it (GGUF, custom Rust/C++) must apply NFC + chillu + nukta first. llama.cpp ASCII case-class gap: 9 tokens on 1 line (#427).
- **Eval sets** (FLORES-200, IN22, HumanEval, MBPP, GSM8K) were never used for training. FLORES was used to compare candidates; the slot split was chosen on held-out FineWeb-2.
- **Windows:** use `PYTHONUTF8=1`; LF line endings for hashed files (#330).

## 8. History

| Version | sha256 | What | PR |
|---|---|---|---|
| baseline | `01d968a7…` | BrahmicTokenizer-131K | |
| v0 | `2de039f2…f8e5` | reserved slots named, same ids | #107 |
| v0.1 | `a33c9907…e578` | Team 10 chat markers in `g10_slot_00..04` | #173 |
| C3 sample-v0 | `15468e66…ddc3` | o200k swap + slots_v2 + normalizer v1, retrained on sample v0 | #195, #340 |
| p1536 (frozen) | `e6b93a93…a64b` | pruned o200k candidate, same ids as C3 | #414, #436 |
| Special-token roles | (config only, ids unchanged) | eos 130822, bos, pad, unk | #407 |
| indic3 (final dictionary) | dictionary_sha256 `12940dda…9584` | 1,287,967 rows: p1536 + 1,000,000 units + 12 forced + 156,883 extra Indic rows; encoder v2 `f88045b1…1b44` (section 0) | #1510, #1509 |
