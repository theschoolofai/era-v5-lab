# Preference set config rows, checked on the pinned files (KE2, 15 Dec 2026)

The rows are in `convert_pref.py`, table `SET_ADAPTERS` (set id -> adapter, Hub id, language, columns, files). Revisions are in `pref_pins_15Dec.json` (format of `--revisions-json`): the Hub head commit on 15 Dec, to be confirmed or replaced by TSAI. Column names, types, row counts and first rows were read from those exact commits (ranged read for parquet, full read for the small jsonl files). Nothing was pushed. Binding policy (TSAI lead, 7 Dec: Hub licence tag decides): the Hub tag column below is what the Hub says today.

| Set id (licence table) | Hub dataset | Pinned commit | File(s) | Rows in file | Hub licence tag | Adapter and columns |
|---|---|---|---|---|---|---|
| rl-ultrafeedback-clean | argilla/ultrafeedback-binarized-preferences-cleaned | 770076f077c4... | data/train-00000-of-00001.parquet | 60,917 | mit | pairs_messages: chosen, rejected (lists of {role, content}, the prompt is their shared first messages), also prompt, source, ratings, models |
| rl-skywork-reward-80k | Skywork/Skywork-Reward-Preference-80K-v0.2 | 9757870d8189... | data/train-00000-of-00001.parquet | 77,016 | NONE on the Hub | pairs_messages: chosen, rejected (message lists), source |
| rl-nvidia-helpsteer3 (new row) | nvidia/HelpSteer3 | f6d145777bcb... | preference/train.jsonl.gz | 38,459 | cc-by-4.0 | scored_pair: context (message list), response1, response2, overall_preference (int -3..3), language, domain |
| rl-nvidia-helpsteer2 | nvidia/HelpSteer2 | 990b2711a361... | preference/preference.jsonl.gz | 9,125 (train 8,677, val 448) | cc-by-4.0 | scored_pair: prompt (string), response_1, response_2, preference_strength (int); only split=train rows are used |
| rl-intel-orca-dpo | Intel/orca_dpo_pairs | 624952e3f420... | orca_rlhf.jsonl | 12,859 | apache-2.0 | pairs_text: system (often empty), question, chosen, rejected |
| rl-distilabel-math-dpo | argilla/distilabel-math-preference-dpo | 440a59870da9... | data/train-00000-of-00001-f59ecdcaca8c1de3.parquet | 2,418 | apache-2.0 | pairs_text: instruction, chosen_response, rejected_response (ratings and metadata ignored) |
| rl-safety-hh-rlhf | Anthropic/hh-rlhf | 09be8c5bbc57... | helpful-base, helpful-online, helpful-rejection-sampled, harmless-base (each train.jsonl.gz) | 43,835 in helpful-base; other three not counted | mit | hh_transcript: chosen, rejected (strings "\n\nHuman: ...\n\nAssistant: ...") |
| rl-nectar-rm | berkeley-nest/Nectar | 3c6b4c47fa1c... | data/rlaif.parquet | 182,954 | apache-2.0 | nectar: prompt (HH-style transcript ending in an empty Assistant turn), answers (list of {answer, model, rank}, rank 1 best) |

## Facts that change the rows
1. The registry's id `argilla/distilabel-math-dpo` does not exist on the Hub (HTTP 401). The real dataset is `argilla/distilabel-math-preference-dpo`. The licence table row `rl-distilabel-math-dpo` and the registry row (PR 2124) carry the wrong Hub id and need the fix.
2. HelpSteer2 `preference/preference.jsonl.gz` already holds pairs (response_1, response_2, preference_strength). My earlier note that its rows are single responses was wrong for this file; the rows of `train.jsonl.gz` are the single-response ones. The file also has 448 val rows, which the adapter drops (counted as "not split=train").
3. Sign convention, verified on the data: HelpSteer3 negative overall_preference selects response 1 (1,263 of 1,264 rows whose reasoning names a better response agree). HelpSteer2 negative selects response 1 (1,021 of 1,030 rows that name one). Zero is a tie; 23% of the first 400 HelpSteer2 rows are ties and are skipped.
4. HelpSteer3 `language` holds a programming language for domain code (for example python). It is recorded as `und; programming:python` in provenance, not as a natural language (DATA-06).
5. Skywork-Reward-Preference-80K-v0.2 has no Hub licence tag. By the 7 Dec policy ("the Hub licence tag decides") it has no decision basis today. The licence table says apache-2.0 from the card text.

## Real-data run (dswork, dictionary 12940dda, encoder supertok_enc, first 400 rows of each, max-len 4096, command line, pinned commits)
| Set | Rows | Pairs written | Skipped |
|---|---|---|---|
| rl-ultrafeedback-clean | 400 | 400 | none |
| rl-skywork-reward-80k | 400 | 22 | 378: chat marker text inside the content (<|im_start|> 264, <|im_end|> 109, <|endoftext|> 5) |
| rl-nvidia-helpsteer3 | 400 | 395 | 4 ties, 1 empty answer |
| rl-nvidia-helpsteer2 | 400 | 307 | 93 ties |
| rl-intel-orca-dpo | 400 | 400 | none |
| rl-distilabel-math-dpo | 400 | 395 | 5 identical pairs |
| rl-safety-hh-rlhf | 400 | 398 | 1 empty answer, 1 different prompt |
| rl-nectar-rm | 400 | 399 | 1 empty answer |
Prompt-plus-branch encoding equals joint encoding on all 3,188 branches checked in four sets (0 differences), so the PREF-02 "separate encoding" cut costs nothing in these rows.

## Decisions for TSAI or Rohan
- Skywork: the refusal is the safe behaviour (render refuses chat markers in a payload, TOK-08), but the file is sorted by source and the first 6,000 rows are all magpie_ultra, 5,601 of them (93%) contain marker text, so only 396 pairs came out of 6,000. The yield of the whole file is unknown (other sources come later). Options: accept the loss, or add a reviewed escape rule for these three spellings. I did not add one.
- Nectar pair rule: best (rank 1) against worst (highest rank). That is a choice; best against a random lower rank gives different pairs.
- hh-rlhf: four train files are listed. Which subsets to use (harmless-base is the safety subset) is a policy choice. A "Human:" turn after the last Assistant turn is not handled (rows are skipped as not ending in an assistant message).
- HelpSteer2 and HelpSteer3 ties are skipped, not turned into pairs.
- The licence table still needs its updated rows (TSAI lead does this). The converter reads decision "allowed" or "TSAI reserves" from the Stage 2 table.

## Tests
`test_convert_pref.py`: 29 on the Mac (stub encoder), 46 collected, 70 passed in one run on dswork together with the B4 test, real dictionary, including the command line end to end. New in this round: hh transcript parser, Nectar rule, HelpSteer2 split and sign, HelpSteer3 code-language rule, jsonl.gz reader.
