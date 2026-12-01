# Bengali marker words v1 (Data B task 0, the stop-word check)

Sourav Dhar (sourav-dhar), Bengali reader for task 0, 29 Nov 2026. For Keshava's one language-truth check (IndicLID,
GlotLID v4 and a stop-word check, one config). Built by `bn_marker_build.py`; nothing in `lang_label_config.json` is
changed here.

- `bn_marker_words.txt`: **47 Bengali marker words**, one per line, in the `words_file` format that
  `lang_id.load_config()` already reads (as `sa_marker_words.txt` is for Sanskrit).
- `bn_marker_words.csv`: all 80 candidates, with their document share in each bn pack and in Assamese, a gloss, and
  kept or the first rule that dropped them.

## What it does in the check

Measured with the check's own marker vote (`lang_id.paragraphs`, `markers` and `marker_vote` as `judge` calls them:
`marker_min_hits` 3, `marker_min_ratio` 2.0, Assamese and Sanskrit-in-Bengali-script as one marker group). Documents
under `min_letters` or under half Bengali-script letters are not judged (38 in fw2, 9 in sangraha-v).

| Marker vote | today's 13 words | 13 + this file (`words_file` adds to the list) |
|---|---:|---:|
| `ind-bn-fw2` (11,167 judged): Bengali | 10,387 (93.0%) | **11,118 (99.6%)** |
| `ind-bn-fw2`: unknown | 773 | **47** |
| `ind-bn-fw2`: Assamese | 7 | 2 |
| `ind-bn-sangraha-v` (10,319 judged): Bengali | 8,954 (86.8%) | **9,985 (96.8%)** |
| `ind-bn-sangraha-v`: unknown | 1,247 | **281** |
| `ind-bn-sangraha-v`: Assamese | 102 | 44 |
| `ind-bn-sangraha-v`: Sanskrit in Bengali script | 16 | 9 |
| Assamese text (19,941 judged): Assamese | 19,941 | 19,941 |

So the longer list mostly turns "unknown" into "Bengali" on our own Bengali packs: 94% of fw2's unknown votes and
77% of sangraha-v's go. It does not change any vote on Assamese text: every judged Assamese document votes Assamese
with either list, because the Assamese letters ৰ ৱ count as Assamese evidence and outweigh any Bengali word hits.
The two `ind-bn-sangraha-v` documents that `lang_label_mislabelled_ids.csv` lists as Sanskrit in Bengali script
(142fb046694e60a8, f16cdf5da3420ff9) keep that vote with the file.

## The rule (every threshold is a constant in `bn_marker_build.py`)

Rules are applied in this order; the CSV gives the first one a word fails.

1. Candidates: the 80 most common words (`TOP_N`) by the lower of the two document shares in `ind-bn-fw2`
   (11,205 docs) and `ind-bn-sangraha-v` (10,328 docs), at most 6 code points, no digit, no ৰ / ৱ; today's list is
   always added (all 13 are already among the 80). `TOP_N` is the cut that binds: the 82nd word, বেশি ("more"),
   would pass every other rule.
2. Document share at least 0.19 in each bn pack.
3. Document share at most 0.01 in Assamese text, which shares the Bengali script: the first 20,000 documents of
   public FineWeb-2 `asm_Beng` (train, revision `af9c1333`, ODC-By 1.0). All 20,000 hold at least 5 of the
   Assamese-only letters ৰ ৱ, so the sample is Assamese, not mislabelled Bengali. This rule drops 28 words,
   among them ও, এ, এই, হয়, যে, সময়, কথা, এক and প্রথম.
   Only counts are kept from this sample: the build streams it from the Hub and writes each word's document share,
   with no document text, ids or URLs stored (FineWeb-2 is ODC-By 1.0).
4. The two bn packs agree: max share / min share at most 1.3. Drops the news verbs বলেন and জানান.
5. At least 2 code points (no word reaches this rule in this run: ও and এ already fail rule 3).
6. A function word: pronouns, postpositions, conjunctions, auxiliaries and common verb forms. Content words, numbers
   and adjectives are listed in `NOT_FUNCTION` with the reason; in this run it drops শুরু, গত and বছর.

Words are split as `lang_id.WORD` splits them in the check, after NFC (never NFKC); a share counts documents. Every
kept word is at least 20 times rarer in the Assamese sample than in either bn pack (the closest is যা, 0.95%).

## Today's 13 words

11 pass the rule. Two are shared with Assamese in spelling:

| Word | Bengali | Share in Assamese docs | Why |
|---|---|---:|---|
| তিনি | he, she (honorific) | 7.43% | in Assamese তিনি is the number "three" |
| কিন্তু | but | 33.65% | Assamese writes "but" the same way |

They do no harm in the check as it stands (Assamese text still votes Assamese with them), and taking them out lowers
the Bengali count a little (unknown: 51 in fw2 and 296 in sangraha-v without them, against 47 and 281 with them), so
we suggest keeping them.

## To use it (Keshava's call; not done in this PR)

- Add `"words_file": "bn_marker_words.txt"` under `markers.bn` in `lang_label_config.json`. `load_config` adds the
  file's words to the inline `words`, giving the "13 + this file" column above (49 distinct words).
- Rerunning `lang_label_check.py` after that updates its committed tables.

## Limits

- Sanskrit in Bengali script: এবং, যা, তা, পর and পরে are also Sanskrit words (evaṃ, yā, tā, para, pare), and
  কিন্তু (kintu) too. With the file, 9 of the 16 sangraha-v documents that vote Sanskrit in Bengali script today
  keep that vote; the two listed as mislabelled are among them.
- Sylheti, also written in Bengali script, shares many of these words (seen in a recheck on FineWeb-2's 45 Sylheti
  documents); it is not one of the check's languages.
- The Assamese sample is web text from one source. A recheck on 20,000 later documents and on the test split
  (2,681 docs) found none of the 47 above 1% (যা at 0.53% and 0.60%).
- ৰ / ৱ alone is not an Assamese signal in the bn packs: 897 of the 10,328 `ind-bn-sangraha-v` docs and 78 of the
  11,205 `ind-bn-fw2` docs hold one, mostly in old Bengali and Sanskrit spellings (ধৰ্ম্ম, কাৰ্য্য). Words with
  ৰ / ৱ are left out of the candidates for that reason.
- `lang_id.WORD` does not split on ৷ (U+09F7), which some fw2 pages use as a full stop, so "করে৷" does not match
  করে; this affects both lists alike.

## Commands

```bash
cd teams/02-data-b/audit
python bn_marker_build.py --packs-dir <folder with ind-bn-fw2/Part_1/part-00000.parquet and ind-bn-sangraha-v/...>
python -m unittest test_bn_marker_build        # made-up text, no network
```

About 3 minutes on a laptop: it streams the 20,000 Assamese docs from the Hub and runs the marker vote three times
over all three sets (today's 13, 13 + file, file only). Inputs: `ind-bn-fw2` sha256 `fda2605f…`, `ind-bn-sangraha-v`
sha256 `84a59d86…` (CAP-1 Part_1 train text); the Assamese text sha256 `ec00a98d…` (printed by the script, with the
votes above).

## Checks

An independent recheck (its own tokeniser and its own copy of the vote, which agreed with `lang_id.judge` on all
60,656 documents) reproduced all 240 shares in the CSV, the 47 kept words, and the votes above, and rebuilt the txt
and csv byte for byte. It also found what this version fixes: the first version reported a hit-count table whose
Assamese column only held with তিনি and কিন্তু removed and did not match the real vote, and two rule examples that
belonged to rule 3.
