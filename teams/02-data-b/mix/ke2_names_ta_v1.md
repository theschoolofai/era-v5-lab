# KE2 data request R4, Tamil: names with Tamil and Latin spellings

Data B's reply to KE2's Lab 5 request, item R4, for Tamil. Reader: truesrini (native Tamil). File: `ke2_names_ta_v1.csv`.
Hindi/Sanskrit, Bengali (#969) and Telugu (#978) are answered by their own readers.

## What is in the file

9,793 rows for 4,894 names, sha256 `e7c0d1a4f5a4773019a24071c1253b836509ccf4ea47b53d74a53f5265cd10a4`.
Each name has a Tamil row and a Latin row, linked by `id`. For 5 names the reader added a second, common Tamil
spelling (a third row with the same `id`, for example ரசினிகாந்து and ரஜினிகாந்த்).

| Columns | Meaning |
|---|---|
| `name,lang,script,type,source,licence` | KE2's six columns. Tamil rows: `ta`, `Taml`. Latin rows: `en`, `Latn` (the Wikidata English label) |
| `type` | `person` 2,199 · `place` 2,197 · `org` 498 (names) |
| `source` | `wikidata`, or `wikidata+reader` for the 69 rows a Tamil reader corrected or added (see Review) |
| `licence` | `CC0-1.0` (Wikidata data; the reader's corrections are given under CC0 too) |
| `id` | Wikidata QID; links the spellings of one name |
| `sitelinks` | Wikidata sitelink count: a rough measure of how well known the name is |

The median Tamil name is 38 bytes in UTF-8; 3,400 of the Tamil spellings are longer than 32 bytes.

## Sources

**Wikidata**, read on 29 Nov 2026 through QLever's copy of Wikidata (`https://qlever.dev/api/wikidata`), because
query.wikidata.org was limited to one query a minute during an outage that day. Only items with both a Tamil (`ta`)
and an English (`en`) label. 27 queries (`ke2_names_ta.py`, `POOLS`; the query text is also in the JSON):

- people: humans who speak or write Tamil (P1412/P103 = Tamil), or who are citizens of Sri Lanka or India (P27);
- places: items inside Tamil Nadu (P131+ Q1445), and items in Sri Lanka with coordinates;
- organisations: items headquartered in Tamil Nadu, and items in India or Sri Lanka of 21 organisation classes
  (political party, university, company, newspaper, ...; one query per class).

47,693 distinct items came back. An item found by two queries keeps the first type in the order person, org, place.

## Filters

- NFC, single spaces; a "(...)" note that only the Tamil label has is removed.
- The Tamil label must be Tamil script only (plus space, `.` and `-`), with no zero-width characters: 1,359 dropped.
- The Latin label must be Latin letters only: 105 dropped.
- **Same words** (the rule the Telugu reader used in #978): each Latin word must spell the matching Tamil word,
  judged by a rough Tamil-to-Latin consonant match per word (`same_words`). A name written as one word on one side
  (கமல்ஹாசன் / Kamal Haasan) is allowed. This drops translations (கிழக்கு மாகாணம் / Eastern Province;
  மாவட்டம் / district), extra or missing name parts, and different names: 19,837 dropped. This is why there are
  fewer organisations: most Tamil organisation names translate words such as கட்சி (Party) or வங்கி (Bank).
- 15 items dropped by hand (languages, events, and 3 vandalised or wrong English labels on Wikidata).
- Then a fixed sample per type: the 120 reviewed names first, then the items in MD5 order of their QID (spread over
  all ids, repeatable), up to 2,200 people, 2,200 places and 600 organisations (only 498 passed).
- 4 pairs the reader marked "different" in the 100-pair check below were then removed (the gaps were not refilled,
  so the checked sample stays the same).

## Review by a Tamil reader

1. **120 flagged pairs** (Grantha letters, an extra ு at the end, a partial match, few sitelinks) were reviewed
   one by one in an earlier, 510-name version: 73 kept, 39 corrected (mostly a missing surname or initial, or the
   name order; for example Kuan Yew Lee → Lee Kuan Yew, சுஹாசினி → சுஹாசினி மணிரத்னம்), and 8 given a second, common
   spelling. The decisions are in `ke2_names_ta_review.csv` (each row keeps the original Wikidata labels next to the
   decision, so every change can be undone). The same-words rule is applied after the corrections, so a reviewed
   pair that is a translation (இந்திய தேசிய காங்கிரஸ் / Indian National Congress) is still left out.
2. **100 random pairs** of the final file (seed 2, none of the 120 above), read for "same" or "different":
   **96 same, 4 different** (people 33/34, places 53/56, organisations 10/10). Verdicts:
   `ke2_names_ta_read100_verdicts.csv`. The 4 different pairs are removed from the file:
   சபானா சபானா / Sapana Punia, தென்கரைக் கோட்டை / Tangrakottai, பொது பல சேனா / Bodu Bala Sena,
   பேவுஅள்ளி / Bevuhalli. So about 4% of the unchecked pairs may still be wrong; most are a
   different name in the Tamil label, not a spelling slip.

## Read before use

- The Latin spelling is the English label on Wikidata: usually the official or common English spelling
  (Thoothukudi, Tiruchirappalli), not a strict transliteration.
- Places include many Tamil Nadu villages and a few buildings (temples, churches, mosques) with a transliterated name.
- **Wikidata changes daily.** The raw query answers (`ke2_names_ta_raw.tsv`, 5.1 MB, sha256
  `94391c4780e33e46840cb88ce3955b6efd7264b857f9e7ff57f3a9fab75c9422`) are kept outside the repo. With them the
  script rebuilds the CSV byte for byte; a fresh query gives a newer snapshot.

## Commands

```bash
cd teams/02-data-b/mix
python ke2_names_ta.py                                 # query Wikidata (QLever), save the raw answers, build (about 1 minute)
python ke2_names_ta.py --raw ke2_names_ta_raw.tsv      # rebuild exactly from the saved answers (seconds)
python ke2_names_ta.py --endpoint wdqs                 # use query.wikidata.org instead (one query a minute)
```

Standard library only (Python 3.10+). The review decisions (`ke2_names_ta_review.csv`) and the 100-pair verdicts (`ke2_names_ta_read100_verdicts.csv`)
are read from next to the script.

## Not covered here

- **R6 (misspellings):** no Tamil wrong/right pairs with a usable licence were found. The only public Tamil
  spelling-error corpus we found, TamilSpell (University of Dundee, 2024, DOI 10.15132/10000260), is CC BY-NC 4.0
  (non-commercial), so it is not used. No pairs were made up.
- Aksharantar (word pairs) is not used.
