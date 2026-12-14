# KE2 data request R4, Tamil: names with Tamil and Latin spellings

Data B's reply to KE2's Lab 5 request, item R4, for Tamil. Reader: truesrini (native Tamil). File: `ke2_names_ta_v1.csv`.
Hindi/Sanskrit, Bengali (#969) and Telugu (#978) are answered by their own readers.

## What is in the file

8,595 rows for 4,296 names, sha256 `911078130635d39e9b532da86f8f2991a1cd0c13aa9a97a6a742ac943c05a29a`.
Each name has a Tamil row and a Latin row, linked by `id`. For 3 names the reader added a second, common Tamil
spelling (a third row with the same `id`, for example இரமண மகரிசி and ரமண மகரிஷி).

| Columns | Meaning |
|---|---|
| `name,lang,script,type,source,licence` | KE2's six columns. Tamil rows: `ta`, `Taml`. Latin rows: `en`, `Latn` (the Wikidata English label) |
| `type` | `person` 2,085 · `place` 1,778 · `org` 433 (names) |
| `source` | `wikidata`, or `wikidata+reader` for the 67 rows a Tamil reader corrected or added (see Review) |
| `licence` | `CC0-1.0` (Wikidata data; the reader's corrections are given under CC0 too) |
| `id` | Wikidata QID; links the spellings of one name |
| `sitelinks` | Wikidata sitelink count: a rough measure of how well known the name is |

The median Tamil name is 37 bytes in UTF-8; 2,940 of the 4,299 Tamil spellings are longer than 32 bytes.

## Sources

**Wikidata**, read on 29 Nov 2026 through QLever's copy of Wikidata (`https://qlever.dev/api/wikidata`), because
query.wikidata.org was limited to one query a minute during an outage that day. Only items with both a Tamil (`ta`)
and an English (`en`) label. 27 queries (`ke2_names_ta.py`, `POOLS`; the query text is also in the JSON):

- people: humans who speak or write Tamil (P1412/P103 = Tamil), or who are citizens of Sri Lanka or India (P27).
  The citizenship pools bring in many Indian and Sri Lankan people with no Tamil link: for them the Tamil label is
  the Tamil Wikipedia spelling of a name from another language, still a real Tamil spelling of that name;
- places: items inside Tamil Nadu (P131+ Q1445), and items in Sri Lanka with coordinates;
- organisations: items headquartered in Tamil Nadu, and items in India or Sri Lanka of 21 organisation classes
  (political party, university, company, newspaper, ...; one query per class).

47,693 distinct items came back. An item found by two queries keeps the first type in the order person, org, place.

## Filters

- NFC, single spaces; a "(...)" note that only the Tamil label has is removed.
- The Tamil label must be Tamil script only (plus space, `.`, `-`, the apostrophes `'` and `’`, and the joiners
  ZWNJ/ZWJ, U+200C/U+200D), with no
  zero-width space, word joiner or BOM: 1,359 dropped (mostly digits, Latin letters or brackets in the label).
  The query answers drop a ZWNJ that the item's own label keeps (#978, #1224): 3 sampled items have one
  (் ZWNJ ஷ), and their Tamil labels are taken from the item itself (`wbgetentities`, `ZWNJ_LABELS`): Q12418521,
  Q5071154, Q1754493. The joiner rule drops nothing.
- The Latin label must be Latin letters only: 105 dropped.
- **Same words** (the rule the Telugu reader used in #978): each Latin word must spell the matching Tamil word,
  judged by a rough Tamil-to-Latin consonant match per word (`same_words`). A name written as one word on one side
  (கமல்ஹாசன் / Kamal Haasan) is allowed. This drops translations (கிழக்கு மாகாணம் / Eastern Province;
  மாவட்டம் / district), extra or missing name parts, and different names: 19,837 dropped. The check is rough: it
  let through 147 pairs that translate a generic word (வங்கி / Bank, ஆறு / River, ஊராட்சி / Gram Panchayat,
  பள்ளி or பாடசாலை / School) or have a word on one side only. They are dropped by id after sampling (Screens,
  #1224), so no kept pair translates a word. This is why there are
  fewer organisations: most Tamil organisation names translate words such as கட்சி (Party) or வங்கி (Bank).
- 15 items dropped by hand (languages, events, and 3 vandalised or wrong English labels on Wikidata).
- Then a fixed sample per type: the 120 reviewed names first, then the items in MD5 order of their QID (spread over
  all ids, repeatable), up to 2,200 people, 2,200 places and 600 organisations (only 498 passed).
- Then the screens below and the 4 pairs the reader marked "different" in the 100-pair check take names out.
  The gaps are not refilled, so the 100-pair check stays a random sample of the list it was drawn from.
  Every name taken out at this step is in `ke2_names_ta_dropped.csv` with its id, type and reason only (no name).

## Screens (review of #1086)

They use one more Wikidata read, for the 4,898 sampled items only: the English description, the P31 classes, and
whether the item is (P31/P279*) in the classes below. It is saved as `ke2_names_ta_meta.tsv` (465 KB, sha256
`f0cee9ee9cfe6bee46bd462a8a3585b60f53eca815ab1ecf7407120097d6a959`, kept outside the repo like the raw answers).

| Screen | Rule | Dropped |
|---|---|---|
| person: crime or victim | English description has a word in `CRIME_WORDS` (Team 1's list from #972/#1013, plus murdered, raped, kidnapped, smuggler, poacher, bandit, dacoit, sati, bomber, hijacker), or the id is in `CRIME_QIDS` (14 named in the two reviews, among them 7 homicide victims, a suicide bomber and a plane hijacker; 2 found by the sweep: an assassinated activist and a businessman held in Tihar Jail in a fraud case) | 16 |
| person: militant or banned group | the reader's call asked for in the second review (`READER_DROP`): a leader of a banned Maoist party, a former militant, a rebel and an LTTE member, dropped as #978 dropped a Maoist leader; the sweep added a Naxalite militant, a militant leader and an LTTE member (Wikidata occupation or membership) | 7 |
| person: conviction or violent death | the third review's rule (TSAI, 1 Dec): a conviction (P1399) or a non-natural manner of death (P1196) on Wikidata drops the person by id. The 2 ids named there (a colonial-era conviction; an armed-struggle leader) and 5 more found by the sweep (2 deaths in battle, 2 accidental deaths, 1 suicide) | 7 |
| person: minor | born 2011 or later (Wikidata P569), so under 18 | 2 |
| person: self-immolation | known for a self-immolation (reader's call) | 1 |
| person: 0 sitelinks | no Wikipedia article in any language: little public record, so left out as personal data | 34 |
| place: built structure | P31/P279* built structure (Q811979): Hindu and other temples, mosques, churches, hotels, statues, a dam, roads, towers | 121 |
| place: park, archaeological site | P31 park (Q22698) or archaeological site (Q839954) | 12 |
| place: railway station, zoo, open-air museum | P31 railway station (Q55488), zoo (Q43501), open-air museum (Q756102), and the 3 ids named in the second review (`NOT_PLACE_QIDS`) | 3 |
| place: festival, breed | Esala Perahera (festival), Alambadi (cattle breed) | 2 |
| place: no class | the item has no P31 on Wikidata, so it cannot be shown to be a place (most are villages; some are schools or temples) | 204 |
| place: not a place class | not P31/P279* human settlement, administrative territorial entity, country or geographical feature, and not P31 region or human-geographic territorial entity (a proposed monorail, a caste, schools, a scenic spot, a statue, and Dindal, which is a family-name item) | 7 |
| org: armed group, not an organisation | a party that began as an armed group (reader's call), and a campaign tour filed as an organisation | 2 |
| name pair: same words (#1224) | a generic word translated instead of spelled (வங்கி / Bank 29, ஆறு / River 22, ஊராட்சி / Gram Panchayat 22, School 13, Falls 4, College 4, அகில / All 4, Girls, South, Jaffna), or a word on one side only (a title or "The", a name part, Gram Panchayat, River): the 114 ids of the Data B review of #1086 (`SAME_WORDS_REVIEW`) and 33 more found by the reader's sweep (`SAME_WORDS_SWEEP`) | 147 |
| name pair: initials | the Tamil and Latin names differ by an initial or a name word (Fathima Beevi / எம். பாத்திமா பீவி, B. S. Kesavan / பெல்லாரி ஷமன்னா கேசவன், S.V. / எச். வி.): every pair with an initial was checked by hand (`NAME_DIFFER`) | 33 |
| reader: different | the 100-pair check below | 4 |

**Sweep before the third push.** Every kept id was checked on Wikidata for P1399 (convicted of), P157 (killed by),
P1196 (manner of death), P2632 (detained at), P569 (born), P106 (occupation) and P463 (member of), the people's
descriptions were read again, and every pair with an initial was checked by hand. The new drops are in the table
above (43 names; the third review then added the conviction or violent death rule, 7 more). Also checked and kept: Kilinochchi (a town, filed on Wikidata also as a former
rebel capital); two forest reserves that are also a hill and a forest; the registered political parties, including
the Social Democratic Party of India (a legal party, not banned). A title or "The" on one side only
(Dr. Rajkumar, Pt., மேஜர்) is dropped with the same-words pairs (#1224); ஜூனியர் என்டிஆர் / Jr. NTR has it on both sides.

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

- 39 place Latin labels are in capitals on Wikidata (APPINAYAKKANKOTTAI); they are kept as they are.
- The Latin spelling is the English label on Wikidata: usually the official or common English spelling
  (Thoothukudi, Tiruchirappalli), not a strict transliteration.
- Places are villages, towns, cities, neighbourhoods, districts, rivers, hills and historic regions (Chola Nadu).
  Buildings, parks and archaeological sites are left out by Wikidata class (Screens). About 200 villages with no
  class on Wikidata are left out with them.
- **Personal data.** The names are public Wikidata labels of people with at least one Wikipedia article (CC0).
  People known for a crime, victims of crime, militants or banned-group leaders, and minors (born 2011 or later) are left out, and the drop log
  has no names.
- **Wikidata changes daily.** The raw query answers (`ke2_names_ta_raw.tsv`, 5.1 MB, sha256
  `94391c4780e33e46840cb88ce3955b6efd7264b857f9e7ff57f3a9fab75c9422`) are kept outside the repo. With them the
  script rebuilds the CSV byte for byte; a fresh query gives a newer snapshot.

## Commands

```bash
cd teams/02-data-b/mix
python ke2_names_ta.py                                 # query Wikidata (QLever), save raw + meta answers, build (about 7 minutes)
python ke2_names_ta.py --raw ke2_names_ta_raw.tsv      # rebuild exactly from the saved answers and meta (seconds)
python ke2_names_ta.py --endpoint wdqs                 # use query.wikidata.org instead (one query a minute)
```

Standard library only (Python 3.10+). The review decisions (`ke2_names_ta_review.csv`) and the 100-pair verdicts (`ke2_names_ta_read100_verdicts.csv`)
are read from next to the script.

## Not covered here

- **R6 (misspellings):** not in this PR; it covers R4 only (R6 is optional). The one public Tamil spelling-error
  corpus we found is TamilSpell (University of Dundee, 2024, DOI 10.15132/10000260, CC BY-NC 4.0). Under lab
  rule 1 (TSAI, 28 Nov 2026: NC, ND and unstated licences are allowed) its licence does not block it, so it can be
  sampled for R6 in a follow-up if KE2 wants Tamil misspellings. No pairs were made up.
- Aksharantar (word pairs) is not used.
