# KE2 data request R4, Bengali: names with Bengali and Latin spellings

Data B's reply to KE2's Lab 5 request (design task 00), item R4, for Bengali. File: `ke2_names_bn_v1.csv`.
The Hindi, Tamil and other languages are answered by their own readers (G2 chat, 28 Nov).

## What is in the file

16,000 rows, 1,473,291 bytes, sha256 `cbd0cb76d3e0c08762687de7cb691df8b3d5f1966d8a2ea82041a3b7f04caf18`.
Every entity or pair has two rows, one per spelling, linked by `id`.

| Columns | Meaning |
|---|---|
| `name,lang,script,type,source,licence` | KE2's six columns |
| `id` | Wikidata QID, or `<split>:<unique_identifier>` for Aksharantar; links the two spellings |
| `sitelinks` | Wikidata sitelink count: a rough measure of how well known the entity is (blank for Aksharantar) |
| `region` | `in_bd` when the item's citizenship (P27) or country (P17) is India, Bangladesh or British Raj, else `other` (blank for Aksharantar) |
| `count_bn_sample` | whole-word occurrences of the Bengali form in our two bn packs of sample v0 (`ind-bn-fw2`, `ind-bn-sangraha-v`, 21,533 documents); blank on Latin rows |
| `latin_is_spelling` | `false` when the Latin form holds a generic English word that the Bengali form translates (rule below), else `true`; the same value on both rows of an entity or pair. **KE2 can drop the `false` rows to remove the translations it finds; `true` does not guarantee a spelling pair (see the limit below).** |

| Part | Rows | `type` | Bengali form | Latin form | Licence |
|---|---:|---|---|---|---|
| Wikidata entities | 10,000 | `person` 2,000 · `place` 1,947 · `event` 53 · `org` 1,000 (entities) | Bengali label (`bn`, `Beng`) | English label (`en`, `Latn`) | `CC0-1.0` (Wikidata data) |
| Aksharantar word pairs | 6,000 | `name_word` 3,000 (pairs) | Bengali word (`bn`, `Beng`) | Latin spelling (`bn`, `Latn`) | `CC0-1.0 (inferred)` (see the licence note) |

`event` rows are the 53 of the 2,000 sampled place-query entities that are an occurrence (war, battle, attack, massacre,
assassination, festival, tournament, ...); see "Events typed `place`" below. The sample itself (which entities, which
names) is unchanged: the same 5,000 entities and 3,000 pairs as in the first version of this file.

### Seen and unseen in our Bengali text

6,226 of the 8,000 Bengali forms never occur as whole words in the two bn packs (`count_bn_sample = 0`), so KE2 can
draw unseen names and seen names from one file. 3,849 of the 8,000 Bengali forms are longer than 32 bytes.

| type | region | unseen | seen | median words | median bytes |
|---|---|---:|---:|---:|---:|
| person | in_bd | 764 | 236 | 2 | 38 |
| person | other | 945 | 55 | 2 | 40 |
| place | in_bd | 813 | 182 | 2 | 46 |
| place | other | 872 | 80 | 2 | 38 |
| event | in_bd | 5 | 0 | 2 | 46 |
| event | other | 46 | 2 | 3 | 56 |
| org | in_bd | 412 | 88 | 3 | 71 |
| org | other | 461 | 39 | 3 | 55 |
| name_word | | 1,908 | 1,092 | 1 | 18 |

## Sources

1. **Wikidata** (query service, read 28 Nov 2026): items with a Bengali Wikipedia article, a Bengali label and an
   English label. **Only entities with a Bengali Wikipedia article are used**: every query holds the line
   `?a schema:about ?item; schema:isPartOf <https://bn.wikipedia.org/>` (a bn.wikipedia.org sitelink), and
   `test_every_entity_query_needs_a_bengali_wikipedia_article` checks that no query loses it (the event query too). An English Wikipedia
   article is not required (the Latin form is Wikidata's English label). This holds for the 5,000 Wikidata entities
   (10,000 rows). It does **not** hold for the 3,000 Aksharantar pairs (6,000 rows): those are word pairs, not
   entities, so there is no article to require (see source 2). `person` = instance of human (Q5), 61,524 in the pool after the filters. `org` = instance of one of
   21 organisation classes (university, political party, company, newspaper, ...; list in `ORG_CLASSES`), 7,502 in
   the pool, one query per class (a single query timed out). `place` = has coordinates (P625) and is neither a person
   nor an org, 29,274 in the pool. Seeded sample: half `in_bd`, half `other` per type. `event` is a retag of sampled
   place rows (see below).
2. **Aksharantar** (`ai4bharat/Aksharantar` at `e418c1fc928d9f5393af33268472cf20c1891be8`, `ben.zip` sha256
   `4ab6edcc6ab556040d8f43ee75eec73cc25af0cf72d09e4650dab26b196d5fe7`): the word pairs whose `source` is `Wikidata`
   in the train and valid splits (18,596 distinct pairs after the filters), seeded sample of 3,000. Examples in the
   file: ক্লডিয়া / claudia, প্রাণকৃষ্ণ / prankrishna, রত্নায়েকে / ratnayeke.

**Filters.** Labels are NFC with single spaces. A Bengali form is kept only if every letter is in the Bengali block,
with no ৰ / ৱ (Assamese letters), no digit and no "(...)" disambiguator; a Latin form only if its letters are Latin
(the modifier letters ʻ ʼ ʾ ʿ allowed) with no "(...)". The pool counts above are after the filters, which dropped
4,266 Wikidata items for their Bengali label (mostly a disambiguator or a digit) and 171 for their English label.
Aksharantar pairs also need at least 2 Bengali letters and 2 Latin characters, which drops misaligned pairs such as
ব / b.

**Not used:** Aksharantar's `AK-NEI` and `AK-NEF` named-entity pairs (2,699 for Bengali). They sit only in the
test split, which is Aksharantar's transliteration benchmark, and a read of 25 found ordinary words among them
(স্পেশাল / special, অথোরিটি / authority).

**Licence note.** Wikidata's data is CC0: `licence` is `CC0-1.0` on the 10,000 Wikidata rows. For the 6,000
Aksharantar rows the column says `CC0-1.0 (inferred)`. We checked the card on 29 Nov
(`https://huggingface.co/api/datasets/ai4bharat/Aksharantar` at `e418c1fc`, and its README): the metadata says only
`license: cc` (no version), and the text gives a scheme, not a licence per source: "Manually collected data: CC-BY",
"Mined dataset (from Samanantar and IndicCorp): CC0", "Existing sources: CC0". The card does not name Wikidata in that
list. The paper does (Aksharantar, arXiv 2205.03018, read 29 Nov): §1 "The parallel transliteration corpora has been mined
from Wikidata, Samanantar ... and IndicCorp corpora" and "the Aksharantar benchmark and all data we created manually are
available under the CC-BY license, whereas all the mined data is available under the CC0 license"; §3.2 "Mining from
Wikidata" says the authors keep person and location entities and extract English-Indian language label pairs. So the
paper supports CC0 for the Wikidata-mined pairs (they are mined, not created manually), and it refines a
"Aksharantar is CC-BY" reading, which holds for its manual data and benchmark. It still does not give a licence row by
row for the Bengali Wikidata pairs, so the column says `CC0-1.0 (inferred)`: **inferred from the paper's rule, not
stated per pair** (TSAI's review of 29 Nov asked for the inferred note to stay). If TSAI or AI4Bharat settles these
pairs as CC-BY-4.0, one value changes in `AK_LICENCE` in `ke2_names_bn.py`, and these 6,000 rows are the ones to drop
or relicense. For context, `ke2_names_te.py` (#978) has `CC-BY-4.0` as the licence on its optional `--aksharantar` path;
that path is off by default, the committed Telugu CSV has no Aksharantar rows, and its md says Aksharantar was not used.
The `source` column (`aksharantar:Wikidata`) marks them.

## Translations kept as spelling pairs: the `latin_is_spelling` column

Rajiv's spot check of 20 random pairs found 6 translations (White Horse Temple, Falklands War, Red University
Building, Institute of Sindhology, Bangladesh Rifles Welfare Council, Dartmouth College), and Shankar's review counted
about 811 of 2,000 place and 452 of 1,000 org entities with a generic English word in the Latin form (a Latin-only
check). No rows are dropped: the file keeps every pair and adds a column so KE2 decides. #978 and #1013 drop such
place rows; here the rows stay, so nothing is lost if KE2 wants the full set.

**Rule** (`latin_is_spelling()` and `GENERIC` in `ke2_names_bn.py`, 147 English words, 186 English-Bengali entries, 159 distinct Bengali words). A pair
is `false` when BOTH hold:

1. the Latin form contains a generic English word of the list (temple, mosque, university, college, school,
   institute, council, party, museum, airport, river, district, island, war, battle, massacre, assassination,
   festival, geography, team, nuclear, power, plant, authority, department, empire, republic, movement, ... plus a
   few adjectives that Bengali translates: national, international, government, high, north, new, red, white, ...), whole word, case-insensitive, a plural ignored (`Mosques`, `Universities`, `Churches`, `Women`); AND
2. the Bengali form contains a Bengali word that translates it (মন্দির for temple, যুদ্ধ for war and battle,
   বিশ্ববিদ্যালয় for university, মহাবিদ্যালয় for college, পরিষদ for council, ...), as a whole word, with or without
   a case ending (-র, -ের, -ে, -য়, -তে, -কে); for three words (মন্দির, মসজিদ, যুদ্ধ) also at the end of a compound
   (কালীমন্দির).

A generic word that Bengali **spells out** is not on the list, so its pair stays `true`: station / স্টেশন, club /
ক্লাব, bank / ব্যাংক, union / ইউনিয়ন, stadium / স্টেডিয়াম, park / পার্ক, metro, tower, hotel, company; corporation is listed only with নিগম, so কর্পোরেশন stays `true`.
This is why the rule needs both sides: a Latin-only check would mark Notre Dame College / নটরডেম কলেজ, which is a
spelling. The rule was derived by listing the most frequent English words in the place and org labels, and for each
the Bengali words that co-occur (for example college: of the 88 place, org and event rows with "college" in the Latin, 83 have কলেজ and 5
মহাবিদ্যালয়; so only মহাবিদ্যালয় is listed); the full list is `_G` in the script. It is applied to every Wikidata entity (a person label such as "Louis
XIV of France" has no word of the list, so persons stay `true`) and the Aksharantar pairs are always `true`.

**Result** (entities, from the committed CSV):

| type | entities | `latin_is_spelling` = false | true | Latin-only generic-word hits with the same list |
|---|---:|---:|---:|---:|
| place | 1,947 | 588 | 1,359 | 735 |
| event | 53 | 47 | 6 | 48 |
| org | 1,000 | 234 | 766 | 464 |
| person | 2,000 | 0 | 2,000 | 3 |
| name_word (Aksharantar) | 3,000 | 0 | 3,000 | not checked |

The six pairs of Rajiv's spot check are all `false` (Q1264618, Q48249, Q2075319, Q6040857, Q140673457, Q49116; a
test holds them). Rajiv's two minor cases stay `true` as he kept them (Masjid Mubarak Begum and FC Lokomotiv Moscow
spell their words). **Limit.** `true` means "no translated generic word of the list was found", not "verified spelling pair". A name
translated without a word of the list stays `true` (Books Kinokuniya / কিনোকুনিয়া বইয়ের দোকান), and so does a pair whose
two labels differ in an extra, missing or different word (The Morning News / দৈনিক মর্নিং নিউজ; Zoe Belle Gender
Centre / জো বেল জেন্ডার কালেকটিভ). Two reads of samples
of the earlier build agree that the `true` side is not clean: (1) a seeded read of 40 `false` and 40 `true` place, org
and event rows (random seed 1; the author's session, a model's reading and not a Bengali reader's check): all 40
`false` rows were translations, and about 10 of the 40 `true` rows had an extra, missing or different word; (2) an
independent recheck of the previous build, reading a sample of its `true` place, org and event pairs, found about 1 in 5
still translations or mismatches (about 330 to 440 of its 2,190 `true` rows); 59 of those rows are now `false`
(the 32 words added since: geography, team, nuclear, power, plant, authority, department, empire, republic, movement,
corporation, ...; every flipped row was a translation) and the plural handling was fixed (Women, Universities). In this
build 2,131 place, org and event rows are `true`, and a similar share of them can still be a translation or a
mismatch. **The cleanest part of the file is the 2,000 `person` rows (Latin form is usually the Bengali name spelled;
a name may carry other name parts or a title) and the 3,000 `name_word` pairs (transliteration pairs that Aksharantar's own validator filtered, paper §3.2);
a Bengali reader's check of place, org and event rows is still needed.** Persons and the `name_word` pairs were not read this way.
A reader of Bengali is welcome to correct the list.

## Events typed `place`

Shankar's review pointed at about 20 wars and battles and 3 attacks among the place rows (lines 5533, 7135, 7423).
Those rows, and the other occurrences among the sampled place entities, are now `type = event`. The retag is applied
after the sampling, so no name, id or row order changes (`type` is the only column that changes on these 106 rows).
Rule: has coordinates and a bn.wikipedia article, is not a person, and `wdt:P31/wdt:P279* wd:Q1190554` (occurrence),
minus items that are also an architectural structure, building, rapid transit (system or line), bazaar, town
panchayat, proposed tower, art movement or museum (`NOT_EVENT`). The plain occurrence rule alone also returned metro
systems, mosques, mausoleums and a tower (Wikidata's class tree puts them under "process"), 84 of the 2,000 sampled
place entities; with the exclusions it returns 53 (a plain check of the 53 labels: wars, battles, sieges, massacres,
assassinations, festivals, fairs, tournaments, an agreement). Only sampled `place` rows are retagged; the one org
that the query also returns (a university) stays `org`.

The query is `event_query()` in the script; it runs on QLever's copy of Wikidata (`https://qlever.dev/api/wikidata`),
is cached like the other 25 answers (`event_Q1190554.json`, sha256 in `ke2_names_bn_v1.json`) and returned 1,329
items, 53 of them among the sampled place entities. Counts after the retag: place 1,947, event 53, org 1,000, person
2,000. The three attacks (lines 5533, 7135, 7423) are `event` with `latin_is_spelling` `false`. The occurrence query
answers as QLever's copy stood on 29 Nov; the other 25 answers are WDQS answers of 28 Nov.

## Personal data

`person` rows are people who have a Bengali Wikipedia article (and a Bengali and an English Wikidata label). The file
holds names, Wikidata Q-ids and sitelink counts only: no birth dates, no addresses, no other attribute of a person.
Everything comes from public Wikidata, CC0. Aksharantar `name_word` rows are words (often a surname or a first name),
not people.

## Spellings KE2 may meet

Three word-initial র্য forms (lines 1224 র্যান্ডলফ, 4310 র্যালি, 14744 র্যুবের্গ of the CSV) are written as the sources spell them,
without a ZWJ (the common typing is র‍্য with a ZWJ); no row of the file has a ZWJ or ZWNJ. They are kept as they are.

## Read before use

- **The English label is the entity's English name, not always a spelling of the Bengali form.** For people it
  usually is one, sometimes with other name parts (এডগার কড / Edgar F. Codd) or as a translation (চতুর্দশ লুই /
  Louis XIV of France). For orgs and places it is often a translation (যুক্তরাজ্য স্বাধীনতা দল / UK Independence
  Party; জাতিসংঘ সদর দপ্তর / Headquarters of the United Nations). **Drop the `latin_is_spelling` = `false` rows, and prefer the `person`
  and `name_word` rows, when a true spelling pair is needed.** The column catches translated generic words; it does
  not catch a translated proper name (কিনোকুনিয়া বইয়ের দোকান / Books Kinokuniya; শুভ্রাশ্ব / White Horse) when no
  generic word of the list is there.
- **`place` is approximate.** "Has coordinates" also catches institutions whose class is not in `ORG_CLASSES`. A
  rough search of the English labels finds about 100 universities, colleges, schools, banks or clubs (Purdue
  University) among the 1,947 place rows (the search also catches a few true places, Dogger Bank); this was run on
  the first version of the file, before the event retag. Events are now `event` (below).
- 49 Bengali forms occur more than once (50 extra rows): 46 are one Bengali word with two Latin spellings in
  Aksharantar, 1 is two entities with the same Bengali label, and 2 are a word pair that is also an entity's label.
- **Wikidata changes daily.** The 26 query answers used here (25 from Wikidata, 1 from QLever) are kept outside the repo (about 60 MB, in Sourav's
  data folder; sha256 of each in `ke2_names_bn_v1.json`). With those answers the script rebuilds this file byte for
  byte; a fresh query gives a newer snapshot with different rows. The CSV is the deliverable.
- `count_bn_sample` word rule: the split regex of `word_cost.py` in #923 (whitespace, Unicode punctuation and
  symbols; ZWJ/ZWNJ kept), after NFC. Whole words only: কলকাতার does not count as কলকাতা. A multi-word name also
  matches across punctuation (এম এ মান্নান matches এম. এ. মান্নান).

## Commands

```bash
cd teams/02-data-b/mix
# inputs: Aksharantar ben.zip at the pinned revision, and the two bn raw parts of sample v0
hf download ai4bharat/Aksharantar ben.zip --repo-type dataset \
    --revision e418c1fc928d9f5393af33268472cf20c1891be8 --local-dir dl_aksharantar
python ke2_names_bn.py --cache <wikidata answers folder> --aksharantar-zip dl_aksharantar/ben.zip \
    --bn-parts <raw>/train/ind-bn-fw2/part-00000.parquet <raw>/train/ind-bn-sangraha-v/part-00000.parquet \
    --out ke2_names_bn_v1.csv --summary ke2_names_bn_v1.json
python -m unittest test_ke2_names_bn        # 27 tests, made-up data, no network
# F2: one doc per row (doc_id <row>:<id>:<script>, text = name), and the whole CSV as one doc, then Team 1's runner
mkdir -p f2_in
python -I -c "import csv,pyarrow as pa,pyarrow.parquet as pq; r=list(csv.DictReader(open('ke2_names_bn_v1.csv',encoding='utf-8'))); \
pq.write_table(pa.table({'doc_id':[f\"{i}:{x['id']}:{x['script']}\" for i,x in enumerate(r)],'text':[x['name'] for x in r]}),'f2_in/rows.parquet'); \
pq.write_table(pa.table({'doc_id':['ke2_names_bn_v1.csv'],'text':[open('ke2_names_bn_v1.csv',encoding='utf-8').read()]}),'f2_in/whole_file.parquet')"
python -I ../../01-data-a/spec_v1/run_f2.py --inputs f2_in --out f2_out
```

An empty `--cache` folder makes the script query Wikidata (about 4 minutes: 25 queries, 1 to 37 s each, plus the event
query on QLever, about 3 s); with the 26 saved answers the build takes about 8 seconds and is deterministic (two
builds give the same bytes). The raw parts are `ind-bn-fw2` sha256 `fda2605f…` (11,205 docs) and
`ind-bn-sangraha-v` sha256 `84a59d86…` (10,328 docs).

## Checks

An independent recheck (its own code, not this script's) found one bug, fixed in this version: a name that ends a
document was counted more than once. After the fix, `count_bn_sample` was recounted for all 8,000 Bengali forms
(0 differences) and, with a separate regex method, for a seeded 150 (0 differences). Rerun on this version, the
recheck's row checks match all 3,000 Aksharantar pairs to the zip (source Wikidata, right split) and 4,998 of the
5,000 Wikidata entities to the saved answers; the other 2 differ only by the filter fixes above (a double space
collapsed in one English label, and Ḥabīb al-Raḥmān al-Aʻẓamī kept under the ʻ ʼ rule).

**Article check (29 Nov).** All 5,000 Wikidata entity ids in the file were looked up in QLever's copy of Wikidata
(live, `https://qlever.dev/api/wikidata`, one query with the 5,000 ids in `VALUES`): **5,000 of 5,000 have a
bn.wikipedia.org sitelink, 0 missing** (run on the final CSV; the 5,000 ids are the same as in the first version).
The Aksharantar pairs (words, not entities) are outside this rule. The query (the ids come from the `id` column of the
CSV, the rows that start with `Q`):

```sparql
PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX schema: <http://schema.org/>
SELECT ?item (COUNT(?a) AS ?n) WHERE { VALUES ?item { wd:Q692 wd:Q48249 ... 5,000 ids ... }
 ?a schema:about ?item; schema:isPartOf <https://bn.wikipedia.org/>. } GROUP BY ?item
```

```bash
python -I - <<'PY'
import csv, json, urllib.request, urllib.parse
rows = list(csv.DictReader(open("ke2_names_bn_v1.csv", encoding="utf-8")))
ids = sorted({r["id"] for r in rows if r["id"].startswith("Q")})
query = f"""PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX schema: <http://schema.org/>
SELECT ?item (COUNT(?a) AS ?n) WHERE {{ VALUES ?item {{ {" ".join("wd:" + q for q in ids)} }}
 ?a schema:about ?item; schema:isPartOf <https://bn.wikipedia.org/>. }} GROUP BY ?item"""
req = urllib.request.Request("https://qlever.dev/api/wikidata", data=urllib.parse.urlencode({"query": query}).encode(),
    headers={"User-Agent": "era-v5-lab-data-b/0.1 (course project; python urllib)", "Accept": "application/sparql-results+json"})
have = {b["item"]["value"].rsplit("/", 1)[1] for b in json.load(urllib.request.urlopen(req, timeout=300))["results"]["bindings"]}
print("entities", len(ids), "with a bn.wikipedia sitelink", len(have), "missing", len([q for q in ids if q not in have]))
PY
# entities 5000 with a bn.wikipedia sitelink 5000 missing 0
```

**Build output (last line of `ke2_names_bn.py`, the JSON summary; the full summary with the input hashes is
`ke2_names_bn_v1.json`).**

```json
{"rows": 16000, "bytes": 1473291, "sha256": "cbd0cb76d3e0c08762687de7cb691df8b3d5f1966d8a2ea82041a3b7f04caf18", "pool_entities": {"person": 61524, "org": 7502, "place": 29274}, "wikidata_dropped_by_filters": {"bengali label": 4266, "english label": 171}, "pool_in_bd": {"person": 21960, "org": 2445, "place": 16509}, "picked_entities": {"person": 2000, "place": 2000, "org": 1000}, "picked_in_bd": {"person": 1000, "place": 1000, "org": 500}, "aksharantar_pairs": {"pool": 18596, "picked": 3000}, "bengali_forms_seen_in_sample": 1774, "bengali_forms_unseen_in_sample": 6226, "picked_types_after_event_retag": {"event": 53, "name_word": 3000, "org": 1000, "person": 2000, "place": 1947}, "latin_is_spelling_false_entities": {"event": 47, "org": 234, "place": 588}, "seed": 20261129}
```

**Events and the licence column:** the name columns are byte-identical to the first version of the CSV (all 16,000
`name` values and every column except `type`, `licence` and the new `latin_is_spelling`; changed cells: `type` 106 (the 53
events, two rows each), `licence` 6,000, checked by a column-by-column comparison with the first version at `a354d276`).

**F2 (29 Nov).** Team 1's `spec_v1/run_f2.py` (sha256 `1651b372…`) with G9's fingerprint set v2 (set_sha256
`2826a3b8…`), run on the committed CSV two ways: one document per row (16,000 docs, text = the name) and the whole
file as one document. **0 flagged in both, 0 errors** (`ke2_names_bn_v1_f2.json`). A positive control (a document
holding the lab canary, next to a plain one) was dropped as expected, so the check was live. F2 matches runs of 13
words, and only one name here has 13 or more, so the per-row run can only find a name that is itself a whole short
benchmark item or a canary; the whole-file run covers runs across rows.

The F2 run was on the first version of the file (sha256 `1f062843…`, recorded in the json). The retag, the licence
text and the new column change no name text: the 16,000 per-row inputs (`doc_id` and name) are identical to the ones F2
scanned, so the per-row result stands; the whole-file run read the CSV text, and the new file differs from it only by
the added `latin_is_spelling` column, the `event` type and the `(inferred)` licence label. F2 was **not rerun** on the
new file.

## Not covered here

- R6 (misspellings, wrong/right pairs) comes in a **separate PR** (`ke2_misspell_bn_v1.csv`); it is not part of this
  one. `bn_word_sheets.py` here mines the candidates from the same two packs (one common Bengali spelling confusion
  apart, the wrong form at most a tenth as common); a Bengali reader checks the marks, and the file will hold the
  pairs marked as misspellings and, as a separate `kind`, the pairs marked as real-word confusions (both forms are
  real words), the way #1013 tags them.
