# KE2 request R4, Team 1's part: English names (people, places, organisations)

Requested by Team 4 (KE2) for Lab 5 design task 00 (spelling, new words, rare words): R4, "names (people, places, orgs)
with Indic and Latin spellings, e.g. Wikidata labels (CC0) or Aksharantar pairs (CC BY 4.0):
`name,lang,script,type,source,licence`", from Team 2, with Team 1 for English. This is the English part.

```
python -I teams/01-data-a/ke2/names_en.py --out out/ke2_r4
```

Standard library only; needs the network. Six queries, about 1 min when the endpoint is free (a 2 s pause between
queries). HTTP 429, 500, 502, 503 and 504 are retried after the endpoint's Retry-After, or 30, 60 and 90 s, so a busy
endpoint makes a run slower (the committed run, fetched 30 Nov 2026 07:35 UTC, took 52 s with no retry; the 28 Nov run
took 290 s with four).

## What changed on 30 Nov (review on #972)

rjvim's review of #972 (30 Nov, at 94367332) asked for three changes, the first two after TSAI's rulings on #1013
(Data B's Devanagari R4), which TSAI approved once they were applied there. All three are applied here; the list was
fetched again (30 Nov 2026, 07:35 UTC), so it also moved a little with Wikidata (see Limits).

1. **Built structures are not places.** `Q811979` (built structure) is no longer a place class, so airports, stations,
   mosques, abbeys, highways, towers and museum buildings are gone from `place`. Places are now human settlements
   (`Q486972`), countries (`Q6256`) and administrative territorial entities (`Q56061`) and their subclasses. An item
   that is one of those and also a structure class stays out (`NOT_PLACE`; ids and labels below), and so does an
   ecclesiastical district (`Q1492823`: dioceses and eparchies, 5 rows, added after the review). The organisation
   query is unchanged: `NOT_ORG` names `Q811979` explicitly, so the two organisation queries have the same sha256 as
   on 28 Nov and no structure moved into `organisation`.
2. **People known for a crime, and victims, are dropped.** Every person's English Wikidata description is screened
   with one word list, in both tiers, with no judgment calls (below). The drop log keeps only the Wikidata id, type,
   tier and a reason: no name and no description text, here or in `names_en_dropped.csv`.
3. **A label with a bracket is dropped** (not stripped: removing `(Marxist)` from `Communist Party of India (Marxist)`
   gives another party). `S.L. Benfica (roller hockey)`, `Citibank (Hong Kong)`, `Lishuiqiao Nan (S) station` and
   `Cocos (Keeling) Islands` all go. `(` and `)` are no longer allowed characters. The 28 Nov list had 32 bracketed
   labels (17 organisations, 14 places, 1 person): 26 are dropped by this rule (17, 8 and 1; 8 of the 14 places) and the
   other 6 places left as built structures (rule 1).

**Structure classes** (labels read from the Wikidata API on 30 Nov 2026), the first group named by TSAI on #1013 and by
rjvim, the second found by checking the kept places (castles, forts, gates, walls and concentration camps are also
filed under a settlement class in Wikidata, so they stayed in):

| Q-id | Label | Q-id | Label |
|---|---|---|---|
| Q41176 | building | Q23413 | castle |
| Q34442 | road | Q17715832 | castle ruin |
| Q269949 | highway | Q57821 | fortification |
| Q12323 | dam | Q57831 | fortress |
| Q33506 | museum | Q1785071 | fort |
| Q55488 | railway station | Q82117 | city gate |
| Q12819564 | station | Q42948 | wall |
| Q1248784 | airport | Q27627826 | separation barrier |
| Q24398318 | religious building | Q1784293 | cordon |
| Q32815 | mosque | Q152081 | concentration camp |
| Q160742 | abbey | Q19860854 | destroyed building or structure |
| Q4989906 | monument | Q1492823 | ecclesiastical district (not a structure: dioceses, eparchies) |
| Q12518 | tower | | |

**People screen.** A person is dropped if the English description has any of these words, whole words, any case, with an
optional plural `s` (`thieves` too): `terrorist`, `gangster`, `mobster`, `mafia`, `murderer`, `killer`, `assassin`,
`rapist`, `convicted`, `criminal`, `victim`, `thief`, and the phrases `drug lord`, `drug trafficker`, `drug kingpin`,
`sex offender` (16 words and phrases; the regex is in `r4_summary.json`; "serial killer" and "murder victim" are covered by
`killer` and `victim`; the words of a phrase may be separated by any spaces, but not by a hyphen). #1013's words are
terrorist, gangster, convicted, assassin, rapist, serial killer, mafia and victim; rjvim's on #972 are murderer, mobster
and killer; criminal, the three drug phrases, thief and sex offender are ours, added to catch descriptions like "drug
lord". One matching description drops the item: the live QLever copy sometimes returns an item with two English
descriptions. A dropped name is **not** replaced from the next candidates: the script takes the first 2,000
of each tier and filters, as before, so a tier keeps what is left of its 2,000. **13 people have no English
description** (all in the less-known tier, none in the well-known tier), so they cannot be screened and stay. The screen
is a word match, so it is coarse both ways: a person described as a "criminal defense lawyer" would be dropped, and a
person with a crime history but a plain description stays.

| Dropped | well-known | less-known | Total |
|---|---:|---:|---:|
| person, crime or victim description (`crime_or_victim_description`) | 11 | 11 | 22 |
| person, bracketed label (`bracketed_label`) | 0 | 1 | 1 |
| place, bracketed label | 2 | 6 | 8 |
| organisation, bracketed label | 1 | 16 | 17 |
| **total** | 14 | 34 | 48 |

`results/r4/names_en_dropped.csv` has these 48 rows, columns `source,type,tier,reason`.

**Place check.** Against the list at 94367332 (28 Nov), 388 of 3,949 places left, 382 came in and 3,561 stayed. Of the 388
that left, 375 are built structures by Wikidata's class chain, 8 have a bracketed label and 5 are dioceses or eparchies
(`Q1492823`); the 5 dioceses are exactly what adding that class removed from the previous build. In the new list, 16
of 3,943 places still have `Q811979` somewhere in their class chain, each through a second class that makes it a settlement, a country or a territory: a city-state,
two ancient cities, a micronation, a beach neighbourhood, a katorga (a penal labour site) and ten khutors or chutars
(small rural settlements). I kept them. In 50 random
places (seed 972) the `P31` classes of every one were settlements, regions or countries (city, village of Poland,
oblast, sovereign state, municipality of Spain, kecamatan and the like): none is a structure.

## What it gives

`results/r4/names_en.csv` (committed: names only, CC0), 11,843 rows (11,893 on 28 Nov), sha256 `2638172d…`:

| Type | Well-known | Less-known | Total | 28 Nov total |
|---|---:|---:|---:|---:|
| person | 1,974 | 1,984 | 3,958 | 3,985 |
| place | 1,973 | 1,970 | 3,943 | 3,949 |
| organisation | 1,986 | 1,956 | 3,942 | 3,959 |
| **total** | 5,933 | 5,910 | 11,843 | 11,893 |

Each tier is 2,000 items before the label filter, the one-row-per-name merge and the drops above, which is why the
tiers are a little under 2,000.

Columns: `name,lang,script,type,source,licence` as asked (`en`, `Latn`, `wikidata:<Q-id>`, `CC0-1.0`), plus `sitelinks`
and `tier`. For example `Barack Obama,en,Latn,person,wikidata:Q76,CC0-1.0,343,well-known`. A name with a comma is
quoted (`"Washington, D.C."`). 1,216 names have characters outside ASCII: 1,198 have non-ASCII letters or accents,
437 of them from Latin Extended-A/B or Latin Extended Additional (`Łódź`, `Real Madrid Club de Fútbol`); the other 18
have only `’` or `–`.

**How names are chosen.** The English labels of Wikidata items, by type:

- **person:** instance of human (Q5), whose English description has none of the crime and victim words above.
- **place:** instance of a human settlement, a country or an administrative territorial entity (or their subclasses);
  not a human, a ministry, a titular see, a military base, an ecclesiastical district or one of the structure classes
  above, so landmarks such as the Colosseum or the Louvre and dioceses are not places. ("Government agency" is not excluded: Wikidata puts US, Czech and Japanese
  city classes under it.)
- **organisation:** instance of a business, company, international organisation, political party, university,
  educational institution, nonprofit, football club, musical group, government agency, research institute, museum,
  religious organisation or association (or their subclasses); not a human, not a place or built structure, and not a state, historical
  country, political territorial entity, geographic region, embassy, cabinet, titular see or "aspect of history". The whole "organization" tree (Q43229) is not used: Wikidata puts countries,
  cities and ideas like "democracy" under it.

An item two types return is kept under the first (person, place, organisation). Two tiers per type, 2,000 items each
before filtering:

- **well-known:** the items with the most sitelinks (links from Wikipedias and sister projects), for names a model has
  surely seen;
- **less-known:** items with 5 to 10 sitelinks, the first 2,000 in MD5 order of the item IRI, for rarer names (a fixed
  cut spread over all Q-ids; IRI order alone takes mostly the newest items).

A label is NFC-normalised and kept if every letter is Latin script (by its Unicode name) and not a compatibility
character (a ligature like `ﬁ`), the other characters are ASCII digits, combining accents (U+0300-U+036F), spaces or
`. , ' ’ ʻ - – & / !` (no brackets), it has 2 to 80 characters, and its first word has a capital or a digit (`Barack Obama`, `eBay`, `1. FC Köln`; not a class label like `investment bank` or `history of Solidarity`). One
row per name and type.

## Limits

- **Wikidata changes.** The queries ran on QLever's copy of Wikidata (the dump of 10 Aug 2026, updated live; recorded
  in `r4_summary.json`). Two runs on 28 Nov (18:40 and 18:45 UTC) gave the same csv, and two runs on 30 Nov (07:35 and
  07:36 UTC; the committed one is the first) gave a byte-identical `names_en.csv` and `names_en_dropped.csv`. The
  30 Nov list differs from the 28 Nov one by the rules above and by two days of Wikidata edits (the organisation
  queries are identical, yet 18 of the 28 Nov organisations are gone: 17 by the bracket rule, one by an edit). A run on a later day
  can differ slightly. `query.wikidata.org` timed out on the people-by-sitelinks query (HTTP 504 after 65 s), so QLever's public
  endpoint is used.
- **Types follow Wikidata's classes, so they are approximate.** A few remain odd (`United States Cabinet` as an
  organisation; dioceses and eparchies are not places, `Q1492823`). A few chains are missing (Starbucks, ExxonMobil,
  H&M): Wikidata files their class under built structure (Starbucks: "café chain"), so on 28 Nov they counted as places
  (between the two sitelink cuts, so not in the list), and now they are neither places nor organisations (`NOT_ORG`
  still names built structure).
- **The crime screen is a word match on a description,** not a judgment about the person: see People screen above for
  both kinds of error, and for the 13 people without a description. It is coarse: two well-known people known for
  organising the Holocaust (Q28085, Q43067) have descriptions without the listed words and stay, as does one borderline
  case (Q6838025).
- **Places still include** unions of states (EU, AU, ASEAN, Arab League, CIS, Benelux), Islamic State (classes caliphate,
  armed organization) and historical states and dynasties (Ancient Greece, Sumer, the Han, Tang and Yuan dynasties).
  These are organisation or state names, not personal data.
- **Organisations include** 5 space stations, 5 museum ships, 5 UFC events, 4 ethnic groups and 2 plantations, unchanged
  since 28 Nov (museum is an organisation class).
- **People churn against 28 Nov.** Of the 3,985 people then, 28 are gone: 23 by the rules (22 by the crime screen, 1 by
  the bracket rule) and 5 by Wikidata edits (Q23559 and Q44272 lost their English label on 29 Nov; Q51114, Q52395487 and
  Q53713 fell out at the 90-sitelink cut); 1 came in (Q61071). 3,957 stayed.
- **Personal data.** The names are the public Wikidata labels of notable people (CC0). People known for a crime and
  crime victims are dropped as above, and the drop log has no names.
- **No refill.** A dropped item is not replaced, so the tiers are 2,000 minus the label filter and the drops.
- **Sitelink counts are Wikidata's.** Some look odd: True Jesus Church (Q1859) has 287, checked on wikidata.org.
- **Labels are Wikidata's English labels,** not always the form found in text (`Donald J. Trump`).
- **English only.** Latin spellings of Indic names (Aksharantar, Wikidata labels in Indic scripts) are Team 2's part.

## Files

`ke2/names_en.py`, `ke2/tests/test_names_en.py` (no network), `ke2/results/r4/names_en.csv`, `names_en_dropped.csv`
(`source,type,tier,reason`, no names), `r4_summary.json` (the endpoint's snapshot, each query and its sha256, counts,
drop counts per reason, people screened and without a description) and `run.log`.
