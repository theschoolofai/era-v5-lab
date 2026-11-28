# KE2 request R4, Team 1's part: English names (people, places, organisations)

Requested by Team 4 (KE2) for Lab 5 design task 00 (spelling, new words, rare words): R4, "names (people, places, orgs)
with Indic and Latin spellings, e.g. Wikidata labels (CC0) or Aksharantar pairs (CC BY 4.0):
`name,lang,script,type,source,licence`", from Team 2, with Team 1 for English. This is the English part.

```
python -I teams/01-data-a/ke2/names_en.py --out out/ke2_r4
```

Standard library only; needs the network. Six queries, about 1.5 min when the endpoint is free (a 2 s pause between
queries). HTTP 429, 500, 502, 503 and 504 are retried after the endpoint's Retry-After, or 30, 60 and 90 s, so a busy
endpoint makes a run slower (the committed run took 290 s, with four retries).

## What it gives

`results/r4/names_en.csv` (committed: names only, CC0), 11,893 rows, sha256 `fe378670…`:

| Type | Well-known | Less-known | Total |
|---|---:|---:|---:|
| person | 1,989 | 1,996 | 3,985 |
| place | 1,975 | 1,974 | 3,949 |
| organisation | 1,987 | 1,972 | 3,959 |
| **total** | 5,951 | 5,942 | 11,893 |

Columns: `name,lang,script,type,source,licence` as asked (`en`, `Latn`, `wikidata:<Q-id>`, `CC0-1.0`), plus `sitelinks`
and `tier`. For example `Barack Obama,en,Latn,person,wikidata:Q76,CC0-1.0,343,well-known`. A name with a comma is
quoted (`"Washington, D.C."`). 1,201 names have characters outside ASCII: 1,181 have non-ASCII letters or accents,
407 of them from Latin Extended-A/B or Latin Extended Additional (`Łódź`, `Real Madrid Club de Fútbol`); the other 20
have only `’` or `–`.

**How names are chosen.** The English labels of Wikidata items, by type:

- **person:** instance of human (Q5).
- **place:** instance of a human settlement, a country, an administrative territorial entity or a built structure (or
  their subclasses), so landmarks such as the Colosseum or the Louvre are places; not a human, a ministry, a titular
  see or a military base. ("Government agency" is not excluded: Wikidata puts US, Czech and Japanese city classes under
  it.)
- **organisation:** instance of a business, company, international organisation, political party, university,
  educational institution, nonprofit, football club, musical group, government agency, research institute, museum,
  religious organisation or association (or their subclasses); not a human, not a place, and not a state, historical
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
`. , ' ’ ʻ - – & ( ) / !`, it has 2 to 80 characters, and its first word has a capital or a digit (`Barack Obama`, `eBay`, `1. FC Köln`; not a class label like `investment bank` or `history of Solidarity`). One
row per name and type.

## Limits

- **Wikidata changes.** The queries ran on QLever's copy of Wikidata (the dump of 10 Aug 2026, updated live; recorded
  in `r4_summary.json`). Two runs on 28 Nov (18:40 and 18:45 UTC) gave the same csv; a run on a later day can differ
  slightly. `query.wikidata.org` timed out on the people-by-sitelinks query (HTTP 504 after 65 s), so QLever's public
  endpoint is used.
- **Types follow Wikidata's classes, so they are approximate.** A few remain odd (`United States Cabinet` and a
  historical embassy as organisations, a diocese as a place). A few chains are missing (Starbucks, ExxonMobil, H&M):
  Wikidata files their class under built structure (Starbucks: "café chain"), so they count as places, where they fall
  below the well-known cut (about 99 sitelinks) and above the 5-10 band.
- **Sitelink counts are Wikidata's.** Some look odd: True Jesus Church (Q1859) has 287, checked on wikidata.org.
- **Labels are Wikidata's English labels,** not always the form found in text (`Donald J. Trump`).
- **English only.** Latin spellings of Indic names (Aksharantar, Wikidata labels in Indic scripts) are Team 2's part.

## Files

`ke2/names_en.py`, `ke2/tests/test_names_en.py` (no network), `ke2/results/r4/names_en.csv`, `r4_summary.json` (the
endpoint's snapshot, each query and its sha256, counts) and `run.log`.
