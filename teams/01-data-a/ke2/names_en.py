r"""KE2's request R4 (Team 4, Lab 5), Team 1's part: English names of people, places and organisations, from Wikidata.

    python -I teams/01-data-a/ke2/names_en.py --out out/ke2_r4 [--per-tier 2000]

Wikidata's data is CC0 (public domain dedication). The names are the items' English labels (rdfs:label @en), queried
through QLever's public SPARQL endpoint over Wikidata (https://qlever.cs.uni-freiburg.de/api/wikidata), because
query.wikidata.org times out on ranking all humans by sitelinks (HTTP 504 after 65 s, 28 Nov 2026).

Types (P31 is instance of, P279 subclass of):
  person        P31 Q5 (human), directly.
  place         P31/P279* one of Q486972 (human settlement), Q6256 (country), Q56061 (administrative territorial
                entity), Q811979 (built structure: landmarks such as the Colosseum or the Louvre); not a human,
                ministry, titular see or military base (NOT_PLACE). Not "government agency": US, Czech and Japanese
                city classes sit under it.
  organisation  P31/P279* one of ORG_CLASSES (business, company, international organisation, political party,
                university, educational institution, nonprofit, football club, musical group, government agency,
                research institute, museum, religious organisation, association); not a human and not one of
                NOT_ORG (the place classes, state, historical country, political territorial entity, geographic
                region, embassy, cabinet, titular see, aspect of history).
                Wikidata files countries, cities and ideas like "democracy" under organisation (Q43229), so the
                whole Q43229 tree is not used.
An item that two types return is kept under the first (person, place, organisation).
Two tiers per type, so the list has both names a model has surely seen and rarer ones:
  well-known    the --per-tier items with the most sitelinks (links from Wikipedia and sister projects)
  less-known    --per-tier items with 5 to 10 sitelinks, the first in MD5 order of the item IRI (a fixed, repeatable
                cut spread over all Q-ids; IRI order alone would take mostly the newest items)
A label is NFC-normalised, then kept only if every letter is Latin script (by its Unicode name: Latin-1, Extended
A/B and Additional, IPA such as schwa) and not a compatibility character (a ligature like U+FB01 or a digraph like U+01C5), the rest are
ASCII digits, combining diacritical marks (U+0300-U+036F), spaces or . , ' ’ ʻ - – & ( ) / !, it is 2 to 80
characters, and its first word has a capital letter or a digit (a name like "eBay" or "Barack
Obama", not a class label like "investment bank" or "history of Solidarity"); one row per (name, type).

What it writes, in --out (inside the repository's out/):
  names_en.csv      name,lang,script,type,source,licence,sitelinks,tier, as R4 asks (lang en, script Latn,
                    source wikidata:<Q-id>, licence CC0-1.0), sorted by type, tier, sitelinks (high first), name.
  r4_summary.json   the endpoint and its description of its Wikidata copy (?cmd=stats: the dump date, live updates),
                    each query and its sha256, the fetch time (UTC), counts per type and tier, the csv's sha256.
                    Wikidata changes every day, so a rerun later gives a slightly different list.
"""
import sys
sys.dont_write_bytecode = True

import argparse, csv, hashlib, io, json, time, unicodedata, urllib.error, urllib.parse, urllib.request  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ENDPOINT = "https://qlever.cs.uni-freiburg.de/api/wikidata"
USER_AGENT = "names-script/0.1 (python urllib)"
PLACE_CLASSES = ("Q486972", "Q6256", "Q56061", "Q811979")
ORG_CLASSES = ("Q4830453", "Q783794", "Q484652", "Q7278", "Q3918", "Q2385804", "Q163740", "Q476028", "Q215380",
               "Q327333", "Q31855", "Q33506", "Q1530022", "Q15911314")
NOT_PLACE = ("Q5", "Q192350", "Q15217609", "Q245016")
NOT_ORG = ("Q5",) + PLACE_CLASSES + ("Q7275", "Q3024240", "Q1048835", "Q82794", "Q3917681", "Q640506", "Q15217609",
                                     "Q17524420")
TYPES = {  # in priority order: an item two types return is kept under the first
    "person": {"classes": ("Q5",), "path": "wdt:P31", "not": ()},
    "place": {"classes": PLACE_CLASSES, "path": "wdt:P31/wdt:P279*", "not": NOT_PLACE},
    "organisation": {"classes": ORG_CLASSES, "path": "wdt:P31/wdt:P279*", "not": NOT_ORG},
}
PUNCT = set(" .,'\u2019\u02bb-\u2013&()/!")
PREFIXES = """PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX wikibase: <http://wikiba.se/ontology#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
"""


def query(spec, tier, n):
    values = " ".join(f"wd:{c}" for c in spec["classes"])
    sl = "FILTER(?sl >= 5 && ?sl <= 10)" if tier == "less-known" else ""
    order = "ORDER BY MD5(STR(?item)) ?item" if tier == "less-known" else "ORDER BY DESC(?sl) ?item"
    exclude = ""
    if spec["not"]:
        nots = " ".join(f"wd:{c}" for c in spec["not"])
        exclude = f"  FILTER NOT EXISTS {{ VALUES ?not {{ {nots} }} ?item wdt:P31/wdt:P279* ?not }}\n"
    return (PREFIXES + f"SELECT DISTINCT ?item ?label ?sl WHERE {{\n  VALUES ?class {{ {values} }}\n"
            f"  ?item {spec['path']} ?class .\n  ?item wikibase:sitelinks ?sl . {sl}\n{exclude}"
            f"  ?item rdfs:label ?label . FILTER(LANG(?label) = \"en\")\n}} {order} LIMIT {n}")


def latin(name):
    """Every letter Latin script (by Unicode name) and not a compatibility character (a ligature like U+FB01), the rest
    ASCII digits, PUNCT or combining diacritical marks (U+0300-U+036F)."""
    for ch in name:
        if ch in PUNCT or "0" <= ch <= "9" or "\u0300" <= ch <= "\u036f":
            continue
        if (unicodedata.category(ch).startswith("L") and unicodedata.name(ch, "").startswith("LATIN ")
                and not unicodedata.decomposition(ch).startswith("<compat>")):
            continue
        return False
    return True


def keep_name(label):
    """The NFC label with runs of spaces made one, if it is a Latin-script name (see the module doc); None otherwise."""
    name = " ".join(unicodedata.normalize("NFC", label).split())
    if not 2 <= len(name) <= 80 or not latin(name):
        return None
    return name if any(c.isupper() or c.isdigit() for c in name.split()[0]) else None


def rows_from(bindings, typ, tier):
    out = []
    for b in bindings:
        name = keep_name(b["label"]["value"])
        if name is None:
            continue
        qid = b["item"]["value"].rsplit("/", 1)[-1]
        out.append({"name": name, "lang": "en", "script": "Latn", "type": typ, "source": f"wikidata:{qid}",
                    "licence": "CC0-1.0", "sitelinks": int(b["sl"]["value"]), "tier": tier})
    return out


def dedupe_and_sort(rows):
    """One type per item (the first in TYPES), then one row per (name, type): the most sitelinks (then the lower
    Q-id) wins."""
    rank = {t: i for i, t in enumerate(TYPES)}
    by_item = {}
    for r in rows:
        if r["source"] not in by_item or rank[r["type"]] < rank[by_item[r["source"]]["type"]]:
            by_item[r["source"]] = r
    best = {}
    for r in by_item.values():
        k = (r["name"], r["type"])
        q = int(r["source"].split(":Q", 1)[1])
        if k not in best or (r["sitelinks"], -q) > (best[k]["sitelinks"], -int(best[k]["source"].split(":Q", 1)[1])):
            best[k] = r
    tier_rank = {"well-known": 0, "less-known": 1}
    return sorted(best.values(), key=lambda r: (r["type"], tier_rank[r["tier"]], -r["sitelinks"], r["name"]))


RETRY_CODES = (429, 500, 502, 503, 504)


def fetch(q, tries=4, wait=30, sleep=time.sleep):
    """The query's result rows. A busy endpoint (429, 500, 502, 503, 504) is retried after its Retry-After or wait * try
    seconds, up to tries times; any other error stops the run."""
    req = urllib.request.Request(ENDPOINT + "?" + urllib.parse.urlencode({"query": q}),
                                 headers={"User-Agent": USER_AGENT, "Accept": "application/sparql-results+json"})
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                return json.load(resp)["results"]["bindings"]
        except urllib.error.HTTPError as e:
            if e.code not in RETRY_CODES or attempt == tries:
                raise
            after = e.headers.get("Retry-After") if e.headers else None
            pause = int(after) if after and after.isdigit() else wait * attempt
            print(f"  HTTP {e.code}, retry {attempt} of {tries - 1} in {pause} s", flush=True)
            sleep(pause)


def endpoint_snapshot():
    """The endpoint's description of its Wikidata copy (?cmd=stats), or the error if it cannot be read."""
    req = urllib.request.Request(ENDPOINT + "?cmd=stats", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            d = json.load(resp)
        return {"name_index": d.get("name-index"), "git_hash_index": d.get("git-hash-index")}
    except (urllib.error.URLError, ValueError) as e:
        return {"error": f"{type(e).__name__}: {e}"}


def to_csv(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["name", "lang", "script", "type", "source", "licence", "sitelinks", "tier"],
                       lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="out/ke2_r4", help="output folder inside the repository's out/")
    ap.add_argument("--per-tier", type=int, default=2000)
    a = ap.parse_args(argv)
    out = (REPO / a.out).resolve() if not Path(a.out).is_absolute() else Path(a.out).resolve()
    if (REPO / "out").resolve() not in out.parents:
        raise SystemExit("ERROR: --out must be inside the repository's out/ folder")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"ERROR: {out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows, queries, counts = [], [], {}
    for typ, spec in TYPES.items():
        for tier in ("well-known", "less-known"):
            q = query(spec, tier, a.per_tier)
            if queries:
                time.sleep(2)  # one query at a time, with a pause: a public endpoint
            got = fetch(q)
            kept = rows_from(got, typ, tier)
            queries.append({"type": typ, "tier": tier, "query": q, "sha256": hashlib.sha256(q.encode()).hexdigest(),
                            "rows_returned": len(got), "rows_kept": len(kept)})
            rows += kept
            print(f"{typ} {tier}: {len(got)} returned, {len(kept)} labels kept", flush=True)
    snapshot = endpoint_snapshot()
    final = dedupe_and_sort(rows)
    for r in final:
        counts.setdefault(r["type"], {}).setdefault(r["tier"], 0)
        counts[r["type"]][r["tier"]] += 1
    text = to_csv(final)
    (out / "names_en.csv").write_text(text, encoding="utf-8", newline="\n")
    summary = {"request": "KE2 (Team 4) R4, Team 1's part: English names (people, places, organisations)",
               "endpoint": ENDPOINT, "endpoint_snapshot": snapshot, "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "licence": "CC0-1.0 (Wikidata)", "per_tier": a.per_tier, "queries": queries, "counts": counts,
               "rows": len(final), "csv_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
               "seconds": round(time.time() - t0, 1)}
    (out / "r4_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
                                         newline="\n")
    print(f"{len(final):,} names -> {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
