"""KE2 (Team 4) request R4 for Data B: Telugu names with Telugu and Latin spellings.

Builds teams/02-data-b/mix/ke2_names_te_v1.csv from two public sources:
  * Wikidata (CC0): people with Indian citizenship, and places in Andhra Pradesh
    and Telangana, that carry both a Telugu (te) and an English (en) label.
  * Aksharantar (ai4bharat, CC BY 4.0), optional with --aksharantar: Telugu and
    romanised word pairs, kept as kind=word so KE2 can tell them apart from names.

Python 3.8+, standard library only. Run on your own machine (it needs internet):
    python3 ke2_names_te.py --out ke2_names_te_v1.csv [--aksharantar] [--limit 6000]
It prints counts, the sha256 of the CSV, and 20 random rows to spot-check.
"""
import argparse
import csv
import hashlib
import io
import json
import random
import re
import sys
import time
import unicodedata as ud
import urllib.parse
import urllib.request
import zipfile

UA = "era-v5-lab Data B KE2 R4 (https://github.com/theschoolofai/era-v5-lab)"
WDQS = "https://query.wikidata.org/sparql"
AKSHARANTAR = "https://huggingface.co/datasets/ai4bharat/Aksharantar/resolve/main/tel.zip"

QUERIES = {
    # people: Indian citizenship, human
    "person": """
SELECT ?item ?te ?en WHERE {{
  ?item wdt:P31 wd:Q5 ; wdt:P27 wd:Q668 .
  ?item rdfs:label ?te . FILTER(LANG(?te) = "te")
  ?item rdfs:label ?en . FILTER(LANG(?en) = "en")
}} LIMIT {limit}""",
    # places located (at any depth) in Andhra Pradesh (Q1159) or Telangana (Q677037)
    "place": """
SELECT ?item ?te ?en WHERE {{
  VALUES ?state {{ wd:Q1159 wd:Q677037 }}
  ?item wdt:P131+ ?state .
  ?item rdfs:label ?te . FILTER(LANG(?te) = "te")
  ?item rdfs:label ?en . FILTER(LANG(?en) = "en")
}} LIMIT {limit}""",
}

TE_OK = re.compile(r"^[ఀ-౿‌‍ .\-]+$")
LATIN_OK = re.compile(r"^[A-Za-z .'\-]+$")
PAREN = re.compile(r"\s*\([^)]*\)\s*$")


def fetch(url, data=None, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": UA,
                                                                  "Accept": "application/sparql-results+json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:  # network or timeout: wait and retry
            print(f"  retry {k + 1}/{tries}: {e}", file=sys.stderr)
            time.sleep(5 * (k + 1))
    raise SystemExit(f"could not fetch {url}")


def clean_pair(te, en):
    te = ud.normalize("NFC", PAREN.sub("", te).strip())
    en = PAREN.sub("", en).strip()
    if not te or not en or not TE_OK.match(te) or not LATIN_OK.match(en):
        return None
    if not any("ఀ" <= c <= "౿" for c in te):
        return None
    return te, en


def wikidata(kind, limit):
    q = QUERIES[kind].format(limit=limit)
    body = urllib.parse.urlencode({"query": q, "format": "json"}).encode()
    res = json.loads(fetch(WDQS, data=body))
    rows = []
    for b in res["results"]["bindings"]:
        pair = clean_pair(b["te"]["value"], b["en"]["value"])
        if pair:
            rows.append({"name_te": pair[0], "name_latin": pair[1], "lang": "te", "kind": kind,
                         "source": "wikidata", "source_id": b["item"]["value"].rsplit("/", 1)[-1],
                         "licence": "CC0-1.0"})
    return rows


def aksharantar(limit):
    z = zipfile.ZipFile(io.BytesIO(fetch(AKSHARANTAR)))
    rows = []
    for name in z.namelist():
        if not name.endswith(".json"):
            continue
        for line in z.read(name).decode("utf-8").splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue
            pair = clean_pair(d.get("native word", ""), d.get("english word", ""))
            if pair:
                rows.append({"name_te": pair[0], "name_latin": pair[1], "lang": "te", "kind": "word",
                             "source": "aksharantar:" + name.rsplit("/", 1)[-1],
                             "source_id": d.get("unique_identifier", ""), "licence": "CC-BY-4.0"})
    random.Random(0).shuffle(rows)
    return rows[:limit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ke2_names_te_v1.csv")
    ap.add_argument("--limit", type=int, default=6000, help="rows asked per Wikidata query")
    ap.add_argument("--aksharantar", action="store_true", help="also add Aksharantar word pairs")
    ap.add_argument("--aksharantar-limit", type=int, default=3000)
    a = ap.parse_args()

    t0 = time.time()
    rows = []
    for kind in ("person", "place"):
        got = wikidata(kind, a.limit)
        print(f"wikidata {kind}: {len(got)} pairs")
        rows += got
    if a.aksharantar:
        got = aksharantar(a.aksharantar_limit)
        print(f"aksharantar: {len(got)} pairs")
        rows += got

    seen, out = set(), []
    for r in rows:
        key = (r["name_te"], r["name_latin"].lower(), r["kind"])
        if key not in seen:
            seen.add(key)
            out.append(r)
    out.sort(key=lambda r: (r["kind"], r["name_latin"].lower()))

    cols = ["name_te", "name_latin", "lang", "kind", "source", "source_id", "licence"]
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out)
    sha = hashlib.sha256(open(a.out, "rb").read()).hexdigest()

    counts = {}
    for r in out:
        counts[r["kind"]] = counts.get(r["kind"], 0) + 1
    print(f"rows {len(out)} by kind {counts}")
    print(f"sha256 {sha}  {a.out}")
    print(f"wall {time.time() - t0:.1f} s")
    print("\n20 random rows to spot-check (Telugu | Latin | kind):")
    for r in random.Random(1).sample(out, min(20, len(out))):
        print(f"  {r['name_te']}  |  {r['name_latin']}  |  {r['kind']}")


if __name__ == "__main__":
    main()
