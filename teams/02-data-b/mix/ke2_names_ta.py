"""KE2 request R4 (Team 4, Lab 5), Tamil: names with Tamil and Latin spellings, from Wikidata (CC0).

Standard library only (Python 3.10+). Run from the folder that holds this script:

  python ke2_names_ta.py                       # query Wikidata (QLever copy), save the raw answers, build the list
  python ke2_names_ta.py --endpoint wdqs       # use query.wikidata.org instead (about 30 min at 1 query a minute)
  python ke2_names_ta.py --raw ke2_names_ta_raw.tsv   # rebuild exactly from the saved raw answers

Inputs next to the script:
  ke2_names_ta_review.csv   the reader's decisions (keep / replace / variant) for 120 flagged pairs
  ke2_names_ta_read100_verdicts.csv  the reader's same/diff verdicts on the 100 random pairs (diff pairs are left out)

Outputs (in --out, default this folder):
  ke2_names_ta_raw.tsv      every Wikidata answer used (pool, qid, Tamil label, English label, sitelinks)
  ke2_names_ta_v1.csv       the list: two rows per name (Taml + Latn), linked by id
  ke2_names_ta_v1.json      counts, filters, sha256 of the csv and of the raw file, the queries
  ke2_names_ta_read100.csv  100 random pairs of the final list for a reader check (seed 2)
"""
import argparse, csv, difflib, hashlib, json, os, random, re, sys, time, unicodedata, urllib.parse, urllib.request

ENDPOINTS = {  # QLever serves a full Wikidata copy with no rate limit (Team 1's #972 uses it too)
    "qlever": "https://qlever.dev/api/wikidata",  # was qlever.cs.uni-freiburg.de, which now redirects here
    "wdqs": "https://query.wikidata.org/sparql",  # rate-limited to 1 query a minute during its Nov 2026 outage
}
PREFIX = ("PREFIX wdt: <http://www.wikidata.org/prop/direct/> PREFIX wd: <http://www.wikidata.org/entity/> "
          "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> PREFIX wikibase: <http://wikiba.se/ontology#> ")
UA = "era-v5-ke2-tamil-names/2.0 (ERA V5 lab, Team 2 Data B)"
LBL = ('?x rdfs:label ?ta. FILTER(lang(?ta)="ta") ?x rdfs:label ?en. FILTER(lang(?en)="en") '
       '?x wikibase:sitelinks ?sl.')
ORG_CLASSES = ["Q7278", "Q3918", "Q4830453", "Q783794", "Q891723", "Q1664720", "Q2385804", "Q163740", "Q875538",
               "Q1110794", "Q11032", "Q476028", "Q189004", "Q3914", "Q1137809", "Q15911314", "Q4287745", "Q31855",
               "Q1331793", "Q2085381", "Q43229"]  # party, university, business, company, public company, ...
POOLS = [  # (pool, type, where)
    ("per_ta", "person", "?x wdt:P31 wd:Q5. { ?x wdt:P1412 wd:Q5885 } UNION { ?x wdt:P103 wd:Q5885 }"),
    ("per_lk", "person", "?x wdt:P27 wd:Q854; wdt:P31 wd:Q5."),
    ("per_in", "person", "?x wdt:P27 wd:Q668; wdt:P31 wd:Q5."),
    ("pl_tn", "place", "?x wdt:P131+ wd:Q1445."),
    ("pl_lk", "place", "?x wdt:P17 wd:Q854; wdt:P625 ?c."),
    ("org_tn", "org", "?x wdt:P159/wdt:P131* wd:Q1445."),
] + [(f"org_{c}", "org", f"VALUES ?ctry {{ wd:Q668 wd:Q854 }} ?x wdt:P31 wd:{c}; wdt:P17 ?ctry.") for c in ORG_CLASSES]
TYPE_ORDER = {"person": 0, "org": 1, "place": 2}  # an item found by two pools keeps the first type in this order
QUOTA = {"person": 2200, "place": 2200, "org": 600}

DROP = {  # checked by hand in v1: not a name, or a wrong English label on Wikidata
    "Q1860": "language", "Q5885": "language", "Q13267": "language", "Q11708": "region", "Q771405": "region",
    "Q499481": "tectonic plate", "Q213394": "event", "Q242036": "proposed state", "Q3048097": "sport",
    "Q1639576": "transit system", "Q912158": "movement",
    "Q982109": "English label vandalised ('Mayank jangid' for M. S. Swaminathan)",
    "Q913399": "English label wrong ('Kudanthaiyan' for Kumbakonam)", "Q2837501": "English label wrong (AIMIM)",
    "Q7445882": "English label is not a clean name",
}
TA_OK = re.compile(r"^[஀-௿ .\-'’]+$")
LATN_OK = re.compile(r"^[A-Za-zÀ-ɏḀ-ỿ .,\-'’&–]+$")
ZW = re.compile("[​-‍⁠﻿]")


class Follow308(urllib.request.HTTPRedirectHandler):
    """Python 3.10's urllib does not follow 308 redirects; follow them like 301."""
    def http_error_308(self, req, fp, code, msg, headers):
        return self.http_error_301(req, fp, 301, msg, headers)


OPENER = urllib.request.build_opener(Follow308)


def tsv_literal(s):
    """Parse a TSV literal like "text"@ta. QLever does not escape inner quotes ("\"Buffoon\" N. S. ..." comes
    back as ""Buffoon" N. S. ..."), so fall back to taking everything between the outer quotes."""
    body = s.rsplit("@", 1)[0]
    try:
        return json.loads(body)
    except ValueError:
        if len(body) >= 2 and body[0] == body[-1] == '"':
            return body[1:-1].replace('\\"', '"').replace("\\t", "\t").replace("\\n", "\n").replace("\\\\", "\\")
        raise


def sparql_tsv(where, endpoint):
    q = PREFIX + f"SELECT ?x ?ta ?en ?sl WHERE {{ {where} {LBL} }}"
    url = ENDPOINTS[endpoint] + "?query=" + urllib.parse.quote(q)
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/tab-separated-values"})
    for attempt in range(4):
        try:
            with OPENER.open(req, timeout=120) as r:
                text = r.read().decode("utf-8")
            rows = []
            for line in text.splitlines()[1:]:
                f = line.split("\t")
                if len(f) != 4:
                    raise ValueError("cut-off answer")
                qid = f[0].rsplit("/", 1)[-1].rstrip(">")
                ta = tsv_literal(f[1])
                en = tsv_literal(f[2])
                sl = f[3].split("^^")[0].strip('"')
                rows.append((qid, ta, en, sl))
            return rows
        except Exception as e:  # noqa: BLE001
            print(f"  retry {attempt + 1}: {e}", file=sys.stderr)
            time.sleep(65 if "429" in str(e) else 10 * (attempt + 1))
    raise SystemExit("Wikidata query failed: " + where)


def fetch(raw_path, endpoint):
    with open(raw_path, "w", encoding="utf-8", newline="\n") as f:
        for n, (pool, typ, where) in enumerate(POOLS):
            if endpoint == "wdqs" and n:
                time.sleep(62)  # one query a minute
            rows = sparql_tsv(where, endpoint)
            print(f"{pool:10s} {len(rows):6d}", file=sys.stderr)
            for qid, ta, en, sl in rows:
                f.write("\t".join([pool, typ, qid, ta.replace("\t", " ").replace("\n", " "),
                                   en.replace("\t", " ").replace("\n", " "), sl]) + "\n")


# --- rough Tamil -> Latin, used only to test that each Latin word spells the matching Tamil word ---
V = {"அ": "a", "ஆ": "aa", "இ": "i", "ஈ": "ii", "உ": "u", "ஊ": "uu", "எ": "e", "ஏ": "ee", "ஐ": "ai", "ஒ": "o", "ஓ": "oo", "ஔ": "au"}
VS = {"ா": "aa", "ி": "i", "ீ": "ii", "ு": "u", "ூ": "uu", "ெ": "e", "ே": "ee", "ை": "ai", "ொ": "o", "ோ": "oo", "ௌ": "au"}
C = {"க": "k", "ங": "ng", "ச": "s", "ஞ": "nj", "ட": "d", "ண": "n", "த": "th", "ந": "n", "ப": "p", "ம": "m", "ய": "y",
     "ர": "r", "ல": "l", "வ": "v", "ழ": "zh", "ள": "l", "ற": "r", "ன": "n", "ஜ": "j", "ஷ": "sh", "ஸ": "s", "ஹ": "h", "ஶ": "sh"}


def rough_latin(s):
    out, i = [], 0
    while i < len(s):
        ch, nxt = s[i], s[i + 1] if i + 1 < len(s) else ""
        if ch in C:
            if nxt == "்":
                out.append(C[ch]); i += 2; continue
            if nxt in VS:
                out.append(C[ch] + VS[nxt]); i += 2; continue
            out.append(C[ch] + "a"); i += 1; continue
        out.append(V.get(ch, "" if ch == "ஃ" else ch)); i += 1
    return "".join(out)


def skel(s):
    s = re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", s.lower()))
    for a, b in (("th", "t"), ("dh", "d"), ("bh", "b"), ("ph", "p"), ("kh", "k"), ("gh", "g"), ("zh", "l"),
                 ("sh", "s"), ("ch", "s"), ("j", "s")):
        s = s.replace(a, b)
    s = re.sub(r"[aeiouy]+", "", s.translate(str.maketrans("bgfcwqxz", "pkpsvkks")))
    return re.sub(r"(.)\1+", r"\1", s)


def sim(ta, en):
    return difflib.SequenceMatcher(None, skel(rough_latin(ta)), skel(en)).ratio()


def words(s):
    s = re.sub(r"[(),&\-–]", " ", s.replace(".", ". "))
    return [w.strip(".'’") for w in s.split() if w.strip(".'’")]


def same_words(ta, en, thr=0.45):
    """True when each Latin word spells the matching Tamil word (the Telugu reader's rule in #978)."""
    a, b = words(ta), words(en)
    if len(a) != len(b):
        if sim("".join(a), "".join(b)) >= 0.8:  # one side writes the name as one word: கமல்ஹாசன் / Kamal Haasan
            return True, "joined"
        return False, "word count"
    if not a:
        return False, "empty"
    worst = min(sim(x, y) for x, y in zip(a, b))
    return (worst >= thr), ("ok" if worst >= thr else "word differs")


def clean(ta, en):
    ta = unicodedata.normalize("NFC", ta).strip()
    en = unicodedata.normalize("NFC", en).strip()
    if "(" not in en:
        ta = re.sub(r"\s*\([^)]*\)", "", ta)
    ta = re.sub(r"\s+", " ", ta).rstrip(".").strip()
    en = re.sub(r"\s+", " ", en)
    return ta, en


def md5key(qid):
    return hashlib.md5(qid.encode()).hexdigest()


def build(raw_path, review_path, out, read_path=None):
    items = {}  # qid -> dict
    pools_seen = {}
    with open(raw_path, encoding="utf-8") as f:
        for line in f:
            pool, typ, qid, ta, en, sl = line.rstrip("\n").split("\t")
            pools_seen[pool] = pools_seen.get(pool, 0) + 1
            old = items.get(qid)
            if old is None or TYPE_ORDER[typ] < TYPE_ORDER[old["type"]]:
                items[qid] = dict(qid=qid, type=typ, ta=ta, en=en, sl=int(sl), pool=pool)

    review = {}
    if os.path.exists(review_path):
        with open(review_path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                review[r["id"]] = r

    drops, kept = {}, []
    for it in items.values():
        ta, en = clean(it["ta"], it["en"])
        rv = review.get(it["qid"])
        reason = None
        if it["qid"] in DROP:
            reason = "dropped by hand"
        elif not TA_OK.match(ta) or ZW.search(ta) or not re.search("[஀-௿]", ta):
            reason = "Tamil label not clean Tamil script"
        elif not LATN_OK.match(en) or re.fullmatch(r"Q\d+", en):
            reason = "Latin label not clean Latin script"
        it.update(ta=ta, en=en, src="wikidata", variants=[])
        if reason is None and rv and rv["decision"] == "replace":
            it.update(ta=unicodedata.normalize("NFC", rv["final_tamil"].strip()), en=rv["final_latin"].strip(),
                      src="wikidata+reader")
        if reason is None:
            ok, why = same_words(it["ta"], it["en"])
            if not ok:
                reason = "translated or different words (" + why + ")"
        if reason is None and rv and rv["decision"] == "variant":
            v = unicodedata.normalize("NFC", rv["final_tamil"].strip())
            if v and v != it["ta"]:
                it["variants"].append(v)
        if reason:
            drops[reason] = drops.get(reason, 0) + 1
            continue
        it["reviewed"] = bool(rv)
        kept.append(it)

    # reviewed items first, then a fixed md5 order (spread over all ids), up to the quota per type
    kept.sort(key=lambda d: (not d["reviewed"], md5key(d["qid"])))
    final, per, seen = [], {}, set()
    for it in kept:
        if per.get(it["type"], 0) >= QUOTA[it["type"]] or (it["ta"], it["en"]) in seen:
            continue
        seen.add((it["ta"], it["en"]))
        per[it["type"]] = per.get(it["type"], 0) + 1
        final.append(it)
    final.sort(key=lambda d: (TYPE_ORDER[d["type"]], -d["sl"], d["qid"]))

    # the 100-pair reader check is drawn from this list; pairs the reader marked "diff" are then left out
    rnd = random.Random(2)
    sample = rnd.sample([it for it in final if not it["reviewed"]], 100)
    read_diff = set()
    if read_path and os.path.exists(read_path):
        with open(read_path, encoding="utf-8-sig") as f:
            read_diff = {r["id"] for r in csv.DictReader(f) if r["verdict"].strip().lower() == "diff"}
    if read_diff:
        drops["reader marked different (100-pair check)"] = len(read_diff)
        final = [it for it in final if it["qid"] not in read_diff]
        for it in [s for s in sample if s["qid"] in read_diff]:
            per[it["type"]] -= 1

    csv_path = os.path.join(out, "ke2_names_ta_v1.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["name", "lang", "script", "type", "source", "licence", "id", "sitelinks"])
        for it in final:
            w.writerow([it["ta"], "ta", "Taml", it["type"], it["src"], "CC0-1.0", it["qid"], it["sl"]])
            for v in it["variants"]:
                w.writerow([v, "ta", "Taml", it["type"], "wikidata+reader", "CC0-1.0", it["qid"], it["sl"]])
            w.writerow([it["en"], "en", "Latn", it["type"], it["src"], "CC0-1.0", it["qid"], it["sl"]])

    with open(os.path.join(out, "ke2_names_ta_read100.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "type", "tamil", "latin", "verdict (same/diff)", "note"])
        for it in sample:
            w.writerow([it["qid"], it["type"], it["ta"], it["en"], "", ""])

    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()  # noqa: E731
    nrows = sum(1 for _ in open(csv_path, encoding="utf-8")) - 1
    summary = dict(
        rows=nrows, names=len(final), per_type=per, variants=sum(len(i["variants"]) for i in final),
        reader_replaced=sum(1 for i in final if i["src"] == "wikidata+reader"),
        pool_rows=pools_seen, distinct_items=len(items), dropped=drops, quota=QUOTA,
        csv_sha256=sha(csv_path), raw_sha256=sha(raw_path),
        endpoint_note="raw answers from QLever's Wikidata copy unless --endpoint wdqs was used",
        queries={p: f"SELECT ?x ?ta ?en ?sl WHERE {{ {w} {LBL} }}" for p, t, w in POOLS},
    )
    with open(os.path.join(out, "ke2_names_ta_v1.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: summary[k] for k in ("rows", "names", "per_type", "variants", "reader_replaced",
                                               "distinct_items", "dropped")}, ensure_ascii=False))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", help="rebuild from a saved ke2_names_ta_raw.tsv instead of querying Wikidata")
    ap.add_argument("--review", default=os.path.join(here, "ke2_names_ta_review.csv"))
    ap.add_argument("--read", default=os.path.join(here, "ke2_names_ta_read100_verdicts.csv"),
                    help="the reader's same/diff verdicts on the 100-pair sample")
    ap.add_argument("--out", default=here)
    ap.add_argument("--endpoint", choices=sorted(ENDPOINTS), default="qlever")
    a = ap.parse_args()
    raw = a.raw
    if not raw:
        raw = os.path.join(a.out, "ke2_names_ta_raw.tsv")
        fetch(raw, a.endpoint)
    build(raw, a.review, a.out, a.read)


if __name__ == "__main__":
    main()
