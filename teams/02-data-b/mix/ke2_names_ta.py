"""KE2 request R4 (Team 4, Lab 5), Tamil: names with Tamil and Latin spellings, from Wikidata (CC0).

Standard library only (Python 3.10+). Run from the folder that holds this script:

  python ke2_names_ta.py                       # query Wikidata (QLever copy), save the raw answers, build the list
  python ke2_names_ta.py --endpoint wdqs       # use query.wikidata.org instead (about 30 min at 1 query a minute)
  python ke2_names_ta.py --raw ke2_names_ta_raw.tsv   # rebuild exactly from the saved raw answers
                                                      # (and ke2_names_ta_meta.tsv; fetched once if it is missing)

Inputs next to the script:
  ke2_names_ta_review.csv   the reader's decisions (keep / replace / variant) for 120 flagged pairs
  ke2_names_ta_read100_verdicts.csv  the reader's same/diff verdicts on the 100 random pairs (diff pairs are left out)

Outputs (in --out, default this folder):
  ke2_names_ta_raw.tsv      every Wikidata answer used (pool, qid, Tamil label, English label, sitelinks)
  ke2_names_ta_meta.tsv     for the sampled names only: English description, P31 classes, and membership of the
                            place and built-structure classes (qid, kind, value), used by the screens below
  ke2_names_ta_v1.csv       the list: two rows per name (Taml + Latn), linked by id
  ke2_names_ta_v1.json      counts, filters, sha256 of the csv and of the raw file, the queries
  ke2_names_ta_read100.csv  100 random pairs of the final list for a reader check (seed 2)
  ke2_names_ta_dropped.csv  every name taken out after sampling: id, type, reason (no name, no description)

Screens after sampling (review of #1086 by TSAI and Team 4; the gaps are not refilled, so the 100-pair check
stays a sample of the list):
  person   dropped if the English Wikidata description has a crime or victim word (CRIME_WORDS, Team 1's list from
           #972/#1013 plus a few more), if it is in CRIME_QIDS (named by the reviewers), if it is in READER_DROP
           (militants and banned-group leaders, the reader's call), or if the item has
           0 sitelinks (no Wikipedia article in any language: little public record, so left out as personal data).
  place    kept only if Wikidata files it (P31/P279*) under a human settlement, an administrative territorial
           entity, a country or a geographical feature (or has P31 region / human-geographic territorial entity),
           and not under built structure (Q811979: temples, mosques, churches, hotels, statues, dams, roads,
           towers ...), the other NOT_PLACE classes, P31 park / archaeological site / railway station / zoo /
           open-air museum, or NOT_PLACE_QIDS. An item with no P31 at all
           is dropped: Wikidata does not say what it is (most are villages, some are schools or temples).
  sweep    before the third push, every kept id was checked on Wikidata (P1399 convicted of, P157 killed by, P1196
           manner of death, P2632 detained at, P569 born, P106 occupation, P463 member of) and every pair's initials
           were checked by hand: NAME_DIFFER (an initial or a name word differs), PERSON_DROP (minors, a
           self-immolation), CONVICTED_OR_VIOLENT_DEATH (the third review's rule: a conviction or a non-natural
           manner of death on Wikidata), ORG_DROP (a former armed group, a campaign tour), and more ids in CRIME_QIDS and
           READER_DROP.
  #1224    SAME_WORDS_REVIEW (114 ids from the Data B review) and SAME_WORDS_SWEEP (33 more found the same way): a
           generic word translated instead of spelled (வங்கி / Bank), or a word on one side only. ZWNJ_LABELS puts back
           the ZWNJ the query answers drop.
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
    "Q982109": "English label vandalised (a personal name, not M. S. Swaminathan)",
    "Q913399": "English label wrong ('Kudanthaiyan' for Kumbakonam)", "Q2837501": "English label wrong (AIMIM)",
    "Q7445882": "English label is not a clean name",
}
TA_OK = re.compile(r"^[஀-௿ .\-'’\u200c\u200d]+$")  # ZWNJ/ZWJ allowed
# The query answers drop a ZWNJ that the item's own label keeps (#978, #1224). These are the Tamil labels from
# wbgetentities (2 Dec 2026) for the 3 sampled items whose label has one: ் U+200C ஷ.
ZWNJ_LABELS = {"Q12418521": "குர்பக்\u200cஷ் சிங் தில்லான்", "Q5071154": "ஜனாதிபத்திய சம்ரக்\u200cஷண சமிதி",
               "Q1754493": "சாக்\u200cஷி"}
LATN_OK = re.compile(r"^[A-Za-zÀ-ɏḀ-ỿ .,\-'’&–]+$")
ZW = re.compile("[\u200b\u2060\ufeff]")  # zero-width space, word joiner, BOM: dropped (ZWNJ/ZWJ are kept)

# --- screens after sampling (see the module doc) ---
CRIME_WORDS = ("terrorist", "gangster", "mobster", "mafia", "murderer", "killer", "assassin", "rapist", "convicted",
               "criminal", "victim", "drug lord", "drug trafficker", "drug kingpin", "thief", "sex offender",
               "murdered", "raped", "kidnapped", "smuggler", "poacher", "bandit", "dacoit", "sati", "bomber", "hijacker")
CRIME_RE = re.compile(r"\b(?:thie(?:f|ves)|" + "|".join(r"\s+".join(map(re.escape, w.split()))
                                                       for w in CRIME_WORDS if w != "thief") + r")s?\b", re.IGNORECASE)
CRIME_QIDS = {  # named in the #1086 reviews; their English description does not say it
    "Q3418354", "Q7237265", "Q6437352", "Q1285597", "Q7246473",  # first review (30 Nov)
    # second review (1 Dec): homicide victims (manner of death P1196 = homicide)
    "Q106286501", "Q3630093", "Q14826828", "Q8051449", "Q15999575", "Q5557586", "Q6437405",
    "Q2617534", "Q64003124"}  # second review: known for a crime (suicide bomber, plane hijacker)
# third review (TSAI, 1 Dec): "when a person's Wikidata signal is a conviction or a violent death", drop by id.
# The 2 ids named there, plus every other kept person the Wikidata sweep found with a non-natural manner of death.
CONVICTED_OR_VIOLENT_DEATH = {
    "Q16851604": "convicted (P1399)", "Q4750595": "named in the third review",
    "Q181878": "death in battle (P1196)", "Q6762492": "death in battle (P1196)", "Q1703704": "suicide (P1196)",
    "Q270691": "accidental death (P1196)", "Q3501376": "accidental death (P1196)"}
READER_DROP = {  # the reader's call asked for in the second review: militants and banned-party leaders, as #978 did
    "Q62075277": "leader of a banned Maoist party", "Q6442403": "former militant", "Q7227933": "rebel",
    "Q2264079": "LTTE member",
    # sweep before the third push (1 Dec): Wikidata occupation militant / member of LTTE / militant leader
    "Q19547883": "Naxalite militant", "Q358874": "militant leader", "Q31441223": "LTTE member"}
# sweep before the third push (1 Dec), from Wikidata P569/P1196/P2632 and the descriptions
CRIME_QIDS |= {"Q3358510",  # assassinated (homicide victim; Wikidata has no P1196)
               "Q7631913"}  # detained in Tihar Jail in a fraud case
PERSON_DROP = {"Q113674214": "minor (born 2012)", "Q71123008": "minor (born 2011)",
               "Q19806082": "known for a self-immolation (reader's call)"}
ORG_DROP = {"Q3537310": "former armed group (reader's call)", "Q121626817": "not an organisation (a campaign tour)"}
SAME_WORDS_REVIEW = {  # #1224 / Data B review of #1086 at e51a340e: 114 pairs that break the same-words rule
    # a name word or a generic word on one side only (27)
    "Q3518417", "Q1810136", "Q7317733", "Q1707403", "Q17082443", "Q7261360", "Q105927247", "Q131914394", "Q2668720",
    "Q7928160", "Q3520124", "Q117197653", "Q7262240", "Q19965935", "Q7908897", "Q67549284", "Q216239", "Q17076035",
    "Q4813262", "Q6406504", "Q7909264", "Q7920122", "Q110654720", "Q15180878", "Q18109822", "Q116884988", "Q65006117",
    # a generic word translated, not spelled (87): Bank 29, River 22, Gram Panchayat 22, School 7, Falls 4, College 3
    "Q1653258", "Q631047", "Q2003549", "Q2003789", "Q2018840", "Q2040404", "Q2003611", "Q2044983", "Q19882235",
    "Q2040394", "Q2004088", "Q2040323", "Q3633485", "Q2003387", "Q2044973", "Q6373724", "Q13120398", "Q15176716",
    "Q2040264", "Q2040440", "Q6479935", "Q5266685", "Q6959715", "Q3532083", "Q5174601", "Q5987198", "Q7244365",
    "Q107427844", "Q28451421", "Q5644468", "Q12985904", "Q16919896", "Q18110117", "Q18394050", "Q18636391", "Q4831871",
    "Q22032324", "Q61066182", "Q141852551", "Q1518007", "Q2900667", "Q3695675", "Q2723656", "Q37540", "Q37551",
    "Q37549", "Q5521080", "Q4680596", "Q6505129", "Q6433004", "Q4791600", "Q4992101", "Q23584892", "Q6749770",
    "Q7918130", "Q11144030", "Q6444326", "Q7909285", "Q4699400", "Q4853336", "Q6428658", "Q6958287", "Q7424701",
    "Q128235478", "Q23732333", "Q23732757", "Q23732787", "Q23733419", "Q23734708", "Q23735947", "Q23736367",
    "Q23738914", "Q23739306", "Q23740957", "Q23741377", "Q23741922", "Q23742097", "Q23742099", "Q23742282",
    "Q23742802", "Q23743080", "Q23743158", "Q23744164", "Q23744454", "Q23744500", "Q23744523", "Q6426667"}
SAME_WORDS_SWEEP = {  # the reader's own sweep for #1224: more pairs of the same two kinds
    # a word translated or a different name: பாடசாலை / School 6, கலாசாலை / College, பெண்கள் / Girls,
    # அகில / All 4, தென் / South, யாழ்ப்பாணம் / Jaffna (an English name, not a spelling)
    "Q106510139", "Q106510148", "Q106510150", "Q106510164", "Q106510184", "Q108256224", "Q106510144", "Q7289176",
    "Q912899", "Q3269564", "Q4728658", "Q4728982", "Q683172", "Q215277",
    # a word on one side only: River after a name that already ends in ஆறு (5), and a title or name part (8)
    "Q5614714", "Q6750343", "Q6961399", "Q7130526", "Q7785343",
    "Q18356322", "Q3522878", "Q4648134", "Q5814172", "Q6324035", "Q7288981", "Q7462498", "Q7585785",
    # a title or "The" on one side only (Dr. 2, Pt., The 2, தி)
    "Q984634", "Q3351697", "Q7256610", "Q2685557", "Q7749355", "Q1181753"}
NAME_DIFFER = {  # sweep: the Tamil and Latin names differ by an initial or a name word (initials checked one by one)
    "Q522048", "Q5437755", "Q330889", "Q5102517", "Q3595542", "Q6121940", "Q4648290", "Q59180064", "Q6345575",
    "Q1187120", "Q12975788", "Q27598296", "Q4833910", "Q102167037", "Q125555531", "Q125555533", "Q4834196",
    "Q7238856", "Q7668813", "Q12975542", "Q16000163", "Q16012155", "Q5321914", "Q111193063", "Q15618658",
    "Q16015734", "Q7668491", "Q12979857", "Q15691162", "Q731454", "Q15243267", "Q61065139", "Q1166149"}
PLACE_CLASSES = {"Q486972": "human settlement", "Q56061": "administrative territorial entity", "Q6256": "country",
                 "Q618123": "geographical feature"}
NOT_PLACE = {"Q811979": "built structure", "Q1492823": "ecclesiastical district", "Q132241": "festival",
             "Q38829": "breed", "Q5": "human"}
META_CLASSES = {**PLACE_CLASSES, **NOT_PLACE}
# direct P31 values (no subclass walk, from the saved meta file) that also count as a place, or not
PLACE_P31 = {"Q82794": "region", "Q15642541": "human-geographic territorial entity"}
NOT_PLACE_P31 = {"Q22698": "park", "Q839954": "archaeological site", "Q55488": "railway station", "Q43501": "zoo",
                 "Q756102": "open-air museum"}
NOT_PLACE_QIDS = {"Q3532594": "railway station", "Q647587": "zoo", "Q5210095": "open-air museum"}  # second review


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


def sparql_post(q, endpoint):
    data = urllib.parse.urlencode({"query": PREFIX + "PREFIX schema: <http://schema.org/> " + q}).encode()
    req = urllib.request.Request(ENDPOINTS[endpoint], data=data, headers={
        "User-Agent": UA, "Accept": "text/tab-separated-values", "Content-Type": "application/x-www-form-urlencoded"})
    for attempt in range(4):
        try:
            with OPENER.open(req, timeout=180) as r:
                return [line.split("\t") for line in r.read().decode("utf-8").splitlines()[1:]]
        except Exception as e:  # noqa: BLE001
            print(f"  retry {attempt + 1}: {e}", file=sys.stderr)
            time.sleep(65 if "429" in str(e) else 10 * (attempt + 1))
    raise SystemExit("Wikidata query failed: " + q[:200])


def qid_of(cell):
    return cell.rsplit("/", 1)[-1].rstrip(">")


def fetch_meta(qids, meta_path, endpoint, batch=400):
    """English description, P31 classes (with English labels) and class membership for the given items."""
    rows, qids = [], sorted(qids, key=lambda q: int(q[1:]))
    for i in range(0, len(qids), batch):
        vals = "VALUES ?x { " + " ".join("wd:" + q for q in qids[i:i + batch]) + " }"
        for f in sparql_post(f'SELECT ?x ?d WHERE {{ {vals} ?x schema:description ?d. FILTER(lang(?d)="en") }}', endpoint):
            if len(f) == 2:
                rows.append((qid_of(f[0]), "desc", tsv_literal(f[1])))
        for f in sparql_post(f'SELECT ?x ?c ?l WHERE {{ {vals} ?x wdt:P31 ?c. OPTIONAL {{ ?c rdfs:label ?l. '
                             f'FILTER(lang(?l)="en") }} }}', endpoint):
            if len(f) == 3:
                rows.append((qid_of(f[0]), "p31", qid_of(f[1]) + " " + (tsv_literal(f[2]) if f[2] else "")))
        for c in META_CLASSES:
            for f in sparql_post(f"SELECT DISTINCT ?x WHERE {{ {vals} ?x wdt:P31/wdt:P279* wd:{c}. }}", endpoint):
                rows.append((qid_of(f[0]), "in", c))
        print(f"meta {min(i + batch, len(qids))}/{len(qids)}", file=sys.stderr)
    rows.sort()
    with open(meta_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("qid\tkind\tvalue\n")
        for q, k, v in rows:
            f.write(f"{q}\t{k}\t{' '.join(v.split())}\n")


def load_meta(meta_path):
    meta = {}
    with open(meta_path, encoding="utf-8") as f:
        next(f)
        for line in f:
            q, k, v = line.rstrip("\n").split("\t")
            m = meta.setdefault(q, {"desc": "", "p31": [], "in": set()})
            if k == "desc":
                m["desc"] = v
            elif k == "p31":
                m["p31"].append(v)
            else:
                m["in"].add(v)
    return meta


def screen(it, m):
    """The reason to take a sampled name out, or None (see the module doc)."""
    if it["qid"] in SAME_WORDS_REVIEW or it["qid"] in SAME_WORDS_SWEEP:
        return "name pair: a word translated, or on one side only"
    if it["qid"] in NAME_DIFFER:
        return "name pair: an initial or a name word differs"
    if it["type"] == "org" and it["qid"] in ORG_DROP:
        return "org: " + ORG_DROP[it["qid"]]
    if it["type"] == "person":
        if it["qid"] in CONVICTED_OR_VIOLENT_DEATH:
            return "person: conviction or violent death"
        if it["qid"] in PERSON_DROP:
            return "person: " + PERSON_DROP[it["qid"]]
        if it["qid"] in CRIME_QIDS or CRIME_RE.search(m.get("desc", "")):
            return "person: crime or victim"
        if it["qid"] in READER_DROP:
            return "person: militant or banned group (reader's call)"
        if it["sl"] == 0:
            return "person: 0 sitelinks"
    if it["type"] == "place":
        if it["qid"] in NOT_PLACE_QIDS:
            return "not a place: " + NOT_PLACE_QIDS[it["qid"]]
        cls = m.get("in", set())
        p31 = {v.split(" ", 1)[0] for v in m.get("p31", [])}
        bad = sorted(c for c in cls if c in NOT_PLACE)
        if bad:
            return "not a place: " + NOT_PLACE[bad[0]]
        bad = sorted(c for c in p31 if c in NOT_PLACE_P31)
        if bad:
            return "not a place: " + NOT_PLACE_P31[bad[0]]
        if not p31:
            return "not a place: no class on Wikidata (P31 missing)"
        if not (cls & set(PLACE_CLASSES) or p31 & set(PLACE_P31)):
            return "not a place: not a settlement, territory or geographical feature"
    return None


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


def build(raw_path, review_path, out, read_path=None, meta_path=None, endpoint="qlever"):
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
        ta, en = clean(ZWNJ_LABELS.get(it["qid"], it["ta"]), it["en"])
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
    # screens after sampling; nothing is refilled
    meta_path = meta_path or os.path.join(out, "ke2_names_ta_meta.tsv")
    if not os.path.exists(meta_path):
        fetch_meta([it["qid"] for it in final], meta_path, endpoint)
    meta = load_meta(meta_path)
    out_log, kept_final = [], []
    for it in final:
        why = "reader marked different (100-pair check)" if it["qid"] in read_diff else screen(it, meta.get(it["qid"], {}))
        if why:
            out_log.append((it["qid"], it["type"], why))
            drops[why] = drops.get(why, 0) + 1
            per[it["type"]] -= 1
        else:
            kept_final.append(it)
    final = kept_final
    with open(os.path.join(out, "ke2_names_ta_dropped.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "type", "reason"])
        w.writerows(sorted(out_log, key=lambda r: (r[2], int(r[0][1:]))))
    place_class = {}  # for the summary: which place classes the kept places fall under
    for it in final:
        if it["type"] == "place":
            for c in sorted(meta.get(it["qid"], {}).get("in", set()) & set(PLACE_CLASSES)):
                place_class[PLACE_CLASSES[c]] = place_class.get(PLACE_CLASSES[c], 0) + 1
                break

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
        kept_place_first_class=place_class, crime_words=CRIME_WORDS, crime_qids=sorted(CRIME_QIDS), reader_drop=sorted(READER_DROP), person_drop=sorted(PERSON_DROP), convicted_or_violent_death=sorted(CONVICTED_OR_VIOLENT_DEATH), org_drop=sorted(ORG_DROP), name_differ=sorted(NAME_DIFFER), same_words_review=sorted(SAME_WORDS_REVIEW), same_words_sweep=sorted(SAME_WORDS_SWEEP), zwnj_labels=sorted(ZWNJ_LABELS),
        place_classes=PLACE_CLASSES, not_place_classes=NOT_PLACE,
        csv_sha256=sha(csv_path), raw_sha256=sha(raw_path), meta_sha256=sha(meta_path),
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
    ap.add_argument("--meta", help="saved ke2_names_ta_meta.tsv (default: in --out; fetched if missing)")
    ap.add_argument("--out", default=here)
    ap.add_argument("--endpoint", choices=sorted(ENDPOINTS), default="qlever")
    a = ap.parse_args()
    t0 = time.time()
    raw = a.raw
    if not raw:
        raw = os.path.join(a.out, "ke2_names_ta_raw.tsv")
        fetch(raw, a.endpoint)
    build(raw, a.review, a.out, a.read, a.meta, a.endpoint)
    print(f"done in {time.time() - t0:.1f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
