"""Finalize ke2_names_te_v1.csv after the reader review.

Usage: python3 -I ke2_names_te_finalize.py <raw.csv> <review.csv> <p31.tsv> <out.csv>

Writes <out.csv> and, next to it, <out>_dropped.tsv (raw line, Wikidata id, kind, reason; no names).

Drops, in order:
  1. rows a reader marked "diff" (suspicious queue and random sample);
  2. the rest of the length-suspicious rows (ratio outside 0.6..2.6);
  3. "translated word" rows: the Latin has an English word (Temple, district, ...)
     and the Telugu has no spelling of that word (so it was translated, not spelled);
  4. "Mandal" in the Latin with no మండల in the Telugu;
  5. word alignment (ke2_te_align.py, a port of #1013's check): every Latin word must line up, in order,
     with a Telugu word;
  6. place rows by Wikidata class (ke2_te_wd_place_p31.tsv): structures and non-places dropped,
     organisations (universities, schools, hospitals, agencies, companies) retagged kind=org.
Before the rules it collapses inner runs of spaces, applies the Latin fixes and the
drop list from the #978 reviews, and retags organisations as kind=org.
Prints the count each rule drops and the sha256 of the output.
"""
import csv
import hashlib
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ke2_te_align import aligned  # noqa: E402

names, review, p31_path, out = sys.argv[1:5]
rows = list(csv.DictReader(open(names, encoding="utf-8")))
rev = {r["source_id"]: r["verdict"] for r in csv.DictReader(open(review, encoding="utf-8"))}
# reader corrections confirmed in chat (28 Nov): Narsingi Mandal is a match, Chunchupalli Mandal is not
rev["Q65317105"] = "same"
rev["Q57148059"] = "diff"

# --- #978 review (29 Nov): Rajiv's spot check, Shankar's pre-check, TSAI's asks ---
LATIN_FIX = {  # Latin dropped part of the name
    "Q3163288": "D. Jayakanthan",
    "Q4777994": "Anvita Dutt Guptan",
}
DROP = {  # reader verdict "different", or not a name
    "Q73527258": "translated word (branch); a bank branch",
    "Q113571292": "translated word (agriculture)",
    "Q6713173": "initials differ (MA. against M.)",
    "Q15701243": "Latin drops the final syllable (Choller for Cholleru)",
    "Q6727801": "wrong vowel (Madipally for Medipalli)",
    "Q135188582": "a Wikipedia list, not a name",
    "Q112056474": "a Wikipedia list, not a name",
    "Q111972814": "an app, not a place",
    "Q111904081": "an app, not a place",
    "Q113293192": "a government scheme, not a place",
    "Q117180892": "a government scheme, not a place",
    "Q61900058": "translated words (South Coast for దక్షిణ తీర)",
}
# people known mainly for a crime (#978 review, Rajiv's list; 9 of 11 are also in #1013's list). Ids only.
CRIME = {"Q3630352", "Q3530243", "Q3633026", "Q4815838", "Q4876319", "Q553191", "Q5268920",
         "Q6379187", "Q3501481", "Q2546004", "Q555252",
         # TSAI's Wikidata check on #978 (1 Dec): of 26 person ids with a homicide or conviction signal,
         # these 5 are known mainly for a crime or as a crime victim; the other 21 are known for their work.
         "Q3595177", "Q465026", "Q115994", "Q4764666", "Q795229"}
ORG = {  # organisations that Wikidata places under the states: kind=org
    "Q117223169", "Q115633933", "Q112172998", "Q112195263", "Q116027337", "Q31498482",
    "Q113328454", "Q112667141", "Q112670459", "Q3595157", "Q61900058", "Q113083076",
    "Q66642439",
}
SPACES = re.compile(r"\s{2,}")

# English word -> Telugu spellings of the same English word (loanwords). If the Latin has the
# English word but the Telugu has none of these, the Telugu used its own word: a translation.
LOAN = {
    "assembly": ["అసెంబ్లీ"], "constituency": ["కాన్స్టిట్యుయెన్సీ"], "temple": ["టెంపుల్"],
    "museum": ["మ్యూజియం"], "institute": ["ఇన్స్టిట్యూట్", "ఇన్‌స్టిట్యూట్"], "district": ["డిస్ట్రిక్ట్"],
    "accident": ["యాక్సిడెంట్"], "municipal": ["మున్సిపల్", "మునిసిపల్"], "government": ["గవర్నమెంట్"],
    "legislature": [], "building": ["బిల్డింగ్"], "hospital": ["హాస్పిటల్", "హాస్పిటల్"],
    "university": ["యూనివర్సిటీ", "యూనివర్శిటీ"], "college": ["కాలేజ్", "కాలేజీ"], "river": ["రివర్"],
    "lake": ["లేక్"], "fort": ["ఫోర్ట్"], "palace": ["ప్యాలెస్"], "airport": ["ఎయిర్పోర్ట్", "ఎయిర్‌పోర్ట్"],
    "bridge": ["బ్రిడ్జి", "బ్రిడ్జ్"], "railway": ["రైల్వే"], "church": ["చర్చి"], "mosque": ["మసీదు"],
    # added after the #978 review
    "branch": ["బ్రాంచ్", "బ్రాంచి"], "market": ["మార్కెట్", "మార్కెటు"],
    "agriculture": ["అగ్రికల్చర్"], "agricultural": ["అగ్రికల్చరల్"], "agro": ["ఆగ్రో"],
    "urban": ["అర్బన్"], "rural": ["రూరల్"], "old": ["ఓల్డ్"], "city": ["సిటీ"],
    "reservoir": ["రిజర్వాయర్", "రిజర్వాయరు"], "dam": ["డ్యామ్", "డ్యాం", "డ్యాము"],
    "project": ["ప్రాజెక్ట్", "ప్రాజెక్టు"], "department": ["డిపార్ట్మెంట్", "డిపార్టుమెంటు"],
    "corporation": ["కార్పొరేషన్", "కార్పోరేషన్"], "commission": ["కమిషన్", "కమీషన్"],
    "limited": ["లిమిటెడ్"], "state": ["స్టేట్"], "national": ["నేషనల్"],
    "park": ["పార్క్", "పార్కు"], "hills": ["హిల్స్"], "village": ["విలేజ్"],
    "municipality": ["మున్సిపాలిటీ", "మునిసిపాలిటీ"], "sanctuary": ["శాంక్చువరీ"], "wildlife": ["వైల్డ్"],
    "power": ["పవర్"], "thermal": ["థర్మల్"], "plant": ["ప్లాంట్"], "scheme": ["స్కీం", "స్కీమ్"],
    "irrigation": ["ఇరిగేషన్"], "lift": ["లిఫ్ట్"], "green": ["గ్రీన్"], "industrial": ["ఇండస్ట్రియల్"],
    "capital": ["క్యాపిటల్"], "region": ["రీజియన్"], "secretariat": ["సెక్రటేరియట్"],
    "masjid": ["మసీదు", "మస్జిద్"], "school": ["స్కూల్", "స్కూలు"], "tower": ["టవర్"],
    "barrage": ["బ్యారేజి", "బ్యారేజ్", "బ్యారేజీ"], "academy": ["అకాడమీ", "అకాడెమీ"],
    "technology": ["టెక్నాలజీ"], "central": ["సెంట్రల్"], "police": ["పోలీస్", "పోలీసు"],
    "office": ["ఆఫీసు", "ఆఫీస్", "పోస్టాఫీసు"], "post": ["పోస్ట్", "పోస్టు", "పోస్టాఫీసు"],
    "of": ["ఆఫ్"], "and": ["అండ్"],
    # compass words (#978 review)
    "north": ["నార్త్"], "south": ["సౌత్"], "east": ["ఈస్ట్"], "west": ["వెస్ట్"],
    "upper": ["అప్పర్"], "lower": ["లోయర్"],
}
WORD = re.compile(r"[A-Za-z]+")

# Wikidata class (P31 label) of place rows -> keep / org / drop. Place words follow #1013's ke2_validate.py,
# plus the Telugu-state units it does not know (mandal, revenue division).
PLACE_RE = re.compile(r"settlement|village|town|city|metropol|constituency|neighbo|suburb|subdivision|region|territor|"
                      r"\barea\b|mountain|hill|river|stream|watercourse|creek|lake|lagoon|marsh|plain|waterfall|valley|cave|"
                      r"cape|island|bay|beach|forest|park|refuge|protected|sanctuary|reserve|fort|temple|mosque|gurdwara|"
                      r"church|monastery|shrine|stupa|tomb|archaeological|heritage|historic site|holy place|zoo|garden|"
                      r"reservoir|pond|canal|basin|geological|outcrop|rock|state of india|state capital|sovereign state|"
                      r"municipal|panchayat|local government|legislature|hamlet|locality|quarter|residential|"
                      r"administrative|census town|mandal|revenue division|district|zone of|inner city|Hyderabad State",
                      re.I)
STRUCTURE = {"road", "street", "museum", "building", "residential building", "built structure", "barrage", "dam",
             "embankment dam", "mausoleum", "railway station", "metro station", "elevated station", "terminus",
             "station located on surface", "railway stop", "bus station", "gas station", "airport", "airbase",
             "proposed airport", "port", "amusement park", "theme park", "astronomical observatory", "venue", "official residence",
             "tower", "clock tower", "monument", "palace", "royal palace", "stepwell", "lighthouse", "overpass",
             "elevated way", "bridge", "road bridge", "statue", "colossal statue", "sculpture", "prison", "prison museum",
             "cemetery", "auditorium", "stadium", "cricket field", "convention center", "hotel", "movie theater",
             "shopping mall", "commercial building", "building of public administration", "administrative building",
             "university building", "dental clinic", "mine", "hydroelectric power station", "coal-fired power station",
             "business park", "industrial park", "obelisk", "caravanserai", "film studio", "horse racing venue",
             "destroyed building or structure", "architectural landmark", "controlled-access highway"}
ORG_RE = re.compile(r"organi[sz]ation|agency|company|business|university|college|school|academ|institut|"
                    r"research|hospital|library|labor union|seminary|Indian Railways (division|zone)|"
                    r"state government|club|publishing|incubator|government organization", re.I)


def place_class(labels):
    """'keep', 'org' or a drop reason, from the item's Wikidata class labels."""
    if not labels:
        return "drop: no Wikidata class"
    if any(lab in STRUCTURE for lab in labels):
        return "drop: structure (" + "|".join(labels) + ")"
    if any(PLACE_RE.search(lab) for lab in labels):
        return "keep"
    if any(ORG_RE.search(lab) for lab in labels):
        return "org"
    return "drop: not a place (" + "|".join(labels) + ")"



def length_suspicious(r):
    ratio = len(r["name_latin"].replace(" ", "")) / max(1, len(r["name_te"].replace(" ", "")))
    return not 0.6 <= ratio <= 2.6


def translated(r):
    words = {w.lower() for w in WORD.findall(r["name_latin"])}
    for w in words & LOAN.keys():
        if not any(t in r["name_te"] for t in LOAN[w]):
            return w
    if "mandal" in words and "మండల" not in r["name_te"]:
        return "mandal"
    return None


P31 = {r["qid"]: [x for x in r["p31_labels"].split("|") if x]
       for r in csv.DictReader(open(p31_path, encoding="utf-8"), delimiter="\t")}

kept, log = [], []
dropped = {"reader_diff": 0, "review_drop": 0, "crime": 0, "length_suspicious": 0, "translated_word": 0,
           "not_aligned": 0, "place_class": 0}
changed = {"spaces": 0, "latin_fix": 0, "org": 0, "org_by_class": 0}


def drop(n, r, key, reason):
    dropped[key] += 1
    log.append((n, r["source_id"], r["kind"], reason))


for n, r in enumerate(rows, start=2):  # n = line in the raw file
    q = r["source_id"]
    for col in ("name_te", "name_latin"):
        s = SPACES.sub(" ", r[col]).strip()
        if s != r[col]:
            changed["spaces"] += 1
            r[col] = s
    if q in LATIN_FIX:
        r["name_latin"] = LATIN_FIX[q]
        changed["latin_fix"] += 1
    if q in ORG:
        r["kind"] = "org"
        changed["org"] += 1
    if q in CRIME:
        drop(n, r, "crime", "crime_or_victim")
        continue
    if q in DROP:
        drop(n, r, "review_drop", DROP[q])
        continue
    v = rev.get(q)
    if v == "diff":
        drop(n, r, "reader_diff", "reader: different")
        continue
    if v != "same":
        if length_suspicious(r):
            drop(n, r, "length_suspicious", "length ratio out of 0.6-2.6")
            continue
        w = translated(r)
        if w:
            drop(n, r, "translated_word", f"translated word: {w}")
            continue
    if not aligned(r["name_te"], r["name_latin"]):  # words must line up in order (reader decision, 1 Dec: no moved surnames)
        drop(n, r, "not_aligned", "words do not line up")
        continue
    r["wd_class"] = ""
    if r["kind"] != "person":
        labels = P31.get(q, [])
        verdict = place_class(labels)
        if verdict.startswith("drop"):
            drop(n, r, "place_class", verdict[6:])
            continue
        if verdict == "org" and r["kind"] == "place":
            r["kind"] = "org"
            changed["org_by_class"] += 1
        r["wd_class"] = "|".join(labels)
    kept.append(r)

with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) + ["wd_class"])
    w.writeheader()
    w.writerows(kept)
log_path = re.sub(r"\.csv$", "", out) + "_dropped.tsv"
with open(log_path, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["raw_line", "source_id", "kind", "reason"])
    w.writerows(log)
by_kind = {}
for r in kept:
    by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + 1
print("input", len(rows), "kept", len(kept), by_kind, "dropped", dropped, "changed", changed)
print("sha256", hashlib.sha256(open(out, "rb").read()).hexdigest(), out)
