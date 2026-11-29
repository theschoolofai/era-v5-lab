"""Finalize ke2_names_te_v1.csv after the reader review.

Usage: python3 -I finalize_names.py <names.csv> <review.csv> <out.csv>

Drops, in order:
  1. rows a reader marked "diff" (suspicious queue and random sample);
  2. the rest of the length-suspicious rows (ratio outside 0.6..2.6);
  3. "translated word" rows: the Latin has an English word (Temple, district, ...)
     and the Telugu has no spelling of that word (so it was translated, not spelled);
  4. "Mandal" in the Latin with no మండల in the Telugu.
Before the rules it collapses inner runs of spaces, applies the Latin fixes and the
drop list from the #978 reviews, and retags organisations as kind=org.
Prints the count each rule drops and the sha256 of the output.
"""
import csv
import hashlib
import re
import sys

names, review, out = sys.argv[1:4]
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
}
WORD = re.compile(r"[A-Za-z]+")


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


kept, dropped = [], {"reader_diff": 0, "review_drop": 0, "length_suspicious": 0, "translated_word": 0}
changed = {"spaces": 0, "latin_fix": 0, "org": 0}
for r in rows:
    for col in ("name_te", "name_latin"):
        s = SPACES.sub(" ", r[col]).strip()
        if s != r[col]:
            changed["spaces"] += 1
            r[col] = s
    if r["source_id"] in LATIN_FIX:
        r["name_latin"] = LATIN_FIX[r["source_id"]]
        changed["latin_fix"] += 1
    if r["source_id"] in ORG:
        r["kind"] = "org"
        changed["org"] += 1
    if r["source_id"] in DROP:
        dropped["review_drop"] += 1
        continue
    v = rev.get(r["source_id"])
    if v == "diff":
        dropped["reader_diff"] += 1
    elif v == "same":
        kept.append(r)
    elif length_suspicious(r):
        dropped["length_suspicious"] += 1
    elif translated(r):
        dropped["translated_word"] += 1
    else:
        kept.append(r)

with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(kept)
by_kind = {}
for r in kept:
    by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + 1
print("input", len(rows), "kept", len(kept), by_kind, "dropped", dropped, "changed", changed)
print("sha256", hashlib.sha256(open(out, "rb").read()).hexdigest(), out)
