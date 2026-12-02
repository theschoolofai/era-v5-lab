"""PRD-3 item 1: B2's per-pack metadata reconciled against B1's source lists. Reads committed files only; writes one CSV.

  python3 -I teams/01-data-a/onboarding/results/prd3-metadata-v1/build_reconciliation.py

B2: onboarding/results/cleaning-decisions-v2/pack_cleaning_decisions.csv (167 packs) and
    onboarding/results/new-source-prep-v1/metadata.json (the seven eligible additions, eight packs).
B1: supply/new_sources_preliminary.csv and supply/b2_candidates.csv (#959, pinned 7c142847), and the older intake copy
    onboarding/inventory/new_sources_43854e40.csv.

One row per (pack, field) that needs a decision:
  metadata gap    a pack whose B2 metadata is incomplete (the four), plus translated QA, whose language is now unresolved
  revision        B2 pins a revision that B1 leaves blank
  attribution     B1 records attribution as unknown
  licence         the card states no licence for the pack (B1 and B2 agree on that)
  licence_source  a pack whose licence source is recorded differently across B2 and B1's files
  addition        each of the seven additions: whether B1 lists and ranks it, and B1's licence source and terms
Nothing is decided here: every value is copied from its file, and an empty value stays empty.
"""
import csv
import json
from pathlib import Path

DATA_A = Path(__file__).resolve().parents[3]
B2 = DATA_A / "onboarding"
OUT = Path(__file__).with_name("reconciliation.csv")
COLUMNS = ("pack_id", "hub_id", "item", "field", "b2_value", "b2_file", "b1_value", "b1_file", "status", "decides", "note")
TRANSLATED_QA = "b2-nemotron-cc-v2-synthetic-translated-diverse-qa"
GITHUB_ISSUES = "bigcode/the-stack-github-issues"


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def b1_rows(rows, hub_id, subset=None):
    return [r for r in rows if r["hub_id"].lower() == hub_id.lower() and (subset is None or subset in r["subset"].split(";"))]


def tokens(subset):
    """A B1 subset cell as lower-case names: 'train/cpp;train/python' -> ['train/cpp', 'train/python']."""
    return [t.strip().lower().replace("_", "-") for t in subset.split(";") if t.strip()]


def for_pack(rows, pack_id):
    """The B1 rows of one source that belong to this pack: rows naming a subset whose full name is in the pack ID, else
    rows naming one whose last part is (train/cpp -> cpp, Nemotron-SFT-Code -> code), else all the source's rows."""
    full = [r for r in rows if any(t in pack_id for t in tokens(r["subset"]))]
    if full:
        return full
    last = [r for r in rows if any(t.replace("/", "-").rsplit("-", 1)[-1] in pack_id.split("-") for t in tokens(r["subset"]))]
    return last or rows


def main():
    decisions = read_csv(B2 / "results/cleaning-decisions-v2/pack_cleaning_decisions.csv")
    additions = json.loads((B2 / "results/new-source-prep-v1/metadata.json").read_text(encoding="utf-8"))
    ns = read_csv(DATA_A / "supply/new_sources_preliminary.csv")
    ranked = read_csv(DATA_A / "supply/b2_candidates.csv")
    old_intake = read_csv(B2 / "inventory/new_sources_43854e40.csv")
    dec_file, add_file = "onboarding/results/cleaning-decisions-v2/pack_cleaning_decisions.csv", \
        "onboarding/results/new-source-prep-v1/metadata.json"
    ns_file, ranked_file = "supply/new_sources_preliminary.csv", "supply/b2_candidates.csv"
    out = []

    for r in decisions:
        if r["metadata_complete"] != "True" or r["pack_id"] == TRANSLATED_QA:
            b1 = for_pack(b1_rows(ns, r["hub_id"]), r["pack_id"])
            unresolved = r["pack_id"] == TRANSLATED_QA
            out.append(dict(pack_id=r["pack_id"], hub_id=r["hub_id"], item="metadata gap", field="language",
                            b2_value=r["language"], b2_file=dec_file,
                            b1_value="not recorded: B1 has no language column" if b1 else "not listed",
                            b1_file=ns_file, status="gap",
                            decides="patilvijay23 (split by language or route per record); TEJASKUMAR-REDDY-J (policy)",
                            note=("historical 'en'; current proposals mark the language unresolved" if unresolved
                                  else r["historical_blockers"])))
            for b in b1:
                if r["revision"] and not b["revision"]:
                    out.append(dict(pack_id=r["pack_id"], hub_id=r["hub_id"], item="revision", field="revision",
                                    b2_value=r["revision"], b2_file=dec_file, b1_value="", b1_file=ns_file,
                                    status="missing in B1", decides="TEJASKUMAR-REDDY-J (B1)",
                                    note="missing intake revision, not a conflicting pin"))
                if b["attribution"].strip().lower() == "unknown":
                    out.append(dict(pack_id=r["pack_id"], hub_id=r["hub_id"], item="attribution", field="attribution",
                                    b2_value="", b2_file=dec_file, b1_value=b["attribution"], b1_file=ns_file,
                                    status="unknown", decides="G10 and TEJASKUMAR-REDDY-J (B1)",
                                    note=f"B1 access: {b['access']}; B1 subset: {b['subset']}"))

    for r in decisions:
        if "not stated" in r["license"].lower():
            subsets = [b["subset"] for b in b1_rows(ns, r["hub_id"])]
            b1 = [b for b in b1_rows(ns, r["hub_id"]) if any(s and s.replace("_", "-") in r["pack_id"]
                                                             for s in b["subset"].split(";"))]
            out.append(dict(pack_id=r["pack_id"], hub_id=r["hub_id"], item="licence", field="license",
                            b2_value=r["license"], b2_file=dec_file,
                            b1_value=b1[0]["licence"] if b1 else "B1 subsets: " + "; ".join(subsets),
                            b1_file=ns_file, status="not stated on the card",
                            decides="patilvijay23 with G10; TSAI if no statement exists",
                            note="B1 and B2 agree the card states no licence; per-file or per-item licences apply"))

    gi = [r for r in decisions if r["hub_id"] == GITHUB_ISSUES]
    for r in gi:
        old = b1_rows(old_intake, GITHUB_ISSUES)
        new = b1_rows(ns, GITHUB_ISSUES)
        out.append(dict(pack_id=r["pack_id"], hub_id=r["hub_id"], item="licence_source", field="license_source",
                        b2_value=r["license_source"], b2_file=dec_file,
                        b1_value=" | ".join(f"{b['licence_source']} ({f})" for rows, f in
                                            ((new, ns_file), (old, "onboarding/inventory/new_sources_43854e40.csv"))
                                            for b in rows),
                        b1_file=ns_file, status="recorded three ways",
                        decides="patilvijay23 with TEJASKUMAR-REDDY-J (B1)",
                        note="the pinned card is the primary source; 'terms accepted' records data access, not licence approval"))

    for source in additions["sources"]:
        for pack in source["packs"]:
            b1 = for_pack(b1_rows(ns, source["hub_id"]), pack["pack_id"])
            ranks = sorted({r["rank"] for r in for_pack(b1_rows(ranked, source["hub_id"]), pack["pack_id"])
                            if r["subset"] in {b["subset"] for b in b1}})
            listed = "; ".join(f"{b['subset']}: licence_source '{b['licence_source']}', lab_rule_1 '{b['lab_rule_1']}', "
                               f"pretraining_use '{b['pretraining_use']}', in_b2_pin '{b['in_b2_pin']}'" for b in b1)
            conflict = "research purposes only" in json.dumps(source.get("terms", "")).lower() and any(
                "allowed" in b["lab_rule_1"] for b in b1)
            out.append(dict(pack_id=pack["pack_id"], hub_id=source["hub_id"], item="addition", field="b1 listing and terms",
                            b2_value=f"license '{pack['metadata']['license']}', license_source '{pack['metadata']['license_source']}'",
                            b2_file=add_file, b1_value=listed or "not listed", b1_file=f"{ns_file}; {ranked_file}",
                            status=("terms conflict" if conflict else "listed") + ("; ranked " + ", ".join(ranks) if ranks else "; not ranked"),
                            decides="TSAI and G10 for terms; TEJASKUMAR-REDDY-J (B1) for the listing",
                            note=("B1 allows it but the card says research purposes only" if conflict else
                                  "B1's licence source cites the D8 note (#941)" if "D8 note" in listed else "")))

    with open(OUT, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
    counts = {}
    for row in out:
        counts[row["item"]] = counts.get(row["item"], 0) + 1
    print(json.dumps({"rows": len(out), "by_item": counts}))


if __name__ == "__main__":
    main()
