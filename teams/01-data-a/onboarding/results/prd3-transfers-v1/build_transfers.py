"""PRD-3 item 3, part A: per-pack rule transfers, as recorded and as the pinned cleaner scopes them. Writes one CSV.

  python3 -I -B teams/01-data-a/onboarding/results/prd3-transfers-v1/build_transfers.py

One row per B2 pack (the 167 of cleaning-decisions-v2) and per addition pack (new-source-prep-v1, eight). For each:
the route proposed for it, the rule IDs that route runs, its reference packs, the rules those reference packs run in the
pinned cleaner that the route leaves out, the privacy coverage as recorded, any rule exception, the transfer status and
the review-ledger votes. Nothing is decided: every status is PENDING.

Routes come from three places, in this order:
  integration_proposal.EXPERIMENT_PACKS   the 26 packs on the opt-in --login-markup-experiments routes
  source_profiles (nemotron-sft-math-v4-v1) the one source-specific candidate (DA-C8-002 excluded)
  pack_cleaning_decisions.csv             every other pack's proposed_profile (v2)
The six other additions have no route proposed.

The cleaner is spec_v1_1/clean.py, loaded in memory by cleaning_trial.load_cleaner after its sha256 pin check; it is
read, never written. For each v2 row the recorded rule IDs are recomputed with source_profiles.Profile against that
cleaner, and any difference is reported in recompute_check.
"""
import sys
sys.dont_write_bytecode = True  # importing the onboarding modules must not leave a __pycache__

import csv  # noqa: E402
import json  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
B2 = HERE.parents[1]
sys.path.insert(0, str(B2))
from cleaning_trial import FINE, MEGA, PIN, load_cleaner  # noqa: E402
from integration_proposal import CLEAN, EXPERIMENT_PACKS, MARKUP_SYNTAXES  # noqa: E402
from source_profiles import Profile  # noqa: E402

OUT = HERE / "rule_transfers.csv"
DECISIONS = B2 / "results/cleaning-decisions-v2/pack_cleaning_decisions.csv"
ADDITIONS = B2 / "results/new-source-prep-v1/metadata.json"
LEDGER = B2 / "results/review-import-v1/review_ledger.json"
NEMOTRON = "b2-nemotron-sft-math-v4"
# The experimental routes' rule IDs and coverage, as integration_proposal.prepare() records them.
EXPERIMENT_RULES = ["B2-NFC-001", "B2-BLANK-001", "B2-PROPOSAL-URL-CREDENTIAL-001", "f1_rule.py"]
EXPERIMENT_COVERAGE = {
    "markup_prose": "prose F1 outside recognised markup; supported code parsers; math and unknown code email-only; "
                    "HTML entities/attributes and gold pending",
    "email_login_safe": "email-only with bounded login preservation and URL-password masking; phone/address and "
                        "secret-rule coverage pending",
}
COLUMNS = ("pack_id", "hub_id", "lane", "language", "profile_v2", "route", "route_basis", "rule_ids", "reference_packs",
           "reference_rules_not_transferred", "privacy_coverage", "phone_address", "exception", "transfer_status",
           "recompute_check", "ledger_votes", "ledger_final_decision", "status", "decides", "blockers")
DECIDES = "rules: Kunal (approved rules); privacy route: Tejaskumar (policy); production scope: cleaner owner"


def phone_address(route, coverage):
    c = coverage.lower()
    if route == "none proposed":
        return "no route"
    if "no phone/address" in c or ("phone/address" in c and "pending" in c):
        return "not covered (recorded)"
    if route == "markup-prose-login-v1":
        return "prose F1 outside markup only (recorded); math and unknown code email-only"
    return "as the reference packs' F1 (not recorded; part B measures it)"


def not_transferred(rule_ids, references, by_pack):
    kept, missing = set(rule_ids), {}
    for ref in references:
        for rid in by_pack.get(ref, ()):
            if rid not in kept:
                missing.setdefault(rid, []).append(ref)
    return "; ".join(f"{rid} ({', '.join(refs)})" for rid, refs in sorted(missing.items()))


def main():
    cleaner = load_cleaner(CLEAN, PIN)
    by_pack = {}
    for rid, packs in cleaner.SCOPE.items():
        for pack in packs:
            by_pack.setdefault(pack, []).append(rid)
    with open(DECISIONS, encoding="utf-8", newline="") as stream:
        decisions = list(csv.DictReader(stream))
    ledger = {p["pack_id"]: p for p in json.loads(LEDGER.read_text(encoding="utf-8"))["packs"]}
    additions = json.loads(ADDITIONS.read_text(encoding="utf-8"))["sources"]

    out = []
    for r in decisions:
        pack = r["pack_id"]
        recorded = json.loads(r["proposed_rule_ids"] or "[]")
        privacy = json.loads(r["privacy_reference"]) if r["privacy_reference"] else None
        if recorded:
            recomputed = Profile(r["proposed_profile"], cleaner, privacy=privacy).rule_ids
            check = "matches" if recomputed == recorded else "differs: " + " ".join(recomputed)
        else:
            check = "no rules recorded"
        votes = ledger.get(pack, {})
        row = dict(pack_id=pack, hub_id=r["hub_id"], lane=r["lane"], language=r["language"],
                   profile_v2=r["proposed_profile"], recompute_check=check,
                   ledger_votes="; ".join(f"{v['reviewer']}: {v['disposition']}" for v in votes.get("votes", [])),
                   ledger_final_decision=votes.get("final_decision", "not in ledger"),
                   blockers="; ".join(json.loads(r["admission_blockers"] or "[]")))
        if pack in EXPERIMENT_PACKS:
            syntax = EXPERIMENT_PACKS[pack]
            mode = "markup_prose" if syntax in MARKUP_SYNTAXES else "email_login_safe"
            refs = ["sci-finepdfs"] if mode == "markup_prose" else ["cadj-commits"]
            row.update(route="markup-prose-login-v1" if mode == "markup_prose" else "email-login-safe-v1",
                       route_basis=f"integration_proposal.py EXPERIMENT_PACKS (syntax {syntax}; opt-in)",
                       rule_ids=EXPERIMENT_RULES, reference_packs=refs, privacy_coverage=EXPERIMENT_COVERAGE[mode],
                       exception="adds B2-PROPOSAL-URL-CREDENTIAL-001 (URL-password masking, proposed)",
                       transfer_status="changed experimental profile; review pending (votes were cast on profile_v2)")
        else:
            refs = json.loads(r["reference_packs"] or "[]")
            row.update(route=r["proposed_profile"] if recorded else "none proposed",
                       route_basis="pack_cleaning_decisions.csv (v2)", rule_ids=recorded,
                       reference_packs=refs, privacy_coverage=r["coverage_limit"], exception="",
                       transfer_status=r["transfer_status"])
        out.append(row)

    nemotron_rules = Profile("nemotron-sft-math-v4-v1", cleaner).rule_ids
    for source in additions:
        for p in source["packs"]:
            pack, meta = p["pack_id"], p["metadata"]
            row = dict(pack_id=pack, hub_id=source["hub_id"], lane=meta["lane"], language=meta["language"],
                       profile_v2="not in v2", recompute_check="not in v2", ledger_votes="",
                       ledger_final_decision="not in ledger", blockers="; ".join(source.get("blockers", [])))
            if pack == NEMOTRON:
                row.update(route="nemotron-sft-math-v4-v1", route_basis="source_profiles.py (source-specific)",
                           rule_ids=nemotron_rules, reference_packs=[MEGA, FINE],
                           privacy_coverage="shared math F1 (as math-megamath and math-finemath run it)",
                           exception="DA-C8-002 excluded: author disposition, not a reviewer vote",
                           transfer_status="source-specific candidate; review pending")
            else:
                row.update(route="none proposed", route_basis="new-source-prep-v1: no cleaning route proposed",
                           rule_ids=[], reference_packs=[], privacy_coverage="", exception="",
                           transfer_status="not proposed (access, terms or reader blocked)")
            out.append(row)

    for row in out:
        row["reference_rules_not_transferred"] = not_transferred(row["rule_ids"], row["reference_packs"], by_pack)
        row["phone_address"] = phone_address(row["route"], row["privacy_coverage"])
        row["rule_ids"] = " ".join(row["rule_ids"])
        row["reference_packs"] = " ".join(row["reference_packs"])
        row.update(status="PENDING", decides=DECIDES)

    with open(OUT, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
    print(json.dumps({
        "rows": len(out), "cleaner_sha256": PIN,
        "route": dict(sorted(Counter(o["route"] for o in out).items())),
        "phone_address": dict(sorted(Counter(o["phone_address"] for o in out).items())),
        "recompute_check": dict(sorted(Counter(o["recompute_check"].split(":")[0] for o in out).items())),
        "rows_missing_reference_rules": sum(1 for o in out if o["reference_rules_not_transferred"]),
        "rows_missing_secret_rules_DA-E3": sum(1 for o in out if "DA-E3-" in o["reference_rules_not_transferred"]),
    }))


if __name__ == "__main__":
    main()
