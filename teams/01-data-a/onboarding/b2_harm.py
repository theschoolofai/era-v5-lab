"""Harm-test a B2 pack's cleaning route on its gold set and write a readiness-gate gold_harm report.

  python3 -I -B teams/01-data-a/onboarding/b2_harm.py --pack PACK --sample DIR_OR_PARQUET --gold GOLD_CSV \
      --implementation-revision REV --execution-request-sha256 SHA --authors A[,B] --reviewers C,D --out REPORT.json \
      [--cleaner PATH --cleaner-sha256 SHA] [--reference-pack IN_MIX_PACK]

With --reference-pack, the sample and gold are an in-mix pack's (its 500-document pack and its existing gold), and
the B2 pack's route runs on them: the regression rerun that needs no new reading.

The route is the one PRD-3 item 3 records for the pack: an opt-in experiment (integration_proposal.EXPERIMENT_PACKS),
the Nemotron-SFT-Math-v4 profile, or the pack's proposed profile in cleaning-decisions-v2, built with source_profiles
and candidate_privacy on the cleaner, which is loaded in memory after its sha256 check (default: the pinned
spec_v1_1/clean.py). On the gold documents, read from the sample's Parquet files, each rule of the route runs alone and
then the whole route runs, through harm_test.py's run_rule and _result, imported unchanged, with its limit
max(1, floor(1% of n)). An experiment route is one function, so only the whole route is tested. A second pass of the
route over its own output is counted too; that criterion is proposed, so it is reported and does not decide the result.
Reviewers must be two or more, none an author, as the gate requires. The report holds counts, document IDs and hashes,
never text. Exit codes follow harm_test.py: 0 PASS, 1 FAIL, 2 NOT TESTABLE, an error, or bad input.
"""
import sys
sys.dont_write_bytecode = True  # importing harm_test and the onboarding modules must not leave a __pycache__

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import unicodedata  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "harmtest"))
import harm_test as ht  # noqa: E402
from candidate_privacy import ExperimentalProfile  # noqa: E402
from cleaning_trial import PIN, load_cleaner  # noqa: E402
from integration_proposal import CLEAN, EXPERIMENT_PACKS, MARKUP_SYNTAXES  # noqa: E402
from source_profiles import Profile  # noqa: E402

DECISIONS = ROOT / "results/cleaning-decisions-v2/pack_cleaning_decisions.csv"
NEMOTRON = "b2-nemotron-sft-math-v4"
LIMIT, TIMEOUT = Fraction(1), 5


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def nfc(doc):
    text = unicodedata.normalize("NFC", doc["text"])
    return ("fix" if text != doc["text"] else "keep"), text


def blank(doc):
    return ("drop", doc["text"]) if not doc["text"].strip() else ("keep", doc["text"])


def alone(profile, function, reference):
    def rule(doc):  # named doc: harm_test.py passes the document dict
        adapted = dict(doc, pack_id=reference)
        if profile.name == "preserve-f1-v2":
            adapted["lang_label"] = profile.privacy["lang_label"]
        return function(adapted)
    return rule


def route(pack, cleaner):
    """(route name, [(rule ID, rule)], whole-route rule)."""
    if pack in EXPERIMENT_PACKS:
        syntax = EXPERIMENT_PACKS[pack]
        mode = "markup_prose" if syntax in MARKUP_SYNTAXES else "email_login_safe"
        profile = ExperimentalProfile({"mode": mode, "syntax": syntax}, cleaner)

        def whole(doc):
            return profile.clean(dict(doc), count=False)
        return ("markup-prose-login-v1" if mode == "markup_prose" else "email-login-safe-v1"), [], whole
    if pack == NEMOTRON:
        profile = Profile("nemotron-sft-math-v4-v1", cleaner)
    else:
        with open(DECISIONS, encoding="utf-8", newline="") as stream:
            rows = {r["pack_id"]: r for r in csv.DictReader(stream)}
        if pack not in rows:
            raise ht.Fatal(f"{pack}: not a B2 pack")
        row = rows[pack]
        if not json.loads(row["proposed_rule_ids"] or "[]"):
            raise ht.Fatal(f"{pack}: no cleaning route proposed")
        privacy = json.loads(row["privacy_reference"]) if row["privacy_reference"] else None
        profile = Profile(row["proposed_profile"], cleaner, privacy=privacy)

    def whole(doc):
        return profile.clean(dict(doc), count=False)
    rules = [("B2-NFC-001", nfc), ("B2-BLANK-001", blank)]
    rules += [(rid, alone(profile, function, reference)) for rid, function, reference in profile.rules]
    return profile.name, rules, whole


def gold_documents(sample, pack, ids, reference=None):
    """{doc_id: document} for the gold IDs, from one Parquet file or every Parquet file under a folder.

    With reference, the documents belong to that in-mix pack (its gold and its 500-document pack) and are handed
    to the B2 route under the B2 pack's ID: the regression rerun of the route on existing gold."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    files = [sample] if sample.is_file() else sorted(sample.rglob("*.parquet"))
    if not files:
        raise ht.Fatal("no Parquet file in the sample")
    docs, wanted = {}, pa.array(list(ids))
    for path in files:
        names = pq.read_schema(path).names
        if not {"doc_id", "text"} <= set(names):
            raise ht.Fatal(f"{path.name}: the sample needs doc_id and text columns")
        table = pq.read_table(path, columns=["doc_id", "text"] + [c for c in ("pack_id", "lang_label") if c in names])
        table = table.filter(pc.is_in(table["doc_id"], value_set=wanted.cast(table["doc_id"].type)))
        for row in table.to_pylist():
            owner = reference or pack
            if row.setdefault("pack_id", owner) != owner:
                raise ht.Fatal(f"{path.name}: doc_id {row['doc_id']} belongs to pack {row['pack_id']!r}")
            row["pack_id"] = pack
            if row["doc_id"] in docs or not isinstance(row["text"], str):
                raise ht.Fatal(f"{path.name}: duplicate or non-text doc_id {row['doc_id']}")
            docs[row["doc_id"]] = row
    missing = [i for i in ids if i not in docs]
    if missing:
        raise ht.Fatal(f"{len(missing)} gold IDs are not in the sample, e.g. {', '.join(missing[:3])}")
    return {i: docs[i] for i in ids}, files


def people(text):
    return [h.strip() for h in text.split(",") if h.strip()]


def check_people(authors, reviewers):
    folded = {r.casefold() for r in reviewers}
    if not authors:
        raise ht.Fatal("at least one author is required")
    if len(folded) < 2 or len(folded) != len(reviewers):
        raise ht.Fatal("two or more distinct reviewers are required")
    if folded & {a.casefold() for a in authors}:
        raise ht.Fatal("a reviewer is also an author")


def strip_ids(result):
    return {k: v for k, v in result.items() if k not in ("changed_ids", "dropped_ids")}


def run(args):
    authors, reviewers = people(args.authors), people(args.reviewers)
    check_people(authors, reviewers)
    cleaner = load_cleaner(args.cleaner, args.cleaner_sha256)
    name, rules, whole = route(args.pack, cleaner)
    base = {"gate": "gold_harm", "pack_id": args.pack, "implementation_revision": args.implementation_revision,
            "cleaner_sha256": args.cleaner_sha256, "execution_request_sha256": args.execution_request_sha256,
            "authors": authors, "reviewers": reviewers, "route": name,
            "harm_test_sha256": sha(ht.__file__), "runner_sha256": sha(__file__),
            "mode": f"regression on {args.reference_pack} gold" if args.reference_pack else "the pack's own gold"}
    try:
        ids = ht.read_gold(args.gold)
    except ht.NotTestable:
        return dict(base, result="NOT_TESTABLE", gold={"file": args.gold.name, "sha256": sha(args.gold), "n": 0}), 2
    docs, files = gold_documents(args.sample, args.pack, ids, args.reference_pack)
    n = len(ids)
    results = [ht._result(rid, ht.run_rule(rule, docs, TIMEOUT), n, LIMIT) for rid, rule in rules]
    route_result = ht._result(name, ht.run_rule(whole, docs, TIMEOUT), n, LIMIT)
    second = []
    for doc_id, doc in docs.items():
        action, out = whole(doc)
        if action != "drop" and whole(dict(doc, text=out)) != ("keep", out):
            second.append(doc_id)
    statuses = [r["result"] for r in results + [route_result]]
    result = "ERROR" if "ERROR" in statuses else "FAIL" if "FAIL" in statuses else "PASS"
    report = dict(base, result=result,
                  gold={"file": args.gold.name, "sha256": sha(args.gold), "n": n},
                  sample={str(p.relative_to(args.sample) if args.sample.is_dir() else p.name): sha(p) for p in files},
                  limit_percent=str(LIMIT), limit_documents=ht.allowed_documents(n, LIMIT),
                  rules=[strip_ids(r) for r in results], whole_route=strip_ids(route_result),
                  affected_ids=route_result["affected_ids"],
                  second_pass={"changed": len(second), "doc_ids": second, "gating": False})
    return report, {"PASS": 0, "FAIL": 1}.get(result, 2)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pack", required=True)
    p.add_argument("--sample", type=Path, required=True)
    p.add_argument("--gold", type=Path, required=True)
    p.add_argument("--implementation-revision", required=True)
    p.add_argument("--execution-request-sha256", required=True)
    p.add_argument("--authors", required=True)
    p.add_argument("--reviewers", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cleaner", type=Path, default=CLEAN)
    p.add_argument("--cleaner-sha256", default=PIN)
    p.add_argument("--reference-pack", help="regression: the sample and gold are this in-mix pack's, not the B2 pack's")
    args = p.parse_args(argv)
    try:
        report, code = run(args)
    except ht.Fatal as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"pack_id": report["pack_id"], "result": report["result"],
                      "n": report.get("gold", {}).get("n"), "limit_documents": report.get("limit_documents")}))
    return code


if __name__ == "__main__":
    sys.exit(main())
