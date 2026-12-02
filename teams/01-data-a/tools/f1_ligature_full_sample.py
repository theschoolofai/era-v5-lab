"""Run the cleaners on every document of tokenizer sample v0 (all 86 parts, 1,444,766 documents) and count what differs.

For #1049 (TSAI re-check, 2 Dec 2026, points 2 and 3). Compares, document by document, the full `clean()` result
(action and text) of

  baseline   the approved cleaner (b9e78f73...),
  candidate  the candidate cleaner,
  previous   optionally, an earlier candidate (the cleaner before the top-level-domain fix), so the effect of one
             commit alone is counted.

Each part is found by its sha256 in the sample manifest (`tokenizer_sample_v0_manifest.json`), wherever it sits under
--parts-root, so a download with other folder names works; a part that is missing, has no manifest entry or has another
hash is reported, never skipped silently.

Also, for every document that holds a Latin ligature (U+FB00 to U+FB06), a reference check: the baseline's `f1()` on the
text with the seven ligatures spelled out (the fold DA-A5-002 used to apply, here in this test tool only) must give the
same masked spans as the candidate's `f1()` on the unfolded text. The check is `fold(candidate output) == baseline
output of the folded text`. It is exact on cadj-commits (e-mail addresses only). On the prose and Indic paths the
organisation-word contexts are matched on the unfolded text, so a difference there is reported, not hidden.

The output holds document IDs, counts, hashes and seconds. Never text, never an address.

  python -I f1_ligature_full_sample.py --baseline B --candidate C [--previous P] --manifest M --parts-root DIR \
      [--packs cadj-commits ...] [--workers 8] --out report.json
"""
import argparse
import collections
import hashlib
import importlib.util
import json
import multiprocessing
import re
import time
from pathlib import Path

import pyarrow.parquet as pq

LIGATURES = {0xFB00: "ff", 0xFB01: "fi", 0xFB02: "fl", 0xFB03: "ffi", 0xFB04: "ffl", 0xFB05: "st", 0xFB06: "st"}
FOLD = str.maketrans(LIGATURES)
LIGATURE = re.compile("[" + chr(0xFB00) + "-" + chr(0xFB06) + "]")
TAG = "<EMAIL>"
ADDRESS_LIKE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
SPELL = (("ffi", 0xFB03), ("ffl", 0xFB04), ("ff", 0xFB00), ("fi", 0xFB01), ("fl", 0xFB02), ("st", 0xFB06))
TLD_FI = chr(0xFB01)
_STATE = {}


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def init(paths):
    _STATE["cleaners"] = {name: load(path, "cleaner_" + name) for name, path in paths.items()}


def run(cleaner, doc):
    try:
        return cleaner.clean(doc)
    except Exception as error:  # counted, never swallowed
        return ("error", type(error).__name__)


def spelled(token):
    """The address with every ff, ffi, ffl, fi, fl and st written as one ligature character."""
    for ascii_text, code in SPELL:
        token = token.replace(ascii_text, chr(code))
    return token


def tld_ligature(token):
    """(reference, variant): the address with its top-level domain written "fi" and written as U+FB01."""
    head = token.rsplit(".", 1)[0]
    return head + ".fi", head + "." + TLD_FI


def inject_check(base, cand, prev, doc, tally):
    """Re-spell the real addresses of one document in memory and compare with the baseline on the original text.

    A: ligatures inside the addresses. B: the top-level domain written as the single character U+FB01 against the
    baseline on the same address with ".fi". Both: fold(candidate output) must equal the baseline output on the
    reference text. Documents that already hold a ligature are left out (the fold would touch them)."""
    text = doc["text"]
    if "@" not in text or LIGATURE.search(text) or not ADDRESS_LIKE.search(text):
        return
    tally["docs"] += 1
    ref = base.f1(doc)
    var_a = ADDRESS_LIKE.sub(lambda m: spelled(m.group(0)), text)
    ref_b = ADDRESS_LIKE.sub(lambda m: tld_ligature(m.group(0))[0], text)
    var_b = ADDRESS_LIKE.sub(lambda m: tld_ligature(m.group(0))[1], text)
    ref_b_out = base.f1(dict(doc, text=ref_b))
    for key, var, want in (("spelled", var_a, ref), ("tld", var_b, ref_b_out)):
        tally[key + "_variants"] += var != (text if key == "spelled" else ref_b)
        got = cand.f1(dict(doc, text=var))
        if (got[0], got[1].translate(FOLD)) == (want[0], want[1]):
            tally[key + "_equal"] += 1
        else:
            tally[key + "_differ"].append(doc["doc_id"])
        if prev is not None:
            gp = prev.f1(dict(doc, text=var))
            tally[key + "_previous_differ"] += (gp[0], gp[1].translate(FOLD)) != (want[0], want[1])


def process(job):
    """One part: both (or three) cleaners over every document. Returns counts and IDs only."""
    part, pack, path, inject = job
    cleaners = _STATE["cleaners"]
    base, cand = cleaners["baseline"], cleaners["candidate"]
    prev = cleaners.get("previous")
    started = time.monotonic()
    item = dict(part=part, pack=pack, input_sha256=sha256_file(path), rows=0, changed=0, transitions={},
                added_email_tags=0, differences=[], errors=0, idempotence_failures=[], dropped_changed=0,
                baseline_changed=0, baseline_email_tags=0, candidate_changed=0, candidate_email_tags=0,
                previous_changed=0, previous_vs_candidate=[], ligature_docs=0, oracle_equal=0, oracle_differ=[])
    transitions = collections.Counter()
    tally = collections.defaultdict(int, spelled_differ=[], tld_differ=[])
    table = pq.read_table(path, columns=["doc_id", "text", "url", "lang_label"])
    for row in table.to_pylist():
        doc = dict(row, pack_id=pack)
        text = doc["text"]
        item["rows"] += 1
        old, new = run(base, doc), run(cand, doc)
        item["errors"] += (old[0] == "error") + (new[0] == "error")
        old_tags = old[1].count(TAG) - text.count(TAG) if old[0] != "drop" and old[0] != "error" else 0
        new_tags = new[1].count(TAG) - text.count(TAG) if new[0] != "drop" and new[0] != "error" else 0
        item["baseline_changed"] += old[0] == "fix"
        item["baseline_email_tags"] += old_tags
        item["candidate_changed"] += new[0] == "fix"
        item["candidate_email_tags"] += new_tags
        if prev is not None:
            mid = run(prev, doc)
            item["previous_changed"] += mid[0] == "fix"
            if mid != new:
                item["previous_vs_candidate"].append(dict(doc_id=doc["doc_id"], previous=mid[0], candidate=new[0],
                                                          added_email_tags=new_tags - (mid[1].count(TAG) - text.count(TAG))))
        if old != new:
            item["changed"] += 1
            transitions[old[0] + " -> " + new[0]] += 1
            item["added_email_tags"] += new_tags - old_tags
            item["dropped_changed"] += (old[0] == "drop") != (new[0] == "drop")
            item["differences"].append(dict(doc_id=doc["doc_id"], before=old[0], after=new[0],
                                            added_email_tags=new_tags - old_tags))
            if new[0] not in ("drop", "error") and run(cand, dict(doc, text=new[1]))[1] != new[1]:
                item["idempotence_failures"].append(doc["doc_id"])
        if inject:
            inject_check(base, cand, prev, doc, tally)
        if LIGATURE.search(text):
            item["ligature_docs"] += 1
            ref = base.f1(dict(doc, text=text.translate(FOLD)))
            got = cand.f1(doc)
            if ref[0] == got[0] and ref[1] == got[1].translate(FOLD):
                item["oracle_equal"] += 1
            else:
                item["oracle_differ"].append(dict(doc_id=doc["doc_id"], reference=ref[0], candidate=got[0]))
    item["transitions"] = dict(transitions)
    if inject:
        item["injected_variants"] = dict(tally)
    item["seconds"] = round(time.monotonic() - started, 1)
    return item


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--previous", type=Path)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--parts-root", type=Path, required=True)
    ap.add_argument("--packs", nargs="*", help="only these pack IDs (default: all)")
    ap.add_argument("--inject-packs", nargs="*", default=[],
                    help="packs on which the real addresses are re-spelled in memory and checked (see inject_check)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text())
    expected = {s["sha256"]: s for s in manifest["shards"]}
    found, unknown = {}, []
    for path in sorted(args.parts_root.rglob("*.parquet")):
        digest = sha256_file(path)
        if digest in expected:
            found[expected[digest]["path"]] = path
        else:
            unknown.append(path.relative_to(args.parts_root).as_posix())
    wanted = [s for s in manifest["shards"] if not args.packs or s["pack_id"] in args.packs]
    missing = sorted(s["path"] for s in wanted if s["path"] not in found)
    jobs = [(s["path"], s["pack_id"], found[s["path"]], s["pack_id"] in args.inject_packs) for s in wanted if s["path"] in found]
    jobs.sort(key=lambda j: -j[2].stat().st_size)
    paths = dict(baseline=args.baseline, candidate=args.candidate)
    if args.previous:
        paths["previous"] = args.previous
    started = time.monotonic()
    with multiprocessing.get_context("spawn").Pool(args.workers, init, (paths,)) as pool:
        parts = []
        for item in pool.imap_unordered(process, jobs):
            parts.append(item)
            print(f"{item['part']:48} rows {item['rows']:>7} changed {item['changed']:>4} {item['seconds']:>6}s", flush=True)
    parts.sort(key=lambda p: p["part"])
    manifest_rows = {s["path"]: s["rows"] for s in manifest["shards"]}
    summary = dict(
        parts=len(parts), rows=sum(p["rows"] for p in parts), changed=sum(p["changed"] for p in parts),
        errors=sum(p["errors"] for p in parts), drop_decisions_changed=sum(p["dropped_changed"] for p in parts),
        added_email_tags=sum(p["added_email_tags"] for p in parts),
        idempotence_failures=sum(len(p["idempotence_failures"]) for p in parts),
        row_count_differs_from_manifest=[p["part"] for p in parts if p["rows"] != manifest_rows[p["part"]]],
        ligature_docs=sum(p["ligature_docs"] for p in parts), oracle_equal=sum(p["oracle_equal"] for p in parts),
        oracle_differ=sum(len(p["oracle_differ"]) for p in parts),
        previous_vs_candidate=sum(len(p["previous_vs_candidate"]) for p in parts))
    injected = [p["injected_variants"] for p in parts if "injected_variants" in p]
    if injected:
        summary["injected_variants"] = {
            key: sum(len(i[key]) if isinstance(i.get(key), list) else i.get(key, 0) for i in injected)
            for key in ("docs", "spelled_variants", "spelled_equal", "spelled_differ", "spelled_previous_differ",
                        "tld_variants", "tld_equal", "tld_differ", "tld_previous_differ")}
    report = dict(baseline_sha256=sha256_file(args.baseline), candidate_sha256=sha256_file(args.candidate),
                  previous_sha256=sha256_file(args.previous) if args.previous else None,
                  manifest_sha256=sha256_file(args.manifest), parts_missing=missing, files_not_in_manifest=unknown,
                  workers=args.workers, elapsed_seconds=round(time.monotonic() - started, 1), summary=summary,
                  parts=parts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=True) + "\n")
    print(json.dumps(dict(summary, parts_missing=len(missing), files_not_in_manifest=len(unknown),
                          elapsed_seconds=report["elapsed_seconds"])))
    if missing or unknown or summary["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
