"""R3 (TSAI, 3 Dec): per-part invariants of a pipeline run, checked before raw data may be deleted.

  python -I teams/01-data-a/pipeline/part_invariants.py --run <run dir> --out <dir>
         [--clean <dir>] [--ledger <dir>] [--shards <dir>]

For every raw part, from what the stages wrote (nothing is recomputed from text):

ROWS   rows in = rows written to shards + rows dropped, per reason, with every reason named:
         clean:<rule id>      the cleaner's drops, from the part's cleaning report (rule_counts[rule]["drop"])
         dedup:removed        dedup removed the copy (ledger dedup_role)
         f2:dropped, f2:error F2 dropped it, or failed on it (ledger f2_action)
         shard:<why>          the shard writer left it out (shards_summary.json "left_out": secret, empty, special,
                              roundtrip, oversize), or did not shard its part (not_sharded, empty, all_left_out)
       Two sources must agree at each step: the cleaning report and the ledger (rows in, cleaner drops), the ledger and
       the shard summary (rows that reached the final part), and the summary's docs, left-out counts and rows read.
       The cleaner charges a dropped document to exactly one rule (its _run stops at the first drop), so the drops per
       rule must add up to the report's drop count.
TOKENS tokens in the part's shards = the sum of per-document tokens: shards_summary.json's tokens for the part = the sum
       of its shard entries = the sum of n_tokens over the part's rows in the shards' docs.parquet, and the part's doc
       count = those rows. Per shard: the manifest's token_count = the sum of its docs' n_tokens = the .bin header's
       count = (file size - 1,024) / 4 = the index's last offset, and doc_count = the docs rows = index entries - 1.

INPUT (defaults under --run, as run_pipeline.py lays a run out)
  --clean   <run>/clean: reports/<split>/<pack>/<part>.json, one per part (clean_job.py)
  --ledger  <run>/ledger: <split>/<pack>.parquet (ledger.py, mode B: one row per raw document)
  --shards  <run>/shards: shards_summary.json, <shard_id>.json, .bin, .idx.npy, .docs.parquet (run_shards.py)

OUTPUT  <out>/part_invariants.json (per part: the counts by reason, tokens, PASS or the problems; totals; the sha256 of
        this file) and <out>/part_invariants.csv (one row per part). Counts and IDs only, never text.
EXIT    0 when every part and shard passes, 1 otherwise (after writing the outputs).

Columns are counted with pyarrow group_by; no Python loop over documents. Only the .bin header (1 KiB) and the index
(memory-mapped) of each shard are read, never its payload.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True

HEADER_BYTES, TOKEN_BYTES = 1024, 4  # G6's .bin: a 1,024-byte header (int32 magic, version, token count, ...) then uint32 ids
SHARD_DONE = ("written", "empty", "all_left_out", "not_sharded")


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def ledger_counts(ledger_dir):
    """{raw part key "<split>/<pack>/<file>": Counter of outcomes} and {final part key: rows that reached it}.

    The outcome is the ledger's own "final" column (kept, dropped_by_clean, removed_by_dedup, dropped_by_f2, f2_error),
    cross-checked with the stage columns and final_part: a kept row must be in a final part, any other row must not, and
    each drop must show in its stage's column."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    by_part, final_rows = defaultdict(Counter), Counter()
    files = sorted(Path(ledger_dir).glob("*/*.parquet"))
    if not files:
        raise SystemExit(f"part_invariants: no ledger parts under {ledger_dir}")
    columns = ["split", "part", "final", "clean_action", "dedup_role", "f2_action", "final_part"]
    for path in files:
        table = pq.read_table(path, columns=columns)
        table = table.append_column("in_final", pc.is_valid(table["final_part"]))
        grouped = table.group_by(columns[:6] + ["in_final"]).aggregate([("split", "count")])
        for row in grouped.to_pylist():
            by_part[f"{row['split']}/{row['part']}"][_outcome(row)] += row["split_count"]
        finals = table.filter(table["in_final"]).group_by(["split", "final_part"]).aggregate([("part", "count")])
        for row in finals.to_pylist():
            final_rows[f"{row['split']}/{row['final_part']}"] += row["part_count"]
    return by_part, final_rows


OUTCOMES = {  # ledger "final" -> (reason, the stage column that must show it)
    "dropped_by_clean": ("clean_drop", lambda r: r["clean_action"] == "drop"),
    "removed_by_dedup": ("dedup:removed", lambda r: r["dedup_role"] == "removed"),
    "dropped_by_f2": ("f2:dropped", lambda r: r["f2_action"] == "dropped"),
    "f2_error": ("f2:error", lambda r: r["f2_action"] == "error"),
}


def _outcome(row):
    final, in_final = row["final"], row["in_final"]
    if final == "kept":
        return "final" if in_final else "inconsistent: kept but in no final part"
    if final in OUTCOMES:
        reason, shown = OUTCOMES[final]
        if in_final:
            return f"inconsistent: {final} but in a final part"
        return reason if shown(row) else f"inconsistent: {final} but its stage column does not say so"
    return f"inconsistent: unknown ledger outcome {final!r}"


def shard_checks(shards_dir, manifest_paths):
    """Per-shard token and doc identities; returns ({shard_id: tokens by input_part}, {shard_id: docs by part}, problems)."""
    import numpy as np
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    tokens_by, docs_by, problems, seen = {}, {}, [], set()
    for mpath in manifest_paths:
        m = _read_json(mpath)
        sid = m["shard_id"]
        seen.add(sid)
        base = mpath.with_suffix("")
        bin_path, idx_path, docs_path = (base.parent / (base.name + s) for s in (".bin", ".idx.npy", ".docs.parquet"))
        missing = [p.name for p in (bin_path, idx_path, docs_path) if not p.is_file()]
        if missing:
            problems.append(f"shard {sid}: missing {', '.join(missing)}")
            continue
        docs = pq.read_table(docs_path, columns=["input_part", "n_tokens"])
        doc_tokens = pc.sum(docs["n_tokens"]).as_py() or 0
        header = np.fromfile(bin_path, dtype="<i4", count=HEADER_BYTES // 4)
        size = bin_path.stat().st_size
        index = np.load(idx_path, mmap_mode="r")
        checks = {"manifest token_count": m.get("token_count"), "sum of docs n_tokens": doc_tokens,
                  ".bin header count": int(header[2]) if len(header) >= 3 else None,
                  "(.bin size - 1024) / 4": (size - HEADER_BYTES) // TOKEN_BYTES if (size - HEADER_BYTES) % TOKEN_BYTES == 0 else None,
                  "index last offset": int(index[-1]) if len(index) else None}
        if len(set(checks.values())) != 1:
            problems.append(f"shard {sid}: token counts disagree: " + ", ".join(f"{k} = {v}" for k, v in checks.items()))
        if not (m.get("doc_count") == docs.num_rows == len(index) - 1):
            problems.append(f"shard {sid}: doc counts disagree: manifest {m.get('doc_count')}, docs.parquet {docs.num_rows}, "
                            f"index entries - 1 = {len(index) - 1}")
        grouped = docs.group_by("input_part").aggregate([("n_tokens", "sum"), ("n_tokens", "count")]).to_pylist()
        tokens_by[sid] = {g["input_part"]: g["n_tokens_sum"] for g in grouped}
        docs_by[sid] = {g["input_part"]: g["n_tokens_count"] for g in grouped}
    return tokens_by, docs_by, seen, problems


def check(clean_dir, ledger_dir, shards_dir):
    clean_dir, ledger_dir, shards_dir = Path(clean_dir), Path(ledger_dir), Path(shards_dir)
    by_part, final_rows = ledger_counts(ledger_dir)
    problems = []
    summary = _read_json(shards_dir / "shards_summary.json")
    entries = summary["parts"]
    manifests = sorted(p for p in shards_dir.glob("*.json") if p.name != "shards_summary.json"
                       and not p.name.endswith(".quality_report.json") and p.name != "cleaning_pipeline.json")
    tokens_by, docs_by, on_disk, shard_problems = shard_checks(shards_dir, manifests)
    problems += shard_problems
    listed = {x["shard_id"] for e in entries.values() if e.get("status") == "written" for x in e["shards"]}
    if on_disk - listed:
        problems.append(f"shards on disk not in shards_summary.json: {sorted(on_disk - listed)}")
    if listed - on_disk:
        problems.append(f"shards in shards_summary.json with no manifest on disk: {sorted(listed - on_disk)}")
    parts = {}
    for key in sorted(set(by_part) | set(entries)):
        outcomes, part_problems = by_part.get(key, Counter()), []
        rows_in = sum(outcomes.values())
        reasons = Counter()
        # cleaner: report vs ledger, and drops per rule
        split, rest = key.split("/", 1)
        report_path = clean_dir / "reports" / split / (rest + ".json")
        if not report_path.is_file():
            part_problems.append("no cleaning report")
            report = None
        else:
            report = _read_json(report_path)
            actions = report.get("actions", {})
            per_rule = {r: c.get("drop", 0) for r, c in report.get("rule_counts", {}).items() if c.get("drop")}
            reasons.update({f"clean:{r}": n for r, n in per_rule.items()})
            if report.get("input_rows") != rows_in:
                part_problems.append(f"cleaning report input_rows {report.get('input_rows')} != ledger rows {rows_in}")
            if sum(actions.values()) != report.get("input_rows") or report.get("output_rows", -1) + actions.get("drop", 0) != report.get("input_rows"):
                part_problems.append("cleaning report does not add up: actions, output_rows, input_rows")
            if sum(per_rule.values()) != actions.get("drop", 0):
                part_problems.append(f"cleaner drops per rule sum to {sum(per_rule.values())}, report drops {actions.get('drop', 0)}")
            if actions.get("drop", 0) != outcomes.get("clean_drop", 0):
                part_problems.append(f"cleaner drops: report {actions.get('drop', 0)}, ledger {outcomes.get('clean_drop', 0)}")
            if report.get("errors") or any(c.get("error") for c in report.get("rule_counts", {}).values()):
                part_problems.append("cleaner errors recorded")
        for k in ("dedup:removed", "f2:dropped", "f2:error"):
            if outcomes.get(k):
                reasons[k] = outcomes[k]
        part_problems += [f"{n} ledger row(s) {k}" for k, n in outcomes.items() if k.startswith("inconsistent")]
        # shard stage: the final part (same path as the raw part) against the summary entry
        reached = final_rows.get(key, 0)
        entry = entries.get(key)
        written_docs = written_tokens = 0
        if reached and entry is None:
            part_problems.append(f"{reached} final row(s) but the part is not in shards_summary.json")
        elif entry is not None:
            status = entry.get("status")
            if status not in SHARD_DONE:
                part_problems.append(f"shard status {status}: {entry.get('reason', '')}".strip())
            elif status == "not_sharded":
                reasons["shard:not_sharded"] = reached
            else:
                left = {k: v for k, v in (entry.get("left_out") or {}).items() if v}
                reasons.update({f"shard:{k}": v for k, v in left.items()})
                written_docs, written_tokens = entry.get("docs", 0), entry.get("tokens", 0)
                if entry.get("rows_in_part") not in (None, reached) or (status == "written" and entry.get("rows_read") != reached):
                    part_problems.append(f"final rows: ledger {reached}, shard summary rows_in_part {entry.get('rows_in_part')}, "
                                         f"rows_read {entry.get('rows_read')}")
                if entry.get("truncated"):
                    part_problems.append("shard summary marks the part truncated")
                gap = reached - written_docs - sum(left.values())
                if gap:
                    if split == "heldout" and (summary.get("settings") or {}).get("validation_fraction"):
                        reasons["shard:not_in_slice"] = gap
                    else:
                        part_problems.append(f"shard stage: {reached} final rows != {written_docs} written + {sum(left.values())} left out")
                shard_ids = [x["shard_id"] for x in entry.get("shards", [])]
                if sum(x.get("tokens", 0) for x in entry.get("shards", [])) != written_tokens \
                        or sum(x.get("docs", 0) for x in entry.get("shards", [])) != written_docs:
                    part_problems.append("shard summary: the part's tokens or docs are not the sum of its shard entries")
                disk_tokens = sum(tokens_by.get(s, {}).get(key, 0) for s in shard_ids)
                disk_docs = sum(docs_by.get(s, {}).get(key, 0) for s in shard_ids)
                if (disk_tokens, disk_docs) != (written_tokens, written_docs):
                    part_problems.append(f"tokens in shards: summary {written_tokens} tokens / {written_docs} docs, "
                                         f"docs.parquet {disk_tokens} tokens / {disk_docs} docs")
                elsewhere = sorted(s for s, parts_ in tokens_by.items() if key in parts_ and s not in shard_ids)
                if elsewhere:
                    part_problems.append(f"documents of the part in shards the summary does not list for it: {elsewhere}")
        dropped = sum(reasons.values())
        if rows_in != written_docs + dropped:
            part_problems.append(f"rows in {rows_in} != written {written_docs} + dropped {dropped}")
        parts[key] = {"rows_in": rows_in, "written_docs": written_docs, "written_tokens": written_tokens,
                      "dropped": dict(sorted(reasons.items())), "dropped_total": dropped,
                      "status": "PASS" if not part_problems else "FAIL", "problems": part_problems}
        problems += [f"{key}: {p}" for p in part_problems]
    totals = {"parts": len(parts), "parts_failed": sum(p["status"] == "FAIL" for p in parts.values()),
              "shards": len(tokens_by), "rows_in": sum(p["rows_in"] for p in parts.values()),
              "written_docs": sum(p["written_docs"] for p in parts.values()),
              "written_tokens": sum(p["written_tokens"] for p in parts.values()),
              "dropped": dict(sorted(sum((Counter(p["dropped"]) for p in parts.values()), Counter()).items()))}
    totals["rows_in_equals_written_plus_dropped"] = totals["rows_in"] == totals["written_docs"] + sum(totals["dropped"].values())
    return {"tool": "part_invariants.py", "code_sha256": _code_sha256(), "ok": not problems, "totals": totals,
            "problems": problems, "parts": parts}


def _code_sha256():
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write(result, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "part_invariants.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=1, sort_keys=True)
        f.write("\n")
    reasons = sorted({r for p in result["parts"].values() for r in p["dropped"]})
    with open(out / "part_invariants.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["part", "status", "rows_in", "written_docs", "written_tokens", "dropped_total"] + reasons)
        for key, p in result["parts"].items():
            w.writerow([key, p["status"], p["rows_in"], p["written_docs"], p["written_tokens"], p["dropped_total"]]
                       + [p["dropped"].get(r, 0) for r in reasons])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, help="a run folder laid out by run_pipeline.py")
    ap.add_argument("--clean", type=Path)
    ap.add_argument("--ledger", type=Path)
    ap.add_argument("--shards", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    dirs = {k: getattr(a, k) or (a.run / k if a.run else None) for k in ("clean", "ledger", "shards")}
    if None in dirs.values():
        ap.error("give --run, or all of --clean, --ledger and --shards")
    result = check(dirs["clean"], dirs["ledger"], dirs["shards"])
    write(result, a.out)
    t = result["totals"]
    print(json.dumps({"ok": result["ok"], "parts": t["parts"], "parts_failed": t["parts_failed"], "shards": t["shards"],
                      "rows_in": t["rows_in"], "written_docs": t["written_docs"], "written_tokens": t["written_tokens"],
                      "dropped": t["dropped"]}, indent=1))
    for p in result["problems"][:50]:
        print("FAIL", p, file=sys.stderr)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
