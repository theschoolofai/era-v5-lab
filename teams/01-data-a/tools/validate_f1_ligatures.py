"""Compare baseline/candidate cleaners on gold, all pack samples and a stable 1%.

Writes counts, IDs and hashes only. Raw text and contact details stay local.
The 1% is sha256(doc_id) modulo 100 == 0, plus the reported regression ID.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import pyarrow.parquet as pq


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--packs", type=Path, required=True)
    ap.add_argument("--gold", type=Path, nargs="+", required=True)
    ap.add_argument("--sample-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    before, after = module(args.baseline, "baseline"), module(args.candidate, "candidate")
    started = time.monotonic()
    report = dict(baseline_sha256=digest(args.baseline), candidate_sha256=digest(args.candidate),
                  selection="sha256(doc_id) modulo 100 == 0, plus regression ID",
                  packs=[], sample_parts=[])
    regression_id = "24eb58a1f92356ad"
    for path in sorted(args.packs.glob("*.parquet")):
        pack = path.stem
        gold_ids, gold_files = set(), []
        for folder in args.gold:
            gold = folder / (pack + "_gold.csv")
            if gold.exists():
                gold_files.append(dict(file=gold.name, sha256=digest(gold)))
                with gold.open(newline="", encoding="utf-8-sig") as stream:
                    gold_ids.update(r["doc_id"] for r in csv.DictReader(stream))
        item = dict(pack=pack, input_sha256=digest(path), gold_files=gold_files,
                    rows=0, differences=[], gold_rows=0, gold_differences=[],
                    baseline_gold_changed=0, baseline_gold_dropped=0,
                    candidate_gold_changed=0, candidate_gold_dropped=0,
                    baseline_f1_gold_harm=0, candidate_f1_gold_harm=0)
        seen = set()
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024):
            for doc in batch.to_pylist():
                doc = dict(doc, pack_id=pack)
                old, new = before.clean(doc), after.clean(doc)
                item["rows"] += 1
                if old != new:
                    item["differences"].append(doc["doc_id"])
                if doc["doc_id"] not in gold_ids:
                    continue
                seen.add(doc["doc_id"])
                item["gold_rows"] += 1
                if old != new:
                    item["gold_differences"].append(doc["doc_id"])
                for name, result, cleaner in (("baseline", old, before), ("candidate", new, after)):
                    item[name + "_gold_dropped"] += result[0] == "drop"
                    item[name + "_gold_changed"] += result[0] != "drop" and result[1] != doc["text"]
                    f1 = cleaner.f1(doc)
                    item[name + "_f1_gold_harm"] += f1[0] == "drop" or f1[1] != doc["text"]
        item["missing_gold_ids"] = sorted(gold_ids - seen)
        item["gold_status"] = "NOT_TESTABLE" if not gold_ids else (
            "PASS" if item["candidate_gold_changed"] + item["candidate_gold_dropped"]
            <= max(1, len(gold_ids) // 100) and not item["missing_gold_ids"] else "FAIL")
        report["packs"].append(item)
        print("pack complete:", pack, "gold", item["gold_rows"], flush=True)
    regression = None
    packs = {p["pack"] for p in report["packs"]}
    manifest_path = args.sample_root / "sample_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    expected = {p["path"]: p for p in manifest["shards"]}
    report["sample_manifest_sha256"] = digest(manifest_path)
    report["sample_input_mismatches"] = []
    for path in sorted(args.sample_root.rglob("*.parquet")):
        pack = path.parent.name
        if pack not in packs:
            continue
        item = dict(part=path.relative_to(args.sample_root).as_posix(), input_sha256=digest(path),
                    rows=0, selected=0, differences=[], idempotence_failures=[])
        original = expected.get(item["part"])
        if original is None or original["sha256"] != item["input_sha256"]:
            report["sample_input_mismatches"].append(item["part"])
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024):
            for doc in batch.to_pylist():
                item["rows"] += 1
                doc_id = doc["doc_id"]
                if doc_id != regression_id and int.from_bytes(
                        hashlib.sha256(doc_id.encode()).digest(), "big") % 100:
                    continue
                doc = dict(doc, pack_id=pack)
                old, new = before.clean(doc), after.clean(doc)
                item["selected"] += 1
                if old != new:
                    item["differences"].append(dict(doc_id=doc_id, before=old[0], after=new[0]))
                if new[0] != "drop" and after.clean(dict(doc, text=new[1]))[1] != new[1]:
                    item["idempotence_failures"].append(doc_id)
                if doc_id == regression_id:
                    regression = dict(doc_id=doc_id, part=item["part"], before=old[0], after=new[0],
                                      added_email_tags=new[1].count("<EMAIL>") - old[1].count("<EMAIL>"))
        report["sample_parts"].append(item)
        print("part complete:", item["part"], "selected", item["selected"], flush=True)
    report["sample_missing_parts"] = sorted(set(expected) - {p["part"] for p in report["sample_parts"]})
    report["regression"] = regression
    report["elapsed_seconds"] = round(time.monotonic() - started, 3)
    report["no_added_gold_harm"] = bool(report["packs"]) and all(
        not p["gold_differences"] and not p["missing_gold_ids"]
        and p["candidate_f1_gold_harm"] == p["baseline_f1_gold_harm"] for p in report["packs"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n")
    print(json.dumps(dict(packs=len(report["packs"]),
                         pack_rows=sum(p["rows"] for p in report["packs"]),
                         gold_rows=sum(p["gold_rows"] for p in report["packs"]),
                         sample_parts=len(report["sample_parts"]),
                         selected=sum(p["selected"] for p in report["sample_parts"]),
                         regression=regression, no_added_gold_harm=report["no_added_gold_harm"],
                         elapsed_seconds=report["elapsed_seconds"])))
    if not report["no_added_gold_harm"] or not regression or regression["added_email_tags"] < 1:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
