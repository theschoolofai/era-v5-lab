#!/usr/bin/env python3
"""recall_testset.py - recall of the document decision that cap_shards.py uses, on the known D2 documents.

Runs doc_detector.decide (word list) on the 100 labelled documents of testset_100.csv: 52 a reader marked D2
(romanised Indic), 33 after checked_labels.csv. Two levels, as in eval_v2.py:
  contains  the document has a romanised segment with Latin words (what the readers marked as D2)
  majority  romanised segments hold more than half of the document's words (the cap's rule: script_mix romanised)
Prints, at the contains level for both label sets: known D2 documents, flagged, true and false positives, missed,
precision and recall. At the majority level it prints how many documents are flagged: no test document is labelled
mostly romanised, so there is no recall to give there. Then the highest romanised word share. Ids and counts only.

Input: the 22 week-1 sample packs (<packs-dir>/<pack_id>.parquet), each checked against packs_SHA256SUMS.

Usage (python3 with numpy and pyarrow, as cap_shards.py)
  python3 recall_testset.py --packs-dir packs
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # doc_detector.py and cap_shards.py are next to this file (also under -I)
import doc_detector  # noqa: E402
from cap_shards import sha256  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--packs-dir", default="packs", type=Path)
    ap.add_argument("--packs-sums", default=HERE / "packs_SHA256SUMS", type=Path)
    ap.add_argument("--testset", default=HERE / "testset_100.csv", type=Path)
    ap.add_argument("--checked", default=HERE / "checked_labels.csv", type=Path)
    a = ap.parse_args(argv)
    start = time.time()
    rows = list(csv.DictReader(open(a.testset, encoding="utf-8")))
    want = dict(reversed(line.split()) for line in a.packs_sums.read_text().splitlines() if line.strip())
    packs = sorted({r["pack"] for r in rows})
    bad = [p for p in packs if sha256(a.packs_dir / f"{p}.parquet") != want[f"{p}.parquet"]]
    if bad:
        raise SystemExit(f"sha256 mismatch against {a.packs_sums.name}: {', '.join(bad)}")
    keys = {(r["pack"], r["doc_id"]) for r in rows}
    dec = {}
    for p in packs:
        for d in pq.read_table(a.packs_dir / f"{p}.parquet", columns=["doc_id", "text"]).to_pylist():
            if (p, d["doc_id"]) in keys:
                dec[(p, d["doc_id"])] = doc_detector.decide(d["text"] or "")
    if len(dec) != len(keys):
        raise SystemExit(f"{len(keys) - len(dec)} test documents are not in {a.packs_dir}")

    reader = {(r["pack"], r["doc_id"]): r["reader_label"] == "1" for r in rows}
    checked = {(r["pack"], r["doc_id"]): r["checked_label"] == "1"
               for r in csv.DictReader(open(a.checked, encoding="utf-8"))}
    labels = {"readers": reader, "checked": {k: checked.get(k, y) for k, y in reader.items()}}
    print(f"{len(packs)} packs match {a.packs_sums.name}; {len(dec)} test documents")
    print("level | labels | known D2 | flagged | true pos | false pos | missed | precision | recall")
    for name, lab in labels.items():
        tp = sum(dec[k]["contains"] and y for k, y in lab.items())
        fp = sum(dec[k]["contains"] and not y for k, y in lab.items())
        fn = sum(y and not dec[k]["contains"] for k, y in lab.items())
        print(f"contains | {name} | {tp + fn} | {tp + fp} | {tp} | {fp} | {fn} | {tp / (tp + fp):.0%} | {tp / (tp + fn):.0%}")
    flagged = [k for k in dec if dec[k]["romanised"]]
    print(f"majority (the cap's rule): {len(flagged)} of {len(dec)} flagged, {sum(reader[k] for k in flagged)} of them "
          f"reader D2; no test document is labelled mostly romanised, so there is no recall at this level")
    top = max(dec.items(), key=lambda kv: kv[1]["share"])
    print(f"highest romanised word share in the test set: {top[1]['share']:.0%} ({top[0][0]} {top[0][1]})")
    print(f"wall time {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
