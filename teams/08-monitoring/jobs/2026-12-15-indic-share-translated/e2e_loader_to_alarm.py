"""End to end, loader to alarm: Team 06's MixtureLoader -> Team 05's MixtureStream.composition_row() -> Team 08's
batch_composition -> AlarmMonitor rule 8 (indic_share), on synthetic shard-v1 files. CPU only, no download.

The shards are Team 06's test corpus (correctness/test_mixture_loader.py, `Corpus`): one pack per lane of the
production weights (configs/mixture/weights_equal.yaml), and the 21 Indic packs of Team 02's corpus-v1 split
(mix/indic_share_v2.csv, the production split). Inside a language the loader weights packs by their tokens, so each
Indic pack gets documents in proportion to its tokens in Team 02's caps file (supply/source_list_v1_caps_10t.csv,
`unique_tokens_to_shard_b`). That puts the four translated sangraha-s packs at about 1.2 points of the 8%.

    PYTHONDONTWRITEBYTECODE=1 python3 teams/08-monitoring/jobs/2026-12-15-indic-share-translated/e2e_loader_to_alarm.py \\
        --work /tmp/e2e --batches 200          (from the repository root)

Prints the loader's sangraha-s weight, the mean indic_share and native share of the batches, and the alarm's pages.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(REPO / "teams/06-performance"), str(REPO / "teams/05-architecture/harness"),
                str(REPO / "teams/08-monitoring/alarms")]

import yaml  # noqa: E402
from correctness.test_mixture_loader import Corpus  # noqa: E402  (Team 06's synthetic shard-v1 corpus)
from week2 import mixture_source  # noqa: E402
from alarms import AlarmMonitor  # noqa: E402

SPLIT = REPO / "teams/02-data-b/mix/indic_share_v2.csv"
CAPS = REPO / "teams/02-data-b/supply/source_list_v1_caps_10t.csv"
WEIGHTS = REPO / "teams/06-performance/configs/mixture/weights_equal.yaml"
OTHER = {"code-go": ("code", "go"), "cadj-commits": ("code-adjacent", "code"), "en-web": ("english", "en"),
         "math-web": ("math", "en"), "sci-pdf": ("science", "en")}


def corpus_packs(indic_docs, other_docs):
    """{pack: (lane, language, [docs])}: the split's Indic packs, docs in proportion to the caps file's tokens."""
    with CAPS.open(newline="") as f:
        supply = {r["pack_id"]: float(r["unique_tokens_to_shard_b"] or 0) for r in csv.DictReader(f)}
    with SPLIT.open(newline="") as f:
        split = [(r["lang"], r["packs"].split()) for r in csv.DictReader(f)]
    indic = {pk: lang for lang, packs in split for pk in packs}
    missing = sorted(pk for pk in indic if supply.get(pk, 0) <= 0)
    if missing:
        raise SystemExit(f"no caps-file tokens for {missing}")
    total = sum(supply[pk] for pk in indic)
    packs = {pk: ("indic", lang, [max(1, round(indic_docs * supply[pk] / total))]) for pk, lang in indic.items()}
    packs.update({pk: (lane, lang, [other_docs]) for pk, (lane, lang) in OTHER.items()})
    return packs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", required=True, help="an empty folder for the synthetic shards and the config")
    ap.add_argument("--batches", type=int, default=200)
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=1024)
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    work = Path(a.work)
    corpus = Corpus(work / "shards", packs=corpus_packs(2400, 300), max_len=50)
    cfg = corpus.config(rows=a.rows, seq_len=a.seq_len)
    cfg["weights"] = yaml.safe_load(WEIGHTS.read_text())
    cfg["weights"]["always_on"][0]["split_csv"] = str(SPLIT)
    (work / "config.json").write_text(json.dumps(cfg, indent=1))
    loader = mixture_source.load_loader(work / "config.json")
    translated = sum(w for p, w in loader.weights.items() if p.endswith("-sangraha-s"))
    indic = sum(w for p, w in loader.weights.items() if loader.tables[p].lane == "indic")
    print(f"loader weights: Indic {indic * 100:.3f}%, of it the sangraha-s packs {translated * 100:.3f} points")
    t1 = time.perf_counter()
    stream, mon = mixture_source.MixtureStream(loader, a.rows, a.seq_len), AlarmMonitor()
    shares, native, pages = [], [], []
    for step in range(1, a.batches + 1):
        stream.next("cpu")
        row = stream.composition_row()
        shares.append(row["indic_share"])
        native.append(row["lane_share_tokens"].get("indic", 0.0))
        pages += [x for x in mon.step(step, **row) if x["rule"] == "indic_share"]
    t2 = time.perf_counter()
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    print(f"{a.batches} batches of {a.rows} x {a.seq_len}: indic_share mean {mean(shares) * 100:.3f}% "
          f"(min {min(shares) * 100:.3f}%, max {max(shares) * 100:.3f}%); native part mean {mean(native) * 100:.3f}%")
    for p in pages:
        print(json.dumps({k: p[k] for k in ("step", "rule", "severity", "value", "detail")}))
    print(f"indic_share pages: {len(pages)}")
    print(f"time: corpus and loader {t1 - t0:.2f} s; {a.batches} batches with composition and alarm {t2 - t1:.2f} s")


if __name__ == "__main__":
    main()
