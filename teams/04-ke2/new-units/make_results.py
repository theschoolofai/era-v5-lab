"""Turn the task 3 test outputs into the Markdown tables for plan_spelling_new_words.md.

Reads a folder (searched recursively) with the files written by the Kaggle/Colab notebook:
  t1_<run>.json   kas_new_units.py output (new units, per set, per number of examples)
  t2_<run>.json   kas_spell_ft.py output (spelling before/after the fine-tune)
  task3_manifest.json (optional)  the dense twin's bits per byte, tokens/s and peak memory

    python make_results.py <folder> [--out results.md]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(folder, prefix):
    out = {}
    for p in sorted(Path(folder).rglob(f"{prefix}_*.json")):
        out[p.stem[len(prefix) + 1:]] = json.loads(p.read_text(encoding="utf8"))
    return out


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}%"


def t1_tables(t1):
    lines = []
    if not t1:
        return ["No new-unit results yet."]
    sets = sorted({s for r in t1.values() for s in r["sets"]})
    lines += ["### New units from bytes: top-1 after N examples (share of units ranked first)", "",
              "| Checkpoint | " + " | ".join(f"{s} N=0/2/10" for s in sets) + " |",
              "|---|" + "---|" * len(sets)]
    for run, r in t1.items():
        cells = []
        for s in sets:
            b = r["sets"].get(s, {}).get("by_shots", {})
            cells.append("/".join(f"{b[n]['top1_pct']:.0f}" if n in b else "–" for n in ("0", "2", "10")))
        lines.append(f"| {run} | " + " | ".join(cells) + " |")
    lines += ["", "### All sets together: top-1 / top-10 and median rank after N examples", "",
              "| Checkpoint | N | top-1 | top-10 | top-100 | median rank (mean over sets) |", "|---|---|---|---|---|---|"]
    for run, r in t1.items():
        for n in ("0", "1", "2", "5", "10"):
            rows = [(v["n"], v["by_shots"][n]) for v in r["sets"].values() if n in v["by_shots"]]
            tot = sum(k for k, _ in rows)
            w = lambda key: sum(k * t[key] for k, t in rows) / tot
            med = sum(t["median_rank"] for _, t in rows) / len(rows)
            lines.append(f"| {run} | {n} | {w('top1_pct'):.1f}% | {w('top10_pct'):.1f}% | {w('top100_pct'):.1f}% | {med:,.0f} |")
    return lines


def t2_table(t2):
    if not t2:
        return ["No spelling results yet."]
    lines = ["### Spelling after a 1M-token fine-tune (500 unseen words; 200 seen)", "",
             "| Checkpoint | head | unseen exact before | unseen exact after | unseen letters after | seen exact after | fine-tune s |",
             "|---|---|---|---|---|---|---|"]
    for run, r in t2.items():
        b, a = r["before"]["unseen"], r["after"]
        lines.append(f"| {run} | {r.get('head_mode') or 'dense'} | {pct(b[0])} | {pct(a['unseen'][0])} | "
                     f"{pct(a['unseen'][1])} | {pct(a['seen'][0])} | {r.get('finetune_s', '–')} |")
    return lines


def run_table(folder):
    ms = sorted(Path(folder).rglob("task3_manifest.json"))
    if not ms:
        return []
    m = json.loads(ms[0].read_text(encoding="utf8"))
    s = m.get("A0d_summary") or {}
    b = {k: f"{v:.4f}" for k, v in s.get("bpb", {}).items()}
    num = lambda x, d: "–" if x is None else f"{x:,.{d}f}"
    return ["### Dense twin A0d (training)", "",
            "| bpb 10M | bpb 20M | bpb 30M | steps | tokens/s | peak GB | GPU | text sha256 |", "|---|---|---|---|---|---|---|---|",
            f"| {b.get('10M', '–')} | {b.get('20M', '–')} | {b.get('30M', '–')} | {s.get('steps_done', '–')} / "
            f"{s.get('steps_planned', '–')} | {num(s.get('tokens_per_second_median'), 0)} | {num(s.get('gpu_peak_gb'), 2)} | "
            f"{m.get('gpu', '–')} | {str(m.get('text_sha256', '–'))[:12]} |", ""]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--out")
    a = ap.parse_args()
    text = "\n".join(run_table(a.folder) + t1_tables(load(a.folder, "t1")) + [""] + t2_table(load(a.folder, "t2"))) + "\n"
    if a.out:
        Path(a.out).write_text(text, encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
