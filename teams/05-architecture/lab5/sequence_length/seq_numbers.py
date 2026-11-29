"""Recompute every number the T2 note quotes (#891), from the committed sample-v0 length table (#825).

Source: teams/05-architecture/results/context_length/document_lengths.csv, written by
harness/context_length_profile.py over the 41 approved sample-v0 shards (#825). Nothing here is estimated: each line
is arithmetic on that table, printed with the formula.

    python teams/05-architecture/lab5/sequence_length/seq_numbers.py
"""
import csv
from pathlib import Path

TABLE = Path(__file__).resolve().parents[2] / "results" / "context_length" / "document_lengths.csv"


def load(path=TABLE):
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows[(r["source"], int(r["window"]))] = {k: (v if k == "source" else int(v)) for k, v in r.items()}
    return rows


def numbers(rows):
    a2, a4 = rows[("sample-v0 all", 2048)], rows[("sample-v0 all", 4096)]
    sci2, sci4 = rows[("sample-v0 sci", 2048)], rows[("sample-v0 sci", 4096)]
    content, docs = a2["content_tokens"], a2["documents"]
    out = {
        "padded positions per pass, 2,048 (today's loader)": a2["padded_positions_one_pass"],
        "padded positions per pass, 4,096 (today's loader)": a4["padded_positions_one_pass"],
        "4,096 against 2,048, positions": a4["padded_positions_one_pass"] / a2["padded_positions_one_pass"],
        "4,096 against 2,048, dense attention pairs (positions x window)":
            (a4["padded_positions_one_pass"] * 4096) / (a2["padded_positions_one_pass"] * 2048),
        "fill today, 2,048 (content / padded positions)": content / a2["padded_positions_one_pass"],
        "packed positions per pass (content + one EOS per document)": content + docs,
        "share of content tokens past the first 2,048 of their document": a2["tokens_past_window"] / content,
        "share past 4,096": a4["tokens_past_window"] / content,
        "science, share past 2,048": sci2["tokens_past_window"] / sci2["content_tokens"],
        "science, share past 4,096": sci4["tokens_past_window"] / sci4["content_tokens"],
    }
    return out


def main():
    for k, v in numbers(load()).items():
        print(f"{k}: {v:,.4f}" if isinstance(v, float) else f"{k}: {v:,}")


if __name__ == "__main__":
    main()
