"""Recompute every number the T2 note quotes (#891), from the committed sample-v0 length table (#825).

Source: teams/05-architecture/results/context_length/document_lengths.csv, written by
harness/context_length_profile.py over the 41 approved sample-v0 shards (#825). Nothing in numbers() is estimated:
each line is arithmetic on that table, printed with the formula.

cost() is the one estimate: training compute per token at a sequence length L, from the model's shape
(6 x active parameters, plus attention, 3 x layers x 4 x L x attention width; the attention term halved if the kernel
skips the masked half). It predicts how much slower a token is at 4,096 than at 2,048 (the speed check, D15).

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


# name: (active parameters per token, layers, attention width = query heads x head dim, source)
MODELS = {
    "design A1 (#906)": (2.55e9, 32, 24 * 128, "#906 docs/model_designs_v1.md: d=3072, L=32, GQA 24/4, head dim 128"),
    "dry run 2's model (176.4M)": (44.2e6, 8, 8 * 64, "configs/arms/t2.yaml (8 layers, 8 heads, width 512); 44.2M per token: #893 note"),
}


def cost(active, layers, width, seq_len, skip_masked_half=False):
    """Training FLOPs per token: weights (6 x active) plus attention (3 x layers x 4 x L x width, halved if skipped)."""
    attention = 3 * layers * 4 * seq_len * width * (0.5 if skip_masked_half else 1.0)
    return 6 * active + attention


def slowdown(active, layers, width, short=2048, long=4096):
    """How much more compute a token takes at `long` than at `short`: (low, high), low if the kernel skips the masked half."""
    lo = cost(active, layers, width, long, True) / cost(active, layers, width, short, True) - 1
    hi = cost(active, layers, width, long) / cost(active, layers, width, short) - 1
    return lo, hi


def main():
    for k, v in numbers(load()).items():
        print(f"{k}: {v:,.4f}" if isinstance(v, float) else f"{k}: {v:,}")
    print("estimate: compute per token at 4,096 against 2,048 (6 x active + 3 x layers x 4 x L x width)")
    for name, (active, layers, width, src) in MODELS.items():
        lo, hi = slowdown(active, layers, width)
        print(f"  {name}: +{lo:.1%} to +{hi:.1%} (source: {src})")


if __name__ == "__main__":
    main()
