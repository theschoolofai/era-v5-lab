"""Generation failure diagnostics that need only the decoded text (no model, no tokenizer, no torch).

tail_repetition_loop  is the tail of a generation a degenerate repetition loop?
loop_summary          rep_loop_rate and the loop share of invalid / budget-hit generations, for an evaluator summary

Why: `hit_budget` says a generation ran out of tokens, not why. On saved Qwen3-8B surrogate SFT generations (two seeds,
110 prompts per arm) 34 of 76 invalid `dtm` generations ended in a loop against 4 of 58 for tuned `full_lo`, so a
budget-hit rate alone read loops as "long reasoning". Called by the evaluators after decoding, never in training.
"""
from __future__ import annotations

from collections import Counter


def tail_repetition_loop(text: str, tail_words: int = 200, ngram: int = 6, min_repeats: int = 4,
                         min_unique_ratio: float = 0.5) -> dict:
    """Word n-gram statistics of the last `tail_words` whitespace-separated words of `text`.

    is_loop          some n-gram occurs >= min_repeats times, or unique n-grams / all n-grams < min_unique_ratio
    max_ngram_count  count of the most frequent n-gram (0 when the tail has fewer than `ngram` words)
    unique_ratio     distinct n-grams / n-grams in the tail (1.0 = nothing repeats; 1.0 when there are none)
    """
    if tail_words < 1 or ngram < 1:
        raise ValueError("tail_words and ngram must be at least 1")
    words = text.rsplit(None, tail_words)[-tail_words:]  # == text.split()[-tail_words:], without splitting the head
    n = len(words) - ngram + 1
    if n <= 0:
        return {"is_loop": False, "max_ngram_count": 0, "unique_ratio": 1.0}
    counts = Counter(zip(*(words[i:] for i in range(ngram))))
    top = max(counts.values())
    ratio = len(counts) / n
    return {"is_loop": top >= min_repeats or ratio < min_unique_ratio, "max_ngram_count": top,
            "unique_ratio": round(ratio, 4)}


def loop_summary(records: list[dict]) -> dict:
    """From records that carry `rep_loop`, `valid` and `hit_budget`: the loop rate over all records and the loop share
    of the invalid and of the budget-hit ones (None when there are none)."""
    def share(rows):
        return round(sum(bool(r["rep_loop"]) for r in rows) / len(rows), 4) if rows else None

    return {"rep_loop_rate": share(records), "rep_loop_of_invalid": share([r for r in records if not r["valid"]]),
            "rep_loop_of_hit_budget": share([r for r in records if r["hit_budget"]])}
