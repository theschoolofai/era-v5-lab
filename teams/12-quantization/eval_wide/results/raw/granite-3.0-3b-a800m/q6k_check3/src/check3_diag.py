#!/usr/bin/env python3
"""Per-position diagnostic of check 3 of test_llamacpp_lm.py (prefix cache against scoring from scratch).

    python check3_diag.py <model.gguf> --format Q6_K --out <dir> [--n-gpu-layers -1] [--tag gpu]

It runs the SAME calls as the guard's check 3 (LlamaCppLM(n_ctx=512), the guard's four requests, one
loglikelihood() call for the cached pass, one request at a time after llm.reset() for the fresh pass), but wraps the
cache routine to keep every logit row each scoring call used. The guard's number is the largest, over the four
requests, of |score with cache - score from scratch|, where a score is the sum of the continuation tokens'
log-probabilities. This script reports that number again, then splits it into the per-position values behind it.

Item-free: the prompt is the guard's own easy prompt (it is in test_llamacpp_lm.py); the files written hold only
token ids and numbers, no text. Needs no dataset and no network.

Writes, per run:
  check3_positions_<format>_<tag>.csv   one row per scored position of every request
  check3_requests_<format>_<tag>.csv    one row per request (the guard's per-request quantity)
  check3_diag_<format>_<tag>.json       worst request, worst position, the noise floor of repeated passes
"""
from __future__ import annotations

import argparse, csv, json, os, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llamacpp_lm import LlamaCppLM  # noqa: E402

PROMPT = "Question: Which gas do plants absorb from the air to make food?\nAnswer:"
CHOICES = (" Carbon dioxide", " Oxygen", " Nitrogen", " Helium")   # the guard's check 3 and 4 requests, in its order
GUARD_N_CTX = 512


class _Req:
    def __init__(self, *args):
        self.args = args


def logsoftmax(rows: np.ndarray) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.float64)
    return rows - np.logaddexp.reduce(rows, axis=1, keepdims=True)


def prefix_kept(llm, tokens) -> int:
    """How many leading rows _eval_reuse_prefix keeps for `tokens` (same rule as llamacpp_lm.py), read BEFORE it runs."""
    keep = 0
    for a, b in zip(llm.input_ids[: llm.n_tokens], tokens):
        if a != b:
            break
        keep += 1
    return min(keep, len(tokens) - 1)


class Recorder:
    """Wraps lm._eval_reuse_prefix so that each scoring call leaves (tokens, rows kept from before, log-softmax rows)."""

    def __init__(self, lm):
        self.lm, self.calls, self._orig = lm, [], lm._eval_reuse_prefix
        lm._eval_reuse_prefix = self._wrapped

    def _wrapped(self, tokens):
        keep = prefix_kept(self.lm.llm, tokens)
        self._orig(tokens)
        self.calls.append({"tokens": list(tokens), "keep": keep,
                           "logsm": logsoftmax(self.lm.llm.scores[: len(tokens)])})

    def take(self):
        calls, self.calls = self.calls, []
        return calls


def cached_pass(lm, rec, reqs):
    lm.llm.reset()
    res = lm.loglikelihood(reqs, disable_tqdm=True)
    return res, rec.take()


def fresh_pass(lm, rec, reqs):
    res, calls = [], []
    for r in reqs:
        lm.llm.reset()
        res.append(lm.loglikelihood([r], disable_tqdm=True)[0])
        calls.extend(rec.take())
    return res, calls


def per_request(lm, reqs, res_cached, calls_cached):
    """Map the cached pass's calls (in scoring order) back to request ids; the order is the one loglikelihood() uses."""
    pairs = [lm._encode_pair(*r.args) for r in reqs]
    order = sorted(range(len(pairs)), key=lambda i: pairs[i][0])
    assert len(order) == len(calls_cached), (order, len(calls_cached))
    out = {}
    for rank, i in enumerate(order):
        ctx, cont = pairs[i]
        assert calls_cached[rank]["tokens"] == (ctx + cont)[-lm.n_ctx:], f"request {i}: recorded tokens differ"
        out[i] = {"rank": rank, "n_cont": len(cont), "tokens": calls_cached[rank]["tokens"]}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--format", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-gpu-layers", type=int, default=-1)
    ap.add_argument("--tag", default="gpu")
    ap.add_argument("--n-ctx", type=int, default=GUARD_N_CTX)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    lm = LlamaCppLM(a.gguf, n_ctx=a.n_ctx, n_gpu_layers=a.n_gpu_layers)
    rec = Recorder(lm)
    reqs = [_Req(PROMPT, c) for c in CHOICES]
    pairs = [lm._encode_pair(*r.args) for r in reqs]

    # the guard's check 3, then the same two passes again: the noise floor of repeating a pass unchanged
    cached, cc = cached_pass(lm, rec, reqs)
    fresh, fc = fresh_pass(lm, rec, reqs)
    cached2, cc2 = cached_pass(lm, rec, reqs)
    fresh2, fc2 = fresh_pass(lm, rec, reqs)

    sums = lambda res: [r[0] for r in res]
    diff = lambda x, y: [abs(p - q) for p, q in zip(sums(x), sums(y))]
    d_cf, d_ff, d_cc = diff(cached, fresh), diff(fresh, fresh2), diff(cached, cached2)
    worst = max(d_cf)   # == the guard's "cache max diff" (same quantity, same calls)

    meta = per_request(lm, reqs, cached, cc)
    order_rank = {i: meta[i]["rank"] for i in meta}
    fresh_by_req = {i: fc[i] for i in range(len(reqs))}   # one call per request, in request order
    fresh2_by_req = {i: fc2[i] for i in range(len(reqs))}
    cached_by_req = {i: cc[meta[i]["rank"]] for i in meta}
    cached2_by_req = {i: cc2[meta[i]["rank"]] for i in meta}

    pos_rows, req_rows = [], []
    for i in range(len(reqs)):
        tokens = cached_by_req[i]["tokens"]
        for name, c in (("fresh", fresh_by_req[i]), ("cached2", cached2_by_req[i]), ("fresh2", fresh2_by_req[i])):
            assert c["tokens"] == tokens, f"request {i}: {name} pass saw other tokens"
        L, n_cont = len(tokens), meta[i]["n_cont"]
        start = L - n_cont                       # first continuation token; row p predicts token p+1
        keep = cached_by_req[i]["keep"]
        C, F = cached_by_req[i]["logsm"], fresh_by_req[i]["logsm"]
        C2, F2 = cached2_by_req[i]["logsm"], fresh2_by_req[i]["logsm"]
        for p in range(L - 1):
            t = tokens[p + 1]
            lc, lf, lc2, lf2 = C[p, t], F[p, t], C2[p, t], F2[p, t]
            pos_rows.append({
                "format": a.format, "mode": a.tag, "prompt_id": i, "scoring_rank": order_rank[i], "position": p,
                "token_id": t, "role": "continuation" if p + 1 >= start else "context",
                "cont_index": (p + 1 - start) if p + 1 >= start else "",
                "row_reused_in_cached_pass": int(p < keep),
                "logprob_cached": round(float(lc), 6), "logprob_fresh": round(float(lf), 6),
                "abs_diff": round(float(abs(lc - lf)), 6),
                "row_max_abs_diff_all_vocab": round(float(np.abs(C[p] - F[p]).max()), 6),
                "top1_same": int(C[p].argmax() == F[p].argmax()),
                "abs_diff_fresh_vs_fresh_repeat": round(float(abs(lf - lf2)), 6),
                "abs_diff_cached_vs_cached_repeat": round(float(abs(lc - lc2)), 6)})
        cont_rows = [r for r in pos_rows if r["prompt_id"] == i and r["role"] == "continuation"]
        req_rows.append({
            "format": a.format, "mode": a.tag, "prompt_id": i, "scoring_rank": order_rank[i], "n_tokens": L,
            "n_cont_tokens": n_cont, "rows_reused_in_cached_pass": keep,
            "score_cached": round(cached[i][0], 6), "score_fresh": round(fresh[i][0], 6),
            "abs_diff_check3_quantity": round(d_cf[i], 6),
            "max_position_abs_diff_in_continuation": max(r["abs_diff"] for r in cont_rows),
            "abs_diff_fresh_vs_fresh_repeat": round(d_ff[i], 6), "abs_diff_cached_vs_cached_repeat": round(d_cc[i], 6)})

    stem = f"{a.format}_{a.tag}"
    with open(out / f"check3_positions_{stem}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pos_rows[0])); w.writeheader(); w.writerows(pos_rows)
    with open(out / f"check3_requests_{stem}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(req_rows[0])); w.writeheader(); w.writerows(req_rows)

    worst_req = max(range(len(reqs)), key=lambda i: d_cf[i])
    cont_of_worst = [r for r in pos_rows if r["prompt_id"] == worst_req and r["role"] == "continuation"]
    worst_pos = max(cont_of_worst, key=lambda r: r["abs_diff"])
    all_cont = [r for r in pos_rows if r["role"] == "continuation"]
    ctx_rows = [r for r in pos_rows if r["role"] == "context"]
    summary = {
        "format": a.format, "mode": a.tag, "gguf": os.path.basename(a.gguf), "n_gpu_layers": a.n_gpu_layers, "n_ctx": a.n_ctx,
        "check3_value_reproduced": round(worst, 6),
        "worst_prompt_id": worst_req, "worst_prompt_scoring_rank": order_rank[worst_req],
        "worst_prompt_n_cont_tokens": meta[worst_req]["n_cont"],
        "worst_prompt_per_token": [{"cont_index": r["cont_index"], "position": r["position"], "token_id": r["token_id"],
                                    "logprob_cached": r["logprob_cached"], "logprob_fresh": r["logprob_fresh"],
                                    "abs_diff": r["abs_diff"]} for r in cont_of_worst],
        "worst_position_in_worst_prompt": {"position": worst_pos["position"], "token_id": worst_pos["token_id"],
                                           "cont_index": worst_pos["cont_index"], "abs_diff": worst_pos["abs_diff"]},
        "per_prompt_check3_quantity": [round(x, 6) for x in d_cf],
        "max_continuation_position_abs_diff_any_prompt": max(r["abs_diff"] for r in all_cont),
        "max_context_position_abs_diff_any_prompt": max((r["abs_diff"] for r in ctx_rows), default=0.0),
        "max_row_abs_diff_all_vocab_any_position": max(r["row_max_abs_diff_all_vocab"] for r in pos_rows),
        "noise_floor": {"max_fresh_vs_fresh_repeat": round(max(d_ff), 6), "max_cached_vs_cached_repeat": round(max(d_cc), 6)},
        "scores": {"cached": [round(x, 4) for x in sums(cached)], "fresh": [round(x, 4) for x in sums(fresh)]},
    }
    json.dump(summary, open(out / f"check3_diag_{stem}.json", "w"), indent=1)
    print(f"{a.format} [{a.tag}] check 3 quantity reproduced: {worst:.4f} (prompt {worst_req}, worst position "
          f"{worst_pos['position']} diff {worst_pos['abs_diff']}); noise floor fresh/fresh {max(d_ff):.4f}, "
          f"cached/cached {max(d_cc):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
