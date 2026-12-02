"""TST ("Secret Sauce"), TSAI's 21 Nov recipe: bag training for the first part of the run. UNCONFIRMED ON KE2.

TSAI's definition: for the first 30% of steps only, position j's input is the plain mean (fp32) of the token
embeddings [s*j, s*j + s), plus the normal position for index j; position j predicts the next bag, tokens
[s*(j+1), s*(j+1) + s), from one log-softmax shared across the s targets; loss_j = sum_i w_i * (-log p(target_i)),
with power weights w_i = (1/i) / H_s (s = 6: 0.408, 0.204, 0.136, 0.102, 0.082, 0.068). No change to the optimizer
or the learning-rate schedule. Evidence (TSAI): dense only, one seed, +0.004 bpb at equal compute; zero gain on
KE2 at s = 4, 8, 16. Keep it labelled "unconfirmed on KE2".

The paper's form (Peng, Gigant, Quesnelle, arXiv 2605.06546; the #1089 screen) differs in two settings, both off by
default:
  run.tst_weights: plain    a plain average over the bag's s targets (w_i = 1/s) instead of the power weights;
  run.tst_more_rows: true   each TST step reads tst_bag batches (tst_bag x the rows), so a TST step does the same
                            compute as a normal step and sees tst_bag x the text. Without it a TST step sees the
                            normal batch at about 1/s of the compute (TSAI's form).

Positions: the lab model has no added position embedding; attention applies RoPE by sequence index, so bag j sits
at position j (asked in G5, 21 Nov, not yet confirmed). Everything is batched tensor work: no Python loop over
tokens, bags or experts.
"""

from __future__ import annotations
import torch
from torch.nn import functional as F


def power_weights(s):
    w = torch.tensor([1.0 / i for i in range(1, s + 1)])
    return w / w.sum()


WEIGHT_KINDS = ("power", "plain")
_weights = "power"


def set_weights(kind):
    """The bag weights tst_loss uses from now on: run.tst_weights, power (TSAI, the default) or plain (the paper)."""
    global _weights
    if kind not in WEIGHT_KINDS:
        raise ValueError(f"run.tst_weights must be one of {WEIGHT_KINDS}, got {kind!r}")
    _weights = kind


def bag_weights(s, kind=None):
    """Weights over a bag's s targets, summing to 1: power (1/i, normalised) or plain (1/s each)."""
    kind = kind or _weights
    if kind not in WEIGHT_KINDS:
        raise ValueError(f"run.tst_weights must be one of {WEIGHT_KINDS}, got {kind!r}")
    return power_weights(s) if kind == "power" else torch.full((s,), 1.0 / s)


def step_batch(stream, device, run, tst_on):
    """The step's batch: the stream's next batch, or with run.tst_more_rows in the TST phase, tst_bag batches joined
    row-wise (each field concatenated on dim 0), so the step's bag positions equal a normal step's token positions."""
    if not (tst_on and run.get("tst_more_rows")):
        return stream.next(device)
    parts = [stream.next(device) for _ in range(run["tst_bag"])]
    return tuple(torch.cat(fields, 0) for fields in zip(*parts))


def active(step, total, run):
    """TST runs on 1-based steps 1 .. round(tst_frac * total) when run.tst is on; normal training after."""
    return bool(run.get("tst")) and step <= round(run["tst_frac"] * total)


def bag_count(seq_len, s):
    """Bags whose next bag is complete inside the window: bag j needs inputs [s*j, s*j + s) and targets up to
    y[s*j + 2s - 2], so j < (seq_len - s + 1) / s."""
    return max(0, (seq_len - s + 1) // s)


def tst_batch(x, y, s):
    """Bag inputs, bag validity and next-bag targets for one batch.

    y[t] is the target of x[t] (x[t + 1], or -100 where not scored). The next bag's tokens x[s(j+1) + i - 1],
    i = 1..s, are y[s(j+1) + i - 2], so the targets are y[:, s - 1 : s - 1 + s*n] in rows of s.
    """
    n = bag_count(x.shape[1], s)
    inputs = x[:, : s * n]
    targets = y[:, s - 1 : s - 1 + s * n].reshape(x.shape[0], n, s)
    valid = (y[:, : s * n] != -100).reshape(x.shape[0], n, s).any(-1)
    return inputs, valid & (targets != -100).any(-1), targets


def scored_bags(y, s):
    """How many bag positions score at least one target: the normaliser, like the token count in normal training."""
    _, valid, _ = tst_batch(torch.zeros_like(y), y, s)
    return int(valid.sum())


def tst_loss(model, x, y, s, weights=None):
    """Sum over scored bags of the weighted next-bag NLL (one log-softmax per bag); `weights`: power or plain
    (default: set_weights, run.tst_weights)."""
    inputs, valid, targets = tst_batch(x, y, s)
    b, n = valid.shape
    emb = model.embedding(inputs)
    h = emb.float().reshape(b, n, s, -1).mean(2).to(emb.dtype)
    # The model's own stack on recipe-supplied embeddings (#717's hook), so TST follows any change to it.
    h = model.hidden_from_embeddings(h, valid)
    logp = F.log_softmax(model.head(h[valid]).float(), dim=-1)
    t = targets[valid]
    keep = t != -100
    nll = -logp.gather(1, t.clamp_min(0)) * keep
    return (nll * bag_weights(s, weights).to(nll.device)).sum()
