"""Design task 4 arms (Team 4, Lab 5 brief, 28 Nov): modules that are off unless an arm config names them.

* NGramMemory: a hashed table of the last n token ids, added to the input embedding (n = 2, 3, 4).
* DepthMix: the input of every block (and of the final norm) is a learned mix of the embedding output and all earlier
  blocks' outputs ("attention across earlier layers' outputs" in the brief's words), DenseFormer-style.

Both start as the identity, so a model with the key equals the baseline at initialisation; the only difference at
step 0 is the extra parameters. Nothing here changes the data order: no module draws random numbers in forward.
"""

from __future__ import annotations

import torch
from torch import nn

HASH_MULTIPLIER = 1_000_003
HASH_MODULUS = 2_147_483_647  # 2^31 - 1: a value below it times the multiplier fits in int64


def ngram_buckets(ids, n, buckets, doc_ids=None):
    """Bucket of the n-gram that ends at each position, and whether that n-gram is complete.

    ids: [B, T] integer token ids. doc_ids: [B, T] packed-row document ids, or None. A position whose window would
    start before the row, or whose window crosses a document boundary, is incomplete: bucket 0 and valid False.
    The hash is Horner's rule over the n ids (oldest first), modulo 2^31 - 1, then modulo `buckets`.
    """
    if n < 1:
        raise ValueError("n must be positive")
    _, t = ids.shape
    ids = ids.long()
    h = torch.zeros_like(ids)
    valid = torch.ones_like(ids, dtype=torch.bool)
    for back in range(n - 1, -1, -1):  # oldest token of the window first
        shifted = torch.full_like(ids, -1)
        if back < t:
            shifted[:, back:] = ids[:, : t - back]
        valid &= shifted >= 0
        if doc_ids is not None and back > 0:
            same = torch.zeros_like(valid)
            if back < t:
                same[:, back:] = doc_ids[:, back:] == doc_ids[:, : t - back]
            valid &= same
        h = (h * HASH_MULTIPLIER + shifted.clamp(min=0) + 1) % HASH_MODULUS
    return torch.where(valid, h % buckets, torch.zeros_like(h)), valid


class NGramMemory(nn.Module):
    """model.ngram_memory: {n, buckets, dim}. Adds proj(table[bucket(last n ids)]) to the token embedding."""

    def __init__(self, n, buckets, dim, width):
        super().__init__()
        if n < 2:
            raise ValueError("ngram_memory.n must be at least 2 (the 1-gram is the token embedding itself)")
        self.n = int(n)
        self.buckets = int(buckets)
        self.table = nn.Embedding(self.buckets, int(dim))
        nn.init.normal_(self.table.weight, std=0.02)
        self.proj = nn.Linear(int(dim), int(width), bias=False)
        nn.init.zeros_(self.proj.weight)  # identity at init: the arm starts where the baseline starts

    def forward(self, ids, doc_ids=None):
        bucket, valid = ngram_buckets(ids, self.n, self.buckets, doc_ids)
        out = self.proj(self.table(bucket))
        return out * valid.unsqueeze(-1).to(out.dtype)


class DepthMix(nn.Module):
    """model.cross_layer: dwa. Consumer i (block i for i = 1..L, the final norm for i = L + 1) reads a learned mix of
    outputs[0..i-1], where outputs[0] is the embedding output and outputs[j] is block j's output. Each consumer has
    its own 1D weight vector (AdamW by the shape rule), initialised to take only the latest output."""

    def __init__(self, n_layer):
        super().__init__()
        self.mix = nn.ParameterList()
        for i in range(1, int(n_layer) + 2):
            w = torch.zeros(i)
            w[-1] = 1.0
            self.mix.append(nn.Parameter(w))

    def forward(self, outputs, i):
        # The mix runs in fp32 outside autocast and returns in the inputs' dtype: under bf16 autocast an einsum would
        # turn the base's fp32 residual stream into bf16 (a precision confound, and no longer the identity at init).
        # 1.0 * x + 0.0 * y is exactly x, so the one-hot init stays the exact identity.
        x0 = outputs[0]
        with torch.autocast(device_type=x0.device.type, enabled=False):
            w = self.mix[i - 1].float()
            stacked = torch.stack([o.float() for o in outputs[:i]], 0)  # [i, B, T, width]
            mixed = (w.view(-1, 1, 1, 1) * stacked).sum(0)
        return mixed.to(x0.dtype)
