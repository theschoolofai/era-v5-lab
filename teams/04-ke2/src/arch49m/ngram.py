"""n-gram memory on the input side (design task 4, arms ngram2 / ngram3 / ngram4).

Each position t looks up the hashed n-gram of ids t-n+1 .. t in a table and adds a projection of it to the token
embedding before block 0. The projection starts at zero, so at step 0 the arm is exactly base; the table and the
projection are 2D, so Muon trains them (the optimizer is chosen by tensor shape). Every order uses the same table
size, so the three arms have the same parameter count and differ only in n.

Positions whose window would start before the row (t < n-1) or reach back into another document of a packed row get
exactly zero. The hash reduces modulo the bucket count at every step: a plain product of four p1536 ids (up to 131,071)
would overflow int64.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

BUCKETS = 65_536
DIM = 64
MULT = 1_000_003


def ngram_bucket(ids: torch.Tensor, n: int, buckets: int = BUCKETS) -> torch.Tensor:
    """[B, T] bucket of the n-gram ending at each position (positions t < n-1 hash a zero-padded window)."""
    ids = ids.long()
    h = torch.zeros_like(ids)
    for back in range(n - 1, -1, -1):                       # oldest id first
        shifted = F.pad(ids, (back, 0))[:, : ids.shape[1]]
        h = (h * MULT + shifted + 1) % buckets
    return h


def ngram_valid(ids: torch.Tensor, n: int, segments=None) -> torch.Tensor:
    """[B, T] bool: the window t-n+1 .. t lies inside the row and inside one document."""
    t = torch.arange(ids.shape[1], device=ids.device)
    ok = (t >= n - 1).expand_as(ids)
    if segments is not None:
        doc = segments[0]
        start = F.pad(doc, (n - 1, 0), value=-1)[:, : doc.shape[1]]   # doc id at t-n+1 (documents are contiguous)
        ok = ok & (start == doc)
    return ok


class NgramMemory(nn.Module):
    def __init__(self, n: int, width: int, buckets: int = BUCKETS, dim: int = DIM):
        super().__init__()
        self.n, self.buckets = n, buckets
        self.table = nn.Parameter(torch.randn(buckets, dim) * dim ** -0.5)
        self.proj = nn.Linear(dim, width, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, ids: torch.Tensor, segments=None) -> torch.Tensor:
        e = F.embedding(ngram_bucket(ids, self.n, self.buckets), self.table)
        out = self.proj(e)
        return out * ngram_valid(ids, self.n, segments).unsqueeze(-1).to(out.dtype)
