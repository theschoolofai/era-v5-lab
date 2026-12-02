"""The arms of design task 4. Every arm except ``base`` differs from it in exactly one field."""

from __future__ import annotations

from dataclasses import dataclass

MTP_DEPTHS = 2       # the shared MTP block predicts t+2 and t+3 (Task 7)
MTP_WEIGHT = 0.3     # total weight of the MTP loss, split equally over the depths


@dataclass(frozen=True)
class Arm:
    name: str
    tok_dropout: float = 0.05        # KASHead's row dropout on tok_u ("vocabulary dropout"); 0.05 is today's default
    ngram_n: int | None = None       # n-gram input memory of order n (Task 5)
    layer_attn: bool = False         # attention across earlier layers' outputs (Task 6)
    shared_mtp: bool = False         # shared MTP block, MTP_DEPTHS depths, MTP_WEIGHT (Task 7)


ARMS = {a.name: a for a in (
    Arm("base"),
    Arm("drop00", tok_dropout=0.0),
    Arm("drop10", tok_dropout=0.10),
    Arm("drop20", tok_dropout=0.20),
    Arm("ngram2", ngram_n=2),
    Arm("ngram3", ngram_n=3),
    Arm("ngram4", ngram_n=4),
    Arm("layerattn", layer_attn=True),
    Arm("mtp", shared_mtp=True),
)}
