"""A stand-in for Team 06's mixture loader (#991) in the --loader-factory tests: same contract, same packed
[rows, 5, L] batch (input_ids, targets, byte_lengths, doc_ids, pos_ids), ids above the tiny model's vocabulary."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "simulation"))
from trainer.tiny import SyntheticLoader  # noqa: E402

VOCAB, L, ROWS = 131072, 24, 4


class PackedLoader(SyntheticLoader):
    def _global(self, p: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + p)
        ids = torch.randint(0, VOCAB, (self.global_batch, L + 1), generator=g)
        return torch.stack([ids[:, :-1], ids[:, 1:], torch.ones_like(ids[:, 1:]), torch.zeros_like(ids[:, 1:]),
                            torch.arange(L).expand(self.global_batch, L)], dim=1)


def factory(rank: int, world: int) -> PackedLoader:
    return PackedLoader(int(os.environ.get("PACKED_SEED", "7")), ROWS, rank, world)
