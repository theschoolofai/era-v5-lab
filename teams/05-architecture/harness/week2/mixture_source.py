"""Team 6's mixture loader (#991, `dataio.mixture`) as the G5 trainer's batch source.

The loader gives each step a batch of packed rows in #890's format; this adapter hands them to the trainer in the
same tuple `BatchStream.next()` gives for packed rows, so the training step is unchanged:
(input_ids, targets, byte_lengths, doc_ids, pos_ids), the first three int64 and the last two int32, all [rows, L].

Its state is the loader's own `state_dict()` (about 1 KB of JSON, the same on every data-parallel rank), saved in the
G5 checkpoint through `CheckpointProgress`, so a resume continues the same data stream. `next_batch_id()` is the
loader's, as Team 7's loader contract asks (#1002: the same id on every rank).
"""

from pathlib import Path
import sys

TEAM6 = Path(__file__).resolve().parents[3] / "06-performance"


def load_loader(config_path, dp_rank=0, dp_world=1):
    """Build Team 6's MixtureLoader from its config YAML (teams/06-performance/dataio/mixture)."""
    if str(TEAM6) not in sys.path:
        sys.path.insert(0, str(TEAM6))
    try:
        from dataio.mixture import MixtureLoader
    except ImportError as error:
        raise RuntimeError(
            "--mixture-config needs Team 6's loader (teams/06-performance/dataio/mixture, #991)"
        ) from error
    return MixtureLoader(str(config_path), dp_rank=dp_rank, dp_world=dp_world)


def split_fields(batch):
    """The five fields of a [rows, 5, L] batch, as Team 6's `fields()` names them (doc_ids, pos_ids as int32)."""
    import torch

    if batch.dim() != 3 or batch.shape[1] != 5:
        raise ValueError(f"mixture batch must be [rows, 5, L], got {list(batch.shape)}")
    x, y, lengths, doc_ids, pos_ids = (batch[:, i] for i in range(5))
    return x.long(), y.long(), lengths.long(), doc_ids.to(torch.int32), pos_ids.to(torch.int32)


class MixtureStream:
    """BatchStream's interface (next, state_dict, load_state_dict) over Team 6's loader."""

    def __init__(self, loader, rows, seq_len):
        self.loader = loader
        self.rows = rows
        self.seq_len = seq_len

    def next(self, device):
        batch = split_fields(self.loader.next())
        shape = tuple(batch[0].shape)
        if shape != (self.rows, self.seq_len):
            raise ValueError(
                f"mixture batch is {shape[0]} rows x {shape[1]} positions; the trainer expects "
                f"run.batch_size={self.rows} rows x model.block_size={self.seq_len} (set the loader's stage)"
            )
        return tuple(t.to(device) for t in batch)

    def state_dict(self):
        return self.loader.state_dict()

    def load_state_dict(self, state):
        self.loader.load_state_dict(state)

    def next_batch_id(self):
        return self.loader.next_batch_id()

    def add_skip(self, k):
        """Skip the next k batches (Team 7's Checkpointer calls this on restore after a loss-spike rollback)."""
        self.loader.add_skip(k)

    def identity(self):
        """What fixes the batches: the loader's config hash (seed, stages, weights, packing, ids)."""
        return getattr(self.loader, "config_sha256", None)
