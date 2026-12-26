"""An id whose bytes repeat a lower id's counts as that first id (#2055, TSAI's ruling of 17 Dec).

The final dictionary has 85,488 such ids. Its duplicate_rows.tsv lists each with its first id, and its encoder writes the
repeated one (Team 1's audit, "Duplicate rows"). The KAS head gives a repeated id no logit. The trainer and evaluate() map
the ids they use; code that computes its own loss on encoder ids maps them first, with these functions:

    first = read_first_ids("duplicate_rows.tsv", vocab_size)     # or Artifacts(...).first_ids: the same array
    ids = to_first_ids(ids, first)                               # a list, a numpy array or a tensor

Torch is not needed for a list or an array.
"""
import numpy as np


def first_ids(rows, lengths):
    """[V] int64: for every id, the first id whose row has the same bytes; None when no row repeats an earlier one.
    rows [V, P] uint8 and lengths [V] are a byte table's. Bytes past a row's length are ignored."""
    lengths = np.asarray(lengths, dtype=np.int64)
    rows = np.asarray(rows, dtype=np.uint8)
    size = lengths.astype("<i4").view(np.uint8).reshape(-1, 4)
    keys = np.concatenate([rows * (np.arange(rows.shape[1]) < lengths[:, None]), size], axis=1)
    _, index, inverse = np.unique(keys.view(np.dtype((np.void, keys.shape[1]))).ravel(),
                                  return_index=True, return_inverse=True)
    first = index[inverse].astype(np.int64)
    return None if np.array_equal(first, np.arange(len(first))) else first


def read_first_ids(duplicate_rows, vocab_size):
    """The same array from a dictionary's duplicate_rows.tsv alone, for a reader that has no byte table.
    Artifacts checks the file against the table's bytes; this checks only that its pairs fit together."""
    from .artifacts import read_duplicate_rows

    first = np.arange(vocab_size, dtype=np.int64)
    pairs = read_duplicate_rows(duplicate_rows)
    for later, earlier in pairs:
        if not 0 <= earlier < later < vocab_size or first[later] != later or first[earlier] != earlier:
            raise ValueError(f"{duplicate_rows}: id {later} with first id {earlier} is not a new id below {vocab_size} "
                             "after a first id")
        first[later] = earlier
    return first if pairs else None


def to_first_ids(ids, first):
    """ids with each repeated id written as its first id. A negative id (an ignored target, -100) stays, ids already
    mapped do not change, and the type that came in goes out. first None (no repeated row) returns ids unchanged."""
    if first is None:
        return ids
    if hasattr(ids, "clamp_min"):                   # a torch tensor
        import torch

        table = torch.as_tensor(first, device=ids.device)
        return torch.where(ids >= 0, table[ids.clamp_min(0).long()], ids).to(ids.dtype)
    values = np.asarray(ids) if isinstance(ids, np.ndarray) else np.asarray(ids, dtype=np.int64)
    out = np.where(values >= 0, np.asarray(first)[np.maximum(values, 0)], values).astype(values.dtype)
    return out if isinstance(ids, np.ndarray) else out.tolist()
