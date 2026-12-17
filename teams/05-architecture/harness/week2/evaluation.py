"""Heldout sum-of-loss / sum-of-raw-bytes scorer, never batch-mean BPB."""

import math
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .repeated_ids import to_first_ids


# Bound the dense vocabulary projection and FP32 cross-entropy workspace.
# The eval token budget is a required caller input (TSAI 6 Dec stage-value rule):
# pass max_batch_tokens= into evaluate(); there is no module default.
# Positions per head call when the caller gives no head_chunk: sized for the 131,072-id vocabulary. The trainer
# passes its run.head_chunk (train_week2.head_chunk_size), which shrinks with the vocabulary, so a held-out pass at
# the final dictionary's 1,287,967 ids holds no more score memory than a training step does.
EVAL_HEAD_TOKENS = 512


class NonfiniteHeldoutError(ValueError):
    """#1916: a held-out token's NLL is not finite. The trainer holds it like a NaN in training."""


# Keep per-token losses so evaluation can normalize by bytes after summing.
def token_nll(logits, targets):
    return F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape(targets.shape)


def _as_first_ids(model, *ids):
    """The ids with each repeated id as its first id (#2055): the KAS head gives a repeated id no logit. Every caller of
    evaluate() is covered here, whatever wrote its ids; the bytes, and so val/bpb's denominator, do not change."""
    first = getattr(getattr(model, "head", None), "first_ids", None)
    return [to_first_ids(i, first) for i in ids]


def _length_batches(windows, max_batch_tokens):
    if max_batch_tokens <= 0:
        raise ValueError("Evaluation token budget must be positive")
    indices = sorted(range(len(windows)), key=lambda i: len(windows[i][1]))
    batch = []
    for i in indices:
        width = len(windows[i][1])
        if width > max_batch_tokens:
            raise ValueError("Evaluation window exceeds token budget")
        # Widths are nondecreasing, so this bounds the padded batch as well.
        if batch and (len(batch) + 1) * width > max_batch_tokens:
            yield batch
            batch = []
        batch.append(i)
    if batch:
        yield batch


def _scored_batches(model, dataset, device, autocast_context, max_batch_tokens, head_chunk=EVAL_HEAD_TOKENS):
    for indices in _length_batches(dataset.windows, max_batch_tokens):
        rows = [dataset.windows[i] for i in indices]
        # Each row is an independent document window with right padding only.
        x = pad_sequence(
            [torch.tensor(row[0], dtype=torch.long) for row in rows],
            batch_first=True,
            padding_value=dataset.pad_id,
        ).to(device)
        y = pad_sequence(
            [torch.tensor(row[1], dtype=torch.long) for row in rows],
            batch_first=True,
            padding_value=-100,
        ).to(device)
        x, y = _as_first_ids(model, x, y)
        valid = y != -100
        with autocast_context():
            hidden = model.hidden(x, valid)[valid]
            targets = y[valid]
            nll = torch.cat(
                [
                    token_nll(model.head(h), t)
                    for h, t in zip(
                        hidden.split(head_chunk), targets.split(head_chunk)
                    )
                ]
            )
        if not torch.isfinite(nll).all():
            raise NonfiniteHeldoutError("Nonfinite heldout NLL")
        # One device transfer per batch. The packed loss vector follows row order.
        losses = nll.double().cpu().tolist()
        offset = 0
        for i, (_, targets, lengths) in zip(indices, rows):
            count = len(targets)
            yield i, math.fsum(losses[offset : offset + count]), sum(lengths), count
            offset += count


def _fixed_batches(model, dataset, batch_size, device, autocast_context):
    for start in range(0, len(dataset.windows), batch_size):
        indices = range(start, min(start + batch_size, len(dataset.windows)))
        x, y, lengths = dataset.batch(indices, device)
        x, y = _as_first_ids(model, x, y)
        with autocast_context():
            nll = token_nll(model(x, y != -100), y)
        if not torch.isfinite(nll).all():
            raise NonfiniteHeldoutError("Nonfinite heldout NLL")
        for i, row, targets, row_lengths in zip(indices, nll, y, lengths):
            valid = targets != -100
            yield i, math.fsum(row[valid].double().cpu().tolist()), int(
                row_lengths.sum()
            ), int(valid.sum())


@torch.no_grad()
def evaluate(
    model, dataset, batch_size, device, autocast_context, *, max_batch_tokens=None, head_chunk=None, on_batch=None
):
    """head_chunk: positions per head call (the trainer's run.head_chunk); None keeps EVAL_HEAD_TOKENS."""
    # on_batch: called with no arguments after each scored batch. The trainer re-arms its step watchdog there (#2051),
    # so the watchdog times one held-out batch, not the whole evaluation; None leaves the evaluation as it was.
    if head_chunk is not None and (not isinstance(head_chunk, int) or isinstance(head_chunk, bool) or head_chunk < 1):
        raise ValueError(f"head_chunk must be a positive number of positions, not {head_chunk!r}")
    training = model.training
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    values = []
    byte_count = 0
    token_count = 0
    by_slice = {}
    try:
        model.eval()
        rows = (
            _fixed_batches(model, dataset, batch_size, device, autocast_context)
            if max_batch_tokens is None
            else _scored_batches(
                model, dataset, device, autocast_context, max_batch_tokens,
                EVAL_HEAD_TOKENS if head_chunk is None else head_chunk,
            )
        )
        for i, nats, size, count in rows:
            values.append(nats)
            byte_count += size
            token_count += count
            name = dataset.window_slices[i]
            if name is not None:
                totals = by_slice.setdefault(
                    name, {'nats': [], 'bytes': 0, 'tokens': 0}
                )
                totals['nats'].append(nats)
                totals['bytes'] += size
                totals['tokens'] += count
            if on_batch is not None:
                on_batch()
        if byte_count != getattr(dataset, "encoded_bytes", dataset.raw_bytes):
            raise ValueError("Heldout denominator failed byte conservation")
        total = math.fsum(values)
        result = {
            "val/nll_nats": total,
            "val/utf8_bytes": dataset.raw_bytes,
            "val/scored_tokens": token_count,
            "val/bpb": total / math.log(2) / dataset.raw_bytes,
            "val/perplexity": math.exp(total / token_count),
        }
        if hasattr(dataset, "encoded_bytes"):
            result["val/encoded_utf8_bytes"] = byte_count
        if by_slice:
            from .scoring import group_metrics

            bpbs = {}
            for name, totals in sorted(by_slice.items()):
                if (
                    totals['bytes'] != getattr(
                        dataset, "slice_encoded_bytes", dataset.slice_raw_bytes
                    )[name]
                    or totals['bytes'] <= 0
                ):
                    raise ValueError('Slice byte conservation failed')
                nats = math.fsum(totals['nats'])
                original_size = dataset.slice_raw_bytes[name]
                bpbs[name] = nats / math.log(2) / original_size
                result.update(
                    {
                        f'val/slices/{name}/bpb': bpbs[name],
                        f'val/slices/{name}/nll_nats': nats,
                        f'val/slices/{name}/utf8_bytes': original_size,
                        f'val/slices/{name}/scored_tokens': totals['tokens'],
                    }
                )
            result.update(group_metrics(bpbs))
        return result
    finally:
        model.train(training)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
