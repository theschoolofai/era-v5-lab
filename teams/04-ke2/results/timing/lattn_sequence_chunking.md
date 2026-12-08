# Sequence-chunked layer-attention prototype

## Problem and hypothesis

The #1439 checkpoint comparison measures retained memory. It does not reduce
the temporary peak inside one `lattn_mix` call. That peak includes a stacked
`[batch, sequence, depth, width]` tensor, so at sequence length 8,192 it can
exhaust memory even when earlier blocks are recomputed.

The prototype calls the pinned layer-attention mix on contiguous sequence
chunks. The pinned mix normalizes and reduces over width and depth, not across
sequence positions, so each position has the same mathematical computation.
Chunking bounds the stack created by one call to
`[batch, chunk_size, depth, width]`. Inputs, final output, and other model
activations still span the full sequence. Optional per-chunk checkpointing
recomputes those chunks in backward; it is independently switchable so its
memory and speed effect can be measured separately from chunking.

## Interface

`teams/04-ke2/src/timing/chunked_lattn.py` provides
`chunked_lattn_mix(x, deltas, reference_mix, chunk_size, n_heads,
per_slice_norm, recompute)`. It accepts the reference mix as a callback and
does not copy or alter the production `lattn.py` implementation. The callback
must be sequence-position independent.

## CPU correctness checks

The test suite covers sequence length 65 with chunk sizes 1, 7, 64, and 80;
single and four heads; both normalization modes; FP32, FP64, BF16; checkpoint
on/off; outputs and gradients; invalid shapes and empty sequences.

Command:

```bash
PYTHONPATH=teams/04-ke2/src python -m pytest teams/04-ke2/tests/test_chunked_lattn.py -q
```

Result: `74 passed in 2.41s` on CPU with PyTorch 2.15.0.

Ruff check command:

```bash
python -m ruff check teams/04-ke2/src/timing/chunked_lattn.py teams/04-ke2/tests/test_chunked_lattn.py
```

Result: `All checks passed!`.

## Pending CUDA comparison

No memory reduction or speedup is claimed yet. The next run should add separate
arms for unchunked, chunked without checkpointing, and chunked with
checkpointing to the #1526 R1 runner, then measure peak memory and timing at
its three stages under the same memory cap. Record the chunk size and all
shape values in the result. The existing #1526 results remain the baseline.
