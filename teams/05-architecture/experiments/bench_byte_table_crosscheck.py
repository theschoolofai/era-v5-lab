"""Compare the legacy row loop with the array-backed artifact table check.

This synthetic benchmark isolates the tokenizer/table byte comparison. It does not
include tokenizer JSON parsing, raw token decoding, or plain-table file loading.
"""

import argparse
import statistics
import time

import numpy as np

from week2.artifacts import _check_raw_table_rows


def legacy_check(rows, table, lengths):
    for row_id, expected in enumerate(rows):
        actual = table[row_id, : int(lengths[row_id])].tobytes()
        if expected != actual:
            raise ValueError(f"Raw table/tokenizer row mismatch at ID {row_id}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab", type=int, default=1_287_967)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--repetitions", type=int, default=7)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.vocab < 1 or args.width < 1 or args.repetitions < 1:
        parser.error("vocab, width, and repetitions must be positive")

    rng = np.random.default_rng(args.seed)
    lengths = rng.integers(1, args.width + 1, size=args.vocab, dtype=np.int16)
    rows = tuple(bytes([row_id % 251]) * int(length) for row_id, length in enumerate(lengths))
    table = np.zeros((args.vocab, args.width), dtype=np.uint8)
    ids = np.arange(args.vocab)
    for column in range(args.width):
        active = ids[lengths > column]
        table[active, column] = (active % 251).astype(np.uint8)
    starts = np.empty(args.vocab, dtype=np.int64)
    starts[0] = 0
    np.cumsum(lengths[:-1], dtype=np.int64, out=starts[1:])
    packed = np.frombuffer(b"".join(rows), dtype=np.uint8)

    legacy_check(rows, table, lengths)
    _check_raw_table_rows(packed, lengths, starts, table, lengths)

    timings = {}
    for name, check in (
        ("legacy_row_loop", lambda: legacy_check(rows, table, lengths)),
        ("array_backed", lambda: _check_raw_table_rows(packed, lengths, starts, table, lengths)),
    ):
        samples = []
        check()  # warm-up
        for _ in range(args.repetitions):
            start = time.perf_counter()
            check()
            samples.append(time.perf_counter() - start)
        timings[name] = statistics.median(samples)

    old = timings["legacy_row_loop"]
    new = timings["array_backed"]
    print(f"rows={args.vocab} width={args.width} seed={args.seed} repetitions={args.repetitions}")
    print(f"legacy_row_loop_median_s={old:.6f}")
    print(f"array_backed_median_s={new:.6f}")
    print(f"speedup={old / new:.3f}x")
    print("parity=PASS")


if __name__ == "__main__":
    main()
