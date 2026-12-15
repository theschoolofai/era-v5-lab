"""TDD performance and memory tests for sft_v1_records (PartStream + check_spans_rs)."""
import gzip
import json
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_sft_v1_records as t_rec  # noqa: E402
from test_sft_v1_records import toy_tokenizer  # noqa: F401, E402

records = t_rec.records


def test_check_part_gz_and_span_kernel_speed_and_memory(tmp_path, toy_tokenizer):
    """Streaming .jsonl.gz + span verification works and stays fast with the Rust extension."""
    tok = records.load_tok(toy_tokenizer)
    row_base = json.loads(
        t_rec._write_rows(toy_tokenizer, "sft-agentic-nemotron-agentic-v1", [t_rec.AGENT], tmp_path)[0].read_text(
            encoding="utf-8"
        ).splitlines()[0]
    )

    gz_path = tmp_path / "part-000.jsonl.gz"
    with gzip.open(gz_path, "wb") as f:
        for i in range(600):
            r = dict(row_base, id=f"row_{i}")
            f.write((json.dumps(r) + "\n").encode("utf-8"))

    res = records.check_part(gz_path, tok, "0" * 64, batch=64)
    assert res["rows"] == 600
    assert res["fail"] == {}

    if records._rs is None:
        pytest.skip("sft_records_rs extension not built")

    # Direct kernel benchmark: 2,000 rows x 512 tokens span validation.
    offsets = [(i * 3, i * 3 + 3) for i in range(512)]
    mask = [1] * 512
    spans = [(0, 1500)]
    calls = [(100, 300), (600, 900)]
    results = [(300, 600)]

    tracemalloc.start()
    t0 = time.perf_counter()
    for _ in range(2000):
        records._rs.check_spans_rs(offsets, mask, spans, calls, results)
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert elapsed < 2.0, f"check_spans_rs too slow: {elapsed:.4f}s (expected < 2.0s)"
    assert peak < 64 * 1024, f"check_spans_rs Python heap too high: {peak} bytes"
