"""Tests for BPB calculation and missing inputs."""

import math
import json
from pathlib import Path
import subprocess
import sys

import pytest

from check_bpb import bpb, training_bpb


@pytest.mark.parametrize("byte_count", [None, 0, -1])
def test_invalid_byte_count(byte_count):
    assert bpb(2.0, byte_count) is None
    assert training_bpb({"train/ce_loss": 2.0, "train/scored_tokens": 3, "train/utf8_bytes": byte_count}) is None


def test_training_bpb_and_missing_fields():
    row = {"train/ce_loss": 2.0, "train/scored_tokens": 3, "train/utf8_bytes": 4}
    assert training_bpb(row) == pytest.approx(6 / (4 * math.log(2)))
    for key in row:
        assert training_bpb({k: v for k, v in row.items() if k != key}) is None
    assert bpb(None, 4) is None


def test_check_skips_null_fill_denominator(tmp_path):
    row = {"step": 1221, "train/ce_loss": 2, "train/scored_tokens": 3, "train/utf8_bytes": 4, "train/input_positions": 6, "val/slices/en/nll_nats": 2, "val/slices/en/utf8_bytes": 4, "val/slices/en/bpb": bpb(2, 4)}
    for name in ("code", "hi", "bn", "ta", "te", "kn", "ml", "mr", "gu", "pa", "or", "as"):
        row.update({f"val/slices/{name}/nll_nats": 2, f"val/slices/{name}/utf8_bytes": 4, f"val/slices/{name}/bpb": bpb(2, 4)})
    for key in ("val/groups/english_bpb", "val/groups/code_bpb", "val/groups/indic_mean_bpb", "val/three_group_bpb"):
        row[key] = bpb(2, 4)
    rows = [dict(row, **{"train/input_positions": None}), row]
    path = tmp_path / "metrics.jsonl"
    rows[0]["step"] = 1
    path.write_text("\n".join(json.dumps(r) for r in rows))
    result = subprocess.run([sys.executable, str(Path(__file__).with_name("check_bpb.py")), str(path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "row fill: median = 0.500000; min = 0.500000; max = 0.500000; count = 1" in result.stdout
