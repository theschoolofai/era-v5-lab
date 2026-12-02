"""Tests for v4_state_memory.py: the closed-form bytes, and that the committed GPU result matches them. CPU, no modal.

    python -m pytest test_v4_state_memory.py -q
"""
import json
from pathlib import Path

import pytest

from v4_state_memory import SHAPE, closed_form

RESULT = Path(__file__).parent / "results" / "v4_state_memory_a100.json"
CONTEXTS = (8192, 32768, 131072)


def test_closed_form_bytes():
    c = closed_form(8192)
    assert c["kv_bytes_per_token_per_layer"] == 2 * 16 * 256 * 2          # K + V, 16 heads x 256, bf16
    assert c["indexer_bytes_per_token_per_layer"] == 128 * 2
    assert c["full_attn_layer_MiB"] == 128.0
    assert c["gsa_layer_MiB"] == 130.0
    assert c["deltanet_layer_MiB"] == pytest.approx(2.0 + 3 * 4096 * 3 * 2 / 2 ** 20)
    assert c["all_full_attn_total_MiB"] == 1024.0


def test_deltanet_is_constant_and_attention_is_linear():
    rows = [closed_form(T) for T in CONTEXTS]
    assert len({r["deltanet_layer_MiB"] for r in rows}) == 1
    for r in rows:
        assert r["gsa_layer_MiB"] == pytest.approx(r["T"] * 16640 / 2 ** 20)
        assert r["v4_total_MiB"] == pytest.approx(SHAPE["n_delta"] * r["deltanet_layer_MiB"]
                                                  + SHAPE["n_gsa"] * r["gsa_layer_MiB"])


@pytest.mark.skipif(not RESULT.is_file(), reason="no committed GPU result")
def test_committed_result_matches_closed_form():
    r = json.loads(RESULT.read_text())
    assert r["shape"] == SHAPE
    assert [row["T"] for row in r["rows"]] == list(CONTEXTS)
    for row in r["rows"]:
        cf, dn, at = closed_form(row["T"]), row["deltanet_layer"], row["attention_layer"]
        assert dn["state_shape"] == [1, SHAPE["delta_heads"], SHAPE["delta_dk"], SHAPE["delta_dv"]]
        assert dn["state_dtype"] == "float32"
        assert dn["state_MiB"] == dn["after_decode_step_MiB"] == 2.0      # same state before and after a step
        assert at["kv_cache_MiB"] == pytest.approx(cf["full_attn_layer_MiB"], rel=1e-3)
        assert at["gsa_cache_with_indexer_MiB"] == pytest.approx(cf["gsa_layer_MiB"], rel=1e-3)
        assert at["decode_step_extra_MiB"] < 1.0
