"""Unit tests of the trial's shingles and helpers (no data, no tokenizer file needed).

    python3 -m pytest teams/01-data-a/jobs/logs/2026-12-15-token-id-near-dup/test_tokshingle.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tokshingle_common as tc  # noqa: E402

REPO = HERE.parents[4]
mo = tc.use_repo(REPO)


def ids(*x):
    return np.array(x, dtype=np.uint32)


def test_k_grams_are_a_set_of_distinct_windows():
    s = tc.token_shingles(ids(1, 2, 3, 4, 5, 6), 3, mo.mix)
    assert len(s) == 4 and len(np.unique(s)) == 4 and np.all(np.diff(s.astype(np.float64)) > 0)
    assert len(tc.token_shingles(ids(7, 7, 7, 7, 7), 2, mo.mix)) == 1          # one repeated window


def test_order_matters_and_equal_sequences_give_equal_sets():
    a = tc.token_shingles(ids(1, 2, 3, 4), 2, mo.mix)
    assert np.array_equal(a, tc.token_shingles(ids(1, 2, 3, 4), 2, mo.mix))
    assert not np.array_equal(a, tc.token_shingles(ids(4, 3, 2, 1), 2, mo.mix))


def test_short_and_empty_documents():
    assert len(tc.token_shingles(ids(), 8, mo.mix)) == 0
    one = tc.token_shingles(ids(5, 6), 8, mo.mix)
    assert len(one) == 1                                                       # fewer than k ids: the whole sequence
    assert not np.array_equal(one, tc.token_shingles(ids(6, 5), 8, mo.mix))
    assert not np.array_equal(tc.token_shingles(ids(0), 8, mo.mix), tc.token_shingles(ids(0, 0), 8, mo.mix))


def test_near_copies_score_between_disjoint_and_equal():
    base = np.arange(1, 201, dtype=np.uint32)
    near = base.copy()
    near[100] = 9999
    j_near = mo.exact_jaccard(tc.token_shingles(base, 8, mo.mix), tc.token_shingles(near, 8, mo.mix))[0]
    j_far = mo.exact_jaccard(tc.token_shingles(base, 8, mo.mix), tc.token_shingles(base + 1000, 8, mo.mix))[0]
    assert 0.9 < j_near < 1.0 and j_far == 0.0


@pytest.mark.parametrize("pack,lane", [("code-rust", "code"), ("cadj-commits", "code-adjacent"), ("en-dclm", "english"),
                                       ("ind-hi-indiccorp", "indic"), ("math-finemath", "math"), ("sci-finepdfs", "science")])
def test_lanes_follow_v1_domains(pack, lane):
    assert tc.lane(pack) == lane
    assert (mo.domain(pack) == "code") == (lane == "code")                     # cadj-* is prose to v1, not code


def test_read_rows_keeps_only_the_wanted_rows(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    pq.write_table(pa.table({"doc_id": [f"d{i}" for i in range(10)], "text": [f"t{i}" for i in range(10)]}),
                   tmp_path / "p.parquet")
    order, cols = tc.read_rows(tmp_path / "p.parquet", [7, 2, 7], batch=3)
    assert order == [2, 7] and cols["doc_id"] == ["d2", "d7"] and cols["text"] == ["t2", "t7"]
