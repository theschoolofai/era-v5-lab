import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dolma_dispatch as dd  # noqa: E402


def queue(tmp_path, sizes):
    q = tmp_path / "queue.jsonl"
    q.write_text("".join(json.dumps({"part": f"p{i:03d}", "files": [{"bytes": n, "url": f"u{i}", "sha256": "a" * 64}]}) + "\n" for i, n in enumerate(sizes)))
    return q


def test_every_part_is_in_exactly_one_group_in_order_with_the_caps(tmp_path):
    q = queue(tmp_path, [10] * 40 + [200] + [10] * 5)
    g = dd.build(q, "pk", max_children=16, max_bytes=100)
    assert dd.verify(q, g) == []
    assert [c for x in g for c in x["children"]] == [f"p{i:03d}" for i in range(46)]
    assert all(len(x["children"]) <= 16 for x in g)
    assert [x for x in g if x["source_bytes"] > 100] == [x for x in g if x["children"] == ["p040"]]       # the 200-byte file is an oversized singleton
    assert max(x["source_bytes"] for x in g if len(x["children"]) > 1) <= 100


def test_a_sidecar_for_another_queue_or_with_a_lost_or_repeated_part_is_refused(tmp_path):
    q = queue(tmp_path, [10] * 20)
    g = dd.build(q, "pk")
    other = queue(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path, [11] * 20)
    assert any("another queue" in p for p in dd.verify(other, g))
    lost = [dict(x, children=x["children"][:-1], source_bytes=x["source_bytes"] - 10) if i == 0 else x for i, x in enumerate(g)]
    assert any("exactly once" in p for p in dd.verify(q, lost))
    rep = g + [g[0]]
    assert dd.verify(q, rep)


def test_the_cli_builds_and_verifies(tmp_path):
    q = queue(tmp_path, [5] * 33)
    out = tmp_path / "d.jsonl"
    assert dd.main(["build", "--queue", str(q), "--pack", "pk", "--out", str(out)]) == 0
    assert dd.main(["verify", "--queue", str(q), "--dispatch", str(out)]) == 0
