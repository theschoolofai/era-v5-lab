"""Failing-first test for cross-dataset prompt dedup."""
from __future__ import annotations

import json
from pathlib import Path

from cross_set_dedup import dedup_files, normalize_prompt, prompt_key


def _rec(prompt: str) -> dict:
    return {"messages": [{"role": "user", "content": prompt},
                         {"role": "assistant", "content": "ok"}]}


def _write(tmp_path: Path, name: str, records: list[dict]) -> Path:
    p = tmp_path / name
    p.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return p


def test_cross_set_duplicate_removed(tmp_path):
    a = _write(tmp_path, "set_a.jsonl", [_rec("What is 2+2?"), _rec("Solve x+1=2.")])
    b = _write(tmp_path, "set_b.jsonl", [_rec("what is  2+2?")])

    report, kept = dedup_files([a, b])

    assert report["total_rows_in"] == 3
    assert report["duplicates_removed"] == 1
    assert report["kept"] == 2
    assert report["duplicates_by_pair"] == {"set_a->set_b": 1}
    assert len(kept) == 2


def test_normalize_prompt():
    assert normalize_prompt("What  is\n2+2?") == "what is 2+2?"


def test_prompt_key_stable():
    k1 = prompt_key(_rec("Hello world"))
    k2 = prompt_key(_rec("hello   world"))
    assert k1 == k2
