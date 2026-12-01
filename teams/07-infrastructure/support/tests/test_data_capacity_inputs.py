"""Every typed input of the data capacity and cost plan names its source and a date (TSAI, review of #1050).

Run: python -m pytest -q support/tests/test_data_capacity_inputs.py

A block "holds a typed value" when one of its own keys is a number or a list of numbers (keys starting with "_" are
notes). Such a block needs a source ("source", or "url" for a price) and a date ("date", or "read" for a price) in
YYYY-MM-DD form. Values read from corpus-v1's returned files are not typed in, so their blocks hold no numbers.
"""
import datetime
import json
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
INPUTS = os.path.join(HERE, "..", "cost", "data_capacity_inputs.json")
SOURCE_KEYS, DATE_KEYS = ("source", "url"), ("date", "read")


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def typed_keys(block):
    return [k for k, v in block.items() if not k.startswith("_")
            and (is_number(v) or (isinstance(v, list) and v and all(is_number(x) for x in v)))]


def problems(node, where="inputs"):
    """Every block with a typed value but no source or no valid date, as 'where: what is missing'."""
    out = []
    if isinstance(node, dict):
        typed = typed_keys(node)
        if typed:
            if not any(isinstance(node.get(k), str) and node[k].strip() for k in SOURCE_KEYS):
                out.append(f"{where}: no source for {', '.join(typed)}")
            dates = [node[k] for k in DATE_KEYS if k in node]
            if not dates:
                out.append(f"{where}: no date for {', '.join(typed)}")
            for d in dates:
                try:
                    datetime.date.fromisoformat(d)
                except (TypeError, ValueError):
                    out.append(f"{where}: date {d!r} is not YYYY-MM-DD")
        for k, v in node.items():
            if not k.startswith("_"):
                out += problems(v, f"{where}.{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            out += problems(v, f"{where}[{i}]")
    return out


def test_committed_inputs_have_a_source_and_date_for_every_typed_value():
    data = json.load(open(INPUTS, encoding="utf-8"))
    assert problems(data) == []


def test_check_catches_a_missing_source_or_date():
    ok = {"tokens": 1, "source": "s", "date": "2026-11-30"}
    price = {"on_demand": 1.0, "url": "https://example.org", "read": "2026-11-30"}
    assert problems({"a": ok, "b": [price], "c": {"from_run": True, "file": "f.json"}}) == []
    assert problems({"a": {"tokens": 1, "date": "2026-11-30"}}) == ["inputs.a: no source for tokens"]
    assert problems({"a": [{"days": [30], "source": "s"}]}) == ["inputs.a[0]: no date for days"]
    assert problems({"a": {"tokens": 1, "source": "s", "date": "30 Nov"}}) == ["inputs.a: date '30 Nov' is not YYYY-MM-DD"]
    assert problems({"a": {"tokens": 1, "source": " ", "date": "2026-11-30"}}) == ["inputs.a: no source for tokens"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
