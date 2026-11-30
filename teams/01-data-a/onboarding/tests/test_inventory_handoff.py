"""Ownership and eligibility stay distinct from source acceptance."""
import csv
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import inventory_handoff as handoff


def test_pin_and_ownership(tmp_path):
    raw = handoff.SNAPSHOT.read_bytes()
    assert len(handoff.inventory(raw)) == 79
    assert handoff.inventory(raw.replace(b'\n', b'\r\n')) == handoff.inventory(raw)
    with pytest.raises(ValueError, match='pinned'):
        handoff.inventory(raw.replace(b'PG-19', b'PG-20'))
    handoff.handoff(tmp_path / 'handoff')
    queue = list(csv.DictReader((tmp_path / 'handoff/ownership_queue.csv').open()))
    eligible = list(csv.DictReader((tmp_path / 'handoff/eligible_source_v2_candidates.csv').open()))
    assert len(queue) == 79 and len(eligible) == 47
    assert sum(r['owner'].startswith('Data B') for r in queue) == 32
    assert sum(r['new_non_indic'] == 'True' for r in eligible) == 12
    assert all(r['accepted'] == 'False' and r['f2_status'].startswith('HOLD') for r in queue)
    assert sum('stage decision' in r['stage_eligibility'] for r in eligible) == 11
    with pytest.raises(ValueError, match='fresh'):
        handoff.handoff(tmp_path / 'handoff')
