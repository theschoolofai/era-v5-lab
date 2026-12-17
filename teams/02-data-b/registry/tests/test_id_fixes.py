"""The registry ids that are not real Hub repos carry their evidence and the real id (17 Dec 2026)."""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))


def rows():
    with (HERE / "source_registry_v1.csv").open(encoding="utf-8", newline="") as f:
        return {r["dataset_id"].lower(): r for r in csv.DictReader(f)}


def test_every_id_fix_is_in_its_registry_row_and_names_the_real_id_or_no_such_repo():
    fixes = json.loads((HERE / "id_fixes_17dec.json").read_text(encoding="utf-8"))
    assert len(fixes) == 3
    reg = rows()
    for key, note in fixes.items():
        assert key in reg and note in reg[key]["blockers"], key
        assert "NO_SUCH_REPO" in note or "data.commoncrawl.org/contrib/Nemotron/Nemotron-CC/" in note, key


def test_a_fixed_id_never_turns_a_held_or_eval_row_on():
    reg = rows()
    for key in json.loads((HERE / "id_fixes_17dec.json").read_text(encoding="utf-8")):
        assert reg[key]["active"] == "no" and reg[key]["status"] in ("HELD_NO_ROUTE", "NOT_FOR_TRAINING"), key
