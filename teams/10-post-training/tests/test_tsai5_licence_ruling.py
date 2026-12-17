"""TSAI-5: the 3 Dec 2026 Indic ruling on #1039 is what the licence table says, and the HOLD file's drop lists
are Team 9's (#1454).

CPU only, no network. Reads `licences/licence_table.md`, `licences/tsai5_hold_actions_v1.md` and Team 9's
`teams/09-evaluation/results/g10_1039_checks.json` (on main since #1454).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

TEAM = Path(__file__).resolve().parents[1]
REPO = TEAM.parents[1]
TABLE = (TEAM / "licences" / "licence_table.md").read_text(encoding="utf-8")
HOLD = (TEAM / "licences" / "tsai5_hold_actions_v1.md").read_text(encoding="utf-8")
CHECKS_PATH = REPO / "teams" / "09-evaluation" / "results" / "g10_1039_checks.json"
CHECKS_SHA256 = "ce062875b46a1d00f04d908a8b8552d5f27d462a2404061069d6e454622f07a8"
RULING = "TSAI ruling 3 Dec 2026"

# set id -> decision class the ruling gives it
RULED = {
    # INCLUDE, capped
    "sft-indic-aya-dataset": "allowed",
    "sft-indic-aya-collection": "allowed",
    "sft-indic-indic-align-oasst-t": "allowed",
    "sft-indic-indic-align-dolly-t": "allowed",
    # INCLUDE on 3 Dec, later set to `TSAI reserves` by TSAI on main (#2180, #2186): the summary row follows main and the
    # detail section keeps the 3 Dec ruling as a record line
    "sft-indic-indic-instruct-hi": "TSAI reserves",
    "sft-indic-bpcc-human-ta": "TSAI reserves",
    "rl-safety-aya-redteaming": "TSAI reserves",
    # EXCLUDE
    "sft-indic-indic-align": "excluded",
    "sft-indic-updesh": "excluded",
    "sft-indic-odia-alpaca-52k": "excluded",
    "sft-indic-odia-gpt-teacher-18k": "excluded",
    "sft-indic-axomai-assamese-sft": "excluded",
    "sft-indic-multinativqa-as": "excluded",
    "sft-indic-telugu-instructdata": "excluded",
    "sft-indic-telugu-alpaca-yahma": "excluded",
    # HOLD
    "sft-indic-odia-dolly-15k": "needs TSAI decision",
    "sft-indic-odia-context-qa-98k": "needs TSAI decision",
    "sft-indic-odia-gsm8k": "needs TSAI decision",
    "sft-indic-aya-collection-hindi-news": "needs TSAI decision",
    "sft-indic-indic-squad": "needs TSAI decision",
    "sft-indic-indic-rag-suite": "needs TSAI decision",
    "sft-indic-assameseqa-author": "needs TSAI decision",
}


def _rows() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for line in TABLE.splitlines():
        if line.startswith("| ") and not line.startswith("| ---"):
            cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
            if re.fullmatch(r"[a-z][a-z0-9.-]*", cells[0]):
                assert cells[0] not in out, f"duplicate row {cells[0]}"
                out[cells[0]] = cells
    return out


def _detail_decision(sid: str) -> str:
    """The `- **Decision:**` line of the set's detail section (`### `<sid>` ...`)."""
    start = TABLE.index(f"### `{sid}`")
    nxt = TABLE.find("\n### ", start + 1)
    section = TABLE[start: nxt if nxt != -1 else len(TABLE)]
    return next(line for line in section.splitlines() if line.startswith("- **Decision:**"))


def _checks() -> dict:
    import hashlib

    raw = CHECKS_PATH.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == CHECKS_SHA256, "Team 9's #1454 JSON changed: re-read it and update"
    return json.loads(raw)


def _ints(text: str) -> list[int]:
    return [int(x) for x in re.findall(r"\d+", text)]


def test_every_ruled_source_has_one_row_with_the_ruled_decision():
    rows = _rows()
    for sid, want in sorted(RULED.items()):
        assert sid in rows, f"{sid}: no row"
        cells = rows[sid]
        assert len(cells) == 6, f"{sid}: {len(cells)} cells"
        decision = cells[5]
        if want == "allowed":
            assert decision.startswith("allowed") and RULING in decision, (sid, decision)
            assert "0 flags on v3.2" in decision, f"{sid}: the 0-flag condition must be in the decision"
        elif want == "TSAI reserves":
            assert decision == want, (sid, decision)
            line = _detail_decision(sid)
            assert line.startswith("- **Decision:** `TSAI reserves`") and "Earlier ruling for the record: " + RULING in line, (sid, line)
        else:
            assert decision == want, (sid, decision)
            assert RULING in cells[1], f"{sid}: the ruling must be cited in the source cell"


def test_wikihow_is_excluded_inside_the_indic_instruct_row():
    cells = _rows()["sft-indic-indic-instruct-hi"]
    assert "`nmt-seed` INCLUDE" in _detail_decision("sft-indic-indic-instruct-hi")
    assert "`wikihow`" in cells[2] and "`excluded`" in cells[2] and "6,055" in cells[2]


def test_hold_sets_and_excluded_sets_have_no_convert_adapter():
    import importlib.util

    spec = importlib.util.spec_from_file_location("g10_convert_tsai5", TEAM / "sft" / "convert.py")
    convert = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(convert)
    for sid, want in RULED.items():
        if want != "allowed":
            assert sid not in convert.ADAPTERS, f"{sid} is {want} but has an adapter"
    assert "templated_hindi_news" in convert.AYA_COLLECTION_PENDING_TSAI
    assert not any(s.startswith("templated_hindi_news") for s in convert.AYA_COLLECTION_SUBSETS)
    for sid in ("sft-indic-aya-dataset", "sft-indic-aya-collection", "sft-indic-indic-align-oasst-t",
                "sft-indic-indic-align-dolly-t"):
        convert.check_allowed(convert.licence_row(sid))  # still converts after the ruling


def test_hold_file_drop_lists_are_team9s():
    drops = _checks()["drop_lists"]
    news = drops["templated_hindi_news"]["train parquet positions (0-based)"]
    red = drops["rl-safety-aya-redteaming"]["aya_hin.jsonl lines (0-based)"]
    squad = drops["l3cube-pune/indic-squad"]
    ctx = [(lang, rid) for lang, ids in squad["v32 flagged contexts (row ids)"].items() for rid in ids]
    exact = [tuple(p) for p in squad["IndicQA exact questions (row ids)"]]
    assert (len(news), len(red), len(ctx), len(exact)) == (17, 4, 9, 5)

    news_block = HOLD.split("train parquet positions (0-based), 17:**", 1)[1].split("\n\n", 1)[0]
    assert _ints(news_block.split("Train file", 1)[0]) == news
    red_block = HOLD.split("lines (0-based), 4:**", 1)[1].split("\n", 1)[0]
    assert _ints(red_block) == red
    squad_block = HOLD.split("(language, row id), 14.**", 1)[1].split("**`rl-safety", 1)[0]
    pairs = re.findall(r"\b([a-z]{2}) ([0-9a-f]{24})\b", squad_block)
    assert pairs == ctx + exact


def test_hold_file_counts_are_team9s():
    j = _checks()
    assert j["fingerprint_set"]["set_sha256"].startswith("6d579bdf")
    src = j["sources"]
    assert src["templated_hindi_news"]["rows"]["train"] == 42524
    assert src["rl-safety-aya-redteaming"]["rows"] == 915
    assert j["after_drops"]["flagged"] == 0 and j["after_drops"]["canary_hits"] == 0
    assert j["after_drops"]["docs"] == 314005
    assert j["redteam_vs_safety_tests"]["reading"]["copies"] == 0
    assert j["redteam_vs_safety_tests"]["reading"]["borderline_same_request_in_other_words"] == [
        f"aya_hin:{n}" for n in j["drop_lists"]["rl-safety-aya-redteaming"]["aya_hin.jsonl lines (0-based)"]]
    for text in ("42,524 rows, **17 flagged**", "1,185,160 rows", "**2 contexts (9 rows)**",
                 "**5 exact IndicQA questions**", "**14 rows to drop**", "**911 prompts**", "314,005", CHECKS_SHA256):
        assert text in HOLD, text
    assert "911 prompts are usable" in _detail_decision("rl-safety-aya-redteaming")


def test_every_hold_has_one_action_and_an_owner_team():
    table = HOLD.split("## 1. HOLD list", 1)[1].split("\n## ", 1)[0]
    rows = [r for r in table.splitlines() if re.match(r"\| H\d ", r)]
    assert len(rows) == 7
    for r in rows:
        cells = [c.strip() for c in r.strip().strip("|").split(" | ")]
        assert len(cells) == 5, r[:40]
        assert re.search(r"\bTeam \d+\b|\bTSAI\b", cells[3]), f"{cells[0]}: owner must be a team or TSAI"
