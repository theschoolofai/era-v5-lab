"""Tests of the six packs registered on 16 Dec 2026 (D2/D3 pack batch): IFM Code-Reasoning, the two Dolma 3 Longmino sets and the three Nemotron
specialized sets. They check that the registrations agree with each other and that the converter, driven by the converter table's own arguments, reads
tiny files shaped like each pack's real files. No network.  Run: python3 -m pytest teams/02-data-b/pipeline/test_pack_batch_16dec.py"""
import contextlib
import csv
import hashlib
import io
import json
import re
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

HERE = Path(__file__).resolve().parent
TEAMS = HERE.parents[1]
SUPPLY = TEAMS / "02-data-b" / "supply"
sys.path.insert(0, str(HERE))
import general_to_part_v1 as gp  # noqa: E402

PACKS = {
    "code-ifm-code-reasoning": ("code", "code", "code"),
    "en-dolma3-longmino-mix": ("english", "english", "en"),
    "en-dolma3-longmino-pool": ("english", "english", "en"),
    "stem-nemotron-spec-v1": ("math", "math", "en"),
    "code-nemotron-spec-v1-1": ("code", "code", "code"),
    "en-nemotron-spec-v1-2": ("english", "english", "en"),
}   # pack -> lane, cleaner family (= pack table domain), lang_label
FIXED_CAPS = {"code-ifm-code-reasoning": 180.0, "en-dolma3-longmino-mix": 100.0, "en-dolma3-longmino-pool": 10.0}


def rows_of(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


CONVERTERS = json.loads((HERE / "pack_converters_v1.json").read_text(encoding="utf-8"))["packs"]
TABLE = json.loads((TEAMS / "01-data-a" / "shards" / "pack_table.json").read_text(encoding="utf-8"))["packs"]
SOURCE_LIST = {r["pack_id"]: r for r in rows_of(SUPPLY / "source_list_v1.csv")}


def file_rows(pack):
    out = []
    for f in sorted(SUPPLY.glob("source_list_v1_files*.csv")):
        out += [r for r in rows_of(f) if r["pack_id"] == pack]
    return out


@pytest.fixture(scope="module")
def clean():
    sys.path.insert(0, str(TEAMS / "01-data-a" / "spec_v1_5"))
    return pytest.importorskip("clean")


# ---- the registrations agree ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("pack", PACKS)
def test_pack_table_converter_and_cleaner_agree(pack, clean):
    lane, family, lang = PACKS[pack]
    t, c = TABLE[pack], CONVERTERS[pack]
    assert (t["lane"], t["domain"], t["language"], t["script"]) == (lane, family, lang, "Latn")
    assert c["lane"] == lane and c["converter"] == "general_to_part_v1" and c["args"]["lang_label"] == lang and c["args"]["split"] == "train"
    assert clean._FAMILY[pack] == family
    assert pack in clean.SCOPE["DA-E3-005"] and pack in clean.SCOPE["DA-F1-007"]
    assert clean.packs_missing_required_rules([pack]) == []


@pytest.mark.parametrize("pack", PACKS)
def test_licence_columns_match_the_source_list(pack):
    s, t = SOURCE_LIST[pack], TABLE[pack]
    assert t["license"] == s["licence"]
    assert re.fullmatch(r"teams/02-data-b/supply/source_list_v1\.csv@[0-9a-f]{40} \(licence_source: " + re.escape(s["licence_source"]) + r"\)", t["license_source"])
    assert (s["gated"], s["worker"], s["pin_is_main"]) == ("no", "shared", "yes")


@pytest.mark.parametrize("pack", PACKS)
def test_stage_file_runs_the_converter_row(pack):
    stage = json.loads((HERE / "stages_packs" / f"stages_top1m_{pack}.json").read_text(encoding="utf-8"))["stages"][0]
    cmd = stage["cmd"]
    args = CONVERTERS[pack]["args"]
    assert cmd[cmd.index("--hub-id") + 1] == args["hub_id"]
    assert cmd[cmd.index("--text-column") + 1] == args["text_column"] and cmd[cmd.index("--id-column") + 1] == args["id_column"]
    assert [cmd[i + 1] for i, x in enumerate(cmd) if x == "--meta-drop"] == args.get("meta_drop", [])


@pytest.mark.parametrize("pack", PACKS)
def test_file_lists_are_complete_pinned_and_match_the_source_list_row(pack):
    rows, s = file_rows(pack), SOURCE_LIST[pack]
    assert rows and len({r["path"] for r in rows}) == len(rows)
    assert {r["revision"] for r in rows} == {s["revision"]} and re.fullmatch(r"[0-9a-f]{40}", s["revision"])
    assert all(re.fullmatch(r"[0-9a-f]{64}", r["sha256"]) and int(r["bytes"]) > 0 for r in rows)
    assert all(f"/resolve/{s['revision']}/" in r["url"] and r["hub_id"] == s["hub_id"] and r["lane"] == s["lane"] for r in rows)
    assert (len(rows), sum(int(r["bytes"]) for r in rows)) == (int(s["files"]), int(s["bytes"]))
    listing = "".join(f"{r['path']} {r['bytes']} {r['sha256']}\n" for r in sorted(rows, key=lambda r: (r["path"], r["bytes"], r["sha256"])))
    assert hashlib.sha256(listing.encode()).hexdigest() == s["file_list_sha256"]
    assert CONVERTERS[pack]["evidence"]["files_in_pack"] == len(rows)


def test_file_list_parts_stay_under_the_size_guard():
    for pack in PACKS:
        for f in SUPPLY.glob("source_list_v1_files*.csv"):
            if any(r["pack_id"] == pack for r in rows_of(f)):
                assert f.stat().st_size <= 4_500_000, f.name


def test_the_three_slots_have_their_fixed_caps_and_the_others_are_queued():
    caps = {r["pack_id"]: r for r in rows_of(SUPPLY / "source_list_v1_caps_10t.csv")}
    for pack in PACKS:
        assert caps[pack]["queued"] == "yes" and float(caps[pack]["cap_tokens_b"]) > 0, pack
    for pack, cap in FIXED_CAPS.items():
        assert float(caps[pack]["cap_tokens_b"]) == cap and "fixed cap" in caps[pack]["note"], pack


def test_the_fixed_caps_do_not_move_any_other_pack():
    """The slots sit outside the lane's scaling: without them in the lane, the code lane is under its demand and the english lane scales as before."""
    caps = {r["pack_id"]: r for r in rows_of(SUPPLY / "source_list_v1_caps_10t.csv")}
    lane_of = {p: r["source_lane"] for p, r in caps.items()}
    before = sum(float(r["supply_tokens_b"]) for p, r in caps.items() if lane_of[p] == "english" and r["queued"] == "yes" and p not in FIXED_CAPS)
    after = sum(float(r["cap_tokens_b"]) for p, r in caps.items() if lane_of[p] == "english" and r["queued"] == "yes" and p not in FIXED_CAPS)
    assert after == pytest.approx(2450.0, abs=0.01) and before > after


def test_registry_marks_every_dataset_of_the_batch_ready_and_active():
    reg = {r["dataset_id"]: r for r in rows_of(TEAMS / "02-data-b" / "registry" / "source_registry_v1.csv")}
    for ds, pack in (("ifm/code-reasoning", "code-ifm-code-reasoning"), ("allenai/dolma3_longmino_mix-100b-1125", "en-dolma3-longmino-mix"),
                     ("allenai/dolma3_longmino_pool", "en-dolma3-longmino-pool"), ("nvidia/nemotron-pretraining-specialized-v1", "stem-nemotron-spec-v1"),
                     ("nvidia/nemotron-pretraining-specialized-v1.1", "code-nemotron-spec-v1-1"), ("nvidia/nemotron-pretraining-specialized-v1.2", "en-nemotron-spec-v1-2")):
        r = reg[ds]
        assert (r["status"], r["active"], r["packs"], r["blockers"], r["admitted_packs"]) == ("READY", "yes", pack, "", pack), ds


# ---- the cleaner accepts the packs --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("pack", PACKS)
def test_cleaner_runs_on_every_pack_and_masks_an_email_address(pack, clean):
    doc = {"doc_id": "d1", "pack_id": pack, "lang_label": PACKS[pack][2], "url": None, "text": "Write to john.smith" + "@" + "gmail.com for the data.\n"}
    assert clean.clean(doc) == ("fix", "Write to <EMAIL> for the data.\n")


def test_the_cleaner_still_refuses_a_pack_that_is_not_registered(clean):
    with pytest.raises(clean.UnknownPackError):
        clean.clean({"doc_id": "d1", "pack_id": "en-dolma3-longmino-other", "lang_label": "en", "url": None, "text": "x"})


# ---- the converter reads files shaped like the packs -----------------------------------------------------------------------------------

def run(pack, part, raw, out):
    a = CONVERTERS[pack]["args"]
    argv = ["--part", part, "--hub-id", a["hub_id"], "--split", a["split"], "--text-column", a["text_column"], "--id-column", a["id_column"],
            "--lang-label", a["lang_label"], "--in", str(raw), "--out", str(out)]
    for col in a.get("meta_drop", []):
        argv += ["--meta-drop", col]
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        assert gp.main(argv) == 0
    claim = json.loads((out / "claim.json").read_text())
    return claim, pq.read_table(out / claim["part"]).to_pylist()


def test_ifm_code_reasoning_file_has_text_and_no_id(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    pq.write_table(pa.Table.from_pylist([{"text": "Problem.\n\nSolution:\n```python\nprint(1)\n```", "token_count": 12}, {"text": "Another problem.", "token_count": 3}]),
                   raw / "x-00000.parquet")
    claim, rows = run("code-ifm-code-reasoning", "code-ifm-code-reasoning--codeio__x-00000.parquet", raw, out)
    assert (claim["rows"], rows[0]["pack_id"], rows[0]["lang_label"]) == (2, "code-ifm-code-reasoning", "code")
    assert [json.loads(r["meta"])["_id"] for r in rows] == [None, None] and json.loads(rows[0]["meta"])["token_count"] == 12


@pytest.mark.parametrize("pack", ["en-dolma3-longmino-mix", "en-dolma3-longmino-pool"])
def test_longmino_zst_file_drops_the_large_metadata_column(pack, tmp_path):
    import zstandard
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    big = {"pdf_page_numbers": [[0, 10, 1]] * 2000, "weborganizer": {"__label__health": 0.2}}
    recs = [{"id": "a1", "text": "A long document about X.", "source": "olmocr_science_pdfs", "metadata": big}, {"id": "a2", "text": "Passage: Y.", "source": "wiki"}]
    (raw / "p020_shard_00000000.jsonl.zst").write_bytes(zstandard.ZstdCompressor().compress("".join(json.dumps(r) + "\n" for r in recs).encode()))
    claim, rows = run(pack, f"{pack}--data__sub__p020_shard_00000000.jsonl.zst", raw, out)
    meta = [json.loads(r["meta"]) for r in rows]
    assert claim["rows"] == 2 and [m["_id"] for m in meta] == ["a1", "a2"] and all("metadata" not in m for m in meta)
    assert len(rows[0]["meta"]) < 400                                                  # the 2,000-page table is not copied into every row
    assert meta[0]["source"] == "olmocr_science_pdfs"


@pytest.mark.parametrize("pack", ["stem-nemotron-spec-v1", "code-nemotron-spec-v1-1", "en-nemotron-spec-v1-2"])
def test_nemotron_specialized_file_keeps_uuid_and_the_per_row_licence(pack, tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    t = pa.Table.from_pylist([{"text": "Q: 2+2? A: 4", "license": "cc-by-4.0", "metadata": {"category": "x"}, "uuid": "u-1"},
                              {"text": "Another.", "license": "cc-by-sa-4.0", "metadata": {"category": "y"}, "uuid": "u-2"}])
    pq.write_table(t, raw / "part_000000.parquet")
    claim, rows = run(pack, f"{pack}--Nemotron-Pretraining-X__part_000000.parquet", raw, out)
    meta = [json.loads(r["meta"]) for r in rows]
    assert [m["_id"] for m in meta] == ["u-1", "u-2"] and [m["license"] for m in meta] == ["cc-by-4.0", "cc-by-sa-4.0"]
