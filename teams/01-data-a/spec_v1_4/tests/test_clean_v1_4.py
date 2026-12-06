"""Tests of cleaner v1.4 (spec_v1_4/clean.py): cleaner v1.3 with the 11 non-parquet packs of the source list registered.

Keys and addresses are built at run time from pieces, so none sits in the repository.
Run: python -m pytest teams/01-data-a/spec_v1_4/tests -q
"""
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path

import pytest

TEAM = Path(__file__).resolve().parents[2]
REPO = TEAM.parents[1]
V14 = TEAM / "spec_v1_4"
V13 = TEAM / "spec_v1_3"
V13_PIN = "5136c82d1fdd663fcbe40dea96f7fa641acde2c9b45df4e9107fc5ed22d9a45a"  # pipeline/clean.json and the run of record
NON_PARQUET = REPO / "teams" / "02-data-b" / "supply" / "non_parquet_v1.csv"
ELEVEN = {
    "ind-pa-indiccorp": "indic", "ind-as-indiccorp": "indic", "ind-ne-indiccorp": "indic", "ind-mai-indiccorp": "indic",
    "ind-gom-indiccorp": "indic", "ind-doi-indiccorp": "indic", "ind-brx-indiccorp": "indic",
    "code-swallow-code-v2": "code", "code-opc-annealing": "code", "math-swallow-math-v2": "math", "sci-pes2o": "sci",
}
SHARED_CARDS = ("DA-E3-005", "DA-F1-007")  # keys, e-mail addresses: every pack of the table


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def doc(pack, text, lang="en"):
    return {"doc_id": "d", "text": text, "url": "", "lang_label": lang, "pack_id": pack}


@pytest.fixture(scope="module")
def c():
    return load(V14 / "clean.py", "clean_v14")


@pytest.fixture(scope="module")
def old():
    return load(V13 / "clean.py", "clean_v13")


# --- the file -----------------------------------------------------------------------------------------------------------
def test_clean_py_is_what_the_builder_makes_from_the_v1_3_sheet(tmp_path):
    builder = load(V14 / "build" / "build_clean.py", "build_clean_v14").builder()
    out = tmp_path / "clean.py"
    with contextlib.redirect_stdout(io.StringIO()):
        builder.build(V13 / "sheets" / "specv1_3.md", out)
    assert out.read_bytes() == (V14 / "clean.py").read_bytes(), "spec_v1_4/clean.py is out of date: rebuild it"


def test_spec_v1_3_and_its_cleaner_are_untouched():
    assert sha256(V13 / "clean.py") == V13_PIN


def test_the_pipeline_settings_keep_v1_3_until_the_pin_transition():
    """pipeline/clean.json keeps cleaner v1.3 until G1 and G2 move it together with cleaner_sha256 in
    teams/02-data-b/pipeline/pins_v1.json (#1502); this test changes with them."""
    settings = json.loads((TEAM / "pipeline" / "clean.json").read_text(encoding="utf-8"))
    assert (REPO / settings["clean"]).resolve() == (V13 / "clean.py").resolve()
    assert settings["clean_sha256"] == V13_PIN


def test_the_eleven_are_in_the_shards_pack_table_with_their_family_as_domain():
    packs = json.loads((TEAM / "shards" / "pack_table.json").read_text(encoding="utf-8"))["packs"]
    assert {p: packs[p]["domain"] for p in ELEVEN} == ELEVEN


def test_the_version_is_1_4(c):
    assert c.CLEANER_VERSION == "1.4"


def test_clean_py_differs_from_v1_3_only_in_the_version_the_shared_card_scopes_and_the_table():
    a = (V13 / "clean.py").read_text(encoding="utf-8").split("\n")
    b = (V14 / "clean.py").read_text(encoding="utf-8").split("\n")
    assert len(a) == len(b)
    starts = ("CLEANER_VERSION = ", '    "DA-E3-005": ', '    "DA-F1-007": ', "_FAMILY.update({'cadj-notebooks'")
    changed = [next((s for s in starts if x.startswith(s) and y.startswith(s)), x[:60]) for x, y in zip(a, b) if x != y]
    assert sorted(changed) == sorted(starts), changed  # one line each, and no other line


# --- the table ----------------------------------------------------------------------------------------------------------
def test_the_eleven_are_the_non_parquet_rows_that_v1_3_does_not_know(old):
    with NON_PARQUET.open(encoding="utf-8", newline="") as f:
        non_parquet = [r["pack_id"] for r in csv.DictReader(f)]
    assert [p for p in non_parquet if p not in old._FAMILY] == list(ELEVEN)


def test_the_table_is_v1_3s_38_packs_and_the_eleven(c, old):
    assert set(c._FAMILY) == set(old._FAMILY) | set(ELEVEN) and len(c._FAMILY) == 49 and not set(ELEVEN) & set(old._FAMILY)
    assert all(c._FAMILY[p] == old._FAMILY[p] for p in old._FAMILY)  # no pack changed family
    assert {p: c._FAMILY[p] for p in ELEVEN} == ELEVEN


def test_only_the_shared_cards_run_on_the_eleven(c):
    for rid, packs in c.SCOPE.items():
        if rid in SHARED_CARDS:
            assert packs == frozenset(c._FAMILY), rid
        else:
            assert not set(ELEVEN) & packs, rid


def test_every_rule_and_pipeline_is_as_in_v1_3_apart_from_the_eleven(c, old):
    assert list(c.SCOPE) == list(old.SCOPE)
    assert {rid: packs - set(ELEVEN) for rid, packs in c.SCOPE.items()} == old.SCOPE
    names = lambda m: {f: [r.__name__ for r in rules] for f, rules in m._PIPELINES.items()}  # noqa: E731
    assert names(c) == names(old)
    assert [f.__name__ for f in c._SHARED] == [f.__name__ for f in old._SHARED] == ["_shared_e3_005", "_shared_f1_007"]
    assert c.DEFERRED_RULES == old.DEFERRED_RULES and list(c.RULES) == list(old.RULES)


# --- the eleven are cleaned, not refused --------------------------------------------------------------------------------
@pytest.mark.parametrize("pack", sorted(ELEVEN))
def test_v1_3_refuses_the_pack_and_v1_4_cleans_it(c, old, pack):
    with pytest.raises(old.UnknownPackError):
        old.clean(doc(pack, "Some text."))
    c.check_packs([pack])
    assert c.clean(doc(pack, "Some text.")) == ("keep", "Some text.")


@pytest.mark.parametrize("pack", sorted(ELEVEN))
def test_a_key_and_an_address_are_masked_on_each_of_the_eleven(c, pack):
    key = "AK" + "IA" + "A1B2C3D4E5F6G7H8"
    address = "info" + "@" + "acme-corp.com"
    action, out = c.clean(doc(pack, f"Some text here.\n{key}\nWrite to {address} today.\nEnd of the document."))
    assert action == "fix" and key not in out and address not in out, out
    assert "<SECRET>" in out and "<EMAIL>" in out, out


def test_an_unknown_pack_is_still_refused(c):
    with pytest.raises(c.UnknownPackError, match="not in the cleaner's table"):
        c.clean(doc("ind-xx-indiccorp", "Some text."))
    c.check_packs(sorted(c._FAMILY))


def test_text_is_cleaned_as_in_v1_3_on_every_pack_v1_3_knew(c, old):
    texts = ["Call us on 020 7946 0958 about the 12 Baker Street office.", "Dr. A. Kumar, 14 MG Road, Bengaluru 560001, phone 98450 12345.",
             "Subscribe to our newsletter\n", "x = 1\nprint(x)  # a comment\n",
             "Some text here.\n" + "AK" + "IA" + "A1B2C3D4E5F6G7H8" + "\nWrite to " + "info" + "@" + "acme-corp.com today."]
    for pack in sorted(old._FAMILY):
        for text in texts:
            assert c.clean(doc(pack, text)) == old.clean(doc(pack, text)), (pack, text)
