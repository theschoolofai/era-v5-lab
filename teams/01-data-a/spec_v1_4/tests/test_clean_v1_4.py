"""Tests of cleaner v1.4 (spec_v1_4/clean.py): cleaner v1.3 with the 11 non-parquet packs of the source list registered, and
the v1.4 cards: the e-mail card DA-F1-007 narrowed with TSAI's option A (#1449), and U+202F to a plain space on the English,
math and science packs (#1463).

Keys and addresses are built at run time from pieces, so none sits in the repository.
Run: python -m pytest teams/01-data-a/spec_v1_4/tests -q
"""
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import re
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
CARDS = {"DA-A1-007": "english", "DA-A1-008": "math", "DA-A1-009": "sci"}  # the v1.4 cards added, and their family
REPLACED = {"DA-F1-007": "_shared_f1_007"}  # the v1.4 card that replaces v1.3's card of the same ID, and its function
FACTORY = re.compile(r"^@cache\ndef (\w+)\(\):\n(.*?)(?=^\S)", re.S | re.M)  # a rule's function, to the next line in column 0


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
def test_clean_py_is_what_the_builder_makes_from_the_v1_3_sheet_and_the_v1_4_cards(tmp_path):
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


def test_every_rule_function_of_v1_3_but_the_e_mail_card_is_in_v1_4_byte_for_byte_and_only_the_cards_are_added():
    a = dict(FACTORY.findall((V13 / "clean.py").read_text(encoding="utf-8")))
    b = dict(FACTORY.findall((V14 / "clean.py").read_text(encoding="utf-8")))
    replaced = set(REPLACED.values())
    assert {name: b.get(name) for name in a if name not in replaced} == {name: x for name, x in a.items() if name not in replaced}
    assert all(name in b and b[name] != a[name] for name in replaced)
    added = sorted(set(b) - set(a))
    assert added == ["_english_a1_007", "_math_a1_008", "_sci_a1_009"]
    assert all("specv1_4_cards.md" in b[name].split("\n")[0] for name in added + sorted(replaced))


def test_outside_its_rule_functions_clean_py_differs_from_v1_3_only_in_these_lines():
    a = FACTORY.sub("", (V13 / "clean.py").read_text(encoding="utf-8")).split("\n")
    b = FACTORY.sub("", (V14 / "clean.py").read_text(encoding="utf-8")).split("\n")
    cards = [x for x in b if x.startswith(tuple(f'    "{rid}": ' for rid in CARDS))]  # their SCOPE and _RULE lines
    b = [x for x in b if x not in cards]
    assert len(cards) == 2 * len(CARDS) and len(a) == len(b)
    starts = ("Families: ", "CLEANER_VERSION = ", '    "DA-E3-005": ', '    "DA-F1-007": ', "_FAMILY.update({'cadj-notebooks'",
              '    "english": (', '    "math": (', '    "sci": (', "    return _run(doc, _code_a1_001, ")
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


def test_every_rule_and_pipeline_is_as_in_v1_3_apart_from_the_eleven_and_the_cards(c, old):
    assert [rid for rid in c.SCOPE if rid not in CARDS] == list(old.SCOPE)
    assert {rid: packs - set(ELEVEN) for rid, packs in c.SCOPE.items() if rid not in CARDS} == old.SCOPE
    names = lambda m: {f: [r.__name__ for r in rules if m._ID[r] not in CARDS] for f, rules in m._PIPELINES.items()}  # noqa: E731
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




# --- the v1.4 cards: U+202F becomes a plain space on the English, math and science packs (#1463) -----------------------
NNBSP, ZWNJ, ZWJ = chr(0x202F), chr(0x200C), chr(0x200D)
KSSA = chr(0x0915) + chr(0x094D) + ZWJ + chr(0x0937)  # ka, virama, ZWJ, ssa
NNBSP_TEXTS = [
    f"The fee was 10{NNBSP}000 rupees, paid on 5{NNBSP}May.\nThe school sent a note{NNBSP}: the term starts in June, and the"
    " fee covers books and meals.\nParents can pay in two parts.\nThe office is open from Monday to Friday, and letters can"
    " be sent to the school at any time of the year.\n",
    f"Each student reads one chapter a week.{NNBSP}\nThe teacher{NNBSP}checks the notes on Friday, and the class talks about"
    f" them on Monday.\nThe reading list is on the board, {ZWJ} and {ZWNJ} are kept.\nThe office is open from Monday to"
    " Friday, and letters can be sent to the school at any time of the year.\n",
]


def test_each_card_runs_first_in_its_family_on_the_packs_of_that_family_v1_3_knew(c, old):
    for rid, family in CARDS.items():
        assert c._PIPELINES[family][0] is c._RULE[rid], rid
        assert c.SCOPE[rid] == frozenset(p for p, f in old._FAMILY.items() if f == family), rid
        assert rid not in old.SCOPE and rid not in c.DEFERRED_RULES, rid


def test_a_card_changes_only_u202f_keeps_the_joiners_and_is_idempotent(c):
    text = f"a{NNBSP}b {KSSA} {chr(0x0930)}{ZWNJ}{chr(0x0941)} c{NNBSP}{NNBSP}d 10{NNBSP}000"
    for rid in CARDS:
        rule = c._RULE[rid]()
        pack = sorted(c.SCOPE[rid])[0]
        action, out = rule(doc(pack, text))
        assert (action, out) == ("fix", text.replace(NNBSP, " ")), rid
        assert (out.count(ZWNJ), out.count(ZWJ)) == (text.count(ZWNJ), text.count(ZWJ)) == (1, 1), rid
        assert rule(doc(pack, out)) == ("keep", out), rid
        assert rule(doc("code-python", text)) == ("keep", text), rid


@pytest.mark.parametrize("text", NNBSP_TEXTS)
def test_u202f_becomes_a_space_on_english_math_and_science_and_every_other_pack_is_as_in_v1_3(c, old, text):
    kept = set()
    for pack, family in sorted(old._FAMILY.items()):
        got = c.clean(doc(pack, text))
        if family in CARDS.values():  # v1.3's result on the mapped text; a drop returns the text as it came in
            action, out = old.clean(doc(pack, text.replace(NNBSP, " ")))
            assert got == (("drop", text) if action == "drop" else ("fix", out)), pack
            if action != "drop":
                assert NNBSP not in got[1], pack
                kept.add(family)
        else:
            assert got == old.clean(doc(pack, text)), pack
    assert kept == set(CARDS.values())


# --- DA-F1-007 narrowed with TSAI's option A (#1449): an address at a reserved example name is kept ----------------------
AT = "@"
KEPT = ["email" + AT + "example.com", "firstname.lastname" + AT + "example.org", "info" + AT + "example.com",
        "admin" + AT + "sub.example.net", "jane" + AT + "EXAMPLE.COM", "user" + AT + "host.example", "dev" + AT + "users.test",
        "x" + AT + "site.invalid", "root" + AT + "box.localhost", "12345+octocat" + AT + "users.noreply.github.com"]
MASKED = ["info" + AT + "acme-corp.com", "help" + AT + "uidai.gov.in", "cdr" + AT + "navy.mil", "jane.roe" + AT + "email.com",
          "me" + AT + "test.com", "you" + AT + "domain.com", "a" + AT + "notexample.com", "b" + AT + "example.com.evil.org",
          "c" + AT + "example.co", "d" + AT + "noreply.github.com", "e" + AT + "testing.com"]


def card_parts(module):
    """The e-mail card's pattern and file endings, read from its closures."""
    import inspect
    outer = inspect.getclosurevars(module._shared_f1_007()).nonlocals
    inner = inspect.getclosurevars(outer["medicine_f1"]).nonlocals
    return inner["EMAIL"], inspect.getclosurevars(inner["_mask"]).nonlocals["FILE_END"]


def test_the_e_mail_card_keeps_v1_3s_pattern_file_endings_scope_and_place(c, old):
    assert [(r.pattern, r.flags) for r in card_parts(c)] == [(r.pattern, r.flags) for r in card_parts(old)]
    assert c.SCOPE["DA-F1-007"] == frozenset(c._FAMILY) and c._SHARED[-1] is c._RULE["DA-F1-007"]
    assert "DA-F1-007" not in c.DEFERRED_RULES


@pytest.mark.parametrize("address", KEPT)
def test_an_address_at_a_reserved_example_name_is_kept_by_the_card_on_every_pack(c, address):
    text = f"Write to {address} today, or to {MASKED[0]}."
    for pack in sorted(c._FAMILY):
        action, out = c._RULE["DA-F1-007"]()(doc(pack, text))
        assert (action, out) == ("fix", text.replace(MASKED[0], "<EMAIL>")), (pack, out)


@pytest.mark.parametrize("address", MASKED)
def test_any_other_address_is_masked_by_the_card_on_every_pack(c, address):
    text = f"Write to {address} today."
    for pack in sorted(c._FAMILY):
        assert c._RULE["DA-F1-007"]()(doc(pack, text)) == ("fix", "Write to <EMAIL> today."), pack


def test_the_card_is_idempotent_and_leaves_file_names(c):
    card = c._RULE["DA-F1-007"]()
    text = " ".join(KEPT + MASKED) + " logo" + AT + "2x.png"
    action, out = card(doc("en-dclm", text))
    assert action == "fix" and out.count("<EMAIL>") == len(MASKED) and all(a in out for a in KEPT)
    assert "logo" + AT + "2x.png" in out and card(doc("en-dclm", out)) == ("keep", out)


@pytest.mark.parametrize("address", KEPT)
def test_on_every_pack_v1_3_knew_a_kept_address_changes_only_the_card_s_mask(c, old, address):
    """clean() gives v1.3's output, or v1.3's output with the card's <EMAIL> put back to the address. The second is the
    card's own change; the first is where an older rule decides first (it masks the address, or drops the document)."""
    text = f"Some text here.\nWrite to {address} today.\nEnd of the document."
    kept = set()
    for pack in sorted(old._FAMILY):
        got, ref = c.clean(doc(pack, text)), old.clean(doc(pack, text))
        if got != ref:
            out = ref[1].replace("<EMAIL>", address)
            assert ref[0] != "drop" and ref[1].count("<EMAIL>") == 1 and got == ("fix" if out != text else "keep", out), pack
            kept.add(old._FAMILY[pack])
    assert {"code", "code-adjacent"} <= kept, kept  # no older rule masks an address in prose on these packs
    if address.lower().endswith(("example.com", "example.org", "example.net")):  # FineWeb's placeholders are at these
        assert {"english", "indic"} <= kept, kept


@pytest.mark.parametrize("address", MASKED)
def test_on_every_pack_v1_3_knew_any_other_address_is_cleaned_as_in_v1_3(c, old, address):
    text = f"Some text here.\nWrite to {address} today.\nEnd of the document."
    for pack in sorted(old._FAMILY):
        assert c.clean(doc(pack, text)) == old.clean(doc(pack, text)), pack


@pytest.mark.parametrize("pack", sorted(ELEVEN))
def test_on_each_of_the_eleven_a_kept_address_stays_and_any_other_is_masked(c, pack):
    text = f"Some text here.\nWrite to {KEPT[0]} or {MASKED[3]} today.\nEnd of the document."
    assert c.clean(doc(pack, text)) == ("fix", text.replace(MASKED[3], "<EMAIL>")), pack
