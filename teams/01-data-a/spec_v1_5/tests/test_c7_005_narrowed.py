"""DA-C7-005 (sci-finepdfs, near-empty document) narrowed to its card (#1779): a document under 250 characters is dropped only when its
body is gone, that is when it has fewer than 5 lowercase words. A short, complete document is kept byte for byte. The texts below are
written for this test; no pack text is used."""
import importlib.util
import pathlib

import pytest

TEAM = pathlib.Path(__file__).resolve().parents[2]
PACK = "sci-finepdfs"


def load(rel, name):
    spec = importlib.util.spec_from_file_location(name, TEAM / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def c15():
    return load("spec_v1_5/clean.py", "clean15_c7e")


@pytest.fixture(scope="module")
def c14():
    return load("spec_v1_4/clean.py", "clean14_c7e")


def rule(c, text, pack=PACK):
    return c._sci_c7_005()({"doc_id": "x", "pack_id": pack, "lang_label": "en", "url": "https://example.org/a.pdf", "text": text})


# Short and complete: each has its body. Lowercase words: 20, 15 and 5 (the limit itself).
SHORT_COMPLETE = ("Water boils at 100 degrees Celsius at sea level. At higher places the air pressure is lower, so water boils at a lower "
                  "temperature.")
CERTIFICATE = ("MEMBERSHIP CERTIFICATE\n\nThis is to certify that\n\nRiverside Garden Club\n\nis a registered member of the county horticulture "
               "association\n\nValid to\n31 March 2027\n\nMember number: 00417")
STAFF_TABLE = "STAFF OF THE CLINIC\n\n(including part time staff)\n\nNurses = 12\n\nDoctors = 7\n\nOther staff = 4\n\nTotal = 23"
# The card's disease: only a title or a header is left. Lowercase words: 0, 0 and 4.
TITLE_AND_DATE = "Riverside Garden Club Annual Show\n\nSaturday, 14 June 2025"
ORDER_OF_PLAY = "City Chess Open 2024\n\nORDER OF PLAY\n\nRound 3\n\nBoard 1\n\nWhite\n\nBlack\n\nResult\n\nChief Arbiter"
AGENDA_HEADER = "BOARD MEETING AGENDA\n\n12 May 2024, 9 am to noon\n\nRoom 4\n\nCall to Order"


@pytest.mark.parametrize("text", [SHORT_COMPLETE, CERTIFICATE, STAFF_TABLE], ids=["sentences", "certificate", "table-at-the-limit"])
def test_a_short_complete_document_is_kept_byte_for_byte(c15, text):
    assert len(text) < 250
    assert rule(c15, text) == ("keep", text)


@pytest.mark.parametrize("text", [SHORT_COMPLETE, CERTIFICATE, STAFF_TABLE])
def test_v1_4_and_v1_5_before_the_change_dropped_them(c14, text):   # the fixtures are real: the old medicine drops every one
    assert rule(c14, text)[0] == "drop"


def test_the_whole_cleaner_keeps_the_short_complete_document(c15):
    assert c15.clean({"doc_id": "x", "pack_id": PACK, "lang_label": "en", "url": "https://example.org/a.pdf", "text": SHORT_COMPLETE}) == (
        "keep", SHORT_COMPLETE)


@pytest.mark.parametrize("text", [TITLE_AND_DATE, ORDER_OF_PLAY, AGENDA_HEADER], ids=["title-and-date", "order-of-play", "four-lowercase-words"])
def test_a_document_whose_body_is_gone_is_still_dropped(c15, text):
    assert rule(c15, text)[0] == "drop"


# Each condition on its own.
def test_the_length_limit_is_unchanged(c15):
    assert rule(c15, "A" * 249)[0] == "drop"
    assert rule(c15, "A" * 250) == ("keep", "A" * 250)
    assert rule(c15, "  " + "A" * 249 + "\n")[0] == "drop"   # space at the start and end is not counted, as before
    long_header = "\n".join(f"TEAM {i} SCORE {i}" for i in range(30))   # no lowercase word, but long: kept as before
    assert len(long_header) >= 250 and rule(c15, long_header) == ("keep", long_header)


def test_the_lowercase_word_limit(c15):
    assert rule(c15, "Annual Report\n\nfour lowercase words here")[0] == "drop"
    assert rule(c15, "Annual Report\n\nfive lowercase words are here")[0] == "keep"


def test_what_counts_as_a_lowercase_word(c15):
    assert rule(c15, "Report: (one), two; three! four? five.")[0] == "keep"   # outer punctuation is removed
    assert rule(c15, "One Two Three Four Five Six Seven")[0] == "drop"         # capitalised words are titles
    assert rule(c15, "7am 9pm x2 a_b c-d e/f don't")[0] == "drop"              # digits, joiners and inner marks: not words of letters only
    assert rule(c15, "Το νερό βράζει στους εκατό βαθμούς.")[0] == "keep"       # a lowercase letter of any cased script counts


def test_a_script_without_case_is_dropped_as_before(c14, c15):   # side effect: Chinese has no lowercase, so a short document still drops
    text = "水在一百摄氏度时沸腾。"
    assert rule(c15, text)[0] == "drop" and rule(c14, text)[0] == "drop"


def test_other_packs_are_untouched(c15):
    assert rule(c15, TITLE_AND_DATE, pack="math-finemath") == ("keep", TITLE_AND_DATE)
    assert rule(c15, TITLE_AND_DATE, pack="sci-pes2o") == ("keep", TITLE_AND_DATE)


def test_the_narrowed_rule_drops_only_what_the_old_rule_dropped(c14, c15):
    texts = [SHORT_COMPLETE, CERTIFICATE, STAFF_TABLE, TITLE_AND_DATE, ORDER_OF_PLAY, AGENDA_HEADER, "A" * 249, "A" * 250, ""]
    for t in texts:
        assert not (rule(c15, t)[0] == "drop" and rule(c14, t)[0] != "drop"), t
