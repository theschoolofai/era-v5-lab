"""F1 regression from #948: detect Latin ligatures without folding source text."""
import importlib.util
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def cleaner():
    path = Path(__file__).resolve().parents[1] / "clean.py"
    spec = importlib.util.spec_from_file_location("f1_ligature_cleaner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row(text, pack="math-megamath", lang="en"):
    return dict(doc_id="synthetic-ligature", pack_id=pack, lang_label=lang,
                text=text, url="")


@pytest.mark.parametrize("ligature", [chr(n) for n in range(0xFB00, 0xFB07)])
@pytest.mark.parametrize("position", ["start", "middle", "domain"])
def test_masks_whole_ligature_address_and_preserves_surroundings(cleaner, ligature, position):
    local = ligature + "jordan" if position == "start" else "jor" + ligature + "dan"
    domain = "mail" + ligature + ".io" if position == "domain" else "mail.io"
    email = local + "@" + domain
    prefix, suffix = "ﬁ formula x² = ½. Personal: ", " (ﬃ, Ａ, café)."
    text = prefix + email + suffix
    expected = prefix + "<EMAIL>" + suffix
    doc = row(text)
    assert cleaner.f1(doc) == ("fix", expected)
    assert cleaner.f1(row(expected)) == ("keep", expected)
    assert doc["text"] == text


@pytest.mark.parametrize("pack", ["math-finemath", "math-megamath", "sci-finepdfs",
                                  "ind-hi-fw2", "cadj-commits"])
def test_dispatch_masks_ligatures_on_supported_shared_paths(cleaner, pack):
    email = "jorﬁdan" + "@" + "mail.io"
    text = "Personal: " + email + "\n"
    assert cleaner.f1(row(text, pack)) == ("fix", "Personal: <EMAIL>\n")


def test_full_math_cleaner_masks_the_regression_shape(cleaner):
    text = "A mathematical discussion. Personal: jorﬁdan" + "@" + "mail.io\n"
    assert cleaner.clean(row(text)) == ("fix", "A mathematical discussion. Personal: <EMAIL>\n")


@pytest.mark.parametrize("pack", ["math-megamath", "ind-hi-fw2", "cadj-commits"])
@pytest.mark.parametrize("local,domain", [("oﬃce", "mail.io"),
                                          ("jordan", "example.com")])
def test_exempt_mailboxes_keep_the_original_spelling(cleaner, pack, local, domain):
    text = "ﬁ " + local + "@" + domain + "\n"
    assert cleaner.f1(row(text, pack)) == ("keep", text)


def test_personal_email_in_organisation_context_is_masked(cleaner):
    text = "University contact: jorﬁdan" + "@" + "mail.io"
    assert cleaner.f1(row(text)) == ("fix", "University contact: <EMAIL>")


def test_role_mailbox_with_a_ligature_stays_exempt_next_to_an_organisation_word(cleaner):
    # A role mailbox is kept whatever stands next to it. (The earlier version of this test kept a named person's address
    # because of the word "University"; #1154 changes that rule, so this test no longer depends on it.)
    text = "University contact: oﬃce" + "@" + "mail.io"
    assert cleaner.f1(row(text)) == ("keep", text)


def test_email_extension_does_not_exempt_an_adjacent_indic_phone(cleaner):
    email = "oﬃce" + "@" + "mail.io"
    assert cleaner.f1(row("9876543210 " + email, "ind-hi-fw2", "hi")) == (
        "fix", "<PHONE> " + email)


@pytest.mark.parametrize("text", ["ﬁgure ﬃ Ａ x² ½", "αλφαjordan" + "@" + "mail.io",
                                  "jordan" + "@" + "mail.ioαλφα"])
def test_does_not_fold_text_or_match_inside_other_unicode_words(cleaner, text):
    assert cleaner.f1(row(text)) == ("keep", text)


@pytest.mark.parametrize("pack", ["cadj-notebooks", "cadj-stackexchange", "ind-ml-fw2"])
def test_unsupported_packs_still_pass_through(cleaner, pack):
    text = "Personal: jorﬁdan" + "@" + "mail.io"
    assert cleaner.clean(row(text, pack)) == ("keep", text)


def test_code_masks_only_comments_and_strings_with_unicode_byte_offsets(cleaner):
    pytest.importorskip("tree_sitter_language_pack")
    email = "jorﬁdan" + "@" + "mail.io"
    text = '# ﬁrst\nowner = "' + email + '"\n# by ' + email + '\n'
    assert cleaner.f1(row(text, "code-python", "python")) == (
        "fix", text.replace(email, "<EMAIL>"))
    # Code syntax remains outside eligible tree-sitter spans, even with a hit.
    expression = email + "\n"
    assert cleaner.f1(row(expression, "code-python", "python")) == ("keep", expression)


# A top-level domain written as one ligature (TSAI re-check 2 Dec, point 1). Fake data only.
LIGATURES = [chr(n) for n in range(0xFB00, 0xFB07)]


@pytest.mark.parametrize("ligature", LIGATURES)
@pytest.mark.parametrize("pack,lang", [("math-megamath", "en"), ("math-finemath", "en"),
                                       ("sci-finepdfs", "en"), ("ind-hi-fw2", "hi"),
                                       ("cadj-commits", "en")])
def test_masks_an_address_whose_top_level_domain_is_one_ligature(cleaner, ligature, pack, lang):
    email = "name@helsinki." + ligature
    prefix, suffix = "Personal: ", " (ﬁgure, café).\n"
    doc = row(prefix + email + suffix, pack, lang)
    assert cleaner.f1(doc) == ("fix", prefix + "<EMAIL>" + suffix)
    assert doc["text"] == prefix + email + suffix


@pytest.mark.parametrize("ligature", LIGATURES)
def test_masks_ligature_top_level_domain_after_a_ligature_label(cleaner, ligature):
    text = "Personal: name@mail" + ligature + ".sub." + ligature + "\n"
    assert cleaner.f1(row(text)) == ("fix", "Personal: <EMAIL>\n")


def test_ligature_top_level_domain_is_masked_in_code_comments_and_strings(cleaner):
    pytest.importorskip("tree_sitter_language_pack")
    email = "name@helsinki." + chr(0xFB01)
    text = '# ﬁrst\nowner = "' + email + '"\n# by ' + email + '\n'
    assert cleaner.f1(row(text, "code-python", "python")) == (
        "fix", text.replace(email, "<EMAIL>"))


@pytest.mark.parametrize("pack", ["math-megamath", "ind-hi-fw2", "cadj-commits"])
@pytest.mark.parametrize("local,domain", [("info", "helsinki." + chr(0xFB01)),
                                          ("name", "example.com"),
                                          ("oﬃce", "helsinki." + chr(0xFB01))])
def test_exempt_mailboxes_stay_exempt_with_a_ligature_top_level_domain(cleaner, pack, local, domain):
    text = "ﬁ " + local + "@" + domain + "\n"
    for pattern in (cleaner._F1_EMAIL, cleaner._F1P_EMAIL):
        assert pattern.search(text).group(0) == local + "@" + domain
    assert cleaner.f1(row(text, pack))[0] == "keep"


@pytest.mark.parametrize("text", ["name@helsinki", "name@" + chr(0xFB01), "name@helsinki." + chr(0xFB01) + "1",
                                  "name@helsinki.1", "name@helsinki.α"])
def test_ligature_top_level_domain_does_not_widen_matching(cleaner, text):
    assert cleaner.f1(row(text)) == ("keep", text)


def test_ligature_top_level_domain_does_not_exempt_an_adjacent_indic_phone(cleaner):
    email = "name@helsinki." + chr(0xFB01)
    assert cleaner.f1(row("9876543210 " + email, "ind-hi-fw2", "hi")) == (
        "fix", "<PHONE> <EMAIL>")


# Lab rule 2 (NFC only, never NFKC; TSAI 28 Nov on #912 and #915). The ligature table is a compatibility fold of seven
# characters that keys the role and domain exemptions of a matched address, as the dedup key's fold does (TSAI 28 Nov
# on #898, ruling 3). It is never applied to the text. The no-NFKC test of #912 looks for NFKC/NFKD calls and 0xFEE0
# only, so these tests pin the table itself.
def test_ligature_fold_table_is_exactly_the_seven_ligatures_and_only_a_subset_of_nfkc(cleaner):
    import unicodedata
    table = cleaner._F1_EMAIL_LIGATURES
    assert sorted(table) == list(range(0xFB00, 0xFB07))
    for code, spelled in table.items():
        assert spelled == unicodedata.normalize("NFKC", chr(code))


@pytest.mark.parametrize("pack", ["math-megamath", "sci-finepdfs", "ind-hi-fw2", "cadj-commits"])
def test_ligatures_outside_the_masked_address_are_never_folded(cleaner, pack):
    lig = "".join(chr(n) for n in range(0xFB00, 0xFB07))
    text = lig + " name@helsinki." + chr(0xFB01) + " " + lig + " Ａ ½ x²\n"
    assert cleaner.f1(row(text, pack, "hi" if pack.startswith("ind") else "en")) == (
        "fix", lig + " <EMAIL> " + lig + " Ａ ½ x²\n")
