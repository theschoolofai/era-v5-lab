"""DA-C7-004 (sci-finepdfs, image link to a missing file) also takes the target "image-url" (#1779): the link becomes its caption,
as for "image1.png", and a line of links with no caption goes. Real links and the word itself stay. The texts below are written
for this test; no pack text is used."""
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
    return load("spec_v1_5/clean.py", "clean15_c7i")


@pytest.fixture(scope="module")
def c14():
    return load("spec_v1_4/clean.py", "clean14_c7i")


def rule(c, text, pack=PACK):
    return c._sci_c7_004()({"doc_id": "x", "pack_id": pack, "lang_label": "en", "url": "https://example.org/a.pdf", "text": text})


# The five caption forms Team 1 read (72 of 72 right): full caption, text after the link, number only, short description, generic word.
FIXED = [
    ("Growth is shown below.\n\n![Figure 2. Growth of the cells at 37 °C over 48 h.](image-url)\n\nThe cells doubled.",
     "Growth is shown below.\n\nFigure 2. Growth of the cells at 37 °C over 48 h.\n\nThe cells doubled."),
    ("![Fig. 4](image-url) Capacity curves of the three cells at 25 °C.", "Fig. 4 Capacity curves of the three cells at 25 °C."),
    ("As shown in Figure 3.\n\n![Figure 3](image-url)\n\nFigure 3. Mean flow rate per month.",
     "As shown in Figure 3.\n\nFigure 3\n\nFigure 3. Mean flow rate per month."),
    ("![Annual Yields Graph](image-url)", "Annual Yields Graph"),
    ("| Total | 74 |\n\n![Image](image-url)\n\nSafety risks", "| Total | 74 |\n\nImage\n\nSafety risks"),
]


@pytest.mark.parametrize("text,want", FIXED, ids=["full-caption", "text-after-link", "number-only", "short-description", "generic-word"])
def test_an_image_url_link_becomes_its_caption(c15, text, want):
    assert rule(c15, text) == ("fix", want)


@pytest.mark.parametrize("text,want", FIXED)
def test_v1_4_and_v1_5_before_the_change_left_them(c14, text, want):   # the fixtures are real: the old target misses every one
    assert rule(c14, text) == ("keep", text)


def test_a_line_of_image_url_links_with_no_caption_goes(c15, c14):   # the second branch of the rule takes the new target too
    assert rule(c15, "Text.\n\n![](image-url)\n\nMore text.") == ("fix", "Text.\n\nMore text.")
    assert rule(c15, "Text.\n\n![ ](image-url) ![](image2.png)") == ("fix", "Text.")
    assert rule(c14, "Text.\n\n![](image-url)\n\nMore text.")[0] == "keep"


def test_both_forms_in_one_document_are_fixed(c15):   # 26 of the 56 documents have both; v1.5 left them half cleaned
    text = "![Particle sizes](image1.png)\n\n![Fig. 2. SEM image of the powder](image-url)"
    assert rule(c15, text) == ("fix", "Particle sizes\n\nFig. 2. SEM image of the powder")


def test_case_is_ignored_as_for_the_old_target(c15):
    assert rule(c15, "![Fig. 1](IMAGE-URL)") == ("fix", "Fig. 1")
    assert rule(c15, "![Fig. 1](Image1.PNG)") == ("fix", "Fig. 1")


@pytest.mark.parametrize("text", [
    "![logo](https://example.org/image-url)",   # a URL
    "![chart](figures/image-url)",              # a folder
    "[image](image-url)",                       # a plain link, not an image
    "the image-url field of the form",          # the word in prose
    "![x](image-url-2)", "![x](image-url.png)", "![x](image-urls)", "![x](my-image-url)", "![x](image-uri)", "![x](image_url)",
    "![x] (image-url)",                         # not a link: a space between ] and (
], ids=["url", "folder", "plain-link", "prose", "suffix", "extension", "plural", "prefix", "uri", "underscore", "space"])
def test_near_misses_are_kept_byte_for_byte(c15, text):
    assert rule(c15, text) == ("keep", text)


def test_the_old_forms_behave_as_before(c14, c15):   # the card's examples and the medicine sheet's tests
    for text in ("![Particle size distribution of CSP by LD](image1.png)", "![Figure 1-1: Power path of the LTC4061 charger](image)",
                 "Text.\n\n![](image)\n\nMore text.", "Text.\n\n![ ](image4.png) ![](image5.png)",
                 "The block diagram ![Figure 1-1: Power path](image) shows the charger.",
                 "![logo](https://example.org/logo.png)", "![chart](figures/chart1.png)", "[image](image1.png)", "an image of the cell"):
        assert rule(c15, text) == rule(c14, text), text


def test_other_packs_are_untouched(c15):
    text = "![Fig. 4](image-url) Capacity curves."
    assert rule(c15, text, pack="math-finemath") == ("keep", text)
    assert rule(c15, text, pack="sci-pes2o") == ("keep", text)


def test_idempotent(c15):
    once = rule(c15, "A.\n\n![x](image-url)\n\nB ![y](image-url) C\n\n![](image-url)")[1]
    assert once == "A.\n\nx\n\nB y C"
    assert rule(c15, once) == ("keep", once)


def test_the_whole_cleaner_fixes_the_link(c15):
    text = "Growth is shown below.\n\n![Figure 2. Growth of the cells.](image-url)\n\nThe cells doubled over 48 hours in the warm room."
    action, after = c15.clean({"doc_id": "x", "pack_id": PACK, "lang_label": "en", "url": "https://example.org/a.pdf", "text": text})
    assert action == "fix" and "image-url" not in after and "Figure 2. Growth of the cells." in after
