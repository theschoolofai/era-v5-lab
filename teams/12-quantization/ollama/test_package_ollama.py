"""Tests for the --card option of package_ollama.py (CPU only, no model, no network).

    python -m pytest teams/12-quantization/ollama/test_package_ollama.py -q

The packager writes the approved model card as README.md, removes its review record, and adds only the file table
to the "What is released" section. These tests use tiny cards in a temporary folder.
"""
import hashlib, json, subprocess, sys, types, unicodedata
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import package_ollama as po  # noqa: E402

SCRIPT = HERE / "package_ollama.py"
SKIP_REASON = "stand-in with random weights: no scores"
SHA_A, SHA_B = "0123456789abcdef" * 4, "fedcba9876543210" * 4
FILES = [{"format": "BF16", "file": "m-BF16.gguf", "bytes": 12_345_678_901, "sha256": SHA_A},
         {"format": "Q8_0", "file": "m-Q8_0.gguf", "bytes": 6_543_210_000, "sha256": SHA_B}]
TABLE = ("| File | Format | Size | sha256 |\n|---|---|---:|---|\n"
         f"| `m-BF16.gguf` | BF16 | 12.35 GB | `{SHA_A}` |\n"
         f"| `m-Q8_0.gguf` | Q8_0 | 6.54 GB | `{SHA_B}` |")
FRONT = "---\nlicense: apache-2.0\nlanguage: [en, hi]\npipeline_tag: text-generation\ntags: [gguf]\n---\n\n"
REVIEW = ("---\n\n## Review record (remove this section before publishing)\n\nStep 4: write `[number: waiting for TSAI]`.\n"
          "- [ ] a box, a [link](https://example.org) and [12 Nov 2026]\n")


def write(tmp_path, text, name="card.md"):
    p = tmp_path / name
    p.write_bytes(text.encode("utf-8") if isinstance(text, str) else text)
    return p


def refusal(path, draft=False):
    with pytest.raises(SystemExit) as e:
        po.load_card(path, draft)
    assert isinstance(e.value.code, str) and e.value.code.startswith("refusing: ")
    return e.value.code


def readme(tmp_path, src, draft=False):
    """The README text for a card text (load_card, then card_readme)."""
    return po.card_readme(po.load_card(write(tmp_path, src), draft)["text"], FILES)


# ---- (a) the whole path, byte for byte ---------------------------------------------------------------------
def test_full_card_exact_readme(tmp_path):
    body = ("# Model\n\nIntro.\n\n## What is released\n\nThe files below.\n\n## Sources\n\nSome sources.\n\n"
            "## How to cite\n\nCite me.\n")
    src = FRONT + body + "\n" + REVIEW
    card = po.load_card(write(tmp_path, src), draft=False)
    assert card["review_record_removed"] is True and card["placeholders"] == 0 and card["draft"] is False
    out = po.card_readme(card["text"], FILES)
    expected = (FRONT + "# Model\n\nIntro.\n\n## What is released\n\nThe files below.\n\n" + TABLE +
                "\n\n## Sources\n\nSome sources.\n\n## How to cite\n\nCite me.\n")
    assert out == expected
    assert out.startswith(FRONT)                     # front matter byte for byte
    assert "Review record" not in out and "\n---\n\n## " not in out


def test_table_goes_at_end_of_section_at_eof(tmp_path):
    src = FRONT + "## Intro\n\nHello.\n\n## What is released\n\nText A.\n\nText B.\n" + "\n" + REVIEW
    out = readme(tmp_path, src)
    assert out == FRONT + "## Intro\n\nHello.\n\n## What is released\n\nText A.\n\nText B.\n\n" + TABLE + "\n"


def test_table_in_empty_section_and_unseparated_next_heading(tmp_path):
    out = readme(tmp_path, FRONT + "## What is released\n## Next\n\nx\n")
    assert out == FRONT + "## What is released\n\n" + TABLE + "\n\n## Next\n\nx\n"
    out = readme(tmp_path, FRONT + "## What is released\ntext\n## Next\n")
    assert out == FRONT + "## What is released\ntext\n\n" + TABLE + "\n\n## Next\n"


def test_headings_in_code_fences_and_deeper_headings_are_not_section_ends(tmp_path):
    src = (FRONT + "## What is released\n\n```\n## not a heading\n```\n\n### Sub\n\ntext\n\n## Sources\n")
    out = readme(tmp_path, src)
    assert out == (FRONT + "## What is released\n\n```\n## not a heading\n```\n\n### Sub\n\ntext\n\n" + TABLE +
                   "\n\n## Sources\n")
    fenced = FRONT + "## What is released\n\n```\n## What is released\n```\n"       # only one real heading
    assert po.load_card(write(tmp_path, fenced, "f.md"), False)["placeholders"] == 0


def test_card_without_review_record_is_kept_whole(tmp_path):
    src = FRONT + "## What is released\n\ntext\n"
    card = po.load_card(write(tmp_path, src), False)
    assert card["review_record_removed"] is False and card["text"] == src


def test_review_record_removed_with_its_rule_only(tmp_path):
    # a rule that is not directly before the review record stays
    src = FRONT + "## What is released\n\ntext\n\n---\n\nafter rule\n\n" + REVIEW
    card = po.load_card(write(tmp_path, src), False)
    assert card["text"] == FRONT + "## What is released\n\ntext\n\n---\n\nafter rule\n"


# ---- review record: where it is cut, and what must not be left ----------------------------------------------
def test_review_record_cut_walks_back_over_several_blank_lines(tmp_path):
    src = FRONT + "## What is released\n\ntext\n\n\n\n---\n\n\n\n## Review record\n\nx\n"
    assert po.load_card(write(tmp_path, src), False)["text"] == FRONT + "## What is released\n\ntext\n"
    # several blank lines and no rule: only the blank lines go
    src = FRONT + "## What is released\n\ntext\n\n\n\n## Review record\n\nx\n"
    assert po.load_card(write(tmp_path, src), False)["text"] == FRONT + "## What is released\n\ntext\n"


@pytest.mark.parametrize("rule", ["---", "***", "___", "- - -"])
def test_rule_after_a_blank_line_goes_with_the_review_record(tmp_path, rule):
    src = FRONT + f"## What is released\n\ntext\n\n{rule}\n\n## Review record\n\nx\n"
    assert po.load_card(write(tmp_path, src), False)["text"] == FRONT + "## What is released\n\ntext\n"


# a `---` that does not follow a blank line is not a rule: it is left alone (it may underline the line above it)
@pytest.mark.parametrize("above", ["text", "- item\n  continued", "> quote\nlazy line", "| a | b |", "<div>x</div>"])
def test_dashes_without_a_blank_line_before_are_not_special_before_the_review_record(tmp_path, above):
    src = FRONT + f"## What is released\n\n{above}\n---\n\n## Review record\n\nx\n"
    assert po.load_card(write(tmp_path, src), False)["text"] == FRONT + f"## What is released\n\n{above}\n---\n"


def test_review_cut_never_removes_the_closing_line_of_the_header():
    # a blank line before the closing --- would make it look like a rule
    lines = ["---", "license: x", "", "---", "", "## Review record", "x"]
    out, removed = po._cut_review_record(lines, Path("c.md"))
    assert removed is True and out == ["---", "license: x", "", "---", ""]


@pytest.mark.parametrize("draft", [False, True])
def test_review_record_must_be_the_last_section(tmp_path, draft):
    base = FRONT + "## What is released\n\ntext\n\n"
    after = "\n## Sources\n\nSome sources.\n"
    msg = refusal(write(tmp_path, base + REVIEW + after), draft)
    assert "last section" in msg and "## Sources" in msg
    assert "last section" in refusal(write(tmp_path, base + REVIEW + "\n# Appendix\n", "a.md"), draft)
    # a deeper heading, and a ## heading inside a code fence, are part of the review record
    ok = po.load_card(write(tmp_path, base + REVIEW + "\n### Notes\n\n```\n## x\n```\n", "ok.md"), draft)
    assert ok["review_record_removed"] is True and "Notes" not in ok["text"]


@pytest.mark.parametrize("draft", [False, True])
def test_review_record_heading_left_over_is_refused(tmp_path, draft):
    base = FRONT + "## What is released\n\ntext\n\n"
    for n, h in enumerate(["### Review record", "# Review record", "## review record", "## Review records",
                           "#### Review record (old)", "   ### REVIEW RECORD"]):
        assert "Review record" in refusal(write(tmp_path, base + h + "\n\ntext\n", f"h{n}.md"), draft), h
    # a heading that only starts like it, mentions it later, or is code or a comment, is not a review record
    for n, h in enumerate(["## Review", "## Reviewers", "    ## Review record", "```\n## Review record\n```",
                           "### How the review record works", "## Notes on the Review record", "<!--\n## Review record\n-->",
                           "<!-- ## Review record -->"]):
        card = po.load_card(write(tmp_path, base + h + "\n\ntext\n", f"k{n}.md"), draft)
        assert card["review_record_removed"] is False and h in card["text"], h


def test_header_text_is_not_a_heading(tmp_path):
    # keys that mention it, and a `#` comment line of the header, are not headings
    src = FRONT.replace("tags: [gguf]", "# Review record of the header\ntags: [gguf, review record]") + \
        "## What is released\n\ntext\n"
    card = po.load_card(write(tmp_path, src), False)
    assert card["text"] == src and card["warnings"] == [] and card["review_record_removed"] is False


def test_review_record_with_trailing_spaces_and_indent_is_cut(tmp_path):
    for h in ("## Review record   ", " ## Review record", "   ## Review record ##", "## Review record:"):
        src = FRONT + "## What is released\n\ntext\n\n" + h + "\n\nx\n"
        assert po.load_card(write(tmp_path, src), False)["text"] == FRONT + "## What is released\n\ntext\n", h


# ---- (b) strict mode: placeholders -------------------------------------------------------------------------
GOOD = FRONT + "## What is released\n\nfine\n"
DRAFT = FRONT + "## What is released\n\n[text: waiting for Release]\n"     # a card --draft-card is for


@pytest.mark.parametrize("ph", ["[text: waiting for Release]", "[number: waiting for TSAI]", "[date: Waiting For TSAI]",
                                "[waiting for TSAI]", "[text: waiting for\nRelease, after TSAI decides]",
                                "[sha256: waiting for the Quantization lead]", "[Q8_0 size: waiting for the file table]",
                                "[text (hi): waiting for Release]", "[text-hi: waiting for Release]",
                                "[text_bn2: waiting for Release]", "[text: still waiting for TSAI]",
                                "[text: waiting\nfor TSAI]", "[text: waiting \n  for TSAI]", "[Waiting   for TSAI]",
                                "[number (M, 2026): waiting for TSAI: decision]"])
def test_strict_refuses_waiting_placeholder(tmp_path, ph):
    msg = refusal(write(tmp_path, GOOD + f"\nHello {ph} end.\n"))
    assert "card.md" in msg and "waiting for" in msg and "1 placeholder" in msg


def test_strict_counts_every_placeholder(tmp_path):
    msg = refusal(write(tmp_path, GOOD + "\n[a: waiting for X]\n[b: waiting for Y]\n[waiting for Z]\n"))
    assert "3 " in msg
    msg = refusal(write(tmp_path, GOOD + "\n[a b (c): waiting for X] [d-e: still waiting for Y]\n", "two.md"))
    assert "2 placeholder" in msg


def test_not_placeholders(tmp_path):
    src = (GOOD + "\nA [link](https://example.org/waiting-for-it) and a box:\n- [ ] done\nand [12 Nov 2026], "
           "and the word waiting for in prose, [bracket] and [text: waiting].\n"
           "[a] is waiting for [b], and [x]: waiting for [y].\n\n" + REVIEW)
    card = po.load_card(write(tmp_path, src), False)
    assert card["placeholders"] == 0


def test_placeholders_in_review_record_do_not_count(tmp_path):
    src = GOOD + "\n" + REVIEW + "\n[text: waiting for Release]\n"
    card = po.load_card(write(tmp_path, src), False)
    assert card["placeholders"] == 0 and card["review_record_removed"] is True


# ---- (b2) strict mode: TBD and TODO (TSAI, #1014) ----------------------------------------------------------
def others(tmp_path, body, draft=True, name="card.md"):
    return po.load_card(write(tmp_path, GOOD + body, name), draft)["other_placeholders"]


@pytest.mark.parametrize("body", ["Release date: TBD\n", "The licence is TODO.\n", "TBD\n", "TODO: ask TSAI\n",
                                  "Tokens: [TBD]\n", "Tokens: (TBD)\n", "TBD: number\n", "a/TBD/b\n",
                                  "TODO-list\n", "\u0c9a\u0cc1 TBD \u0c9a\u0cc1\n", "- TODO\n", "| TBD | 3 |\n"])
def test_tbd_and_todo_are_found(tmp_path, body):
    assert others(tmp_path, "\n" + body) == 1
    msg = refusal(write(tmp_path, GOOD + "\n" + body, "s.md"))
    assert "TBD" in msg or "TODO" in msg


def test_other_placeholders_are_counted_with_line_numbers_in_the_message(tmp_path):
    src = FRONT + "## What is released\n\nTBD here, TODO there.\nand TODO\nTBD\nTBD\n"
    msg = refusal(write(tmp_path, src))
    assert "5 `TBD`/`TODO` marker(s)" in msg
    assert "first `TBD` at line 10, `TODO` at line 10, `TODO` at line 11" in msg      # three are named, in text order
    assert "--draft-card only warns" in msg


def test_tbd_in_the_metadata_header_counts(tmp_path):
    src = FRONT.replace("apache-2.0", "TBD") + "## What is released\n\nfine\n"
    msg = refusal(write(tmp_path, src))
    assert "`TBD` at line 2" in msg


@pytest.mark.parametrize("body", ["```\nTBD\nTODO\n```\n", "~~~text\nTODO\n~~~\n", "   ```\nTBD\n   ```\n",
                                  "````\nTBD\n```\nTODO\n````\n"])
def test_tbd_and_todo_inside_a_code_fence_are_ignored(tmp_path, body):
    assert others(tmp_path, "\n" + body + "\nfine\n", draft=False) == 0


@pytest.mark.parametrize("body", ["<!-- TBD -->\n", "<!--\nTODO\nTBD\n-->\n", "text <!-- TODO --> text\n",
                                  "<!-- a --> <!-- TBD -->\n", "start <!-- TODO\nTBD\n--> end\n"])
def test_tbd_and_todo_inside_a_comment_are_ignored(tmp_path, body):
    assert others(tmp_path, "\n" + body, draft=False) == 0


def test_tbd_after_a_closed_fence_or_comment_counts_again(tmp_path):
    assert others(tmp_path, "\n```\nTBD\n```\nTODO\n<!-- TBD -->\nTBD\n") == 2


@pytest.mark.parametrize("word", ["tbd", "todo", "Tbd", "Todo", "to do", "To Do", "TODOS", "TBDs", "MYTODO", "ATBD",
                                  "TODO_LIST", "TBD2", "2TBD", "to-do", "T.B.D.", "TB D", "TO DO"])
def test_lowercase_and_longer_words_are_not_matched(tmp_path, word):
    assert others(tmp_path, f"\nThe {word} item, a {word}.\n", draft=False) == 0


def test_tbd_and_todo_in_the_review_record_do_not_count(tmp_path):
    card = po.load_card(write(tmp_path, GOOD + "\n" + REVIEW + "\nTBD and TODO\n"), False)
    assert card["other_placeholders"] == 0 and card["review_record_removed"] is True


def test_strict_refuses_tbd_even_with_no_waiting_placeholder(tmp_path):
    msg = refusal(write(tmp_path, GOOD + "\nLicence: TBD\n"))
    assert "card.md" in msg and "1 `TBD`/`TODO` marker(s)" in msg and "waiting for" not in msg


def test_draft_warns_about_tbd_and_counts_it_apart_from_waiting_for(tmp_path, capsys):
    card = po.load_card(write(tmp_path, GOOD + "\n[a: waiting for X]\nTBD and TODO\n"), draft=True)
    assert card["placeholders"] == 1 and card["other_placeholders"] == 2 and card["draft"] is True
    assert "TBD and TODO" in card["text"]                        # kept as written
    err = capsys.readouterr().err
    assert "2 `TBD`/`TODO` marker(s)" in err and "1 placeholder(s)" in err


# ---- (c) draft mode ----------------------------------------------------------------------------------------
def test_draft_accepts_placeholders_and_counts(tmp_path, capsys):
    card = po.load_card(write(tmp_path, GOOD + "\n[a: waiting for X]\n[b: waiting for\nY]\n"), draft=True)
    assert card["placeholders"] == 2 and card["draft"] is True
    assert "[a: waiting for X]" in card["text"]       # kept as written


# ---- (d) unreadable cards ----------------------------------------------------------------------------------
@pytest.mark.parametrize("draft", [False, True])
def test_missing_empty_and_invalid_utf8_refused(tmp_path, draft):
    assert "none.md" in refusal(tmp_path / "none.md", draft)
    assert "empty" in refusal(write(tmp_path, "", "e.md"), draft)
    assert "empty" in refusal(write(tmp_path, " \n\n", "w.md"), draft)
    assert "UTF-8" in refusal(write(tmp_path, b"---\n\xff\xfe\n---\n## What is released\n", "bad.md"), draft)
    assert "not a file" in refusal(tmp_path, draft)


# ---- (e) What is released heading --------------------------------------------------------------------------
@pytest.mark.parametrize("draft", [False, True])
def test_zero_or_two_what_is_released_headings_refused(tmp_path, draft):
    assert "What is released" in refusal(write(tmp_path, FRONT + "## Intro\n\nx\n", "z.md"), draft)
    two = FRONT + "## What is released\n\na\n\n## What is released\n\nb\n"
    assert "2" in refusal(write(tmp_path, two, "t.md"), draft)
    # a deeper heading or a different spelling is not the section
    assert refusal(write(tmp_path, FRONT + "### What is released\n", "h3.md"), draft)
    assert refusal(write(tmp_path, FRONT + "## What is Released\n", "case.md"), draft)
    assert refusal(write(tmp_path, FRONT + "    ## What is released\n", "code.md"), draft)     # 4 spaces: code
    assert refusal(write(tmp_path, FRONT + "## What is released today\n", "more.md"), draft)


def test_what_is_released_inside_review_record_does_not_count(tmp_path):
    src = GOOD + "\n---\n\n## Review record (remove this section before publishing)\n\n### What is released\n\nnote\n"
    assert po.load_card(write(tmp_path, src), False)["review_record_removed"] is True


@pytest.mark.parametrize("heading", ["## What is released", "## What is released   ", " ## What is released",
                                     "   ## What is released ##"])
def test_what_is_released_heading_spellings(tmp_path, heading):
    out = readme(tmp_path, FRONT + heading + "\n\ntext\n\n## Next\n")
    assert out == FRONT + heading + "\n\ntext\n\n" + TABLE + "\n\n## Next\n"


# ---- (f) metadata header -----------------------------------------------------------------------------------
def test_missing_front_matter_strict_refused_draft_warned(tmp_path, capsys):
    p = write(tmp_path, "# Card\n\n## What is released\n\ntext\n")
    msg = refusal(p)
    assert "metadata header" in msg
    card = po.load_card(p, draft=True)
    assert card["warnings"] and "metadata header" in card["warnings"][0]
    assert "metadata header" in capsys.readouterr().err


@pytest.mark.parametrize("key", ["license", "language", "pipeline_tag", "tags"])
def test_each_front_matter_key_required(tmp_path, key, capsys):
    lines = [l for l in FRONT.splitlines() if not l.startswith(key + ":")]
    p = write(tmp_path, "\n".join(lines) + "\n\n## What is released\n\nx\n")
    assert key in refusal(p)
    card = po.load_card(p, draft=True)
    assert any(key in w for w in card["warnings"]) and key in capsys.readouterr().err


def test_front_matter_must_be_closed_and_at_the_top(tmp_path):
    assert refusal(write(tmp_path, "---\nlicense: x\nlanguage: x\npipeline_tag: x\ntags: x\n\n## What is released\n"))
    assert refusal(write(tmp_path, "\n" + FRONT + "## What is released\n", "lead.md"))
    # keys that are not at the top level of the header do not count
    nested = "---\nname:\n  license: a\n  language: b\n  pipeline_tag: c\n  tags: d\n---\n\n## What is released\n"
    assert "license" in refusal(write(tmp_path, nested, "n.md"))


def test_front_matter_opener_and_closer_are_exactly_three_dashes(tmp_path, capsys):
    body = "license: x\nlanguage: x\npipeline_tag: x\ntags: x\n"
    tail = "\n## What is released\n\ntext\n"
    msg = refusal(write(tmp_path, "--- \n" + body + "---\n" + tail, "open.md"))
    assert "no metadata header" in msg and po._header_end(["--- ", "license: x", "---"]) is None
    msg = refusal(write(tmp_path, "---\n" + body + "--- \n" + tail, "close.md"))
    assert "not closed" in msg and "---" in msg
    msg = refusal(write(tmp_path, "---\n" + body + "----\n" + tail, "four.md"))
    assert "not closed" in msg
    card = po.load_card(write(tmp_path, "---\n" + body + "--- \n" + tail, "close2.md"), draft=True)    # draft: a warning
    assert any("not closed" in w for w in card["warnings"]) and "not closed" in capsys.readouterr().err


@pytest.mark.parametrize("empty", ["", " ", "\"\"", "''", "~", "null", "Null", "NULL", "[]", "{}", " # a comment"])
def test_front_matter_key_with_empty_value_refused(tmp_path, capsys, empty):
    src = FRONT.replace("license: apache-2.0", "license:" + empty) + "## What is released\n\ntext\n"
    msg = refusal(write(tmp_path, src))
    assert "`license:` with no value" in msg
    card = po.load_card(write(tmp_path, src, "d.md"), draft=True)
    assert any("license" in w and "no value" in w for w in card["warnings"])
    assert "no value" in capsys.readouterr().err


def test_front_matter_value_on_following_lines_is_a_value(tmp_path):
    src = ("---\nlicense: mit\nlanguage:\n  - en\n  - hi\npipeline_tag: text-generation\ntags:\n- gguf\n---\n\n"
           "## What is released\n\ntext\n")
    assert po.load_card(write(tmp_path, src), False)["warnings"] == []
    src = src.replace("tags:\n- gguf\n", "tags:\n\n")                   # nothing under it
    assert "`tags:` with no value" in refusal(write(tmp_path, src, "e.md"))


# ---- (g) text is never normalised ---------------------------------------------------------------------------
# Bengali YA+NUKTA, DDA+NUKTA, DDHA+NUKTA, Gurmukhi SHA and ZA (precomposed and split), Malayalam chillu N (atomic and as
# a sequence), ligature, circled digit, Angstrom (precomposed and A + ring). Written as escapes: this file stays NFC.
INDIC_PARTS = ("\u09df", "\u09af\u09bc", "\u09a1\u09bc", "\u09a2\u09bc", "\u0a36", "\u0a38\u0a3c", "\u0a5b",
               "\u0a1c\u0a3c", "\u0d7b", "\u0d28\u0d4d\u200d", "\ufb01", "\u2460", "\xc5", "A\u030a")
INDIC = " ".join(INDIC_PARTS)


def test_this_file_is_nfc():
    text = Path(__file__).read_text(encoding="utf-8")
    assert unicodedata.normalize("NFC", text) == text and text.isascii()


def test_indic_text_byte_equal(tmp_path):
    src = FRONT + f"## Intro\n\n{INDIC}\n\n## What is released\n\n{INDIC}\n\n## Sources\n\n{INDIC}\n\n" + REVIEW
    out = po.card_readme(po.load_card(write(tmp_path, src), False)["text"], FILES)
    assert out == FRONT + (f"## Intro\n\n{INDIC}\n\n## What is released\n\n{INDIC}\n\n" + TABLE + f"\n\n## Sources\n\n{INDIC}\n")
    assert unicodedata.normalize("NFC", INDIC) != INDIC and unicodedata.normalize("NFKC", INDIC) != INDIC
    for ch in INDIC_PARTS:                    # every sequence is in the README as often as in the card, unchanged
        assert out.count(ch) == src.count(ch) == 3, ascii(ch)


def test_crlf_and_bom_become_lf(tmp_path):
    src = (FRONT + "## What is released\n\ntext \u09af\u09bc\n\n## Sources\n\nx\n").replace("\n", "\r\n")
    p = write(tmp_path, b"\xef\xbb\xbf" + src.encode("utf-8"))
    card = po.load_card(p, False)
    out = po.card_readme(card["text"], FILES)
    assert "\r" not in out and "\ufeff" not in out and out.startswith("---\nlicense")
    assert out == FRONT + "## What is released\n\ntext \u09af\u09bc\n\n" + TABLE + "\n\n## Sources\n\nx\n"
    # the checksum is of the file as it was given
    assert card["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()


def test_lone_cr_becomes_lf(tmp_path):
    src = (FRONT + "## What is released\n\ntext\n\n## Sources\n\nx\n").replace("\n", "\r")
    out = readme(tmp_path, src)
    assert "\r" not in out and out == FRONT + "## What is released\n\ntext\n\n" + TABLE + "\n\n## Sources\n\nx\n"


# ---- (h) the file table ------------------------------------------------------------------------------------
def test_file_table_full_hash_and_gb():
    t = po.file_table(FILES)
    assert t == TABLE
    assert SHA_A in t and SHA_B in t and "12.35 GB" in t and "6.54 GB" in t and "\u2026" not in t
    assert "0.01 GB" in po.file_table([dict(FILES[0], bytes=5_000_000)])


# ---- where the table goes: the end of the section --------------------------------------------------------------
def test_section_ends_at_a_level_1_or_2_atx_heading(tmp_path):
    t = TABLE
    assert readme(tmp_path, FRONT + "## What is released\n\ntext\n\n# Other\n\nx\n") == \
        FRONT + "## What is released\n\ntext\n\n" + t + "\n\n# Other\n\nx\n"
    # up to 3 spaces of indent is still a heading, 4 is code; a level 3 heading is inside the section
    assert readme(tmp_path, FRONT + "## What is released\n\ntext\n\n   # Other\n") == \
        FRONT + "## What is released\n\ntext\n\n" + t + "\n\n   # Other\n"
    assert readme(tmp_path, FRONT + "## What is released\n\ntext\n\n    # code\n\n## Next\n") == \
        FRONT + "## What is released\n\ntext\n\n    # code\n\n" + t + "\n\n## Next\n"
    assert readme(tmp_path, FRONT + "## What is released\n\ntext\n\n### Sub\n\nmore\n\n## Next\n") == \
        FRONT + "## What is released\n\ntext\n\n### Sub\n\nmore\n\n" + t + "\n\n## Next\n"


def test_setext_headings_are_not_recognised(tmp_path):
    # documented limit: the card uses ATX headings. A text line over === or --- does not end the section
    t = TABLE
    src = FRONT + "## What is released\n\ntext\n\nNext\n====\n\nx\n\n## Last\n"
    assert readme(tmp_path, src) == FRONT + "## What is released\n\ntext\n\nNext\n====\n\nx\n\n" + t + "\n\n## Last\n"
    src = FRONT + "## What is released\n\ntext\n\nSources\n---\n\nx\n\n## Last\n"
    assert readme(tmp_path, src) == FRONT + "## What is released\n\ntext\n\nSources\n---\n\nx\n\n" + t + "\n\n## Last\n"
    # and "What is released" over a line is not the section
    assert "What is released" in refusal(write(tmp_path, FRONT + "What is released\n----------\n\ntext\n"))


# a `---` line is a rule only after a blank line; otherwise it is plain text and the table goes after it
@pytest.mark.parametrize("above", ["- item\n  continued", "> quote\nlazy line", "| a | b |", "<div>x</div>", "text"])
def test_dashes_without_a_blank_line_before_are_not_the_end_rule(tmp_path, above):
    assert readme(tmp_path, FRONT + f"## What is released\n\n{above}\n---\n\n## Sources\n") == \
        FRONT + f"## What is released\n\n{above}\n---\n\n" + TABLE + "\n\n## Sources\n"
    assert readme(tmp_path, FRONT + "## What is released\n---\n\n## Sources\n") == \
        FRONT + "## What is released\n---\n\n" + TABLE + "\n\n## Sources\n"


@pytest.mark.parametrize("rule", ["---", "***", "___", "- - -", "-----"])
def test_table_goes_before_a_closing_rule_of_the_section(tmp_path, rule):
    assert readme(tmp_path, FRONT + f"## What is released\n\ntext\n\n{rule}\n\n## Sources\n\nx\n") == \
        FRONT + f"## What is released\n\ntext\n\n" + TABLE + f"\n\n{rule}\n\n## Sources\n\nx\n"
    assert readme(tmp_path, FRONT + f"## What is released\n\ntext\n\n{rule}\n") == \
        FRONT + f"## What is released\n\ntext\n\n" + TABLE + f"\n\n{rule}\n"
    # a rule in the middle of the section is not the end
    assert readme(tmp_path, FRONT + f"## What is released\n\na\n\n{rule}\n\nb\n\n## Sources\n") == \
        FRONT + f"## What is released\n\na\n\n{rule}\n\nb\n\n" + TABLE + "\n\n## Sources\n"


def test_table_before_rule_with_more_blank_lines_keeps_them(tmp_path):
    assert readme(tmp_path, FRONT + "## What is released\n\ntext\n\n\n---\n") == \
        FRONT + "## What is released\n\ntext\n\n" + TABLE + "\n\n\n---\n"
    assert readme(tmp_path, FRONT + "## What is released\n\n---\n\n## Next\n") == \
        FRONT + "## What is released\n\n" + TABLE + "\n\n---\n\n## Next\n"


# ---- code fences ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("fence, close", [("```", "```"), ("~~~", "~~~"), ("   ```", "   ```"), ("  ~~~", "~~~"),
                                           ("````", "`````"), ("```python", "```")])
def test_heading_inside_a_fence_does_not_end_the_section(tmp_path, fence, close):
    inner = f"{fence}\n## in code\n# also\n{close}\n\ntext\n\n"
    out = readme(tmp_path, FRONT + f"## What is released\n\n{inner}## Sources\n")
    assert out == FRONT + f"## What is released\n\n{inner}" + TABLE + "\n\n## Sources\n"


def test_fence_is_closed_only_by_its_own_character_length_and_bare_line(tmp_path):
    def check(open_, mid, close):
        src = FRONT + f"## What is released\n\n{open_}\n{mid}\n## in code\n{close}\n\ntext\n\n## Sources\n"
        assert readme(tmp_path, src) == (FRONT + f"## What is released\n\n{open_}\n{mid}\n## in code\n{close}\n\ntext\n\n" +
                                         TABLE + "\n\n## Sources\n"), (open_, mid, close)
    check("```", "~~~", "```")                  # the other character does not close it
    check("~~~", "```", "~~~")
    check("````", "```", "````")                # a shorter fence does not close it
    check("```", "```python", "```")            # a fence with an info string does not close it
    check("   ```", "    ```", "   ```")         # nor an indented-by-4 line (code)
    # a 4-space-indented fence is not a fence: its heading is a heading
    src = FRONT + "## What is released\n\n    ```\n\ntext\n\n## Sources\n\n```\n"
    assert readme(tmp_path, src) == FRONT + "## What is released\n\n    ```\n\ntext\n\n" + TABLE + "\n\n## Sources\n\n```\n"


def test_unclosed_fence_swallows_the_rest(tmp_path):
    src = FRONT + "## What is released\n\ntext\n\n```\n## in code\n"
    assert readme(tmp_path, src) == FRONT + "## What is released\n\ntext\n\n```\n## in code\n\n" + TABLE + "\n"


def test_backtick_line_with_a_backtick_in_its_info_is_not_a_fence(tmp_path):
    # ```code``` at the start of a line is inline code, not an opening fence: the heading after it is a heading
    src = FRONT + "## What is released\n\n```code``` is inline.\n\n## Sources\n\n```\n## in code\n```\n"
    assert readme(tmp_path, src) == (FRONT + "## What is released\n\n```code``` is inline.\n\n" + TABLE +
                                     "\n\n## Sources\n\n```\n## in code\n```\n")
    # a tilde fence may have a backtick in its info
    src = FRONT + "## What is released\n\n~~~ a`b\n## in code\n~~~\n\n## Sources\n"
    assert readme(tmp_path, src) == FRONT + "## What is released\n\n~~~ a`b\n## in code\n~~~\n\n" + TABLE + "\n\n## Sources\n"


@pytest.mark.parametrize("comment", ["<!-- ## Sources -->", "<!--\n## Sources\n# Other\n-->", "<!-- a -->\n<!-- b\n## Sources\n-->",
                                     "<!-- one --> <!-- two\n## Sources\n-->"])
def test_headings_inside_html_comments_are_ignored(tmp_path, comment):
    src = FRONT + f"## What is released\n\ntext\n\n{comment}\n\nmore\n\n## Real\n"
    assert readme(tmp_path, src) == FRONT + f"## What is released\n\ntext\n\n{comment}\n\nmore\n\n" + TABLE + "\n\n## Real\n"


def test_comment_spans_and_a_heading_on_the_same_line(tmp_path):
    # a closed comment on a heading line leaves the heading; an open one hides the rest of that line and the next lines
    out = readme(tmp_path, FRONT + "## What is released <!-- note -->\n\ntext\n\n## Real <!-- open\n## hidden\n-->\n\n## End\n")
    assert out == FRONT + "## What is released <!-- note -->\n\ntext\n\n" + TABLE + "\n\n## Real <!-- open\n## hidden\n-->\n\n## End\n"
    # a review record heading in a comment is not one, and the real one after the comment is cut
    src = FRONT + "## What is released\n\ntext\n\n<!--\n## Review record\n-->\n\n## Review record\n\nx\n"
    assert po.load_card(write(tmp_path, src), False)["text"] == FRONT + "## What is released\n\ntext\n\n<!--\n## Review record\n-->\n"
    # a comment that is never closed hides everything after it
    src = FRONT + "## What is released\n\ntext\n\n<!-- never closed\n\n## Review record\n"
    assert po.load_card(write(tmp_path, src), False)["review_record_removed"] is False


def test_review_heading_inside_a_fence_is_not_a_review_record(tmp_path):
    src = FRONT + "## What is released\n\ntext\n\n```\n## Review record\n```\n"
    card = po.load_card(write(tmp_path, src), False)
    assert card["review_record_removed"] is False and card["text"] == src


# ---- the guards of card_readme ------------------------------------------------------------------------------------
@pytest.mark.parametrize("text", ["# x\n\n## Intro\n", "## What is released\n\na\n\n## What is released\n\nb\n"])
def test_card_readme_guard_needs_exactly_one_released_heading(text):
    with pytest.raises(ValueError, match="exactly one"):
        po.card_readme(text, FILES)


def test_card_readme_always_ends_with_one_newline():
    out = po.card_readme(FRONT + "## What is released\n\ntext", FILES)
    assert out == FRONT + "## What is released\n\ntext\n\n" + TABLE + "\n"
    out = po.card_readme(FRONT + "## What is released", FILES)
    assert out == FRONT + "## What is released\n\n" + TABLE + "\n"
    out = po.card_readme(FRONT + "## What is released\n\ntext\n\n---", FILES)
    assert out == FRONT + "## What is released\n\ntext\n\n" + TABLE + "\n\n---\n"
    assert po.card_readme(FRONT + "## What is released\n\ntext\n\n## Next", FILES).endswith("## Next\n")


# ---- the packager end to end (conversion and quantization replaced) ------------------------------------------
@pytest.fixture
def packager(tmp_path, monkeypatch):
    hf = tmp_path / "hf"
    hf.mkdir()
    (hf / "config.json").write_text(json.dumps({"max_position_embeddings": 512}))
    (hf / "model.safetensors").write_bytes(b"weights")
    tok = tmp_path / "tokenizer.json"
    tok.write_text("{}")
    fake = types.ModuleType("convert_frozen")
    converted = []

    def convert_frozen(hf_dir, tok_file, tok_sha, llama_cpp, out, work, python=None):
        converted.append(out)
        Path(out).write_bytes(b"GGUF" * 1000)
    fake.convert_frozen = convert_frozen
    monkeypatch.setitem(sys.modules, "convert_frozen", fake)

    def run(*extra, out=None, skip=True):
        """skip: pass --skip-ship-check (the tests of the cards and files have no scores), unless the test brings --ship-rows or
        its own --skip-ship-check. A run with --card and without --draft-card is a real release (finished card), which cannot skip and needs --model-id: it gets
        ship rows for the BF16 file the fake converter writes (scored sha256 and model "m" recorded)."""
        out = out or tmp_path / "release"
        real_release = "--card" in extra and "--draft-card" not in extra
        if "--ship-rows" in extra or "--skip-ship-check" in extra or not skip:
            gate = []
        elif real_release:
            gate = ["--ship-rows", str(release_rows(tmp_path, monkeypatch)), "--model-revision", "a" * 40]
        else:
            gate = ["--skip-ship-check", SKIP_REASON]
        if real_release and "--model-id" not in extra:
            gate += ["--model-id", "m"]                 # a real release needs --model-id
        argv = ["package_ollama.py", "--hf-dir", str(hf), "--tokenizer", str(tok), "--tokenizer-sha256", "0" * 64,
                "--llama-cpp", str(tmp_path), "--convert-python", sys.executable, "--out", str(out), "--name", "m",
                "--repo", "org/m", "--formats", "BF16", *gate, *extra, "--remap"]
        monkeypatch.setattr(sys, "argv", argv)
        po.main()
        return out
    run.tmp = tmp_path
    run.monkeypatch = monkeypatch
    run.converted = converted
    return run


def test_main_with_card(packager, capsys):
    card = write(packager.tmp, FRONT + "## What is released\n\ntext\n\n## Sources\n\ns\n\n" + REVIEW)
    out = packager("--card", str(card))
    raw = (out / "release.json").read_text()
    release = json.loads(raw)
    sha = hashlib.sha256(card.read_bytes()).hexdigest()
    # the card's file name, never the path it was given: release.json is uploaded
    assert release["card"] == {"source": "card.md", "sha256": sha, "draft": False, "placeholders": 0,
                               "other_placeholders": 0, "review_record_removed": True}
    assert str(card) not in raw and str(packager.tmp / "card.md") not in raw
    f = release["files"][0]
    readme_text = (out / "README.md").read_bytes().decode("utf-8")
    assert readme_text == (FRONT + "## What is released\n\ntext\n\n" + po.file_table(release["files"]) + "\n\n## Sources\n\ns\n")
    assert f["sha256"] in readme_text and "Review record" not in readme_text and b"\r" not in (out / "README.md").read_bytes()
    printed = capsys.readouterr().out
    assert "card.md" in printed and sha in printed and "file table in What is released" in printed
    assert str(packager.tmp / "card.md") not in printed and "not for upload" not in printed


def test_card_source_is_repo_relative_inside_the_repo_else_the_name(packager, monkeypatch):
    (packager.tmp / "sub").mkdir()
    inside = write(packager.tmp / "sub", GOOD)
    monkeypatch.setattr(po, "REPO_ROOT", packager.tmp)
    assert po.load_card(inside, False)["source"] == "sub/card.md"
    monkeypatch.chdir(packager.tmp)
    assert po.load_card(Path("sub/../sub/card.md"), False)["source"] == "sub/card.md"
    monkeypatch.setattr(po, "REPO_ROOT", packager.tmp / "elsewhere")        # the card is outside the repository
    assert po.load_card(inside, False)["source"] == "card.md"
    monkeypatch.setattr(po, "REPO_ROOT", None)                              # no repository (an unpacked copy)
    assert po.load_card(inside, False)["source"] == "card.md"
    assert str(packager.tmp) not in po.load_card(inside, False)["source"]


def test_main_with_draft_card_reports_placeholders(packager, capsys):
    card = write(packager.tmp, FRONT + "## What is released\n\n[text: waiting for Release]\n")
    out = packager("--card", str(card), "--draft-card")
    release = json.loads((out / "release.json").read_text())
    assert release["card"]["draft"] is True and release["card"]["placeholders"] == 1
    assert "1 placeholder" in capsys.readouterr().out


def test_main_with_draft_card_reports_tbd_apart_in_release_json(packager, capsys):
    card = write(packager.tmp, FRONT + "## What is released\n\n[text: waiting for Release]\nTBD, TODO\n")
    out = packager("--card", str(card), "--draft-card")
    release = json.loads((out / "release.json").read_text())
    assert release["card"]["placeholders"] == 1 and release["card"]["other_placeholders"] == 2
    assert "1 placeholder(s) and 2 TBD/TODO left" in capsys.readouterr().out


def test_main_strict_with_tbd_creates_nothing(packager):
    card = write(packager.tmp, GOOD + "\nTBD\n")
    with pytest.raises(SystemExit) as e:
        packager("--card", str(card))
    assert str(e.value.code).startswith("refusing: ") and "`TBD` at line" in str(e.value.code)
    assert not (packager.tmp / "release").exists()


def test_main_with_card_writes_lf_even_if_platform_would_not(packager):
    card = write(packager.tmp, (FRONT + "## What is released\n\ntext\n").replace("\n", "\r\n"))
    out = packager("--card", str(card))
    assert b"\r" not in (out / "README.md").read_bytes()


@pytest.mark.parametrize("with_card", [True, False])
def test_readme_is_written_with_newline_lf_and_utf8(packager, monkeypatch, with_card):
    # on Windows a text-mode write turns \n into \r\n unless newline="\n": check the argument, as no platform here differs
    calls = []
    orig = Path.write_text

    def spy(self, data, *args, **kw):
        calls.append((self.name, args, kw))
        return orig(self, data, *args, **kw)
    monkeypatch.setattr(Path, "write_text", spy)
    extra = ("--card", str(write(packager.tmp, GOOD))) if with_card else ()
    out = packager(*extra)
    readme_calls = [(a, kw) for n, a, kw in calls if n == "README.md"]
    assert len(readme_calls) == 1
    args, kw = readme_calls[0]
    assert kw.get("newline") == "\n" and (kw.get("encoding") == "utf-8" or "utf-8" in args)
    assert b"\r" not in (out / "README.md").read_bytes()


def test_rerun_with_card_reuses_the_gguf_files_of_the_job_run(packager):
    # run_ollama_job.py runs the packager without --card; the release README comes from a rerun with --card on the
    # same folder: the GGUF files are kept (the stamp of the sources matches), only README.md and release.json change
    out = packager()
    before = {p.name: p.read_bytes() for p in out.glob("*.gguf")}
    assert json.loads((out / "release.json").read_text())["card"] is None and len(packager.converted) == 1
    packager("--card", str(write(packager.tmp, GOOD)))
    assert len(packager.converted) == 1 and {p.name: p.read_bytes() for p in out.glob("*.gguf")} == before
    assert json.loads((out / "release.json").read_text())["card"]["source"] == "card.md"
    assert "fine" in (out / "README.md").read_text(encoding="utf-8")
    # another export (other weights) is not reused
    (packager.tmp / "hf" / "model.safetensors").write_bytes(b"other weights")
    packager("--card", str(write(packager.tmp, GOOD)))
    assert len(packager.converted) == 2


def test_rerun_without_bf16_in_formats_deletes_the_bf16_file(packager):
    # a quantize stand-in: copies the BF16 file
    q = packager.tmp / "fakequant.sh"
    q.write_text('#!/bin/sh\ncp "$1" "$2"\n')
    q.chmod(0o755)
    out = packager("--formats", "BF16", "Q8_0", "--quantize", str(q))
    assert sorted(p.name for p in out.glob("*.gguf")) == ["m-BF16.gguf", "m-Q8_0.gguf"]
    out = packager("--formats", "Q8_0", "--quantize", str(q))               # the job's folder, a rerun for Q8_0 only
    assert sorted(p.name for p in out.glob("*.gguf")) == ["m-Q8_0.gguf"]
    assert sorted(p.name for p in out.glob("Modelfile.*")) == ["Modelfile.Q8_0"]        # Modelfile.BF16 went with its file
    assert [f["format"] for f in json.loads((out / "release.json").read_text())["files"]] == ["Q8_0"]
    assert len(packager.converted) == 1
    packager("--formats", "BF16", "Q8_0", "--quantize", str(q))             # asking for BF16 again converts again
    assert len(packager.converted) == 2 and (out / "m-BF16.gguf").exists()


# ---- (i) release.json without --card, (k) the own card is unchanged ---------------------------------------------
def test_main_without_card_keeps_own_card_and_notes_it(packager, capsys):
    out = packager()
    release = json.loads((out / "release.json").read_text())
    assert release["card"] is None
    a = types.SimpleNamespace(name="m", repo="org/m")
    assert (out / "README.md").read_text(encoding="utf-8") == po.card(a, release)
    printed = capsys.readouterr().out
    assert printed.count("not for upload") == 2 and "--card" in printed and "publish_plan.md" in printed   # first and last


def test_no_card_note_is_also_the_last_line_of_stdout_and_of_stderr(packager, capsys):
    packager()
    cap = capsys.readouterr()
    out, err = cap.out.strip().splitlines(), cap.err.strip().splitlines()
    assert out[-1] == po.NO_CARD_NOTE and err[-1] == po.NO_CARD_NOTE          # the end note, on both streams
    assert out.count(po.NO_CARD_NOTE) == 2 and out[-2].startswith("release folder:")
    first = next(i for i, l in enumerate(out) if l == po.NO_CARD_NOTE)
    assert first < len(out) - 2                                              # the first print stays, before the end


def test_no_end_note_with_a_card(packager, capsys):
    packager("--card", str(write(packager.tmp, GOOD)))
    cap = capsys.readouterr()
    assert po.NO_CARD_NOTE not in cap.out and "not for upload" not in cap.err
    assert cap.out.strip().splitlines()[-1].startswith("release folder:")


# ---- (j) refusals leave nothing behind ---------------------------------------------------------------------
def test_main_bad_card_creates_nothing(packager):
    bad = write(packager.tmp, "# no front matter\n\n## What is released\n")
    out = packager.tmp / "release"
    with pytest.raises(SystemExit) as e:
        packager("--card", str(bad))
    assert str(e.value.code).startswith("refusing: ") and "card.md" in str(e.value.code)
    assert not out.exists()


def cli(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, encoding="utf-8")


def base_args(tmp_path, skip=True, ship_rows=None):
    """skip: --skip-ship-check; ship_rows: --ship-rows <file> instead (a run with --card and no --draft-card cannot skip)."""
    return ["--hf-dir", str(tmp_path / "hf"), "--tokenizer", str(tmp_path / "t.json"), "--tokenizer-sha256", "0" * 64,
            "--llama-cpp", str(tmp_path), "--convert-python", sys.executable, "--out", str(tmp_path / "release"),
            *(["--ship-rows", str(ship_rows)] if ship_rows else ["--skip-ship-check", SKIP_REASON] if skip else [])]


def test_cli_bad_card_exits_1_and_creates_no_out(tmp_path):
    rows = base_args(tmp_path, ship_rows=tmp_path / "rows.json")        # a real release cannot skip; the card is read first
    bad = write(tmp_path, "[text: waiting for Release]\n", "mycard.md")
    p = cli(*rows, "--card", str(bad))
    assert p.returncode == 1 and "mycard.md" in p.stderr and "refusing" in p.stderr
    assert not (tmp_path / "release").exists()
    p = cli(*rows, "--card", str(tmp_path / "gone.md"))
    assert p.returncode == 1 and "gone.md" in p.stderr and not (tmp_path / "release").exists()
    # a review record that is not the last section is refused the same way, with --draft-card too
    mid = write(tmp_path, GOOD + "\n" + REVIEW + "\n## Sources\n", "mid.md")
    for extra in ((), ("--draft-card",)):
        p = cli(*rows, "--card", str(mid), *extra)
        assert p.returncode == 1 and "last section" in p.stderr and not (tmp_path / "release").exists()


def test_cli_draft_card_without_card_exits_2(tmp_path):
    p = cli(*base_args(tmp_path), "--draft-card")
    assert p.returncode == 2 and "--card" in p.stderr and not (tmp_path / "release").exists()


# ---- --ship-rows: the release check (TSAI's follow-up on #1104) -------------------------------------------------------
import importlib.util  # noqa: E402

sc = po._ship_check()          # the module the packager itself uses, so a patched constant reaches its recomputation too
QWEN = HERE.parent / "e2e" / "results" / "qwen2.5-coder-1.5b"


def _samples(folder, task, values):
    folder.mkdir(parents=True, exist_ok=True)
    metric = sc.PRIMARY[task]
    (folder / f"{task}.samples.jsonl").write_text(
        "".join(json.dumps({"task": task, "doc_id": f"{task}/{i}", "filter": "none", metric: v}) + "\n" for i, v in enumerate(values)))


def _guard(folder, overrides=None):
    (folder / "guard.json").write_text(json.dumps({"runs": [{
        "result": "PASS", "cache_diff": 0.001, "line": "x", "overrides": overrides or {}, "warnings": [],
        "tasks_scored": ["arc_challenge", "mmlu"], "logged": "2026-11-30T00:00:00"}]}))


def ship_results(tmp_path, monkeypatch, scored=None, model=None, revision=None, chain=False):
    """bf16 + Q8_0 (pass) + Q6_K (MMLU p < 0.01) + Q5_K_M (check 4 warn mode); 2,000 MMLU and 200 ARC-C items each
    (those are the "full splits" of this fixture). scored: {folder: sha256 of the GGUF that was scored}; model, revision: the
    model the results are for. Both go into each <folder>/summary.json (run_meta), or into one chain.json with chain=True."""
    monkeypatch.setitem(sc.FULL_ITEMS, "mmlu", 2000)
    monkeypatch.setitem(sc.FULL_ITEMS, "arc_challenge", 200)
    root = tmp_path / "results"
    flips = {"Q8_0": (10, 12), "Q6_K": (50, 15), "Q5_K_M": (10, 12)}
    for task, n in (("mmlu", 2000), ("arc_challenge", 200)):
        base = [float(i % 2) for i in range(n)]
        _samples(root / "bf16", task, base)
        for fmt, (b, c) in flips.items():
            ones = [i for i in range(n) if base[i] == 1.0][:b]
            zeros = [i for i in range(n) if base[i] == 0.0][:c]
            vals = list(base)
            for i in ones:
                vals[i] = 0.0
            for i in zeros:
                vals[i] = 1.0
            _samples(root / fmt, task, vals)
    for fmt in ("bf16", *flips):
        _guard(root / fmt, {"EVAL_GUARD_CHECK4": "warn"} if fmt == "Q5_K_M" else None)
    if chain and (scored or model):
        stages = [{"stage": "score", "format": fmt, "tool": "eval_wide", "release": False,
                   "inputs": [{"name": f"m-{fmt}.gguf", "bytes": 4000, "sha256": sha}],
                   "outputs": [{"name": f"{fmt}/{f.name}", "bytes": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
                               for f in sorted((root / fmt).glob("*.samples.jsonl"))]} for fmt, sha in (scored or {}).items()]
        (root / "chain.json").write_text(json.dumps({"model": model, "revision": revision, "checkpoint": [], "stages": stages, "scores": {}}))
    elif scored or model:
        for fmt in ("bf16", *flips):
            meta = {"format": fmt, "model": model, "model_revision": revision, "gguf": f"m-{fmt}.gguf", "gguf_bytes": 4000}
            if (scored or {}).get(fmt):
                meta["gguf_sha256"] = scored[fmt]
            (root / fmt / "summary.json").write_text(json.dumps({"run_meta": meta, "records": []}))
    assert sc.main([str(root)]) == 0
    return root


@pytest.fixture
def ship(tmp_path, monkeypatch):
    root = ship_results(tmp_path, monkeypatch)
    return root, root / "ship_rows.json"


FAKE_BF16 = b"GGUF" * 1000                 # what the fixture's fake converter writes
FAKE_BF16_SHA = hashlib.sha256(FAKE_BF16).hexdigest()


def release_rows(tmp_path, monkeypatch, name="release_results"):
    """ship_rows.json for a real-release run of the packager fixture: the scored BF16 is the fake converter's file, model "m"."""
    root = ship_results(tmp_path / name, monkeypatch, scored={"bf16": FAKE_BF16_SHA}, model="m", revision="a" * 40)
    return root / "ship_rows.json"


def refuse_ship(ship_rows, formats, **kw):
    with pytest.raises(SystemExit) as e:
        po.check_ship_rows(ship_rows, formats, **kw)
    assert isinstance(e.value.code, str) and e.value.code.startswith("refusing: ")
    return e.value.code


def test_ship_rows_accepts_pass_rows_including_the_base(ship, capsys):
    root, rows_file = ship
    po.check_ship_rows(rows_file, ["BF16", "Q8_0"])
    assert "BF16 Q8_0 pass" in capsys.readouterr().out


def test_ship_rows_refuses_a_failed_row_with_its_reason(ship):
    msg = refuse_ship(ship[1], ["Q8_0", "Q6_K"])
    assert "Q6_K: verdict 'fail'" in msg and "McNemar p" in msg and "Q8_0:" not in msg


def test_ship_rows_refuses_a_not_eligible_row(ship):
    msg = refuse_ship(ship[1], ["Q5_K_M"])
    assert "verdict 'not-eligible'" in msg and "not eligible for the ship table" in msg


def test_ship_rows_refuses_a_format_that_is_not_in_the_file(ship):
    assert "Q4_K_M: no row in the file" in refuse_ship(ship[1], ["BF16", "Q4_K_M"])


def test_ship_rows_refuses_a_tampered_per_item_file(ship, monkeypatch):
    root, rows_file = ship
    f = root / "Q8_0" / "mmlu.samples.jsonl"
    f.write_text(f.read_text().replace('"acc": 1.0', '"acc": 0.0', 1))
    msg = refuse_ship(rows_file, ["Q8_0"])
    assert "Q8_0/mmlu.samples.jsonl: sha256 differs" in msg
    # a tampered base file is caught too, and for any format
    root2 = ship_results(root.parent / "second", monkeypatch)
    g = root2 / "bf16" / "arc_challenge.samples.jsonl"
    g.write_text(g.read_text().replace('"acc_norm": 1.0', '"acc_norm": 0.0', 1))
    assert "bf16/arc_challenge.samples.jsonl: sha256 differs" in refuse_ship(root2 / "ship_rows.json", ["Q8_0"])


def test_ship_rows_refuses_a_missing_per_item_file(ship):
    root, rows_file = ship
    (root / "Q8_0" / "arc_challenge.samples.jsonl").unlink()
    assert "Q8_0/arc_challenge.samples.jsonl: missing" in refuse_ship(rows_file, ["Q8_0"])


def test_ship_rows_refuses_an_edited_verdict(ship):
    root, rows_file = ship
    doc = json.loads(rows_file.read_text())
    for r in doc["rows"]:
        if r["format"] == "Q6_K":
            r["verdict"] = "pass"
    rows_file.write_text(json.dumps(doc))
    msg = refuse_ship(rows_file, ["Q6_K"])
    assert "differs from a recomputation" in msg


def test_ship_rows_refuses_an_edited_limit_or_rule_version(ship):
    root, rows_file = ship
    doc = json.loads(rows_file.read_text())
    doc["rule"]["limits_points"]["mmlu"] = 10
    rows_file.write_text(json.dumps(doc))
    assert "another rule version or other limits" in refuse_ship(rows_file, ["Q8_0"])


def test_ship_rows_results_folder_moved(ship, tmp_path):
    root, rows_file = ship
    moved = tmp_path / "moved"
    root.rename(moved)
    assert "missing in" in refuse_ship(moved / "ship_rows.json", ["Q8_0"], results_dir=tmp_path / "gone")
    po.check_ship_rows(moved / "ship_rows.json", ["Q8_0"])             # the file sits in the folder it describes
    elsewhere = tmp_path / "rows.json"
    elsewhere.write_text((moved / "ship_rows.json").read_text())
    assert "missing in" in refuse_ship(elsewhere, ["Q8_0"])           # its recorded way back points nowhere
    po.check_ship_rows(elsewhere, ["Q8_0"], results_dir=moved)


@pytest.mark.parametrize("text", ["not json", "[]", '{"schema": "other", "rows": []}'])
def test_ship_rows_refuses_a_file_that_is_not_a_ship_rows_file(tmp_path, text):
    f = tmp_path / "ship_rows.json"
    f.write_text(text)
    assert "refusing: --ship-rows ship_rows.json" in refuse_ship(f, ["BF16"])
    assert "refusing: --ship-rows" in refuse_ship(tmp_path / "absent.json", ["BF16"])


def test_main_with_ship_rows_refuses_before_creating_anything(packager, ship):
    root, rows_file = ship
    out = packager.tmp / "release"
    for formats in (["BF16", "Q8_0", "Q6_K"], ["Q5_K_M"], ["Q4_K_M"]):
        with pytest.raises(SystemExit) as e:
            packager("--formats", *formats, "--ship-rows", str(rows_file), "--card", str(packager.tmp / "gone.md"))
        assert str(e.value.code).startswith("refusing: ")
    assert not out.exists() and not packager.converted


def test_main_with_ship_rows_refuses_the_whole_run_when_one_format_fails(packager, ship):
    root, rows_file = ship
    with pytest.raises(SystemExit) as e:
        packager("--formats", "BF16", "Q8_0", "Q6_K", "--ship-rows", str(rows_file))
    assert "Q6_K: verdict 'fail'" in str(e.value.code) and not (packager.tmp / "release").exists()


def test_main_with_ship_rows_packages_a_format_that_passes(packager, ship, capsys):
    out = packager("--ship-rows", str(ship[1]))                      # BF16 only: the base row passes
    assert (out / "m-BF16.gguf").exists() and (out / "release.json").exists()
    assert "ship rows: BF16 pass" in capsys.readouterr().out


def test_main_with_a_tampered_file_creates_nothing(packager, ship):
    root, rows_file = ship
    f = root / "bf16" / "mmlu.samples.jsonl"
    f.write_text(f.read_text().replace('"acc": 1.0', '"acc": 0.0', 1))
    with pytest.raises(SystemExit) as e:
        packager("--ship-rows", str(rows_file))
    assert "sha256 differs" in str(e.value.code) and not (packager.tmp / "release").exists() and not packager.converted


def test_skip_ship_check_does_not_run_the_check_and_is_recorded(packager, monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("the release check ran with --skip-ship-check")
    monkeypatch.setattr(po, "check_ship_rows", boom)
    out = packager()                                                  # the fixture passes --skip-ship-check SKIP_REASON
    release = json.loads((out / "release.json").read_text())
    assert [f["format"] for f in release["files"]] == ["BF16"] and (out / "README.md").exists()
    assert release["ship_check"] == {"checked": False, "skipped": True, "reason": SKIP_REASON}
    captured = capsys.readouterr()
    note = f"{po.SKIP_NOTE} {SKIP_REASON}"
    assert captured.out.splitlines()[0] == note and captured.err.splitlines()[0] == note       # logged first, on both streams
    assert captured.err.splitlines().count(note) == 2                                       # and again at the end, on stderr


def test_ship_check_that_ran_is_recorded_in_release_json(packager, ship):
    root, rows_file = ship
    out = packager("--ship-rows", str(rows_file))
    release = json.loads((out / "release.json").read_text())
    rec = release["ship_check"]
    doc = json.loads(rows_file.read_text())
    assert rec == {"checked": True, "ship_rows": "ship_rows.json", "ship_rows_sha256": hashlib.sha256(rows_file.read_bytes()).hexdigest(), "results": "results",
                   "rule_version": doc["rule"]["version"], "formats": ["BF16"], "model_id": "m", "model_revision": None, "model_identity": None, "model_identity_checked": False,
                   "bytes": {"BF16": {"scored_gguf_sha256": None, "bytes_checked": False}}}       # these results say nothing about bytes or model
    assert "skipped" not in rec and rec["checked"] is True and release["release"] is False


def test_without_ship_rows_or_a_skip_the_packager_refuses_and_creates_nothing(packager):
    with pytest.raises(SystemExit) as e:
        packager(skip=False)
    msg = str(e.value.code)
    assert msg.startswith("refusing: ") and "ship_check.py" in msg and "--ship-rows" in msg and '--skip-ship-check "<reason>"' in msg
    assert not (packager.tmp / "release").exists() and not packager.converted


def test_cli_without_ship_rows_or_a_skip_exits_1_and_creates_no_out(tmp_path):
    p = cli(*base_args(tmp_path, skip=False))
    assert p.returncode == 1 and "refusing" in p.stderr and "--skip-ship-check" in p.stderr and not (tmp_path / "release").exists()


@pytest.mark.parametrize("reason", ["", "   ", "\t\n"])
def test_cli_skip_ship_check_needs_a_reason(tmp_path, reason):
    p = cli(*base_args(tmp_path, skip=False), "--skip-ship-check", reason)
    assert p.returncode == 2 and "needs a reason" in p.stderr and not (tmp_path / "release").exists()


def test_cli_skip_and_ship_rows_exclude_each_other(tmp_path):
    p = cli(*base_args(tmp_path), "--ship-rows", str(tmp_path / "rows.json"))
    assert p.returncode == 2 and "exclude each other" in p.stderr and not (tmp_path / "release").exists()


def test_default_path_refuses_a_failed_or_not_eligible_format_even_with_a_results_folder_given(packager, ship):
    """No skip flag, --ship-rows with its results folder named: a row that is fail or not-eligible still stops the run."""
    root, rows_file = ship
    for formats in (["Q6_K"], ["Q5_K_M"]):
        with pytest.raises(SystemExit) as e:
            packager("--formats", *formats, "--ship-rows", str(rows_file), "--ship-results-dir", str(root))
        assert "verdict" in str(e.value.code) and not (packager.tmp / "release").exists()
    assert not packager.converted


def test_cli_ship_rows_refusal_exits_1_and_creates_no_out(ship, tmp_path):
    root, rows_file = ship
    p = cli(*base_args(tmp_path, skip=False), "--formats", "BF16", "Q6_K", "--ship-rows", str(rows_file))
    assert p.returncode == 1 and "refusing" in p.stderr and "Q6_K" in p.stderr and not (tmp_path / "release").exists()


def test_cli_ship_results_dir_needs_ship_rows(tmp_path):
    p = cli(*base_args(tmp_path, skip=False), "--ship-results-dir", str(tmp_path))
    assert p.returncode == 2 and "--ship-rows" in p.stderr and not (tmp_path / "release").exists()


def test_ship_rows_written_outside_the_repo_say_nothing_about_where_the_results_are(ship, tmp_path, monkeypatch):
    root, _ = ship
    out = tmp_path / "elsewhere" / "rows.json"
    out.parent.mkdir()
    assert sc.main([str(root), "--out", str(out)]) == 0
    doc = json.loads(out.read_text())
    assert "results_dir_from_this_file" not in doc and "results_dir_from_repo_root" not in doc
    assert "does not say where its results folder is" in refuse_ship(out, ["Q8_0"])
    po.check_ship_rows(out, ["Q8_0"], results_dir=root)               # --ship-results-dir
    code = subprocess.run([sys.executable, str(SCRIPT), *base_args(tmp_path, skip=False), "--formats", "BF16", "--ship-rows", str(out)],
                          capture_output=True, text=True, encoding="utf-8")
    assert code.returncode == 1 and "--ship-results-dir" in code.stderr and not (tmp_path / "release").exists()


def test_ship_rows_of_a_folder_in_the_repo_find_it_from_the_repo_root(tmp_path):
    """The committed Qwen folder, rows written elsewhere: the file records the path from the repository root."""
    out = tmp_path / "qwen_rows.json"
    assert sc.main([str(QWEN), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["results_dir_from_repo_root"] == "teams/12-quantization/e2e/results/qwen2.5-coder-1.5b"
    po.check_ship_rows(out, ["BF16", "Q8_0", "Q6_K"])
    msg = refuse_ship(out, ["Q5_K_M"])
    assert "Q5_K_M: verdict 'fail'" in msg and "McNemar p" in msg
    assert not (QWEN / "ship_rows.json").exists()


# ---- the skip reason, files left in --out, the results record, run_ollama_job.py -----------------------------------
@pytest.mark.parametrize("reason", ["line one\nrelease folder: /fake", "x" * 201, "a\x1b[2Kb", "tab\tinside"])
def test_cli_skip_reason_must_be_one_short_printable_line(tmp_path, reason):
    p = cli(*base_args(tmp_path, skip=False), "--skip-ship-check", reason)
    assert p.returncode == 2 and "one line of at most 200" in p.stderr and not (tmp_path / "release").exists()


def test_a_checked_rerun_refuses_an_unchecked_gguf_left_in_the_folder(packager, ship, monkeypatch):
    real = po.run
    monkeypatch.setattr(po, "run", lambda cmd: Path(cmd[-2]).write_bytes(b"Q") or "" if "quantize" in str(cmd[0]) else real(cmd))
    out = packager("--formats", "BF16", "Q8_0", "Q6_K")                               # skipped run, three formats
    with pytest.raises(SystemExit) as e:
        packager("--formats", "BF16", "Q8_0", "--ship-rows", str(ship[1]))
    assert "m-Q6_K.gguf" in str(e.value.code) and "Modelfile.Q6_K" in str(e.value.code)
    assert json.loads((out / "release.json").read_text())["ship_check"]["skipped"]      # untouched


def test_checked_record_names_the_results_folder(packager, ship):
    rec = json.loads((packager("--ship-rows", str(ship[1])) / "release.json").read_text())["ship_check"]
    assert rec["results"] == "results"


JOB = HERE / "run_ollama_job.py"


@pytest.mark.parametrize("extra, msg", [([], "--skip-ship-check"), (["--skip-ship-check", " "], "may not be empty"),
                                        (["--ship-rows", "r.json", "--skip-ship-check", "x"], "exclude each other"),
                                        (["--ship-results-dir", "d", "--skip-ship-check", "x"], "needs --ship-rows"),
                                        (["--skip-ship-check", "a\nb"], "one line"),
                                        (["--skip-ship-check", "x" * 201], "at most 200")])
def test_job_needs_one_valid_release_check_option_before_the_long_steps(tmp_path, extra, msg):
    p = subprocess.run([sys.executable, str(JOB), "--checkpoint", "c", "--tokenizer", "t", "--texts", "x", "--llama-cpp", "l",
                        "--work", str(tmp_path / "w"), "--out", str(tmp_path / "o"), *extra], capture_output=True, text=True)
    assert p.returncode == 2 and msg in p.stderr and not (tmp_path / "w").exists() and not (tmp_path / "o").exists()


@pytest.mark.parametrize("extra", [["--skip-ship-check", "dry run 2: no scores"], ["--ship-rows", "rows.json", "--ship-results-dir", "res"]])
def test_job_passes_the_release_check_option_on(tmp_path, monkeypatch, extra):
    import run_ollama_job as job
    calls = []

    def fake_run(cmd, log):
        calls.append(cmd)
        if cmd[1].endswith("package_ollama.py"):
            raise SystemExit(0)
    monkeypatch.setattr(job, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["run_ollama_job.py", "--checkpoint", "c", "--tokenizer", "t", "--texts", "x", "--llama-cpp",
                                      "l", "--work", str(tmp_path / "w"), "--out", str(tmp_path / "o"), *extra])
    with pytest.raises(SystemExit):
        job.main()
    pkg = calls[-1]
    assert pkg[1].endswith("package_ollama.py") and pkg[-len(extra):] == [str(x) if not x.startswith("--") else x for x in extra]


def test_checked_record_of_a_folder_in_the_repo_has_the_repo_relative_path_and_no_home_path(tmp_path):
    rows_file = tmp_path / "qwen_rows.json"
    assert sc.main([str(QWEN), "--out", str(rows_file)]) == 0
    rec = po.check_ship_rows(rows_file, ["BF16"], model_id="Qwen/Qwen2.5-Coder-1.5B")       # (release.json has "hf_export" of its own)
    assert rec["results"] == "teams/12-quantization/e2e/results/qwen2.5-coder-1.5b"
    assert str(Path.home()) not in json.dumps(rec) and str(tmp_path) not in json.dumps(rec)


def test_job_warns_on_stderr_at_the_start_and_adds_ship_check_to_its_final_json(tmp_path, monkeypatch, capsys):
    import run_ollama_job as job
    calls = []

    def fake_run(cmd, log):
        calls.append(cmd)
        if cmd[1].endswith("export_hf.py"):
            hf = Path(cmd[cmd.index("--out") + 1])
            hf.mkdir(parents=True)
            (hf / "export_report.json").write_text("{}")
        elif cmd[1].endswith("package_ollama.py"):
            rel = Path(cmd[cmd.index("--out") + 1])
            rel.mkdir(parents=True)
            (rel / "README.md").write_text("r")
            (rel / "m-BF16.gguf").write_bytes(b"G")
            (rel / "release.json").write_text(json.dumps({"ship_check": {"checked": False, "skipped": True, "reason": "dry run"}}))
    monkeypatch.setattr(job, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["run_ollama_job.py", "--checkpoint", "c", "--tokenizer", "t", "--texts", "x", "--llama-cpp",
                                      "l", "--work", str(tmp_path / "w"), "--out", str(tmp_path / "o"),
                                      "--skip-ship-check", "dry run"])
    job.main()
    cap = capsys.readouterr()
    assert cap.err.splitlines()[0] == "WARNING: the release check (ship rows) will be SKIPPED, reason: dry run"
    final = json.loads(cap.out[cap.out.index("{"):])
    assert final["ship_check"] == {"checked": False, "skipped": True, "reason": "dry run"}


# ---- TSAI's follow-up on #1140: no skip on a real release; the check tied to the scored bytes and to the model --------------
def real_release_args(packager, *extra):
    """--card without --draft-card: a real release."""
    return ["--card", str(write(packager.tmp, GOOD)), *extra]


def refused(packager, *extra, code=None):
    with pytest.raises(SystemExit) as e:
        packager(*extra)
    if code is not None:
        assert e.value.code == code
    assert not (packager.tmp / "release").exists() and not packager.converted           # nothing created, nothing converted
    return str(e.value.code)


def test_a_real_release_refuses_a_skip_exit_2_and_creates_nothing(packager, capsys):
    refused(packager, *real_release_args(packager, "--skip-ship-check", SKIP_REASON), code=2)
    err = capsys.readouterr().err
    assert "--skip-ship-check is refused on a real release" in err and "--card with a finished card" in err and "--draft-card" in err


def test_cli_a_real_release_refuses_a_skip_before_reading_the_card(tmp_path):
    card = write(tmp_path, GOOD)
    p = cli(*base_args(tmp_path), "--card", str(card))                     # base_args skips
    assert p.returncode == 2 and "refused on a real release" in p.stderr and not (tmp_path / "release").exists()
    # not even a broken card is looked at first: the skip is the refusal
    p = cli(*base_args(tmp_path), "--card", str(tmp_path / "gone.md"))
    assert p.returncode == 2 and "refused on a real release" in p.stderr


def test_a_draft_card_run_may_skip_and_release_json_says_it_is_not_a_release(packager):
    out = packager("--card", str(write(packager.tmp, DRAFT)), "--draft-card", "--skip-ship-check", SKIP_REASON)
    release = json.loads((out / "release.json").read_text())
    assert release["release"] is False and release["ship_check"] == {"checked": False, "skipped": True, "reason": SKIP_REASON}


def test_a_run_without_a_card_may_skip_and_is_not_a_release(packager):
    release = json.loads((packager() / "release.json").read_text())
    assert release["release"] is False and release["ship_check"]["skipped"] is True


def test_a_real_release_with_matching_rows_is_recorded_as_a_release_with_its_bytes_checked(packager):
    out = packager(*real_release_args(packager))                           # the fixture brings rows made for the fake BF16 file
    release = json.loads((out / "release.json").read_text())
    rec = release["ship_check"]
    assert release["release"] is True and rec["checked"] is True
    assert rec["bytes"] == {"BF16": {"scored_gguf_sha256": FAKE_BF16_SHA, "bytes_checked": True}}
    assert rec["model_identity"]["name"] == "m" and rec["model_identity"]["revision"] == "a" * 40 and rec["model_identity_checked"] is True
    assert release["files"][0]["sha256"] == FAKE_BF16_SHA


def test_a_real_release_with_rows_that_have_no_scored_sha256_is_refused_as_tied_to_the_format_name_only(packager, monkeypatch):
    rows_file = ship_results(packager.tmp / "x", monkeypatch, model="m")           # the model is known, the bytes are not
    msg = refused(packager, *real_release_args(packager, "--ship-rows", str(rows_file / "ship_rows.json")))
    assert "BF16: no scored GGUF sha256" in msg and "ties to the format name only" in msg


def test_a_real_release_with_rows_that_name_no_model_is_refused(packager, monkeypatch):
    rows_file = ship_results(packager.tmp / "x", monkeypatch, scored={"bf16": FAKE_BF16_SHA})      # no model anywhere
    msg = refused(packager, *real_release_args(packager, "--ship-rows", str(rows_file / "ship_rows.json")))
    assert "names no model (model_identity null)" in msg and "BF16: no scored" not in msg


def test_outside_a_real_release_rows_without_scored_sha256_are_allowed_and_recorded_as_not_byte_checked(packager, ship):
    for extra in ((), ("--card", str(write(packager.tmp, DRAFT)), "--draft-card")):
        out = packager("--ship-rows", str(ship[1]), *extra, out=packager.tmp / f"r{len(extra)}")
        rec = json.loads((out / "release.json").read_text())["ship_check"]
        assert rec["bytes"] == {"BF16": {"scored_gguf_sha256": None, "bytes_checked": False}}
        assert rec["model_identity"] is None and rec["model_identity_checked"] is False


def test_a_gguf_whose_sha256_is_not_the_scored_one_is_refused(packager, monkeypatch):
    rows_file = ship_results(packager.tmp / "x", monkeypatch, scored={"bf16": fake_other_sha()}, model="m")
    with pytest.raises(SystemExit) as e:
        packager("--ship-rows", str(rows_file / "ship_rows.json"))
    msg = str(e.value.code)
    assert msg.startswith("refusing: the BF16 GGUF has sha256 " + FAKE_BF16_SHA) and fake_other_sha() in msg and "other bytes" in msg
    assert not (packager.tmp / "release" / "release.json").exists() and not (packager.tmp / "release" / "README.md").exists()


def fake_other_sha():
    return hashlib.sha256(b"not the packaged bytes").hexdigest()


def test_a_mismatch_is_refused_in_a_non_release_run_too_and_a_rerun_over_the_same_file_is_refused_again(packager, monkeypatch):
    rows_file = ship_results(packager.tmp / "x", monkeypatch, scored={"bf16": fake_other_sha()}, model="m")
    for _ in range(2):                                                    # the GGUF left by the first run is hashed again by the second
        with pytest.raises(SystemExit) as e:
            packager("--ship-rows", str(rows_file / "ship_rows.json"), "--card", str(write(packager.tmp, DRAFT)), "--draft-card")
        assert "other bytes" in str(e.value.code)


def test_a_quantized_format_is_compared_with_its_own_scored_sha256(packager, monkeypatch):
    q8 = b"Q8" * 500
    monkeypatch.setattr(po, "run", lambda cmd: Path(cmd[-2]).write_bytes(q8) or "")        # the fake llama-quantize
    good = ship_results(packager.tmp / "good", monkeypatch, scored={"bf16": FAKE_BF16_SHA, "Q8_0": hashlib.sha256(q8).hexdigest()}, model="m")
    out = packager("--formats", "BF16", "Q8_0", "--ship-rows", str(good / "ship_rows.json"), *real_release_args(packager))
    rec = json.loads((out / "release.json").read_text())["ship_check"]
    assert {f: v["bytes_checked"] for f, v in rec["bytes"].items()} == {"BF16": True, "Q8_0": True}
    bad = ship_results(packager.tmp / "bad", monkeypatch, scored={"bf16": FAKE_BF16_SHA, "Q8_0": fake_other_sha()}, model="m")
    with pytest.raises(SystemExit) as e:
        packager("--formats", "BF16", "Q8_0", "--ship-rows", str(bad / "ship_rows.json"), out=packager.tmp / "release2")
    assert "the Q8_0 GGUF has sha256 " + hashlib.sha256(q8).hexdigest() in str(e.value.code)


def test_a_chain_json_in_the_results_folder_gives_the_same_check(packager, monkeypatch):
    rows_file = ship_results(packager.tmp / "c", monkeypatch, scored={"bf16": FAKE_BF16_SHA}, model="m", revision="a" * 40, chain=True)
    out = packager("--ship-rows", str(rows_file / "ship_rows.json"), "--model-revision", "a" * 40, *real_release_args(packager))
    assert json.loads((out / "release.json").read_text())["ship_check"]["bytes"]["BF16"]["bytes_checked"] is True
    wrong = ship_results(packager.tmp / "w", monkeypatch, scored={"bf16": fake_other_sha()}, model="m", chain=True)
    with pytest.raises(SystemExit) as e:
        packager("--ship-rows", str(wrong / "ship_rows.json"), out=packager.tmp / "release2")
    assert "other bytes" in str(e.value.code)


# ---- the model ----
def test_rows_of_another_model_are_refused_whatever_the_formats(ship, monkeypatch):
    root = ship_results(ship[0].parent / "o", monkeypatch, model="org/Other-7B")
    msg = refuse_ship(root / "ship_rows.json", ["BF16", "Q8_0"], model_id="org/Model-1B")
    assert "'org/Other-7B', not for 'org/Model-1B'" in msg and "another model's rows must not admit" in msg


def test_the_models_name_is_compared_without_case_and_by_its_last_path_part(ship, monkeypatch):
    root = ship_results(ship[0].parent / "o", monkeypatch, model="Qwen/Qwen2.5-Coder-1.5B")
    for ok in ("Qwen/Qwen2.5-Coder-1.5B", "qwen/qwen2.5-coder-1.5b", "Qwen2.5-Coder-1.5B", "qwen2.5-coder-1.5b"):
        assert po.check_ship_rows(root / "ship_rows.json", ["BF16"], model_id=ok)["model_identity_checked"] is True
    for bad in ("Qwen2.5-Coder-1.5B-Instruct", "Qwen/Qwen2.5-Coder", "era-v5", "Other/Qwen2.5-Coder-1.5B"):
        assert "not for" in refuse_ship(root / "ship_rows.json", ["BF16"], model_id=bad)


def test_the_packager_compares_the_model_with_its_name_when_no_model_id_is_given(packager, monkeypatch):
    rows = ship_results(packager.tmp / "o", monkeypatch, model="org/Model-1B")
    with pytest.raises(SystemExit) as e:
        packager("--ship-rows", str(rows / "ship_rows.json"))             # --name m
    assert "not for 'm' (--model-id, else --name)" in str(e.value.code) and not (packager.tmp / "release").exists() and not packager.converted
    out = packager("--ship-rows", str(rows / "ship_rows.json"), "--model-id", "org/Model-1B")
    assert json.loads((out / "release.json").read_text())["ship_check"]["model_identity_checked"] is True


def test_a_model_revision_that_differs_is_refused_and_one_that_matches_or_is_unknown_is_not(ship, monkeypatch):
    root = ship_results(ship[0].parent / "o", monkeypatch, model="org/M", revision="ab" * 20)
    assert "revision" in refuse_ship(root / "ship_rows.json", ["BF16"], model_id="org/M", model_revision="cd" * 20)
    po.check_ship_rows(root / "ship_rows.json", ["BF16"], model_id="org/M", model_revision=("AB" * 20))      # no case
    nrev = ship_results(ship[0].parent / "p", monkeypatch, model="org/M")                                    # the results have no revision
    po.check_ship_rows(nrev / "ship_rows.json", ["BF16"], model_id="org/M", model_revision="cd" * 20)


def test_cli_model_revision_needs_ship_rows(tmp_path):
    p = cli(*base_args(tmp_path), "--model-revision", "ab" * 20)
    assert p.returncode == 2 and "--model-revision needs --ship-rows" in p.stderr and not (tmp_path / "release").exists()


# ---- editing the file does not get past the check ----
def edit_rows(rows_file, fn):
    doc = json.loads(rows_file.read_text())
    fn(doc)
    rows_file.write_text(json.dumps(doc, indent=1) + "\n")


def test_editing_the_model_identity_or_a_scored_sha256_in_the_rows_file_is_refused(ship, monkeypatch):
    root = ship_results(ship[0].parent / "o", monkeypatch, scored={"bf16": FAKE_BF16_SHA, "Q8_0": fake_other_sha()}, model="org/Other-7B")
    rows_file = root / "ship_rows.json"
    po.check_ship_rows(rows_file, ["BF16", "Q8_0"], model_id="org/Other-7B")
    original = rows_file.read_text()
    edit_rows(rows_file, lambda d: d["model_identity"].update(name="org/Model-1B"))
    assert "model_identity differs from a recomputation" in refuse_ship(rows_file, ["BF16"], model_id="org/Model-1B")
    rows_file.write_text(original)
    edit_rows(rows_file, lambda d: [r.update(scored_gguf={**r["scored_gguf"], "sha256": FAKE_BF16_SHA}) for r in d["rows"] if r["format"] == "Q8_0"])
    assert "Q8_0: the row differs from a recomputation" in refuse_ship(rows_file, ["Q8_0"], model_id="org/Other-7B")
    rows_file.write_text(original)
    edit_rows(rows_file, lambda d: d.update(model_identity=None))
    assert "model_identity differs from a recomputation" in refuse_ship(rows_file, ["BF16"])
    assert "names no model" in refuse_ship(rows_file, ["BF16"], release=True)


def test_a_chain_json_changed_after_ship_check_ran_is_refused(packager, monkeypatch):
    root = ship_results(packager.tmp / "c", monkeypatch, scored={"bf16": FAKE_BF16_SHA}, model="m", chain=True)
    chain = json.loads((root / "chain.json").read_text())
    chain["stages"][0]["inputs"][0]["sha256"] = fake_other_sha()
    (root / "chain.json").write_text(json.dumps(chain))
    assert "chain.json: sha256 differs from the one recorded" in refuse_ship(root / "ship_rows.json", ["BF16"], model_id="m")


def test_a_ship_rows_1_file_is_refused_as_not_the_current_schema(ship):
    edit = json.loads(ship[1].read_text())
    edit["schema"] = "ship_rows/1"
    ship[1].write_text(json.dumps(edit))
    assert "is not a ship_rows/2 file" in refuse_ship(ship[1], ["BF16"])


# ---- the committed Qwen folder and Soma's chain.json hashes ----
QWEN_Q8_SHA = "408b008bce23ad9279c66194a6872d055400f3ad2138ccfac117edff8779f37f"
QWEN_Q6_SHA = "8f256a5736c0fab500ac4f52a69fc4cc403ef6f8918fe3eb81246411afe7d4e6"
QWEN_REVISION = "df3ce67c0e24480f20468b6ef2894622d69eb73b"
QWEN_BF16_SHA = "6f821506f93c9a9c818c75061f1ba4bd72423da36fcf0a457014f95b188eca4f"


@pytest.fixture
def qwen_rows(tmp_path):
    out = tmp_path / "qwen_rows.json"
    assert sc.main([str(QWEN), "--out", str(out)]) == 0
    return out


def test_committed_qwen_passes_the_release_check_with_its_scored_hashes_and_model(qwen_rows):
    rec = po.check_ship_rows(qwen_rows, ["BF16", "Q8_0", "Q6_K"], release=True, model_id="Qwen/Qwen2.5-Coder-1.5B",
                             model_revision="df3ce67c0e24480f20468b6ef2894622d69eb73b")
    assert {f: v["scored_gguf_sha256"] for f, v in rec["bytes"].items()} == {"BF16": QWEN_BF16_SHA, "Q8_0": QWEN_Q8_SHA, "Q6_K": QWEN_Q6_SHA}
    assert rec["model_identity"]["name"] == "Qwen/Qwen2.5-Coder-1.5B" and rec["model_identity_checked"]


def test_committed_qwen_bytes_pass_only_for_the_scored_gguf(qwen_rows):
    rec = po.check_ship_rows(qwen_rows, ["Q8_0", "Q6_K"], release=True, model_id="Qwen2.5-Coder-1.5B", model_revision=QWEN_REVISION)
    po.check_built_bytes(rec, "Q8_0", QWEN_Q8_SHA)
    po.check_built_bytes(rec, "Q6_K", QWEN_Q6_SHA)
    assert rec["bytes"]["Q8_0"]["bytes_checked"] and rec["bytes"]["Q6_K"]["bytes_checked"]
    for fmt, other in (("Q8_0", QWEN_Q6_SHA), ("Q6_K", QWEN_Q8_SHA), ("Q8_0", fake_other_sha())):
        with pytest.raises(SystemExit) as e:                               # same format name, other bytes (or another format's bytes)
            po.check_built_bytes(rec, fmt, other)
        assert str(e.value.code).startswith(f"refusing: the {fmt} GGUF has sha256 {other}")


def test_committed_qwen_rows_do_not_admit_another_models_formats_or_a_failed_format(qwen_rows):
    assert "not for 'era-v5'" in refuse_ship(qwen_rows, ["BF16", "Q8_0"], release=True, model_id="era-v5")
    assert "verdict 'fail'" in refuse_ship(qwen_rows, ["Q5_K_M"], release=True, model_id="Qwen/Qwen2.5-Coder-1.5B")
    assert "verdict 'fail'" in refuse_ship(qwen_rows, ["Q4_K_M"], release=True, model_id="Qwen/Qwen2.5-Coder-1.5B")
    assert not (QWEN / "ship_rows.json").exists()


def test_committed_qwen_through_the_whole_packager_is_refused_for_the_fake_bytes_and_accepted_for_the_scored_ones(packager, qwen_rows, monkeypatch):
    with pytest.raises(SystemExit) as e:                                    # the fixture's converter writes other bytes than Soma's bf16
        packager("--ship-rows", str(qwen_rows), "--model-id", "Qwen/Qwen2.5-Coder-1.5B", "--model-revision", QWEN_REVISION)
    assert f"the BF16 GGUF has sha256 {FAKE_BF16_SHA}" in str(e.value.code) and QWEN_BF16_SHA in str(e.value.code)
    monkeypatch.setattr(po, "sha256", lambda path: QWEN_BF16_SHA if str(path).endswith("BF16.gguf") else hashlib.sha256(Path(path).read_bytes()).hexdigest())
    out = packager("--ship-rows", str(qwen_rows), "--model-id", "Qwen/Qwen2.5-Coder-1.5B", "--model-revision", QWEN_REVISION,
                   "--card", str(write(packager.tmp, GOOD)))
    release = json.loads((out / "release.json").read_text())
    assert release["ship_check"]["model_id"] == "Qwen/Qwen2.5-Coder-1.5B" and release["ship_check"]["model_revision"] == QWEN_REVISION
    assert release["release"] is True and release["ship_check"]["bytes"]["BF16"] == {"scored_gguf_sha256": QWEN_BF16_SHA, "bytes_checked": True}


# ---- run_ollama_job.py ----
def job_argv(tmp_path, *extra):
    return ["run_ollama_job.py", "--checkpoint", "c", "--tokenizer", "t", "--texts", "x", "--llama-cpp", "l",
            "--work", str(tmp_path / "w"), "--out", str(tmp_path / "o"), *extra]


def test_job_refuses_a_skip_on_a_real_release_before_any_step(tmp_path):
    p = subprocess.run([sys.executable, str(JOB), *job_argv(tmp_path, "--card", "card.md", "--skip-ship-check", "dry run")[1:]],
                       capture_output=True, text=True)
    assert p.returncode == 2 and "refused on a real release" in p.stderr and not (tmp_path / "w").exists() and not (tmp_path / "o").exists()


def test_job_draft_card_needs_a_card_and_a_model_revision_needs_rows(tmp_path):
    for extra, msg in ((["--draft-card", "--skip-ship-check", "x"], "--draft-card needs --card"),
                       (["--skip-ship-check", "x", "--model-revision", "ab" * 20], "--model-revision needs --ship-rows")):
        p = subprocess.run([sys.executable, str(JOB), *job_argv(tmp_path, *extra)[1:]], capture_output=True, text=True)
        assert p.returncode == 2 and msg in p.stderr and not (tmp_path / "w").exists()


def test_job_passes_the_card_and_the_model_on_and_a_draft_card_run_may_skip(tmp_path, monkeypatch):
    import run_ollama_job as job
    calls = []

    def fake_run(cmd, log):
        calls.append(cmd)
        if cmd[1].endswith("package_ollama.py"):
            raise SystemExit(0)
    monkeypatch.setattr(job, "run", fake_run)
    draft = str(write(tmp_path, DRAFT))                     # a card with a placeholder left: a real draft may skip
    for extra, want in ((["--card", draft, "--draft-card", "--skip-ship-check", "rehearsal"], ["--card", draft, "--draft-card"]),
                        (["--card", "c.md", "--ship-rows", "r.json", "--model-id", "org/M", "--model-revision", "ab" * 20],
                         ["--card", "c.md", "--model-id", "org/M", "--model-revision", "ab" * 20])):
        calls.clear()
        monkeypatch.setattr(sys, "argv", job_argv(tmp_path, *extra))
        with pytest.raises(SystemExit):
            job.main()
        pkg = calls[-1]
        assert pkg[1].endswith("package_ollama.py") and all(w in pkg for w in want)
        assert ("--draft-card" in pkg) == ("--draft-card" in extra)


def test_job_final_json_says_whether_it_was_a_release(tmp_path, monkeypatch, capsys):
    import run_ollama_job as job

    def fake_run(cmd, log):
        if cmd[1].endswith("export_hf.py"):
            hf = Path(cmd[cmd.index("--out") + 1])
            hf.mkdir(parents=True)
            (hf / "export_report.json").write_text("{}")
        elif cmd[1].endswith("package_ollama.py"):
            rel = Path(cmd[cmd.index("--out") + 1])
            rel.mkdir(parents=True)
            (rel / "README.md").write_text("r")
            (rel / "release.json").write_text(json.dumps({"release": True, "ship_check": {"checked": True}}))
    monkeypatch.setattr(job, "run", fake_run)
    monkeypatch.setattr(sys, "argv", job_argv(tmp_path, "--card", "c.md", "--ship-rows", "r.json", "--model-id", "org/M"))
    job.main()
    out = capsys.readouterr().out
    assert json.loads(out[out.index("{"):])["release"] is True


# ---- --draft-card does not make a finished card a draft; stale records and refused bytes; --model-id on a release ----
def test_draft_card_on_a_finished_card_is_a_real_release_and_cannot_skip(packager, capsys):
    with pytest.raises(SystemExit) as e:
        packager("--card", str(write(packager.tmp, GOOD)), "--draft-card", "--skip-ship-check", SKIP_REASON)
    assert e.value.code == 2 and not (packager.tmp / "release").exists() and not packager.converted
    assert "--draft-card does not make a finished card a draft" in capsys.readouterr().err


def test_draft_card_on_a_finished_card_needs_scored_bytes(packager, ship):
    with pytest.raises(SystemExit) as e:
        packager("--card", str(write(packager.tmp, GOOD)), "--draft-card", "--ship-rows", str(ship[1]), "--model-id", "m")
    assert "no scored GGUF sha256" in str(e.value.code)


def test_a_refused_rerun_leaves_no_earlier_record_and_no_refused_bytes(packager, monkeypatch):
    out = packager("--card", str(write(packager.tmp, GOOD)))
    assert json.loads((out / "release.json").read_text())["release"] is True
    (packager.tmp / "hf" / "model.safetensors").write_bytes(b"other weights")
    fake = types.ModuleType("convert_frozen")
    fake.convert_frozen = lambda hf_dir, tok_file, tok_sha, llama_cpp, o, work, python=None: Path(o).write_bytes(b"NEW" * 100)
    monkeypatch.setitem(sys.modules, "convert_frozen", fake)
    rows = packager.tmp / "release_results" / "results" / "ship_rows.json"
    with pytest.raises(SystemExit) as e:
        packager("--card", str(write(packager.tmp, GOOD)), "--ship-rows", str(rows), "--model-revision", "a" * 40)
    assert "other bytes" in str(e.value.code)
    assert sorted(p.name for p in out.iterdir()) == ["_sources.json"]


def test_job_refuses_a_skip_with_a_finished_card_and_draft_card_before_any_step(tmp_path):
    card = write(tmp_path, GOOD)
    p = subprocess.run([sys.executable, str(JOB), *job_argv(tmp_path, "--card", str(card), "--draft-card", "--skip-ship-check", "x")[1:]],
                       capture_output=True, text=True)
    assert p.returncode == 2 and "the card is finished" in p.stderr and not (tmp_path / "w").exists()


def test_a_real_release_needs_model_id_exit_2_and_nothing_is_created(tmp_path, monkeypatch):
    rows = release_rows(tmp_path, monkeypatch)
    card = write(tmp_path, GOOD)
    for extra in ((), ("--draft-card",)):                           # a finished card with --draft-card is a real release too
        p = cli(*base_args(tmp_path, ship_rows=rows), "--card", str(card), "--model-revision", "a" * 40, "--name", "m", *extra)
        assert p.returncode == 2 and "--model-id is required on a real release" in p.stderr and not (tmp_path / "release").exists()
    p = cli(*base_args(tmp_path, ship_rows=rows), "--card", str(card), "--model-id", "m", "--model-revision", "a" * 40)
    assert "--model-id is required" not in p.stderr          # given: the run goes on (and stops later at the missing export)


def test_outside_a_real_release_model_id_stays_optional_and_defaults_to_name(packager, ship):
    out = packager("--ship-rows", str(ship[1]))
    assert json.loads((out / "release.json").read_text())["ship_check"]["model_id"] == "m"


def test_a_real_release_needs_model_revision_when_the_rows_carry_one(ship, monkeypatch):
    root = ship_results(ship[0].parent / "o", monkeypatch, scored={"bf16": FAKE_BF16_SHA}, model="org/M", revision="ab" * 20)
    assert "needs --model-revision" in refuse_ship(root / "ship_rows.json", ["BF16"], release=True, model_id="org/M")
    assert po.check_ship_rows(root / "ship_rows.json", ["BF16"], release=True, model_id="org/M", model_revision="ab" * 20)["model_revision"] == "ab" * 20
    nrev = ship_results(ship[0].parent / "p", monkeypatch, scored={"bf16": FAKE_BF16_SHA}, model="org/M")      # rows without a revision
    po.check_ship_rows(nrev / "ship_rows.json", ["BF16"], release=True, model_id="org/M")


@pytest.mark.parametrize("bad", [12, ["ab"], {"x": 1}])
def test_a_model_revision_that_is_not_a_string_in_an_edited_file_is_refused_not_a_crash(ship, monkeypatch, bad):
    root = ship_results(ship[0].parent / "o", monkeypatch, scored={"bf16": FAKE_BF16_SHA}, model="org/M", revision="ab" * 20)
    edit_rows(root / "ship_rows.json", lambda d: d["model_identity"].update(revision=bad))
    assert "model_identity is not {name, revision} or null" in refuse_ship(root / "ship_rows.json", ["BF16"], model_id="org/M", model_revision="ab" * 20)


def test_job_needs_model_id_on_a_real_release_before_any_step(tmp_path):
    card = write(tmp_path, GOOD)
    for extra in ((), ("--draft-card",)):
        p = subprocess.run([sys.executable, str(JOB), *job_argv(tmp_path, "--card", str(card), "--ship-rows", "r.json", *extra)[1:]],
                           capture_output=True, text=True)
        assert p.returncode == 2 and "--model-id is required on a real release" in p.stderr and not (tmp_path / "w").exists()


def test_the_modelfile_stops_on_both_ids_of_the_serving_plan():
    """Ollama takes its stop strings from the Modelfile: both <|im_end|> and <|endoftext|> must be there (#2295)."""
    text = po.modelfile("m-Q8_0.gguf", 4096)
    assert text == ('FROM ./m-Q8_0.gguf\n'
                    'TEMPLATE """{{ .Prompt }}"""\n'
                    'PARAMETER stop "<|im_end|>"\n'
                    'PARAMETER stop "<|endoftext|>"\n'
                    'PARAMETER num_ctx 4096\n')
    assert text.count("PARAMETER stop ") == 2
