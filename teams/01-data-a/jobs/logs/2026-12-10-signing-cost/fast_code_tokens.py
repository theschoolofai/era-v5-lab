"""A fast stand-in for overlap_rules.code_shingles (evidence for #1803, from the Team 1 fork's t01-signer-speed; no stage
imports it, and it changes the method: see code_tokens_eval.py).

overlap_rules.code_shingles lexes every code document with a Pygments lexer, a pure-Python regex state machine; on
sample parts it is three quarters of the signing time of a code pack (code-js-ts: 8 to 11x the clean stage). This
module gives the same kind of result with one compiled regular expression per language, following each Pygments lexer
where it decides what is kept and where a token ends:

  - comments are left out (line and block comments; Python's #), and so is a licence docstring or Rust licence doc
    comment that comes first (copyright, licence, SPDX), as code_shingles does; preprocessor lines are code, as there;
  - Rust doc comments (//!, /// but not ////, /** */, /*! */) are code, as Pygments lexes them as String.Doc;
  - a Python docstring (a triple-quoted string, prefix r, u or b at most, first on its line) is one token (String.Doc);
  - other strings are cut as each lexer cuts them:
      Go, TypeScript   the whole literal is one token (a TypeScript template is cut at ${...}, its expression is code);
      C++, Python      quotes, text, and each escape as its own token; a character literal is cut the same way;
                       Python also cuts out each %-format and {}-field, and cuts triple-quoted text at line breaks;
      Rust             quotes, text (which may run over lines) and escapes; raw strings (r"..", r#".."#) and character
                       literals are one token;
      Java             quotes, and text cut at each backslash; a character literal is one token;
    a single quote opens only a character literal where the language has them ('x', '\\n'), so a Rust lifetime ('a)
    is an operator and a name;
  - identifiers and keywords, numbers, and operators (the common two- and three-character ones as one token, any other
    character alone) are tokens; whitespace is not;
  - the token 5-grams are hashed with jaccard_matrix.gram_hashes, as code_shingles does, and the line count is the
    number of nonblank lines after the comments are taken out.

The token boundaries still differ from Pygments' in places (operators, numbers, rare syntax), so the 5-gram sets and
the code Jaccard can differ. Whether the code H2 rule (code Jaccard >= 0.85, at least 20 lines) keeps the same pairs
must be measured on real code before this is used: code_tokens_eval.py does that on a cleaned sample.
"""
import re
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "dedup"))
from jaccard_matrix import gram_hashes  # noqa: E402
from overlap_rules import CODE_LEXERS  # noqa: E402

_IDENT = r"[^\W\d]\w*"
_NUMBER = r"0[xXbBoO][0-9a-fA-F_]+|\d[\d_]*(?:\.\d[\d_]*)?(?:[eE][+-]?\d+)?[a-zA-Z]*|\.\d[\d_]*(?:[eE][+-]?\d+)?"
_OPS = (r"\.\.\.|>>>=|<<=|>>=|\*\*=|//=|===|!==|\?\?=|"
        r"==|!=|<=|>=|&&|\|\||<<|>>|->|=>|::|\+\+|--|\+=|-=|\*=|/=|%=|&=|\|=|\^=|\*\*|//|:=|\?\?|\?\.|\.\.")
_TOKEN = re.compile(f"{_IDENT}|{_NUMBER}|{_OPS}|\\S")
_DQ = r'"(?:\\[\s\S]|[^"\\\n])*"'                    # one line; a backslash may escape the line break
_SQ = r"'(?:\\[\s\S]|[^'\\\n])*'"
_DQ_MULTI = r'"(?:\\[\s\S]|[^"\\])*"'                  # may run over lines
_CHAR = r"'(?:\\[^'\n]{1,10}|[^'\\\n])'"              # a character literal, so a Rust lifetime 'a is not a string
_TRIPLE = "'''[\\s\\S]*?'''|" + '"""[\\s\\S]*?"""'
_BACKTICK = "`(?:\\\\[\\s\\S]|[^`\\\\])*`"
_C_COMMENT = r"//[^\n]*|/\*[\s\S]*?\*/"
_C_ESCAPE = r"""\\(?:[\\abfnrtv"'?]|x[a-fA-F0-9]{1,4}|u[a-fA-F0-9]{4}|U[a-fA-F0-9]{8}|[0-7]{1,3})"""
_RUST_ESCAPE = r"""\\(?:[\\nrt0"']|x[0-7][a-fA-F0-9]|u\{[a-fA-F0-9_]{1,6}\}|\n)"""
_PY_QUOTE = "(?:'''|\"\"\"|'|\")"
_PY_ESCAPE = r"""\\(?:[\\abfnrtv"']|\n|N\{.*?\}|u[a-fA-F0-9]{4}|U[a-fA-F0-9]{8}|x[a-fA-F0-9]{2}|[0-7]{1,3})"""
_PY_PERCENT = r"%(?:\(\w+\))?[-#0 +]*(?:[0-9]+|[*])?(?:\.(?:[0-9]+|[*]))?[hlL]?[E-GXc-giorsaux%]"
_PY_FORMAT = (r"\{(?:\w+(?:\.\w+|\[[^\]]+\])*)?(?:![sra])?"
              r"(?::(?:.?[<>=\^])?[-+ ]?#?0?(?:\d+)?,?(?:\.\d+)?[E-GXb-gnosx%]?)?\}")

# Per language: comment, doc (code, Rust only), string patterns; how a string literal is cut ("parts": a regex whose
# matches are the tokens; None: the literal is one token).
_LANGS = {
    "python": {"comment": r"#[^\n]*",
               "string": "[rRbBuUfF]{0,2}(?:" + _TRIPLE + "|" + _DQ + "|" + _SQ + ")",
               "parts": re.compile("^[rRbBuUfF]*" + _PY_QUOTE + "|" + _PY_QUOTE + "$|" + _PY_ESCAPE + "|" + _PY_PERCENT
                                   + "|" + _PY_FORMAT + r"""|[^\\'"%{\n]+|['"\\]|%|\{{1,2}""")},
    "cpp": {"comment": _C_COMMENT,
            "string": r'(?:u8|[uUL])?R"(?P<delim>[^()\\\s]{0,16})\([\s\S]*?\)(?P=delim)"|(?:u8|[uUL])?' + _DQ + "|" + _SQ,
            "parts": re.compile(r"""^(?:(?:u8|[uUL])?R"[^(]*\(|(?:u8|[uUL])?["'])|(?:\)[^)"]*"|["'])$|""" + _C_ESCAPE
                                + r"""|[^\\\n"']+|["'\\]""")},
    "java": {"comment": _C_COMMENT, "string": _DQ_MULTI + "|" + _CHAR,
             "parts": re.compile(r"""^"|"$|[^\\"]+|["\\]"""), "whole_char": True},
    "go": {"comment": _C_COMMENT, "string": _BACKTICK + "|" + _DQ + "|" + _CHAR, "parts": None},
    "rust": {"doc": r"//![^\n]*|///(?!/)[^\n]*|/\*\*(?![/*])[\s\S]*?\*/|/\*![\s\S]*?\*/",
             "comment": _C_COMMENT,
             "string": 'b?r(?P<hashes>#*)"[\\s\\S]*?"(?P=hashes)|b?' + _DQ_MULTI + "|b?" + _CHAR,
             "parts": re.compile(r"""^b?"|"$|""" + _RUST_ESCAPE + r"""|[^\\"]+|["\\]"""), "whole_char": True,
             "whole_raw": True},
    "typescript": {"comment": _C_COMMENT, "string": _BACKTICK + "|" + _DQ + "|" + _SQ, "parts": None,
                   "template": True},
}
_LICENCE = re.compile(r"copyright|licen[cs]e|SPDX", re.I)
_DOC_PARTS = re.compile(r"^/\*[*!]|\*/$|[^*/]+|[*/]")      # a Rust block doc comment, as Pygments' doccomment state
_TEMPLATE = re.compile(r"\$\{([^{}]*)\}")


@lru_cache(maxsize=None)
def _pattern(lang):
    f = _LANGS[lang]
    doc = f"(?P<doc>{f['doc']})|" if "doc" in f else ""
    return re.compile(f"{doc}(?P<comment>{f['comment']})|(?P<string>{f['string']})|"
                      f"(?P<tok>{_IDENT}|{_NUMBER}|{_OPS}|\\S)")


def language(pack):
    return CODE_LEXERS[pack]


def family(pack):
    """The language whose rules a pack's documents follow (one per Pygments lexer used)."""
    return language(pack)


def _python_docstring(text, start, value):
    """Pygments' docstring rule: a triple-quoted string (prefix r, u or b at most) first on its line is one String.Doc."""
    body = value.lstrip("rRuUbBfF")
    prefix = value[:len(value) - len(body)]
    if body[:3] not in ("'''", '"""') or len(prefix) > 2 or "f" in prefix.lower():
        return False
    return not text[text.rfind("\n", 0, start) + 1:start].strip()


def string_tokens(lang, value):
    """The tokens of one string literal, as the language's Pygments lexer cuts it."""
    f = _LANGS[lang]
    if f.get("template") and value.startswith("`"):
        out, last, inner = ["`"], 0, value[1:-1]
        for m in _TEMPLATE.finditer(inner):
            out += [inner[last:m.start()], "${", *_TOKEN.findall(m.group(1)), "}"]
            last = m.end()
        out += [inner[last:], "`"]
        return [t for t in out if t.strip()]
    if (f["parts"] is None or (f.get("whole_char") and value.lstrip("b").startswith("'"))
            or (f.get("whole_raw") and value.lstrip("b").startswith("r"))):
        return [value]
    prefix = ""
    if lang == "python":                                      # Pygments: the prefix (r, b, f, u) is its own token
        body = value.lstrip("rRbBuUfF")
        prefix, value = value[:len(value) - len(body)], body
    return ([prefix] if prefix else []) + [t for t in f["parts"].findall(value) if t.strip()]


def code_shingles_fast(text, pack):
    """(token 5-gram hashes as joined 8-byte values, nonblank lines after comment removal), like code_shingles."""
    tokens, lines = code_tokens_fast(text, pack)
    return gram_hashes(tokens, 5), lines


def code_tokens_fast(text, pack):
    """code_shingles_fast's tokens and line count, before hashing."""
    lang = language(pack)
    rx = _pattern(lang)
    tokens, pieces, last = [], [], 0
    for m in rx.finditer(text):
        value = m.group()
        kind = m.lastgroup                                    # the outer group closes last, so a raw string is "string"
        if kind in ("hashes", "delim"):
            kind = "string"
        pieces.append(text[last:m.start()])                   # the whitespace between tokens, for the line count
        last = m.end()
        doc = kind == "doc" or (kind == "string" and lang == "python" and _python_docstring(text, m.start(), value))
        if kind == "comment" or (doc and not tokens and _LICENCE.search(value)):
            pieces.append("\n" * value.count("\n"))
            continue
        pieces.append(value)
        if kind == "doc":
            tokens.extend(t for t in (_DOC_PARTS.findall(value) if value.startswith("/*") else [value]) if t.strip())
        elif doc:                                             # a Python docstring: its prefix, then one token
            body = value.lstrip("rRuUbB")
            tokens.extend(t for t in (value[:len(value) - len(body)], body) if t)
        elif kind == "string":
            tokens.extend(string_tokens(lang, value))
        else:
            tokens.append(value)
    pieces.append(text[last:])
    lines = sum(bool(line.strip()) for line in "".join(pieces).splitlines())
    return tokens, lines
