"""Script of a text by Unicode block (letters and marks only; digits, spaces, punctuation ignored).

dominant(text) -> (script, share): the script with most letters and its share of all letters.
Blocks: Deva, Beng (Bengali and Assamese), Guru, Gujr, Orya, Taml, Telu, Knda, Mlym, Arab, Latn.
Not a language ID: Marathi and Hindi are both Deva, Assamese and Bengali both Beng (task 0 tool decides language).
"""
import collections
import unicodedata

BLOCKS = [(0x0900, 0x097F, "Deva"), (0x0980, 0x09FF, "Beng"), (0x0A00, 0x0A7F, "Guru"), (0x0A80, 0x0AFF, "Gujr"),
          (0x0B00, 0x0B7F, "Orya"), (0x0B80, 0x0BFF, "Taml"), (0x0C00, 0x0C7F, "Telu"), (0x0C80, 0x0CFF, "Knda"),
          (0x0D00, 0x0D7F, "Mlym"), (0x0600, 0x06FF, "Arab"), (0x0041, 0x024F, "Latn"), (0xA8E0, 0xA8FF, "Deva")]


def script_of(ch):
    o = ord(ch)
    for lo, hi, name in BLOCKS:
        if lo <= o <= hi:
            return name
    return "Other"


def counts(text):
    c = collections.Counter()
    for ch in text:
        if unicodedata.category(ch)[0] in "LM":
            c[script_of(ch)] += 1
    return c


def dominant(text):
    c = counts(text)
    n = sum(c.values())
    if not n:
        return ("none", 0.0)
    s, k = c.most_common(1)[0]
    return (s, k / n)


def flatten(v):
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        return " ".join(flatten(x) for x in v.values())
    if isinstance(v, (list, tuple)):
        return " ".join(flatten(x) for x in v)
    return ""
