# Spec v1.4 cards: the medicines cleaner v1.4 adds to the spec v1.3 sheet

`../build/build_clean.py` reads the spec v1.3 sheet and then these cards, numbered on from the sheet's last medicine, and
runs each card first in its family. The cards map `U+202F` (narrow no-break space) to a plain space on the English, math
and science packs (#1463, question 3). Their checks are in #1463: on every sample-v0 document that holds a `U+202F`, the
card changes only that character, and the v1.3 rules after it give their own output with that mapping.


## Medicine 367 — english / A1 / `DA-A1-007`

1. **Disease:** A1, `U+202F` where the text means a plain space. Sample v0: en-dclm 34 documents, 365 characters; the
   other three English packs hold none (#1463).

2. **Medicine:** `U+202F` becomes `U+0020`, before the family's other rules.

```python
RULE_ID = "DA-A1-007"
CODE = "A1"
ACTION = "fix"
STATUS = "CANDIDATE"
SPEC_PACKS = {'en-dclm', 'en-fineweb-edu', 'en-nemotroncc', 'en-nemotroncc-synth'}


def medicine(doc):
    if doc.get("pack_id") not in SPEC_PACKS:
        return ("keep", doc["text"])
    text = doc["text"].replace(chr(0x202F), " ")
    return ("fix" if text != doc["text"] else "keep", text)
```

3. **Action:** fix. **Runs on:** the four English packs, first.
4. **Harm test:** a second reader's before-and-after review of changed sample documents, with ZWNJ and ZWJ counts
   unchanged (#1463, question 6). The 20 en-dclm rows of #1463's `fixtures_team1.json` are not read yet. The documents the
   card changes hold no joiner. The four gold sets pass and hold no `U+202F` (#1463).
5. **Side effects:** where `U+202F` grouped digits or kept a mark next to a word, a line can now break there.
6. **Spec v1.4:** status CANDIDATE, reviewer pending. Idempotent: the output holds no `U+202F`.


## Medicine 368 — math / A1 / `DA-A1-008`

1. **Disease:** A1, `U+202F` where the text means a plain space. Sample v0: math-finemath 11 documents, 90 characters,
   of which cleaner v1.3 leaves 45; math-megamath holds none (#1463).

2. **Medicine:** `U+202F` becomes `U+0020`, before the family's other rules.

```python
RULE_ID = "DA-A1-008"
CODE = "A1"
ACTION = "fix"
STATUS = "CANDIDATE"
SPEC_PACKS = {'math-finemath', 'math-megamath'}


def medicine(doc):
    if doc.get("pack_id") not in SPEC_PACKS:
        return ("keep", doc["text"])
    text = doc["text"].replace(chr(0x202F), " ")
    return ("fix" if text != doc["text"] else "keep", text)
```

3. **Action:** fix. **Runs on:** the two math packs, first.
4. **Harm test:** a second reader's before-and-after review of changed sample documents, with ZWNJ and ZWJ counts
   unchanged (#1463, question 6). The 11 math-finemath rows of #1463's `fixtures_team1.json` are not read yet. The
   documents the card changes hold no joiner. The two gold sets pass and hold no `U+202F` (#1463).
5. **Side effects:** where `U+202F` grouped digits or kept a mark next to a word, a line can now break there.
6. **Spec v1.4:** status CANDIDATE, reviewer pending. Idempotent: the output holds no `U+202F`.


## Medicine 369 — sci / A1 / `DA-A1-009`

1. **Disease:** A1, `U+202F` where the text means a plain space. Sample v0: sci-finepdfs 16 documents, 40 characters
   (#1463).

2. **Medicine:** `U+202F` becomes `U+0020`, before the family's other rules.

```python
RULE_ID = "DA-A1-009"
CODE = "A1"
ACTION = "fix"
STATUS = "CANDIDATE"
SPEC_PACKS = {'sci-finepdfs'}


def medicine(doc):
    if doc.get("pack_id") not in SPEC_PACKS:
        return ("keep", doc["text"])
    text = doc["text"].replace(chr(0x202F), " ")
    return ("fix" if text != doc["text"] else "keep", text)
```

3. **Action:** fix. **Runs on:** sci-finepdfs, first.
4. **Harm test:** a second reader's before-and-after review of changed sample documents, with ZWNJ and ZWJ counts
   unchanged (#1463, question 6). The 16 sci-finepdfs rows of #1463's `fixtures_team1.json` are not read yet. The
   documents the card changes hold no joiner. The gold set (202 documents) passes and holds no `U+202F` (#1463).
5. **Side effects:** where `U+202F` grouped digits or kept a mark next to a word, a line can now break there.
6. **Spec v1.4:** status CANDIDATE, reviewer pending. Idempotent: the output holds no `U+202F`.
