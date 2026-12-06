# Spec v1.4 cards: the medicines cleaner v1.4 changes in or adds to the spec v1.3 sheet

`../build/build_clean.py` reads the spec v1.3 sheet and then these cards.

- **Medicine 366, `DA-F1-007`** (e-mail addresses) replaces the sheet's medicine 366, which has the same number and ID:
  the builder leaves the sheet's card out and runs this one in its place, last on every pack. It is the v1.3 card
  narrowed with TSAI's option A (#1449, comment 7458903718, 6 Dec 2026): an address at a reserved example name is kept.
- **Medicines 367 to 369** are numbered on from the sheet's last medicine, and each runs first in its family. They map
  `U+202F` (narrow no-break space) to a plain space on the English, math and science packs (#1463, question 3). Their
  checks are in #1463: on every sample-v0 document that holds a `U+202F`, the card changes only that character, and the
  v1.3 rules after it give their own output with that mapping.


## Medicine 366 — shared / F1 / `DA-F1-007`

**Consolidation:** Spec v1.3's medicine 366, narrowed in v1.4. TSAI's choice on #1449 (comment 7458903718, 6 Dec 2026,
Rohan agreed to narrow the rule): option A, keep example and placeholder domains; role mailboxes, `.gov` and `.mil` stay
redacted. The matcher, the file endings and the replacement text are v1.3's.

1. **Disease:** F1 personal data, e-mail addresses only. The older F1 rules keep an address that is a role mailbox, an
   example domain or on an organisation's page, and the code, cadj-notebooks, cadj-stackexchange and four Indic packs
   have no e-mail rule at all.
2. **Medicine:** Every e-mail address becomes `<EMAIL>`, on every pack, as in v1.3, apart from an address at a reserved
   example name, which is kept: `example.com`, `example.org`, `example.net` and any name under them, any name under the
   reserved top-level domains `.example`, `.test`, `.invalid` and `.localhost` (RFC 2606, RFC 6761), and GitHub's no-reply
   addresses at `users.noreply.github.com`. No person's mailbox is at these names; FineWeb writes `email@example.com` and
   `firstname.lastname@example.org` in place of the addresses it removed. Role mailboxes (`info@`, `support@`) at any
   other domain, `.gov` and `.mil` addresses are masked, as in v1.3. `test.com`, `domain.com` and `email.com` are written as placeholders too, but
   anyone can register a name there and `email.com` is a webmail service, so an address there is masked. A name that ends
   like a file (`logo@2x.png`) is not an address and stays, as in v1.3.

```python
RULE_ID = "DA-F1-007"
SOURCE_RULE_ID = "DA-F1-007"
CODE = "F1"
ACTION = "fix"
STAGE = "40"
STATUS = "CANDIDATE"
SOURCE = "spec v1.3's DA-F1-007, narrowed with TSAI's option A (#1449)"
import re

# v1.3's pattern, the same as _F1_EMAIL_WITH_LIGATURES in spec_v1_3/build/f1_rule.py (test_clean_v1_4.py keeps the three equal): a single ligature counts as at least two TLD letters.
EMAIL = re.compile(
    r"(?<![\w.+%-])([A-Za-z0-9._%+\ufb00-\ufb06-]+)"
    r"@([A-Za-z0-9\ufb00-\ufb06-]+(?:\.[A-Za-z0-9\ufb00-\ufb06-]+)*"
    r"\.(?:[A-Za-z\ufb00-\ufb06]{2,}|[\ufb00-\ufb06]))(?![\w-]|\.[\w-])"
)

# A domain that ends like a file is an image or asset name, not an address (retina images such as logo@2x.png, npm-style names). This is the list of
# _F1_FILE_END in spec_v1_3/build/f1_rule.py without md, py and rs, which are also country domains (Moldova, Paraguay, Serbia): an address there is masked.
FILE_END = re.compile(r"(?i)\.(js|ts|go|java|c|h|cpp|hpp|css|html|json|png|jpg|svg|gif)$")

# Option A: the reserved example names (RFC 2606, RFC 6761) and GitHub's no-reply addresses. Registered look-alikes such as test.com, domain.com and email.com are not on it.
KEEP = re.compile(r"(?i)(?:^|\.)(?:example\.(?:com|org|net)|example|test|invalid|localhost|users\.noreply\.github\.com)$")

def _mask(match):
    domain = match.group(2)
    return match.group() if FILE_END.search(domain) or KEEP.search(domain) else "<EMAIL>"

def medicine_f1(doc):
    t = doc["text"]
    if "@" in t:  # an address holds an @
        t = EMAIL.sub(_mask, t)
    return ("fix" if t != doc["text"] else "keep", t)

class _EveryPack:
    """Stands for every pack in the cleaner's table. build_clean.py replaces `SPEC_PACKS = EVERY_PACK` with that table's SCOPE entry,
    so a pack registered later gets this rule without a change here; run on its own (harm_test.py) it accepts any pack name."""
    def __contains__(self, pack):
        return isinstance(pack, str)

EVERY_PACK = _EveryPack()
SPEC_PACKS = EVERY_PACK

def medicine(doc):
    if doc.get("pack_id") not in SPEC_PACKS:
        return ("keep", doc["text"])
    return medicine_f1(doc)
```

3. **Action:** fix. **Runs on:** every pack in the cleaner's table (49 at v1.4), last (after the family's rules, the
   shared F1 and `DA-E3-005`), as in v1.3. **Docs it touches:** 25 of the 19,000 sample documents, #1449's count for
   option A (v1.3's card: 165; the 112 of sci-finepdfs and the 23 of the Indic FineWeb-2 packs held only FineWeb's
   placeholders); none of the 19,000 holds an address at `test.com`, `domain.com` or `email.com`. On tokenizer sample v0,
   3,484 of 1,444,766 documents (v1.3's card: 7,528); 4,078 output documents differ from v1.3's card's, by 9,400 kept
   addresses. On the 11 packs' test parts, 2 sci-pes2o documents, as with v1.3's card.
4. **Harm test:** gold documents changed or dropped by this rule alone: 3 of 4,768 (33 packs with a gold set; v1.3's
   card: 4): cadj-commits 1 of 413 (a role mailbox) and en-nemotroncc 2 of 129 (two organisations' contact addresses,
   on no role list). ind-bn-fw2's one is spared (a FineWeb placeholder), so ind-bn-fw2 goes back to 2 changed or dropped
   of 227, within the 1% limit. en-nemotroncc's 2 are under TSAI's gold waiver (#1449).
5. **Side effects:** An address at a reserved example name is kept, where v1.3 masked it: FineWeb's placeholders, an
   example address in documentation or code (`user@example.com`, or an address at a name under it, such as
   `gitlab.example.com`), and a GitHub no-reply address in a commit, which names a GitHub account. An address at a
   registered look-alike (`test.com`, `domain.com`, `email.com`) is masked, as in v1.3. Every other address is masked as
   in v1.3, and no phone, address or drop decision changes.
6. **Spec v1.4:** status CANDIDATE, reviewer pending. Idempotent: `<EMAIL>` holds no `@`, and a kept address is kept
   again.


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
