"""Write ../clean.py, cleaner v1.4: cleaner v1.3 with the 11 non-parquet packs of the source list registered, and the cards of
../sheets/specv1_4_cards.md.

  python -I build_clean.py [--sheet ../../spec_v1_3/sheets/specv1_3.md] [--out ../clean.py]

Cleaner v1.4 is what spec v1.3's own builder (../../spec_v1_3/build/build_clean.py, loaded from its file and not changed) makes
from the spec v1.3 sheet followed by the v1.4 cards, with these of its settings changed:
- NO_MEDICINE_PACKS also names the 11 packs that are in neither the cleaner's table nor the shards pack table (TSAI, 5 Dec 2026):
  IndicCorpV2 pa, as, ne, mai, gom, doi and brx; code-swallow-code-v2 and code-opc-annealing; math-swallow-math-v2; sci-pes2o.
  They are the rows of teams/02-data-b/supply/non_parquet_v1.csv (#1402) that cleaner v1.3 does not know. They have no medicine
  of their own, so only the shared cards run on them (keys, DA-E3-005; e-mail addresses, DA-F1-007), as on the six packs that
  v1.3 registered.
- CLEANER_VERSION is "1.4".
- rules() reads the sheet and then the v1.4 cards, which are numbered on from the sheet's last medicine, and puts each card in
  front of its family's first rule, so it runs before the family's other rules. factory() names the cards file in a card's
  comment.

The v1.4 cards map U+202F (narrow no-break space) to a plain space on the English, math and science packs (#1463). The sheet,
the other rules and every other pack are as in v1.3. spec_v1_3/ is not changed: its clean.py keeps the pin that the corpus-v1
stream run of record names. pipeline/clean.json keeps v1.3 until G1 and G2 move it together with cleaner_sha256 in
teams/02-data-b/pipeline/pins_v1.json (#1502).
"""
import argparse
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent
V13 = SPEC.parent / "spec_v1_3"
V13_BUILDER = V13 / "build" / "build_clean.py"
V13_SHEET = V13 / "sheets" / "specv1_3.md"
CARDS = SPEC / "sheets" / "specv1_4_cards.md"
CLEANER_VERSION = "1.4"
# pack_id -> family, in non_parquet_v1.csv's order. A family is a key of _PIPELINES: indic, code, math or sci.
NEW_PACKS = {
    "ind-pa-indiccorp": "indic", "ind-as-indiccorp": "indic", "ind-ne-indiccorp": "indic", "ind-mai-indiccorp": "indic",
    "ind-gom-indiccorp": "indic", "ind-doi-indiccorp": "indic", "ind-brx-indiccorp": "indic",
    "code-swallow-code-v2": "code", "code-opc-annealing": "code", "math-swallow-math-v2": "math", "sci-pes2o": "sci",
}


def cards_text():
    """The v1.4 cards, from their first medicine heading on."""
    text = CARDS.read_text(encoding="utf-8")
    return text[text.index("\n## Medicine ") + 1:]


class SheetAndCards:
    """A sheet followed by the v1.4 cards: what v1.3's rules() reads. Its name is the sheet's."""

    def __init__(self, sheet):
        self.sheet = Path(sheet)
        self.name = self.sheet.name

    def read_text(self, encoding):
        return self.sheet.read_text(encoding=encoding).rstrip("\n") + "\n\n\n" + cards_text()


def builder():
    """Spec v1.3's builder, loaded from its file, with the v1.4 settings. build(sheet, dest) writes the cleaner."""
    spec = importlib.util.spec_from_file_location("build_clean_v1_3", V13_BUILDER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert not set(NEW_PACKS) & set(module.NO_MEDICINE_PACKS), "a v1.4 pack is registered in v1.3 already"
    module.NO_MEDICINE_PACKS = {**module.NO_MEDICINE_PACKS, **NEW_PACKS}
    module.CLEANER_VERSION = CLEANER_VERSION
    card_ids = [section[3] for section in module.SECTION.findall(cards_text())]
    assert card_ids, "the v1.4 cards file has no card"
    v13_rules, v13_factory = module.rules, module.factory

    def rules(sheet, include_deferred=False):
        out = v13_rules(SheetAndCards(sheet), include_deferred)
        cards = [r for r in out if r["id"] in card_ids]
        rest = [r for r in out if r["id"] not in card_ids]
        for card in reversed(cards):  # in front of the family's first rule; the cards keep their order
            rest.insert(next(i for i, r in enumerate(rest) if r["family"] == card["family"]), card)
        return rest

    module.rules = rules
    module.factory = lambda r, sheet: v13_factory(r, CARDS.name if r["id"] in card_ids else sheet)
    return module


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", type=Path, default=V13_SHEET)
    ap.add_argument("--out", type=Path, default=SPEC / "clean.py")
    args = ap.parse_args()
    builder().build(args.sheet, args.out)
