"""What the loader says when a pack inside an always-on entry reaches its cap (#1925).

Inside an always-on entry, a pack at its cap hands its share to the entry's other packs, and caps.on_exhausted: stop
applies to the ordinary lanes only (loader.py, V2-LD-002/003). Until TSAI and Team 2 decide the behaviour (#1406,
#1925), the loader says so: a start-up note, in notes and as a warning, when an always-on entry has capped packs under
on_exhausted: stop, and one warning per pack, with its batch, when a pack of the entry reaches its cap. The note
changes no batch.

Team 1's test of the behaviour itself, test_mixture_cap_inside_always_on.py (#1930), stays an expected failure: this
change does not decide it.

The corpus is Team 6's synthetic one (test_mixture_loader.Corpus: Hindi 5 and Tamil 3 in the Indic split, Tamil one
small pack), with the Indic share at 0.4 and max_source_passes 3, so the Tamil pack reaches its cap first.

  cd teams/06-performance/correctness && python -m pytest test_mixture_cap_note.py -q
"""
from __future__ import annotations

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
import warnings

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]          # teams/06-performance (as conftest.py does) and this folder

from dataio.mixture import loader as ml                # noqa: E402
from test_mixture_loader import Corpus, run_to_cap     # noqa: E402

SHARE = 0.4                                            # the Indic always-on share
PASSES = 3                                             # caps.max_source_passes: "3 repeats" = 3 reads (TSAI)
TAMIL = "ind-ta-sangraha-v"


class CapNoteTests(unittest.TestCase):
    """#1925, until the decision: the loader says that a capped Indic language hands its share to the others."""

    def build(self, caps, on_exhausted=None):
        if on_exhausted is not None:
            caps = dict(caps, on_exhausted=on_exhausted)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            loader = ml.MixtureLoader(self.corpus.config(caps=caps, always_on=self.corpus.always_on(SHARE)))
        return loader, [str(w.message) for w in seen if "#1925" in str(w.message)]

    def setUp(self):
        self.temp = TemporaryDirectory(ignore_cleanup_errors=True)
        self.corpus = Corpus(Path(self.temp.name))

    def tearDown(self):
        self.temp.cleanup()

    def test_a_start_note_when_the_entry_has_caps_under_stop(self):
        loader, said = self.build({"max_source_passes": PASSES})
        self.assertEqual(len(said), 1, said)
        self.assertIn("inside always-on indic, a pack at its cap hands its share", said[0])
        self.assertIn(said[0], loader.notes)

    def test_no_note_without_caps_or_under_redistribute(self):
        for caps, mode in (({}, None), ({"max_source_passes": PASSES}, "redistribute")):
            loader, said = self.build(caps, mode)
            self.assertEqual(said, [], (caps, mode))
            self.assertFalse([n for n in loader.notes if "#1925" in n])

    def test_one_warning_per_capped_pack_with_its_batch(self):
        loader, _ = self.build({"max_source_passes": PASSES})
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            stop = run_to_cap(loader, [])
        said = [str(w.message) for w in seen if "reached its cap" in str(w.message)]
        tamil = [s for s in said if TAMIL in s]
        self.assertEqual(len(tamil), 1, said)
        self.assertRegex(tamil[0], r"^batch \d+: " + TAMIL + r" reached its cap .* inside always-on indic; its share "
                                   r"now goes to the entry's other packs")
        self.assertLessEqual(int(tamil[0].split(":")[0].split()[1]), stop)
        self.assertEqual(len(said), len(set(said)))

    def test_the_note_does_not_change_the_batches(self):
        a, _ = self.build({"max_source_passes": PASSES})
        with warnings.catch_warnings():
            warnings.simplefilter("error")          # a warning raised as an error must not be swallowed into the plan
            warnings.filterwarnings("ignore", message=".*#1925")
            b = ml.MixtureLoader(self.corpus.config(caps={"max_source_passes": PASSES},
                                                    always_on=self.corpus.always_on(SHARE)))
        self.assertEqual(a.config_sha256, b.config_sha256)
        for n in range(20):
            self.assertTrue(bool((a.next() == b.next()).all()), n)


if __name__ == "__main__":
    unittest.main()
