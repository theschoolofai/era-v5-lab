"""The stage config must be able to name the shard set the run trains on, so that a start on another one is refused.

(#1950, fixed by #1939.) On main 0863fad3 (the line numbers here are from it), the loader worked out the shard catalog
at start (loader.py:256-257: catalog_sha256, LD-005: payload, index, counts, dictionary, encoder and labels of every
shard) and compared it only on resume (loader.py:1139-1140). The shards keys (config.py:23-24) pinned the tokenizer and
the dictionary, not the shard set, and check_keys (config.py:309-315) refused any other key. So at the first start, or
a start without a saved state, shards.roots alone decided the data: another release made with the same dictionary (an
older store, a store that is still committing parts, a sample folder) opened with no error.

The test makes two releases of Team 6's synthetic corpus (test_mixture_loader.Corpus, seeds 0 and 1: the same packs
and pins, other documents). With shards.catalog_sha256 set to release A's catalog, the loader must open A and refuse B
with a ValueError; the message is not checked. The key name and the digest (the loader's own catalog, as in its state)
were this test's proposal, and #1939 takes both. Two controls: without a pin, B opens (only the pin stops the switch),
and a resume of A's state on B is refused. The loader builds, the outcomes and the setup checks (the releases differ,
with the same pins) are in setUpClass, so a broken setup is reported as an error.

On main 0863fad3 shards.catalog_sha256 was an unknown key, so even release A was refused. Release's #1939 added the
key, and the test passes on main now.

  cd teams/06-performance/correctness && python -m pytest test_mixture_catalog_pin.py -q
"""
from __future__ import annotations

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest


HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]          # teams/06-performance (as conftest.py does) and this folder

from dataio.mixture import loader as ml               # noqa: E402
from test_mixture_loader import Corpus                 # noqa: E402

KEY = "catalog_sha256"                                  # the proposed shards key


def build(corpus, pin=None):
    """("opened", loader) or ("refused", message) for a loader on `corpus`, with shards.KEY = pin when given."""
    cfg = corpus.config()
    if pin is not None:
        cfg["shards"][KEY] = pin
    try:
        return "opened", ml.MixtureLoader(cfg)
    except ValueError as e:
        return "refused", str(e)


class CatalogPinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as temp:
            a, b = Corpus(Path(temp) / "a", seed=0), Corpus(Path(temp) / "b", seed=1)
            cls.pins_a = {k: v for k, v in a.config()["shards"].items() if k != "roots"}
            cls.pins_b = {k: v for k, v in b.config()["shards"].items() if k != "roots"}
            state_a, loader_b = build(a)[1].state_dict(), build(b)[1]
            cls.cat_a, cls.cat_b = state_a["catalog"], loader_b.catalog
            try:
                loader_b.load_state_dict(state_a)
                cls.resume = "resumed"
            except ValueError as e:
                cls.resume = str(e)
            cls.unpinned_b = build(b)[0]
            cls.pinned_a = build(a, cls.cat_a)
            cls.pinned_b = build(b, cls.cat_a)
            cls.pinned_a = (cls.pinned_a[0], cls.pinned_a[1].catalog if cls.pinned_a[0] == "opened" else cls.pinned_a[1])
            cls.pinned_b = (cls.pinned_b[0], cls.pinned_b[1].catalog if cls.pinned_b[0] == "opened" else cls.pinned_b[1])
        # The setup checks raise RuntimeError, so a broken setup is reported as an error.
        if cls.pins_a != cls.pins_b:
            raise RuntimeError(f"setup: the two releases have other pins: {cls.pins_a} and {cls.pins_b}")
        if cls.cat_a == cls.cat_b or len(cls.cat_a) != 64:
            raise RuntimeError(f"setup: the two releases do not have two catalogs: {cls.cat_a} and {cls.cat_b}")

    def test_control_without_a_pin_another_release_opens(self):
        self.assertEqual(self.unpinned_b, "opened")

    def test_control_a_resume_on_another_release_is_refused(self):
        self.assertIn("is not this loader's", self.resume)

    def test_a_start_on_another_release_than_the_pinned_one_is_refused(self):
        self.assertEqual(
            (self.pinned_a[0], self.pinned_b[0]), ("opened", "refused"),
            f"shards.{KEY} = release A's catalog {self.cat_a[:12]}...: release A {self.pinned_a[0]}, release B (catalog "
            f"{self.cat_b[:12]}...) {self.pinned_b[0]} ({self.pinned_b[1][:160]}); the pin must open A and refuse B",
        )


if __name__ == "__main__":
    unittest.main()
