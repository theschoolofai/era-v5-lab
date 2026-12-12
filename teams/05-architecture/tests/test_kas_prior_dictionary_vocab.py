"""A kas_v2 head at the final dictionary's vocabulary gets its unigram prior.

The production shards use the final dictionary named in Team 6's stage config (configs/mixture/stage1_placeholder.yaml),
whose row count Team 6 pins in configs/mixture/byte_table_pins.json: 1,287,967. With model.head_mode: kas_v2, the head
dry run 2 used (configs/arms/dryrun2.yaml), building the head calls week2.kas_v2.initialize_prior, which loads a counts
file with one entry per id. Dry run 2's arm sets no model.kas_prior, so the defaults apply: Team 3's p1536_counts.json,
made for the 131,072 ids of the p1536 tokenizer. load_counts refuses it ("Unigram counts vocabulary mismatch"), and the
model is not built. There is no counts file for the final dictionary yet.

initialize_prior reads only out_features and unigram from the head; KASHead sets both from the byte table's row count.
The test passes an object with those two fields, not a full 1,287,967-row KASHead. When the main run's arm exists, read
its model.kas_prior here instead of dry run 2's.

The setup (the pinned row count, dry run 2's head_mode and kas_prior) is read in setUpClass, so a broken setup is
reported as an error, not as the expected failure.

Expected to fail on main 3d7c3f8f: load_counts refuses the 131,072-id default for a 1,287,967-id head. #1867 moves the
model to the dictionary's vocabulary; its "Still needed" list does not include the counts file. Remove
@unittest.expectedFailure with the fix; until then a pass is an unexpected success.

  cd teams/05-architecture/tests && python -m pytest test_kas_prior_dictionary_vocab.py -q
"""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch
import yaml

TEAM = Path(__file__).resolve().parents[1]
MIXTURE = TEAM.parent / "06-performance" / "configs" / "mixture"
sys.path.insert(0, str(TEAM / "harness"))
from week2.kas_v2 import initialize_prior


def dictionary_rows():
    """The row count Team 6 pins for the dictionary its stage config names."""
    stage = yaml.safe_load((MIXTURE / "stage1_placeholder.yaml").read_text(encoding="utf8"))
    pins = json.loads((MIXTURE / "byte_table_pins.json").read_text(encoding="utf8"))
    return pins[stage["shards"]["dictionary_sha256"]]["rows"]


class KasPriorDictionaryVocabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = dictionary_rows()
        arm = yaml.safe_load((TEAM / "configs" / "arms" / "dryrun2.yaml").read_text(encoding="utf8"))
        if arm["model"].get("head_mode") != "kas_v2":
            raise AssertionError(f"setup: dry run 2's head_mode is {arm['model'].get('head_mode')!r}, not kas_v2")
        cls.settings = arm["model"].get("kas_prior", {})

    @unittest.expectedFailure
    def test_a_kas_v2_head_at_the_dictionary_vocabulary_gets_its_prior(self):
        rows, settings = self.rows, self.settings
        head = SimpleNamespace(out_features=rows, unigram=torch.nn.Parameter(torch.zeros(rows)))
        try:
            initialize_prior(head, settings)
        except ValueError as error:
            self.fail(
                f"a kas_v2 head at the dictionary's {rows:,} ids gets no prior: {error} "
                f"(kas_prior {settings or 'unset, so the default 03-tokenizer/counts/p1536_counts.json'})"
            )
        self.assertTrue(bool(torch.isfinite(head.unigram).all()))
        self.assertGreater(float(head.unigram.std()), 0.0, "the prior was left at zero")


if __name__ == "__main__":
    unittest.main()
