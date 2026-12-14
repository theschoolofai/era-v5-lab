"""#1901: above the p1536 vocabulary (131,072 ids) validate refuses a config that leaves model.head_mode out.

Left out, the model builds the legacy dense untied head, vocab_size x n_embd (5.28B parameters at the final
dictionary's 1,287,967 ids and width 4096). Team 1's test_head_mode_named_at_dictionary_vocab.py (#1887) checks the
same at the dictionary's pinned row count; this file checks the limit itself.

  cd teams/05-architecture/tests && python -m pytest test_head_mode_vocab_limit.py -q
"""

from pathlib import Path
import sys
import unittest

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
from week2.config import DENSE_HEAD_MAX_VOCAB, load_runtime, validate  # noqa: E402


def head_mode_errors(arm, vocab_size):
    config = load_runtime(TEAM / "configs" / "arms" / arm)
    config["model"]["vocab_size"] = vocab_size
    return [e for e in validate(config) if "head_mode" in e]


class HeadModeVocabLimitTests(unittest.TestCase):
    def test_the_limit_is_the_p1536_vocabulary(self):
        self.assertEqual(DENSE_HEAD_MAX_VOCAB, 131072)

    def test_a_dense_head_by_default_is_still_accepted_up_to_the_limit(self):
        self.assertEqual(head_mode_errors("exp2_muon.yaml", DENSE_HEAD_MAX_VOCAB), [])

    def test_one_id_above_the_limit_needs_the_head_named(self):
        errors = head_mode_errors("exp2_muon.yaml", DENSE_HEAD_MAX_VOCAB + 1)
        self.assertEqual(len(errors), 1)
        self.assertIn("131,073 ids", errors[0])

    def test_a_named_kas_head_passes_above_the_limit(self):
        self.assertEqual(head_mode_errors("dryrun2.yaml", 1287967), [])


if __name__ == "__main__":
    unittest.main()
