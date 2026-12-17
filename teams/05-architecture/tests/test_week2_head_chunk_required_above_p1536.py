"""Above the p1536 vocabulary, validate requires run.head_chunk (#2118).

With run.head_chunk unset or 0, the head scores every scored position of a microbatch over all vocab_size ids in one
call (scored_ntp_loss in train_week2.py). Dry run 2's arm leaves it unset, which is fine at 131,072 ids. At the final
dictionary's 1,287,967 ids one 2,048-position microbatch then needs about 84 GB for the KAS head alone (#2050's eight
copies), and validate on main accepted that config. These tests resolve dry run 2's arm, set the vocabulary, and check
what validate says about run.head_chunk. No model is built.

  cd teams/05-architecture/tests && python -m pytest test_week2_head_chunk_required_above_p1536.py -q
"""

import json
from pathlib import Path
import sys
import unittest

import yaml

TEAM = Path(__file__).resolve().parents[1]
MIXTURE = TEAM.parent / "06-performance" / "configs" / "mixture"
sys.path.insert(0, str(TEAM / "harness"))
from week2.config import DENSE_HEAD_MAX_VOCAB, load_runtime, validate  # noqa: E402


def dictionary_rows():
    """The row count Team 6 pins for the dictionary its stage config names (as test_head_mode_named_at_dictionary_vocab)."""
    stage = yaml.safe_load((MIXTURE / "stage1_placeholder.yaml").read_text(encoding="utf8"))
    pins = json.loads((MIXTURE / "byte_table_pins.json").read_text(encoding="utf8"))
    return pins[stage["shards"]["dictionary_sha256"]]["rows"]


def dryrun2(vocab=None, **run):
    config = load_runtime(TEAM / "configs" / "arms" / "dryrun2.yaml")
    if vocab is not None:
        config["model"]["vocab_size"] = vocab
    config["run"].update(run)
    return config


def chunk_errors(config):
    return [e for e in validate(config) if "run.head_chunk must be set" in e]


class HeadChunkRequiredTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = dryrun2()
        if base["run"].get("head_chunk") is not None or base["model"]["head_mode"] != "kas_v2":
            raise AssertionError("setup: dry run 2's arm must leave run.head_chunk unset and name head_mode kas_v2")
        if base["model"]["vocab_size"] != DENSE_HEAD_MAX_VOCAB:
            raise AssertionError(f"setup: dry run 2's arm has {base['model']['vocab_size']:,} ids, not 131,072")
        cls.rows = dictionary_rows()

    def test_dry_run_2_at_the_p1536_vocabulary_is_unchanged(self):
        self.assertEqual(validate(dryrun2()), [])

    def test_unset_one_id_above_the_p1536_vocabulary_is_refused(self):
        errors = chunk_errors(dryrun2(DENSE_HEAD_MAX_VOCAB + 1))
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("left out at 131,073 ids", errors[0])
        self.assertIn("#2118", errors[0])

    def test_unset_at_the_dictionary_vocabulary_is_refused(self):
        self.assertEqual(self.rows, 1_287_967)
        errors = chunk_errors(dryrun2(self.rows))
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("left out at 1,287,967 ids", errors[0])

    def test_zero_at_the_dictionary_vocabulary_is_refused(self):
        errors = chunk_errors(dryrun2(self.rows, head_chunk=0))
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("0 at 1,287,967 ids", errors[0])

    def test_positions_or_auto_at_the_dictionary_vocabulary_validate(self):
        for run in ({"head_chunk": 768}, {"head_chunk": "auto", "head_chunk_budget_mb": 4096}):
            with self.subTest(**run):
                self.assertEqual(validate(dryrun2(self.rows, **run)), [])

    def test_an_invalid_value_gets_only_the_format_error(self):
        errors = validate(dryrun2(self.rows, head_chunk=-1))
        self.assertEqual(chunk_errors(dryrun2(self.rows, head_chunk=-1)), [])
        self.assertTrue(any("whole number of positions" in e for e in errors), errors)

    def test_without_a_vocabulary_this_check_adds_nothing(self):
        config = dryrun2()
        del config["model"]["vocab_size"]
        self.assertEqual(chunk_errors(config), [])

    def test_mtp_at_the_dictionary_vocabulary_validates_neither_way_today(self):
        """MTP ignores the chunk limit (#1889, #1919), so with MTP on no head_chunk setting validates above 131,072 ids."""
        unset = dryrun2(self.rows)
        unset["model"].update(mtp=True, mtp_weight=0.3)
        self.assertEqual(len(chunk_errors(unset)), 1)
        chunked = dryrun2(self.rows, head_chunk=768)
        chunked["model"].update(mtp=True, mtp_weight=0.3)
        errors = validate(chunked)
        self.assertEqual(chunk_errors(chunked), [])
        self.assertTrue(any("run.head_chunk with model.mtp is not supported" in e for e in errors), errors)


if __name__ == "__main__":
    unittest.main()
