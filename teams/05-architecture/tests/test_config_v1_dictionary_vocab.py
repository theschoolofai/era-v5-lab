"""The signed config's vocabulary is the final dictionary's row count (#1510: 1,287,967 rows).

One vocabulary on the training path: config_v1.yaml (the trainer's and R3Config's size) equals the dictionary the
loader pins for the shards (Team 6's byte_table_pins.json, keyed by the stage config's dictionary_sha256). On main
before this change the config said 131,072 and train_week2.py refused the dictionary's table by id count.

    python -m pytest teams/05-architecture/tests/test_config_v1_dictionary_vocab.py -q
"""
import json
from pathlib import Path
import unittest

import yaml


TEAM = Path(__file__).resolve().parents[1]
CONFIG_V1 = TEAM / "configs" / "config_v1.yaml"
BYTE_TABLE_PINS = TEAM.parent / "06-performance" / "configs" / "mixture" / "byte_table_pins.json"
STAGE1 = TEAM.parent / "06-performance" / "configs" / "mixture" / "stage1_placeholder.yaml"


class ConfigVocabularyTests(unittest.TestCase):
    def test_config_v1_vocabulary_is_the_final_dictionarys_row_count(self):
        """One vocabulary on the training path: config_v1 (the trainer's and R3Config's size) equals the dictionary
        the loader pins for the shards (Team 6's byte_table_pins.json, #1510: 1,287,967 rows)."""
        conf = {r["key"]: r.get("value") for r in yaml.safe_load(CONFIG_V1.read_text(encoding="utf-8"))["settings"]}
        pins = json.loads(BYTE_TABLE_PINS.read_text(encoding="utf-8"))
        stage = yaml.safe_load(STAGE1.read_text(encoding="utf-8"))
        dictionary = stage["shards"]["dictionary_sha256"]
        self.assertIn(dictionary, pins, "the stage config's dictionary is not in byte_table_pins.json")
        self.assertEqual(int(conf["tokenizer.vocab_size"]), int(pins[dictionary]["rows"]))


if __name__ == "__main__":
    unittest.main()
