"""A config at the final dictionary's vocabulary names its output head before the model is built.

The output head is TSAI's choice (configs/config_v1.yaml: "TSAI decides the output head"), and only dry run 2's arm and
the KAS smoke arm set model.head_mode. On main 3d7c3f8f (the line numbers here are from it), validate accepted a config
without it (week2/config.py:509-510), and the model then built the legacy dense untied head, nn.Linear(n_embd,
vocab_size) (week2/model.py:468). At the final dictionary's 1,287,967 ids (Team 6's pins; #1867 moves config_v1's
vocab_size there) that head is 5.28B parameters at width 4096, where the KAS head that harness/sizing.py and
docs/model_size_working.md assume is about 92M. Neither the launcher nor #1866 nor #1867 checked the key, so a main-run
arm that did not inherit dry run 2 got the dense head without a word.

The test resolves exp2_muon.yaml (the T2 shape dry run 2 builds on, with no head_mode), sets the dictionary's
vocabulary, and expects validate to name the missing head. The control resolves dry run 2's arm (head_mode kas_v2) at
the same vocabulary, with run.head_chunk set as #2118 requires there, and expects no head error, so the vocabulary alone is
not what validate refuses. No model is built.
The test's config and its setup check (exp2_muon.yaml sets no head_mode) are in setUpClass, so a broken setup is
reported as an error.

On main 3d7c3f8f validate returned no error, and the dense head would be 659,439,104 parameters at T2's width of 512
(#1901). Release's #1908 makes validate refuse a config above the p1536 vocabulary that leaves out model.head_mode, and
the test passes on main now.

  cd teams/05-architecture/tests && python -m pytest test_head_mode_named_at_dictionary_vocab.py -q
"""

import json
from pathlib import Path
import sys
import unittest

import yaml

TEAM = Path(__file__).resolve().parents[1]
MIXTURE = TEAM.parent / "06-performance" / "configs" / "mixture"
sys.path.insert(0, str(TEAM / "harness"))
from week2.config import load_runtime, validate  # noqa: E402


def dictionary_rows():
    """The row count Team 6 pins for the dictionary its stage config names."""
    stage = yaml.safe_load((MIXTURE / "stage1_placeholder.yaml").read_text(encoding="utf8"))
    pins = json.loads((MIXTURE / "byte_table_pins.json").read_text(encoding="utf8"))
    return pins[stage["shards"]["dictionary_sha256"]]["rows"]


def at_dictionary_vocab(arm):
    config = load_runtime(TEAM / "configs" / "arms" / arm)
    config["model"]["vocab_size"] = dictionary_rows()
    return config


def head_errors(errors):
    return [e for e in errors if "head" in e.lower()]


class HeadModeNamedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.headless = at_dictionary_vocab("exp2_muon.yaml")
        if "head_mode" in cls.headless["model"]:
            raise AssertionError(
                f"setup: exp2_muon.yaml now sets head_mode {cls.headless['model']['head_mode']!r}; the test "
                "needs an arm without it"
            )
        cls.headless_errors = validate(cls.headless)

    def test_control_dry_run_2s_named_head_validates_at_the_dictionary_vocabulary(self):
        config = at_dictionary_vocab("dryrun2.yaml")
        self.assertEqual(config["model"]["head_mode"], "kas_v2")
        config["run"]["head_chunk"] = 768  # #2118: above the p1536 vocabulary the head must be chunked
        self.assertEqual(head_errors(validate(config)), [])

    def test_a_config_without_head_mode_is_refused_at_the_dictionary_vocabulary(self):
        model, errors = self.headless["model"], self.headless_errors
        self.assertTrue(
            any("head_mode" in e for e in errors),
            f"validate accepts model.head_mode left out at {model['vocab_size']:,} ids, so the model builds a dense "
            f"untied head of {model['vocab_size'] * model['n_embd']:,} parameters at width {model['n_embd']}; "
            f"validate's errors: {errors or 'none'}",
        )


if __name__ == "__main__":
    unittest.main()
