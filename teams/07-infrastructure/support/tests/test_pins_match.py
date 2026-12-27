"""slurm/pins_match.py: the exported TOKENIZER_SHA / DICTIONARY_SHA against the stage config's shards: block."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "..", "slurm", "pins_match.py")
sys.path.insert(0, os.path.dirname(SCRIPT))
sys.dont_write_bytecode = True  # no slurm/__pycache__: test_queue.py's test_every_cluster_path_exists reads every entry of slurm/
import pins_match  # noqa: E402

TOK, DIC = "e6b93a93a60520d7" + "1" * 48, "12940ddad79d" + "2" * 52
PINS = {"TOKENIZER_SHA": TOK, "DICTIONARY_SHA": DIC}


def stage(tmp_path, text):
    path = tmp_path / "stage.yaml"
    path.write_text(text)
    return str(path)


def shards(tok=TOK, dic=DIC):
    return f"shards:\n  roots: [$G6_SHARD_ROOT]\n  tokenizer_sha256: {tok}\n  dictionary_sha256: {dic}\n"


def test_equal_pins_pass(tmp_path):
    assert pins_match.check(stage(tmp_path, shards()), PINS) == ""


def test_the_placeholder_stage_config_matches_the_published_pins():
    """Team 6's stage1_placeholder.yaml carries the p1536 tokenizer file and indic3 dictionary pins (#1510)."""
    path = os.path.join(HERE, "..", "..", "..", "06-performance", "configs", "mixture", "stage1_placeholder.yaml")
    pins = {"TOKENIZER_SHA": "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b",
            "DICTIONARY_SHA": "12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584"}
    assert pins_match.check(path, pins) == ""


def test_swapped_pins_are_named(tmp_path):
    problem = pins_match.check(stage(tmp_path, shards()), {"TOKENIZER_SHA": DIC, "DICTIONARY_SHA": TOK})
    assert "TOKENIZER_SHA" in problem and "DICTIONARY_SHA" in problem and "look swapped" in problem
    assert "cluster.env" in problem


def test_one_wrong_pin_names_only_that_pin(tmp_path):
    problem = pins_match.check(stage(tmp_path, shards(dic="3" * 64)), PINS)
    assert "DICTIONARY_SHA" in problem and "TOKENIZER_SHA 1" not in problem and "swapped" not in problem


def test_config_without_full_pins_or_shards_block(tmp_path):
    assert "not a full sha256" in pins_match.check(stage(tmp_path, shards(tok="e6b93a93")), PINS)
    assert "no shards: block" in pins_match.check(stage(tmp_path, "stages: []\n"), PINS)
    assert "cannot read the stage config" in pins_match.check(str(tmp_path / "missing.yaml"), PINS)
    assert "cannot read the stage config" in pins_match.check(stage(tmp_path, "shards: [\n"), PINS)


def test_command_line_exit_codes(tmp_path):
    config = stage(tmp_path, shards())
    run = lambda env, *args: subprocess.run([sys.executable, SCRIPT, *args], env={**os.environ, **env},
                                            capture_output=True, text=True)
    ok = run(PINS, config)
    assert ok.returncode == 0 and ok.stdout == ""
    bad = run({"TOKENIZER_SHA": DIC, "DICTIONARY_SHA": TOK}, config)
    assert bad.returncode == 1 and "look swapped" in bad.stdout
    assert run(PINS).returncode == 2
