"""The mixture loader refuses post-training shards (Data A's review of the post-training shard stack, #2328, 20-21 Dec). CPU only.

A post-training shard (teams/10-post-training/sft/post_shard.py) has the shard-v1 layout and the same pins as a pretraining shard, so it passes
every pin of `read_shard`: Data A reproduced all four roles being accepted with full verification. Its manifest names `role`, `mask_uri` and
`mask_sha256`; a pretraining manifest names none of them. The refusal is by that content, right after the schema check, so it does not depend on
the .bin header or on any pin.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from dataio.mixture import loader as ml
from dataio.mixture.shards import POST_TRAINING_KEYS, read_shard, read_shards
from test_mixture_loader import DICT_SHA256, EOS_ID, P1536_SHA256, Corpus

SHARD = "en-web-train-000000"
ROLES = ("sft", "rl_prompt", "dpo_chosen", "dpo_rejected")
MASK = {"mask_uri": f"{SHARD}.mask", "mask_sha256": "0" * 64}


def _edit(root: Path, **changes) -> Path:
    path = root / f"{SHARD}.json"
    m = json.loads(path.read_text())
    m.update(changes)
    path.write_text(json.dumps(m))
    return path


def _read(path: Path, verify: str = "size"):
    return read_shard(path, P1536_SHA256, EOS_ID, verify, dictionary_sha256=DICT_SHA256)


def test_an_ordinary_pretraining_shard_still_loads(tmp_path):
    Corpus(tmp_path)
    m = json.loads((tmp_path / f"{SHARD}.json").read_text())
    assert not set(POST_TRAINING_KEYS) & set(m)
    assert _read(tmp_path / f"{SHARD}.json").shard_id == SHARD


@pytest.mark.parametrize("verify", ["size", "full"])
@pytest.mark.parametrize("role", ROLES)
def test_a_shard_of_each_post_training_role_is_refused_with_valid_pins(tmp_path, role, verify):
    Corpus(tmp_path)
    path = _edit(tmp_path, role=role, **MASK)
    with pytest.raises(ValueError, match=rf"shard {SHARD} .*post-training shard \(the manifest names role, mask_uri, mask_sha256\).*role '{role}'"):
        _read(path, verify)


@pytest.mark.parametrize("verify", ["size", "full"])
@pytest.mark.parametrize("role", ROLES)
def test_a_manifest_with_the_keys_the_real_writer_puts_in_it_is_refused(tmp_path, role, verify):
    """`post_shard.py` writes `role` and `mask_sha256` into the manifest and no `mask_uri` (Team 2's read of this PR): the shape a real shard has."""
    Corpus(tmp_path)
    path = _edit(tmp_path, role=role, mask_sha256="0" * 64)
    with pytest.raises(ValueError, match=rf"post-training shard \(the manifest names role, mask_sha256\).*role '{role}'"):
        _read(path, verify)


@pytest.mark.parametrize("changes,named", [
    ({"role": "sft"}, "role"),
    ({"mask_uri": f"{SHARD}.mask"}, "mask_uri"),
    ({"mask_sha256": "0" * 64}, "mask_sha256"),
    ({"role": None}, "role"),                       # a key set to null is still the key: a pretraining manifest has none
    ({"mask_uri": ""}, "mask_uri"),
    ({"role": "an unknown role"}, "role"),          # any value, not only the four known ones
])
def test_any_one_of_the_three_keys_is_enough(tmp_path, changes, named):
    Corpus(tmp_path)
    with pytest.raises(ValueError, match=rf"post-training shard \(the manifest names {named}\)"):
        _read(_edit(tmp_path, **changes))


def test_the_refusal_does_not_depend_on_the_header_or_the_pins(tmp_path):
    """A manifest with another dictionary, another tokenizer and a bad eos still gets the post-training message: the check comes before the pins."""
    Corpus(tmp_path)
    path = _edit(tmp_path, role="sft", dictionary_sha256="1" * 64, tokenizer_sha256="2" * 64, eos_token_id=7, **MASK)
    with pytest.raises(ValueError, match="post-training shard"):
        _read(path)


def test_a_wrong_schema_is_still_reported_as_the_schema(tmp_path):
    Corpus(tmp_path)
    with pytest.raises(ValueError, match="schema_version 'shard-v0'"):
        _read(_edit(tmp_path, schema_version="shard-v0", role="sft"))


def test_one_post_training_shard_in_a_folder_stops_the_whole_read(tmp_path):
    c = Corpus(tmp_path)
    _edit(tmp_path, role="rl_prompt", **MASK)
    with pytest.raises(ValueError, match=rf"shard {SHARD} .*post-training shard"):
        read_shards(tmp_path, P1536_SHA256, EOS_ID, dictionary_sha256=DICT_SHA256)
    with pytest.raises(ValueError, match="post-training shard"):
        ml.MixtureLoader(c.config())


def test_a_post_training_shard_is_refused_also_when_it_is_in_the_validation_split(tmp_path):
    Corpus(tmp_path, extra_split="en-web")
    validation = sorted(tmp_path.glob("*-validation-*.json"))
    assert validation
    m = json.loads(validation[0].read_text())
    m.update(role="dpo_chosen", **MASK)
    validation[0].write_text(json.dumps(m))
    with pytest.raises(ValueError, match="post-training shard"):
        read_shards(tmp_path, P1536_SHA256, EOS_ID, dictionary_sha256=DICT_SHA256)
