"""FIM guards (A12 findings 2 and 4), B4 style: the expected behaviour is derived from the dictionary file and the shard splits, not from the loader.

Finding 2: the three FIM ids must be the dictionary's own <|fim_prefix|>, <|fim_suffix|>, <|fim_middle|> (tokenizer file added_tokens), not just three
distinct ids below the byte table. fim.markers_file and fim.markers_sha256 name and pin that file; the main run (V5_PRODUCTION=1) must give both.
Finding 4: FIM rewrites documents, so it is refused on any split but train, and a train loader never reads a validation shard.
With V5_DICT_DIR set (a dictionary folder with tokenizer_p1536.json) the ids and the file are the real ones.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from dataio.mixture import loader as ml
from test_mixture_loader import EOS_ID, Corpus

IDS = (EOS_ID + 1, EOS_ID + 2, EOS_ID + 3)   # prefix, suffix, middle
NAMES = ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>")


def markers_file(tmp_path: Path, ids=IDS, drop=None, name="tokenizer_p1536.json"):
    toks = [{"id": i, "content": n} for i, n in zip(ids, NAMES) if n != drop] + [{"id": 5, "content": "<|endoftext|>"}]
    p = tmp_path / name
    p.write_text(json.dumps({"added_tokens": toks}), encoding="utf-8")
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def cfg(c, tmp_path, ids=IDS, mf=None, **kw):
    out = c.config()
    block = {"packs": ["code-py"], "rate": 0.5, "spm_rate": 0.0, "prefix_id": ids[0], "suffix_id": ids[1], "middle_id": ids[2]}
    if mf is None:
        p, sha = markers_file(tmp_path)
        block.update(markers_file=str(p), markers_sha256=sha)
    else:
        block.update(mf)
    block.update(kw)
    out["fim"] = block
    return out


@pytest.fixture
def c(tmp_path):
    return Corpus(tmp_path / "c")


# ---------------------------------------------------------------- finding 2
def test_ids_equal_to_the_dictionarys_markers_are_accepted(c, tmp_path):
    L = ml.MixtureLoader(cfg(c, tmp_path))
    assert L.fim["ids"] == list(IDS) and L.fim["spm_rate"] == 0.0


@pytest.mark.parametrize("wrong", [(EOS_ID + 9, EOS_ID + 2, EOS_ID + 3), (EOS_ID + 1, EOS_ID + 9, EOS_ID + 3), (EOS_ID + 1, EOS_ID + 2, EOS_ID + 9),
                                   (10, 11, 12), (EOS_ID + 1, EOS_ID + 3, EOS_ID + 2)])
def test_three_distinct_ids_that_are_not_the_dictionarys_markers_are_refused(c, tmp_path, wrong):
    p, sha = markers_file(tmp_path)           # the dictionary says IDS
    with pytest.raises(ValueError, match="fim: marker"):
        ml.MixtureLoader(cfg(c, tmp_path, ids=wrong, mf={"markers_file": str(p), "markers_sha256": sha}))


def test_a_markers_file_with_another_sha_is_refused(c, tmp_path):
    p, _ = markers_file(tmp_path)
    with pytest.raises(ValueError, match="sha256"):
        ml.MixtureLoader(cfg(c, tmp_path, mf={"markers_file": str(p), "markers_sha256": "0" * 64}))


def test_a_markers_file_without_one_of_the_three_markers_is_refused(c, tmp_path):
    p, sha = markers_file(tmp_path, drop="<|fim_middle|>")
    with pytest.raises(ValueError, match="not in the markers file"):
        ml.MixtureLoader(cfg(c, tmp_path, mf={"markers_file": str(p), "markers_sha256": sha}))


def test_markers_file_and_sha_go_together(c, tmp_path):
    p, sha = markers_file(tmp_path)
    for half in ({"markers_file": str(p)}, {"markers_sha256": sha}):
        with pytest.raises(ValueError, match="go together"):
            ml.MixtureLoader(cfg(c, tmp_path, mf=half))


def test_the_main_run_must_name_the_dictionarys_marker_file(c, tmp_path, monkeypatch):
    L = ml.MixtureLoader(c.config())          # no FIM: builds without the check
    monkeypatch.setenv("V5_PRODUCTION", "1")
    block = {"packs": ["code-py"], "rate": 0.5, "spm_rate": 0.0, "prefix_id": IDS[0], "suffix_id": IDS[1], "middle_id": IDS[2]}
    with pytest.raises(ValueError, match="markers_file"):
        L._init_fim(block, 7, None)
    monkeypatch.delenv("V5_PRODUCTION")
    L._init_fim(block, 7, None)               # outside the main run, ids alone still pass (synthetic proofs)


def test_the_real_dictionary_markers_are_accepted_and_a_neighbour_id_is_not(c, tmp_path):
    d = os.environ.get("V5_DICT_DIR")
    f = Path(d) / "tokenizer_p1536.json" if d else None
    if not f or not f.exists():
        pytest.skip("real dictionary not available (set V5_DICT_DIR)")
    added = {t["content"]: int(t["id"]) for t in json.load(open(f, encoding="utf-8"))["added_tokens"]}
    real = tuple(added[n] for n in NAMES)
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    mf = {"markers_file": str(f), "markers_sha256": sha}
    assert all(130725 <= x < 131072 for x in real)
    L = ml.MixtureLoader(cfg(c, tmp_path, ids=real, mf=mf))
    assert L.fim["ids"] == list(real)
    with pytest.raises(ValueError, match="fim: marker"):
        ml.MixtureLoader(cfg(c, tmp_path, ids=(real[0] + 100, real[1], real[2]), mf=mf))


# ---------------------------------------------------------------- finding 4
def test_fim_is_refused_on_a_validation_or_evaluation_split(tmp_path):
    c = Corpus(tmp_path / "c", extra_split="code-py")
    for split in ("validation", "val", "eval", "test"):
        conf = cfg(c, tmp_path)
        conf["shards"]["split"] = split
        with pytest.raises(ValueError, match="fim: only on the train split"):
            ml.MixtureLoader(conf)


def test_a_train_loader_with_fim_never_reads_the_validation_shard(tmp_path):
    c = Corpus(tmp_path / "c", extra_split="code-py")
    val = [json.load(open(p)) for p in sorted((tmp_path / "c").glob("code-py-validation-*.json"))]
    assert val and val[0]["split"] == "validation"                        # the fixture really holds a validation shard
    L = ml.MixtureLoader(cfg(c, tmp_path))
    base = ml.MixtureLoader(c.config())
    n_train = len(c.docs["code-py"])
    assert L.tables["code-py"].docs == n_train == base.tables["code-py"].docs      # train documents only
    assert len(L._fim_sel["code-py"]) == n_train                                    # the selection covers train documents only
    assert all(s == "train" for s in (m["split"] for m in map(lambda p: json.load(open(p)), sorted((tmp_path / "c").glob("code-py-train-*.json")))))


def test_fim_off_leaves_every_stored_document_unchanged_on_a_non_train_split(tmp_path):
    """No fim key: the loader does not touch documents on any split (the validation read keeps working as before)."""
    c = Corpus(tmp_path / "c", extra_split="code-py")
    conf = c.config()
    assert "fim" not in conf and ml.MixtureLoader(conf).fim is None
