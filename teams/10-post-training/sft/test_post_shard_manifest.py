"""The shard-v1 base fields of the post-training manifest (G10, docs/post_training_shard_spec_v1.md, "Manifest additions").

The manifest of `post_shard.write_shard` carries Team 1's fields (`shards/shard_format_v1.md`) next to its own, because TSAI's
`adapters/run_checks.py` (TOK-02, TOK-03, SHARD-01, SHARD-03, DATA-06) and Team 1's readers look for them. These tests pin:

- the values, each computed from the files (the whole `.bin` is the payload, 1,024 header bytes plus 4 per token);
- the descriptive fields: given by the caller, None when not given, refused when malformed, nothing written when refused;
- the reader: a manifest that disagrees with itself or its files is refused, field by field; a manifest from before the change opens as before;
- TSAI's own shard checks run on the output (PASS), and on tampered copies (FAIL), so the checks are shown to see what they are for.

    python -m pytest sft/test_post_shard_manifest.py -q

Needs pyarrow (the shard's docs.parquet). Not covered: Team 1's `audit/check_shard.py` on a post-training shard (it needs the cleaning and
decontamination fields of a pretraining shard, and the spec proposes it refuses a post-training role), and a real dictionary or encoder.
"""
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyarrow")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import post_shard as ps  # noqa: E402
import test_post_shard as base  # noqa: E402   (its documents and pins)

DESC = {"pack_id": "post-sft", "dataset_version": "post-v1", "language": "multi", "script": "multi", "domain": "chat",
        "capability_lane": "instruction", "split": "train", "programming_language": None, "translation_provenance": "native"}


def write(tmp_path, n=3, name="m-000000", **over):
    return base.write(tmp_path, [base.doc(i) for i in range(n)], name=name, **over)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clone(tmp_path, label, name="m-000000"):
    work = tmp_path / label
    work.mkdir()
    for f in tmp_path.glob(f"{name}.*"):
        shutil.copy(f, work / f.name)
    return work


def remanifest(work, name, **change):
    path = work / f"{name}.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for key, value in change.items():
        if value is KeyError:
            manifest.pop(key)
        else:
            manifest[key] = value
    path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")


# ---- the values

def test_every_base_field_is_written_with_the_value_the_files_give(tmp_path):
    m = write(tmp_path, 3)
    b, i = tmp_path / "m-000000.bin", tmp_path / "m-000000.idx.npy"
    assert m["schema_version"] == "shard-v1" and m["format"] == "brahmic_u32_v2+doc_index" and m["token_dtype"] == "uint32"
    assert m["payload_uri"] == "m-000000.bin" and m["index_uri"] == "m-000000.idx.npy"
    assert m["payload_sha256"] == sha(b) and m["index_sha256"] == sha(i)
    assert m["payload_bytes"] == b.stat().st_size == ps.HEADER_BYTES + 4 * m["token_count"]
    assert m["doc_count"] == m["documents"] == 3 and m["eos_token_id"] == m["eos_id"] == base.EOS


def test_the_manifest_on_disk_is_the_one_returned(tmp_path):
    m = write(tmp_path)
    assert json.loads((tmp_path / "m-000000.json").read_text(encoding="utf-8")) == m


def test_the_payload_hash_is_of_the_whole_file_not_only_the_tokens(tmp_path):
    # SHARD-01 hashes the whole .bin; the tokens alone are `bin_payload_sha256`, which the mask header binds to
    m = write(tmp_path)
    assert m["payload_sha256"] == m["bin_sha256"] != m["bin_payload_sha256"]


@pytest.mark.parametrize("role", ps.ROLES)
def test_every_role_gets_the_same_base_fields(tmp_path, role):
    docs = [base.doc(i, eos=False) for i in range(2)]
    if role == "rl_prompt":                                                    # a prompt trains nothing: every mask bit is 0
        docs = [dict(d, loss_mask=[0] * len(d["loss_mask"])) for d in docs]
    if role.startswith("dpo"):
        docs = [dict(d, pair_id=f"p{i}") for i, d in enumerate(docs)]
    m = base.write(tmp_path, docs, role=role, name="r-000000")
    assert m["role"] == role and m["schema_version"] == "shard-v1" and m["doc_count"] == 2


def test_documents_left_out_do_not_count_as_documents(tmp_path):
    docs = [base.doc(0), base.doc(1), dict(base.doc(1))]                       # the third repeats an id
    m = base.write(tmp_path, docs, name="l-000000")
    assert m["records_in"] == 3 and m["doc_count"] == m["documents"] == 2 and len(m["left_out"]) == 1
    assert m["payload_bytes"] == ps.HEADER_BYTES + 4 * m["token_count"]


def test_the_same_documents_give_a_byte_identical_manifest_twice(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    base.write(a, [base.doc(i) for i in range(3)], name="x-000000", description=DESC)
    base.write(b, [base.doc(i) for i in range(3)], name="x-000000", description=DESC)
    assert (a / "x-000000.json").read_bytes() == (b / "x-000000.json").read_bytes()


# ---- the descriptive fields

def test_without_a_description_every_descriptive_key_is_present_and_none(tmp_path):
    m = write(tmp_path)
    assert {k: m[k] for k in ps.DESCRIPTION_KEYS} == {k: None for k in ps.DESCRIPTION_KEYS}


def test_a_description_is_written_as_given(tmp_path):
    m = write(tmp_path, description=DESC)
    assert {k: m[k] for k in ps.DESCRIPTION_KEYS} == DESC


def test_a_partial_description_leaves_the_rest_none(tmp_path):
    m = write(tmp_path, description={"pack_id": "only-this", "split": "validation"})
    assert m["pack_id"] == "only-this" and m["split"] == "validation" and m["language"] is None and m["dataset_version"] is None


def test_the_nine_keys_are_the_nine_of_teams_one_manifest():
    assert ps.DESCRIPTION_KEYS == ("pack_id", "dataset_version", "language", "script", "domain", "capability_lane", "split",
                                   "programming_language", "translation_provenance")


@pytest.mark.parametrize("bad, why", [
    ({"colour": "red"}, "unknown description keys"),
    ({"language": 5}, "non-empty string"),
    ({"language": ""}, "non-empty string"),
    ({"domain": "   "}, "non-empty string"),
    ({"pack_id": ["a"]}, "non-empty string"),
    ({"split": "test"}, "split"),
    ({"split": "TRAIN"}, "split"),
    ({"translation_provenance": "machine"}, "translation_provenance"),
])
def test_a_malformed_description_is_refused_and_nothing_is_written(tmp_path, bad, why):
    with pytest.raises(ps.ShardError, match=why):
        write(tmp_path, description=bad)
    assert not list(tmp_path.glob("m-000000.*"))                              # refused before any file is made


@pytest.mark.parametrize("split", ps.SPLITS)
@pytest.mark.parametrize("provenance", ps.PROVENANCE)
def test_the_allowed_split_and_provenance_values_are_accepted(tmp_path, split, provenance):
    m = write(tmp_path, name=f"v-{split}-{provenance}", description={"split": split, "translation_provenance": provenance})
    assert m["split"] == split and m["translation_provenance"] == provenance


def test_the_description_argument_is_not_changed(tmp_path):
    given = dict(DESC)
    write(tmp_path, description=given)
    assert given == DESC


# ---- the reader

def test_a_shard_with_the_base_fields_opens_and_reads_back(tmp_path):
    write(tmp_path, 3, description=DESC)
    shard = ps.open_shard(tmp_path, "m-000000", expect_tokenizer_sha256=base.PINS["tokenizer_sha256"])
    assert len(shard) == 3 and shard.manifest["pack_id"] == "post-sft"
    assert ps.check_shard(tmp_path, "m-000000", [base.doc(i) for i in range(3)])["documents"] == 3


def test_a_manifest_written_before_the_base_fields_opens_as_before(tmp_path):
    write(tmp_path, 3)
    work = clone(tmp_path, "old")
    for key in ("schema_version", "format", "token_dtype", "payload_uri", "payload_sha256", "payload_bytes", "index_uri", "index_sha256",
                "doc_count", "eos_token_id", *ps.DESCRIPTION_KEYS):
        remanifest(work, "m-000000", **{key: KeyError})
    assert len(ps.open_shard(work, "m-000000")) == 3


@pytest.mark.parametrize("key, value", [
    ("payload_sha256", "0" * 64), ("index_sha256", "1" * 64), ("payload_bytes", 4096), ("doc_count", 99), ("eos_token_id", 1),
    ("format", "other"), ("token_dtype", "uint16"), ("payload_uri", "elsewhere.bin"), ("index_uri", "elsewhere.idx.npy"),
    ("schema_version", "shard-v2"),
])
def test_a_base_field_that_disagrees_with_the_shard_is_refused(tmp_path, key, value):
    write(tmp_path)
    work = clone(tmp_path, "edit")
    remanifest(work, "m-000000", **{key: value})
    with pytest.raises(ps.ShardError, match=key if key != "schema_version" else "schema_version"):
        ps.open_shard(work, "m-000000")


@pytest.mark.parametrize("key, value", [
    ("split", "test"), ("split", "Train"), ("translation_provenance", "machine"), ("language", 7), ("language", ""), ("dataset_version", "   "),
    ("domain", ["math"]), ("pack_id", 0),
])
def test_a_stored_descriptive_value_that_the_writer_would_refuse_is_refused_on_read(tmp_path, key, value):
    write(tmp_path, 3, description=DESC)
    work = clone(tmp_path, "edit")
    remanifest(work, "m-000000", **{key: value})
    with pytest.raises(ps.ShardError, match=f"descriptive fields are not valid.*{key}"):
        ps.open_shard(work, "m-000000")
    with pytest.raises(ps.ShardError, match="descriptive fields are not valid"):
        ps.check_shard(work, "m-000000", [base.doc(i) for i in range(3)])


def test_stored_descriptive_values_that_are_valid_or_none_still_open(tmp_path):
    write(tmp_path, 3, description=DESC)
    work = clone(tmp_path, "edit")
    remanifest(work, "m-000000", split="validation", translation_provenance="translated", language=None)
    assert len(ps.open_shard(work, "m-000000")) == 3


@pytest.mark.parametrize("key", ps.DESCRIPTION_KEYS)
def test_a_manifest_with_the_base_fields_but_without_a_descriptive_key_is_refused(tmp_path, key):
    write(tmp_path)
    work = clone(tmp_path, "edit")
    remanifest(work, "m-000000", **{key: KeyError})
    with pytest.raises(ps.ShardError, match=f"descriptive fields.*{key}"):
        ps.open_shard(work, "m-000000")


def test_a_payload_that_changed_in_size_is_refused_by_name(tmp_path):
    write(tmp_path)
    work = clone(tmp_path, "edit")
    with open(work / "m-000000.bin", "ab") as f:
        f.write(b"\0\0\0\0")
    digest = sha(work / "m-000000.bin")
    remanifest(work, "m-000000", bin_sha256=digest, payload_sha256=digest)     # the hashes agree; the size does not
    with pytest.raises(ps.ShardError, match="payload_bytes"):
        ps.open_shard(work, "m-000000")


# ---- TSAI's shard checks, on the output and on tampered copies

@pytest.fixture(scope="module")
def run_checks():
    spec = importlib.util.spec_from_file_location("run_checks_for_manifest", HERE.parent / "adapters" / "run_checks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SHARD_CHECKS = ("TOK-02", "TOK-03", "SHARD-01", "SHARD-03", "DATA-06")


def run(run_checks, monkeypatch, folder, *ids):
    monkeypatch.setattr(run_checks.ARGS, "shards", str(folder))
    return {c: run_checks.CHECKS[c]() for c in (ids or SHARD_CHECKS)}


def test_tsais_five_shard_checks_pass_on_two_shards_of_this_writer(tmp_path, run_checks, monkeypatch):
    write(tmp_path, 3, name="p-000000", description=DESC)
    write(tmp_path, 4, name="p-000001", description=DESC)
    got = run(run_checks, monkeypatch, tmp_path)
    assert {c: r[0] for c, r in got.items()} == {c: "PASS" for c in SHARD_CHECKS}, got
    assert "2 shard manifests" in got["SHARD-01"][1] and "all 2 shard-v1 manifests" in got["DATA-06"][1]


def test_the_checks_pass_with_an_empty_description_too_because_they_ask_for_the_keys(tmp_path, run_checks, monkeypatch):
    # DATA-06 and SHARD-03 test that the keys are there; None says "not stated" and is honest. What the values must be is the open question on #2101.
    write(tmp_path, 2, name="p-000000")
    assert {c: r[0] for c, r in run(run_checks, monkeypatch, tmp_path).items()} == {c: "PASS" for c in SHARD_CHECKS}


def test_shard_01_fails_when_a_payload_byte_changes(tmp_path, run_checks, monkeypatch):
    write(tmp_path, name="p-000000", description=DESC)
    raw = bytearray((tmp_path / "p-000000.bin").read_bytes())
    raw[ps.HEADER_BYTES + 2] ^= 1
    (tmp_path / "p-000000.bin").write_bytes(bytes(raw))
    assert run(run_checks, monkeypatch, tmp_path, "SHARD-01")["SHARD-01"][0] == "FAIL"


def test_shard_01_fails_when_the_index_changes(tmp_path, run_checks, monkeypatch):
    write(tmp_path, name="p-000000", description=DESC)
    np.save(tmp_path / "p-000000.idx.npy", np.array([0, 1], dtype=np.int64))
    assert run(run_checks, monkeypatch, tmp_path, "SHARD-01")["SHARD-01"][0] == "FAIL"


@pytest.mark.parametrize("key", ["shard_id", "pack_id", "dataset_version", "tokenizer_sha256", "dictionary_sha256", "encoder_sha256", "schema_version"])
def test_shard_03_fails_when_a_required_manifest_key_is_missing(tmp_path, run_checks, monkeypatch, key):
    write(tmp_path, name="p-000000", description=DESC)
    if key == "schema_version":                                              # then the manifest is not a shard-v1 manifest at all: zero manifests, FAIL
        remanifest(tmp_path, "p-000000", schema_version="other")
    else:
        remanifest(tmp_path, "p-000000", **{key: KeyError})
    assert run(run_checks, monkeypatch, tmp_path, "SHARD-03")["SHARD-03"][0] == "FAIL"


@pytest.mark.parametrize("key", ["language", "script", "domain", "translation_provenance", "programming_language"])
def test_data_06_fails_when_a_descriptive_key_is_missing(tmp_path, run_checks, monkeypatch, key):
    write(tmp_path, name="p-000000", description=DESC)
    remanifest(tmp_path, "p-000000", **{key: KeyError})
    got = run(run_checks, monkeypatch, tmp_path, "DATA-06")["DATA-06"]
    assert got[0] == "FAIL" and key in got[1]


def test_tok_02_fails_when_the_header_magic_is_wrong(tmp_path, run_checks, monkeypatch):
    write(tmp_path, name="p-000000")
    raw = bytearray((tmp_path / "p-000000.bin").read_bytes())
    raw[0] ^= 1
    (tmp_path / "p-000000.bin").write_bytes(bytes(raw))
    assert run(run_checks, monkeypatch, tmp_path, "TOK-02")["TOK-02"][0] == "FAIL"


def test_the_checks_find_nothing_to_check_in_an_empty_folder_and_say_so(tmp_path, run_checks, monkeypatch):
    got = run(run_checks, monkeypatch, tmp_path, "SHARD-01", "SHARD-03")
    assert got["SHARD-01"][0] == got["SHARD-03"][0] == "FAIL"                   # zero manifests is not a pass


def test_a_shard_that_lost_its_manifest_key_is_refused_by_the_reader_before_the_checks_run(tmp_path):
    # the reader and TSAI's checks agree on what a shard-v1 manifest is: the reader refuses what SHARD-03 would
    write(tmp_path, name="p-000000", description=DESC)
    work = clone(tmp_path, "edit", "p-000000")
    remanifest(work, "p-000000", pack_id=KeyError)
    with pytest.raises(ps.ShardError, match="descriptive fields"):
        ps.open_shard(work, "p-000000")
