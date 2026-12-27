"""Tests for verify_shards.py --role: a folder of post-training shards (SFT, RL prompt pools, DPO) is verified with the checks the
three Team 1 checkers share (audit/post_training_role.py, #2088), and without the flag a post-training manifest is named as one.

The shards are made by the helper of audit's tests (the layout of the spec, not Team 10's writer), so these tests run on a checkout
that has no writer. G3's frozen p1536 tokenizer is the tokenizer (skipped if it is not in the checkout).

  python -m pytest teams/01-data-a/shards/tests/test_verify_shards_role.py
"""
import importlib.util
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
TEAM = HERE.parents[1]
sys.path.insert(0, str(HERE))
from synthetic_run import sha  # noqa: E402  (also puts shards/ and pipeline/ on the path)
import verify_shards as vs  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


audit = _load("_post_role_audit_tests", TEAM / "tests" / "audit" / "test_post_training_role.py")  # write_post_shard and its constants
P1536, SID, EOS, VOCAB = audit.P1536, audit.SID, audit.EOS, audit.VOCAB
pytestmark = pytest.mark.skipif(not P1536.is_file() or sha(P1536) != audit.cs.P1536_SHA256,
                                reason="G3's frozen p1536 tokenizer.json is not in this checkout")
SPEC = vs.make_spec(VOCAB, EOS, audit.cs.P1536_SHA256)


def verify(folder):
    return vs.verify_role(folder, P1536, spec=SPEC)


def test_a_folder_of_good_shards_has_no_problems(tmp_path):
    audit.write_post_shard(tmp_path, audit.SFT, "sft", "sft-train-000000")
    audit.write_post_shard(tmp_path, audit.PROMPTS, "rl_prompt", "rlp-train-000000")
    audit.write_post_shard(tmp_path, audit.DPO, "dpo_chosen", "dpo-train-000000")
    assert verify(tmp_path) == []


def test_a_bad_shard_is_named_by_its_id_and_the_good_one_is_not(tmp_path):
    audit.write_post_shard(tmp_path, audit.SFT, "sft", "sft-train-000000")
    audit.write_post_shard(tmp_path, audit.SFT, "sft", "sft-train-000001", allowed=audit.ALLOWED[1:])
    got = verify(tmp_path)
    assert len(got) == 1 and got[0].startswith("sft-train-000001: allowed_special_ids")


@pytest.mark.parametrize("knob,text", [({"mask_bound": "ab" * 32}, "mask is bound to this .bin"),
                                       ({"pin": "0" * 64}, ".bin header slots 3-10"),
                                       ({"split": "test"}, "split is train or validation"),
                                       ({"n_trained": [1, 1]}, "n_trained")])
def test_each_kind_of_fault_is_a_named_problem(tmp_path, knob, text):
    audit.write_post_shard(tmp_path, **knob)
    got = verify(tmp_path)
    assert got and all(p.startswith(f"{SID}: ") for p in got) and any(text in p for p in got)


def test_a_pretraining_manifest_is_named_when_the_flag_is_on(tmp_path):
    audit.fx.write_shard(tmp_path)
    assert verify(tmp_path) == [f"{audit.fx.SID}: a pretraining manifest (it has no role): verify it without --role"]


def test_flag_off_a_post_training_manifest_is_named_as_one(tmp_path):
    audit.write_post_shard(tmp_path)
    problems = []
    vs.check_shard(tmp_path, SID, vs.json.loads((tmp_path / f"{SID}.json").read_text()), {}, lambda sid, msg: problems.append((sid, msg)), {})
    assert len(problems) == 1 and problems[0][0] == SID and "post-training shard: verify it with --role" in problems[0][1]


@pytest.mark.parametrize("suffix", [".mask", ".bin", ".idx.npy", ".docs.parquet"])
def test_a_shard_file_with_no_manifest_is_named(tmp_path, suffix):
    audit.write_post_shard(tmp_path, sid="sft-train-000000")
    (tmp_path / f"sft-train-000001{suffix}").write_bytes(b"x")
    assert verify(tmp_path) == [f"sft-train-000001{suffix}: no shard manifest sft-train-000001.json for it"]


def test_an_empty_folder_and_a_wrong_tokenizer_sha_are_named(tmp_path):
    assert verify(tmp_path) == [f"no shard manifest in {tmp_path}"]
    audit.write_post_shard(tmp_path / "s")
    got = vs.verify_role(tmp_path / "s", P1536, spec=vs.make_spec(VOCAB, EOS, "0" * 64))
    assert got[0].startswith("the tokenizer given has sha256") and any(".bin header slots 3-10" in p for p in got)


def test_a_manifest_that_is_not_json_or_not_a_shard_manifest_is_named(tmp_path):
    audit.write_post_shard(tmp_path)
    (tmp_path / "broken.json").write_text("{")
    (tmp_path / "other.json").write_text('{"a": 1}')
    assert verify(tmp_path) == ["broken.json is not valid JSON", "other.json is not a shard manifest"]


def command_line(folder, *extra):
    return ["--out", str(folder), "--tokenizer", str(P1536), "--vocab-size", str(VOCAB), "--eos-id", str(EOS),
            "--tokenizer-sha256", audit.cs.P1536_SHA256, "--role", *extra]


def test_the_command_line(tmp_path, capsys):
    audit.write_post_shard(tmp_path / "ok")
    assert vs.main(command_line(tmp_path / "ok")) == 0
    assert "0 problem(s)" in capsys.readouterr().out
    audit.write_post_shard(tmp_path / "bad", allowed=audit.ALLOWED[1:])
    assert vs.main(command_line(tmp_path / "bad")) == 1
    captured = capsys.readouterr()
    assert "1 problem(s)" in captured.out and "allowed_special_ids" in captured.err
    with pytest.raises(SystemExit) as stop:
        vs.main(command_line(tmp_path / "ok", "--dictionary", str(tmp_path)))
    assert "give exactly one of --tokenizer and --dictionary" in str(stop.value)


def test_role_with_require_lineage_is_refused_not_skipped(tmp_path):
    """Data A's re-review of #2359 at 05906536: the lineage profile was silently bypassed by `--role`."""
    audit.write_post_shard(tmp_path / "ok")
    with pytest.raises(SystemExit) as stop:
        vs.main(command_line(tmp_path / "ok", "--require-lineage"))
    assert "--role cannot be combined with --require-lineage" in str(stop.value)
    assert vs.main(command_line(tmp_path / "ok")) == 0                                              # control: --role alone


def test_a_dictionary_shard_is_sent_to_the_dictionary_checker(tmp_path):
    args = ["--out", str(tmp_path), "--dictionary", str(tmp_path), "--vocab-size", str(VOCAB), "--eos-id", str(EOS),
            "--tokenizer-sha256", audit.cs.P1536_SHA256, "--role"]
    with pytest.raises(SystemExit) as stop:
        vs.main(args)
    assert "check_dictionary_shard.py --role" in str(stop.value)


# ---- the reserved keys decide, as the mixture loader decides (Team 1's note and Data A's review on #2359) ----

import json  # noqa: E402

COMBOS = audit.COMBOS


def _problems_flag_off(folder, sid):
    problems = []
    m = json.loads((folder / f"{sid}.json").read_text())
    vs.check_shard(folder, sid, m, {}, lambda s_, msg: problems.append((s_, msg)), {})
    return problems


@pytest.mark.parametrize("combo", [c for c in COMBOS if c], ids=lambda c: "+".join(c))
def test_flag_off_a_manifest_naming_any_reserved_key_is_named_as_post_training_with_its_keys(tmp_path, combo):
    """`m['role']` raised a KeyError on a manifest that names only a mask key; it must be one named problem that lists the keys found."""
    audit.pretraining_shard_naming(tmp_path, combo)
    problems = _problems_flag_off(tmp_path, audit.fx.SID)
    assert len(problems) == 1 and problems[0][0] == audit.fx.SID and "post-training shard: verify it with --role" in problems[0][1]
    named = problems[0][1].split("named: ")[1].split(")")[0].split(", ")
    assert named == list(combo)


def test_flag_off_a_manifest_naming_none_of_them_is_not_taken_for_a_post_training_one(tmp_path):
    audit.pretraining_shard_naming(tmp_path, ())
    m = json.loads((tmp_path / f"{audit.fx.SID}.json").read_text())
    assert vs.post_role.is_post_training(m) is False and vs.post_role.reserved_keys(m) == []


@pytest.mark.parametrize("combo", [c for c in COMBOS if c], ids=lambda c: "+".join(c))
def test_flag_on_a_manifest_naming_any_reserved_key_is_verified_as_post_training_and_needs_a_valid_role(tmp_path, combo):
    audit.pretraining_shard_naming(tmp_path, combo)
    got = verify(tmp_path)
    assert got and not any("a pretraining manifest" in p for p in got)                  # it is not named as a pretraining manifest
    if "role" not in combo:
        role_problem = [p for p in got if "role is sft, rl_prompt, dpo_chosen or dpo_rejected" in p]
        assert len(role_problem) == 1 and "no role" in role_problem[0] and all(k in role_problem[0] for k in combo)


def test_flag_on_a_manifest_naming_none_of_them_is_still_named_a_pretraining_manifest(tmp_path):
    audit.pretraining_shard_naming(tmp_path, ())
    assert verify(tmp_path) == [f"{audit.fx.SID}: a pretraining manifest (it has no role): verify it without --role"]

