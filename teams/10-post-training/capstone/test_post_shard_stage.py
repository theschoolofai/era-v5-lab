"""The `shard` stage of the frozen post-training plan (G10; sft/post_plan.py `check` and `reconcile`, sft/post_validate.py `shard_release`).

A cut of trainer shards is part of the plan like any other set: `{"id": ..., "stage": "shard", "output": "<cut>/release.manifest", "expected": N, "dictionary_sha256": H}`.
It is COMPLETE only when the cutter's release and every shard it lists verify: the release's pins are the plan's, each shard's manifest has the sha256 the release records,
each shard opens under post_shard's own checks (file hashes, headers, mask binding, id range) with the release's tokenizer and vocabulary, the shard-v1 base fields
are there, the counts reconcile, and the cut holds at least `expected` documents. These tests build real cuts (as test_post_shard_cut.py does) and damage them one way at a time.

    python -m pytest capstone/test_post_shard_stage.py -q

Needs Team 5's stand-in harness and pyarrow. Not covered: a real dictionary or data, and the receipt of a whole run (test_post_plan.py covers the receipt).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("pyarrow")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "sft"))
try:
    import test_post_shard_cut as base
    from test_post_shard_cut import native_standin, recs  # noqa: F401  (fixtures)
    from test_sft_g5_resume import deterministic, standin  # noqa: F401  (fixtures)
except ImportError as exc:
    pytest.skip(f"Team 5 harness not available: {exc}", allow_module_level=True)
import post_plan as pp  # noqa: E402
import post_shard as ps  # noqa: E402
import post_validate as pv  # noqa: E402
import test_post_plan as tp  # noqa: E402  (its plan writer)

SID = "shards-sft-v1"


def cutdir(tmp_path, recs, name="cut", **over):
    d, rows = recs
    over.setdefault("max_tokens", 300)
    rel = base._cut([base._write(tmp_path / f"{name}.jsonl", rows)], tmp_path / name, **over)
    return rel, tmp_path / name


def entry(**over):
    return {"id": SID, "stage": "shard", "output": "cut/release.manifest", "expected": 8, "dictionary_sha256": base.D,
            "tokenizer_sha256": base.TOK, "vocab_size": base.nat.VALID, **over}


def plan_of(tmp_path, s):
    path, rev = tp.write(tmp_path, [s])
    return pp.load(path), path, rev


def verdict(tmp_path, s):
    plan, _, _ = plan_of(tmp_path, s)
    ev = {}
    return pp.reconcile(plan, tmp_path, evidence=ev)[SID], ev.get(SID)


def clone(tmp_path, label):
    out = tmp_path / label
    shutil.copytree(tmp_path / "cut", out / "cut")
    return out


def edit_release(root, **change):
    path = root / "cut" / "release.manifest"
    rel = json.loads(path.read_text(encoding="utf-8"))
    for key, value in change.items():
        rel[key] = value(rel[key]) if callable(value) else value
    path.write_text(json.dumps(rel, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return rel


# ---- the plan check

def test_a_shard_set_that_names_its_output_expected_and_dictionary_is_runnable(tmp_path, capsys):
    plan, path, rev = plan_of(tmp_path, entry())
    assert pp.check(plan, rev) == [SID]
    assert pp.main(["check", "--plan", str(path), "--revisions", str(rev)]) == 0 and capsys.readouterr().out == SID + "\n"


@pytest.mark.parametrize("change, why", [
    ({"output": None}, "must name its final output file"),
    ({"expected": None}, "must say how many items it expects"),
    ({"expected": 0}, "must say how many items it expects"),
    ({"dictionary_sha256": None}, "64-hex dictionary_sha256"),
    ({"dictionary_sha256": "abc"}, "64-hex dictionary_sha256"),
    ({"encoder_sha256": "zz"}, "encoder_sha256 of a shard set must be 64 hex"),
])
def test_a_shard_set_with_a_missing_or_malformed_field_stops_the_plan(tmp_path, change, why):
    s = {**entry(), **change}
    s = {k: v for k, v in s.items() if v is not None}
    plan, _, rev = plan_of(tmp_path, s)
    with pytest.raises(pp.PlanRefused, match=why):
        pp.check(plan, rev)


def test_the_stage_is_listed_among_the_plans_stages():
    assert "shard" in pp.STAGES and set(pp.STAGES) >= {"sft", "preference", "rl", "swe", "d3"}


def test_two_shard_sets_may_not_share_an_output(tmp_path):
    path, rev = tp.write(tmp_path, [entry(), entry(id="shards-2")])
    with pytest.raises(pp.PlanRefused, match="more than one set"):
        pp.check(pp.load(path), rev)


# ---- complete

def test_a_whole_cut_is_complete_and_its_evidence_binds_the_release(tmp_path, recs):
    rel, out = cutdir(tmp_path, recs)
    assert len(rel["shards"]) > 1
    (status, why), ev = verdict(tmp_path, entry())
    assert status == "COMPLETE", why
    assert ev["documents"] == 8 and ev["tokens"] == rel["tokens"] and ev["shards"] == len(rel["shards"])
    assert ev["release_sha256"] == ps.sha256_file(out / "release.manifest") and len(ev["shard_manifests_sha256"]) == 64


def test_a_cut_with_a_description_and_one_with_none_are_both_complete(tmp_path, recs):
    cutdir(tmp_path, recs, description={"pack_id": "post-sft", "split": "train"})
    assert verdict(tmp_path, entry())[0][0] == "COMPLETE"


def test_the_encoder_pin_is_checked_when_the_plan_gives_it(tmp_path, recs):
    cutdir(tmp_path, recs)
    assert verdict(tmp_path, entry(encoder_sha256=base.E))[0][0] == "COMPLETE"
    assert verdict(tmp_path, entry(encoder_sha256="0" * 64))[0][0] == "INVALID"


def test_the_same_cut_gives_the_same_evidence_twice(tmp_path, recs):
    cutdir(tmp_path, recs)
    assert verdict(tmp_path, entry())[1] == verdict(tmp_path, entry())[1]


def test_the_stage_runs_through_the_command_line_and_the_receipt(tmp_path, recs, capsys):
    cutdir(tmp_path, recs)
    plan, path, _ = plan_of(tmp_path, entry())
    receipt = tmp_path / "RECEIPT.json"
    assert pp.main(["reconcile", "--plan", str(path), "--out-dir", str(tmp_path), "--receipt", str(receipt)]) == 0
    assert "POST_RECONCILE COMPLETE 1 of 1" in capsys.readouterr().out
    body = json.loads(receipt.read_text(encoding="utf-8"))
    assert body["sets"][SID]["status"] == "COMPLETE" and body["sets"][SID]["evidence"]["documents"] == 8 and body["complete"] is True


# ---- not complete, one cause at a time

def test_a_missing_release_is_missing(tmp_path):
    assert verdict(tmp_path, entry())[0][0] == "MISSING"


def test_a_release_older_than_the_plan_is_stale(tmp_path, recs):
    cutdir(tmp_path, recs)
    plan, _, _ = plan_of(tmp_path, entry())
    plan["frozen_at"] = (tmp_path / "cut" / "release.manifest").stat().st_mtime + 100
    assert pp.reconcile(plan, tmp_path, evidence={})[SID][0] == "STALE"


def test_a_release_that_is_not_json_is_invalid(tmp_path, recs):
    cutdir(tmp_path, recs)
    (tmp_path / "cut" / "release.manifest").write_text("not json")
    assert verdict(tmp_path, entry())[0][0] == "INVALID"


def test_another_dictionary_than_the_plans_is_invalid(tmp_path, recs):
    cutdir(tmp_path, recs)
    assert verdict(tmp_path, entry(dictionary_sha256="1" * 64))[0][0] == "INVALID"


def test_fewer_documents_than_the_plan_expects_is_incomplete(tmp_path, recs):
    cutdir(tmp_path, recs)
    (status, why), _ = verdict(tmp_path, entry(expected=9))
    assert status == "INCOMPLETE" and "at least 9" in why


@pytest.mark.parametrize("change, status", [
    ({"release_version": 2}, "INVALID"),
    ({"shards": []}, "INVALID"),
    ({"documents": 9}, "INVALID"),
    ({"tokens": 1}, "INVALID"),
    ({"records_in": 99}, "INVALID"),
])
def test_a_release_that_disagrees_with_its_shards_or_itself_is_refused(tmp_path, recs, change, status):
    cutdir(tmp_path, recs)
    root = clone(tmp_path, "edit")
    edit_release(root, **change)
    plan, _, _ = plan_of(root, entry())
    assert pp.reconcile(plan, root, evidence={})[SID][0] == status


def test_a_shard_file_that_changed_is_corrupt(tmp_path, recs):
    rel, _ = cutdir(tmp_path, recs)
    root = clone(tmp_path, "edit")
    sid = rel["shards"][0]["shard_id"]
    raw = bytearray((root / "cut" / f"{sid}.bin").read_bytes())
    raw[ps.HEADER_BYTES + 1] ^= 1
    (root / "cut" / f"{sid}.bin").write_bytes(bytes(raw))
    plan, _, _ = plan_of(root, entry())
    status, why = pp.reconcile(plan, root, evidence={})[SID]
    assert status == "CORRUPT" and sid in why


def test_a_shard_manifest_that_changed_does_not_match_the_release(tmp_path, recs):
    rel, _ = cutdir(tmp_path, recs)
    root = clone(tmp_path, "edit")
    sid = rel["shards"][0]["shard_id"]
    path = root / "cut" / f"{sid}.json"
    path.write_text(path.read_text(encoding="utf-8") + " ")
    plan, _, _ = plan_of(root, entry())
    status, why = pp.reconcile(plan, root, evidence={})[SID]
    assert status == "CORRUPT" and "manifest_sha256" in why


def test_a_shard_that_is_gone_is_corrupt(tmp_path, recs):
    rel, _ = cutdir(tmp_path, recs)
    root = clone(tmp_path, "edit")
    sid = rel["shards"][-1]["shard_id"]
    (root / "cut" / f"{sid}.mask").unlink()
    plan, _, _ = plan_of(root, entry())
    assert pp.reconcile(plan, root, evidence={})[SID][0] == "CORRUPT"


def test_a_shard_of_another_role_than_the_release_is_invalid(tmp_path, recs):
    rel, _ = cutdir(tmp_path, recs)
    root = clone(tmp_path, "edit")
    edit_release(root, role="rl_prompt")
    plan, _, _ = plan_of(root, entry())
    status, why = pp.reconcile(plan, root, evidence={})[SID]
    assert status == "INVALID" and "role" in why


def test_a_shard_without_the_shard_v1_base_fields_is_invalid(tmp_path, recs):
    # a shard written before #2328: it opens, but TSAI's SHARD-01 and SHARD-03 would fail on it, so the stage does not call it complete
    rel, _ = cutdir(tmp_path, recs)
    root = clone(tmp_path, "edit")
    release = json.loads((root / "cut" / "release.manifest").read_text(encoding="utf-8"))
    for entry_ in release["shards"]:
        path = root / "cut" / f"{entry_['shard_id']}.json"
        m = json.loads(path.read_text(encoding="utf-8"))
        m.pop("schema_version")
        path.write_text(json.dumps(m, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        entry_["manifest_sha256"] = ps.sha256_file(path)
    (root / "cut" / "release.manifest").write_text(json.dumps(release, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    plan, _, _ = plan_of(root, entry())
    status, why = pp.reconcile(plan, root, evidence={})[SID]
    assert status == "INVALID" and "shard-v1" in why


def test_a_shard_listed_twice_is_invalid(tmp_path, recs):
    cutdir(tmp_path, recs)
    root = clone(tmp_path, "edit")
    edit_release(root, shards=lambda shards: shards + [shards[0]])
    plan, _, _ = plan_of(root, entry())
    status, why = pp.reconcile(plan, root, evidence={})[SID]
    assert status == "INVALID" and "unique" in why


def test_the_validator_alone_gives_the_same_verdict_as_reconcile(tmp_path, recs):
    cutdir(tmp_path, recs)
    plan, _, _ = plan_of(tmp_path, entry())
    status, why, ev = pv.validate(plan["sets"][0], tmp_path / "cut" / "release.manifest", plan)
    assert status == "COMPLETE" and ev["documents"] == 8


def test_other_stages_do_not_need_numpy_or_pyarrow_to_validate(tmp_path):
    # post_shard is imported only inside the shard validator, so a plan without a shard set validates as before
    src = (HERE.parent / "sft" / "post_validate.py").read_text(encoding="utf-8")
    assert src.count("import post_shard") == 1 and src.index("import post_shard") > src.index("def shard_release")


# ---- the folder holds exactly the listed shards (the trainer reads every manifest of the folder, not the release's list)

def _second_cut_into(tmp_path, recs, name="extra"):
    """A second cut, made apart and copied into the first cut's folder: the case of shards left over from an earlier cut or synced into the same prefix."""
    cutdir(tmp_path, recs)
    other = tmp_path / "second"
    other.mkdir()
    d, rows = recs
    out2 = other / "cut2"
    rel2 = base._cut([base._write(other / "cut2.jsonl", rows)], out2, max_tokens=300, name=name)   # its own shard prefix: new ids, not overwritten ones
    copied = [f.name for f in out2.iterdir() if f.name != "release.manifest"]
    for f in copied:
        shutil.copy2(out2 / f, tmp_path / "cut" / f)
    return rel2, copied


def test_a_second_cut_copied_into_the_folder_is_refused_though_the_release_still_verifies(tmp_path, recs):
    rel2, copied = _second_cut_into(tmp_path, recs)
    ids = ps.list_shards(tmp_path / "cut")
    assert len(ids) == 2 * len(rel2["shards"])                       # what the trainer would read: both cuts
    (status, why), ev = verdict(tmp_path, entry())
    assert status == "INVALID" and ev is None
    assert "does not list" in why and all(s["shard_id"] in why for s in rel2["shards"])


def test_removing_the_extra_shard_files_makes_the_same_folder_complete_again(tmp_path, recs):
    rel2, copied = _second_cut_into(tmp_path, recs)
    assert verdict(tmp_path, entry())[0][0] == "INVALID"
    for name in copied:
        (tmp_path / "cut" / name).unlink()
    assert verdict(tmp_path, entry())[0][0] == "COMPLETE"


def test_one_stray_manifest_of_another_cut_is_enough_to_refuse(tmp_path, recs):
    rel2, copied = _second_cut_into(tmp_path, recs)
    keep = rel2["shards"][0]["shard_id"] + ".json"
    for name in copied:
        if name != keep:
            (tmp_path / "cut" / name).unlink()
    (status, why), _ = verdict(tmp_path, entry())
    assert status == "INVALID" and rel2["shards"][0]["shard_id"] in why


def test_a_json_file_that_is_no_shard_manifest_makes_the_folder_corrupt(tmp_path, recs):
    cutdir(tmp_path, recs)
    (tmp_path / "cut" / "notes.json").write_text("{}")
    (status, why), _ = verdict(tmp_path, entry())
    assert status == "CORRUPT" and "cannot be listed" in why


def test_non_json_files_beside_the_shards_do_not_matter(tmp_path, recs):
    cutdir(tmp_path, recs)
    (tmp_path / "cut" / "README.txt").write_text("notes")
    assert verdict(tmp_path, entry())[0][0] == "COMPLETE"


# ---- a malformed release is INVALID, never an exception

@pytest.mark.parametrize("pins", [[], "pins", 7, ["dictionary_sha256"]])
def test_pins_that_are_not_an_object_are_invalid(tmp_path, recs, pins):
    cutdir(tmp_path, recs)
    edit_release(tmp_path, pins=pins)
    (status, why), _ = verdict(tmp_path, entry())
    assert status == "INVALID" and "pins" in why


# ---- the tokenizer and vocabulary pins come from the plan, not from the release that is being checked

@pytest.mark.parametrize("change, why", [
    ({"tokenizer_sha256": None}, "64-hex tokenizer_sha256"),
    ({"tokenizer_sha256": "abc"}, "64-hex tokenizer_sha256"),
    ({"tokenizer_sha256": "G" * 64}, "64-hex tokenizer_sha256"),
    ({"vocab_size": None}, "needs the vocab_size"),
    ({"vocab_size": 0}, "needs the vocab_size"),
    ({"vocab_size": -5}, "needs the vocab_size"),
    ({"vocab_size": True}, "needs the vocab_size"),
    ({"vocab_size": "131072"}, "needs the vocab_size"),
])
def test_a_shard_set_without_the_tokenizer_or_vocabulary_pin_stops_the_plan(tmp_path, change, why):
    s = {k: v for k, v in {**entry(), **change}.items() if v is not None}
    plan, _, rev = plan_of(tmp_path, s)
    with pytest.raises(pp.PlanRefused, match=why):
        pp.check(plan, rev)


def test_another_tokenizer_in_the_plan_than_in_the_release_is_invalid(tmp_path, recs):
    cutdir(tmp_path, recs)
    (status, why), ev = verdict(tmp_path, entry(tokenizer_sha256="cd" * 32))
    assert status == "INVALID" and "tokenizer_sha256" in why and ev is None


@pytest.mark.parametrize("delta", [1, -1])
def test_another_vocabulary_in_the_plan_than_in_the_release_is_invalid(tmp_path, recs, delta):
    cutdir(tmp_path, recs)
    (status, why), _ = verdict(tmp_path, entry(vocab_size=base.nat.VALID + delta))
    assert status == "INVALID" and "vocab_size" in why


def test_a_release_edited_to_claim_the_plans_tokenizer_is_still_caught_by_the_shards(tmp_path, recs):
    """The release is not trusted for the check: the shards open under the plan's pin, so a release that was rewritten to match the plan cannot hide what the shards carry."""
    cutdir(tmp_path, recs)
    edit_release(tmp_path, pins=lambda p: {**p, "tokenizer_sha256": "cd" * 32})
    (status, why), _ = verdict(tmp_path, entry(tokenizer_sha256="cd" * 32))
    assert status == "CORRUPT" and "tokenizer" in why.lower()


def test_a_release_edited_to_claim_the_plans_vocabulary_is_still_caught_by_the_shards(tmp_path, recs):
    cutdir(tmp_path, recs)
    edit_release(tmp_path, vocab_size=base.nat.VALID + 1)
    (status, why), _ = verdict(tmp_path, entry(vocab_size=base.nat.VALID + 1))
    assert status == "CORRUPT"


def test_the_plans_own_pins_complete_a_cut_made_under_them(tmp_path, recs):
    cutdir(tmp_path, recs)
    (status, why), ev = verdict(tmp_path, entry(encoder_sha256=base.E))
    assert status == "COMPLETE", why and ev["documents"] == 8
