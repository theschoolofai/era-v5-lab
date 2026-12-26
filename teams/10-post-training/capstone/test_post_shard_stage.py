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
import sft_run_state as st  # noqa: E402
import test_post_plan as tp  # noqa: E402  (its plan writer)

SID = "shards-sft-v1"


def publish_parts(out, sid, files, complete=True):
    """Publish `files` as the parts of the SFT set `sid` under `out`, the way sft_v1_records does: PARTS.json with each part's gz_sha256, CURRENT, RUN_STATUS.json."""
    folder = out / sid / "ff"
    folder.mkdir(parents=True, exist_ok=True)
    recs = []
    for i, f in enumerate(files):
        part = folder / f"{sid}.part{i:04d}.jsonl.gz"
        shutil.copyfile(f, part)
        recs.append({"name": part.name, "plain_bytes": 1, "plain_sha256": "0" * 64, "gz_bytes": part.stat().st_size, "gz_sha256": ps.sha256_file(part)})
    st.publish(folder, sid, recs, "f" * 64)
    st.write_json(folder / "RUN_STATUS.json", {"status": "COMPLETE" if complete else "CAP_STOP", "complete": complete})


def cutdir(tmp_path, recs, name="cut", publish=True, **over):
    """A real cut, and (unless publish=False) the SFT set `tp.SET` published with the cut's input file as its one part."""
    d, rows = recs
    over.setdefault("max_tokens", 300)
    if over.get("file_sets", {}) is not None:
        rows = [dict(r, set=tp.SET) for r in rows]                          # a record says the set of the part it is in
    src = base._write(tmp_path / f"{tp.SET}.part0000.jsonl.gz" if name == "cut" else tmp_path / f"{name}.part0000.jsonl.gz", rows, gz=True)      # a real gzipped part, named as it is published
    over.setdefault("file_sets", {src.name: tp.SET})                       # the release's `inputs` say the file name and the set, as `post_pipeline` cuts them
    rel = base._cut([src], tmp_path / name, **over)
    if publish:
        publish_parts(tmp_path, tp.SET, [src])
    return rel, tmp_path / name


VERIFIED: list = []                      # (folder, expect_sha) of every `native_codec.verify_dictionary` call of a test


def _dict(folder, markers, **kw):
    """A dictionary folder as a production reconcile needs it: the tokenizer with the nine markers AND a MANIFEST.json (`native_codec.verify_dictionary` is stubbed, see `_verify_stub`)."""
    base._dictionary(folder, markers, **kw)
    (Path(folder) / "MANIFEST.json").write_text("{}", encoding="utf-8")
    return folder


@pytest.fixture(autouse=True)
def _verify_stub(monkeypatch):
    """The folder's payload files are not built here: `verify_dictionary` is replaced by a recorder, so a test can see that the whole folder was verified against the plan's pin."""
    import native_codec
    VERIFIED.clear()
    monkeypatch.setattr(native_codec, "verify_dictionary", lambda dd, expect_sha=None: VERIFIED.append((str(dd), expect_sha)))


@pytest.fixture(autouse=True)
def _a_production_reconcile_is_given_the_dictionary_folder(tmp_path_factory, monkeypatch):
    """A production reconcile of a shard set names the marker ids from the pinned dictionary folder (`--dictionary-dir`, Data A's re-review of #2333 at d6dad457). A test that does not say
    which folder is given one made from the release's own named markers, so it still exercises everything else; a test that sets `dictionary_dir` in the plan (also to None) is not touched."""
    real = pv.shard_release

    def shard_release(s, path, plan, sft_inputs=None):
        if plan.get("mode") == "production" and "dictionary_dir" not in plan:
            try:
                markers = json.loads(Path(path).read_text(encoding="utf-8")).get("markers")
            except (OSError, ValueError):
                markers = None
            if isinstance(markers, dict):
                folder = tmp_path_factory.mktemp("dictionary")
                _dict(folder, markers)
                plan = dict(plan, dictionary_dir=str(folder))
        return real(s, path, plan, sft_inputs)
    monkeypatch.setattr(pv, "shard_release", shard_release)


def entry(**over):
    return {"id": SID, "stage": "shard", "output": "cut/release.manifest", "expected": 8, "dictionary_sha256": base.D,
            "tokenizer_sha256": base.TOK, "vocab_size": base.nat.VALID, "from_sets": [tp.SET], "split": "train", **over}


def plan_of(tmp_path, s):
    path, rev = tp.write(tmp_path, [{"id": tp.SET, "stage": "sft"}, s])
    return pp.load(path), path, rev


def verdict(tmp_path, s):
    plan, _, _ = plan_of(tmp_path, s)
    ev = {}
    return pp.reconcile(plan, tmp_path, evidence=ev)[SID], ev.get(SID)


def clone(tmp_path, label):
    out = tmp_path / label
    shutil.copytree(tmp_path / "cut", out / "cut")
    shutil.copytree(tmp_path / tp.SET, out / tp.SET)          # the published SFT set the cut is made from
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
    assert pp.check(plan, rev) == [tp.SET, SID]
    assert pp.main(["check", "--plan", str(path), "--revisions", str(rev)]) == 0 and capsys.readouterr().out == f"{tp.SET}\n{SID}\n"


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
    cutdir(tmp_path, recs, description={"split": "train", "language": "en"})                     # by set, the pack_id is the source set and is not stated
    assert verdict(tmp_path, entry())[0][0] == "COMPLETE"


def test_a_mixed_sets_cut_with_a_stated_pack_id_is_complete_too(tmp_path, recs):
    cutdir(tmp_path, recs, one_set_per_shard=False, description={"pack_id": "post-sft", "split": "train"})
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
    assert "POST_RECONCILE COMPLETE 2 of 2" in capsys.readouterr().out
    body = json.loads(receipt.read_text(encoding="utf-8"))
    assert body["sets"][SID]["status"] == "COMPLETE" and body["sets"][SID]["evidence"]["documents"] == 8 and body["complete"] is True
    assert body["sets"][tp.SET]["status"] == "COMPLETE"             # the SFT set the cut is made from is in the same receipt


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
    shard_set = plan["sets"][1]
    shas, early = pp.shard_inputs(shard_set, tmp_path)
    assert early is None
    status, why, ev = pv.validate(shard_set, tmp_path / "cut" / "release.manifest", plan, sft_inputs=shas)
    assert status == "COMPLETE" and ev["documents"] == 8


@pytest.mark.parametrize("form", ["set", "list", "tuple"])
def test_the_validator_alone_refuses_the_hash_only_inputs_in_production_and_takes_them_in_a_rehearsal(tmp_path, recs, form):
    """Data A's re-review of #2333 at 216a9e15: `shard_release` took a set of hashes in production mode too, which skips the dictionary and source-record binding that `post_plan.reconcile` supplies
    with the full mapping. The production contract is enforced at the validator boundary as well."""
    cutdir(tmp_path, recs)
    plan, _, _ = plan_of(tmp_path, entry(encoder_sha256=base.E))
    shard_set = plan["sets"][1]
    shas, early = pp.shard_inputs(shard_set, tmp_path)
    assert early is None
    hashes = {"set": set, "list": list, "tuple": tuple}[form](shas)
    status, why, ev = pv.validate(shard_set, tmp_path / "cut" / "release.manifest", dict(plan, mode="rehearsal"), sft_inputs=hashes)
    assert status == "COMPLETE", (status, why)                                              # a rehearsal keeps the hash-only form
    status, why, ev = pv.validate(shard_set, tmp_path / "cut" / "release.manifest", dict(plan, mode="production"), sft_inputs=hashes)
    assert status == "INVALID" and "hash-only" in why and ev is None, (status, why)
    status, why, ev = pv.validate(shard_set, tmp_path / "cut" / "release.manifest", dict(plan, mode="production"), sft_inputs=shas)
    assert "hash-only" not in why, (status, why)                                             # the full mapping is not refused for its form (the production cut of the other tests is COMPLETE)


def test_the_validator_alone_refuses_a_cut_that_it_cannot_tie_to_sft_sets(tmp_path, recs):
    cutdir(tmp_path, recs)
    plan, _, _ = plan_of(tmp_path, entry())
    status, why, ev = pv.validate(plan["sets"][1], tmp_path / "cut" / "release.manifest", plan)
    assert status == "INVALID" and "not tied to SFT sets" in why and ev is None


def test_other_stages_do_not_need_numpy_or_pyarrow_to_validate(tmp_path):
    # post_shard is imported only inside the shard validator, so a plan without a shard set validates as before
    src = (HERE.parent / "sft" / "post_validate.py").read_text(encoding="utf-8")
    assert src.count("import post_shard as ps") == 1 and src.index("import post_shard as ps") > src.index("def shard_release")
    assert src.count("import post_shard_docs") == 1 and src.index("import post_shard_docs") > src.index("def shard_release")      # numpy and pyarrow too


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


# ---- the cut is tied to the SFT sets it is made from: its inputs are exactly their published parts

SET2 = "sft-code-codeforces-cots"


def two_set_plan(tmp_path, s):
    """A plan with two SFT sets (each with its pin and licence row) and the shard set `s`."""
    path, rev = tp.write(tmp_path, [{"id": tp.SET, "stage": "sft"}, {"id": SET2, "stage": "sft"}, s],
                         pins={"bigcode/commitpackft": {"sha": "a" * 40}, "open-r1/codeforces-cots": {"sha": "b" * 40}})
    return pp.load(path), path, rev


@pytest.mark.parametrize("change, why", [
    ({"from_sets": None}, "names the SFT sets it is cut from"),
    ({"from_sets": []}, "names the SFT sets it is cut from"),
    ({"from_sets": tp.SET}, "names the SFT sets it is cut from"),
    ({"from_sets": [tp.SET, tp.SET]}, "names the SFT sets it is cut from"),
    ({"from_sets": [7]}, "names the SFT sets it is cut from"),
    ({"from_sets": ["sft-not-in-the-plan"]}, "not an sft set of this plan"),
    ({"from_sets": [SID]}, "not an sft set of this plan"),
])
def test_a_shard_set_that_does_not_name_real_sft_sets_stops_the_plan(tmp_path, change, why):
    s = {k: v for k, v in {**entry(), **change}.items() if v is not None}
    plan, _, rev = plan_of(tmp_path, s)
    with pytest.raises(pp.PlanRefused, match=why):
        pp.check(plan, rev)


def test_a_cut_made_from_exactly_the_published_parts_is_complete(tmp_path, recs):
    cutdir(tmp_path, recs)
    (status, why), ev = verdict(tmp_path, entry())
    assert status == "COMPLETE", why


def test_a_cut_from_two_files_is_complete_when_both_are_parts_of_the_set(tmp_path, recs):
    d, rows = recs
    a, b = base._write(tmp_path / "a.jsonl", rows[:4]), base._write(tmp_path / "b.jsonl", rows[4:])
    base._cut([a, b], tmp_path / "cut", max_tokens=300)
    publish_parts(tmp_path, tp.SET, [a, b])
    assert verdict(tmp_path, entry())[0][0] == "COMPLETE"


def test_a_cut_from_only_one_of_two_published_parts_is_invalid(tmp_path, recs):
    d, rows = recs
    a, b = base._write(tmp_path / "a.jsonl", rows[:4]), base._write(tmp_path / "b.jsonl", rows[4:])
    base._cut([a], tmp_path / "cut", max_tokens=300)
    publish_parts(tmp_path, tp.SET, [a, b])
    (status, why), _ = verdict(tmp_path, entry(expected=1))
    assert status == "INVALID" and "1 published part" in why and "not among the release's inputs" in why


def test_a_cut_made_from_older_records_than_the_published_parts_is_invalid(tmp_path, recs):
    """The SFT set was converted again after the cut: the release names files that are no longer its parts."""
    cutdir(tmp_path, recs)
    d, rows = recs
    newer = base._write(tmp_path / "newer.jsonl.gz", [dict(r, set=tp.SET, id=r["id"] + "-v2") for r in rows], gz=True)
    shutil.rmtree(tmp_path / tp.SET)
    publish_parts(tmp_path, tp.SET, [newer])
    (status, why), _ = verdict(tmp_path, entry())
    assert status == "INVALID" and "not a published part" in why and f"{tp.SET}.part0000.jsonl.gz" in why


def test_a_cut_from_a_file_that_is_not_an_sft_part_is_invalid_even_beside_a_real_part(tmp_path, recs):
    d, rows = recs
    real, stranger = base._write(tmp_path / "real.jsonl", rows[:4]), base._write(tmp_path / "stranger.jsonl", rows[4:])
    base._cut([real, stranger], tmp_path / "cut", max_tokens=300)
    publish_parts(tmp_path, tp.SET, [real])
    (status, why), _ = verdict(tmp_path, entry())
    assert status == "INVALID" and "stranger.jsonl" in why


def test_a_cut_from_one_of_two_sets_is_invalid_and_from_both_is_complete(tmp_path, recs):
    d, rows = recs
    a, b = base._write(tmp_path / "a.jsonl", rows[:4]), base._write(tmp_path / "b.jsonl", rows[4:])
    publish_parts(tmp_path, tp.SET, [a])
    publish_parts(tmp_path, SET2, [b])
    base._cut([a], tmp_path / "cut", max_tokens=300)
    plan, _, _ = two_set_plan(tmp_path, entry(from_sets=[tp.SET, SET2], expected=1))
    status, why = pp.reconcile(plan, tmp_path)[SID]
    assert status == "INVALID" and "not among the release's inputs" in why
    shutil.rmtree(tmp_path / "cut")
    base._cut([a, b], tmp_path / "cut", max_tokens=300)
    plan, _, _ = two_set_plan(tmp_path, entry(from_sets=[tp.SET, SET2]))
    assert pp.reconcile(plan, tmp_path)[SID][0] == "COMPLETE"


def test_a_set_that_is_not_complete_makes_the_cut_incomplete_and_says_which(tmp_path, recs):
    cutdir(tmp_path, recs)
    shutil.rmtree(tmp_path / tp.SET)
    publish_parts(tmp_path, tp.SET, [tmp_path / f"{tp.SET}.part0000.jsonl.gz"], complete=False)             # cap-stopped
    (status, why), ev = verdict(tmp_path, entry())
    assert status == "INCOMPLETE" and tp.SET in why and ev is None


def test_an_sft_set_that_was_never_published_makes_the_cut_incomplete(tmp_path, recs):
    cutdir(tmp_path, recs, publish=False)
    (status, why), _ = verdict(tmp_path, entry())
    assert status == "INCOMPLETE" and "MISSING" in why


def test_a_corrupt_sft_part_makes_the_cut_incomplete(tmp_path, recs):
    cutdir(tmp_path, recs)
    next((tmp_path / tp.SET).glob("*/*.jsonl.gz")).write_bytes(b"changed")
    (status, why), _ = verdict(tmp_path, entry())
    assert status == "INCOMPLETE" and "CORRUPT" in why


@pytest.mark.parametrize("inputs", [None, [], "x", {"a": 1}, [{"file": "a"}], [3], [{"sha256": 5}]])
def test_a_release_without_usable_inputs_is_invalid(tmp_path, recs, inputs):
    cutdir(tmp_path, recs)
    edit_release(tmp_path, inputs=inputs)
    (status, why), _ = verdict(tmp_path, entry())
    assert status == "INVALID" and "inputs" in why


def test_only_a_shard_set_still_binds_the_cut_to_the_sft_sets(tmp_path, recs, capsys):
    """`reconcile --only` filters the plan to the one set, so the SFT sets are found by id in the output folder."""
    cutdir(tmp_path, recs)
    plan, path, _ = plan_of(tmp_path, entry())
    assert pp.main(["reconcile", "--plan", str(path), "--out-dir", str(tmp_path), "--only", SID]) == 0
    assert "COMPLETE 1 of 1" in capsys.readouterr().out
    shutil.rmtree(tmp_path / tp.SET)
    publish_parts(tmp_path, tp.SET, [base._write(tmp_path / "other.jsonl", recs[1][:2])])
    assert pp.main(["reconcile", "--plan", str(path), "--out-dir", str(tmp_path), "--only", SID]) == 1
    assert "not a published part" in capsys.readouterr().out


def test_a_release_that_is_not_there_is_missing_even_when_the_sft_set_is_not_complete(tmp_path, recs):
    publish_parts(tmp_path, tp.SET, [base._write(tmp_path / "x.jsonl", recs[1])], complete=False)
    assert verdict(tmp_path, entry())[0][0] == "MISSING"


# ---- what a remote reader needs: `post_plan.py files` lists every file of the cut, the release last

SHARD_EXT = ("bin", "idx.npy", "docs.parquet", "mask", "json")


def test_files_lists_the_five_files_of_every_listed_shard_and_the_release_last(tmp_path, recs, capsys):
    rel, out = cutdir(tmp_path, recs)
    plan, path, _ = plan_of(tmp_path, entry())
    assert pp.main(["files", "--plan", str(path), "--rl-dir", str(tmp_path), "--set", SID]) == 0
    names = capsys.readouterr().out.split()
    assert names[-1] == "release.manifest"
    assert names[:-1] == [f"{s['shard_id']}.{e}" for s in rel["shards"] for e in SHARD_EXT]
    assert all((out / n).is_file() for n in names)                 # every named file is really in the cut folder


def test_files_of_a_cut_are_exactly_what_the_folder_holds(tmp_path, recs):
    cutdir(tmp_path, recs)
    plan, _, _ = plan_of(tmp_path, entry())
    shard_set = plan["sets"][1]
    names = pv.dependencies(shard_set, tmp_path / "cut" / "release.manifest") + ["release.manifest"]
    assert sorted(names) == sorted(f.name for f in (tmp_path / "cut").iterdir())


@pytest.mark.parametrize("text", ["not json", "[]", '{"shards": 3}', '{"shards": [5]}', '{}'])
def test_a_release_that_cannot_be_read_lists_no_shard_file(tmp_path, recs, text):
    cutdir(tmp_path, recs)
    (tmp_path / "cut" / "release.manifest").write_text(text)
    assert pv.dependencies(entry(), tmp_path / "cut" / "release.manifest") == []


def test_a_shard_entry_that_is_not_a_name_is_left_out_of_the_list(tmp_path, recs):
    cutdir(tmp_path, recs)
    edit_release(tmp_path, shards=lambda sh: sh + [{"shard_id": 7}])
    names = pv.dependencies(entry(), tmp_path / "cut" / "release.manifest")
    assert names and all(isinstance(n, str) and n.rsplit(".", 1)[0].startswith("post") for n in names)


def test_a_folder_that_holds_only_the_cut_cannot_vouch_for_it_alone_and_fails_closed(tmp_path, recs, capsys):
    """What `post_training_run.sh` does to re-open a published set from the remote copy alone (`reconcile --only` on a folder with just that set's files):
    the SFT sets are not there, so the cut is INCOMPLETE and says why. It never passes; the README says the script must change before a production run can complete a cut."""
    cutdir(tmp_path, recs)
    alone = tmp_path / "alone"
    shutil.copytree(tmp_path / "cut", alone / "cut")
    _, path, _ = plan_of(tmp_path, entry())
    assert pp.main(["reconcile", "--plan", str(path), "--out-dir", str(alone / "parts"), "--rl-dir", str(alone), "--only", SID]) == 1
    out = capsys.readouterr().out
    assert f"NOT_COMPLETE {SID}: INCOMPLETE" in out and tp.SET in out


# ---- the encoder pin in production and the SFT role (Data A's review of #2333 at 0e40a3ef)

def verdict_in_mode(tmp_path, s, mode, root=None):
    root = tmp_path if root is None else root
    plan, _, _ = plan_of(root, s)
    return pp.reconcile(dict(plan, mode=mode), root, evidence={})[SID]


def prod_cut(tmp_path, recs, **over):
    """A cut a production reconcile accepts: the records are of the plan's own SFT set, one set and one split per shard, and the release states the set."""
    rows = [dict(r, set=tp.SET) for r in recs[1]]
    over.setdefault("description", {"split": "train"})
    over.setdefault("set_descriptions", {tp.SET: {"language": "en"}})
    return cutdir(tmp_path, (recs[0], rows), **over)


def test_a_production_reconcile_needs_the_encoder_pin_and_a_rehearsal_does_not(tmp_path, recs):
    prod_cut(tmp_path, recs)
    status, why = verdict_in_mode(tmp_path, entry(), "production")
    assert status == "INVALID" and "needs the plan to state encoder_sha256" in why
    assert verdict_in_mode(tmp_path, entry(), "rehearsal")[0] == "COMPLETE"
    assert verdict_in_mode(tmp_path, entry(encoder_sha256=base.E), "production")[0] == "COMPLETE"


def test_a_production_reconcile_with_another_encoder_than_the_shards_is_invalid(tmp_path, recs):
    prod_cut(tmp_path, recs)
    status, why = verdict_in_mode(tmp_path, entry(encoder_sha256="0" * 64), "production")
    assert status == "INVALID" and "encoder_sha256 is not the plan's" in why


def test_a_production_check_must_find_the_encoder_pin_of_its_shard_set(tmp_path, capsys):
    plan, path, rev = plan_of(tmp_path, entry())
    with pytest.raises(pp.PlanRefused, match="a production check needs the 64-hex encoder_sha256"):
        pp.check(plan, rev, mode="production")
    code = pp.main(["check", "--plan", str(path), "--revisions", str(rev), "--mode", "production"])
    assert code == 2 and "a production check needs the 64-hex encoder_sha256" in capsys.readouterr().err
    assert pp.main(["check", "--plan", str(path), "--revisions", str(rev)]) == 0           # the default mode is a rehearsal
    capsys.readouterr()
    with_pin = dict(plan, sets=[plan["sets"][0], {**plan["sets"][1], "encoder_sha256": base.E}])
    assert pp.check(with_pin, rev, mode="production") == [tp.SET, SID]
    assert pp.check(plan, rev) == [tp.SET, SID] and pp.check(plan, rev, mode="rehearsal") == [tp.SET, SID]      # a rehearsal keeps the pin optional


def make_other_role(tmp_path, role):
    """The cut of `cutdir`, rewritten so the release and every shard manifest name `role` (what Data A reproduced with rl_prompt): the release's
    manifest hashes follow the edit, so nothing but the role is wrong."""
    root = clone(tmp_path, f"role-{role}")
    rel = json.loads((root / "cut" / "release.manifest").read_text(encoding="utf-8"))
    for entry_ in rel["shards"]:
        path = root / "cut" / f"{entry_['shard_id']}.json"
        m = json.loads(path.read_text(encoding="utf-8"))
        m["role"] = role
        path.write_text(json.dumps(m, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        entry_["manifest_sha256"] = ps.sha256_file(path)
    rel["role"] = role
    (root / "cut" / "release.manifest").write_text(json.dumps(rel, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return root


@pytest.mark.parametrize("role", ["rl_prompt", "dpo_chosen", "dpo_rejected"])
def test_a_cut_whose_release_and_shards_agree_on_a_role_the_sft_trainer_cannot_read_is_invalid(tmp_path, recs, role):
    cutdir(tmp_path, recs)
    root = make_other_role(tmp_path, role)
    plan, _, _ = plan_of(root, entry())
    status, why = pp.reconcile(plan, root, evidence={})[SID]
    assert status == "INVALID" and f"the release's role is {role!r}, not 'sft'" in why and "SFT trainer cannot consume" in why


def test_a_shard_of_another_role_than_sft_is_named_even_when_the_release_says_sft(tmp_path, recs):
    cutdir(tmp_path, recs)
    root = make_other_role(tmp_path, "rl_prompt")
    rel = json.loads((root / "cut" / "release.manifest").read_text(encoding="utf-8"))
    rel["role"] = "sft"
    (root / "cut" / "release.manifest").write_text(json.dumps(rel, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    plan, _, _ = plan_of(root, entry())
    status, why = pp.reconcile(plan, root, evidence={})[SID]
    assert status == "INVALID" and "role 'rl_prompt' is not 'sft'" in why and "cannot consume this shard" in why


def test_a_shard_set_that_names_another_role_than_sft_stops_the_plan_and_the_validator(tmp_path, recs):
    cutdir(tmp_path, recs)
    plan, _, rev = plan_of(tmp_path, entry(role="rl_prompt"))
    with pytest.raises(pp.PlanRefused, match="the shard stage cuts SFT trainer shards"):
        pp.check(plan, rev)
    status, why, ev = pv.validate(plan["sets"][1], tmp_path / "cut" / "release.manifest", plan, sft_inputs=pp.shard_inputs(plan["sets"][1], tmp_path)[0])
    assert status == "INVALID" and "trains the `sft` role only" in why and ev is None


def test_a_whole_sft_cut_is_still_complete_with_the_role_named_in_the_plan(tmp_path, recs):
    cutdir(tmp_path, recs)
    assert verdict(tmp_path, entry(role="sft"))[0][0] == "COMPLETE"


# ---- the document-level conditions of the SFT trainer (Data A's review of #2333 at 683250f0): three hash-consistent edits of the .docs.parquet that the stage
# reported COMPLETE while `sft_g5` refuses the cut. Each edit also updates the shard manifest's docs_sha256 and the release's manifest_sha256, so only the content is wrong.

def edit_docs(root, change, shard_index=0):
    """Rewrite the `.docs.parquet` of one shard of the cut in `root` (change(table_dict)), and every hash that names it."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    rel_path = root / "cut" / "release.manifest"
    rel = json.loads(rel_path.read_text(encoding="utf-8"))
    entry_ = rel["shards"][shard_index]
    docs_path = root / "cut" / f"{entry_['shard_id']}.docs.parquet"
    table = pq.read_table(docs_path).to_pydict()
    change(table)
    pq.write_table(pa.table(table), docs_path)
    man_path = root / "cut" / f"{entry_['shard_id']}.json"
    m = json.loads(man_path.read_text(encoding="utf-8"))
    m["docs_sha256"] = ps.sha256_file(docs_path)
    man_path.write_text(json.dumps(m, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    entry_["manifest_sha256"] = ps.sha256_file(man_path)
    rel_path.write_text(json.dumps(rel, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return entry_["shard_id"]


def verdict_of_edit(tmp_path, recs, change, shard_index=0):
    cutdir(tmp_path, recs)
    root = clone(tmp_path, "docs")
    sid = edit_docs(root, change, shard_index)
    plan, _, _ = plan_of(root, entry())
    return sid, pp.reconcile(plan, root, evidence={})[SID]


def test_a_document_of_another_role_under_an_sft_shard_manifest_is_invalid(tmp_path, recs):
    def change(t):
        t["role"][0] = "rl_prompt"
    sid, (status, why) = verdict_of_edit(tmp_path, recs, change)
    assert status == "INVALID" and "is of role 'rl_prompt'; SFT trains on the `sft` role only" in why and sid in why and "would refuse this cut" in why


def test_an_n_trained_that_does_not_match_the_loss_mask_is_invalid(tmp_path, recs):
    def change(t):
        t["n_trained"][0] += 1
    sid, (status, why) = verdict_of_edit(tmp_path, recs, change)
    assert status == "INVALID" and f"{sid}: document" in why and "mask bits set, .docs.parquet says" in why


@pytest.mark.parametrize("value", [None, ""])
def test_a_document_without_a_content_hash_is_invalid(tmp_path, recs, value):
    def change(t):
        t["content_sha256"][0] = value
    sid, (status, why) = verdict_of_edit(tmp_path, recs, change)
    assert status == "INVALID" and "has no content_sha256, so it cannot be checked against the other split" in why and sid in why


def test_a_document_without_a_target_is_invalid_even_when_the_mask_says_so(tmp_path, recs):
    """n_trained 0 is consistent with a mask of zeros only; the writer refuses such a document, so a cut that holds one was edited: both the count and the mask must agree first."""
    def change(t):
        t["n_trained"][0] = 0
    sid, (status, why) = verdict_of_edit(tmp_path, recs, change)
    assert status == "INVALID" and sid in why


def test_a_document_id_that_appears_twice_in_the_cut_is_invalid(tmp_path, recs):
    def change(t):
        t["record_id"][1] = t["record_id"][0]
    sid, (status, why) = verdict_of_edit(tmp_path, recs, change)
    assert status == "INVALID" and "appears twice" in why and sid in why


def test_a_docs_table_with_another_row_count_than_the_index_is_invalid(tmp_path, recs):
    def change(t):
        for key in t:
            t[key] = t[key][:-1]
    sid, (status, why) = verdict_of_edit(tmp_path, recs, change)
    assert status == "INVALID" and "rows in .docs.parquet but" in why


def test_an_unedited_cut_passes_the_document_checks(tmp_path, recs):
    cutdir(tmp_path, recs)
    assert verdict(tmp_path, entry())[0][0] == "COMPLETE"


def test_the_stage_and_the_trainer_refuse_the_same_documents_with_the_same_words(tmp_path, recs):
    """One function, `post_shard_docs.row_problem`, serves both: what the stage reports is what `sft_g5` would say, minus its folder prefix."""
    import post_shard_docs as pd_
    seen = set()
    assert pd_.row_problem({"id": "d1", "role": "dpo_chosen", "n_trained": 3, "content_sha256": "a" * 64}, seen) == "document d1 is of role 'dpo_chosen'; SFT trains on the `sft` role only"
    assert pd_.row_problem({"id": "d1", "role": "sft", "n_trained": 0, "content_sha256": "a" * 64}, seen) == "document d1 has no supervised target"
    assert "no content_sha256" in pd_.row_problem({"id": "d1", "role": "sft", "n_trained": 2, "content_sha256": None}, seen)
    assert pd_.row_problem({"id": "d1", "role": "sft", "n_trained": 2, "content_sha256": "a" * 64}, seen) is None
    assert pd_.row_problem({"id": "d1", "role": "sft", "n_trained": 2, "content_sha256": "a" * 64}, seen) == "document id 'd1' appears twice"



# ---- source-set and split attribution (Data A's decisions on #2101, #2328 and #2330, asked for the stage on #2333)

def edit_cut_files(tmp_path, recs, release=None, manifest=None, docs=None, **over):
    """A production-shaped cut, then one consistent rewrite of the release, the shard manifests and/or the `.docs.parquet` (hashes follow), in a clone."""
    prod_cut(tmp_path, recs, **over)
    root = clone(tmp_path, "attr")
    rel_path = root / "cut" / "release.manifest"
    rel = json.loads(rel_path.read_text(encoding="utf-8"))
    if docs:
        edit_docs(root, docs, 0)
        rel = json.loads(rel_path.read_text(encoding="utf-8"))
    if manifest:
        sid = rel["shards"][0]["shard_id"]
        path = root / "cut" / f"{sid}.json"
        m = json.loads(path.read_text(encoding="utf-8"))
        manifest(m)
        path.write_text(json.dumps(m, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        rel["shards"][0]["manifest_sha256"] = ps.sha256_file(path)
    if release:
        release(rel)
    rel_path.write_text(json.dumps(rel, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return root


def verdict_at(root, mode):
    plan, _, _ = plan_of(root, entry(encoder_sha256=base.E))
    return pp.reconcile(dict(plan, mode=mode), root, evidence={})[SID]


@pytest.mark.parametrize("mode", ["rehearsal", "production"])
def test_a_by_set_cut_with_the_plans_set_the_split_and_the_set_table_is_complete(tmp_path, recs, mode):
    root = edit_cut_files(tmp_path, recs)
    assert verdict_at(root, mode)[0] == "COMPLETE"


def test_a_production_reconcile_refuses_a_mixed_sets_cut_and_a_rehearsal_does_not(tmp_path, recs):
    root = edit_cut_files(tmp_path, recs, one_set_per_shard=False, description={"split": "train"}, set_descriptions=None)
    assert verdict_at(root, "rehearsal")[0] == "COMPLETE"
    status, why = verdict_at(root, "production")
    assert status == "INVALID" and "one source set and one split per shard" in why and "--mixed-sets" in why


def test_a_production_shard_must_state_its_split(tmp_path, recs):
    root = edit_cut_files(tmp_path, recs, manifest=lambda m: m.update(split=None), release=lambda r: r["shards"][0].update(split=None))
    assert verdict_at(root, "rehearsal")[0] == "COMPLETE"
    status, why = verdict_at(root, "production")
    assert status == "INVALID" and "states its split (train or validation)" in why


def test_a_production_release_must_state_every_source_set(tmp_path, recs):
    root = edit_cut_files(tmp_path, recs, set_descriptions=None)
    assert verdict_at(root, "rehearsal")[0] == "COMPLETE"
    status, why = verdict_at(root, "production")
    assert status == "INVALID" and "states the descriptive fields of every planned source set" in why and tp.SET in why


def test_a_source_set_that_is_not_one_of_the_plans_is_refused_in_production_only(tmp_path, recs):
    def docs(t):
        t["set_id"][:] = ["another-set"] * len(t["set_id"])
    root = edit_cut_files(tmp_path, recs, docs=docs, release=lambda r: r["shards"][0].update(set="another-set", pack_id="another-set"),
                          manifest=lambda m: m.update(pack_id="another-set"))
    status, why = verdict_at(root, "production")
    assert status == "INVALID" and "'another-set' is not one of the SFT sets the plan cuts from" in why


@pytest.mark.parametrize("what, release, manifest, expect", [
    ("entry set", lambda r: r["shards"][0].update(set="x"), None, "the release entry says set 'x', the documents are of set"),
    ("entry pack_id", lambda r: r["shards"][0].update(pack_id="x"), None, "is not its source set"),
    ("manifest pack_id", None, lambda m: m.update(pack_id="x"), "is not its source set"),
    ("entry split", lambda r: r["shards"][0].update(split="validation"), None, "the release entry's split 'validation' is not the manifest's 'train'"),
    ("sets list", lambda r: r.update(sets=["x"]), None, "the release's sets ['x'] are not the sets of its shards"),
])
def test_attribution_that_disagrees_between_the_release_the_manifest_and_the_documents_is_invalid(tmp_path, recs, what, release, manifest, expect):
    root = edit_cut_files(tmp_path, recs, release=release, manifest=manifest)
    status, why = verdict_at(root, "rehearsal")
    assert status == "INVALID" and expect in why, why


def test_a_by_set_shard_whose_documents_are_of_two_sets_is_invalid(tmp_path, recs):
    def docs(t):
        t["set_id"][0] = "other"
    root = edit_cut_files(tmp_path, recs, docs=docs)
    status, why = verdict_at(root, "rehearsal")
    assert status == "INVALID" and "a one-set-per-shard cut whose documents are of sets" in why


# ---- Data A's re-review of #2333 at 1425fa12 (21 Dec): the document columns, the description of every planned set, one split per folder


@pytest.mark.parametrize("column", ["record_id", "set_id", "role", "pair_id", "n_trained", "content_sha256", "effort"])
@pytest.mark.parametrize("mode", ["rehearsal", "production"])
def test_a_cut_without_a_column_the_trainer_reads_is_never_complete(tmp_path, recs, column, mode):
    root = edit_cut_files(tmp_path, recs, docs=lambda t: t.pop(column))              # a hash-consistent edit: the manifest and the release follow the file
    status, why = verdict_at(root, mode)
    assert status != "COMPLETE" and (column in why or "set_id" in why), (status, why)
    if column != "set_id":                                                              # the set_id column is also the attribution's own input
        assert status == "INVALID" and f".docs.parquet has no column '{column}'" in why and "SFT trainer would refuse" in why


def test_a_column_with_too_few_values_is_refused_by_the_document_check():
    """pyarrow does not write a ragged table, so no file can hold this; the check is for a caller that passes a dict of lists."""
    import post_shard_docs as pd_
    table = {k: ["x", "y", "z"] for k in pd_.DOC_COLUMNS}
    table["effort"] = ["x", "y"]

    class Three:
        def __len__(self):
            return 3
    why = pd_.shard_problem(Three(), table, "post-000000", set())
    assert why == "post-000000: .docs.parquet column 'effort' has 2 values for 3 documents"


def test_the_trainers_own_reader_agrees_with_the_stage_on_the_columns(tmp_path, recs):
    """The stage and `read_rows` read the same columns: the list the stage checks (DOC_COLUMNS) is exactly what a read of a full cut gives."""
    import post_shard_docs as pd_
    cutdir(tmp_path, recs)
    row = next(iter(ps.read_rows(tmp_path / "cut", expect_dictionary_sha256=base.D, expect_encoder_sha256=base.E, expect_vocab_size=base.nat.VALID)))
    needed = {"id": "record_id", "set": "set_id", "role": "role", "pair_id": "pair_id", "n_trained": "n_trained", "content_sha256": "content_sha256", "effort": "effort"}
    assert set(needed) <= set(row) and sorted(needed.values()) == sorted(pd_.DOC_COLUMNS)


@pytest.mark.parametrize("bad", [None, {"language": "en"}, "en"])
def test_a_set_row_that_is_null_or_incomplete_is_not_a_description_in_production(tmp_path, recs, bad):
    root = edit_cut_files(tmp_path, recs, release=lambda r: r["set_descriptions"].update({tp.SET: bad}))
    assert verdict_at(root, "rehearsal")[0] == "COMPLETE"
    status, why = verdict_at(root, "production")
    assert status == "INVALID" and ("every planned source set" in why or "nine descriptive fields" in why), why


def test_the_manifest_must_say_what_the_release_says_of_the_set_in_production(tmp_path, recs):
    root = edit_cut_files(tmp_path, recs, manifest=lambda m: m.update(language="fr"))
    assert verdict_at(root, "rehearsal")[0] == "COMPLETE"                                   # a rehearsal does not hold the description
    status, why = verdict_at(root, "production")
    assert status == "INVALID" and "differs from the release's description of set" in why and "language" in why


def test_the_release_entry_must_say_what_the_release_says_of_the_set_in_production(tmp_path, recs):
    root = edit_cut_files(tmp_path, recs, release=lambda r: r["shards"][0]["description"].update(language="fr"))
    assert verdict_at(root, "rehearsal")[0] == "COMPLETE"
    status, why = verdict_at(root, "production")
    assert status == "INVALID" and "release entry's description" in why


def test_a_set_row_that_leaves_the_split_to_the_cut_is_read_with_the_shards_split(tmp_path, recs):
    root = edit_cut_files(tmp_path, recs, release=lambda r: r["set_descriptions"][tp.SET].update(split=None))
    assert verdict_at(root, "production")[0] == "COMPLETE"


def test_a_planned_set_that_has_no_shard_must_be_stated_in_production(tmp_path, recs):
    """A planned SFT set whose records were all left out has no shard; its description is still the release's to state."""
    cutdir(tmp_path, recs)
    root = clone(tmp_path, "planned")
    plan, _, _ = plan_of(root, entry(encoder_sha256=base.E, from_sets=[tp.SET, "sft-second"]))
    assert "sft-second" in plan["sets"][1]["from_sets"]
    status, why = pp.reconcile(dict(plan, mode="production"), root, evidence={})[SID]
    assert status != "COMPLETE"                                                       # that SFT set is not even published here: the cut is not tied to it


def _two_cuts(tmp_path, recs, share_ids=False, share_content=False):
    """A train cut and a validation cut, each of its own published SFT set (set-a, set-b), as two shard sets of one plan. The train cut holds the first three
    records, the validation cut the other three, unless a flag makes the validation cut a copy of the train records (same ids, same source content) or
    of their content under other ids."""
    rows = [{k: v for k, v in r.items() if k != "split"} for r in recs[1]]
    half = len(rows) // 2
    mine = {"a": rows[:half], "b": [dict(r) for r in (rows[:half] if (share_ids or share_content) else rows[half:])]}
    if share_content and not share_ids:
        for r in mine["b"]:
            r["id"] = "v-" + r["id"]
    if not (share_ids or share_content):                       # the stand-in records repeat their content: make every validation record its own text
        for k, r in enumerate(mine["b"]):
            r["input_ids"] = list(r["input_ids"])
            r["input_ids"][r["turns"][1]["start"] + 2] = 130 + k
            r["content_sha256"] = base.nat.g10._native().content_hash(r)
    for name, split in (("a", "train"), ("b", "validation")):
        src = base._write(tmp_path / f"set-{name}.part0000.jsonl.gz", [dict(r, set=f"set-{name}") for r in mine[name]], gz=True)
        base._cut([src], tmp_path / f"cut{name}", max_tokens=300, description={"split": split}, set_descriptions={f"set-{name}": {"language": "en"}},
                  file_sets={src.name: f"set-{name}"})
        publish_parts(tmp_path, f"set-{name}", [src])
    path, rev = tp.write(tmp_path, [{"id": "set-a", "stage": "sft"}, {"id": "set-b", "stage": "sft"},
                                    entry(id="shards-train", output="cuta/release.manifest", split="train", from_sets=["set-a"], expected=1, encoder_sha256=base.E),
                                    entry(id="shards-val", output="cutb/release.manifest", split="validation", from_sets=["set-b"], expected=1, encoder_sha256=base.E)])
    return pp.reconcile(dict(pp.load(path), mode="production"), tmp_path, evidence={})


def test_a_train_cut_and_a_validation_cut_of_other_documents_are_both_complete(tmp_path, recs):
    res = _two_cuts(tmp_path, recs)
    assert res["shards-train"][0] == "COMPLETE" and res["shards-val"][0] == "COMPLETE", res


def test_a_validation_cut_that_shares_document_ids_with_the_train_cut_is_not_complete(tmp_path, recs):
    res = _two_cuts(tmp_path, recs, share_ids=True)
    assert res["shards-train"][0] == "INVALID" and res["shards-val"][0] == "INVALID", res
    assert "also in shards-val, the validation cut" in res["shards-train"][1] and "also in shards-train, the train cut" in res["shards-val"][1]
    half = len(recs[1]) // 2
    assert f"{half} document id(s)" in res["shards-train"][1] and "source content hash(es)" in res["shards-train"][1]


def test_a_validation_cut_that_shares_source_content_with_the_train_cut_is_not_complete(tmp_path, recs):
    res = _two_cuts(tmp_path, recs, share_content=True)
    assert res["shards-train"][0] == "INVALID" and "0 document id(s) and" in res["shards-train"][1] and "source content hash(es)" in res["shards-train"][1], res


def test_only_a_train_cut_and_a_validation_cut_are_held_apart(tmp_path, monkeypatch):
    """Two cuts of one split are not compared; a cut that did not verify is not read; a set that states no split is not compared."""
    import post_plan
    monkeypatch.setattr(pv, "cut_documents", lambda path: ({"d1"}, {"h1"}))            # every cut holds the same one document
    def sets(*splits):
        return {"sets": [{"id": f"s{i}", "stage": "shard", "split": sp, "output": f"o{i}"} for i, sp in enumerate(splits)]}

    def ok(n):
        return {f"s{i}": ("COMPLETE", "") for i in range(n)}
    assert post_plan.split_overlaps(sets("train", "train"), ok(2), tmp_path) == {}
    assert post_plan.split_overlaps(sets("validation", "validation"), ok(2), tmp_path) == {}
    assert post_plan.split_overlaps(sets("train", None), ok(2), tmp_path) == {}
    assert post_plan.split_overlaps(sets("train", "validation"), {"s0": ("COMPLETE", ""), "s1": ("INVALID", "x")}, tmp_path) == {}
    assert post_plan.split_overlaps(sets("train", "validation"), {"s0": ("INCOMPLETE", ""), "s1": ("COMPLETE", "")}, tmp_path).keys() == {"s0", "s1"}
    both = post_plan.split_overlaps(sets("train", "validation", "train"), ok(3), tmp_path)
    assert both.keys() == {"s0", "s1", "s2"} and "also in s1, the validation cut" in both["s0"]


def test_a_production_plan_states_the_split_of_each_shard_set(tmp_path, recs):
    cutdir(tmp_path, recs)
    root = clone(tmp_path, "nosplit")
    plan, path, rev = plan_of(root, {k: v for k, v in entry(encoder_sha256=base.E).items() if k != "split"})
    with pytest.raises(pp.PlanRefused, match="a production check needs the split of the shard set"):
        pp.check(plan, rev, mode="production")
    assert pp.check(plan, rev) == [tp.SET, SID]                                           # a rehearsal does not need it
    status, why = pp.reconcile(dict(plan, mode="production"), root, evidence={})[SID]
    assert status == "INVALID" and "bound to the split the plan states" in why
    bad, _, bad_rev = plan_of(root, entry(split="test"))
    with pytest.raises(pp.PlanRefused, match="`train` or `validation` when stated"):
        pp.check(bad, bad_rev)


def test_a_cut_of_the_other_split_than_the_plans_is_refused_in_production(tmp_path, recs):
    root = edit_cut_files(tmp_path, recs)
    plan, _, _ = plan_of(root, entry(encoder_sha256=base.E, split="validation"))
    status, why = pp.reconcile(dict(plan, mode="production"), root, evidence={})[SID]
    assert status == "INVALID" and "the plan states 'validation'" in why
    plan, _, _ = plan_of(root, entry(encoder_sha256=base.E, split="validation"))
    assert pp.reconcile(dict(plan, mode="rehearsal"), root, evidence={})[SID][0] == "COMPLETE"      # a rehearsal keeps the old reading


def test_one_folder_holding_both_splits_is_refused_in_both_modes(tmp_path, recs):
    root = edit_cut_files(tmp_path, recs, release=lambda r: r["shards"][0].update(split="validation"),
                          manifest=lambda m: m.update(split="validation"))
    for mode in ("rehearsal", "production"):
        status, why = verdict_at(root, mode)
        assert status == "INVALID", (mode, why)
        if mode == "rehearsal":
            assert "more than one split" in why or "validation" in why


# ---- Data A's re-review of #2333 at a5a431a8 ----

def _cut_of_two_published_sets(tmp_path, recs, drop_the_second=False, alike=False):
    """One production cut from two published SFT sets (tp.SET and SET2). `drop_the_second`: every record of the second set is invalid, so it is left out and no shard is of that set."""
    d, rows = recs
    a_rows = [dict(r, set=tp.SET) for r in rows[:4]]
    b_rows = [dict(r, set=SET2, id=r["id"] + "-b") for r in rows[4:]]
    if drop_the_second:
        for r in b_rows:
            r["input_ids"] = "not a list"
    a = base._write(tmp_path / f"{tp.SET}.part0000.jsonl.gz", a_rows, gz=True)
    b = base._write(tmp_path / f"{SET2}.part0000.jsonl.gz", b_rows, gz=True)
    base._cut([b, a], tmp_path / "cut", max_tokens=300, description={"split": "train"}, file_sets={a.name: tp.SET, b.name: SET2},      # canonical order: by set id (SET2 sorts first)
              set_descriptions={tp.SET: {"language": "en"}} if drop_the_second else {tp.SET: {"language": "en"}, SET2: {"language": "en" if alike else "hi"}})
    publish_parts(tmp_path, tp.SET, [a])
    publish_parts(tmp_path, SET2, [b])
    return two_set_plan(tmp_path, entry(from_sets=[tp.SET, SET2], expected=1, encoder_sha256=base.E))[0]


def _production(plan, tmp_path):
    return pp.reconcile(dict(plan, mode="production"), tmp_path, evidence={})[SID]


def test_the_positive_control_two_published_sets_one_of_them_left_out_entirely_is_complete(tmp_path, recs):
    plan = _cut_of_two_published_sets(tmp_path, recs, drop_the_second=True)
    release = edit_release(tmp_path, set_descriptions=lambda t: dict(t, **{SET2: dict.fromkeys(ps.DESCRIPTION_KEYS) | {"language": "hi"}}))        # the second set is stated, by an object of the nine fields
    assert release["sets"] == [tp.SET] and release["left_out_by_reason"] == {"invalid_record": 4}, release["left_out_by_reason"]
    status, why = _production(plan, tmp_path)
    assert status == "COMPLETE", why


@pytest.mark.parametrize("row", [None, {}, {"language": "hi"}, "x", [], 7, {"language": "hi", "script": None}])
def test_a_planned_set_with_no_shard_must_still_have_a_description_row_of_the_nine_fields_in_production(tmp_path, recs, row):
    plan = _cut_of_two_published_sets(tmp_path, recs, drop_the_second=True)
    edit_release(tmp_path, set_descriptions=lambda t: dict(t, **{SET2: row}))
    status, why = _production(plan, tmp_path)
    assert status == "INVALID" and SET2 in why and "nine descriptive fields" in why, (status, why)


def _swap_the_source_set_of_every_shard(tmp_path):
    """Hash-consistent: every shard of set 1 is rewritten as a shard of set 2 and the other way round, in the documents, the manifest and the release entry."""
    other = {tp.SET: SET2, SET2: tp.SET}
    rel_path = tmp_path / "cut" / "release.manifest"
    for i, e in enumerate(json.loads(rel_path.read_text(encoding="utf-8"))["shards"]):
        edit_docs(tmp_path, lambda t, o=other[e["set"]]: t.__setitem__("set_id", [o] * len(t["set_id"])), i)
    rel = json.loads(rel_path.read_text(encoding="utf-8"))
    for e in rel["shards"]:
        e["set"] = e["pack_id"] = other[e["set"]]
        e["description"]["pack_id"] = e["pack_id"]
        path = tmp_path / "cut" / f"{e['shard_id']}.json"
        m = json.loads(path.read_text(encoding="utf-8"))
        m["pack_id"] = e["pack_id"]
        path.write_text(json.dumps(m, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        e["manifest_sha256"] = ps.sha256_file(path)
    rel_path.write_text(json.dumps(rel, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def test_the_positive_control_a_cut_of_two_published_sets_with_both_contributing_is_complete(tmp_path, recs):
    plan = _cut_of_two_published_sets(tmp_path, recs, alike=True)
    assert json.loads((tmp_path / "cut" / "release.manifest").read_text(encoding="utf-8"))["sets"] == sorted([tp.SET, SET2])
    status, why = _production(plan, tmp_path)
    assert status == "COMPLETE", why


def test_shard_documents_relabelled_between_two_planned_sets_with_every_hash_rewritten_are_refused_in_production(tmp_path, recs):
    plan = _cut_of_two_published_sets(tmp_path, recs, alike=True)
    _swap_the_source_set_of_every_shard(tmp_path)
    status, why = _production(plan, tmp_path)
    assert status == "INVALID" and "in the shard but the input rows say" in why, (status, why)
    status, _ = pp.reconcile(dict(plan, mode="rehearsal"), tmp_path, evidence={})[SID]
    assert status == "COMPLETE"                       # a rehearsal does not read the input rows: the binding is the production gate


@pytest.mark.parametrize("what", ["swapped sets", "other file name", "no set"])
def test_the_releases_inputs_must_name_the_file_and_the_set_each_hash_is_published_under(tmp_path, recs, what):
    plan = _cut_of_two_published_sets(tmp_path, recs, alike=True)
    other = {tp.SET: SET2, SET2: tp.SET}

    def change(r):
        for i in r["inputs"]:
            if what == "swapped sets":
                i["set"] = other[i["set"]]
            elif what == "other file name":
                i["file"] = "renamed.jsonl.gz"
            else:
                i.pop("set")
    edit_release(tmp_path, **{"inputs": lambda inputs: [change({"inputs": inputs}), inputs][1]})
    status, why = _production(plan, tmp_path)
    assert status == "INVALID" and ("is published as" in why or "says set" in why), (status, why)


def test_a_published_part_whose_rows_say_another_set_than_its_own_is_refused_in_production(tmp_path, recs):
    """A part of set 1 whose records say set 2: the cut itself would have refused it, so the published part is the one that was changed after the cut."""
    import gzip
    plan = _cut_of_two_published_sets(tmp_path, recs, alike=True)
    part = next((tmp_path / tp.SET).glob("*/*.jsonl.gz"))
    rows = [json.loads(line) for line in gzip.open(part, "rt", encoding="utf-8") if line.strip()]
    status, why = _production(plan, tmp_path)
    assert status == "COMPLETE", why                                                              # the control, before the change
    for r in rows:
        r["set"] = SET2
    part.write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode("utf-8"), mtime=0))
    status, why = _production(plan, tmp_path)
    assert status != "COMPLETE"                                                                   # the part's hash changed, so it is also no longer the published part of the set


# ---- Data A's re-review of #2330 at b8c63e2c, coordinated here: the release side reads the rows as the cutter does ----

def test_an_honest_cut_that_dropped_an_invalid_row_before_a_valid_row_of_the_same_id_in_another_set_is_complete_in_production(tmp_path, recs):
    d, rows = recs
    a_rows = [dict(r, set=tp.SET) for r in rows[:4]]
    b_rows = [dict(r, set=SET2, id=r["id"] + "-b") for r in rows[4:]]
    a_rows[0].update(id="dup", input_ids="not a list")                       # dropped as invalid_record
    b_rows[0].update(id="dup")                                              # valid: the cutter keeps it, as set 2's
    a = base._write(tmp_path / f"{tp.SET}.part0000.jsonl.gz", a_rows, gz=True)
    b = base._write(tmp_path / f"{SET2}.part0000.jsonl.gz", b_rows, gz=True)
    base._cut([b, a], tmp_path / "cut", max_tokens=300, description={"split": "train"}, file_sets={a.name: tp.SET, b.name: SET2},      # canonical order: by set id (SET2 sorts first)
              set_descriptions={tp.SET: {"language": "en"}, SET2: {"language": "hi"}})
    publish_parts(tmp_path, tp.SET, [a])
    publish_parts(tmp_path, SET2, [b])
    plan = two_set_plan(tmp_path, entry(from_sets=[tp.SET, SET2], expected=1, encoder_sha256=base.E))[0]
    release = json.loads((tmp_path / "cut" / "release.manifest").read_text(encoding="utf-8"))
    assert release["left_out_by_reason"] == {"invalid_record": 1}
    status, why = _production(plan, tmp_path)
    assert status == "COMPLETE", why                                          # the first RAW row of `dup` is set 1's; the first KEPT row is set 2's


@pytest.mark.parametrize("column, value", [("record_id", [["a"]]), ("set_id", [["x"]]), ("record_id", [7])])
def test_a_document_sidecar_whose_id_columns_are_not_text_is_invalid_not_a_traceback(tmp_path, recs, column, value):
    plan = _cut_of_two_published_sets(tmp_path, recs, alike=True)
    edit_docs(tmp_path, lambda t: t.__setitem__(column, value * len(t[column])), 0)
    status, why = _production(plan, tmp_path)
    assert status == "INVALID", (status, why)


# ---- Data A's re-review of #2333 at a65c79f2: the release is what its published rows give (split, vocabulary, markers, order, duplicates, content) ----

def _cut_then_publish_changed_rows(tmp_path, recs, change=None, set_cut_split="train"):
    """An honest production cut of two published sets, then the FIRST set's published part replaced by the same rows after `change(row)`, with the release's `inputs` hash
    rewritten to it: every hash agrees, only what the published rows say differs from what was cut."""
    plan = _cut_of_two_published_sets(tmp_path, recs, alike=True)
    if change is None:
        return plan
    import gzip
    a_name = f"{tp.SET}.part0000.jsonl.gz"
    published = next((tmp_path / tp.SET).glob("*/" + a_name))
    rows = [json.loads(x) for x in gzip.open(published, "rt", encoding="utf-8").read().split("\n") if x.strip()]
    for r in rows:
        change(r)
    changed = tmp_path / "changed" / a_name
    changed.parent.mkdir()
    base._write(changed, rows, gz=True)
    import shutil
    shutil.rmtree(tmp_path / tp.SET)
    publish_parts(tmp_path, tp.SET, [changed])
    new = ps.sha256_file(next((tmp_path / tp.SET).glob("*/" + a_name)))
    edit_release(tmp_path, inputs=lambda ins: [dict(i, sha256=new) if i["file"] == a_name else i for i in ins])
    return plan


@pytest.mark.parametrize("label", ["validation", "eval", "test", "dev"])
def test_published_records_with_a_split_label_that_contradicts_the_cut_are_refused_in_production(tmp_path, recs, label):
    plan = _cut_then_publish_changed_rows(tmp_path, recs, lambda r: r.update(split=label))
    status, why = _production(plan, tmp_path)
    assert status == "INVALID" and "split" in why, (status, why)


def test_published_records_with_the_cuts_own_split_label_are_still_complete(tmp_path, recs):
    plan = _cut_then_publish_changed_rows(tmp_path, recs, lambda r: r.update(split="train"))
    status, why = _production(plan, tmp_path)
    assert status == "COMPLETE", why                                          # the control for the refusals above


def test_published_records_that_disagree_on_the_vocabulary_size_are_refused_in_production(tmp_path, recs):
    done = []

    def vocab(r):
        if not done:
            r["provenance"]["codec"]["vocab_size"] += 1
            done.append(1)
    plan = _cut_then_publish_changed_rows(tmp_path, recs, vocab)
    status, why = _production(plan, tmp_path)
    assert status == "INVALID" and "vocabulary size or the markers" in why, (status, why)


def test_published_records_whose_marker_ids_are_not_the_releases_are_refused_in_production(tmp_path, recs):
    def swap(r):
        m = r["provenance"]["codec"]["markers"]
        a, b = sorted(m)[:2]
        m[a], m[b] = m[b], m[a]
    plan = _cut_then_publish_changed_rows(tmp_path, recs, swap)
    status, why = _production(plan, tmp_path)
    assert status == "INVALID", (status, why)


def test_reversed_or_duplicated_input_declarations_are_refused_in_production(tmp_path, recs):
    plan = _cut_of_two_published_sets(tmp_path, recs, alike=True)
    assert _production(plan, tmp_path)[0] == "COMPLETE"                       # the honest cut, as the control
    edit_release(tmp_path, inputs=lambda ins: list(reversed(ins)))
    status, why = _production(plan, tmp_path)
    assert status == "INVALID" and "canonical order" in why, (status, why)
    edit_release(tmp_path, inputs=lambda ins: [ins[0], ins[0]])
    status, why = _production(plan, tmp_path)
    assert status == "INVALID", (status, why)


def test_a_duplicate_input_declaration_is_named_when_the_published_hashes_are_otherwise_all_present(tmp_path, recs):
    plan = _cut_of_two_published_sets(tmp_path, recs, alike=True)
    edit_release(tmp_path, inputs=lambda ins: ins + [dict(ins[0])])
    status, why = _production(plan, tmp_path)
    assert status == "INVALID" and "more than once" in why, (status, why)


def test_a_content_hash_changed_in_one_sidecar_with_every_dependent_hash_rewritten_is_refused_in_production(tmp_path, recs):
    plan = _cut_of_two_published_sets(tmp_path, recs, alike=True)
    edit_docs(tmp_path, lambda t: t["content_sha256"].__setitem__(0, "0" * 64), 0)
    status, why = _production(plan, tmp_path)
    assert status == "INVALID" and "content_sha256" in why, (status, why)


def test_a_published_record_whose_valid_content_changed_while_the_old_shard_is_kept_is_refused_in_production(tmp_path, recs):
    import native_codec as nc

    def change(r):
        ids = list(r["input_ids"])
        specials = set(r["provenance"]["codec"]["markers"].values())
        k = next(i for i, x in enumerate(ids) if x not in specials and x + 1 not in specials and x + 1 < r["provenance"]["codec"]["vocab_size"])
        ids[k] += 1                                                               # a plain token of the text becomes another plain token
        r["input_ids"] = ids
        r["content_sha256"] = nc.content_hash(r)                              # a valid record again, which the writer also writes
    plan = _cut_then_publish_changed_rows(tmp_path, recs, change)
    status, why = _production(plan, tmp_path)
    assert status == "INVALID" and ("content_sha256" in why or "ids or mask bits" in why), (status, why)


def test_a_published_record_whose_last_token_changed_and_is_now_refused_by_the_writer_is_not_the_cut(tmp_path, recs):
    """The same change at the last token turns every record into one the writer leaves out: the cut holds documents the rows no longer give, and its `left_out` is not what they give."""
    import native_codec as nc

    def change(r):
        ids = list(r["input_ids"])
        ids[-1] = ids[-1] + 1 if ids[-1] + 1 < r["provenance"]["codec"]["vocab_size"] else ids[-1] - 1
        r["input_ids"] = ids
        r["content_sha256"] = nc.content_hash(r)
    plan = _cut_then_publish_changed_rows(tmp_path, recs, change)
    status, why = _production(plan, tmp_path)
    assert status == "INVALID" and "left_out" in why, (status, why)


# ---- Data A's re-review of #2333 at d6dad457: the release IS the cut its published rows give, in both directions, and the marker ids are the pinned dictionary's ----

def _cut_of(tmp_path, a_rows, b_rows):
    a = base._write(tmp_path / f"{tp.SET}.part0000.jsonl.gz", a_rows, gz=True)
    b = base._write(tmp_path / f"{SET2}.part0000.jsonl.gz", b_rows, gz=True)
    base._cut([b, a], tmp_path / "cut", max_tokens=300, description={"split": "train"}, file_sets={a.name: tp.SET, b.name: SET2},
              set_descriptions={tp.SET: {"language": "en"}, SET2: {"language": "en"}})
    publish_parts(tmp_path, tp.SET, [a])
    publish_parts(tmp_path, SET2, [b])
    return two_set_plan(tmp_path, entry(from_sets=[tp.SET, SET2], expected=1, encoder_sha256=base.E))[0]


def _rows_of_two_sets(recs):
    d, rows = recs
    return [dict(r, set=tp.SET) for r in rows[:4]], [dict(r, set=SET2, id=r["id"] + "-b") for r in rows[4:]]


def _republish(tmp_path, set_id, rows_fn):
    """The published part of `set_id` replaced by `rows_fn(its rows)`, the release's `inputs` hash rewritten to it: every hash agrees, only the rows differ from what was cut."""
    import gzip
    name = f"{set_id}.part0000.jsonl.gz"
    published = next((tmp_path / set_id).glob("*/" + name))
    rows = rows_fn([json.loads(x) for x in gzip.open(published, "rt", encoding="utf-8").read().split("\n") if x.strip()])
    changed = tmp_path / f"changed-{set_id}" / name
    changed.parent.mkdir()
    base._write(changed, rows, gz=True)
    shutil.rmtree(tmp_path / set_id)
    publish_parts(tmp_path, set_id, [changed])
    new = ps.sha256_file(next((tmp_path / set_id).glob("*/" + name)))
    edit_release(tmp_path, inputs=lambda ins: [dict(i, sha256=new) if i["file"] == name else i for i in ins])


def test_an_honest_production_cut_that_dropped_an_empty_record_is_complete(tmp_path, recs):
    """Data A's #2333 finding 1: an empty record with a valid content hash is left out by the writer; the reconcile raised IndexError and wrote no receipt."""
    import copy
    import native_codec as nc
    a_rows, b_rows = _rows_of_two_sets(recs)
    empty = copy.deepcopy(a_rows[1])
    empty.update(id="empty/0", input_ids=[], loss_mask=[], turns=[], train_turns=[])
    empty["content_sha256"] = nc.content_hash(empty)
    nc.validate_record(empty, expect_codec=base.nat.PINS)                                 # it passes the record check, so only the writer refuses it
    plan = _cut_of(tmp_path, a_rows[:1] + [empty] + a_rows[2:], b_rows)
    release = json.loads((tmp_path / "cut" / "release.manifest").read_text(encoding="utf-8"))
    assert [e["reason"] for e in release["left_out"]] == ["bad_record"], release["left_out"]
    status, why = _production(plan, tmp_path)
    assert status == "COMPLETE", why


def test_a_dropped_duplicate_replaced_by_a_new_valid_record_id_is_not_complete_in_production(tmp_path, recs):
    import copy
    import native_codec as nc
    a_rows, b_rows = _rows_of_two_sets(recs)
    plan = _cut_of(tmp_path, a_rows + [copy.deepcopy(a_rows[0])], b_rows)                  # the last row repeats the first id: left out as duplicate_id
    assert json.loads((tmp_path / "cut" / "release.manifest").read_text(encoding="utf-8"))["left_out_by_reason"] == {"duplicate_id": 1}
    assert _production(plan, tmp_path)[0] == "COMPLETE"                                    # the control

    def renamed(rows):
        rows[-1]["id"] = "brand-new/0"
        rows[-1]["content_sha256"] = nc.content_hash(rows[-1])
        return rows
    _republish(tmp_path, tp.SET, renamed)
    status, why = _production(plan, tmp_path)
    assert status == "INVALID" and ("left_out" in why or "no shard" in why), (status, why)    # a fresh cut writes one more document


def test_a_null_described_split_and_a_published_record_that_says_validation_is_not_complete_in_production(tmp_path, recs):
    """Data A's #2333 finding 2: with no split described for the set, a record's own label decides it, and the cut's train shard must not hold a validation record."""
    plan = _cut_of(tmp_path, *_rows_of_two_sets(recs))
    assert _production(plan, tmp_path)[0] == "COMPLETE"

    def validation(rows):
        rows[0]["split"] = "validation"
        return rows
    _republish(tmp_path, tp.SET, validation)
    edit_release(tmp_path, set_descriptions=lambda t: {**t, tp.SET: {**t[tp.SET], "split": None}})
    status, why = _production(plan, tmp_path)
    assert status == "INVALID" and "split" in why, (status, why)


def _every_published_record(tmp_path, fn):
    for set_id in (tp.SET, SET2):
        _republish(tmp_path, set_id, lambda rows: [fn(r) or r for r in rows])


def test_two_marker_ids_swapped_in_every_published_record_are_not_complete_in_production(tmp_path, recs):
    """Data A's #2333 finding 3: the sorted allowed ids do not see a swap; the named markers do."""
    plan = _cut_of(tmp_path, *_rows_of_two_sets(recs))
    assert _production(plan, tmp_path)[0] == "COMPLETE"

    def swap(r):
        m = r["provenance"]["codec"]["markers"]
        m["<|im_start|>"], m["<|im_end|>"] = m["<|im_end|>"], m["<|im_start|>"]
    _every_published_record(tmp_path, swap)
    status, why = _production(plan, tmp_path)
    assert status == "INVALID", (status, why)


def test_a_marker_id_changed_in_every_record_and_in_the_release_but_not_in_the_shards_is_not_complete(tmp_path, recs):
    plan = _cut_of(tmp_path, *_rows_of_two_sets(recs))
    release = json.loads((tmp_path / "cut" / "release.manifest").read_text(encoding="utf-8"))
    name = "<|think|>"

    def shift(r):
        r["provenance"]["codec"]["markers"][name] += 1000
    _every_published_record(tmp_path, shift)
    edit_release(tmp_path, markers=lambda m: dict(m, **{name: m[name] + 1000}), allowed_special_ids=lambda a: sorted(release["markers"][k] + (1000 if k == name else 0) for k in release["markers"]))
    status, why = _production(plan, tmp_path)
    assert status == "INVALID", (status, why)                                              # the shard manifests keep the original ids


def test_a_production_reconcile_of_a_shard_set_needs_the_pinned_dictionary_and_its_marker_ids(tmp_path, recs):
    plan = _cut_of(tmp_path, *_rows_of_two_sets(recs))
    release = json.loads((tmp_path / "cut" / "release.manifest").read_text(encoding="utf-8"))
    status, why = pp.reconcile(dict(plan, mode="production", dictionary_dir=None), tmp_path, evidence={})[SID]
    assert status == "INVALID" and "--dictionary-dir" in why, (status, why)                  # a production reconcile that was not given it does not skip the check
    good = _dict(tmp_path / "dict-good", release["markers"])
    assert pp.reconcile(dict(plan, mode="production", dictionary_dir=str(good)), tmp_path, evidence={})[SID][0] == "COMPLETE"
    other = _dict(tmp_path / "dict-other", release["markers"], shift="<|im_end|>")
    status, why = pp.reconcile(dict(plan, mode="production", dictionary_dir=str(other)), tmp_path, evidence={})[SID]
    assert status == "INVALID" and "dictionary" in why, (status, why)
    status, why = pp.reconcile(dict(plan, mode="production", dictionary_dir=str(tmp_path / "nowhere")), tmp_path, evidence={})[SID]
    assert status == "INVALID" and "dictionary" in why, (status, why)


def test_a_dictionary_folder_that_is_not_the_plans_pinned_tokenizer_gives_no_complete_receipt(tmp_path, recs):
    """Data A's re-review of #2333 (caa5af9d), finding 1: a substituted tokenizer whose marker ids match the published records and the fresh shards still gave a complete production
    receipt under the original tokenizer pin, because the folder was not hashed. The plan's tokenizer_sha256 is the sha256 of the folder's tokenizer_p1536.json."""
    plan = _cut_of(tmp_path, *_rows_of_two_sets(recs))
    release = json.loads((tmp_path / "cut" / "release.manifest").read_text(encoding="utf-8"))
    good = _dict(tmp_path / "dict-good", release["markers"])
    assert pp.reconcile(dict(plan, mode="production", dictionary_dir=str(good)), tmp_path, evidence={})[SID][0] == "COMPLETE"       # control
    sub = tmp_path / "dict-substituted"
    sub.mkdir()
    doc = json.loads((good / "tokenizer_p1536.json").read_text(encoding="utf-8"))
    (sub / "tokenizer_p1536.json").write_text(json.dumps(dict(doc, note="another tokenizer file with the same marker ids"), indent=1), encoding="utf-8")
    status, why = pp.reconcile(dict(plan, mode="production", dictionary_dir=str(sub)), tmp_path, evidence={})[SID]
    assert status == "INVALID" and "tokenizer_sha256" in why, (status, why)


def test_a_production_reconcile_verifies_the_whole_pinned_dictionary_not_only_its_tokenizer(tmp_path, recs):
    """Data A's re-review of #2333 at 185f7ed0: a folder with the correctly pinned tokenizer but no MANIFEST.json gave COMPLETE, because `native_codec.verify_dictionary` was only called when
    the manifest was there. A production reconcile now refuses such a folder, calls the verification with the plan's dictionary_sha256 and refuses what does not verify."""
    plan = _cut_of(tmp_path, *_rows_of_two_sets(recs))
    release = json.loads((tmp_path / "cut" / "release.manifest").read_text(encoding="utf-8"))
    bare = base._dictionary(tmp_path / "dict-bare", release["markers"])                    # the pinned tokenizer, nothing else
    assert not (bare / "MANIFEST.json").exists()
    status, why = pp.reconcile(dict(plan, mode="production", dictionary_dir=str(bare)), tmp_path, evidence={})[SID]
    assert status == "INVALID" and "MANIFEST.json" in why, (status, why)
    assert VERIFIED == []
    good = _dict(tmp_path / "dict-good", release["markers"])
    assert pp.reconcile(dict(plan, mode="production", dictionary_dir=str(good)), tmp_path, evidence={})[SID][0] == "COMPLETE"        # control
    assert VERIFIED and set(VERIFIED) == {(str(good), base.D)}, VERIFIED                   # verified against the plan's dictionary pin

    def refuse(dd, expect_sha=None):
        raise RuntimeError("payload file differs from MANIFEST.json")
    import native_codec
    native_codec.verify_dictionary = refuse                                                # restored by the fixture's monkeypatch
    status, why = pp.reconcile(dict(plan, mode="production", dictionary_dir=str(good)), tmp_path, evidence={})[SID]
    assert status == "INVALID" and "does not verify" in why, (status, why)


@pytest.mark.parametrize("key", ["records_in", "documents"])
def test_a_production_reconcile_refuses_a_float_count_of_the_release_that_equals_the_true_one(tmp_path, recs, key):
    """Data A's re-review of #2333 at 185f7ed0: `3.0 == 3`, so a float `records_in` still gave COMPLETE. The shard stage and the reuse of a cut share one comparison (`release_binding_problem`)."""
    plan = _cut_of(tmp_path, *_rows_of_two_sets(recs))
    assert _production(plan, tmp_path)[0] == "COMPLETE"                                         # control
    edit_release(tmp_path, **{key: float})
    status, why = _production(plan, tmp_path)
    assert status == "INVALID", (status, why)


def test_a_production_reconcile_refuses_a_sidecar_whose_doc_id_was_rewritten(tmp_path, recs):
    import pyarrow as pa
    import pyarrow.parquet as pq
    plan = _cut_of(tmp_path, *_rows_of_two_sets(recs))
    rel = json.loads((tmp_path / "cut" / "release.manifest").read_text(encoding="utf-8"))
    sid = rel["shards"][0]["shard_id"]
    path = tmp_path / "cut" / f"{sid}.docs.parquet"
    table = pq.read_table(path)
    table = table.set_column(table.schema.get_field_index("doc_id"), "doc_id", pa.array([f"x{n}" for n in range(table.num_rows)]))
    pq.write_table(table, path)
    _rewrite_a_shard_manifest(tmp_path, lambda m: m.update(docs_sha256=ps.sha256_file(path)))
    status, why = _production(plan, tmp_path)
    assert status == "INVALID" and "doc_id" in why, (status, why)


def test_a_rehearsal_reconcile_still_takes_a_tokenizer_only_dictionary_folder(tmp_path, recs):
    plan = _cut_of(tmp_path, *_rows_of_two_sets(recs))
    release = json.loads((tmp_path / "cut" / "release.manifest").read_text(encoding="utf-8"))
    bare = base._dictionary(tmp_path / "dict-bare", release["markers"])
    assert pp.reconcile(dict(plan, mode="rehearsal", dictionary_dir=str(bare)), tmp_path, evidence={})[SID][0] == "COMPLETE"


def _rewrite_a_shard_manifest(root, change):
    """Change shard 0's manifest on disk and make the release entry's manifest_sha256 say the new file's hash, as a forger would."""
    rel = json.loads((root / "cut" / "release.manifest").read_text(encoding="utf-8"))
    sid = rel["shards"][0]["shard_id"]
    path = root / "cut" / f"{sid}.json"
    m = json.loads(path.read_text(encoding="utf-8"))
    change(m)
    path.write_text(json.dumps(m, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    edit_release(root, shards=lambda shards: [dict(e, manifest_sha256=ps.sha256_file(path)) if e["shard_id"] == sid else e for e in shards])


@pytest.mark.parametrize("what", ["release trained_tokens", "release trained_tokens as a float", "entry trained_tokens", "entry trained_tokens as a float", "manifest trained_tokens",
                                  "manifest trained_tokens as a float", "entry token_count", "manifest token_count", "left_out_by_reason", "left_out_by_reason with a reason too many"])
def test_wrong_trained_tokens_and_a_wrong_left_out_summary_give_no_complete_production_receipt(tmp_path, recs, what):
    """Data A's re-review of #2333 (caa5af9d), finding 3: an incorrect trained_tokens in the release, in a shard entry or in a shard manifest, and an incorrect left_out_by_reason, each
    still gave a complete production receipt. The same comparison of the cut with its own files that a resumed cut gets (`post_shard_cut.release_binding_problem`) refuses each."""
    plan = _cut_of(tmp_path, *_rows_of_two_sets(recs))
    rel = json.loads((tmp_path / "cut" / "release.manifest").read_text(encoding="utf-8"))
    assert _production(plan, tmp_path)[0] == "COMPLETE"                                         # control: the cut as the cutter wrote it
    real = rel["trained_tokens"]
    if what.startswith("release trained_tokens"):
        edit_release(tmp_path, trained_tokens=(float(real) if "float" in what else real + 1))
    elif what.startswith("entry"):
        key = what.split()[1]
        edit_release(tmp_path, shards=lambda sh: [dict(sh[0], **{key: (float(sh[0][key]) if "float" in what else sh[0][key] + 1)})] + sh[1:])
    elif what.startswith("manifest"):
        key = what.split()[1]
        _rewrite_a_shard_manifest(tmp_path, lambda m: m.update({key: float(m[key]) if "float" in what else m[key] + 1}))
    elif what == "left_out_by_reason":
        edit_release(tmp_path, left_out_by_reason={"bad_record": 1})
    else:
        edit_release(tmp_path, left_out_by_reason=lambda t: dict(t, duplicate_id=2))
    status, why = _production(plan, tmp_path)
    assert status in ("INVALID", "CORRUPT"), (what, status, why)                                  # never COMPLETE


@pytest.mark.parametrize("bad_id", [5, 2.5, ["x"], {"a": 1}, ""], ids=["int", "float", "list", "object", "empty"])
def test_an_honest_production_cut_that_left_out_a_record_whose_id_is_not_text_is_complete(tmp_path, recs, bad_id):
    """Data A's re-review of #2333 (caa5af9d), finding 2 (the numeric id of #2330): the honest cut was refused in production because the writer records a null id for it while the
    published rows kept the number; a list-valued id raised in the cut itself."""
    import copy
    import native_codec as nc
    a_rows, b_rows = _rows_of_two_sets(recs)
    odd = copy.deepcopy(a_rows[1])
    odd["id"] = bad_id
    odd["content_sha256"] = nc.content_hash(odd)
    nc.validate_record(odd, expect_codec=base.nat.PINS)
    plan = _cut_of(tmp_path, a_rows[:1] + [odd] + a_rows[2:], b_rows)
    release = json.loads((tmp_path / "cut" / "release.manifest").read_text(encoding="utf-8"))
    assert [e["reason"] for e in release["left_out"]] == ["bad_record"], release["left_out"]
    status, why = _production(plan, tmp_path)
    assert status == "COMPLETE", why

