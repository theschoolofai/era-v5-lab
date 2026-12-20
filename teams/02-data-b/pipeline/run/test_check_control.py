"""check_control.py and run_manifest.py: every pass of the 17 Dec review is now a refusal (FL-002, FL-009)."""
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_control as cc  # noqa: E402
import run_fixtures as fx  # noqa: E402
import run_manifest as rm  # noqa: E402

D = "d" * 64
IDS = {"code_sha256": "1" * 64, "dictionary_sha256": "2" * 64, "encoder_sha256": "3" * 64, "byte_table_sha256": "4" * 64, "cleaner_sha256": "5" * 64, "dictionary_archive_sha256": "6" * 64, "requirements_sha256": "7" * 64}
COMMIT = "c" * 40


def caps(tmp_path, packs):
    p = tmp_path / "caps.csv"
    p.write_text("pack_id,queued,cap_tokens_b\n" + "".join(f"{x},yes,1\n" for x in packs))
    return p


def two_bundles(tmp_path, east=("pack-a",), west=("pack-b",)):
    e = fx.write_bundle(tmp_path / "control-east.tgz", {p: fx.sealed_pack(p) for p in east})
    w = fx.write_bundle(tmp_path / "control-west.tgz", {p: fx.sealed_pack(p) for p in west})
    return e, w


def manifest_for(tmp_path, e, w, packs=("pack-a", "pack-b"), exclude=None):
    m = rm.compile_manifest("run-1", caps(tmp_path, packs), {"east": e, "west": w}, IDS, COMMIT, exclude)
    f = tmp_path / "run_manifest.json"
    f.write_text(json.dumps(m, indent=1, sort_keys=True))
    return m, f


# ---- the diagnostic controls of the review, now with the opposite expected outcome ----
def test_an_empty_bundle_with_two_required_packs_fails(tmp_path, capsys):
    empty = fx.write_bundle(tmp_path / "control-east.tgz", {})
    assert cc.main([str(empty), "--caps", str(caps(tmp_path, ["pack-a", "pack-b"]))]) == 1
    out = capsys.readouterr().out
    assert "CONTROL_CHECK FAIL" in out and "an empty bundle" in out and "pack-a: queued in the caps file, in no bundle" in out


def test_an_unsealed_admission_object_fails(tmp_path, capsys):
    q, _, s = fx.sealed_pack("pack-a")
    bad = fx.write_bundle(tmp_path / "control-east.tgz", {"pack-a": (q, b"{}", s)})
    assert cc.main([str(bad), "--caps", str(caps(tmp_path, ["pack-a"]))]) == 1
    assert "not a sealed admission manifest" in capsys.readouterr().out


def test_a_bundle_alone_without_manifest_or_caps_is_refused(tmp_path, capsys):
    e, _ = two_bundles(tmp_path)
    assert cc.main([str(e)]) == 2
    assert "give --manifest" in capsys.readouterr().err


def test_a_good_pair_of_bundles_passes_with_caps(tmp_path, capsys):
    e, w = two_bundles(tmp_path)
    assert cc.main([str(e), str(w), "--caps", str(caps(tmp_path, ["pack-a", "pack-b"]))]) == 0
    assert "CONTROL_CHECK PASS" in capsys.readouterr().out


def test_a_queue_part_that_differs_from_its_admitted_record_fails(tmp_path, capsys):
    q, a, s = fx.sealed_pack("pack-a")
    rows = [json.loads(x) for x in q.decode().splitlines()]
    rows[0]["files"][0]["url"] = "https://example.invalid/other"
    q2 = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
    b = fx.write_bundle(tmp_path / "control-east.tgz", {"pack-a": (q2, a, s)})
    assert cc.main([str(b), "--caps", str(caps(tmp_path, ["pack-a"]))]) == 1
    assert "differ from the admitted record" in capsys.readouterr().out


def test_a_sample_made_for_another_queue_fails(tmp_path, capsys):
    q, a, _ = fx.sealed_pack("pack-a")
    _, _, other_sample = fx.sealed_pack("pack-a", names=("zzz.parquet",))
    b = fx.write_bundle(tmp_path / "control-east.tgz", {"pack-a": (q, a, other_sample)})
    assert cc.main([str(b), "--caps", str(caps(tmp_path, ["pack-a"]))]) == 1
    assert "verify sample check failed" in capsys.readouterr().out


def test_a_pack_in_both_bundles_fails(tmp_path, capsys):
    e, w = two_bundles(tmp_path, east=("pack-a",), west=("pack-a",))
    assert cc.main([str(e), str(w), "--caps", str(caps(tmp_path, ["pack-a"]))]) == 1
    assert "in both" in capsys.readouterr().out


# ---- the manifest ----
def test_the_manifest_compiles_and_both_regions_reconcile_to_it(tmp_path, capsys):
    e, w = two_bundles(tmp_path)
    m, f = manifest_for(tmp_path, e, w)
    assert m["totals"]["packs"] == 2 and m["totals"]["parts"] == 4 and m["totals"]["planned_materialization_bytes"] == 20
    assert cc.main(["--manifest", str(f), "--trusted-sha256", rm.sha256_file(f), str(e), str(w)]) == 0
    assert "CONTROL_CHECK PASS" in capsys.readouterr().out


def test_a_manifest_that_is_not_the_trusted_one_is_refused(tmp_path, capsys):
    e, w = two_bundles(tmp_path)
    _, f = manifest_for(tmp_path, e, w)
    assert cc.main(["--manifest", str(f), "--trusted-sha256", "0" * 64, str(e), str(w)]) == 1
    assert "is not the trusted" in capsys.readouterr().out


def test_a_required_pack_missing_from_a_bundle_fails_against_the_manifest(tmp_path, capsys):
    e, w = two_bundles(tmp_path)
    m, f = manifest_for(tmp_path, e, w)
    w2 = fx.write_bundle(tmp_path / "control-west.tgz", {})
    assert cc.main(["--manifest", str(f), str(e), str(w2)]) == 1
    out = capsys.readouterr().out
    assert "pack-b: required by the manifest, absent from the west bundle" in out


def test_an_unexpected_pack_and_a_stale_queue_fail_against_the_manifest(tmp_path, capsys):
    e, w = two_bundles(tmp_path)
    m, f = manifest_for(tmp_path, e, w)
    stale = fx.write_bundle(tmp_path / "control-west.tgz", {"pack-b": fx.sealed_pack("pack-b", names=("old.parquet",)), "pack-x": fx.sealed_pack("pack-x")})
    assert cc.main(["--manifest", str(f), str(e), str(stale)]) == 1
    out = capsys.readouterr().out
    assert "pack-x: in the west bundle, not in the manifest" in out and "queue.jsonl is not the manifest's queue" in out


def test_compile_refuses_a_queued_pack_that_is_neither_built_nor_excluded(tmp_path):
    e, w = two_bundles(tmp_path)
    with pytest.raises(rm.ManifestRefused, match="neither built nor excluded"):
        rm.compile_manifest("run-1", caps(tmp_path, ["pack-a", "pack-b", "pack-c"]), {"east": e, "west": w}, IDS, COMMIT)
    m = rm.compile_manifest("run-1", caps(tmp_path, ["pack-a", "pack-b", "pack-c"]), {"east": e, "west": w}, IDS, COMMIT, {"pack-c": "access rejected by the owner"})
    assert m["excluded"] == {"pack-c": "access rejected by the owner"}


def test_compile_refuses_an_exclusion_without_reason_or_an_unqueued_exclusion(tmp_path):
    e, w = two_bundles(tmp_path)
    with pytest.raises(rm.ManifestRefused, match="reason"):
        rm.compile_manifest("run-1", caps(tmp_path, ["pack-a", "pack-b"]), {"east": e, "west": w}, IDS, COMMIT, {"pack-a": " "})
    with pytest.raises(rm.ManifestRefused, match="not queued"):
        rm.compile_manifest("run-1", caps(tmp_path, ["pack-a", "pack-b"]), {"east": e, "west": w}, IDS, COMMIT, {"pack-z": "x"})


def test_a_changed_identity_changes_the_digest_and_a_hand_edit_is_refused(tmp_path):
    e, w = two_bundles(tmp_path)
    m, f = manifest_for(tmp_path, e, w)
    m2 = dict(m, identities=dict(m["identities"], dictionary_sha256="9" * 64))
    with pytest.raises(rm.ManifestRefused, match="digest"):
        rm.validate(m2)
    m2["digest"] = rm.digest_of(m2)
    assert rm.validate(m2)["digest"] != m["digest"]


def test_a_bundle_with_an_unsafe_member_name_is_refused(tmp_path):
    b = fx.write_bundle(tmp_path / "control-east.tgz", {"pack-a": fx.sealed_pack("pack-a")}, extra_members={"../evil": b"x"})
    with pytest.raises(rm.ManifestRefused, match="unsafe"):
        rm.read_bundle(b)


def test_the_gated_flag_of_a_pack_comes_from_the_source_list(tmp_path):
    e, w = two_bundles(tmp_path)
    src = tmp_path / "sources.csv"
    src.write_text("pack_id,gated\npack-a,yes (auto)\npack-b,no\n")
    m = rm.compile_manifest("run-1", caps(tmp_path, ["pack-a", "pack-b"]), {"east": e, "west": w}, IDS, COMMIT, sources_csv=src)
    assert m["packs"]["pack-a"]["gated"] is True and m["packs"]["pack-b"]["gated"] is False


def test_the_worker_plan_comes_from_the_envelope_and_the_nodes_real_limits():
    env = {"threads_per_worker": 4, "mem_gb_per_worker": 8, "disk_gb_per_worker": 40, "max_workers": None}
    p = rm.worker_plan(env, vcpus=32, mem_gb=128, disk_gb=1000)
    assert p["workers"] == 8 and p["limited_by"] == "cpu" and p["threads_per_worker"] == 4          # 32/4 = 8, memory allows 16, disk 25
    assert rm.worker_plan(env, vcpus=32, mem_gb=32, disk_gb=1000)["workers"] == 4 and rm.worker_plan(env, 32, 32, 1000)["limited_by"] == "memory"
    assert rm.worker_plan(env, 32, 128, 200)["limited_by"] == "disk" and rm.worker_plan(dict(env, max_workers=3), 32, 128, 1000)["workers"] == 3
    with pytest.raises(rm.ManifestRefused, match="cannot run one worker"):
        rm.worker_plan(env, vcpus=2, mem_gb=128, disk_gb=1000)
    with pytest.raises(rm.ManifestRefused, match="positive number"):
        rm.worker_plan({"threads_per_worker": 0, "mem_gb_per_worker": 1, "disk_gb_per_worker": 1}, 8, 8, 8)


def test_the_manifest_carries_the_envelope_and_the_workers_command_reads_it(tmp_path, capsys):
    e, w = two_bundles(tmp_path)
    m = rm.compile_manifest("run-1", caps(tmp_path, ("pack-a", "pack-b")), {"east": e, "west": w}, IDS, COMMIT,
                            extra={"envelope": {"threads_per_worker": 4, "mem_gb_per_worker": 8, "disk_gb_per_worker": 40, "max_workers": None}})
    f = tmp_path / "m.json"
    f.write_text(json.dumps(m, indent=1, sort_keys=True))
    rc = rm.main(["workers", "--manifest", str(f), "--vcpus", "24", "--mem-gb", "100", "--disk-gb", "1000", "--receipt", str(tmp_path / "plan.json")])
    assert rc == 0 and capsys.readouterr().out.strip() == "WORKERS=6 THREADS=4 LIMITED_BY=cpu"
    receipt = json.loads((tmp_path / "plan.json").read_text())
    assert receipt["run_id"] == "run-1" and receipt["manifest_digest"] == m["digest"] and receipt["limits"] == {"cpu": 6, "memory": 12, "disk": 25}
    plain, _ = manifest_for(tmp_path, e, w)                           # a manifest with no envelope: the node does not guess
    assert rm.main(["workers", "--manifest", str(tmp_path / "run_manifest.json"), "--vcpus", "24", "--mem-gb", "100", "--disk-gb", "1000"]) == 2


def test_the_manifest_carries_the_one_stage_allocation_and_it_must_add_up(tmp_path):
    e, w = two_bundles(tmp_path)
    m, f = manifest_for(tmp_path, e, w)
    assert m["allocation"]["stages_t"] == {"D1": 8.29, "D2": 1.5, "D3": 0.15, "post_training": 0.06} and m["allocation"]["total_t"] == 10.0
    bad = tmp_path / "alloc.json"
    bad.write_text(json.dumps({"schema": "era-stage-allocation/1", "stages_t": {"D1": 8.30, "post_training": 0.06, "D2": 1.5, "D3": 0.15}, "total_t": 10.0}))
    with pytest.raises(rm.ManifestRefused, match="add up to"):
        rm.load_allocation(bad)


def test_data_3_review_a_misspelt_flag_is_refused_not_ignored(tmp_path, capsys):
    import check_control as cc
    f = tmp_path / "b.tgz"
    f.write_bytes(b"")
    for bad in (["--trusted_sha256", "x", "--manifest", "m", str(f)], ["--nope", str(f)], ["--trust", "x", "--manifest", "m", str(f)], ["--man", "m", str(f)]):
        assert cc.main(bad) == 2                     # exactly 2: a misspelt or abbreviated flag is a refusal, never a run without the pin
    assert cc.main(["--trusted-sha256=x", "--manifest", "m", str(f)]) == 1      # the exact flag with = is accepted; it then fails on the missing manifest
    assert cc.main(["--manifest", "m"]) == 2
