"""Tests for G10-4: OCR-2 open-r1/codeforces/train join, protected-test guard, v3 screening, and staging check.

    pytest teams/10-post-training/sft/test_ocr2_codeforces_join.py -q

All test inputs are synthetic placeholders built in tmp_path (zero real problem text, zero network).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

HERE = Path(__file__).resolve().parent
TEAMS = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import decontam_run  # noqa: E402
import eval_firewall  # noqa: E402
import pack_admission  # noqa: E402
import prepare_ocr2 as join  # noqa: E402
import run_ocr2  # noqa: E402
import source_index as si  # noqa: E402
from ocr2_fixtures import (COPY, REVISION, SHARED, World, allow_everything, ocr_row, read_jsonl, statement,  # noqa: E402
                           toy_fingerprints, toy_tokenizer)

# Named decorator: avoids pr-guard false positives on dotted lines.
parametrize = pytest.mark.parametrize
module_fixture = pytest.fixture(scope="module")

CF_REV = "fbe3f6e903ee854eec2e69e9d96d0306cde59baf"
V3_SHA = "db85c9a070ced3efe6ef9d798ca32be3133671de516083c2adef0d6106b89150"
# Team 9's decontam tools at #909: the commit the cf-v3 job checks out, and their sha256 there.
G9_COMMIT = "b9419514d9dbf093cdd324cffa753ba97b99c652"
G9_TOOL_SHA256 = {
    "canary_scan.py": "938558979ea5ac284c39ab7b53bb55ebdf386c6b1a9f34957bf9337e2f703fd1",
    "decontam_check.py": "fd5b31e40f2c7eac946a579f61b00889b4890ae0b248b690f412f4a3fa7fa818",
    "fpset.py": "7ec570007152b3bba636987467e63316787a9cd70f484125451d00757e771766",
    "lab_canary.py": "373536a777c9f16367cf6affcc2cc6243755ac23e75850a2624eadf65918ea09",
    "normalize.py": "570dcb820ac2ae6c667b1abc5ea1d781a6795aa42a7735aa94377e756d7d70e9",
}
CF_SCHEMA = pa.schema([
    ("id", pa.string()),
    ("description", pa.string()),
    ("input_format", pa.string()),
    ("output_format", pa.string()),
    ("examples", pa.list_(pa.struct([("input", pa.string()), ("output", pa.string())]))),
    ("note", pa.string()),
])


def _write_cf_parquet(path: Path, rows: list[dict]) -> dict:
    pq.write_table(pa.Table.from_pylist(rows, schema=CF_SCHEMA), path)
    return {
        "name": path.name,
        "path": path.name,
        "rows": len(rows),
        "bytes": path.stat().st_size,
        "sha256": si.sha256_file(path),
    }


def _make_tools_with_v3(root: Path) -> tuple[Path, str]:
    """Create a local copy of Team 9's decontam folder paired with a synthetic fingerprints/v3 sibling."""
    g9 = root / "g9"
    tools = g9 / "decontam"
    shutil.copytree(decontam_run.DEFAULT_TOOLS, tools)
    tmp_fp, v3_sha = toy_fingerprints(root / "toy_fp_build")
    fp_v3 = g9 / "fingerprints" / "v3"
    fp_v3.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmp_fp), str(fp_v3))
    manifest_path = fp_v3 / "MANIFEST.json"
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    meta["version"] = "v3"
    manifest_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return tools, v3_sha


@module_fixture
def kit(tmp_path_factory):
    root = tmp_path_factory.mktemp("cf_kit")
    tok_path = root / "tokenizer.json"
    tok_sha = toy_tokenizer(tok_path)
    tools, v3_sha = _make_tools_with_v3(root)
    return {"tokenizer": (tok_path, tok_sha), "tools": tools, "v3_sha": v3_sha}


def _make_cf_world(root: Path, kit: dict, *, include_test: bool = True, test_protected: bool = True,
                   test_rev: str = CF_REV, require_protected: bool = True,
                   fp_version: str | None = "v3", test_fixture: bool = True) -> World:
    """Build a synthetic OCR-2 world with multi-file open-r1/codeforces/train + test Parquets."""
    rows_s0 = [
        ocr_row(0, "open-r1/codeforces", "train", "0"),   # file 0, ordinal 0 -> eligible & admitted
        ocr_row(1, "open-r1/codeforces", "train", "1"),   # file 0, ordinal 1 -> matches test statement -> protected_family
        ocr_row(2, "open-r1/codeforces", "train", "2"),   # file 1, ordinal 2 (crosses file boundary) -> eligible & admitted
        ocr_row(3, "open-r1/codeforces", "train", "3"),   # file 1, ordinal 3 -> hits toy benchmark -> decontam removed
        ocr_row(4, "open-r1/codeforces", "test", "0"),    # protected split -> policy_protected_split
        ocr_row(5, "taco", "train", "0"),                 # existing non-CF source still works alongside CF
    ]
    world = World(root, {0: rows_s0}, n_shards=1, tokenizer=kit["tokenizer"],
                  toy=(kit["tools"].parent / "fingerprints" / "v3", kit["v3_sha"]),
                  max_sequence_tokens=32768)
    allow_everything(world)

    cf_train_0 = _write_cf_parquet(root / "cf-train-00000-of-00002.parquet", [
        {"id": "1000/A", "description": statement("CF0"), "input_format": "One integer n.",
         "output_format": "One integer.", "examples": [{"input": "1", "output": "2"}], "note": "Synthetic note."},
        {"id": "1000/B", "description": SHARED, "input_format": None, "output_format": None, "examples": [], "note": None},
    ])
    cf_train_1 = _write_cf_parquet(root / "cf-train-00001-of-00002.parquet", [
        {"id": "1001/A", "description": statement("CF2"), "input_format": "", "output_format": "",
         "examples": None, "note": None},
        {"id": "1001/B", "description": "FIXTURE CF leak: " + COPY, "input_format": None, "output_format": None,
         "examples": None, "note": None},
    ])
    world.source_specs["open-r1/codeforces/train"] = {
        "dataset": "open-r1/codeforces", "split": "train", "repo": "open-r1/codeforces", "revision": CF_REV,
        "kind": "parquet", "assembly": "codeforces", "protected": False, "problem_id_field": "id",
        "total_rows": 4, "files": [cf_train_0, cf_train_1],
        "identity": {"level": "pinned_revision"},
    }
    if include_test:
        cf_test = _write_cf_parquet(root / "cf-test-00000-of-00001.parquet", [
            {"id": "2000/A", "description": SHARED, "input_format": None, "output_format": None, "examples": None, "note": None},
        ])
        world.source_specs["open-r1/codeforces/test"] = {
            "dataset": "open-r1/codeforces", "split": "test", "repo": "open-r1/codeforces", "revision": test_rev,
            "kind": "parquet", "assembly": "codeforces", "protected": test_protected, "problem_id_field": "id",
            "total_rows": 1, "files": [cf_test],
            "identity": {"level": "diagnostic"},
        }

    world.policy["sources"]["open-r1/codeforces"].update({
        "revision": CF_REV,
        "training_approved": True,
        "require_protected_splits_indexed": require_protected,
    })
    world.policy["pack"]["accepted_identity_levels"] = ["verified", "pinned_revision"]
    world.policy["pack"]["approved_fingerprint_set_sha256"] = [kit["v3_sha"]]
    world.policy["pack"]["approved_tokenizer_sha256"] = [kit["tokenizer"][1]]
    world.policy["pack"]["heldout_eval_v1"] = {"fraction": 0.0, "salt": "g10-test-salt"}
    world.write()

    manifest = json.loads(world.manifest_path.read_text(encoding="utf-8"))
    manifest["test_fixture"] = test_fixture
    manifest["screening"] = {"tools_dir": str(kit["tools"]), "set_sha256": kit["v3_sha"]}
    if fp_version is not None:
        manifest["screening"]["fingerprints_version"] = fp_version
    world.manifest_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return world


def test_codeforces_train_join_protected_family_v3_and_firewall_end_to_end(tmp_path, kit, monkeypatch):
    """End-to-end run_ocr2 + eval_firewall joins multi-file CF train, blocks CF test collision, and screens with v3."""
    world = _make_cf_world(tmp_path / "w", kit, test_fixture=False)
    monkeypatch.setattr(join.g10, "licence_row", lambda set_id: {"decision": "allowed"})

    # 1. Pre-flight --check-staging succeeds without writing to out-dir
    out = tmp_path / "run"
    rc = run_ocr2.main(["--manifest", str(world.manifest_path), "--policy", str(world.policy_path),
                        "--shards", "0", "--out-dir", str(out), "--mode", "admission", "--check-staging"])
    assert rc == 0 and not out.exists()

    # 2. Full admission run through all 5 stages
    coverage = run_ocr2.run(world.manifest_path, world.policy_path, "0", 1, out, mode="admission")
    info = coverage["shards"][0]
    assert info["state"] == "complete" and info["final_state"] == "pack_validated"
    joined_counts = info["counts"]["joined"]
    assert joined_counts["raw_rows"] == 6
    assert joined_counts["policy_excluded"] == 2  # row 1 (protected_family) + row 4 (protected_split)
    assert joined_counts["malformed_or_unresolved"] == 0
    assert joined_counts["eligible_joined"] == 4
    assert joined_counts["by_source"]["open-r1/codeforces/train"] == {
        "eligible_joined": 3,
        "policy_protected_family": 1,
    }
    assert joined_counts["by_source"]["open-r1/codeforces/test"] == {"policy_protected_split": 1}

    # Decontam v3 removes row 3 (COPY) and keeps 3 rows (CF ordinal 0, CF ordinal 2, TACO ordinal 0)
    scan = info["counts"]["screened"]
    assert scan["fingerprints"] == "v3" and scan["set_sha256"] == kit["v3_sha"]
    assert (scan["rows_in"], scan["rows_flagged"], scan["rows_canary"], scan["rows_kept"]) == (4, 1, 0, 3)

    pack_counts = info["counts"]["pack"]
    assert pack_counts["training_admissible"] is True and pack_counts["admitted"] == 3 and pack_counts["train_rows"] == 3

    # Verify sidecar tracks CF problem ids across both train parquet files
    sidecar = read_jsonl(out / "shards" / "shard-00000" / "join" / "joined.sidecar.jsonl")
    cf_side = [s for s in sidecar if s["source_row_key"][2] == "open-r1/codeforces"]
    assert [(s["source_file"], s["source_row_key"][4], s["source_problem_id"]) for s in cf_side] == [
        ("cf-train-00000-of-00002.parquet", 0, "1000/A"),
        ("cf-train-00001-of-00002.parquet", 2, "1001/A"),
        ("cf-train-00001-of-00002.parquet", 3, "1001/B"),
    ]
    assert cf_side[0]["source_identity_level"] == "pinned_revision"

    # 3. Step 2 eval_firewall removes one CF family cleanly and leaves the other two rows intact
    fw_keys = [cf_side[1]["problem_family_key"]]
    fw_file = tmp_path / "families.txt"
    fw_sha = eval_firewall.write_families(fw_keys, fw_file)
    loaded = eval_firewall.load_families(fw_file, fw_sha)
    fw_out = tmp_path / "firewalled" / "pack.firewalled.jsonl"
    fw_out.parent.mkdir(parents=True)
    fw_rep = eval_firewall.apply(
        out / "shards" / "shard-00000" / "pack" / "pack.jsonl",
        out / "shards" / "shard-00000" / "join" / "joined.sidecar.jsonl",
        loaded,
        fw_out,
    )
    assert fw_rep["rows_in"] == 3 and fw_rep["rows_removed"] == 1 and fw_rep["rows_kept"] == 2
    assert len(read_jsonl(fw_out)) == 2


def test_codeforces_join_refused_without_protected_test_split(tmp_path, kit, monkeypatch):
    """Fail closed (Refusal / exit 3) if open-r1/codeforces/test is missing, unprotected, or wrong revision."""
    monkeypatch.setattr(join.g10, "licence_row", lambda set_id: {"decision": "allowed"})

    # Missing test split
    w_missing = _make_cf_world(tmp_path / "w_missing", kit, include_test=False)
    with pytest.raises(join.Refusal, match="protected split open-r1/codeforces/test must be indexed"):
        run_ocr2.load_config(w_missing.manifest_path, w_missing.policy_path, tmp_path / "r1", "admission")
    assert run_ocr2.main(["--manifest", str(w_missing.manifest_path), "--policy", str(w_missing.policy_path),
                          "--shards", "0", "--out-dir", str(tmp_path / "r1"), "--mode", "admission", "--check-staging"]) == 3

    # Test split marked protected=False
    w_unprot = _make_cf_world(tmp_path / "w_unprot", kit, test_protected=False)
    with pytest.raises(join.Refusal, match="protected in the policy"):
        run_ocr2.load_config(w_unprot.manifest_path, w_unprot.policy_path, tmp_path / "r2", "admission")

    # Test split at a different revision
    w_rev = _make_cf_world(tmp_path / "w_rev", kit, test_rev="a" * 40)
    with pytest.raises(join.Refusal, match="revision"):
        run_ocr2.load_config(w_rev.manifest_path, w_rev.policy_path, tmp_path / "r3", "admission")


@parametrize("bad_version", ["v1", "v4", "../v3", "", 3])
def test_fingerprints_version_rejects_unapproved_values_and_mismatches(tmp_path, kit, monkeypatch, bad_version):
    monkeypatch.setattr(join.g10, "licence_row", lambda set_id: {"decision": "allowed"})
    world = _make_cf_world(tmp_path / "w_bad", kit, test_fixture=False)
    manifest = json.loads(world.manifest_path.read_text(encoding="utf-8"))
    manifest["screening"]["fingerprints_version"] = bad_version
    world.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(run_ocr2.RunError, match="fingerprints_version"):
        run_ocr2.load_config(world.manifest_path, world.policy_path, tmp_path / "r", "admission")


def test_fingerprints_version_rejects_sha_mismatch_and_test_only_combination(tmp_path, kit, monkeypatch):
    monkeypatch.setattr(join.g10, "licence_row", lambda set_id: {"decision": "allowed"})
    world = _make_cf_world(tmp_path / "w_mis", kit, test_fixture=False)
    manifest = json.loads(world.manifest_path.read_text(encoding="utf-8"))
    wrong_sha = "1" * 64
    manifest["screening"]["set_sha256"] = wrong_sha
    world.policy["pack"]["approved_fingerprint_set_sha256"] = [wrong_sha]
    world.policy_path.write_text(json.dumps(world.policy), encoding="utf-8")
    world.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(run_ocr2.RunError, match="set_sha256"):
        run_ocr2.load_config(world.manifest_path, world.policy_path, tmp_path / "r1", "admission")

    # Cannot combine fingerprints_version with fingerprints_test_only even in fixture mode
    w_both = _make_cf_world(tmp_path / "w_both", kit, test_fixture=True)
    m2 = json.loads(w_both.manifest_path.read_text(encoding="utf-8"))
    m2["screening"]["fingerprints_test_only"] = str(kit["tools"].parent / "fingerprints" / "v3")
    w_both.manifest_path.write_text(json.dumps(m2), encoding="utf-8")
    with pytest.raises(run_ocr2.RunError, match="both fingerprints_version and fingerprints_test_only"):
        run_ocr2.load_config(w_both.manifest_path, w_both.policy_path, tmp_path / "r2", "diagnostic")


def test_check_staging_catches_missing_and_corrupted_files(tmp_path, kit, monkeypatch):
    monkeypatch.setattr(join.g10, "licence_row", lambda set_id: {"decision": "allowed"})
    world = _make_cf_world(tmp_path / "w_stage", kit, test_fixture=False)
    out = tmp_path / "r_stage"

    receipt = run_ocr2.check_staging(world.manifest_path, world.policy_path, "0", out, "admission")
    assert receipt["ok"] is True and receipt["shards_available"] == 1 and receipt["shards_missing"] == []
    assert "open-r1/codeforces/train" in receipt["sources_checked"]
    assert "open-r1/codeforces/test" in receipt["sources_checked"]
    assert not out.exists()

    # Corrupt one of the two Codeforces train Parquet files -> fails closed (exit 2)
    cf1 = world.root / "cf-train-00001-of-00002.parquet"
    cf1.write_bytes(cf1.read_bytes() + b"corrupt")
    with pytest.raises(run_ocr2.RunError, match="cf-train-00001-of-00002.parquet"):
        run_ocr2.check_staging(world.manifest_path, world.policy_path, "0", out, "admission")
    assert run_ocr2.main(["--manifest", str(world.manifest_path), "--policy", str(world.policy_path),
                          "--shards", "0", "--out-dir", str(out), "--mode", "admission", "--check-staging"]) == 2

    # Missing file -> fails closed
    cf1.unlink()
    with pytest.raises(run_ocr2.RunError, match="staged file missing"):
        run_ocr2.check_staging(world.manifest_path, world.policy_path, "0", out, "admission")


def _nothing_written(out: Path) -> bool:
    return not out.exists() or not any(out.iterdir())


def test_the_admission_run_stops_and_writes_nothing_when_the_protected_test_split_cannot_be_checked(tmp_path, kit,
                                                                                                    monkeypatch):
    """TSAI on #1151 (1 Dec): the #565 exception covers the Codeforces join only with fail closed. If the protected
    test split cannot be checked (absent, not protected, another revision, file missing or damaged on disk) the real
    admission run, not only --check-staging, stops with an error and writes nothing to --out-dir."""
    monkeypatch.setattr(join.g10, "licence_row", lambda set_id: {"decision": "allowed"})
    cases = {
        "absent": _make_cf_world(tmp_path / "w_absent", kit, include_test=False),
        "not_protected": _make_cf_world(tmp_path / "w_unprot", kit, test_protected=False),
        "other_revision": _make_cf_world(tmp_path / "w_rev", kit, test_rev="a" * 40),
    }
    missing = _make_cf_world(tmp_path / "w_missing_file", kit)
    (missing.root / "cf-test-00000-of-00001.parquet").unlink()
    cases["file_missing"] = missing
    damaged = _make_cf_world(tmp_path / "w_damaged_file", kit)
    test_file = damaged.root / "cf-test-00000-of-00001.parquet"
    test_file.write_bytes(test_file.read_bytes() + b"damaged")
    cases["file_damaged"] = damaged
    for name, world in cases.items():
        out = tmp_path / f"run_{name}"
        rc = run_ocr2.main(["--manifest", str(world.manifest_path), "--policy", str(world.policy_path),
                            "--shards", "0", "--out-dir", str(out), "--mode", "admission"])
        assert rc in (2, 3), (name, rc)  # 3 = refused by the join policy, 2 = a pinned input could not be checked
        assert _nothing_written(out), (name, sorted(p.name for p in out.iterdir()))


def test_committed_cf_v3_amendment_manifest_and_policy_are_consistent():
    """The committed G10-4 amendment manifest and policy pass all schema, pin, and policy invariants."""
    manifest_path = HERE / "manifests" / "ocr2_source_manifest_v1_p1536_cf_v3.json"
    policy_path = HERE / "ocr2_policy_cf_v3.json"

    manifest, _, _ = si.load_manifest(manifest_path)
    policy, _ = join.load_policy(policy_path)
    join.check_manifest_policy(manifest, policy, "admission")

    cf_train = manifest["sources"]["open-r1/codeforces/train"]
    cf_test = manifest["sources"]["open-r1/codeforces/test"]
    assert cf_train["revision"] == CF_REV and cf_test["revision"] == CF_REV
    assert cf_train["protected"] is False and cf_test["protected"] is True
    assert cf_train["assembly"] == "codeforces" and cf_train["kind"] == "parquet"
    assert len(cf_train["files"]) == 11 and cf_train["total_rows"] == 9556
    assert cf_test["total_rows"] == 468
    assert "open-r1/codeforces/train" not in manifest.get("unavailable_sources", {})

    assert manifest["screening"]["fingerprints_version"] == "v3"
    assert manifest["screening"]["set_sha256"] == V3_SHA
    assert policy["pack"]["approved_fingerprint_set_sha256"] == [V3_SHA]
    assert policy["sources"]["open-r1/codeforces"]["revision"] == CF_REV
    assert policy["sources"]["open-r1/codeforces"]["training_approved"] is True
    assert policy["sources"]["open-r1/codeforces"]["require_protected_splits_indexed"] is True

    # The tool files are pinned at G9_COMMIT (run_ocr2.py refuses any other), so this checkout's newer files do
    # not count: Team 9 keeps changing them.
    assert manifest["screening"]["g9_commit"] == G9_COMMIT
    assert manifest["screening"]["tool_sha256"] == G9_TOOL_SHA256

    # If Team 9's fingerprints/v3 (#909) is present in this checkout, verify exact set_sha256 (v3 is frozen)
    v3_manifest = TEAMS / "09-evaluation" / "fingerprints" / "v3" / "MANIFEST.json"
    if v3_manifest.is_file():
        v3_meta = json.loads(v3_manifest.read_text(encoding="utf-8"))
        assert v3_meta["set_sha256"] == V3_SHA


def test_the_pinned_tool_hashes_are_those_of_team_9_at_the_pinned_commit():
    def at_commit(name):
        return subprocess.run(["git", "-C", str(HERE), "show", f"{G9_COMMIT}:teams/09-evaluation/decontam/{name}"],
                              capture_output=True, timeout=60)

    try:
        shown = {name: at_commit(name) for name in decontam_run.TOOL_FILES}
    except (OSError, subprocess.TimeoutExpired) as e:
        pytest.skip(f"git cannot be run here: {e}")
    if all(p.returncode != 0 for p in shown.values()):
        pytest.skip(f"commit {G9_COMMIT[:8]} cannot be read here (no git history)")
    assert all(p.returncode == 0 for p in shown.values()), {n: p.stderr for n, p in shown.items() if p.returncode}
    assert {n: hashlib.sha256(p.stdout).hexdigest() for n, p in shown.items()} == G9_TOOL_SHA256
