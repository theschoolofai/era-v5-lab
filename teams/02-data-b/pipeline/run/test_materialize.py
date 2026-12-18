"""ROOT-001: a cap is a finite selection, recorded in the sealed admission and enforced when the run manifest is compiled."""
import csv
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "registry"))
import limits  # noqa: E402
import run_fixtures as fx  # noqa: E402
import run_manifest as rm  # noqa: E402


def caps(tmp_path, rows):
    p = tmp_path / "caps.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pack_id", "cap_tokens_b", "supply_tokens_b"])
        w.writeheader()
        w.writerows(rows)
    return p


def files(pack, n, size=100):
    return [{"pack_id": pack, "path": f"f{i:03d}.parquet", "bytes": str(size)} for i in range(n)]


def test_a_cap_below_the_supply_selects_a_proportional_prefix_in_list_order(tmp_path):
    rows = files("a", 100)
    kept, rep = limits.materialize_rows(rows, caps(tmp_path, [{"pack_id": "a", "cap_tokens_b": "38.0", "supply_tokens_b": "100.0"}]))
    assert [r["path"] for r in kept] == [f"f{i:03d}.parquet" for i in range(38)]
    r = rep["a"]
    assert r["selected_files"] == 38 and r["selected_bytes"] == 3800 and r["limit_bytes"] == 3800 and r["overshoot_bytes"] == 0 and r["fraction"] == 0.38 and r["supply_bytes"] == 10000


def test_a_cap_at_or_above_the_supply_selects_everything(tmp_path):
    kept, rep = limits.materialize_rows(files("a", 5), caps(tmp_path, [{"pack_id": "a", "cap_tokens_b": "9", "supply_tokens_b": "5"}]))
    assert len(kept) == 5 and rep["a"]["fraction"] == 1.0


def test_one_token_cap_does_not_admit_the_whole_source(tmp_path):
    """The reviewer's case: a one-token cap used to queue every file. Now it queues the one file that is the minimum unit, and says by how much that overshoots."""
    rows = files("a", 100, size=1000)
    kept, rep = limits.materialize_rows(rows, caps(tmp_path, [{"pack_id": "a", "cap_tokens_b": "0.000000001", "supply_tokens_b": "100"}]), max_overshoot_fraction=10**9)
    assert len(kept) == 1 and rep["a"]["overshoot_bytes"] > 900


def test_an_impossible_minimum_unit_is_refused_not_admitted(tmp_path):
    rows = files("a", 100, size=1000)
    with pytest.raises(limits.PackRefused, match="overshoot"):
        limits.materialize_rows(rows, caps(tmp_path, [{"pack_id": "a", "cap_tokens_b": "0.000000001", "supply_tokens_b": "100"}]))


def test_a_cap_without_supply_a_zero_cap_or_a_missing_row_is_refused(tmp_path):
    for row, why in (({"pack_id": "a", "cap_tokens_b": "5", "supply_tokens_b": ""}, "supply_tokens_b is missing"), ({"pack_id": "a", "cap_tokens_b": "0", "supply_tokens_b": "5"}, "nothing may be materialized"),
                     ({"pack_id": "b", "cap_tokens_b": "5", "supply_tokens_b": "5"}, "no row in the caps file")):
        with pytest.raises(limits.PackRefused, match=why):
            limits.materialize_rows(files("a", 3), caps(tmp_path, [row]))


def test_the_selection_is_deterministic(tmp_path):
    c = caps(tmp_path, [{"pack_id": "a", "cap_tokens_b": "3", "supply_tokens_b": "10"}])
    one = limits.materialize_rows(files("a", 20), c)
    two = limits.materialize_rows(files("a", 20), c)
    assert [r["path"] for r in one[0]] == [r["path"] for r in two[0]] and one[1] == two[1]


def test_the_run_manifest_refuses_a_pack_without_a_materialization_record(tmp_path):
    q, a, s = fx.sealed_pack("pk", materialize=False)
    b = fx.write_bundle(tmp_path / "e.tgz", {"pk": (q, a, s)})
    with pytest.raises(rm.ManifestRefused, match="no materialization record"):
        rm.compile_manifest("run1", _caps_pk(tmp_path), {"east": b, "west": fx.write_bundle(tmp_path / "w.tgz", {})}, _ids(), "a" * 40)


def _caps_pk(tmp_path):
    p = tmp_path / "caps_pk.csv"
    p.write_text("pack_id,queued,cap_tokens_b,supply_tokens_b\npk,yes,1.0,1.0\n")
    return p


def _ids():
    return {k: "b" * 64 for k in rm.IDENTITIES if k != "caps_sha256"}


def test_the_run_manifest_refuses_a_record_that_is_not_the_queue(tmp_path):
    q, a, s = fx.sealed_pack("pk")
    adm = json.loads(a)
    adm["inputs"]["materialization"]["pk"]["selected_files"] = 7              # a record that says 7 files, a queue of 2
    import admission
    adm["digest"] = admission.manifest_digest(adm)
    parts = [json.loads(l) for l in q.decode().splitlines()]
    for p in parts:
        p["admission"] = adm["digest"]
    q2 = "".join(json.dumps(p, sort_keys=True) + "\n" for p in parts).encode()
    b = fx.write_bundle(tmp_path / "e.tgz", {"pk": (q2, (json.dumps(adm, indent=1, sort_keys=True) + "\n").encode(), s)})
    with pytest.raises(rm.ManifestRefused, match="queue holds 2 source files"):
        rm.compile_manifest("run1", _caps_pk(tmp_path), {"east": b, "west": fx.write_bundle(tmp_path / "w.tgz", {})}, _ids(), "a" * 40)


def test_two_source_files_with_identical_content_count_as_two(tmp_path):
    q, a, s = fx.sealed_pack("pk", materialize=False)
    parts = [json.loads(l) for l in q.decode().splitlines()]
    parts[1]["files"][0]["sha256"] = parts[0]["files"][0]["sha256"]          # same bytes, other name and url
    mat = fx.materialization("pk", parts)
    assert mat["selected_files"] == 2 and rm.materialization_problems("pk", mat, parts) == []


def test_the_node_volume_follows_the_envelope_so_disk_does_not_cut_the_workers():
    """FL-008: 80 GB per worker on a 600 GB node gave 7 workers (42 over six nodes against 100 by cpu). The volume is sized for the cpu worker count instead."""
    import run_manifest as rm
    env = {"threads_per_worker": 8, "mem_gb_per_worker": 12, "disk_gb_per_worker": 80, "max_workers": None}
    assert [rm.worker_plan(env, v, 2 * v, 600)["workers"] for v in (192, 96, 192, 64, 192, 64)] == [7] * 6        # the reviewer's arithmetic with a 600 GB volume
    plans = []
    for v in (192, 96, 192, 64, 192, 64):
        w, vol = rm.node_disk_gb(env, v, 2 * v)
        plans.append(rm.worker_plan(env, v, 2 * v, vol * 0.95)["workers"])       # df shows about 95% of the volume
        assert w == plans[-1]
    assert sum(plans) == 100 and plans[:2] == [24, 12]
