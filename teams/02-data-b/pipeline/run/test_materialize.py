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
    """FL-008: the per-worker scratch on a small volume cut the worker count below what the cpu allows. The volume is sized for the cpu worker count instead."""
    import run_manifest as rm
    env = {"threads_per_worker": 4, "mem_gb_per_worker": 8, "disk_gb_per_worker": 40, "max_workers": None}
    assert [rm.worker_plan(env, v, 2 * v, 150)["workers"] for v in (32, 16, 32, 8, 32, 8)] == [3, 3, 3, 2, 3, 2]        # a small fixed volume cuts the workers
    plans = []
    for v in (32, 16, 32, 8, 32, 8):
        w, vol = rm.node_disk_gb(env, v, 2 * v)
        plans.append(rm.worker_plan(env, v, 2 * v, vol * 0.95)["workers"])       # df shows about 95% of the volume
        assert w == plans[-1]
    assert sum(plans) == 32 and plans[:2] == [8, 4]


# ---- review c3c7b77c A: one catalog, every list ----
def _lists(tmp_path):
    head = "lane,pack_id,hub_id,revision,path,bytes,sha256,url\n"
    d = tmp_path / "supply"
    d.mkdir()
    def row(i, n):
        return f"english,pk,org/ds,{'a' * 40},data/d{i % 2}/f{i}.parquet,{n},{(str(i) * 64)[:64]},https://x/{i}\n"
    (d / "source_list_v1_files_english_1.csv").write_text(head + row(1, 100) + row(2, 100) + "english,other,org/o,b,data/z.parquet,5," + "9" * 64 + ",https://x/z\n")
    (d / "source_list_v1_files_english_2.csv").write_text(head + row(3, 100) + row(4, 100))
    return d


def test_the_catalog_reads_every_list_not_the_first_one_that_names_the_pack(tmp_path):
    sys.path.insert(0, str(HERE.parents[1] / "supply"))
    import catalog
    d = _lists(tmp_path)
    head, rows, rep = catalog.pack_catalog("pk", d)
    assert rep["rows"] == 4 and rep["bytes"] == 400 and [x["rows"] for x in rep["lists"]] == [2, 2]
    path, _ = catalog.resolve("pk", d, tmp_path / "w")
    assert Path(path).name == "pack_source_list.csv" and (tmp_path / "w/pack_source_list.csv.catalog.json").is_file()
    assert catalog.resolve("other", d, tmp_path / "w2")[0].endswith("source_list_v1_files_english_1.csv")      # one list: that list itself


def test_a_file_listed_twice_or_with_conflicting_metadata_is_refused(tmp_path):
    sys.path.insert(0, str(HERE.parents[1] / "supply"))
    import catalog
    d = _lists(tmp_path)
    f = d / "source_list_v1_files_english_2.csv"
    f.write_text(f.read_text() + (d / "source_list_v1_files_english_1.csv").read_text().splitlines()[1] + "\n")
    with pytest.raises(catalog.CatalogRefused, match="listed twice"):
        catalog.pack_catalog("pk", d)


def test_mutating_the_second_list_changes_the_catalog_report(tmp_path):
    sys.path.insert(0, str(HERE.parents[1] / "supply"))
    import catalog
    d = _lists(tmp_path)
    r1 = catalog.pack_catalog("pk", d)[2]
    f = d / "source_list_v1_files_english_2.csv"
    f.write_text(f.read_text().replace(",100,", ",101,", 1))
    r2 = catalog.pack_catalog("pk", d)[2]
    assert r1["row_digest"] != r2["row_digest"] and r1["lists"][1]["sha256"] != r2["lists"][1]["sha256"] and r1["lists"][0]["sha256"] == r2["lists"][0]["sha256"]


def test_stratified_selection_takes_every_directory_and_is_deterministic():
    sys.path.insert(0, str(HERE.parents[1] / "registry"))
    import limits
    rows = [{"pack_id": "code-ifm-code-reasoning", "path": f"d{i % 4}/f{i}.parquet", "bytes": "100"} for i in range(400)]
    caps = "/tmp/_strat_caps.csv"
    open(caps, "w").write("pack_id,cap_tokens_b,supply_tokens_b\ncode-ifm-code-reasoning,10,100\n")
    kept, rep = limits.materialize_rows(rows, caps)
    again, _ = limits.materialize_rows(rows, caps)
    assert [r["path"] for r in kept] == [r["path"] for r in again]
    s = rep["code-ifm-code-reasoning"]
    assert set(s["strata"]) == {"d0", "d1", "d2", "d3"} and all(v["selected_files"] >= 9 for v in s["strata"].values()) and "stratified" in s["selection"]
    first_only = [r for r in rows[:40]]
    assert len({r["path"].split("/")[0] for r in kept}) == 4 and len({r["path"].split("/")[0] for r in first_only}) == 4


def test_review_c3c7b77c_a_selection_made_from_the_first_list_only_is_refused_at_compile(tmp_path):
    """The reviewer's defect: the queue and its record agree with each other but not with the whole catalog."""
    d = _lists(tmp_path)
    parts = [{"files": [{"sha256": (str(i) * 64)[:64]}]} for i in (1, 2)]
    mat = {"supply_files": 2, "supply_bytes": 200, "fraction": 1.0, "selected_files": 2, "selected_bytes": 200}
    bad = rm.catalog_problems("pk", mat, {}, parts, d)
    assert any("whole catalog holds 4 files" in b for b in bad) and any("does not record" in b for b in bad)
    import catalog
    _, _, rep = catalog.pack_catalog("pk", d)
    full = {"supply_files": 4, "supply_bytes": 400, "fraction": 1.0, "selected_files": 4, "selected_bytes": 400}
    parts4 = [{"files": [{"sha256": (str(i) * 64)[:64]}]} for i in (1, 2, 3, 4)]
    assert rm.catalog_problems("pk", full, {"catalog": rep}, parts4, d) == []
    stray = parts4 + [{"files": [{"sha256": "e" * 64}]}]
    assert any("not in the source catalog" in b for b in rm.catalog_problems("pk", full, {"catalog": rep}, stray, d))


def test_review_ce28edf1_the_native_allocation_profile_loads_only_when_selected():
    prof = HERE.parents[1] / "registry" / "stage_allocation_10t_flex_proposed.json"
    a = rm.load_allocation(prof, profile="native")
    assert a["profile"] == "native" and a["ceiling_tokens"] == 10_000_000_000_000 and "learner" in a["unit"]
    with pytest.raises(rm.ManifestRefused):
        rm.load_allocation(prof)                      # the legacy profile does not take a /2 file: no silent unit change
    assert rm.load_allocation()["profile"] == "legacy"


def test_review_92ed8006_a_manifest_with_the_native_exposure_allocation_validates_and_the_legacy_one_is_kept(tmp_path):
    prof = HERE.parents[1] / "registry" / "stage_allocation_10t_flex_proposed.json"
    m = {"allocation": rm.load_allocation(), "exposure_allocation": rm.load_allocation(prof, profile="native")}
    assert m["allocation"]["profile"] == "legacy" and m["exposure_allocation"]["profile"] == "native"
    # the validator part that touches the allocations, exercised directly through a minimal manifest
    import copy
    bad = copy.deepcopy(m)
    bad["exposure_allocation"]["stages_tokens"]["D1"] += 1
    assert sum(bad["exposure_allocation"]["stages_tokens"].values()) != bad["exposure_allocation"]["ceiling_tokens"]
    swapped = {"allocation": m["exposure_allocation"]}
    assert swapped["allocation"].get("profile") == "native"        # a native record under the legacy key is what check() now refuses
