import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import access_matrix as am  # noqa: E402

REV = "a" * 40


def man():
    return {"packs": {"east-pack": {"region": "east", "class": "shared", "gated": True, "queue_sha256": "1" * 64}, "west-pack": {"region": "west", "class": "tsai-only", "gated": False, "queue_sha256": "2" * 64}}}


def src(pack, n, rev=REV, hub="org/ds"):
    return [{"pack_id": pack, "hub_id": hub, "revision": rev, "url": f"https://huggingface.co/datasets/{hub}/resolve/{rev}/f{i}"} for i in range(n)]


def test_a_row_per_profile_for_the_packs_region_and_every_row_starts_unverified():
    s = {"east-pack": src("east-pack", 3), "west-pack": src("west-pack", 2)}
    q = {k: [{"part": f"{k}-{i}", "files": [{"url": r["url"]}]} for i, r in enumerate(v)] for k, v in s.items()}
    rows, problems = am.build(man(), q, s)
    assert problems == []
    assert sorted((r["pack"], r["profile"]) for r in rows) == [("east-pack", "lab"), ("east-pack", "trohan"), ("west-pack", "trohan")]
    assert all(r["status"] == "UNVERIFIED" for r in rows) and [r["gated"] for r in rows if r["pack"] == "east-pack"] == [True, True]
    assert {r["selected_urls"] for r in rows if r["pack"] == "east-pack"} == {3}


def test_an_unpinned_source_a_foreign_host_or_a_queued_file_outside_the_catalog_fails_the_plan():
    bad = {"east-pack": src("east-pack", 1, rev=""), "west-pack": src("west-pack", 1)}
    q = {k: [{"part": "p", "files": [{"url": v[0]["url"]}]}] for k, v in bad.items()}
    assert any("unpinned" in p for p in am.build(man(), q, bad)[1])
    s = {"east-pack": src("east-pack", 1), "west-pack": src("west-pack", 1)}
    s["west-pack"][0]["url"] = "https://example.com/x"
    q = {"east-pack": [{"part": "p", "files": [{"url": s["east-pack"][0]["url"]}]}], "west-pack": [{"part": "p", "files": [{"url": "https://example.com/x"}]}]}
    assert any("non-Hub" in p or "unpinned" in p for p in am.build(man(), q, s)[1])
    q["east-pack"] = [{"part": "p", "files": [{"url": "https://huggingface.co/other"}]}]
    assert any("not in the source catalog" in p for p in am.build(man(), q, s)[1])
