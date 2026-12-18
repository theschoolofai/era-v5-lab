"""The aggregate release: exact pack equality, real acceptance records, and the all-stage root (review a91c74fc P0: the release checker accepted an extra pack, ok=false and no receipt hashes)."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finish_fetch as ff  # noqa: E402
import run_fixtures as fx  # noqa: E402
import run_manifest as rm  # noqa: E402

IDS = {"code_sha256": "1" * 64, "dictionary_sha256": "2" * 64, "dictionary_archive_sha256": "6" * 64, "encoder_sha256": "3" * 64, "byte_table_sha256": "4" * 64,
       "cleaner_sha256": "5" * 64, "requirements_sha256": "7" * 64}
STORE = {("east", "shared"): "s3://b/era-v5-lab/corpus-v1/run-1/corpus/shared", ("east", "tsai-only"): "s3://b/era-v5-lab/corpus-v1/run-1/corpus/private",
         ("west", "shared"): "s3://bw/era-v5-lab/corpus-v1/run-1/corpus/shared"}
PACKS = {"pack-a": ("east", "shared"), "pack-p": ("east", "tsai-only"), "pack-w": ("west", "shared")}


def build(tmp_path):
    sealed = {"pack-a": fx.sealed_pack("pack-a"), "pack-p": fx.sealed_pack("pack-p", worker="tsai-only"), "pack-w": fx.sealed_pack("pack-w")}
    e = fx.write_bundle(tmp_path / "control-east.tgz", {k: sealed[k] for k in ("pack-a", "pack-p")})
    w = fx.write_bundle(tmp_path / "control-west.tgz", {"pack-w": sealed["pack-w"]})
    caps = tmp_path / "caps.csv"
    caps.write_text("pack_id,queued\npack-a,yes\npack-p,yes\npack-w,yes\n")
    m = rm.compile_manifest("run-1", caps, {"east": e, "west": w}, IDS, "c" * 40)
    mp = tmp_path / "man.json"
    mp.write_text(json.dumps(m))
    queues = {}
    for k, (q, _, _) in sealed.items():
        queues[k] = tmp_path / f"{k}.queue.jsonl"
        queues[k].write_bytes(q)
    return m, mp, queues


def accept_all(tmp_path, m, mp, queues, skip=(), completion="s3_verified"):
    """Run the real accept for every pack, write the TSV results and the real store summaries."""
    receipts = tmp_path / "receipts"
    res_files = {}
    for (region, cls), store in STORE.items():
        rows = []
        for pack, (r, c) in PACKS.items():
            if (r, c) != (region, cls) or pack in skip:
                continue
            rdir, local = receipts / pack, tmp_path / "local" / pack
            (rdir / "finish").mkdir(parents=True)
            local.mkdir(parents=True)
            (rdir / "finish/finish_receipt.json").write_text(json.dumps({"status": "complete", "completion": completion, "config_sha256": "9" * 64, "code_sha256": "8" * 64}))
            objs = [{"key": f"out/{pid}/a1/s.bin", "bytes": 4, "sha256": hashlib.sha256(b"x").hexdigest(), "part": pid} for pid in m["packs"][pack]["part_ids"]]
            (local / "winning_plan.json").write_text(json.dumps({"objects": objs, "store": store, "region": region, "class": cls}))
            d = ff.accept(mp, pack, queues[pack], rdir, local, store, region, cls)
            rows.append((pack, "OK", d["completion"], hashlib.sha256((rdir / "ACCEPTED.json").read_bytes()).hexdigest()))
        tsv = tmp_path / f"r_{region}_{cls}.tsv"
        tsv.write_text("".join("\t".join(x) + "\n" for x in rows))
        out = tmp_path / f"s_{region}_{cls}.json"
        ff.summary(mp, region, cls, tsv, out, receipts)
        res_files[(region, cls)] = out
    return receipts, list(res_files.values())


def d3_and_post(tmp_path):
    return None, None


def test_every_pack_accepted_once_with_real_records_is_a_complete_pretraining_release(tmp_path):
    m, mp, queues = build(tmp_path)
    _, results = accept_all(tmp_path, m, mp, queues)
    res = ff.release(mp, results, tmp_path / "rel.json", scope="pretraining")
    assert res["complete"] and res["accepted"] == 3 and res["root"] and res["manifest_digest"] == m["digest"]


def test_the_reviewers_false_positive_extra_pack_ok_false_and_no_hashes_is_refused(tmp_path):
    m, mp, queues = build(tmp_path)
    result = {"manifest_digest": m["digest"], "run_id": "run-1", "ok": False, "production": True, "packs": {k: {"status": "OK", "completion": "s3_verified"} for k in [*m["packs"], "unexpected"]}}
    f = tmp_path / "res.json"
    f.write_text(json.dumps(result))
    res = ff.release(mp, [f], tmp_path / "rel.json", scope="pretraining")
    assert res["complete"] is False and any("not ok" in p for p in res["problems"]) and any("unexpected: not a pack of this manifest" in p for p in res["problems"])
    assert any("receipt" in p for p in res["problems"])


def test_a_missing_pack_or_a_local_only_completion_is_not_a_release(tmp_path):
    m, mp, queues = build(tmp_path)
    _, results = accept_all(tmp_path, m, mp, queues, skip=("pack-p",))
    res = ff.release(mp, results, tmp_path / "rel.json", scope="pretraining")
    assert not res["complete"] and any("pack-p" in p for p in res["problems"])


def test_an_acceptance_record_whose_receipt_was_tampered_after_the_fact_is_refused(tmp_path):
    m, mp, queues = build(tmp_path)
    receipts, results = accept_all(tmp_path, m, mp, queues)
    (receipts / "pack-a/finish/finish_receipt.json").write_text(json.dumps({"status": "complete", "completion": "s3_verified", "config_sha256": "0" * 64}))
    res = ff.release(mp, results, tmp_path / "rel.json", scope="pretraining")
    assert not res["complete"] and any("pack-a" in p and "finish/finish_receipt.json" in p for p in res["problems"])


def test_a_pack_in_the_wrong_region_or_store_is_refused(tmp_path):
    m, mp, queues = build(tmp_path)
    receipts, results = accept_all(tmp_path, m, mp, queues)
    acc = receipts / "pack-w/ACCEPTED.json"
    d = json.loads(acc.read_text())
    d["store"] = "s3://b/era-v5-lab/corpus-v1/run-1/corpus/private"
    acc.write_text(json.dumps(d))
    res = ff.release(mp, results, tmp_path / "rel.json", scope="pretraining")
    assert not res["complete"] and any("pack-w" in p for p in res["problems"])


def test_a_result_made_for_another_manifest_is_not_accepted(tmp_path):
    m, mp, queues = build(tmp_path)
    _, results = accept_all(tmp_path, m, mp, queues)
    other = dict(m, run_id="run-2")
    other["digest"] = rm.digest_of(other)
    (tmp_path / "man2.json").write_text(json.dumps(other))
    out = ff.release(tmp_path / "man2.json", results, tmp_path / "rel.json", scope="pretraining")
    assert not out["complete"] and any("another manifest" in p for p in out["problems"])


def test_a_global_release_needs_d3_and_the_post_receipt(tmp_path):
    m, mp, queues = build(tmp_path)
    _, results = accept_all(tmp_path, m, mp, queues)
    res = ff.release(mp, results, tmp_path / "rel.json")             # scope all is the default
    assert not res["complete"] and any(p.startswith("D3:") for p in res["problems"]) and any(p.startswith("post-training:") for p in res["problems"])
    post = tmp_path / "POST_RECEIPT.json"
    body = {"schema": "era-post-receipt/1", "complete": True}
    body["digest"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    post.write_text(json.dumps(body))
    res = ff.release(mp, results, tmp_path / "rel2.json", post=str(post))
    assert not res["complete"] and not any(p.startswith("post-training:") for p in res["problems"])


def test_accept_refuses_a_queue_that_is_not_the_manifests_and_a_local_only_receipt(tmp_path):
    m, mp, queues = build(tmp_path)
    rdir, local = tmp_path / "r", tmp_path / "l"
    (rdir / "finish").mkdir(parents=True)
    local.mkdir()
    (rdir / "finish/finish_receipt.json").write_text(json.dumps({"status": "complete", "completion": "local_only"}))
    (local / "winning_plan.json").write_text(json.dumps({"objects": [], "store": STORE[("east", "shared")]}))
    with pytest.raises(ff.FinishRefused, match="not the manifest's queue"):
        ff.accept(mp, "pack-a", queues["pack-w"], rdir, local, STORE[("east", "shared")], "east", "shared")
    with pytest.raises(ff.FinishRefused, match="finish receipt is refused"):
        ff.accept(mp, "pack-a", queues["pack-a"], rdir, local, STORE[("east", "shared")], "east", "shared")
