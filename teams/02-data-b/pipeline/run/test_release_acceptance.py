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
HERE = Path(__file__).resolve().parent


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


def write_finish_ids(rdir, m, **over):
    """What finish_pack.sh leaves in the receipts folder: the pins and config the finish used."""
    pins = {"script_commit": m["code_commit"], "dictionary_sha256": m["identities"]["dictionary_sha256"], "encoder_sha256": m["identities"]["encoder_sha256"]}
    pins.update({k: v for k, v in over.items() if k in pins})
    (rdir / "expect_pins.json").write_text(json.dumps(pins))
    (rdir / "finish.json").write_text(json.dumps({"shards": {"byte_table_sha256": over.get("byte_table_sha256", m["identities"]["byte_table_sha256"])}}))
    rp = rdir / "finish" / "finish_receipt.json"
    if rp.is_file():                          # the receipt hashed this very config file (finish_data_a.py: config_sha256 = sha256 of the --config file)
        r = json.loads(rp.read_text())
        r["config_sha256"] = hashlib.sha256((rdir / "finish.json").read_bytes()).hexdigest()
        rp.write_text(json.dumps(r))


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
            write_finish_ids(rdir, m)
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
    res = ff.release(mp, results, tmp_path / "rel.json", scope="pretraining", trusted_sha256=ff._sha(mp))
    assert res["complete"] and res["accepted"] == 3 and res["root"] and res["manifest_digest"] == m["digest"]


def test_the_reviewers_false_positive_extra_pack_ok_false_and_no_hashes_is_refused(tmp_path):
    m, mp, queues = build(tmp_path)
    result = {"manifest_digest": m["digest"], "run_id": "run-1", "ok": False, "production": True, "packs": {k: {"status": "OK", "completion": "s3_verified"} for k in [*m["packs"], "unexpected"]}}
    f = tmp_path / "res.json"
    f.write_text(json.dumps(result))
    res = ff.release(mp, [f], tmp_path / "rel.json", scope="pretraining", trusted_sha256=ff._sha(mp))
    assert res["complete"] is False and any("not ok" in p for p in res["problems"]) and any("unexpected: not a pack of this manifest" in p for p in res["problems"])
    assert any("receipt" in p for p in res["problems"])


def test_a_missing_pack_or_a_local_only_completion_is_not_a_release(tmp_path):
    m, mp, queues = build(tmp_path)
    _, results = accept_all(tmp_path, m, mp, queues, skip=("pack-p",))
    res = ff.release(mp, results, tmp_path / "rel.json", scope="pretraining", trusted_sha256=ff._sha(mp))
    assert not res["complete"] and any("pack-p" in p for p in res["problems"])


def test_an_acceptance_record_whose_receipt_was_tampered_after_the_fact_is_refused(tmp_path):
    m, mp, queues = build(tmp_path)
    receipts, results = accept_all(tmp_path, m, mp, queues)
    (receipts / "pack-a/finish/finish_receipt.json").write_text(json.dumps({"status": "complete", "completion": "s3_verified", "config_sha256": "0" * 64}))
    res = ff.release(mp, results, tmp_path / "rel.json", scope="pretraining", trusted_sha256=ff._sha(mp))
    assert not res["complete"] and any("pack-a" in p and "finish/finish_receipt.json" in p for p in res["problems"])


def test_a_pack_in_the_wrong_region_or_store_is_refused(tmp_path):
    m, mp, queues = build(tmp_path)
    receipts, results = accept_all(tmp_path, m, mp, queues)
    acc = receipts / "pack-w/ACCEPTED.json"
    d = json.loads(acc.read_text())
    d["store"] = "s3://b/era-v5-lab/corpus-v1/run-1/corpus/private"
    acc.write_text(json.dumps(d))
    res = ff.release(mp, results, tmp_path / "rel.json", scope="pretraining", trusted_sha256=ff._sha(mp))
    assert not res["complete"] and any("pack-w" in p for p in res["problems"])


def test_a_result_made_for_another_manifest_is_not_accepted(tmp_path):
    m, mp, queues = build(tmp_path)
    _, results = accept_all(tmp_path, m, mp, queues)
    other = dict(m, run_id="run-2")
    other["digest"] = rm.digest_of(other)
    (tmp_path / "man2.json").write_text(json.dumps(other))
    out = ff.release(tmp_path / "man2.json", results, tmp_path / "rel.json", scope="pretraining")
    assert not out["complete"] and any("another manifest" in p for p in out["problems"])


def _post(tmp_path, run_id, **kw):
    sys.path.insert(0, str(HERE.parents[2] / "10-post-training" / "sft"))
    import post_plan
    body = {"schema": "era-post-receipt/1", "mode": "production", "run_id": run_id, "plan_sha256": "1" * 64, "gaps": [], "complete": True,
            "sets": {"s1": {"status": "COMPLETE", "stage": "sft", "evidence": {"fingerprint": "f"}, "publication": {"remote": "s3://x", "verified": True}}}, **kw}
    body["digest"] = post_plan.receipt_digest(body)
    f = tmp_path / "POST_RECEIPT.json"
    f.write_text(json.dumps(body))
    return f


def test_a_global_release_needs_d3_and_the_post_receipt(tmp_path):
    m, mp, queues = build(tmp_path)
    _, results = accept_all(tmp_path, m, mp, queues)
    res = ff.release(mp, results, tmp_path / "rel.json", trusted_sha256=ff._sha(mp))             # scope all is the default
    assert not res["complete"] and any(p.startswith("D3:") for p in res["problems"]) and any(p.startswith("post-training:") for p in res["problems"])
    plan = tmp_path / "pp.json"
    plan.write_text(json.dumps({"sets": [{"id": "s1", "stage": "sft"}]}))
    post = _post(tmp_path, m["run_id"], plan_sha256=ff._sha(plan))
    res = ff.release(mp, results, tmp_path / "rel2.json", post=str(post), post_plan=str(plan), trusted_post_plan_sha256=ff._sha(plan), trusted_sha256=ff._sha(mp))
    assert not res["complete"] and not any(p.startswith("post-training:") for p in res["problems"])


def test_review_c3c7b77c_a_post_receipt_of_another_run_a_forged_digest_or_a_rehearsal_is_refused(tmp_path):
    m, mp, queues = build(tmp_path)
    _, results = accept_all(tmp_path, m, mp, queues)
    for post, why in ((_post(tmp_path, "other-run"), "run"), (_post(tmp_path, m["run_id"], mode="rehearsal"), "rehearsal"), (_post(tmp_path, m["run_id"], gaps=["s1: not published"]), "complete")):
        res = ff.release(mp, results, tmp_path / "r.json", post=str(post), trusted_sha256=ff._sha(mp))
        assert any(p.startswith("post-training:") for p in res["problems"]), why
    forged = _post(tmp_path, m["run_id"])
    d = json.loads(forged.read_text())
    d["digest"] = "0" * 64
    forged.write_text(json.dumps(d))
    res = ff.release(mp, results, tmp_path / "r.json", post=str(forged), trusted_sha256=ff._sha(mp))
    assert any("digest does not match" in p for p in res["problems"])


def test_review_c3c7b77c_zeroed_pack_receipt_hashes_and_a_missing_receipts_locator_are_refused(tmp_path):
    for remove in (False, True):
        m, mp, queues = build(tmp_path / str(remove) if (tmp_path / str(remove)).mkdir() is None else tmp_path)
        _, results = accept_all(tmp_path / str(remove), m, mp, queues)
        for r in results:
            doc = json.loads(Path(r).read_text())
            for v in doc["packs"].values():
                v["receipt_sha256"] = "0" * 64
            if remove:
                doc["receipts"] = None
            Path(r).write_text(json.dumps(doc))
        res = ff.release(mp, results, tmp_path / "r.json", scope="pretraining", trusted_sha256=ff._sha(mp))
        assert not res["complete"] and res["problems"]


def test_review_c3c7b77c_a_production_release_needs_the_trusted_manifest_hash(tmp_path):
    m, mp, queues = build(tmp_path)
    _, results = accept_all(tmp_path, m, mp, queues)
    assert not ff.release(mp, results, tmp_path / "r.json", scope="pretraining")["complete"]
    assert not ff.release(mp, results, tmp_path / "r.json", scope="pretraining", trusted_sha256="a" * 64)["complete"]


def test_review_c3c7b77c_an_empty_d3_selection_is_refused_with_or_without_a_budget_and_a_text_disposition(tmp_path):
    import d3_select as d
    cat = tmp_path / "cat.json"
    cat.write_text('{"objects":[]}')
    for kw in ({}, dict(budget_tokens=150000000000), dict(budget_tokens=150000000000, shortfall_disposition="x")):
        with pytest.raises(d.SelectionRefused):
            d.select(cat, tmp_path, tmp_path / f"o{len(kw)}", 8192, dictionary_sha256="f" * 64, **kw)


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


def test_review_ce28edf1_a_production_release_needs_the_frozen_post_plan_and_every_set_published(tmp_path):
    m, mp, queues = build(tmp_path)
    _, results = accept_all(tmp_path, m, mp, queues)
    plan = tmp_path / "post_plan.json"
    plan.write_text(json.dumps({"sets": [{"id": "s1", "stage": "sft"}]}))
    post = _post(tmp_path, m["run_id"], plan_sha256=ff._sha(plan))
    kw = dict(post=str(post), trusted_sha256=ff._sha(mp))
    assert any("frozen post plan" in p for p in ff.release(mp, results, tmp_path / "a.json", **kw)["problems"])
    assert not any(p.startswith("post-training:") for p in ff.release(mp, results, tmp_path / "b.json", post_plan=str(plan), trusted_post_plan_sha256=ff._sha(plan), **kw)["problems"])
    plan.write_text(json.dumps({"sets": [{"id": "s1", "stage": "sft"}, {"id": "s2", "stage": "rl"}]}))                # a plan with a set the receipt lacks
    post = _post(tmp_path, m["run_id"], plan_sha256=ff._sha(plan))
    assert any("not for the frozen post plan" in p for p in ff.release(mp, results, tmp_path / "c.json", post=str(post), post_plan=str(plan), trusted_post_plan_sha256=ff._sha(plan), trusted_sha256=ff._sha(mp))["problems"])
    unpub = _post(tmp_path, m["run_id"], plan_sha256=ff._sha(plan), sets={"s1": {"status": "COMPLETE", "stage": "rl", "evidence": {"x": 1}, "publication": None}, "s2": {"status": "COMPLETE", "stage": "rl", "evidence": {"x": 1}, "publication": None}})
    assert any("post-training" in p for p in ff.release(mp, results, tmp_path / "d.json", post=str(unpub), post_plan=str(plan), trusted_post_plan_sha256=ff._sha(plan), trusted_sha256=ff._sha(mp))["problems"])


def test_review_92ed8006_the_manifest_validator_takes_the_native_exposure_allocation_and_refuses_it_in_the_legacy_slot(tmp_path):
    m, mp, _ = build(tmp_path)
    prof = HERE.parents[1] / "registry" / "stage_allocation_10t_flex_proposed.json"
    native = rm.load_allocation(prof, profile="native")
    ok = dict(m, exposure_allocation=native)
    ok["digest"] = rm.digest_of(ok)
    (tmp_path / "ok.json").write_text(json.dumps(ok))
    assert rm.load(tmp_path / "ok.json")["exposure_allocation"]["profile"] == "native"        # no KeyError: 'stages_t'
    bad = dict(m, allocation=native)
    bad["digest"] = rm.digest_of(bad)
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    with pytest.raises(rm.ManifestRefused, match="legacy"):
        rm.load(tmp_path / "bad.json")
    skew = dict(m, exposure_allocation=dict(native, ceiling_tokens=native["ceiling_tokens"] + 1))
    skew["digest"] = rm.digest_of(skew)
    (tmp_path / "skew.json").write_text(json.dumps(skew))
    with pytest.raises(rm.ManifestRefused, match="exposure allocation"):
        rm.load(tmp_path / "skew.json")


def test_review_a5f5dc8f_an_unpublished_sft_set_cannot_be_reclassified_as_d3_to_escape_publication(tmp_path):
    m, mp, queues = build(tmp_path)
    _, results = accept_all(tmp_path, m, mp, queues)
    plan = tmp_path / "post_plan.json"
    plan.write_text(json.dumps({"sets": [{"id": "s1", "stage": "sft"}]}))
    lie = _post(tmp_path, m["run_id"], plan_sha256=ff._sha(plan), sets={"s1": {"status": "COMPLETE", "stage": "d3", "evidence": {"x": 1}, "publication": None}})        # SFT relabelled d3, no publication
    probs = ff.release(mp, results, tmp_path / "e.json", post=str(lie), post_plan=str(plan), trusted_post_plan_sha256=ff._sha(plan), trusted_sha256=ff._sha(mp))["problems"]
    assert any("receipt stage differs from frozen plan" in p for p in probs)


def test_review_0dbd759c_a_winner_committed_by_a_fenced_attempt_after_its_fence_is_refused_and_an_earlier_one_is_kept():
    fences = {"node-1": {"attempt": "r-node-1-r1", "history": [{"attempt": "r-node-1", "fenced_at": 1000.0}]}}
    markers = {"p1": {"attempt_token": "r-node-1", "at": 900.0}, "p2": {"attempt_token": "r-node-1", "at": 1100.0}, "p3": {"attempt_token": "r-node-1-r1", "at": 1200.0}, "p4": {"at": 1300.0}}
    problems = ff.check_fenced_winners(markers, fences)
    assert len(problems) == 1 and problems[0].startswith("p2:")                                   # before the fence: kept; after: refused; the current attempt and a controller-less marker: not judged
    assert ff.check_fenced_winners(markers, None) == []


def test_review_00acfbc6_the_workers_utc_text_and_a_same_second_commit_are_judged_and_fences_load_from_the_store(tmp_path):
    fences = {"node-1": {"attempt": "n1-r1", "history": [{"attempt": "n1", "fenced_at": 1797614837.4}]}}
    t = lambda e: __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime(e))
    m = {"early": {"attempt_token": "n1", "at": t(1797614830)}, "same_second": {"attempt_token": "n1", "at": t(1797614837)}, "late": {"attempt_token": "n1", "at": t(1797614927)},
         "late_number": {"attempt_token": "n1", "at": 1797614927}, "no_time": {"attempt_token": "n1"}, "garbage": {"attempt_token": "n1", "at": "yesterday"}, "current": {"attempt_token": "n1-r1", "at": t(1797614999)}}
    bad = {p.split(":")[0] for p in ff.check_fenced_winners(m, fences)}
    assert bad == {"same_second", "late", "late_number", "no_time", "garbage"}                         # early and the current attempt stay
    with pytest.raises(ff.FinishRefused, match="no readable time"):
        ff.check_fenced_winners(m, {"s": {"attempt": "x", "history": [{"attempt": "n1", "fenced_at": "soon"}]}})


def test_review_00acfbc6_plan_loads_the_fence_records_itself_so_the_default_does_not_disable_the_check(tmp_path):
    import json
    import stream_v1
    store = stream_v1.LocalStore(tmp_path / "s")
    store.put_json("_fleet/fence/node-0.json", {"attempt": "n0-r1", "generation": 1, "history": [{"attempt": "n0", "fenced_at": 1000.0}]})
    assert ff.load_fences(store)["node-0"]["attempt"] == "n0-r1"
    store.put_json("_fleet/fence/bad.json", {"attempt": 5})
    with pytest.raises(ff.FinishRefused, match="malformed"):
        ff.load_fences(store)


def test_review_5987996a_a_managed_run_fails_closed_on_missing_records_unknown_attempts_and_missing_tokens():
    fences = {"node-0": {"attempt": "n0-r1", "history": [{"attempt": "n0", "fenced_at": 2000.0}]}}
    good = {"p1": {"attempt_token": "n0-r1", "at": 3000.0}, "p2": {"attempt_token": "n0", "at": 1500.0}}
    assert ff.check_fenced_winners(good, fences, ["node-0"], {"p1": 3000.0, "p2": 1500.0}) == []
    assert "no modification time" in ff.check_fenced_winners(good, fences, ["node-0"])[0]                 # a managed run without the store's own times does not guess
    bad = ff.check_fenced_winners({"u": {"attempt_token": "stranger", "at": 1.0}, "n": {"at": 1.0}}, fences, ["node-0"])
    assert len(bad) == 2 and all("refused" in b for b in bad)
    with pytest.raises(ff.FinishRefused, match="missing"):
        ff.check_fenced_winners(good, fences, ["node-0", "node-1"])                                          # an expected slot has no record
    with pytest.raises(ff.FinishRefused, match="missing"):
        ff.check_fenced_winners(good, {}, ["node-0"])                                                         # an empty listing is not 'no controller' in a managed run
    assert ff.check_fenced_winners({"x": {"at": 1.0}}, {}, None) == []                                       # a controller-free fixture stays explicit


def test_review_6132d658_an_unexpected_slot_record_a_foreign_slot_name_and_a_shared_token_refuse_in_a_managed_run():
    f = {"node-0": {"attempt": "n0-r1", "slot": "node-0", "history": [{"attempt": "n0", "fenced_at": 2000.0}]}}
    w = {"p": {"attempt_token": "n0-r1", "at": 3000.0}}
    assert ff.check_fenced_winners(w, f, ["node-0"]) == []
    extra = dict(f, **{"node-9": {"attempt": "n9", "slot": "node-9", "history": []}})
    assert "unexpected slot" in ff.check_fenced_winners({"p": {"attempt_token": "n9", "at": 1.0}}, extra, ["node-0"])[0]     # authorized only by an unexpected slot
    with pytest.raises(ff.FinishRefused, match="belongs to slot"):
        ff.check_fenced_winners(w, {"node-0": dict(f["node-0"], slot="node-5")}, ["node-0"])
    with pytest.raises(ff.FinishRefused, match="claimed by two slots"):
        ff.check_fenced_winners(w, {"node-0": f["node-0"], "node-1": {"attempt": "n0", "slot": "node-1", "history": []}}, ["node-0", "node-1"])
    with pytest.raises(ff.FinishRefused, match="its own current attempt"):
        ff.check_fenced_winners(w, {"node-0": {"attempt": "a", "slot": "node-0", "history": [{"attempt": "a", "fenced_at": 1.0}]}}, ["node-0"])


def _store_with(tmp_path, markers, fence):
    import stream_v1
    st = stream_v1.LocalStore(tmp_path / "s")
    for pid, m in markers.items():
        st.put_json(f"done/{pid}.json", m)
    st.put_json("_fleet/fence/node-0.json", fence)
    return st


def test_review_a571a961_the_stores_own_clock_decides_not_the_workers_text_time(tmp_path):
    import os
    import time
    now = time.time()
    fence = {"attempt": "n0-r1", "slot": "node-0", "generation": 1, "history": [{"attempt": "n0", "fenced_at": now - 100}]}
    markers = {"early": {"attempt_token": "n0", "at": "2099-01-01T00:00:00Z"},                      # the worker's text time LIES (far future) but the store stored it before the fence
               "late": {"attempt_token": "n0", "at": "2000-01-01T00:00:00Z"},                       # the text time says long ago, the store stored it after the fence
               "ambiguous": {"attempt_token": "n0", "at": "2000-01-01T00:00:00Z"}, "current": {"attempt_token": "n0-r1", "at": "x"}}
    st = _store_with(tmp_path, markers, fence)
    for pid, delta in (("early", -500), ("late", +50), ("ambiguous", -3), ("current", +10)):
        os.utime(st._p(f"done/{pid}.json"), (now + delta - 100 + 100, now - 100 + delta))                 # mtime = fence time + delta
    bad = {p.split(":")[0] for p in ff.check_fenced_winners({k: st.get_json(f"done/{k}.json") for k in markers}, {"node-0": fence}, ["node-0"], ff._server_times(st))}
    assert bad == {"late", "ambiguous"}                                                               # early kept; late and within-10-seconds refused; the current attempt is never judged


def test_review_a571a961_a_stale_winner_is_quarantined_with_evidence_and_its_part_becomes_pending_again(tmp_path):
    import os
    import time
    now = time.time()
    fence = {"attempt": "n0-r1", "slot": "node-0", "generation": 1, "history": [{"attempt": "n0", "fenced_at": now - 100}]}
    st = _store_with(tmp_path, {"p1": {"attempt_token": "n0"}, "p2": {"attempt_token": "n0"}}, fence)
    os.utime(st._p("done/p1.json"), (now - 500, now - 500))
    os.utime(st._p("done/p2.json"), (now, now))
    q = [{"part": "p1"}, {"part": "p2"}]
    with pytest.raises(ff.FinishRefused, match="evidence"):
        ff.requeue_stale(st, q, "short", expected_slots=["node-0"])
    ev = "the controller fence history shows n0 was fenced 100 s before p2 was stored"
    assert list(ff.requeue_stale(st, q, ev, expected_slots=["node-0"])) == ["p2"] and st.exists("done/p2.json")      # a dry run writes nothing
    done = ff.requeue_stale(st, q, ev, expected_slots=["node-0"], apply=True)
    assert list(done) == ["p2"] and not st.exists("done/p2.json") and st.exists("done/p1.json")                      # the valid earlier winner stays
    quarantined = [n for n in st.names("quarantine/done/")]
    assert len(quarantined) == 1 and st.get_json("quarantine/done/" + quarantined[0])["evidence"] == ev


def test_review_a571a961_the_whole_handover_pause_old_put_finish_requeue_and_one_accepted_winner(tmp_path):
    """Pause before put, advance the generation, the old worker's late put, finish refuses, requeue, the current attempt commits one valid winner."""
    import os
    import time
    import stream_v1
    st = stream_v1.LocalStore(tmp_path / "s")
    now = time.time()
    OUT_OLD = [{"key": "out/p1/a-old/f.bin", "bytes": 1, "sha256": "a" * 64}]
    OUT_NEW = [{"key": "out/p1/a-new/f.bin", "bytes": 1, "sha256": "b" * 64}]
    st.put_json("_fleet/fence/node-0.json", {"attempt": "n0", "slot": "node-0", "generation": 0, "history": []})
    seen = stream_v1.check_attempt_fence(st, {"ERA_FENCE_SLOT": "node-0", "ERA_ATTEMPT": "n0"})              # the old worker authorizes, then PAUSES
    assert seen["generation"] == 0
    st.put_json("_fleet/fence/node-0.json", {"attempt": "n0-r1", "slot": "node-0", "generation": 1, "history": [{"attempt": "n0", "fenced_at": now - 60}]})
    assert st.put_json_if_absent("done/p1.json", {"part": "p1", "attempt": "a-old", "attempt_token": "n0", "fence_generation": seen["generation"], "outputs": OUT_OLD})   # its late put wins the conditional key
    os.utime(st._p("done/p1.json"), (now - 20, now - 20))                                                      # stored by the STORE 40 s after the fence
    assert not st.put_json_if_absent("done/p1.json", {"part": "p1", "attempt": "a-new", "attempt_token": "n0-r1", "outputs": OUT_NEW})                   # the stale marker blocks the part
    with pytest.raises(ff.FinishRefused, match="fenced attempt"):
        ff.plan(st, [{"part": "p1"}], tmp_path / "local", expected_slots=["node-0"])                          # finish refuses it
    ff.requeue_stale(st, [{"part": "p1"}], "the late marker of n0 was stored 40 s after its fence by the store clock", expected_slots=["node-0"], apply=True)
    assert st.put_json_if_absent("done/p1.json", {"part": "p1", "attempt": "a-new", "attempt_token": "n0-r1", "outputs": OUT_NEW})                      # the current attempt now commits
    assert ff.check_fenced_winners({"p1": st.get_json("done/p1.json")}, ff.load_fences(st), ["node-0"], ff._server_times(st)) == []


def test_review_80786c22_r5_requeue_lists_once_deletes_only_the_version_it_quarantined_and_repairs_are_exclusive(tmp_path):
    import os
    import time
    import stream_v1
    st = stream_v1.LocalStore(tmp_path / "s")
    now = time.time()
    st.put_json("_fleet/fence/node-0.json", {"attempt": "n0-r1", "slot": "node-0", "generation": 1, "history": [{"attempt": "n0", "fenced_at": now - 100}]})
    for k in range(6):
        st.put_json(f"done/p{k}.json", {"attempt_token": "n0", "attempt": "a"})
        os.utime(st._p(f"done/p{k}.json"), (now, now))
    calls = []
    real_names = st.names
    st.names = lambda prefix: (calls.append(prefix), real_names(prefix))[1]
    q = [{"part": f"p{k}"} for k in range(6)]
    ev = "the controller fence history shows n0 was fenced 100 s before these were stored"
    ff.requeue_stale(st, q, ev, expected_slots=["node-0"])
    assert calls.count("done/") == 1                                                                         # one directory listing for the whole queue, not one per part
    real_del = st.delete_if_etag

    def racing(key, etag):                                                                                   # a current worker replaces p3 between the quarantine copy and the delete
        if key.endswith("p3.json"):
            st.put_json("done/p3.json", {"attempt_token": "n0-r1", "attempt": "new"})
        return real_del(key, etag)
    st.delete_if_etag = racing
    out = ff.requeue_stale(st, q, ev, expected_slots=["node-0"], apply=True)
    assert "changed during repair" in out["p3"] and st.get_json("done/p3.json")["attempt"] == "new"          # the new winner survived
    assert not st.exists("done/p0.json") and not st.exists("quarantine/_repair.lock.json")
    st.put_json("quarantine/_repair.lock.json", {"held": True})
    with pytest.raises(ff.FinishRefused, match="another repair"):
        ff.requeue_stale(st, q, ev, expected_slots=["node-0"], apply=True)


def test_team1_review_oversized_rows_are_added_up_across_parts_in_the_acceptance_and_the_summary(tmp_path):
    m, mp, queues = build(tmp_path)
    receipts = tmp_path / "receipts"
    store = STORE[("east", "shared")]
    pack = "pack-a"
    rdir, local = receipts / pack, tmp_path / "local" / pack
    (rdir / "finish").mkdir(parents=True)
    local.mkdir(parents=True)
    (rdir / "finish/finish_receipt.json").write_text(json.dumps({"status": "complete", "completion": "s3_verified", "config_sha256": "9" * 64, "code_sha256": "8" * 64}))
    objs = []
    for k, pid in enumerate(m["packs"][pack]["part_ids"]):
        objs.append({"key": f"out/{pid}/a1/s.bin", "bytes": 4, "sha256": hashlib.sha256(b"x").hexdigest(), "part": pid})
        claim = {"schema": "part-claim-v1", "oversized_rows": 2 + k}
        (local / "out" / pid / "a1").mkdir(parents=True)
        (local / "out" / pid / "a1" / "claim.json").write_text(json.dumps(claim))
        objs.append({"key": f"out/{pid}/a1/claim.json", "bytes": 4, "sha256": hashlib.sha256(b"x").hexdigest(), "part": pid})
    (local / "winning_plan.json").write_text(json.dumps({"objects": objs, "store": store, "region": "east", "class": "shared"}))
    write_finish_ids(rdir, m)
    d = ff.accept(mp, pack, queues[pack], rdir, local, store, "east", "shared")
    n = len(m["packs"][pack]["part_ids"])
    assert d["oversized_rows"] == sum(2 + k for k in range(n)) and d["claims_read"] == n
    tsv = tmp_path / "r.tsv"
    tsv.write_text(f"{pack}\tOK\ts3_verified\t{hashlib.sha256((rdir / 'ACCEPTED.json').read_bytes()).hexdigest()}\n")
    res = ff.summary(mp, "east", "shared", tsv, tmp_path / "s.json", receipts)
    assert res["oversized_rows_total"] == d["oversized_rows"] and res["packs_with_oversized_counts"] == 1
    # a pack whose winners carry no claim file reports null, never a silent zero
    rdir2, local2 = receipts / "x", tmp_path / "local" / "x"
    (rdir2 / "finish").mkdir(parents=True)
    local2.mkdir(parents=True)
    (rdir2 / "finish/finish_receipt.json").write_text(json.dumps({"status": "complete", "completion": "s3_verified", "config_sha256": "9" * 64, "code_sha256": "8" * 64}))
    objs2 = [{"key": f"out/{pid}/a1/s.bin", "bytes": 4, "sha256": hashlib.sha256(b"x").hexdigest(), "part": pid} for pid in m["packs"][pack]["part_ids"]]
    (local2 / "winning_plan.json").write_text(json.dumps({"objects": objs2, "store": store, "region": "east", "class": "shared"}))
    write_finish_ids(rdir2, m)
    assert ff.accept(mp, pack, queues[pack], rdir2, local2, store, "east", "shared")["oversized_rows"] is None


def test_data_a_review_a_finish_under_changed_pins_is_refused_and_the_record_binds_the_identities(tmp_path):
    m, mp, queues = build(tmp_path)
    store = STORE[("east", "shared")]
    objs = lambda pid: [{"key": f"out/{pid}/a1/s.bin", "bytes": 4, "sha256": hashlib.sha256(b"x").hexdigest(), "part": pid}]
    for name, over in (("commit", {"script_commit": "d" * 40}), ("dictionary", {"dictionary_sha256": "9" * 64}), ("encoder", {"encoder_sha256": "9" * 64}), ("bytetable", {"byte_table_sha256": "9" * 64})):
        rdir, local = tmp_path / name / "r", tmp_path / name / "l"
        (rdir / "finish").mkdir(parents=True)
        local.mkdir(parents=True)
        (rdir / "finish/finish_receipt.json").write_text(json.dumps({"status": "complete", "completion": "s3_verified", "config_sha256": "9" * 64, "code_sha256": "8" * 64}))
        (local / "winning_plan.json").write_text(json.dumps({"objects": [o for pid in m["packs"]["pack-a"]["part_ids"] for o in objs(pid)], "store": store, "region": "east", "class": "shared"}))
        write_finish_ids(rdir, m, **over)
        with pytest.raises(ff.FinishRefused, match="finish identity"):
            ff.accept(mp, "pack-a", queues["pack-a"], rdir, local, store, "east", "shared")
    rdir = tmp_path / "none" / "r"
    (rdir / "finish").mkdir(parents=True)
    (rdir / "finish/finish_receipt.json").write_text(json.dumps({"status": "complete", "completion": "s3_verified"}))
    (tmp_path / "none" / "l").mkdir()
    (tmp_path / "none" / "l" / "winning_plan.json").write_text(json.dumps({"objects": [o for pid in m["packs"]["pack-a"]["part_ids"] for o in objs(pid)], "store": store}))
    with pytest.raises(ff.FinishRefused, match="missing or unreadable"):
        ff.accept(mp, "pack-a", queues["pack-a"], rdir, tmp_path / "none" / "l", store, "east", "shared")
    # a record made under the right pins, then edited to other identities, no longer checks
    receipts, _ = accept_all(tmp_path / "ok", m, mp, queues)
    ap = receipts / "pack-a" / "ACCEPTED.json"
    doc = json.loads(ap.read_text())
    assert ff.check_accepted(ap, m, "pack-a") == []
    doc["finish_identities"]["dictionary_sha256"] = "9" * 64
    ap.write_text(json.dumps(doc))
    assert any("finish identities" in x for x in ff.check_accepted(ap, m, "pack-a"))


def test_data_a_review_the_verify_sample_must_be_the_manifests_sample(tmp_path):
    m, mp, queues = build(tmp_path)
    good = tmp_path / "sample.json"
    bad = tmp_path / "swapped.json"
    fx_sample = fx.sealed_pack("pack-a")[2]
    good.write_bytes(fx_sample)
    bad.write_bytes(fx_sample + b" ")
    run = lambda sample: rm.main(["queue-ok", "--manifest", str(mp), "--pack", "pack-a", "--queue", str(queues["pack-a"]), "--sample", str(sample)])
    assert run(good) == 0 and run(bad) == 1


def test_data_a_review_the_post_plan_must_be_the_trusted_one_not_just_self_consistent(tmp_path):
    m, mp, queues = build(tmp_path)
    _, results = accept_all(tmp_path, m, mp, queues)
    plan = tmp_path / "post_plan.json"
    plan.write_text(json.dumps({"sets": [{"id": "s1", "stage": "sft"}]}))
    post = _post(tmp_path, m["run_id"], plan_sha256=ff._sha(plan))
    other = tmp_path / "other_plan.json"                                           # a different plan with a matching receipt for it
    other.write_text(json.dumps({"sets": [{"id": "s1", "stage": "sft"}], "note": "substituted"}))
    post2 = _post(tmp_path, m["run_id"], plan_sha256=ff._sha(other))
    probs = ff.release(mp, results, tmp_path / "x.json", post=str(post2), post_plan=str(other), trusted_post_plan_sha256=ff._sha(plan), trusted_sha256=ff._sha(mp))["problems"]
    assert any("not the trusted one" in p for p in probs)
    probs = ff.release(mp, results, tmp_path / "y.json", post=str(post), post_plan=str(plan), trusted_sha256=ff._sha(mp))["problems"]
    assert any("not the trusted one" in p for p in probs)


def test_data_b_review_a_requeue_over_an_unexpected_slot_record_refuses_instead_of_reporting_nothing_stale(tmp_path):
    st = ff.stream_v1.LocalStore(tmp_path / "s")
    st.put_json("_fleet/fence/node-0.json", {"attempt": "n0", "slot": "node-0", "generation": 0, "history": []})
    st.put_json("_fleet/fence/node-9.json", {"attempt": "n9", "slot": "node-9", "generation": 0, "history": []})
    q = tmp_path / "q.jsonl"
    q.write_text(json.dumps({"part": "p1"}) + "\n")
    with pytest.raises(ff.FinishRefused, match="unexpected slot records"):
        ff.requeue_stale(st, ff.stream_v1.read_queue(q), "evidence of at least twenty chars", expected_slots=["node-0"], apply=False)


def test_data_3_review_an_attempt_fenced_twice_counts_from_the_earlier_time_and_a_bad_history_entry_is_a_refusal():
    marker = {"p": {"attempt_token": "A", "at": 150.0}}
    twice = {"node-0": {"attempt": "B", "slot": "node-0", "generation": 2, "history": [{"attempt": "A", "fenced_at": 100.0}, {"attempt": "A", "fenced_at": 200.0}]}}
    assert ff.check_fenced_winners(marker, twice, ["node-0"], {"p": 150.0})                 # refused: A was fenced at 100
    with pytest.raises(ff.FinishRefused, match="names no attempt"):
        ff.check_fenced_winners(marker, {"node-0": {"attempt": "B", "slot": "node-0", "history": [{"fenced_at": 1.0}]}}, ["node-0"], {"p": 150.0})


def test_data_a_review_a_receipt_made_under_another_config_is_refused_at_acceptance_and_later(tmp_path):
    m, mp, queues = build(tmp_path)
    store = STORE[("east", "shared")]
    rdir, local = tmp_path / "r", tmp_path / "l"
    (rdir / "finish").mkdir(parents=True)
    local.mkdir()
    (rdir / "finish/finish_receipt.json").write_text(json.dumps({"status": "complete", "completion": "s3_verified", "config_sha256": "9" * 64, "code_sha256": "8" * 64}))
    objs = [{"key": f"out/{pid}/a1/s.bin", "bytes": 4, "sha256": hashlib.sha256(b"x").hexdigest(), "part": pid} for pid in m["packs"]["pack-a"]["part_ids"]]
    (local / "winning_plan.json").write_text(json.dumps({"objects": objs, "store": store, "region": "east", "class": "shared"}))
    write_finish_ids(rdir, m)
    (rdir / "finish.json").write_text(json.dumps({"shards": {"byte_table_sha256": m["identities"]["byte_table_sha256"]}, "threads": 99}))      # the config changed after the finish
    with pytest.raises(ff.FinishRefused, match="config the finish receipt hashed"):
        ff.accept(mp, "pack-a", queues["pack-a"], rdir, local, store, "east", "shared")
    write_finish_ids(rdir, m)
    d = ff.accept(mp, "pack-a", queues["pack-a"], rdir, local, store, "east", "shared")
    assert ff.check_accepted(rdir / "ACCEPTED.json", m, "pack-a") == []
    (rdir / "finish.json").write_text("{}")
    assert any("config the finish receipt hashed" in x for x in ff.check_accepted(rdir / "ACCEPTED.json", m, "pack-a"))


def test_issue_2367_oversized_rows_reaches_acceptance_and_summary_on_the_real_worker_and_finish_path(tmp_path, monkeypatch):
    """#2367: general_to_part_v1 with over-long rows -> stream_v1 worker (clean_job --claim + run_shards --no-f2, no claim.json uploaded)
    -> finish_fetch.{plan,fetch,accept,summary} writes oversized_rows > 0 and claims_read > 0 in ACCEPTED.json, while a hub_to_part_v1 pack
    whose claim counts no oversized rows stays null."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import stream_v1 as sv
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    repo = HERE.parents[3]
    cleaner = repo / "teams/01-data-a/spec_v1_5/clean.py"
    cleaner_sha = ff._sha(cleaner)
    texts = [
        "The water cycle moves water between the sea, the air and the land across every continent and season.\n",
        " Ocean currents transport heat from the tropics toward the poles and shape coastal climates worldwide.\n",
        "Rivers carve valleys over geological time and carry dissolved minerals back into ocean basins.\n",
    ]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts * 4, trainers.BpeTrainer(
        vocab_size=400, special_tokens=["<|endoftext|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok_path = tmp_path / "tokenizer.json"
    tok.save(str(tok_path))
    tok_sha = ff._sha(tok_path)
    vocab_size = str(tok.get_vocab_size(with_added_tokens=True))
    eos_id = str(tok.token_to_id("<|endoftext|>"))

    # Raw source files: 2 general_to_part_v1 JSONL files for en-fineweb-edu (1 and 2 oversized rows > 5 KB), 1 Parquet file for ind-sa-fw2.
    raw_src = tmp_path / "src"
    (raw_src / "en-fineweb-edu").mkdir(parents=True)
    (raw_src / "ind-sa-fw2/data/san_Deva/train").mkdir(parents=True)
    big_line = json.dumps({"text": "é" * 4000, "url": "https://example.org/big"}) + "\n"  # > 5,000 UTF-8 bytes
    ok_lines = [json.dumps({"text": f"{t.strip()} Part {p} doc {i}.", "url": f"https://example.org/{p}/{i}"}) + "\n"
                for p in (0, 1) for i, t in enumerate(texts)]
    f0 = raw_src / "en-fineweb-edu/shard0.jsonl"
    f1 = raw_src / "en-fineweb-edu/shard1.jsonl"
    f0.write_text(ok_lines[0] + big_line + ok_lines[1], encoding="utf-8")
    f1.write_text(big_line + ok_lines[3] + big_line + ok_lines[4], encoding="utf-8")
    fw_file = raw_src / "ind-sa-fw2/data/san_Deva/train/000_00000.parquet"
    pq.write_table(pa.Table.from_pylist([{"text": texts[0], "url": "https://example.org/sa"}]), fw_file)

    def make_sealed(pack, files_spec):
        parts = []
        for pid, claim_file, path in files_spec:
            parts.append({
                "part": pid, "claim_file": claim_file, "pack": pack, "worker": "shared", "split": "train",
                "files": [{"name": path.name, "sha256": ff._sha(path), "url": path.as_uri(), "bytes": path.stat().st_size}],
            })
        base = {"schema": fx.admission.SCHEMA, "packs": {pack: {"dataset": pack, "cap_tokens_b": 1.0, "ceiling_tokens": None, "decision": "CORE"}},
                "parts": {}, "allocation": None, "inputs": {}, "parent": None, "pilot_ledger_id": None}
        base["digest"] = fx.admission.manifest_digest(base)
        sealed = fx.admission.seal(base, parts, allocation={"policy": "test"},
                                   inputs={"materialization": {pack: fx.materialization(pack, parts)}})
        for p in parts:
            p["admission"] = sealed["digest"]
        q_bytes = "".join(json.dumps(p, sort_keys=True) + "\n" for p in parts).encode()
        adm_bytes = (json.dumps(sealed, indent=1, sort_keys=True) + "\n").encode()
        qp = tmp_path / f"{pack}.queue.jsonl"
        qp.write_bytes(q_bytes)
        sample_bytes = (json.dumps(fx.verify_sample.plan(qp), indent=1, sort_keys=True) + "\n").encode()
        return (q_bytes, adm_bytes, sample_bytes), qp

    sealed_en, q_en = make_sealed("en-fineweb-edu", [
        ("en-fineweb-edu--shard0.jsonl", "shard0.jsonl", f0),
        ("en-fineweb-edu--shard1.jsonl", "shard1.jsonl", f1),
    ])
    sealed_sa, q_sa = make_sealed("ind-sa-fw2", [
        ("ind-sa-fw2--data__san_Deva__train__000_00000.parquet", "data__san_Deva__train__000_00000.parquet", fw_file),
    ])
    commit = "c" * 40
    ids = dict(IDS, cleaner_sha256=cleaner_sha)
    east_bundle = fx.write_bundle(tmp_path / "control-east.tgz", {"en-fineweb-edu": sealed_en, "ind-sa-fw2": sealed_sa})
    west_bundle = fx.write_bundle(tmp_path / "control-west.tgz", {})
    caps = tmp_path / "caps.csv"
    caps.write_text("pack_id,queued\nen-fineweb-edu,yes\nind-sa-fw2,yes\n", encoding="utf-8")
    m = rm.compile_manifest("run-2367", caps, {"east": east_bundle, "west": west_bundle}, ids, commit)
    mp = tmp_path / "manifest.json"
    mp.write_text(json.dumps(m), encoding="utf-8")

    # Real run_of_record config + sample manifest stub for clean_job.py --claim and run_shards.py --no-f2.
    ror = tmp_path / "run_of_record"
    (ror / "cfg").mkdir(parents=True)
    sample_man = tmp_path / "sample_manifest.json"
    sample_man.write_text(json.dumps({"name": "stub", "total_docs": 0, "shards": []}), encoding="utf-8")
    clean_cfg = {
        "clean": str(cleaner), "clean_sha256": cleaner_sha,
        "manifest": str(sample_man), "manifest_sha256": ff._sha(sample_man),
        "expected_parts": {}, "batch_size": 16, "unsupported_policy": "passthrough_with_explicit_status",
        "audit_samples": 2, "minhash": False,
    }
    (ror / "cfg/clean.json").write_text(json.dumps(clean_cfg), encoding="utf-8")
    (ror / "pipeline_manifest.json").write_text(json.dumps({
        "tool": "run_pipeline.py", "run_id": "run-2367", "git_commit": commit,
        "stages": [{"stage": "clean"}], "checks": [],
    }), encoding="utf-8")
    pack_table = repo / "teams/01-data-a/shards/pack_table.json"

    clean_stage = {
        "name": "clean",
        "cmd": ["{python}", "-I", str(repo / "teams/01-data-a/pipeline/clean_job.py"),
                "--config", str(ror / "cfg/clean.json"), "--claim", "{in}/claim.json",
                "--input-root", "{in}", "--out", "{out}"],
    }
    shards_stage = {
        "name": "shards",
        "cmd": ["{python}", "-I", str(repo / "teams/01-data-a/shards/run_shards.py"),
                "--input", "{in}", "--manifest", str(ror / "pipeline_manifest.json"), "--no-f2",
                "--tokenizer", str(tok_path), "--tokenizer-sha256", tok_sha,
                "--vocab-size", vocab_size, "--eos-id", eos_id,
                "--dataset-version", "corpus-v1", "--pack-table", str(pack_table), "--out", "{out}"],
    }
    gp_inline = (
        f"import sys; sys.path.insert(0, {str(repo / 'teams/02-data-b/pipeline')!r}); "
        "import general_to_part_v1 as gp; gp.MAX_ROW_BYTES = 5000; raise SystemExit(gp.main())"
    )
    stages_en = [
        {"name": "part", "cmd": ["{python}", "-I", "-c", gp_inline,
                                 "--part", "{part}", "--hub-id", "fixture/en-fineweb-edu", "--split", "train",
                                 "--text-column", "text", "--id-column", "-", "--lang-label", "en",
                                 "--url-column", "url", "--in", "{in}", "--out", "{out}"]},
        clean_stage,
        shards_stage,
    ]
    stages_sa = [
        {"name": "part", "cmd": ["{python}", "-I", str(repo / "teams/02-data-b/pipeline/hub_to_part_v1.py"),
                                 "--part", "{part}", "--hub-id", "HuggingFaceFW/fineweb-2",
                                 "--in", "{in}", "--out", "{out}"]},
        clean_stage,
        shards_stage,
    ]
    upload = ["*.bin", "*.idx.npy", "*.docs.parquet", "*.json", "*.dump.md", "*.parquet"]

    store_dir = tmp_path / "store/era-v5-lab/corpus-v1/run-2367/corpus/shared"
    store = sv.open_store(str(store_dir))
    monkeypatch.chdir(tmp_path)  # clean_job.py enforces that --out is under ./out/
    c_en = sv.run(q_en, store, stages_en, tmp_path / "out/work_en", worker_class="shared", upload=upload, skip=[],
                  record=lambda out: sv.done_record(out, commit), idle_shutdown=0, poll=0)
    c_sa = sv.run(q_sa, store, stages_sa, tmp_path / "out/work_sa", worker_class="shared", upload=upload, skip=[],
                  record=lambda out: sv.done_record(out, commit), idle_shutdown=0, poll=0)
    assert (c_en["done"], c_en["failed"]) == (2, 0)
    assert (c_sa["done"], c_sa["failed"]) == (1, 0)
    # Real store layout: no claim.json object was uploaded anywhere in the store, and the done markers record oversized_rows when present.
    assert not list(store_dir.rglob("claim.json"))
    assert store.get_json("done/en-fineweb-edu--shard0.jsonl.json")["oversized_rows"] == 1
    assert store.get_json("done/en-fineweb-edu--shard1.jsonl.json")["oversized_rows"] == 2
    assert "oversized_rows" not in store.get_json("done/ind-sa-fw2--data__san_Deva__train__000_00000.parquet.json")

    receipts = tmp_path / "receipts"
    rows = []
    for pack, qp in (("en-fineweb-edu", q_en), ("ind-sa-fw2", q_sa)):
        local = tmp_path / "local" / pack
        rdir = receipts / pack
        (rdir / "finish").mkdir(parents=True)
        ff.plan(store, sv.read_queue(qp), local, store_uri=str(store_dir), region="east", cls="shared")
        counts, bad = ff.fetch(store, local)
        assert not bad and counts.get("fetched", 0) > 0
        plan_doc = json.loads((local / "winning_plan.json").read_text(encoding="utf-8"))
        assert not any(o["key"].endswith("claim.json") for o in plan_doc["objects"])
        (rdir / "finish/finish_receipt.json").write_text(
            json.dumps({"status": "complete", "completion": "s3_verified", "config_sha256": "9" * 64, "code_sha256": "8" * 64}),
            encoding="utf-8")
        write_finish_ids(rdir, m)
        d = ff.accept(mp, pack, qp, rdir, local, str(store_dir), "east", "shared")
        rows.append((pack, "OK", d["completion"], ff._sha(rdir / "ACCEPTED.json")))

    acc_en = json.loads((receipts / "en-fineweb-edu/ACCEPTED.json").read_text(encoding="utf-8"))
    acc_sa = json.loads((receipts / "ind-sa-fw2/ACCEPTED.json").read_text(encoding="utf-8"))
    assert acc_en["oversized_rows"] == 3 and acc_en["claims_read"] == 2
    assert acc_sa["oversized_rows"] is None and acc_sa["claims_read"] == 0

    tsv = tmp_path / "results.tsv"
    tsv.write_text("".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")
    summary = ff.summary(mp, "east", "shared", tsv, tmp_path / "summary.json", receipts)
    assert summary["ok"] is True
    assert summary["oversized_rows_total"] == 3 and summary["packs_with_oversized_counts"] == 1


def test_issue_2367_accept_refuses_malformed_oversized_rows_and_disagreeing_parts(tmp_path):
    """#2367 review hardening: accept fails closed (FinishRefused) on malformed oversized_rows in a part manifest, claim.json or
    done marker, and refuses a pack whose parts disagree on whether oversized_rows is recorded."""
    m, mp, queues = build(tmp_path)
    store = STORE[("east", "shared")]
    pack = "pack-a"
    pids = m["packs"][pack]["part_ids"]

    def make_case(name):
        rdir, local = tmp_path / name / "r", tmp_path / name / "l"
        (rdir / "finish").mkdir(parents=True)
        local.mkdir(parents=True)
        (rdir / "finish/finish_receipt.json").write_text(
            json.dumps({"status": "complete", "completion": "s3_verified", "config_sha256": "9" * 64, "code_sha256": "8" * 64}))
        write_finish_ids(rdir, m)
        return rdir, local

    for idx, bad in enumerate((True, False, -1, 2.5, "3", None, [1])):
        # 1. Malformed oversized_rows in a part-provenance-v1 manifest
        rdir, local = make_case(f"pm_{idx}")
        objs = []
        for pid in pids:
            key = f"out/{pid}/a1/parts/train/{pack}/{pid}.json"
            p = local / key
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"schema": "part-provenance-v1", "clean": {"claim": {"oversized_rows": bad}}}))
            objs.append({"key": key, "bytes": p.stat().st_size, "sha256": ff._sha(p), "part": pid})
        (local / "winning_plan.json").write_text(json.dumps({"objects": objs, "store": store, "region": "east", "class": "shared"}))
        with pytest.raises(ff.FinishRefused, match="oversized_rows"):
            ff.accept(mp, pack, queues[pack], rdir, local, store, "east", "shared")

        # 2. Malformed oversized_rows in a claim.json object
        rdir, local = make_case(f"cl_{idx}")
        objs = []
        for pid in pids:
            key = f"out/{pid}/a1/claim.json"
            p = local / key
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"schema": "part-claim-v1", "oversized_rows": bad}))
            objs.append({"key": key, "bytes": p.stat().st_size, "sha256": ff._sha(p), "part": pid})
        (local / "winning_plan.json").write_text(json.dumps({"objects": objs, "store": store, "region": "east", "class": "shared"}))
        with pytest.raises(ff.FinishRefused, match="oversized_rows"):
            ff.accept(mp, pack, queues[pack], rdir, local, store, "east", "shared")

        # 3. Malformed oversized_rows in local/done/<pid>.json
        rdir, local = make_case(f"dn_{idx}")
        objs = [{"key": f"out/{pid}/a1/s.bin", "bytes": 1, "sha256": hashlib.sha256(b"x").hexdigest(), "part": pid} for pid in pids]
        (local / "done").mkdir(parents=True)
        for pid in pids:
            (local / "done" / f"{pid}.json").write_text(json.dumps({"part": pid, "oversized_rows": bad}))
        (local / "winning_plan.json").write_text(json.dumps({"objects": objs, "store": store, "region": "east", "class": "shared"}))
        with pytest.raises(ff.FinishRefused, match="oversized_rows"):
            ff.accept(mp, pack, queues[pack], rdir, local, store, "east", "shared")

    # 4. Pack whose parts disagree (first part records oversized_rows, second part omits it)
    rdir, local = make_case("disagree")
    objs = []
    for k, pid in enumerate(pids):
        key = f"out/{pid}/a1/parts/train/{pack}/{pid}.json"
        p = local / key
        p.parent.mkdir(parents=True, exist_ok=True)
        claim = {"schema": "part-claim-v1", **({"oversized_rows": 2} if k == 0 else {})}
        p.write_text(json.dumps({"schema": "part-provenance-v1", "clean": {"claim": claim}}))
        objs.append({"key": key, "bytes": p.stat().st_size, "sha256": ff._sha(p), "part": pid})
    (local / "winning_plan.json").write_text(json.dumps({"objects": objs, "store": store, "region": "east", "class": "shared"}))
    with pytest.raises(ff.FinishRefused, match="parts record oversized_rows"):
        ff.accept(mp, pack, queues[pack], rdir, local, store, "east", "shared")
