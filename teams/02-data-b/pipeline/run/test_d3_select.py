"""d3_select.py: D3 selection over the NATIVE shard format and the committed catalog (review ROOT-002, a91c74fc P0)."""
import hashlib
import io
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d3_select as d3  # noqa: E402

DICT = "12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584"
EOS = 130822


def put(root, key, data: bytes):
    f = Path(root) / key
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(data)
    return {"key": key, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def native_bin(lens, dsha=DICT, eos=EOS, magic=d3.MAGIC):
    """A shard payload as shard_writer.write_payload writes it: 256 int32 header (magic, version, count, dictionary sha in slots 3-10), then uint32 ids; each document ends with EOS."""
    total = int(sum(lens))
    header = np.zeros(256, dtype="<i4")
    header[:3] = [magic, d3.VERSION, total]
    header[3:11] = np.frombuffer(bytes.fromhex(dsha), dtype="<i4")
    toks = np.full(total, 7, dtype="<u4")
    toks[np.cumsum(lens) - 1] = eos
    return header.tobytes() + toks.tobytes()


def shard(root, part, attempt, stem, lens, fam="fw2", ids=None, split="train", dsha=DICT, eos=EOS, magic=d3.MAGIC):
    base = f"out/{part}/{attempt}/{stem}"
    ids = ids or [f"{part}:{stem}:{i}" for i in range(len(lens))]
    idx = np.concatenate([[0], np.cumsum(lens)]).astype("int64")
    b = io.BytesIO()
    np.save(b, idx)
    tb = io.BytesIO()
    pq.write_table(pa.table({"doc_id": ids, "n_tokens": lens, "source_family": [fam] * len(lens)}), tb)
    binary = native_bin(lens, dsha, eos, magic)
    o_bin, o_idx = put(root, base + ".bin", binary), put(root, base + ".idx.npy", b.getvalue())
    sm = {"format": d3.SHARD_FORMAT, "token_dtype": "uint32", "split": split, "dictionary_sha256": dsha, "doc_count": len(lens), "token_count": int(idx[-1]), "eos_token_id": eos,
          "payload_sha256": o_bin["sha256"], "payload_bytes": o_bin["bytes"], "index_sha256": o_idx["sha256"]}
    return [dict(part=part, **put(root, base + ".docs.parquet", tb.getvalue())), dict(part=part, **o_idx), dict(part=part, **o_bin),
            dict(part=part, **put(root, base + ".json", json.dumps(sm).encode()))]


def plan(tmp_path, objs):
    p = tmp_path / "winning_plan.json"
    p.write_text(json.dumps({"objects": objs}))
    return p


def run(tmp_path, objs, **kw):
    return d3.select(plan(tmp_path, objs), tmp_path, tmp_path / "sel", kw.pop("min_tokens", 100), dictionary_sha256=kw.pop("dictionary_sha256", DICT), **kw)


def test_selects_long_documents_of_committed_shards_with_identity(tmp_path):
    objs = shard(tmp_path, "p1", "a1", "s0", [50, 9000, 8192, 10], fam="finepdfs") + shard(tmp_path, "p2", "a1", "s1", [20000, 5], fam="fw2")
    m = run(tmp_path, objs, min_tokens=8192)
    rows = [json.loads(l) for l in (tmp_path / "sel/selection.jsonl").read_text().splitlines()]
    assert [(r["shard"], r["doc_index"]) for r in rows] == [(0, 1), (0, 2), (1, 0)] and m["selection"]["tokens"] == 9000 + 8192 + 20000
    assert m["shards"][0]["bin"]["sha256"] and m["shards"][0]["attempt"] == "a1" and rows[0]["start"] == 50
    assert d3.verify(tmp_path / "sel", tmp_path)["selection"]["rows"] == 3


def test_an_orphan_attempt_with_the_same_basename_is_never_selected(tmp_path):
    win = shard(tmp_path, "p1", "a2", "s0", [9000, 9000])
    shard(tmp_path, "p1", "a1", "s0", [9000, 9000, 9000])           # the lost attempt: on disk, not in the catalog
    m = run(tmp_path, win, min_tokens=100)
    assert m["selection"]["rows"] == 2 and [s["attempt"] for s in m["shards"]] == ["a2"]


def test_a_shard_missing_a_member_or_a_file_is_refused(tmp_path):
    objs = shard(tmp_path, "p1", "a1", "s0", [200, 300])
    with pytest.raises(SystemExit, match="lacks"):
        run(tmp_path, objs[:2])
    (tmp_path / objs[2]["key"]).unlink()
    with pytest.raises(SystemExit, match="not in"):
        run(tmp_path, objs)


def test_a_same_length_modified_file_is_refused(tmp_path):
    objs = shard(tmp_path, "p1", "a1", "s0", [200, 300])
    f = tmp_path / objs[1]["key"]
    data = bytearray(f.read_bytes())
    data[-1] ^= 1
    f.write_bytes(bytes(data))
    with pytest.raises(SystemExit, match="sha256 differs"):
        run(tmp_path, objs)


def test_offsets_that_leave_the_payload_or_disagree_with_the_table_are_refused(tmp_path):
    objs = shard(tmp_path, "p1", "a1", "s0", [200, 300])
    objs[2] = dict(objs[2], **put(tmp_path, objs[2]["key"], native_bin([200, 300])[:-400]))     # the payload is shorter than its header says
    with pytest.raises(SystemExit, match="but the header|payload_sha256"):
        run(tmp_path, objs)
    objs = shard(tmp_path, "p2", "a1", "s1", [200, 300])
    import io
    tb = io.BytesIO()
    pq.write_table(pa.table({"doc_id": ["x", "y"], "n_tokens": [201, 300], "source_family": ["f", "f"]}), tb)
    objs[0] = dict(objs[0], **put(tmp_path, objs[0]["key"], tb.getvalue()))
    with pytest.raises(SystemExit, match="n_tokens"):
        run(tmp_path, objs)


def test_an_interrupted_selection_leaves_no_accepted_manifest(tmp_path, monkeypatch):
    objs = shard(tmp_path, "p1", "a1", "s0", [200, 300])
    real = d3.os.replace
    calls = []

    def boom(a, b):
        calls.append(str(b))
        if str(b).endswith("selection.manifest.json"):
            raise OSError("disk gone")
        return real(a, b)
    monkeypatch.setattr(d3.os, "replace", boom)
    with pytest.raises(OSError):
        run(tmp_path, objs, min_tokens=100)
    assert (tmp_path / "sel/selection.jsonl").exists() and not (tmp_path / "sel/selection.manifest.json").exists()
    with pytest.raises(SystemExit, match="no accepted selection"):
        d3.verify(tmp_path / "sel", tmp_path)


def test_budgets_stop_selection_and_record_the_shortfall(tmp_path):
    objs = shard(tmp_path, "p1", "a1", "s0", [1000] * 5, fam="a") + shard(tmp_path, "p1", "a1", "s1", [1000] * 5, fam="b")
    m = run(tmp_path, objs, min_tokens=100, budget_tokens=7000, family_budget={"a": 2500, "b": 9000})
    assert m["per_family"] == {"a": {"documents": 2, "tokens": 2000}, "b": {"documents": 5, "tokens": 5000}}
    assert m["shortfall"] == {"overall_tokens": 0, "family_tokens": {"a": 500, "b": 4000}, "family_excess": {"a": 0, "b": 0}, "disposition": None} and m["complete"] is False
    with pytest.raises(SystemExit, match="shortfall"):
        d3.verify(tmp_path / "sel", tmp_path)                        # an undisposed shortfall is not an accepted selection


def test_duplicate_document_ids_are_selected_once_and_counted(tmp_path):
    objs = shard(tmp_path, "p1", "a1", "s0", [500, 500], ids=["d", "e"]) + shard(tmp_path, "p2", "a1", "s1", [500, 500], ids=["d", "f"])
    m = run(tmp_path, objs, min_tokens=100)
    assert m["selection"]["rows"] == 3 and m["duplicate_doc_ids_skipped"] == 1


def test_selection_is_deterministic_and_never_overwritten(tmp_path):
    objs = shard(tmp_path, "p2", "a1", "s1", [500]) + shard(tmp_path, "p1", "a1", "s0", [500])
    m1 = run(tmp_path, objs, min_tokens=100)
    assert [s["part"] for s in m1["shards"]] == ["p1", "p2"]
    with pytest.raises(SystemExit, match="not overwritten"):
        run(tmp_path, objs, min_tokens=100)


def test_verify_detects_a_changed_selection_file(tmp_path):
    objs = shard(tmp_path, "p1", "a1", "s0", [500, 600])
    run(tmp_path, objs, min_tokens=100)
    sel = tmp_path / "sel/selection.jsonl"
    sel.write_text(sel.read_text().replace('"start": 0', '"start": 1'))
    with pytest.raises(SystemExit, match="does not match the manifest"):
        d3.verify(tmp_path / "sel", tmp_path)


# ---- review a91c74fc: the selector must read what the native writer writes ----
def test_the_reviewers_8192_token_native_shard_is_accepted_with_its_real_length(tmp_path):
    """1024 + 8192 * 4 = 33,792 bytes. The old selector inferred 16,896 (width 2) or 8,448 (width 4) tokens and refused it."""
    objs = shard(tmp_path, "p1", "a1", "s0", [8192])
    assert next(o for o in objs if o["key"].endswith(".bin"))["bytes"] == 33792
    m = run(tmp_path, objs, min_tokens=100)
    assert m["selection"]["rows"] == 1 and m["shards"][0]["tokens"] == 8192 and m["params"]["offsets"] == "tokens" and m["params"]["header_bytes"] == 1024


def test_the_constants_are_the_native_loaders():
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "06-performance"))
    loader = pytest.importorskip("dataio.loader")
    assert (loader.MAGIC, loader.VERSION, loader.HEADER_BYTES) == (d3.MAGIC, d3.VERSION, d3.HEADER_BYTES)


def test_a_shard_of_another_dictionary_a_validation_shard_and_a_bad_header_are_refused(tmp_path):
    other = "ab" * 32
    with pytest.raises(SystemExit, match="pinned"):
        run(tmp_path, shard(tmp_path, "p1", "a1", "s0", [500], dsha=other))
    with pytest.raises(SystemExit, match="only train shards"):
        run(tmp_path, shard(tmp_path, "p2", "a1", "s1", [500], split="validation"))
    with pytest.raises(SystemExit, match="not a native shard"):
        run(tmp_path, shard(tmp_path, "p3", "a1", "s2", [500], magic=1))


def test_a_document_that_does_not_end_with_eos_is_refused(tmp_path):
    objs = shard(tmp_path, "p1", "a1", "s0", [500], eos=EOS)
    sm = json.loads((tmp_path / objs[3]["key"]).read_text())
    sm["eos_token_id"] = 5
    objs[3] = dict(objs[3], **put(tmp_path, objs[3]["key"], json.dumps(sm).encode()))
    with pytest.raises(SystemExit, match="EOS"):
        run(tmp_path, objs)


def test_a_same_length_edit_is_refused_even_when_an_old_fetch_receipt_matches(tmp_path):
    objs = shard(tmp_path, "p1", "a1", "s0", [500])
    b = next(o for o in objs if o["key"].endswith(".bin"))
    rec = tmp_path / ".fetched" / (hashlib.sha256(b["key"].encode()).hexdigest() + ".json")
    rec.parent.mkdir(exist_ok=True)
    rec.write_text(json.dumps({"key": b["key"], "bytes": b["bytes"], "sha256": b["sha256"]}))
    f = tmp_path / b["key"]
    raw = bytearray(f.read_bytes())
    raw[-8] ^= 1
    f.write_bytes(bytes(raw))
    with pytest.raises(SystemExit, match="sha256 differs"):
        run(tmp_path, objs)
    assert not f.exists()          # the bad copy is removed, so a later --fetch gets a good one


def test_the_selection_is_reopened_from_permanent_references_after_the_scratch_is_gone(tmp_path):
    import shutil
    store = tmp_path / "store"
    scratch = tmp_path / "scratch"
    objs = shard(store, "p1", "a1", "s0", [9000, 400, 8200])           # the permanent store holds the winners
    pl = tmp_path / "winning_plan.json"
    pl.write_text(json.dumps({"objects": objs, "store": str(store), "region": "east", "class": "shared"}))
    m = d3.select(pl, scratch, tmp_path / "sel", 8192, dictionary_sha256=DICT, fetch=True)
    assert m["selection"]["rows"] == 2 and m["shards"][0]["store"] == str(store)
    shutil.rmtree(scratch)                                              # finish_all.sh evicts the scratch
    assert d3.verify(tmp_path / "sel", scratch, fetch=True)["selection"]["rows"] == 2
    with pytest.raises(SystemExit, match="in the release catalog"):
        d3.verify(tmp_path / "sel", tmp_path / "scratch2")              # without --fetch there is nothing local to open
    # token ids and EOS through the permanent reference
    row = json.loads((tmp_path / "sel/selection.jsonl").read_text().splitlines()[0])
    toks = np.memmap(scratch / m["shards"][0]["bin"]["key"], dtype="<u4", mode="r", offset=d3.HEADER_BYTES)
    assert int(toks[row["end"] - 1]) == EOS and row["end"] - row["start"] == 9000


def test_review_92ed8006_net_shortfall_and_family_deficit_are_resolved_separately_not_summed(tmp_path):
    objs = shard(tmp_path, "p1", "a1", "s0", [1000] * 5, fam="a") + shard(tmp_path, "p1", "a1", "s1", [1000] * 5, fam="b")
    # 10000 tokens exist. The plan wants 12000 overall (net shortfall 2000) and 6000 of family a (only 5000 exist: family deficit 1000). The old code asked for one quantity, 3000.
    base = tmp_path
    one = {"decision_id": "D-1", "reason": "the pool is smaller than the plan", "destination": "reduce the target"}
    kw = dict(budget_tokens=12000, family_budget={"a": 6000}, dictionary_sha256=DICT)
    with pytest.raises(d3.SelectionRefused, match="owes"):
        d3.select(plan(base, objs), base, base / "s1", 100, shortfall_disposition=dict(one, covers={"net": 3000, "family": {"a": 1000}}), **kw)
    ok = d3.select(plan(base, objs), base, base / "s2", 100, shortfall_disposition=dict(one, covers={"net": 2000, "family": {"a": 1000}}), **kw)
    assert ok["complete"] is True and ok["shortfall"]["overall_tokens"] == 2000 and ok["shortfall"]["family_tokens"] == {"a": 1000}


def test_review_92ed8006_a_text_disposition_or_one_without_covers_is_refused(tmp_path):
    objs = shard(tmp_path, "p1", "a1", "s0", [1000] * 2, fam="a")
    for bad in ("x", {"decision_id": "D", "reason": "r", "destination": "d"}):
        with pytest.raises(d3.SelectionRefused, match="recorded decision"):
            d3.select(plan(tmp_path, objs), tmp_path, tmp_path / f"o{len(str(bad))}", 100, budget_tokens=5000, dictionary_sha256=DICT, shortfall_disposition=bad)


def _retamper(sel_dir, rows_fn=None, manifest_fn=None):
    """A self-consistent forgery: change the rows and/or the manifest, then repair the selection hash and the manifest digest the way an author of a forged selection would."""
    import hashlib
    sel_dir = Path(sel_dir)
    rows = [json.loads(l) for l in (sel_dir / "selection.jsonl").read_text().splitlines()]
    if rows_fn:
        rows = rows_fn(rows)
    (sel_dir / "selection.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    m = json.loads((sel_dir / "selection.manifest.json").read_text())
    m["selection"]["sha256"] = d3.sha256_file(sel_dir / "selection.jsonl")
    if manifest_fn:
        manifest_fn(m)
    m["digest"] = hashlib.sha256(json.dumps({k: v for k, v in m.items() if k != "digest"}, sort_keys=True).encode()).hexdigest()
    (sel_dir / "selection.manifest.json").write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")


def test_data_a_review_a_self_consistent_forgery_of_the_rows_is_refused(tmp_path):
    objs = shard(tmp_path, "p1", "a1", "s0", [50, 9000, 8192, 10])
    run(tmp_path, objs, min_tokens=8192)
    import shutil
    base = tmp_path / "sel"
    cases = {
        "a partial document": (lambda rs: [dict(rs[0], start=rs[0]["start"] + 10, n_tokens=rs[0]["n_tokens"] - 10)] + rs[1:], None, "whole document"),
        "a wrong doc id": (lambda rs: [dict(rs[0], doc_id="forged")] + rs[1:], None, "whole document"),
        "a duplicate": (lambda rs: rs + [rs[0]], lambda m: m["selection"].update(rows=m["selection"]["rows"] + 1), "twice"),
        "a short document": (lambda rs: rs, lambda m: m["params"].update(min_tokens=9000), "below min_tokens"),
        "false token total": (lambda rs: rs, lambda m: m["selection"].update(tokens=m["selection"]["tokens"] + 1), "tokens, the manifest says"),
        "false per-family record": (lambda rs: rs, lambda m: m["per_family"].update({"fw2": {"documents": 99, "tokens": 1}}), "per_family"),
        "a hidden shortfall": (lambda rs: rs, lambda m: (m["params"].update(budget_tokens=10**9), m["shortfall"].update(overall_tokens=0)), "shortfall overall_tokens"),
        "an undisposed overrun of a family budget": (lambda rs: rs, lambda m: (m["params"].update(family_budget={"fw2": 5}), m["shortfall"].update(family_tokens={"fw2": 0}, family_excess={"fw2": m["selection"]["tokens"] - 5})), "no recorded disposition"),
        "over the budget": (lambda rs: rs, lambda m: m["params"].update(budget_tokens=10), "over the budget"),
        "a shard index out of range": (lambda rs: [dict(rs[0], shard=7)] + rs[1:], None, "not a shard"),
    }
    for name, (rows_fn, man_fn, msg) in cases.items():
        work = tmp_path / ("case-" + name.replace(" ", "-"))
        shutil.copytree(base, work)
        _retamper(work, rows_fn, man_fn)
        with pytest.raises(d3.SelectionRefused, match=msg):
            d3.verify(work, tmp_path)
    assert d3.verify(base, tmp_path)["selection"]["rows"] == 2


def test_data_run_20dec_a_family_without_a_cap_refuses_the_selection_when_the_allowlist_is_required(tmp_path):
    """Without the flag a family that is not a key of the family budget escapes its limit. With it, an unmapped or null family refuses the selection, and the
    manifest records the rule so verify re-checks the rows."""
    objs = shard(tmp_path, "p1", "a1", "s0", [1000] * 3, fam="a") + shard(tmp_path, "p1", "a1", "s1", [1000] * 3, fam="stray")
    m = run(tmp_path, objs, min_tokens=100, family_budget={"a": 9000})
    assert m["per_family"]["stray"]["tokens"] == 3000                       # today's behaviour: the unmapped family is taken, with no cap
    import shutil
    shutil.rmtree(tmp_path / "sel")
    with pytest.raises(d3.SelectionRefused, match="stray"):
        run(tmp_path, objs, min_tokens=100, family_budget={"a": 9000}, require_family_allowlist=True)
    with pytest.raises(d3.SelectionRefused, match="needs a family budget"):
        run(tmp_path, objs, min_tokens=100, require_family_allowlist=True)


def test_data_run_20dec_verify_refuses_rows_of_a_family_outside_the_recorded_allowlist(tmp_path):
    objs = shard(tmp_path, "p1", "a1", "s0", [1000] * 3, fam="a")
    m = run(tmp_path, objs, min_tokens=100, family_budget={"a": 3000}, require_family_allowlist=True)
    assert m["params"]["require_family_allowlist"] is True and d3.verify(tmp_path / "sel", tmp_path)["selection"]["rows"] == 3
    _retamper(tmp_path / "sel", manifest_fn=lambda m: m["params"].update(family_budget={"zzz": 3000}))      # a forgery that repairs the hashes: the allowlist still catches it
    with pytest.raises(d3.SelectionRefused, match="allowlist"):
        d3.verify(tmp_path / "sel", tmp_path)
