"""sft_run_state.py: namespaces, exclusive writers, committed parts, an exact external id index and a quota shared by all sets (POST-004, POST-005, POST-006)."""
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sft_run_state as st  # noqa: E402

S = "sft-x"


def plain(folder, n, data=b'{"id": 1}\n'):
    p = Path(folder) / f"{S}.part{n:04d}.jsonl"
    p.write_bytes(data * 3)
    return p


def test_the_fingerprint_changes_with_any_input_config_or_codec():
    base = {"set": S, "revision": "a" * 40, "dictionary": "d" * 64, "encoder": "e" * 64, "roll_mb": 64, "limit": None}
    fps = {st.fingerprint(base)}
    for k, v in (("revision", "b" * 40), ("dictionary", "0" * 64), ("encoder", "1" * 64), ("roll_mb", 32), ("limit", 10)):
        fps.add(st.fingerprint(dict(base, **{k: v})))
    assert len(fps) == 6 and st.fingerprint(base) == st.fingerprint(dict(base))


def test_a_second_writer_is_refused_and_a_dead_owners_lock_is_taken_over(tmp_path):
    with st.RunLock(tmp_path, "f" * 64):
        with pytest.raises(SystemExit, match="another process"):
            with st.RunLock(tmp_path, "f" * 64):
                pass
    assert not (tmp_path / "RUN.lock").exists()
    (tmp_path / "RUN.lock").write_text(json.dumps({"pid": 2 ** 22 + 12345, "host": st.HOST}))     # a pid that does not exist
    with st.RunLock(tmp_path, "f" * 64):
        pass


def test_a_part_is_committed_only_with_its_receipt_and_a_crash_leaves_an_uncommitted_tail(tmp_path):
    p0 = plain(tmp_path, 0)
    r0 = st.commit_part(p0)
    assert not p0.exists() and gzip.open(tmp_path / f"{S}.part0000.jsonl.gz").read() == b'{"id": 1}\n' * 3
    # crash during part 1's compression: a .gz.tmp, and a plain part with no receipt
    (tmp_path / f"{S}.part0001.jsonl.gz.tmp").write_bytes(b"half")
    plain(tmp_path, 1)
    # crash after the gz was renamed but before the receipt: a gz with no receipt
    (tmp_path / f"{S}.part0002.jsonl.gz").write_bytes(gzip.compress(b"x"))
    assert [r["name"] for r in st.committed_parts(tmp_path, S)] == [f"{S}.part0000.jsonl.gz"]
    gone = st.remove_uncommitted(tmp_path, S, keep=1)
    assert sorted(gone) == sorted([f"{S}.part0001.jsonl.gz.tmp", f"{S}.part0001.jsonl", f"{S}.part0002.jsonl.gz"])
    assert [r["name"] for r in st.committed_parts(tmp_path, S)] == [r0["name"]] and r0["gz_sha256"] == st.sha256_file(tmp_path / r0["name"])


def test_a_changed_committed_part_ends_the_committed_run_so_it_is_redone(tmp_path):
    for n in range(3):
        st.commit_part(plain(tmp_path, n, data=f'{{"id": {n}}}\n'.encode()))
    assert len(st.committed_parts(tmp_path, S)) == 3
    gz1 = tmp_path / f"{S}.part0001.jsonl.gz"
    gz1.write_bytes(gz1.read_bytes()[:-3] + b"xyz")           # silent damage
    assert len(st.committed_parts(tmp_path, S)) == 1


def test_a_shorter_rerun_cannot_export_the_stale_tail_of_an_earlier_generation(tmp_path):
    for n in range(4):
        st.commit_part(plain(tmp_path, n))
    keep = st.committed_parts(tmp_path, S)[:2]
    st.remove_uncommitted(tmp_path, S, keep=2)
    man = st.publish(tmp_path, S, keep, "f" * 64)
    assert [p["name"] for p in man["parts"]] == [f"{S}.part0000.jsonl.gz", f"{S}.part0001.jsonl.gz"]
    assert not (tmp_path / f"{S}.part0003.jsonl.gz").exists() and (tmp_path.parent / "CURRENT").is_file()
    assert json.loads((tmp_path.parent / "CURRENT").read_text())["fingerprint"] == "f" * 64


def test_the_id_index_finds_duplicates_across_parts_with_bounded_memory(tmp_path):
    ix = st.IdIndex(tmp_path / "ids.sqlite")
    assert ix.add("p0", [f"{S}/{i}" for i in range(1000)]) == 0
    assert ix.add("p1", [f"{S}/{i}" for i in range(990, 1010)]) == 10          # 990..999 repeat an earlier part
    assert ix.add("p2", ["a", "a"]) == 1                                       # and a repeat inside one part
    assert ix.add("p1", [f"{S}/{i}" for i in range(1000, 1010)]) == 0          # a recheck of p1 replaces its rows
    assert ix.count() == 1000 + 10 + 1
    ix.close()


def test_the_histogram_gives_the_percentiles_of_the_sorted_array():
    rng = np.random.default_rng(0)
    for n in (1, 2, 7, 100, 1001):
        arr = np.sort(rng.integers(5, 50, size=n))
        h = st.length_hist(arr)
        for q in (0.5, 0.95):
            assert st.hist_percentile(h, q) == int(arr[min(n - 1, int(q * n))])


def test_one_quota_covers_all_sets_and_a_reservation_survives(tmp_path):
    q = st.Quota(tmp_path, 1000)
    assert q.reserve("setA/f1", 600) and not q.reserve("setB/f2", 600)          # the second would pass the global cap
    assert q.reserve("setB/f2", 400)
    (tmp_path / "setA" / "f1").mkdir(parents=True)
    (tmp_path / "setA/f1/x").write_bytes(b"0" * 250)
    assert q.headroom("setA/f1") == 350                                          # reserved 600, wrote 250
    assert st.Quota(tmp_path, 1000).headroom("setB/f2") == 400                   # a new process sees the same ledger
    q.release("setA/f1")
    assert q.reserve("setC/f3", 300)


def test_concurrent_reservations_never_exceed_the_cap(tmp_path):
    import multiprocessing as mp
    def work(i, out):
        out.put(st.Quota(tmp_path, 1000).reserve(f"set{i}/f", 300))
    ctx = mp.get_context("fork")
    out = ctx.Queue()
    ps = [ctx.Process(target=work, args=(i, out)) for i in range(8)]
    [p.start() for p in ps]
    [p.join() for p in ps]
    got = [out.get() for _ in ps]
    assert sum(got) == 3                                                         # 3 x 300 fit in 1000; the other five are refused


def test_data_10_review_a_restart_of_a_published_namespace_keeps_the_parts_manifest(tmp_path):
    import sft_run_state as st_
    (tmp_path / "s.PARTS.json").write_text("{}")
    (tmp_path / "s.part0000.jsonl.gz").write_text("x")
    (tmp_path / "s.part0001.jsonl.gz").write_text("x")
    gone = st_.remove_uncommitted(tmp_path, "s", keep=1)
    assert "s.PARTS.json" not in gone and (tmp_path / "s.PARTS.json").exists() and gone == ["s.part0001.jsonl.gz"]


def test_data_10_review_the_cap_check_sees_a_final_overshoot(tmp_path):
    import sft_run_state as st_
    q = st_.Quota(tmp_path, 100)
    assert q.reserve("s", 50)
    d = tmp_path / "s"
    d.mkdir(exist_ok=True)
    (d / "x.bin").write_bytes(b"x" * 80)            # wrote 80 against a reservation of 50
    assert q.headroom("s") == 0 and q.headroom_signed("s") == -30


def test_data_10_review_the_run_identity_covers_the_renderer_and_the_adapters():
    import types
    import sft_v1_records as rec
    a = types.SimpleNamespace(set="s", revisions_json=None, roll_mb=1, max_rows=None, local_root=None)
    route = types.SimpleNamespace(kind="x", record_fields=lambda: {"route": "x"})
    code = rec.run_identity(a, route)["code"]
    assert "chat-format/render.py" in code and "chat-format/splice_encode.py" in code and any(k.startswith("adapters/") for k in code) and "convert.py" in code


def test_data_10_review_the_run_identity_covers_every_module_convert_loads():
    """Post-merge review of #2343: a module convert.py loads (text prep, source index, acquisition, held-out registry, ...) changes what a run writes, so its
    hash is in the resume identity; a new _load in convert.py without an identity entry fails here."""
    import re
    import types
    import sft_v1_records as rec
    team = Path(rec.__file__).resolve().parents[1]
    src = (team / "sft" / "convert.py").read_text(encoding="utf-8")
    loads = set()
    for m in re.finditer(r'_load\("[^"]+",\s*(TEAM|Path\(__file__\)\.resolve\(\)\.parent)((?:\s*/\s*"[^"]+")+)\)', src):
        parts = re.findall(r'"([^"]+)"', m.group(2))
        loads.add("/".join(parts) if m.group(1) == "TEAM" else "sft/" + "/".join(parts))
    assert "swe-task/hindi_text_prep.py" in loads and "sft/acquisition.py" in loads, loads       # the pattern still finds convert.py's loads
    a = types.SimpleNamespace(set="s", revisions_json=None, roll_mb=1, max_rows=None, local_root=None)
    route = types.SimpleNamespace(kind="x", record_fields=lambda: {"route": "x"})
    code = rec.run_identity(a, route)["code"]
    covered = set(code) | {"sft/" + k for k in code if "/" not in k}
    assert not {p for p in loads if not p.startswith("adapters/")} - covered
